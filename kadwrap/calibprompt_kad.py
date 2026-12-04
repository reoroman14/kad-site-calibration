# Task 26: CalibPrompt (Basu et al., BMVC 2025; github.com/iabh1shekbasu/CalibPrompt, commit c6ec13ec) adapted to KAD.
#
# What is learned: CoOp-style generic context vectors (N_CTX = 16, nn.init.normal_(std=0.02), CSC False, class token at
# the end), prepended to the token embeddings of each KAD query text. CalibPrompt's BioMedCLIP prompt learner builds
# "[CLS] X*16 <class name>. [SEP]" and replaces the 16 X embeddings by the context; here the sequence is
# [CLS] + ctx(16) + <KAD query tokens> + [SEP] fed to Med-KEBERT through inputs_embeds (KAD's query texts carry no
# period, and KAD's text features are its own encode_text: BERT pooler_output -> mlp_embed). BERT, the image encoder
# and the TQN are frozen (eval mode, requires_grad False); only the context is trained.
#
# Losses (CalibPrompt's configs/trainers/CoOp_BioMedCLIP/*.yaml: ENABLED_LOSSES ['LS', 'SMAC', 'AS'], LS weight 1.0
# alpha 0.1, SMAC weight 1.0 alpha 0.1, AS weight 3.0), mapped from one C-way softmax to KAD's per-class two-way
# softmax (absent / present) of every class query:
#   LS    label smoothing CE with target 1 - alpha on the true class and alpha / (C - 1) on the others. Per KAD class
#         C = 2: target (1 - alpha) on the true state and alpha on the other; averaged over all labelled (image, class)
#         entries of the batch (CalibPrompt averages over the images of the batch).
#   SMAC  (1 / C) sum_c |mean_i softmax_ic - (f_c (1 - alpha) + (1 - f_c) alpha / (C - 1))|, f_c = batch frequency of
#         class c. For a two-way softmax the "present" and "absent" terms are equal, so per KAD class
#         SMAC_k = |mean_i p_ik - ((1 - alpha) f_k + alpha (1 - f_k))| (over the labelled images of class k), and the
#         loss is the mean over the KAD classes that have a labelled image in the batch.
#   AS    mean off-diagonal cosine similarity of the L2-normalised class text features (CalibPrompt: the C class
#         prompts' features). Here: the normalised KAD text features of all queries of the site's query set, i.e. the
#         queries that the TQN receives together.
# Optimiser and schedule (CalibPrompt config + Dassl defaults): SGD lr 0.002, momentum 0.9, weight decay 5e-4,
# dampening 0, no Nesterov; 50 epochs; cosine annealing (T_max 50) after 1 constant warm-up epoch at 1e-5 with
# WARMUP_RECOUNT True, stepped once per epoch: lr(0) = 1e-5, lr(e >= 1) = 0.001 (1 + cos(pi (e - 1) / 50)).
# Batch 16, RandomSampler, drop_last = (n >= 16) (Dassl build_data_loader for TRAIN_X).
import math

import numpy as np
import torch
import torch.nn.functional as F

N_CTX = 16
CTX_STD = 0.02
LR = 0.002
MOMENTUM = 0.9
WEIGHT_DECAY = 5e-4
MAX_EPOCH = 50
WARMUP_EPOCH = 1
WARMUP_CONS_LR = 1e-5
BATCH = 16
LS_W, LS_ALPHA = 1.0, 0.1
SMAC_W, SMAC_ALPHA = 1.0, 0.1
AS_W = 3.0


def lr_at_epoch(e, lr=LR, max_epoch=MAX_EPOCH, warmup=WARMUP_EPOCH, cons=WARMUP_CONS_LR):
    if e < warmup:
        return cons
    return 0.5 * lr * (1.0 + math.cos(math.pi * (e - warmup) / max_epoch))


def epoch_batches(n, gen, batch=BATCH):
    # # RandomSampler permutation and BatchSampler(drop_last = n >= batch)
    perm = torch.randperm(n, generator=gen).tolist()
    drop_last = n >= batch
    out = [perm[i:i + batch] for i in range(0, n, batch)]
    if drop_last and len(out[-1]) < batch:
        out = out[:-1]
    return out


class PromptText:
    # # query tokens (no padding beyond the longest query) and the frozen embedding pieces
    def __init__(self, text_encoder, tokenizer, queries, n_ctx, device):
        self.te = text_encoder
        self.n_ctx = int(n_ctx)
        tok = tokenizer(list(queries), add_special_tokens=True, padding="longest", truncation=True, max_length=256 - n_ctx,
                        return_tensors="pt").to(device)
        ids, am = tok["input_ids"], tok["attention_mask"]
        with torch.no_grad():
            emb = text_encoder.bert_model.embeddings.word_embeddings(ids)        # # (Q, L, 768)
        self.prefix = emb[:, :1].detach()          # # [CLS]
        self.suffix = emb[:, 1:].detach()          # # query tokens, [SEP], pads
        Q = ids.shape[0]
        self.mask = torch.cat([am[:, :1], torch.ones(Q, self.n_ctx, dtype=am.dtype, device=device), am[:, 1:]], dim=1)
        self.Q = Q

    def features(self, ctx):
        # # ctx (n_ctx, 768) or None -> KAD text features (Q, 768) = mlp_embed(BERT pooler_output)
        parts = [self.prefix]
        if self.n_ctx:
            parts.append(ctx.unsqueeze(0).expand(self.Q, -1, -1).to(self.prefix.dtype))
        parts.append(self.suffix)
        x = torch.cat(parts, dim=1)
        out = self.te.bert_model(inputs_embeds=x, attention_mask=self.mask)
        return self.te.mlp_embed(out.pooler_output)


def ls_loss(logits2, y, valid, alpha=LS_ALPHA):
    # # logits2 (..., 2), y (...) in {0, 1}, valid (...) bool
    logp = F.log_softmax(logits2.float(), dim=-1)
    yt = y.long().clamp(0, 1)
    true = logp.gather(-1, yt.unsqueeze(-1)).squeeze(-1)
    other = logp.gather(-1, (1 - yt).unsqueeze(-1)).squeeze(-1)
    per = -((1.0 - alpha) * true + alpha * other)
    return per[valid].mean()


def smac_loss(logits2, y, valid, alpha=SMAC_ALPHA):
    # # per class (last dim of y): |mean p - ((1 - alpha) f + alpha (1 - f))| over labelled images, mean over classes
    p = torch.softmax(logits2.float(), dim=-1)[..., 1]
    v = valid.float()
    cnt = v.sum(dim=0)
    has = cnt > 0
    f = (y.float() * v).sum(dim=0) / cnt.clamp(min=1)
    mp = (p * v).sum(dim=0) / cnt.clamp(min=1)
    tgt = (1.0 - alpha) * f + alpha * (1.0 - f)
    return (mp - tgt).abs()[has].mean()


def as_loss(text_features):
    f = F.normalize(text_features.float(), dim=-1)
    n = f.shape[0]
    s = f @ f.T
    s = s.masked_fill(torch.eye(n, dtype=torch.bool, device=s.device), 0)
    return (s.sum(dim=1) / (n - 1)).mean()


def total_loss(logits2, y, valid, text_features):
    ls = ls_loss(logits2, y, valid)
    sm = smac_loss(logits2, y, valid)
    asl = as_loss(text_features)
    return LS_W * ls + SMAC_W * sm + AS_W * asl, (ls.detach(), sm.detach(), asl.detach())


def freeze(*modules):
    for m in modules:
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)


def train_context(text_encoder, tqn, prompt, feats, labels, seed, device, amp=True, epochs=MAX_EPOCH):
    # # feats (n, 196, 768) fp16 tensor on device; labels (n, Q) float with NaN for unlabelled / uncertain / masked
    # # -> ctx (n_ctx, 768) fp32, info
    gen = torch.Generator().manual_seed(int(seed))
    ctx = torch.empty(prompt.n_ctx, 768, dtype=torch.float32)
    torch.nn.init.normal_(ctx, std=CTX_STD, generator=gen)
    ctx = ctx.to(device).requires_grad_(True)
    opt = torch.optim.SGD([ctx], lr=lr_at_epoch(0), momentum=MOMENTUM, weight_decay=WEIGHT_DECAY, dampening=0,
                          nesterov=False)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    lab = torch.as_tensor(labels, dtype=torch.float32, device=device)
    valid_all = (lab == 0) | (lab == 1)
    y_all = torch.nan_to_num(lab, nan=0.0)
    n = feats.shape[0]
    steps, last = 0, (float("nan"),) * 4
    for e in range(epochs):
        for g in opt.param_groups:
            g["lr"] = lr_at_epoch(e)
        for b in epoch_batches(n, gen):
            bi = torch.as_tensor(b, device=device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                tf = prompt.features(ctx)
                logits = tqn(feats[bi], tf)
            loss, parts = total_loss(logits, y_all[bi], valid_all[bi], tf)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            steps += 1
            last = (loss.detach(),) + parts
    last = tuple(float(x) for x in last)
    return ctx.detach(), {"steps": steps, "final_loss": last[0], "final_ls": last[1], "final_smac": last[2],
                          "final_as": last[3], "ctx_norm": float(ctx.detach().norm())}


@torch.no_grad()
def predict_d(tqn, text_features, feats_iter, device, amp=True):
    # # feats_iter yields fp16 numpy / tensor batches (b, 196, 768) -> d = logit_1 - logit_0 (float64 numpy)
    out = []
    for x in feats_iter:
        xt = torch.as_tensor(x).to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            lg = tqn(xt, text_features)
        lg = lg.float()
        out.append((lg[..., 1] - lg[..., 0]).cpu())
    return torch.cat(out).numpy().astype(np.float64)
