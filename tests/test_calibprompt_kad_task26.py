# Task 26: tests of kadwrap/calibprompt_kad.py on SYNTHETIC data only (randomly initialised KAD model, random features).
# Compares the loss mapping with CalibPrompt's own loss functions (trainers/classification/losses.py) and the learning
# rate schedule with Dassl's ConstantWarmupScheduler + CosineAnnealingLR, both loaded from the read-only clone.
# Usage: python -I tests/test_calibprompt_kad_task26.py [--calibprompt <PROJECT_ROOT>\external_code\CalibPrompt]
import argparse
import importlib.util
import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import kadwrap  # noqa: E402,F401
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from kadwrap import calibprompt_kad as ck  # noqa: E402
from kadwrap.paths import P  # noqa: E402

N_OK = 0


def check(name, cond):
    global N_OK
    if not cond:
        raise AssertionError(name)
    N_OK += 1
    print(f"PASS {name}", flush=True)


def load_file(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cfg_ns(alpha_ls, alpha_smac):
    L = types.SimpleNamespace(LS=types.SimpleNamespace(ALPHA=alpha_ls), SMAC=types.SimpleNamespace(ALPHA=alpha_smac))
    return types.SimpleNamespace(TRAINER=types.SimpleNamespace(COOP=types.SimpleNamespace(LOSS=L)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibprompt", default=str(Path(__import__("kadwrap.paths").paths.P["project"]) / "external_code" / "CalibPrompt"))
    a = ap.parse_args()
    root = Path(a.calibprompt)
    dev = torch.device("cuda")
    torch.manual_seed(0)

    # # ---------- losses vs CalibPrompt ----------
    L = load_file(root / "trainers" / "classification" / "losses.py", "cp_losses")
    cfg = cfg_ns(ck.LS_ALPHA, ck.SMAC_ALPHA)
    B, Q = 16, 7
    logits = torch.randn(B, Q, 2, device=dev) * 2
    y = (torch.rand(B, Q, device=dev) < 0.3).float()
    valid = torch.ones(B, Q, dtype=torch.bool, device=dev)
    ref_ls = np.mean([float(L.label_smoothing_loss(logits[:, k], y[:, k].long(), cfg=cfg)) for k in range(Q)])
    ref_sm = np.mean([float(L.smoothed_accuracy_and_confidence_loss(logits[:, k], y[:, k].long(), cfg=cfg))
                      for k in range(Q)])
    d_ls = abs(float(ck.ls_loss(logits, y, valid)) - ref_ls)
    d_sm = abs(float(ck.smac_loss(logits, y, valid)) - ref_sm)
    check(f"LS (alpha {ck.LS_ALPHA}) = mean over KAD classes of CalibPrompt's LS on each two-way softmax "
          f"(|diff| {d_ls:.1e})", d_ls < 1e-6)
    check(f"SMAC (alpha {ck.SMAC_ALPHA}) = mean over KAD classes of CalibPrompt's SMAC on each two-way softmax "
          f"(|diff| {d_sm:.1e})", d_sm < 1e-6)
    # # masked entries: equal to CalibPrompt's functions on the labelled images of each class
    valid2 = torch.rand(B, Q, device=dev) < 0.7
    valid2[:, 0] = False                                 # # a class without labels in the batch is skipped
    valid2[0, 1] = True
    ls_ref, sm_ref, n_ref = [], [], 0
    tot = 0.0
    for k in range(Q):
        m = valid2[:, k]
        if m.sum() == 0:
            continue
        lk = float(L.label_smoothing_loss(logits[m, k], y[m, k].long(), cfg=cfg))
        tot += lk * int(m.sum())
        n_ref += int(m.sum())
        sm_ref.append(float(L.smoothed_accuracy_and_confidence_loss(logits[m, k], y[m, k].long(), cfg=cfg)))
    d1 = abs(float(ck.ls_loss(logits, y, valid2)) - tot / n_ref)
    d2 = abs(float(ck.smac_loss(logits, y, valid2)) - np.mean(sm_ref))
    check(f"with masked (unlabelled / uncertain) entries: LS = entry-weighted CalibPrompt LS, SMAC = mean over classes "
          f"with labels (|diff| {max(d1, d2):.1e})", max(d1, d2) < 1e-6)
    feats = torch.randn(Q, 768, device=dev)
    d_as = abs(float(ck.as_loss(feats)) - float(L.angular_seperation_loss(F.normalize(feats, dim=-1))))
    check(f"AS = CalibPrompt's AS on the L2-normalised class text features (|diff| {d_as:.1e})", d_as < 1e-6)

    # # ---------- schedule vs Dassl ----------
    try:
        S = load_file(root / "Dassl.pytorch" / "dassl" / "optim" / "lr_scheduler.py", "dassl_lr")
        p = torch.nn.Parameter(torch.zeros(1))
        opt = torch.optim.SGD([p], lr=ck.LR, momentum=0.9)
        succ = torch.optim.lr_scheduler.CosineAnnealingLR(opt, float(ck.MAX_EPOCH))
        try:
            sch = S.ConstantWarmupScheduler(opt, succ, ck.WARMUP_EPOCH, ck.WARMUP_CONS_LR)
        except TypeError:
            # # newer torch: _LRScheduler no longer takes `verbose` positionally; same logic without it
            class CW(S.ConstantWarmupScheduler):
                def __init__(self, optimizer, successor, warmup_epoch, cons_lr):
                    self.cons_lr = cons_lr
                    self.successor = successor
                    self.warmup_epoch = warmup_epoch
                    torch.optim.lr_scheduler.LRScheduler.__init__(self, optimizer, -1)
            sch = CW(opt, succ, ck.WARMUP_EPOCH, ck.WARMUP_CONS_LR)
        lrs = []
        for e in range(ck.MAX_EPOCH):
            lrs.append(opt.param_groups[0]["lr"])
            sch.step()
        mine = [ck.lr_at_epoch(e) for e in range(ck.MAX_EPOCH)]
        dmax = max(abs(x - y) for x, y in zip(lrs, mine))
        check(f"learning rate per epoch = Dassl ConstantWarmupScheduler(cosine) over 50 epochs (max |diff| {dmax:.1e}; "
              f"epoch 0 {mine[0]:.0e}, 1 {mine[1]:.4f}, 49 {mine[49]:.2e})", dmax < 1e-12)
    except Exception as err:  # noqa: BLE001
        raise AssertionError(f"Dassl scheduler comparison failed: {type(err).__name__}: {err}")

    # # ---------- sampler ----------
    ok = True
    for n in (10, 16, 25, 100):
        g1, g2 = torch.Generator().manual_seed(3), torch.Generator().manual_seed(3)
        bs = torch.utils.data.BatchSampler(torch.utils.data.RandomSampler(range(n), generator=g1), ck.BATCH,
                                           drop_last=n >= ck.BATCH)
        ok &= list(bs) == ck.epoch_batches(n, g2)
    check("batches = BatchSampler(RandomSampler, 16, drop_last = n >= 16) for n 10, 16, 25, 100 "
          "(k 25: 1 batch / epoch, k 100: 6)", ok and len(ck.epoch_batches(25, torch.Generator())) == 1
          and len(ck.epoch_batches(100, torch.Generator())) == 6)

    # # ---------- prompt text encoder on a random KAD model ----------
    from kadwrap.kad_models import build_kad, load_tokenizer, tokenize
    ie, te, tqn = build_kad(224, P["med_kebert"], dev)
    tok = load_tokenizer(P["med_kebert"])
    for m in (ie, te, tqn):
        m.eval()
    queries = ["pleural effusion", "cardiomegaly", "lung nodule", "pneumothorax", "atelectasis"]
    with torch.no_grad():
        ref = te.encode_text(tokenize(tok, queries, 256, dev)).float()
        pt0 = ck.PromptText(te, tok, queries, 0, dev)
        f0 = pt0.features(None).float()
    d0 = float((ref - f0).abs().max())
    check(f"no context: inputs_embeds path = KAD encode_text(input_ids, max_length 256) in fp32 (max |diff| {d0:.1e})",
          d0 < 1e-4)
    pt = ck.PromptText(te, tok, queries, ck.N_CTX, dev)
    check("context sequence = [CLS] + 16 context + query tokens + [SEP]; mask covers the context",
          pt.mask.shape[1] == pt0.mask.shape[1] + ck.N_CTX and bool(pt.mask[:, 1:1 + ck.N_CTX].all()))

    # # ---------- training smoke test ----------
    ck.freeze(ie, te, tqn)
    before = {k: v.detach().clone() for k, v in list(te.state_dict().items())[:5] + list(tqn.state_dict().items())[:5]}
    n = 25
    feats = torch.randn(n, 196, 768, device=dev).half()
    labs = (np.random.default_rng(0).random((n, len(queries))) < 0.3).astype(float)
    labs[:3, 0] = np.nan
    labs[:, 4] = np.nan                                     # # a non-evaluated query (masked)
    ctx1, info1 = ck.train_context(te, tqn, pt, feats, labs, seed=0, device=dev, epochs=5)
    ctx2, _ = ck.train_context(te, tqn, pt, feats, labs, seed=0, device=dev, epochs=5)
    ctx3, _ = ck.train_context(te, tqn, pt, feats, labs, seed=1, device=dev, epochs=5)
    g = torch.Generator().manual_seed(0)
    init = torch.empty(ck.N_CTX, 768)
    torch.nn.init.normal_(init, std=ck.CTX_STD, generator=g)
    after = {k: v for k, v in list(te.state_dict().items())[:5] + list(tqn.state_dict().items())[:5]}
    check(f"training: 5 epochs x {info1['steps'] // 5} step, finite loss {info1['final_loss']:.4f} (LS "
          f"{info1['final_ls']:.4f}, SMAC {info1['final_smac']:.4f}, AS {info1['final_as']:.4f}); context moved from its "
          f"init; frozen weights unchanged; deterministic per seed",
          np.isfinite(info1["final_loss"]) and info1["steps"] == 5 and
          float((ctx1.cpu() - init).abs().max()) > 0 and all(torch.equal(before[k], after[k]) for k in before)
          and torch.equal(ctx1, ctx2) and not torch.equal(ctx1, ctx3)
          and not any(p.requires_grad for p in list(te.parameters()) + list(tqn.parameters())))
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        tf = pt.features(ctx1)
    d = ck.predict_d(tqn, tf, (feats[i:i + 8] for i in range(0, n, 8)), dev)
    check("prediction on batches returns d for every image and query", d.shape == (n, len(queries)) and
          np.isfinite(d).all())
    print(f"ALL {N_OK} CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
