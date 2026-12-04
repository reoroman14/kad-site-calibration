# Task 14 step 3: KAD stage-2 training on our MIMIC-CXR files: a THIN wrapper around KAD's own model classes
# (models/clip_tqn.py), loss (factory/loss.py ClipLoss + CrossEntropyLoss(ignore_index=-1)), optimizer factory
# (optim/optim_factory.py create_optimizer) and the step of engine/train_fg.py:train(). external/KAD is not modified.
#
# What follows train_fg.py exactly: 41 query texts encoded every step, entity texts from the data, image CE + entity CE
# (use_entity_features) + CLIP loss, loss = loss_ce * loss_ratio + loss_clip, uncertain labels (-1) -> 0 unless
# ignore_index, text encoder in train() mode (dropout on) even when frozen, AdamW groups from KAD's create_optimizer.
# Our changes (all switchable in the config): AMP fp16 + GradScaler, gradient accumulation (NOT equivalent for the
# contrastive loss: in-batch negatives), step-based schedules (constant / cosine / linear warmup, or "kad_code", which
# emulates KAD's own epoch schedule incl. its 2,000-iteration warmup), max_steps, validation every N steps on CheXpert
# val (5 queries) and on a fixed patient-wise NIH train_val subset (14 queries) with drop_last=False, deterministic
# per-sample augmentation seeds, resumable checkpoints, the memory-safe cache dataset (kadwrap/mimic_cache.py).
#
# Outputs: checkpoints + metrics ONLY under <runs_root>\<run_name>\ (last.pt, best_chexpert_val.pt, metrics.jsonl,
# config_resolved.json). The full log goes to <physionet>\_logs\train_kad_<run>_<time>.log; the console gets only
# "SUMMARY ..." lines (aggregates: losses, metrics, speeds, memory). A failure prints only the exception type.
#
# Usage: python -I scripts/train_kad.py --config configs/kad224_finetune_from_released.yaml [--run-name X]
#            [--resume] [--max-steps N] [--log-dir DIR] [--uncertain-policy zero|ignore|soft] [--uncertain-value Q]
# Task 15: --uncertain-policy changes ONLY the label loss for uncertain (-1) labels (kadwrap/uncertain.py); the
#   default "zero" is KAD's -1 -> 0 and runs the Task 14 code path unchanged (same losses, same config hash).
#   Run it as in RUN_TRAINING.md (teed to <physionet>\_logs\, console filtered for SUMMARY).
import argparse
import copy
import datetime
import gc
import hashlib
import json
import math
import os
import random
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kadwrap  # noqa: E402,F401  (first: offline env + stubs)
import numpy as np  # noqa: E402
import psutil  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from kadwrap.checkpoint import safe_load  # noqa: E402
from kadwrap.config import load_config  # noqa: E402
from kadwrap.datasets import KadCsvDataset, eval_transform, kad_cxr14_test_transform  # noqa: E402
from kadwrap.kad_models import (build_kad, import_kad, load_kad_checkpoint, load_knowledge_encoder,  # noqa: E402
                                load_tokenizer, tokenize)
from kadwrap.mimic_cache import KadMimicCacheDataset, ResumableRandomSampler  # noqa: E402
from kadwrap.paths import P, REPO_ROOT, is_inside  # noqa: E402
from kadwrap.runlog import RunLog, worker_init_fn  # noqa: E402
from kadwrap.uncertain import (POLICIES, hash_view, label_loss, label_value_counts, prepare_labels,  # noqa: E402
                               resolve_policy)
from kadwrap.zeroshot import per_class_auroc, predict, text_features  # noqa: E402

# # engine/train_fg.py:97-99 (41 query entities, same order as file A label columns)
QUERIES_41 = ['normal', 'pleural effusion', 'opacity', 'pneumothorax', 'edema', 'atelectasis', 'tube',
              'consolidation', 'enlarged cardiomediastinum', 'tip', 'pneumonia', 'line', 'cardiomegaly', 'fracture',
              'calcification', 'device', 'engorgement', 'nodule', 'wire', 'pacemaker', 'pleural thicken', 'marking',
              'scar', 'hyperinflate', 'blunt', 'collapse', 'emphysema', 'aerate', 'mass', 'infiltration', 'obscure',
              'deformity', 'hernia', 'drainage', 'distention', 'shift', 'stent', 'lesion', 'hardware', 'dilation',
              'aspiration']
GiB = 2 ** 30
CKPT_FORMAT = "kadwrap-train-v1"


# ============================== schedule ==============================

def lr_at(step, sch, total_steps, steps_per_epoch):
    # # learning rate for optimizer step `step` (0-based)
    base, name = float(sch["lr"]), sch.get("name", "constant")
    wl, ws = float(sch.get("warmup_lr", base)), int(sch.get("warmup_steps", 0))
    lr_min = float(sch.get("min_lr", 0.0))
    if name == "kad_code":
        # # main.py:157-160 + train_fg.py:79-80,136-137 + timm CosineLRScheduler(t_initial=epochs, warmup_t=we,
        # # warmup_lr_init=wl, lr_min, warmup_prefix=True): epoch 0 steps the scheduler every 100 iterations up to
        # # we*100 (AFTER optimizer.step), later epochs use t = epoch + we, i.e. cosine at position epoch / epochs.
        we, T = int(sch.get("kad_warmup_epochs", 20)), int(sch.get("kad_epochs", 100))
        epoch, i = divmod(step, steps_per_epoch)
        if epoch == 0:
            t = 0 if i == 0 else min((i - 1) // 100, we)
            return wl + t * (base - wl) / we if t < we else base
        if epoch >= T:
            return lr_min
        return lr_min + 0.5 * (base - lr_min) * (1 + math.cos(math.pi * epoch / T))
    if step < ws:
        return wl + (base - wl) * step / ws
    if name == "constant":
        return base
    if name == "cosine":
        p = min(1.0, (step - ws) / max(1, total_steps - ws))
        return lr_min + 0.5 * (base - lr_min) * (1 + math.cos(math.pi * p))
    if name == "linear":
        p = min(1.0, (step - ws) / max(1, total_steps - ws))
        return base + (lr_min - base) * p
    raise ValueError(f"unknown schedule {name}")


# ============================== helpers ==============================

def config_hash(cfg):
    c = copy.deepcopy(cfg)
    c.get("train", {}).pop("max_steps", None)
    if "train" in c:
        c["train"] = hash_view(c["train"])   # # Task 15: policy "zero" (default) hashes as in Task 14
    c.pop("run_name", None)
    return hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()[:16]


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ram_snapshot(proc):
    # # rss = resident; "private" = Windows commit charge (each spawned worker commits ~2 GB for torch's DLLs)
    main = proc.memory_info()
    workers = []
    for ch in proc.children(recursive=True):
        try:
            mi = ch.memory_info()
            workers.append((mi.rss, getattr(mi, "peak_wset", mi.rss), getattr(mi, "private", 0)))
        except psutil.Error:
            pass
    return {"main_GiB": main.rss / GiB, "main_peak_GiB": getattr(main, "peak_wset", main.rss) / GiB,
            "main_commit_GiB": getattr(main, "private", 0) / GiB,
            "workers": len(workers), "workers_total_GiB": sum(w[0] for w in workers) / GiB,
            "worker_peak_max_GiB": max((w[1] for w in workers), default=0) / GiB,
            "workers_commit_GiB": sum(w[2] for w in workers) / GiB}


def save_atomic(obj, path):
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_imagenet_resnet(image_encoder, path):
    # # torchvision ResNet-50 IMAGENET1K_V1 (= the old pretrained=True KAD used, clip_tqn.py:122). res_features
    # # shares its modules with .resnet, so loading .resnet initialises the encoder; res_l1 / res_l2 stay random.
    sd, _ = safe_load(path)
    image_encoder.resnet.load_state_dict(sd, strict=True)


def load_med_kebert_hf(text_encoder, bert_dir):
    # # HF xmcmic/Med-KEBERT pytorch_model.bin into CLP_clinical.bert_model (mlp_embed stays random)
    sd, _ = safe_load(str(Path(bert_dir) / "pytorch_model.bin"))
    sd = {k[5:] if k.startswith("bert.") else k: v for k, v in sd.items() if not k.startswith("cls.")}
    res = text_encoder.bert_model.load_state_dict(sd, strict=False)
    bad = [k for k in res.missing_keys if not k.endswith("position_ids")]
    if bad:
        raise RuntimeError(f"Med-KEBERT HF weights: {len(bad)} missing keys")


# ============================== validation ==============================

def make_val_sets(vcfg, img_res):
    out = {}
    for name, v in vcfg.get("sets", {}).items():
        tf = kad_cxr14_test_transform(img_res) if v.get("transform") == "shorter_side" else eval_transform(img_res)
        ds = KadCsvDataset(v["csv"], img_res, v["log_dir"], transform=tf, label_cols=v.get("label_cols"),
                           label_start=v.get("label_start", 3))
        out[name] = {"ds": ds, "queries": list(v["queries"]), "num_workers": int(v.get("num_workers", 4))}
    return out


def validate(models, tokenizer, vsets, vcfg, mcfg, device, text_train_mode):
    image_encoder, text_encoder, tqn = models
    for m in models:
        m.eval()
    res = {}
    for name, vs in vsets.items():
        t0 = time.perf_counter()
        tf = text_features(text_encoder, tokenizer, vs["queries"], mcfg["max_length"], device, vcfg.get("amp", True))
        loader = DataLoader(vs["ds"], batch_size=int(vcfg.get("batch_size", 64)), shuffle=False, drop_last=False,
                            num_workers=vs["num_workers"], pin_memory=True)
        scores, labels, idx = [], [], []
        for batch in loader:
            scores.append(predict(image_encoder, tqn, batch["image"].to(device, non_blocking=True), tf,
                                  amp=vcfg.get("amp", True)).cpu())
            labels.append(batch["label"])
            idx.append(batch["index"])
        pred = torch.cat(scores).numpy().astype(np.float64)
        gt = torch.cat(labels).numpy().astype(np.float64)
        idx = torch.cat(idx).numpy()
        assert len(idx) == len(vs["ds"]) and np.array_equal(idx, np.arange(len(idx))), "validation incomplete"
        per, mean = per_class_auroc(gt, pred, vs["queries"])
        res[name] = {"mean_auroc": mean, "per_class": {c: per[c]["auroc"] for c in vs["queries"]},
                     "n_images": int(len(idx)), "seconds": round(time.perf_counter() - t0, 1)}
    image_encoder.train()
    tqn.train()
    text_encoder.train(text_train_mode)
    return res


# ============================== training ==============================

def run(cfg, args, log):
    run_name = cfg["run_name"]
    runs_root = Path(cfg["output"]["runs_root"])
    run_dir = runs_root / run_name
    if is_inside(run_dir, REPO_ROOT) or is_inside(run_dir, P["physionet"]):
        raise ValueError("the run folder must be outside the repository and outside the PhysioNet folder")
    if args.resume:
        if not (run_dir / "last.pt").is_file():
            raise FileNotFoundError("--resume: no last.pt in the run folder")
    elif run_dir.exists():
        raise FileExistsError("the run folder exists; use --resume or a new --run-name")
    run_dir.mkdir(parents=True, exist_ok=True)

    mcfg, icfg, tcfg, dcfg = cfg["model"], cfg["init"], cfg["train"], cfg["data"]
    ocfg, scfg, vcfg, txcfg = cfg["optimizer"], cfg["schedule"], cfg["validation"], cfg["text_encoder"]
    seed = int(cfg.get("seed", 42))
    seed_everything(seed)
    deterministic = bool(cfg.get("deterministic", False))
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    device = torch.device("cuda")
    if cfg.get("gpu", {}).get("cap_to_free_memory", True):
        # # an over-sized run then raises OutOfMemoryError instead of spilling into shared system memory
        free_b, total_b = torch.cuda.mem_get_info()
        torch.cuda.set_per_process_memory_fraction(max(0.1, (free_b - 256 * 2**20) / total_b))
    torch.cuda.reset_peak_memory_stats()
    proc = psutil.Process(os.getpid())

    # # ---- model (KAD classes) and initialisation
    image_encoder, text_encoder, tqn = build_kad(mcfg["img_res"], mcfg["bert_model_dir"], device)
    init_info = {"mode": icfg["mode"]}
    if icfg["mode"] == "released":
        init_info.update(load_kad_checkpoint(image_encoder, text_encoder, tqn, icfg["kad_checkpoint"]))
    elif icfg["mode"] == "imagenet":
        load_imagenet_resnet(image_encoder, icfg["imagenet_resnet50"])
        if icfg.get("text_init", "knowledge_encoder") == "knowledge_encoder":
            init_info["text"] = load_knowledge_encoder(text_encoder, icfg["knowledge_encoder"], freeze=False)
        else:
            load_med_kebert_hf(text_encoder, mcfg["bert_model_dir"])
            init_info["text"] = "med_kebert_hf (mlp_embed random)"
    else:
        raise ValueError("init.mode must be 'released' or 'imagenet'")
    trainable_text = bool(txcfg.get("trainable", False))
    for p in text_encoder.parameters():
        p.requires_grad = trainable_text
    text_train_mode = txcfg.get("mode", "train") == "train"
    image_encoder.train()
    tqn.train()
    text_encoder.train(text_train_mode)
    tokenizer = load_tokenizer(mcfg["bert_model_dir"])

    import_kad()
    from factory import utils as kad_utils  # noqa: E402  (KAD code)
    from factory.loss import ClipLoss  # noqa: E402
    from optim import create_optimizer  # noqa: E402
    optimizer = create_optimizer(kad_utils.AttrDict({"opt": ocfg.get("opt", "adamW"), "lr": float(scfg["lr"]),
                                                     "weight_decay": float(ocfg.get("weight_decay", 0.02)),
                                                     "momentum": 0.9}),
                                 tqn, image_encoder, text_encoder)
    amp = bool(tcfg.get("amp", True))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    clip_loss = ClipLoss()
    ce_loss = nn.CrossEntropyLoss(ignore_index=-1)
    # # Task 15: uncertain-label policy of the label loss (resolved in main(); zero = KAD = Task 14 code path)
    policy, uval = resolve_policy(tcfg)
    n_trainable = sum(p.numel() for m in (image_encoder, text_encoder, tqn) for p in m.parameters() if p.requires_grad)
    groups = [len(g["params"]) for g in optimizer.param_groups]

    # # ---- data
    files = {k: dcfg[k] for k in ("file_a", "file_b", "file_c") if dcfg.get(k)}
    inputs = {k[-1].upper(): v for k, v in files.items()}
    per_sample_seed = bool(dcfg.get("per_sample_seed", True))
    ds = KadMimicCacheDataset(dcfg["cache"], img_res=mcfg["img_res"], log_dir=dcfg["log_dir"], inputs=inputs or None,
                              sample_seed=seed if per_sample_seed else None)
    bs, accum = int(tcfg["batch_size"]), int(tcfg.get("grad_accum", 1))
    mb_per_epoch = len(ds) // bs                     # # drop_last=True (KAD main.py:63)
    steps_per_epoch = mb_per_epoch // accum
    epochs = tcfg.get("epochs")
    planned = int(epochs) * steps_per_epoch if epochs else int(tcfg["max_steps"])
    max_steps = int(args.max_steps if args.max_steps is not None else (tcfg.get("max_steps") or planned))
    sampler = ResumableRandomSampler(len(ds), seed, encode_epoch=per_sample_seed)
    nw = int(dcfg.get("num_workers", 8))
    # # persistent_workers False (default): the training workers are shut down during validation and restarted
    # # afterwards, so training and validation worker pools never exist at the same time (Windows commit limit)
    persistent = bool(dcfg.get("persistent_workers", False)) and nw > 0
    loader = DataLoader(ds, batch_size=bs, sampler=sampler, num_workers=nw, pin_memory=True, drop_last=True,
                        persistent_workers=persistent, prefetch_factor=int(dcfg.get("prefetch_factor", 4)) if nw else None,
                        generator=torch.Generator().manual_seed(seed),
                        worker_init_fn=worker_init_fn(log.path) if nw else None)
    vsets = make_val_sets(vcfg, mcfg["img_res"])

    # # ---- resume
    chash = config_hash(cfg)
    step, best, history = 0, {"metric": -1.0, "step": None}, []
    if args.resume:
        ck, _ = safe_load(str(run_dir / "last.pt"))
        if ck.get("format") != CKPT_FORMAT or ck.get("config_hash") != chash:
            raise ValueError("--resume: last.pt was written with a different config (only max_steps may change)")
        image_encoder.load_state_dict(ck["image_encoder"])
        text_encoder.load_state_dict(ck["text_encoder"])
        tqn.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        torch.set_rng_state(ck["rng"]["torch"])
        torch.cuda.set_rng_state(ck["rng"]["cuda"])
        step, best, history = int(ck["step"]), ck["best"], list(ck["history"])
        del ck
    with open(run_dir / "config_resolved.json", "w", encoding="utf-8") as fh:
        json.dump({"config": cfg, "config_hash": chash, "max_steps": max_steps}, fh, indent=2)
    metrics_f = open(run_dir / "metrics.jsonl", "a", encoding="utf-8")

    def emit(rec):
        metrics_f.write(json.dumps(rec) + "\n")
        metrics_f.flush()

    log.summary(f"run {run_name}: init {icfg['mode']} (epoch {init_info.get('epoch')}), text encoder "
                f"{'TRAINABLE' if trainable_text else 'frozen'} ({'train' if text_train_mode else 'eval'} mode), "
                f"trainable params {n_trainable / 1e6:.1f} M, optimizer groups {groups}, AMP {amp}, batch {bs} x "
                f"accum {accum}")
    log.summary(f"data: {len(ds)} rows, file B variant {ds.file_b_variant}, {steps_per_epoch} optimizer steps per "
                f"epoch, planned {planned} steps, this run to step {max_steps} (start {step}), workers {nw}, "
                f"per-sample seeds {per_sample_seed}; validation sets "
                f"{ {k: len(v['ds']) for k, v in vsets.items()} }; resumed {bool(args.resume)}")
    log.summary(f"uncertain-label policy {policy}" + (f" (q = {uval})" if policy == "soft" else "")
                + f"; label values over all {len(ds.label_names)} labels of the training cache: "
                + str(label_value_counts(np.load(os.path.join(dcfg['cache'], 'labels.npy'), mmap_mode='r'))))
    if accum > 1:
        log.summary("NOTE gradient accumulation > 1: the contrastive loss uses in-batch negatives per micro-batch, "
                    "so this is not equivalent to a larger batch")

    val_every = int(vcfg.get("every_steps", 0) or 0)
    sel = vcfg.get("select_best_by", "chexpert_val")

    def do_validation(at_step):
        nonlocal best
        torch.cuda.synchronize()
        res = validate((image_encoder, text_encoder, tqn), tokenizer, vsets, vcfg, mcfg, device, text_train_mode)
        rec = {"type": "val", "step": at_step, **{k: v for k, v in res.items()}}
        history.append({"step": at_step, **{k: v["mean_auroc"] for k, v in res.items()}})
        emit(rec)
        parts = []
        for k, v in res.items():
            pc = " ".join(f"{c[:12]}={a:.4f}" for c, a in v["per_class"].items())
            parts.append(f"{k} {v['mean_auroc']:.4f} (n {v['n_images']}, {v['seconds']} s; {pc})")
        log.summary(f"val step {at_step}: " + " | ".join(parts))
        if sel in res and res[sel]["mean_auroc"] > best["metric"]:
            best = {"metric": float(res[sel]["mean_auroc"]), "step": at_step, "by": sel}
            save_atomic({"format": CKPT_FORMAT, "model": tqn.state_dict(), "image_encoder": image_encoder.state_dict(),
                         "text_encoder": text_encoder.state_dict(), "step": at_step, "best": best,
                         "val": {k: v["mean_auroc"] for k, v in res.items()}, "config_hash": chash, "epoch": None},
                        run_dir / f"best_{sel}.pt")
            log.summary(f"best {sel} {best['metric']:.4f} at step {at_step}: saved best_{sel}.pt")
        return res

    def save_last():
        save_atomic({"format": CKPT_FORMAT, "model": tqn.state_dict(), "image_encoder": image_encoder.state_dict(),
                     "text_encoder": text_encoder.state_dict(), "optimizer": optimizer.state_dict(),
                     "scaler": scaler.state_dict(), "step": step, "best": best, "history": history,
                     "config_hash": chash, "rng": {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state()},
                     "epoch": step * accum // mb_per_epoch}, run_dir / "last.pt")

    def micro_batches(start_micro):
        epoch, within = divmod(start_micro, mb_per_epoch)
        while True:
            sampler.set_epoch(epoch, within * bs)
            for b in loader:
                yield epoch, b
            epoch, within = epoch + 1, 0

    # # ---- loop
    if step == 0 and vcfg.get("at_start", False):
        do_validation(0)
    stream = micro_batches(step * accum)
    log_every = int(tcfg.get("log_every", 25))
    win = defaultdict(float)
    win_n = 0
    totals = defaultdict(float)
    idx_hash = hashlib.sha256()
    t_end = time.perf_counter()
    t_train0 = t_end
    first_steps = []
    restarted = True                  # # True for the first step after a worker (re)start (excluded from speed stats)
    n_restart_steps = 0
    while step < max_steps:
        lr = lr_at(step, scfg, planned, steps_per_epoch)
        for g in optimizer.param_groups:
            g["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        wait = 0.0
        n_img = 0
        acc = defaultdict(float)
        step_hash = hashlib.sha256()
        for _ in range(accum):
            tw = time.perf_counter()
            epoch, batch = next(stream)
            wait += time.perf_counter() - tw
            idx_bytes = batch["index"].numpy().astype(np.int64).tobytes()
            idx_hash.update(idx_bytes)
            step_hash.update(idx_bytes)
            image = batch["image"].to(device, non_blocking=True)
            label = batch["label"].long().to(device)
            prepare_labels(label, policy)        # # zero: -1 -> 0 (KAD); ignore / soft: labels kept
            n_img += image.shape[0]
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                q_feat = text_encoder.encode_text(tokenize(tokenizer, QUERIES_41, mcfg["max_length"], device))
                e_feat = text_encoder.encode_text(tokenize(tokenizer, batch["entity"], mcfg["max_length"], device))
                img_feat, img_pool = image_encoder(image)
                pred_img = tqn(img_feat, q_feat)
                loss_ce_image = label_loss(pred_img, label, policy, uval, ce_loss)
                if tcfg.get("use_entity_features", True):
                    pred_txt = tqn(e_feat.unsqueeze(1), q_feat)
                    loss_ce_text = label_loss(pred_txt, label, policy, uval, ce_loss)
                    loss_ce = loss_ce_image + loss_ce_text
                else:
                    loss_ce_text = torch.zeros((), device=device)
                    loss_ce = loss_ce_image
                loss_clip = clip_loss(img_pool.float(), e_feat.float())
                loss = loss_ce * float(tcfg.get("loss_ratio", 1)) + loss_clip
            scaler.scale(loss / accum).backward()
            for k, v in (("loss", loss), ("ce_image", loss_ce_image), ("ce_text", loss_ce_text), ("clip", loss_clip)):
                acc[k] += float(v.detach()) / accum
        scaler.step(optimizer)
        scaler.update()
        torch.cuda.synchronize()
        now = time.perf_counter()
        wall = now - t_end
        t_end = now
        step += 1
        if not all(math.isfinite(v) for v in acc.values()):
            log.info(f"non-finite loss at step {step}: {dict(acc)}")
        log.info(f"step {step} lr {lr:.3e} " + " ".join(f"{k} {v:.5f}" for k, v in acc.items())
                 + f" wait {wait:.3f} wall {wall:.3f} epoch {epoch}")
        emit({"type": "step", "step": step, "lr": lr, **acc, "wait_s": wait, "wall_s": wall,
              "batch_sha256": step_hash.hexdigest()[:16]})
        if len(first_steps) < 3:
            first_steps.append(round(wall, 2))
        for k, v in acc.items():
            win[k] += v
        win_n += 1
        timed = not restarted            # # the first step after a worker (re)start includes the start-up wait
        restarted = False
        if timed:
            win["wait"] += wait
            win["wall"] += wall
            win["img"] += n_img
            win["timed"] += 1
        else:
            n_restart_steps += 1
        if step > 5 and timed:           # # steady-state totals (exclude start-up / cuDNN autotuning)
            totals["wait"] += wait
            totals["wall"] += wall
            totals["img"] += n_img
            totals["steps"] += 1
        if step % log_every == 0 or step == max_steps:
            ram = ram_snapshot(proc)
            tw = win["wall"] or float("nan")
            rec = {"type": "window", "step": step, "steps": win_n, "timed_steps": int(win["timed"]), "lr": lr,
                   **{k: win[k] / win_n for k in ("loss", "ce_image", "ce_text", "clip")},
                   "images_per_s": win["img"] / tw, "data_share": win["wait"] / tw,
                   "s_per_step": tw / max(1, win["timed"]),
                   "gpu_peak_alloc_GiB": torch.cuda.max_memory_allocated() / GiB,
                   "gpu_peak_reserved_GiB": torch.cuda.max_memory_reserved() / GiB, **ram}
            emit(rec)
            log.summary(f"step {step} lr {lr:.2e} loss {rec['loss']:.4f} (ce_img {rec['ce_image']:.4f}, ce_txt "
                        f"{rec['ce_text']:.4f}, clip {rec['clip']:.4f}) | {rec['images_per_s']:.1f} img/s, "
                        f"{rec['s_per_step']:.3f} s/step, data wait {100 * rec['data_share']:.1f}% | GPU peak "
                        f"{rec['gpu_peak_alloc_GiB']:.2f}/{rec['gpu_peak_reserved_GiB']:.2f} GiB | RAM main "
                        f"{ram['main_GiB']:.2f} GiB, {ram['workers']} workers {ram['workers_total_GiB']:.2f} GiB "
                        f"(max worker peak {ram['worker_peak_max_GiB']:.2f}); commit main "
                        f"{ram['main_commit_GiB']:.1f} + workers {ram['workers_commit_GiB']:.1f} GiB")
            win = defaultdict(float)
            win_n = 0
        if (val_every and step % val_every == 0) or step == max_steps:
            if not persistent:
                stream.close()                   # # shuts the training workers down before validation starts
                gc.collect()
            do_validation(step)
            save_last()
            if not persistent and step < max_steps:
                stream = micro_batches(step * accum)     # # same data order (resumable sampler, per-sample seeds)
                restarted = True
            torch.cuda.synchronize()
            t_end = time.perf_counter()          # # validation / saving time is not counted as step time
    ram = ram_snapshot(proc)
    summ = {"type": "end", "steps_done": step, "first_step_walls_s": first_steps,
            "steady": {"steps": int(totals["steps"]),
                       "images_per_s": totals["img"] / totals["wall"] if totals["wall"] else None,
                       "s_per_step": totals["wall"] / totals["steps"] if totals["steps"] else None,
                       "data_share": totals["wait"] / totals["wall"] if totals["wall"] else None},
            "gpu_peak_alloc_GiB": torch.cuda.max_memory_allocated() / GiB,
            "gpu_peak_reserved_GiB": torch.cuda.max_memory_reserved() / GiB, "ram": ram, "best": best,
            "batch_index_sha256": idx_hash.hexdigest()[:16], "wall_s_total": time.perf_counter() - t_train0}
    emit(summ)
    metrics_f.close()
    ds.close()
    st = summ["steady"]
    if st["steps"]:
        log.summary(f"end: {step} steps; steady state ({st['steps']} steps): {st['images_per_s']:.1f} img/s, "
                    f"{st['s_per_step']:.3f} s/step, data wait {100 * st['data_share']:.1f}%; first steps "
                    f"{first_steps} s; GPU peak {summ['gpu_peak_alloc_GiB']:.2f}/{summ['gpu_peak_reserved_GiB']:.2f}"
                    f" GiB; RAM main peak {ram['main_peak_GiB']:.2f} GiB, worker peak max "
                    f"{ram['worker_peak_max_GiB']:.2f} GiB; best {best}")
    log.summary(f"outputs in {run_dir}")
    return 0


def safe_failure_summary(err):
    # # a console-safe description of a failure: a category from OUR OWN sanitised message patterns and the code
    # # locations (file name : line : function) of the traceback. Never the exception message itself (it could
    # # contain a path), never local variables.
    import re
    msg = str(err)
    if isinstance(err, torch.OutOfMemoryError) or "out of memory" in msg.lower():
        cat = "CUDA out of memory"
    elif m := re.search(r"sample index \d+ could not be loaded \((\w+)\)", msg):
        cat = f"a training sample failed to load (inner {m.group(1)}); see kadwrap_load_failures.log"
    elif "DataLoader worker" in msg and "exited unexpectedly" in msg:
        cat = "a DataLoader worker exited unexpectedly"
    elif m := re.search(r"Caught (\w+) in DataLoader worker", msg):
        cat = f"{m.group(1)} inside a DataLoader worker"
    else:
        cat = "other"
    frames = traceback.extract_tb(err.__traceback__)
    locs = [f"{Path(f.filename).name}:{f.lineno}:{f.name}" for f in frames][-6:]
    return f"category: {cat}; code locations: {' > '.join(locs)}"


def main():
    ap = argparse.ArgumentParser(description="KAD stage-2 training (thin wrapper around external/KAD).")
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--log-dir", default=P["physionet_logs"], help="# full log (outside the repository)")
    ap.add_argument("--uncertain-policy", choices=POLICIES, default=None,
                    help="# label loss for uncertain (-1) labels: zero (KAD, default) | ignore | soft "
                         "(default: train.uncertain_policy of the config, else zero)")
    ap.add_argument("--uncertain-value", type=float, default=None,
                    help="# soft target q for uncertain labels (default 0.5)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.run_name:
        cfg["run_name"] = args.run_name
    try:
        resolve_policy(cfg.setdefault("train", {}), args.uncertain_policy, args.uncertain_value)
    except ValueError as err:
        print(f"SUMMARY REFUSED: {err}")
        return 1
    if is_inside(args.log_dir, REPO_ROOT):
        print("SUMMARY REFUSED: --log-dir is inside the repository")
        return 1
    os.makedirs(args.log_dir, exist_ok=True)
    log = RunLog(Path(args.log_dir) / f"train_kad_{cfg['run_name']}_{datetime.datetime.now():%Y%m%d_%H%M%S}.log")
    log.summary(f"full log: {log.path}")
    try:
        return run(cfg, args, log)
    except BaseException as err:  # noqa: BLE001
        log.info(traceback.format_exc())
        log.summary(f"FAILED {type(err).__name__} (traceback in the log file only)")
        try:
            log.summary(f"FAILED detail ({safe_failure_summary(err)})")
        except Exception:  # noqa: BLE001
            pass
        return 1
    finally:
        log.close()


if __name__ == "__main__":
    sys.exit(main())
