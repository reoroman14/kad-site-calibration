# Task 20: PadChest 224-px exact square cache, two-gate equivalence check and the zero-shot evaluation (Task 18
# Step 4) on that cache. Continues scripts/padchest_task18.py, which is imported and NOT modified.
#
# Subcommands (run in this order)
#   cache    one decoding pass over the 39,053 originals (6 processes): KAD's loading and conversion exactly as in
#            Task 18 (np.array(PIL.Image.open) -> a / a.max() * 255 -> uint8 -> PIL -> RGB), then the evaluation
#            resize with the SAME call as the predict path (kadwrap.datasets.eval_transform(224).transforms[0], i.e.
#            torchvision Resize([224, 224], BICUBIC) on the PIL RGB image). Saved as lossless 8-bit PNG under
#            <padchest>\resized_224sq (1-channel "L" when the three channels are equal, which .convert("RGB")
#            reproduces exactly; otherwise RGB). Also writes the CSV <derived>\..._resized224sq.csv (paths replaced,
#            labels and order identical to the Task 18 originals CSV).
#   equiv    fixed sample default_rng(0).choice(39053, 2000, replace=False) (sorted, as Task 18):
#              input gate:  normalised input tensors of the cache path (KadCsvDataset + eval_transform, exactly what
#                           eval_calibration.predict_set uses) vs the originals path (Task 18 PadchestKadOriginal):
#                           max |difference| must be exactly 0 for all images (plus the all-zero images);
#              output gate: released KAD_224 macro AUROC difference < 0.001.
#   predict  R0 and the Task 15/16 runs on the 224 cache with eval_calibration.predict_set (fp16 autocast, as Tasks
#            15/16); R0 additionally in fp32 (no autocast, as KAD's test_padchest.py). Outputs under
#            <kad_runs>\task20_eval\<run>.
#   analyze  R0 vs the paper (fp32 and fp16), table of all runs over all / seen 16 / unseen 177 classes, seed-paired
#            C - A, paired bootstraps exactly as Task 16 (one resample stream, all groups from the same resamples),
#            C03 - A s0, Task 17 V1 on the 16 classes with a MIMIC counterpart.
#
# DATA PROTECTION (PadChest research licence; CLAUDE.md): the console gets only "SUMMARY ..." lines with aggregate
# numbers; no file name, ID, report text or per-image row is printed. Per-image files only under <padchest> or
# <kad_runs>. Full logs: <padchest>\_logs (analyze: <physionet>\_logs, because it reads MIMIC test predictions).
import argparse
import collections
import datetime
import json
import math
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(1, str(Path(__file__).resolve().parent))
import kadwrap  # noqa: E402,F401  (first: offline env + stubs)
import numpy as np  # noqa: E402

import padchest_task18 as t18  # noqa: E402
from kadwrap.paths import P, REPO_ROOT, is_inside  # noqa: E402

EVAL_RES = 224
N_EQUIV = 2000
SEEDS = (0, 1, 2)
GROUPS = ("all", "seen", "unseen", "all_npos_ge_2")
BOOT_MODELS = ("A s0", "A s1", "A s2", "C s0", "C s1", "C s2", "C03 s0", "A ens", "C ens", "R0 fp32", "R0 fp16")
COMPARISONS = (("C-A s0", "A s0", "C s0"), ("C-A s1", "A s1", "C s1"), ("C-A s2", "A s2", "C s2"),
               ("C-A ensemble", "A ens", "C ens"), ("C03-A s0", "A s0", "C03 s0"))
BOOT_KEYS = ("auroc", "ece", "brier", "ece_T", "aurc")          # # = task16_seed_analysis.BOOT_KEYS
GROUP_KEYS = ("auroc", "ece", "ece_T", "brier", "brier_T", "aurc")


def summary(msg):
    sys.__stdout__.write(f"SUMMARY {msg}\n")
    sys.__stdout__.flush()


def derived_dir():
    return Path(P["padchest"]) / "derived"


def cache_dir():
    return Path(P["padchest"]) / "resized_224sq"


def cache_csv():
    return derived_dir() / "padchest_kad_physician_label193_all_resized224sq.csv"


def eval_root():
    return Path(P["kad_runs"]) / "task20_eval"


def protected_paths():
    # # Task 18 outputs and the originals: never written by this script
    return [Path(P["padchest_images_subset"]), Path(P["padchest"]) / "resized_512", Path(P["kad_runs"]) / "task18_eval"]


# ============================== pure helpers (tested on synthetic data) ==============================

def eval_resize():
    # # the exact first step of the predict-path transform (kadwrap.datasets.eval_transform)
    from kadwrap.datasets import eval_transform
    return eval_transform(EVAL_RES).transforms[0]


def cache_image_224(arr, resize=None):
    # # KAD conversion (t18.kad_convert: a / a.max() * 255 -> uint8 -> RGB), then the predict-path Resize([224, 224]).
    # # Stored as "L" if the three channels are equal (PIL L->RGB copies the value to R, G and B exactly).
    from PIL import Image
    rgb = t18.kad_convert(arr)
    out = (resize or eval_resize())(rgb)
    a = np.asarray(out)
    if a.ndim == 3 and np.array_equal(a[..., 0], a[..., 1]) and np.array_equal(a[..., 0], a[..., 2]):
        img = Image.fromarray(np.ascontiguousarray(a[..., 0]), mode="L")
        assert np.array_equal(np.asarray(img.convert("RGB")), a)
        return img
    return out


def _cache_one(job):
    i, src, dst = job
    import warnings
    from PIL import Image
    rec = {"i": i, "ok": 0, "mode": "", "w": -1, "h": -1, "max": -1, "written": 0, "omode": "", "obytes": 0, "err": ""}
    try:
        with Image.open(src) as im:
            rec["mode"] = im.mode
            arr = np.array(im)
        rec["h"], rec["w"], rec["max"] = int(arr.shape[0]), int(arr.shape[1]), int(arr.max())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")              # # a.max() == 0 -> nan, handled as KAD does (counted)
            img = cache_image_224(arr, _RESIZE.get("r") or _RESIZE.setdefault("r", eval_resize()))
        assert img.size == (EVAL_RES, EVAL_RES)
        rec["omode"] = img.mode
        rec["ok"] = 1
        if not os.path.exists(dst):
            tmp = dst + ".tmp"
            img.save(tmp, format="PNG")
            os.replace(tmp, dst)
            rec["written"] = 1
        rec["obytes"] = os.path.getsize(dst)
    except Exception as err:  # noqa: BLE001
        rec["err"] = type(err).__name__
    return rec


_RESIZE = {}


def cache_paths_for(orig_paths, folder):
    return [os.path.join(str(folder), os.path.basename(p)) for p in orig_paths]


def class_metrics(y, p, pt):
    # # per-class values used in the tables: same functions as eval_calibration.label_metrics
    import eval_calibration as ec
    return {"auroc": ec.auroc(y, p), "ece": ec.ece(y, p), "ece_T": ec.ece(y, pt), "brier": ec.brier(y, p),
            "brier_T": ec.brier(y, pt), "aurc": ec.selective(y, p, ())["aurc"]}


def group_table(labels, p, pt, groups):
    # # macro over each group's classes (classes with one value only are skipped; none on the full PadChest set)
    per = {}
    for k in range(labels.shape[1]):
        y = labels[:, k]
        if y.min() != y.max():
            per[k] = class_metrics(y, p[:, k], pt[:, k])
    out = {}
    for g, cols in groups.items():
        v = [per[k] for k in cols if k in per]
        out[g] = {m: float(np.mean([x[m] for x in v])) for m in GROUP_KEYS}
        out[g]["classes"] = len(v)
    return out, per


def per_class_resample(idx, labT, pTs, ptTs, full):
    # # per-class metrics on one resample, (M, K, 5) in BOOT_KEYS order; identical values to
    # # task16_seed_analysis.macro_p (same functions, same inputs); nan where the class has one value
    import eval_calibration as ec
    M, K = len(pTs), labT.shape[0]
    out = np.full((M, K, len(BOOT_KEYS)), np.nan)
    for k in range(K):
        y = np.asarray(labT[k])[idx]
        if y.min() == y.max():
            continue
        for m in range(M):
            pk = np.asarray(pTs[m][k])[idx]
            out[m, k, 0] = ec.auroc(y, pk)
            if full[m]:
                out[m, k, 1] = ec.ece(y, pk)
                out[m, k, 2] = ec.brier(y, pk)
                out[m, k, 3] = ec.ece(y, np.asarray(ptTs[m][k])[idx])
                out[m, k, 4] = ec.selective(y, pk, ())["aurc"]
    return out


def group_macros(per, groups):
    # # per (M, K, 5) -> (M, G, 5): mean over the group's valid classes, in class order (= macro_p's np.mean(list))
    M = per.shape[0]
    out = np.full((M, len(groups), per.shape[2]), np.nan)
    for gi, cols in enumerate(groups):
        valid = [k for k in cols if np.isfinite(per[0, k, 0])]
        if not valid:
            continue
        for m in range(M):
            for j in range(per.shape[2]):
                out[m, gi, j] = np.mean([per[m, k, j] for k in valid])
    return out


_B = {}


def _bt_init(spec):
    _B.clear()
    _B["labT"] = np.load(spec["labels"], mmap_mode="r")
    _B["pT"] = [np.load(x, mmap_mode="r") for x in spec["p"]]
    _B["ptT"] = [np.load(x, mmap_mode="r") if x else None for x in spec["pt"]]
    _B["full"] = spec["full"]
    _B["groups"] = spec["groups"]
    _B["keep_per_class"] = spec["keep_per_class"]


def _bt_chunk(job):
    # # resamples lo..hi-1 of the SAME rng stream as task16_seed_analysis.bootstrap_p
    lo, hi, n_boot, seed = job
    n = _B["labT"].shape[1]
    rng = np.random.default_rng(seed)
    macros, keep = [], []
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        if i < lo:
            continue
        if i >= hi:
            break
        per = per_class_resample(idx, _B["labT"], _B["pT"], _B["ptT"], _B["full"])
        macros.append(group_macros(per, _B["groups"]))
        keep.append(per[_B["keep_per_class"], :, 0])
    return lo, np.array(macros), np.array(keep)


def grouped_bootstrap(labels, models, full, groups, n_boot, seed, procs, tmp_dir, keep_per_class=()):
    # # labels (N, K); models: list of (p, pt or None) (N, K); groups: list of column lists.
    # # Returns (macros (n_boot, M, G, 5), per-class AUROC of the keep_per_class models (n_boot, len, K)).
    import multiprocessing as mp
    tmp_dir = Path(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    spec = {"labels": str(tmp_dir / "labels.npy"), "p": [], "pt": [], "full": list(full),
            "groups": [list(g) for g in groups], "keep_per_class": list(keep_per_class)}
    np.save(spec["labels"], np.ascontiguousarray(labels.T.astype(np.float64)))
    for m, (p, pt) in enumerate(models):
        np.save(tmp_dir / f"p{m}.npy", np.ascontiguousarray(p.T))
        spec["p"].append(str(tmp_dir / f"p{m}.npy"))
        if pt is not None:
            np.save(tmp_dir / f"pt{m}.npy", np.ascontiguousarray(pt.T))
            spec["pt"].append(str(tmp_dir / f"pt{m}.npy"))
        else:
            spec["pt"].append("")
    step = int(math.ceil(n_boot / max(1, procs * 4)))
    jobs = [(lo, min(lo + step, n_boot), n_boot, seed) for lo in range(0, n_boot, step)]
    macros = np.empty((n_boot, len(models), len(groups), len(BOOT_KEYS)))
    keep = np.empty((n_boot, len(keep_per_class), labels.shape[1]))
    if procs <= 1:
        _bt_init(spec)
        res = [_bt_chunk(j) for j in jobs]
    else:
        with mp.Pool(min(procs, len(jobs)), initializer=_bt_init, initargs=(spec,)) as pool:
            res = list(pool.imap_unordered(_bt_chunk, jobs))
    for lo, mac, kp in res:
        macros[lo:lo + len(mac)] = mac
        if len(keep_per_class):
            keep[lo:lo + len(kp)] = kp
    _B.clear()
    return macros, keep


def diff_summary(boot_diffs, point):
    # # boot_diffs (n_boot, 5), point (5,) -> the bootstrap_p output format
    out = {}
    for j, k in enumerate(BOOT_KEYS):
        out[k] = {"point": float(point[j]), "mean": float(boot_diffs[:, j].mean()),
                  "ci95": [float(np.percentile(boot_diffs[:, j], 2.5)), float(np.percentile(boot_diffs[:, j], 97.5))],
                  "share_below_0": float((boot_diffs[:, j] < 0).mean())}
    return out


def ci(v):
    v = np.asarray(v)
    v = v[np.isfinite(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


# ============================== logging ==============================

class Log(t18.Log):
    def __init__(self, log_dir, tag):
        if is_inside(log_dir, REPO_ROOT):
            raise ValueError("the log folder must be outside the repository")
        os.makedirs(log_dir, exist_ok=True)
        self.path = Path(log_dir) / f"task20_{tag}_{datetime.datetime.now():%Y%m%d_%H%M%S}.log"
        self.fh = open(self.path, "a", encoding="utf-8", buffering=1)

    def summary(self, msg):
        self.info("SUMMARY " + msg)
        summary(msg)


def write_json(path, obj):
    for q in protected_paths():
        if is_inside(path, q):
            raise ValueError("refusing to write into a Task 18 / original folder")
    t18.write_json(path, obj)


# ============================== subcommands ==============================

def cmd_cache(a, log):
    import multiprocessing as mp
    import pandas as pd
    orig_csv, _ = t18.csv_paths()
    df = pd.read_csv(orig_csv)
    src = df.iloc[:, 0].astype(str).tolist()
    out_dir = cache_dir()
    for q in protected_paths():
        if os.path.normcase(os.path.abspath(out_dir)) == os.path.normcase(os.path.abspath(q)):
            raise ValueError("the cache folder must be a new folder")
    if is_inside(out_dir, REPO_ROOT):
        raise ValueError("cache folder inside the repository")
    os.makedirs(out_dir, exist_ok=True)
    dst = cache_paths_for(src, out_dir)
    assert len(set(dst)) == len(dst), "file names not unique"
    # # the CSV (new file name; the Task 18 CSVs are not touched)
    out_csv = cache_csv()
    if not out_csv.exists() or a.overwrite_csv:
        d2 = df.copy()
        d2.iloc[:, 0] = dst
        d2.to_csv(out_csv, index=False)
    chk = pd.read_csv(out_csv)
    same_labels = list(chk.columns) == list(df.columns) and np.array_equal(chk.iloc[:, 3:].to_numpy(),
                                                                         df.iloc[:, 3:].to_numpy())
    same_order = [os.path.basename(x) for x in chk.iloc[:, 0].astype(str)] == [os.path.basename(x) for x in src]
    log.summary(f"cache: CSV {len(chk)} rows; labels and order identical to the Task 18 originals CSV: "
                f"{same_labels and same_order}")
    if not (same_labels and same_order):
        raise AssertionError("cache CSV differs from the originals CSV")
    jobs = [(i, s, d) for i, (s, d) in enumerate(zip(src, dst))]
    if a.limit:
        jobs = jobs[:a.limit]
    n = len(jobs)
    recs = [None] * n
    t0 = time.perf_counter()
    log.summary(f"cache: {n} images, {a.workers} worker processes, square Resize([224, 224]) bicubic (predict-path call)")
    with mp.Pool(a.workers, maxtasksperchild=500) as pool:
        for k, r in enumerate(pool.imap_unordered(_cache_one, jobs, chunksize=4), 1):
            recs[r["i"]] = r
            if k % 5000 == 0 or k == n:
                el = time.perf_counter() - t0
                log.summary(f"cache: {k}/{n} ({k / el:.1f} img/s, elapsed {el / 60:.1f} min, ETA "
                            f"{(n - k) / (k / el) / 60:.1f} min)")
    el = time.perf_counter() - t0
    ok = np.array([r["ok"] for r in recs], dtype=np.int8)
    np.savez(derived_dir() / "task20_cache224_stats.npz", ok=ok, w=np.array([r["w"] for r in recs]),
             h=np.array([r["h"] for r in recs]), max=np.array([r["max"] for r in recs]),
             written=np.array([r["written"] for r in recs]), obytes=np.array([r["obytes"] for r in recs]),
             omode=np.array([r["omode"] for r in recs]), err=np.array([r["err"] for r in recs]))
    good = ok == 1
    res = {"images": n, "decoded_ok": int(good.sum()), "failed": int((~good).sum()),
           "errors": dict(collections.Counter(r["err"] for r in recs if r["err"])),
           "source_mode": dict(collections.Counter(r["mode"] for r in recs if r["ok"])),
           "stored_mode": dict(collections.Counter(r["omode"] for r in recs if r["ok"])),
           "max_value_zero": int(sum(1 for r in recs if r["ok"] and r["max"] == 0)),
           "written_now": int(sum(r["written"] for r in recs)), "cache_bytes": int(sum(r["obytes"] for r in recs)),
           "files_in_cache_folder": sum(1 for e in os.scandir(out_dir) if e.is_file() and e.name.endswith(".png")),
           "tmp_leftovers": sum(1 for e in os.scandir(out_dir) if e.name.endswith(".tmp")),
           "seconds": el, "workers": a.workers}
    write_json(eval_root() / "cache224_summary.json", res)
    log.summary(f"cache: decoded OK {res['decoded_ok']}, failed {res['failed']} {res['errors']}; source modes "
                f"{res['source_mode']}; stored modes {res['stored_mode']}; all-zero images {res['max_value_zero']}; "
                f"written now {res['written_now']}; files in folder {res['files_in_cache_folder']}, .tmp "
                f"{res['tmp_leftovers']}; {res['cache_bytes'] / 1e9:.3f} GB; {el / 60:.1f} min")
    return 0 if res["failed"] == 0 else 2


def _zero_image_indices():
    p = derived_dir() / "task20_cache224_stats.npz"
    if not p.is_file():
        return []
    with np.load(p) as z:
        return [int(i) for i in np.nonzero((z["ok"] == 1) & (z["max"] == 0))[0]]


def cmd_equiv(a, log):
    import pandas as pd
    import torch
    from torch.utils.data import Subset
    import eval_calibration as ec
    from kadwrap.datasets import KadCsvDataset, eval_transform, make_eval_loader
    from kadwrap.padchest import kad_padchest_queries
    from kadwrap.zeroshot import text_features
    queries = kad_padchest_queries()
    orig_csv, _ = t18.csv_paths()
    do = pd.read_csv(orig_csv)
    paths = do.iloc[:, 0].astype(str).tolist()
    labels = do.iloc[:, 3:].to_numpy(dtype=np.float32)
    assert list(do.columns[3:]) == queries
    n = len(paths)
    sample = np.sort(np.random.default_rng(a.seed).choice(n, size=min(a.n, n), replace=False))
    t0 = time.perf_counter()
    ds_o_full = t18.PadchestKadOriginal(paths, labels)
    ds_c_full = KadCsvDataset(str(cache_csv()), EVAL_RES, P["padchest_logs"], label_start=3,
                              transform=eval_transform(EVAL_RES))        # # = eval_calibration.predict_set "square"
    assert np.array_equal(ds_c_full.labels, labels)
    zero_idx = _zero_image_indices()
    # # input gate on the 2,000 sample and on the all-zero images
    res_in = {}
    for tag, idx in (("sample", sample), ("all_zero_images", np.array(zero_idx, dtype=np.int64))):
        if len(idx) == 0:
            res_in[tag] = {"images": 0}
            continue
        lo = make_eval_loader(Subset(ds_o_full, idx.tolist()), a.batch_size, a.num_workers)
        lc = make_eval_loader(Subset(ds_c_full, idx.tolist()), a.batch_size, a.num_workers)
        mx, n_same, n_img = 0.0, 0, 0
        for bo, bc in zip(lo, lc):
            assert torch.equal(bo["index"], bc["index"])
            dif = (bo["image"] - bc["image"]).abs().flatten(1).max(dim=1).values
            mx = max(mx, float(dif.max()))
            n_same += int((dif == 0).sum())
            n_img += len(dif)
        res_in[tag] = {"images": n_img, "identical": n_same, "max_abs_diff": mx}
    in_ok = res_in["sample"]["images"] == len(sample) and res_in["sample"]["max_abs_diff"] == 0.0 and \
        res_in["all_zero_images"].get("max_abs_diff", 0.0) == 0.0
    log.summary(f"equiv input gate: {res_in['sample']['identical']}/{res_in['sample']['images']} sample images with "
                f"identical normalised input tensors, max |diff| {res_in['sample']['max_abs_diff']:.3e}; all-zero images "
                f"{res_in['all_zero_images'].get('identical', 0)}/{res_in['all_zero_images']['images']}; PASS {in_ok}")
    # # output gate: released KAD_224, fp16 autocast (as Task 18 equiv), both inputs
    device = torch.device("cuda")
    models, tokenizer, info = ec.load_models(str(t18.run_table()["R0"][0]), device)
    image_encoder, text_encoder, tqn = models
    tf = text_features(text_encoder, tokenizer, queries, 256, device, True)
    out = {}
    for tag, ds in (("original", ds_o_full), ("cache", ds_c_full)):
        dl, ix = [], []
        with torch.no_grad():
            for b in make_eval_loader(Subset(ds, sample.tolist()), a.batch_size, a.num_workers):
                with torch.autocast("cuda", dtype=torch.float16, enabled=True):
                    f, _ = image_encoder(b["image"].to(device, non_blocking=True))
                    lg = tqn(f, tf).float()
                dl.append((lg[..., 1] - lg[..., 0]).cpu())
                ix.append(b["index"])
        assert np.array_equal(torch.cat(ix).numpy(), sample), "subset order changed"   # # Subset keeps dataset index
        out[tag] = torch.cat(dl).numpy().astype(np.float64)
    y = labels[sample]
    p_o, p_c = ec.sigmoid(out["original"]), ec.sigmoid(out["cache"])
    au_o, au_c = [], []
    for k in range(y.shape[1]):
        if y[:, k].min() == y[:, k].max():
            continue
        au_o.append(ec.auroc(y[:, k], p_o[:, k]))
        au_c.append(ec.auroc(y[:, k], p_c[:, k]))
    m_o, m_c = float(np.mean(au_o)), float(np.mean(au_c))
    out_ok = abs(m_c - m_o) < 0.001
    res = {"n": int(len(sample)), "seed": a.seed, "sample_rule": "np.sort(default_rng(0).choice(39053, 2000, "
                                                                 "replace=False)) (Task 18)",
           "input_gate": dict(res_in, passed=bool(in_ok)),
           "output_gate": {"labels_with_both_classes": len(au_o), "macro_auroc_original": m_o, "macro_auroc_cache": m_c,
                           "macro_auroc_diff": m_c - m_o, "max_abs_prob_diff": float(np.abs(p_o - p_c).max()),
                           "max_abs_label_auroc_diff": float(np.max(np.abs(np.array(au_c) - np.array(au_o)))),
                           "passed": bool(out_ok)},
           "accepted": bool(in_ok and out_ok), "seconds": time.perf_counter() - t0}
    write_json(eval_root() / "equivalence224.json", res)
    log.summary(f"equiv output gate: {len(au_o)} labels; macro AUROC original {m_o:.6f} cache {m_c:.6f} diff "
                f"{m_c - m_o:+.2e}; max |p diff| {res['output_gate']['max_abs_prob_diff']:.2e}; PASS {out_ok}; "
                f"ACCEPTED {res['accepted']}; {res['seconds']:.0f} s")
    return 0 if res["accepted"] else 3


def predict_fp32(models, tokenizer, csv_path, queries, device, batch_size, num_workers):
    # # eval_calibration.predict_set without autocast (KAD's test_padchest.py runs in fp32)
    import torch
    from kadwrap.datasets import KadCsvDataset, eval_transform, make_eval_loader
    from kadwrap.zeroshot import text_features
    image_encoder, text_encoder, tqn = models
    ds = KadCsvDataset(str(csv_path), EVAL_RES, P["padchest_logs"], transform=eval_transform(EVAL_RES), label_start=3)
    tf = text_features(text_encoder, tokenizer, queries, 256, device, False)       # # text encoder in fp32 too
    outs, idx_all, lab_all = [], [], []
    t0 = time.perf_counter()
    with torch.no_grad():
        for batch in make_eval_loader(ds, batch_size, num_workers):
            img_feats, _ = image_encoder(batch["image"].to(device, non_blocking=True))
            lg = tqn(img_feats, tf).float()
            outs.append((lg[..., 1] - lg[..., 0]).cpu())
            idx_all.append(batch["index"])
            lab_all.append(batch["label"])
    idx = torch.cat(idx_all).numpy()
    assert np.array_equal(idx, np.arange(len(ds)))
    return (torch.cat(outs).numpy().astype(np.float64), torch.cat(lab_all).numpy().astype(np.float64),
            time.perf_counter() - t0)


def cmd_predict(a, log):
    import torch
    import eval_calibration as ec
    from kadwrap.padchest import kad_padchest_queries
    eq = eval_root() / "equivalence224.json"
    if not eq.is_file() or not json.load(open(eq, encoding="utf-8"))["accepted"]:
        raise RuntimeError("the 224 cache is not accepted (run equiv first)")
    queries = kad_padchest_queries()
    table = t18.run_table()
    for name in a.runs:
        ckpt, src_dir, label = table[name]
        out_dir = eval_root() / name
        with open(src_dir / "metrics.json", encoding="utf-8") as fh:
            src = json.load(fh)
        T = src["temperature"]["T"]
        variants = [("fp16", "pred_padchest.npz", "metrics.json")]
        if name == "R0":
            variants.append(("fp32", "pred_padchest_fp32.npz", "metrics_fp32.json"))
        todo = [v for v in variants if a.overwrite or not (out_dir / v[1]).exists()]
        if not todo:
            log.summary(f"predict [{name}]: outputs exist, skipped")
            continue
        os.makedirs(out_dir, exist_ok=True)
        device = torch.device("cuda")
        models, tokenizer, info = ec.load_models(str(ckpt), device)
        for prec, fname, mname in todo:
            torch.cuda.reset_peak_memory_stats()
            if prec == "fp16":
                dd = {"csv": str(cache_csv()), "label_start": 3, "queries": queries, "transform": "square",
                      "log_dir": P["padchest_logs"]}
                d, labels, secs = ec.predict_set(models, tokenizer, dd, device, a.batch_size, a.num_workers, log)
            else:
                d, labels, secs = predict_fp32(models, tokenizer, cache_csv(), queries, device, a.batch_size,
                                               a.num_workers)
            np.savez(out_dir / fname, d=d.astype(np.float32), labels=labels.astype(np.int8),
                     queries=np.array(queries), uncertain=np.array(False))
            with np.load(out_dir / fname) as z:          # # metrics from the saved float32 arrays (as Tasks 15/18)
                d32, y8 = z["d"].astype(np.float64), z["labels"].astype(np.float64)
            res = {"model": name, "label": label, "precision": prec, "checkpoint": str(ckpt),
                   "checkpoint_epoch": info.get("epoch"),
                   "temperature": dict(src["temperature"], source=str(src_dir / "metrics.json")),
                   "sets": {"padchest": ec.set_metrics(y8, d32, queries, T)}, "seconds": secs,
                   "gpu_peak_alloc_GiB": torch.cuda.max_memory_allocated() / 2 ** 30,
                   "created": datetime.datetime.now().isoformat(timespec="seconds")}
            write_json(out_dir / mname, res)
            m = res["sets"]["padchest"]["macro"]
            log.summary(f"predict [{name} {prec}] padchest: {len(d)} images, {m['labels']} labels, {secs:.0f} s "
                        f"({len(d) / secs:.0f} img/s); AUROC {m['auroc']:.4f} | ECE {m['ece']:.4f} -> T({T:.3f}) "
                        f"{m['ece_T']:.4f} | Brier {m['brier']:.4f} -> T {m['brier_T']:.4f} | AURC {m['aurc']:.4f}")
        del models
        torch.cuda.empty_cache()
    return 0


def r0_block(labels, p, queries, seen_cols, unseen_cols, per_boot):
    from sklearn.metrics import roc_auc_score
    import eval_calibration as ec
    N, K = labels.shape
    n_pos = labels.sum(axis=0).astype(int)
    sk = np.array([roc_auc_score(labels[:, k], p[:, k]) for k in range(K)])          # # KAD's compute_AUCs
    ours = np.array([ec.auroc(labels[:, k], p[:, k]) for k in range(K)])
    big = [k for k in range(K) if n_pos[k] > 50]
    g = {"all": list(range(K)), "seen": seen_cols, "unseen": unseen_cols, "n_gt_50": big,
         "unseen_n_gt_50": [k for k in unseen_cols if n_pos[k] > 50], "seen_n_gt_50": [k for k in seen_cols
                                                                                         if n_pos[k] > 50],
         "all_npos_ge_2": [k for k in range(K) if n_pos[k] >= 2]}
    out = {"sklearn_vs_ec_auroc_max_abs": float(np.max(np.abs(sk - ours))), "groups": {}}
    for gname, cols in g.items():
        out["groups"][gname] = {"classes": len(cols), "macro_auroc": float(np.mean(sk[cols])),
                                "ci95": ci(np.nanmean(per_boot[:, cols], axis=1))}
    ua = sk[unseen_cols]
    ub = np.array([sk[k] for k in unseen_cols if n_pos[k] > 50])
    out.update({"unseen_auc_ge_0.9": int((ua >= 0.9).sum()), "unseen_auc_ge_0.7": int((ua >= 0.7).sum()),
                "unseen_n_gt_50_auc_ge_0.9": int((ub >= 0.9).sum()), "unseen_n_gt_50_auc_ge_0.7": int((ub >= 0.7).sum()),
                "all_auc_ge_0.9": int((sk >= 0.9).sum()), "all_auc_ge_0.7": int((sk >= 0.7).sum())})
    out["paper_classes"] = {}
    for q, (pv, plo, phi) in list(t18.PAPER_CLASSES.items()) + [("pneumothorax", (float("nan"),) * 3)]:
        k = queries.index(q)
        out["paper_classes"][q] = {"ours": float(sk[k]), "ours_ci95": ci(per_boot[:, k]), "paper": pv,
                                   "paper_ci95": [plo, phi], "n_pos": int(n_pos[k]),
                                   "inside_paper_ci": bool(plo <= sk[k] <= phi) if np.isfinite(plo) else None}
    keep = N - (N % t18.KAD_BATCH)                                                     # # KAD drop_last=True
    sk_dl = np.array([roc_auc_score(labels[:keep, k], p[:keep, k]) if labels[:keep, k].min() != labels[:keep, k].max()
                      else np.nan for k in range(K)])
    out["drop_last"] = {"images": int(keep), "dropped": int(N - keep), "macro_auroc": float(np.nanmean(sk_dl)),
                        "classes": int(np.isfinite(sk_dl).sum()),
                        "seen": float(np.nanmean(sk_dl[seen_cols])), "unseen": float(np.nanmean(sk_dl[unseen_cols]))}
    out["per_class_auroc"] = {queries[k]: float(sk[k]) for k in range(K)}
    return out


def cmd_analyze(a, log):
    import eval_calibration as ec
    import prior_shift_eval as pse
    import task16_seed_analysis as ts
    from train_kad import QUERIES_41
    t_start = time.perf_counter()
    root = eval_root()
    table = t18.run_table()
    M, D = {}, {}
    for name in table:
        with open(root / name / "metrics.json", encoding="utf-8") as fh:
            M[name] = json.load(fh)
        with np.load(root / name / "pred_padchest.npz") as z:
            D[name] = {"d": z["d"].astype(np.float64), "labels": z["labels"].astype(np.float64),
                       "queries": [str(q) for q in z["queries"]]}
    with np.load(root / "R0" / "pred_padchest_fp32.npz") as z:
        d_r0_32 = z["d"].astype(np.float64)
        assert np.array_equal(z["labels"].astype(np.float64), D["R0"]["labels"])
    labels, queries = D["R0"]["labels"], D["R0"]["queries"]
    for name in table:
        assert np.array_equal(D[name]["labels"], labels) and D[name]["queries"] == queries
    N, K = labels.shape
    mimic_q = list(QUERIES_41)
    seen = t18.seen_mapping(queries, mimic_q)
    seen_cols = sorted(seen)
    unseen_cols = [k for k in range(K) if k not in seen]
    n_pos = labels.sum(axis=0).astype(int)
    groups = {"all": list(range(K)), "seen": seen_cols, "unseen": unseen_cols,
              "all_npos_ge_2": [k for k in range(K) if n_pos[k] >= 2]}
    res = {"n_images": int(N), "n_labels": int(K), "seen_classes": [queries[k] for k in seen_cols],
           "n_seen": len(seen_cols), "n_unseen": len(unseen_cols), "n_boot": a.n_boot, "boot_seed": a.seed,
           "classes_with_1_positive": [queries[k] for k in range(K) if n_pos[k] == 1],
           "classes_with_0_positive": [queries[k] for k in range(K) if n_pos[k] == 0],
           "class_handling": "all 193 classes have >= 1 positive and >= 1 negative, so every class has an AUROC on "
                             "the full set and is kept in 'all' (KAD protocol). 'all_npos_ge_2' excludes the classes "
                             "with exactly 1 positive (sensitivity). In a bootstrap resample a class with one value only "
                             "is skipped for that resample (Task 16 rule), identically for all models."}
    log.summary(f"analyze: {N} images, {K} classes; seen {len(seen_cols)}, unseen {len(unseen_cols)}; classes with 1 "
                f"positive {len(res['classes_with_1_positive'])}, 0 positives {len(res['classes_with_0_positive'])}")
    T = {name: M[name]["temperature"]["T"] for name in table}
    lab = {name: table[name][2] for name in table}
    probs = {}
    for name in table:
        probs[lab[name]] = (ec.sigmoid(D[name]["d"]), ec.sigmoid(D[name]["d"] / T[name]))
    for arm in ("A", "C"):
        ps = [probs[f"{arm} s{sd}"] for sd in SEEDS]
        probs[f"{arm} ens"] = (np.mean([x[0] for x in ps], axis=0), np.mean([x[1] for x in ps], axis=0))
    probs["R0 fp16"] = probs.pop("R0")
    probs["R0 fp32"] = (ec.sigmoid(d_r0_32), None)

    # # ---------- check: grouped bootstrap reproduces Task 16 (CheXpert test, C - A seed 0) exactly ----------
    t16 = json.load(open(Path(P["kad_runs"]) / "task16_eval" / "task16_analysis.json", encoding="utf-8"))
    pa_ = ec.load_preds(Path(P["kad_runs"]) / "task15_eval" / "A")["chexpert_test"]
    pc_ = ec.load_preds(Path(P["kad_runs"]) / "task15_eval" / "C")["chexpert_test"]
    mods = [(ec.sigmoid(pa_["d"]), ec.sigmoid(pa_["d"] / T["A"])), (ec.sigmoid(pc_["d"]), ec.sigmoid(pc_["d"] / T["C"]))]
    kc = pa_["labels"].shape[1]
    mac, _ = grouped_bootstrap(pa_["labels"], mods, [True, True], [list(range(kc))], a.n_boot, a.seed, a.procs,
                               root / "_boot_tmp_check")
    full = np.arange(pa_["labels"].shape[0])
    pt_ = group_macros(per_class_resample(full, pa_["labels"].T, [m[0].T for m in mods], [m[1].T for m in mods],
                                          [True, True]), [list(range(kc))])
    chk = diff_summary(mac[:, 1, 0] - mac[:, 0, 0], pt_[1, 0] - pt_[0, 0])
    old = t16["bootstrap_per_seed"]["C-A s0/chexpert_test"]
    dev = max(max(abs(old[k][f] - chk[k][f]) for f in ("point", "mean", "share_below_0")) for k in old)
    dev = max(dev, max(abs(old[k]["ci95"][j] - chk[k]["ci95"][j]) for k in old for j in (0, 1)))
    res["check_grouped_bootstrap_reproduces_task16"] = dev
    log.summary(f"check: grouped bootstrap vs Task 16 JSON (C-A s0, chexpert_test): max abs difference {dev:.2e}")
    shutil.rmtree(root / "_boot_tmp_check", ignore_errors=True)
    if not dev <= 1e-12:
        raise AssertionError("grouped bootstrap does not reproduce Task 16")

    # # ---------- the PadChest bootstrap: one pass, all models, all groups ----------
    t0 = time.perf_counter()
    order = list(BOOT_MODELS)
    models = [probs[m] for m in order]
    fullflag = [not m.startswith("R0") for m in order]
    glist = [groups[g] for g in GROUPS]
    tmp = root / "_boot_tmp"
    try:
        mac, keep = grouped_bootstrap(labels, models, fullflag, glist, a.n_boot, a.seed, a.procs, tmp,
                                      keep_per_class=[order.index("R0 fp32"), order.index("R0 fp16")])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    full = np.arange(N)
    point = group_macros(per_class_resample(full, labels.T, [m[0].T for m in models],
                                            [m[1].T if m[1] is not None else None for m in models], fullflag), glist)
    log.summary(f"bootstrap: {a.n_boot} resamples x {len(order)} models x {len(GROUPS)} groups in "
                f"{(time.perf_counter() - t0) / 60:.1f} min ({a.procs} processes)")

    # # ---------- R0 vs the paper, fp32 and fp16 ----------
    res["r0"] = {}
    for tag, mi in (("fp32", 0), ("fp16", 1)):
        res["r0"][tag] = r0_block(labels, probs[f"R0 {tag}"][0], queries, seen_cols, unseen_cols, keep[:, mi, :])
    r32, r16 = res["r0"]["fp32"], res["r0"]["fp16"]
    res["r0_fp32_minus_fp16"] = {
        "macro_all": r32["groups"]["all"]["macro_auroc"] - r16["groups"]["all"]["macro_auroc"],
        "macro_seen": r32["groups"]["seen"]["macro_auroc"] - r16["groups"]["seen"]["macro_auroc"],
        "macro_unseen": r32["groups"]["unseen"]["macro_auroc"] - r16["groups"]["unseen"]["macro_auroc"],
        "max_abs_class_auroc": float(max(abs(r32["per_class_auroc"][q] - r16["per_class_auroc"][q]) for q in queries)),
        "max_abs_prob": float(np.abs(probs["R0 fp32"][0] - probs["R0 fp16"][0]).max()),
        "mean_abs_prob": float(np.abs(probs["R0 fp32"][0] - probs["R0 fp16"][0]).mean()),
        "max_abs_logit": float(np.abs(d_r0_32 - D["R0"]["d"]).max())}
    for tag in ("fp32", "fp16"):
        r = res["r0"][tag]
        gr = r["groups"]
        log.summary(f"R0 {tag}: macro AUROC all {gr['all']['macro_auroc']:.4f} {gr['all']['ci95']} | seen "
                    f"{gr['seen']['macro_auroc']:.4f} | unseen {gr['unseen']['macro_auroc']:.4f} | n>50 "
                    f"({gr['n_gt_50']['classes']}) {gr['n_gt_50']['macro_auroc']:.4f}; unseen AUC>=0.9 "
                    f"{r['unseen_auc_ge_0.9']}, >=0.7 {r['unseen_auc_ge_0.7']} (paper 31 / 111 of 177); drop_last "
                    f"{r['drop_last']['macro_auroc']:.4f}; sklearn check {r['sklearn_vs_ec_auroc_max_abs']:.1e}")
        log.summary(f"R0 {tag} paper classes: " + "; ".join(f"{q} {v['ours']:.3f} (paper {v['paper']:.3f})"
                                                           for q, v in r["paper_classes"].items()))
    log.summary(f"R0 fp32 - fp16: macro all {res['r0_fp32_minus_fp16']['macro_all']:+.2e}, max |p diff| "
                f"{res['r0_fp32_minus_fp16']['max_abs_prob']:.2e}")

    # # ---------- table of all runs: all / seen / unseen ----------
    res["runs"] = {lab[n]: {"folder": str(root / n), "T": T[n]} for n in table}
    res["table"] = {}
    tab_models = ["R0 fp16", "A s0", "A s1", "A s2", "C s0", "C s1", "C s2", "C03 s0", "A ens", "C ens"]
    devs = 0.0
    for m in tab_models:
        p, pt = probs[m]
        res["table"][m], _ = group_table(labels, p, pt, groups)
        name = {v: k for k, v in lab.items()}.get(m if m != "R0 fp16" else "R0")
        if name is not None:
            mac_old = M[name]["sets"]["padchest"]["macro"]
            devs = max(devs, max(abs(mac_old[k] - res["table"][m]["all"][k]) for k in GROUP_KEYS))
    res["check_table_vs_metrics_json"] = devs
    log.summary(f"check: table 'all' vs metrics.json macro (8 runs): max abs diff {devs:.2e}")
    for m in tab_models:
        r = res["table"][m]
        log.summary(f"table {m}: AUROC all {r['all']['auroc']:.4f} seen {r['seen']['auroc']:.4f} unseen "
                    f"{r['unseen']['auroc']:.4f} | ECE {r['all']['ece']:.4f} -> T {r['all']['ece_T']:.4f} | Brier "
                    f"{r['all']['brier']:.4f} -> T {r['all']['brier_T']:.4f} | AURC {r['all']['aurc']:.4f}")

    # # ---------- seed-paired differences ----------
    res["paired_diff"], res["seed_stats"], res["c03_minus_a_s0"] = {}, {}, {}
    for g in GROUPS:
        res["paired_diff"][g] = {k: ts.sign_consistency(np.array([res["table"][f"C s{sd}"][g][k]
                                                                  - res["table"][f"A s{sd}"][g][k] for sd in SEEDS]))
                                 for k in GROUP_KEYS}
        res["seed_stats"][g] = {arm: {k: ts.seed_stats([res["table"][f"{arm} s{sd}"][g][k] for sd in SEEDS])
                                      for k in GROUP_KEYS} for arm in ("A", "C")}
        res["c03_minus_a_s0"][g] = {k: res["table"]["C03 s0"][g][k] - res["table"]["A s0"][g][k] for k in GROUP_KEYS}
        pdf = res["paired_diff"][g]
        log.summary(f"C-A per seed ({g}): AUROC {[round(x, 4) for x in pdf['auroc']['diffs']]} same sign "
                    f"{pdf['auroc']['same_sign_all']}; ECE {[round(x, 4) for x in pdf['ece']['diffs']]}; Brier "
                    f"{[round(x, 4) for x in pdf['brier']['diffs']]}")

    # # ---------- bootstrap summaries ----------
    res["bootstrap"] = {}
    for cname, base, arm in COMPARISONS:
        ib, ia = order.index(base), order.index(arm)
        for gi, g in enumerate(GROUPS):
            r = diff_summary(mac[:, ia, gi, :] - mac[:, ib, gi, :], point[ia, gi, :] - point[ib, gi, :])
            res["bootstrap"][f"{cname}/{g}"] = r
            if g != "all_npos_ge_2":
                log.summary(f"bootstrap {cname} {g}: {pse.boot_line(r)}")

    # # ---------- Task 17 V1 on the 16 matched classes ----------
    res["v1"] = {"matched_classes": {queries[k]: mimic_q[j] for k, j in seen.items()}, "models": {}}
    mimic = {}
    for name in table:
        _, src_dir, lbl = table[name]
        if lbl.startswith(("A ", "C ")):
            pm = ec.load_preds(src_dir)["mimic_test"]
            assert pm["queries"] == mimic_q
            mimic[lbl] = ec.sigmoid(pm["d"])
    for arm in ("A", "C"):
        mimic[f"{arm} ens"] = np.mean([mimic[f"{arm} s{sd}"] for sd in SEEDS], axis=0)
    for lbl in [f"{arm} s{sd}" for arm in ("A", "C") for sd in SEEDS] + ["A ens", "C ens"]:
        p0 = probs[lbl][0]
        z = pse.logit(p0) if lbl.endswith("ens") else D[[k for k in table if lab[k] == lbl][0]]["d"]
        pi_s = mimic[lbl].mean(axis=0)
        p1 = p0.copy()
        em = {}
        for k, j in seen.items():
            pt, it, okc = pse.em_prior(z[:, k], float(pi_s[j]))
            p1[:, k] = ec.sigmoid(z[:, k] + pse.prior_shift_logit(float(pi_s[j]), pt))
            em[queries[k]] = {"pi_s": float(pi_s[j]), "pi_t_em": pt, "true_prev": float(labels[:, k].mean()),
                              "iterations": it, "converged": okc}
        _, m0 = pse.set_point(labels, p0, seen_cols)
        _, m1 = pse.set_point(labels, p1, seen_cols)
        res["v1"]["models"][lbl] = {
            "V0": m0, "V1": m1, "em": em,
            "em_abs_err_mean": float(np.mean([abs(e["pi_t_em"] - e["true_prev"]) for e in em.values()])),
            "pi_s_abs_err_mean": float(np.mean([abs(e["pi_s"] - e["true_prev"]) for e in em.values()])),
            "collapsed_below_0.001": int(sum(e["pi_t_em"] < 1e-3 for e in em.values())),
            "not_converged": int(sum(not e["converged"] for e in em.values()))}
        log.summary(f"V1 {lbl} ({m0['labels']} matched classes): ECE {m0['ece']:.4f} -> {m1['ece']:.4f} | Brier "
                    f"{m0['brier']:.4f} -> {m1['brier']:.4f} | AUROC {m0['auroc']:.4f} -> {m1['auroc']:.4f}; prior "
                    f"error {res['v1']['models'][lbl]['pi_s_abs_err_mean']:.4f} -> "
                    f"{res['v1']['models'][lbl]['em_abs_err_mean']:.4f}")
    out = root / "task20_analysis.json"
    write_json(out, res)
    log.summary(f"written {out.name}; {(time.perf_counter() - t_start) / 60:.1f} min")
    return 0


# ============================== main ==============================

def main(argv=None):
    ap = argparse.ArgumentParser(description="Task 20 PadChest 224 cache and evaluation (aggregates only).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("cache", "equiv", "predict", "analyze"):
        s = sub.add_parser(name)
        s.add_argument("--log-dir", default=P["physionet_logs"] if name == "analyze" else P["padchest_logs"])
        if name == "cache":
            s.add_argument("--workers", type=int, default=6)
            s.add_argument("--limit", type=int, default=0)
            s.add_argument("--overwrite-csv", action="store_true")
        if name in ("equiv", "predict"):
            s.add_argument("--batch-size", type=int, default=64)
            s.add_argument("--num-workers", type=int, default=6)
        if name == "equiv":
            s.add_argument("--n", type=int, default=N_EQUIV)
            s.add_argument("--seed", type=int, default=0)
        if name == "predict":
            s.add_argument("--runs", nargs="+", default=list(t18.run_table()))
            s.add_argument("--overwrite", action="store_true")
        if name == "analyze":
            s.add_argument("--n-boot", type=int, default=1000)
            s.add_argument("--seed", type=int, default=0)
            s.add_argument("--procs", type=int, default=8)
    a = ap.parse_args(argv)
    for p in (str(eval_root()), str(derived_dir()), str(cache_dir())):
        if is_inside(p, REPO_ROOT) or is_inside(p, P["physionet"]):
            summary("REFUSED: output folders must be outside the repository and the PhysioNet folder")
            return 1
    log = Log(a.log_dir, a.cmd)
    log.summary("full log opened in the log folder")
    old = sys.stdout, sys.stderr
    sys.stdout = sys.stderr = log.fh
    try:
        return {"cache": cmd_cache, "equiv": cmd_equiv, "predict": cmd_predict, "analyze": cmd_analyze}[a.cmd](a, log)
    except BaseException as err:  # noqa: BLE001
        log.info(traceback.format_exc())
        log.summary(f"FAILED {type(err).__name__} (traceback in the log file only)")
        return 1
    finally:
        sys.stdout, sys.stderr = old
        log.fh.close()


if __name__ == "__main__":
    sys.exit(main())
