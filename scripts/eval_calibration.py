# Task 15 step 2: zero-shot calibration and selective-prediction evaluation of a KAD checkpoint.
#
# Subcommands
#   predict   run one checkpoint (released KAD weights or a train_kad.py last.pt) over every evaluation set, save the
#             per-sample logit differences + labels (OUTSIDE the repository, under <out>\<model>\), then compute the
#             metrics below and write <out>\<model>\metrics.json (aggregates only).
#   metrics   recompute metrics.json from saved predictions (no GPU).
#   compare   paired bootstrap of arm B and arm C against arm A on CheXpert test and NIH test (1000 resamples,
#             seed 0): mean difference and 95 % percentile CI for macro AUROC, ECE and Brier.
#
# Metrics, per label and macro (unweighted mean over labels with both classes present):
#   AUROC; ECE (15 equal-width bins on the positive-class probability p, sum_b n_b/N |mean(y)_b - mean(p)_b|);
#   Brier (mean (p - y)^2); ECE and Brier after temperature scaling with ONE temperature per model, fitted on NIH
#   val5000 (binary NLL over all 14 labels; never on a test set); selective prediction with confidence
#   max(p, 1 - p) and per-sample risk (p - y)^2: AURC (mean selective risk over coverages k/N, k = 1..N) and the
#   selective Brier at 50 / 70 / 90 % coverage. MIMIC test split only: mean p for entries labelled 1, -1 and 0.
#   On MIMIC the binary metrics use the entries labelled 0 or 1; -1 entries are excluded there (they enter only
#   the mean-p table).
#
# Model output: KAD's TQN gives 2 logits per (image, query); p = softmax(.)[1] = sigmoid(d) with d = logit_1 -
#   logit_0, so temperature scaling uses sigmoid(d / T). Same forward pass as kadwrap.zeroshot.predict (eval mode,
#   fp16 autocast), same transforms as Task 14 validation: square Resize([224, 224]) bicubic for CheXpert and MIMIC
#   (the MIMIC 512-px copy is not square), KAD's ChestX-ray14 test transform Resize(224) for NIH.
#
# DATA PROTECTION: the console gets only "SUMMARY ..." lines with aggregate numbers. The full log goes to
# <physionet>\_logs\ (this script reads the MIMIC test split). Per-sample arrays are written only under --out
# (default <kad_runs>\task15_eval), never inside the repository. Run it teed and filtered as in RUN_TRAINING.md.
#
# Usage:
#   python -I scripts/eval_calibration.py predict --name R0 --checkpoint <kad_224>\best_valid.pt
#   python -I scripts/eval_calibration.py predict --name A  --checkpoint <kad_runs>\task15_armA\last.pt
#   python -I scripts/eval_calibration.py metrics --name A
#   python -I scripts/eval_calibration.py compare --base A --arms B C
import argparse
import datetime
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(1, str(Path(__file__).resolve().parent))      # # train_kad (QUERIES_41); -I drops the script dir
import kadwrap  # noqa: E402,F401  (first: offline env + stubs)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from kadwrap.paths import P, REPO_ROOT, is_inside  # noqa: E402
from kadwrap.runlog import RunLog  # noqa: E402

CHEX_Q = ["atelectasis", "cardiomegaly", "consolidation", "edema", "pleural effusion"]
CHEX_COLS = [13, 7, 11, 10, 15]
NIH_Q = ["atelectasis", "cardiomegaly", "pleural effusion", "infiltration", "lung mass", "lung nodule", "pneumonia",
         "pneumothorax", "consolidation", "edema", "emphysema", "fibrosis", "pleural thicken", "hernia"]
N_BINS = 15
COVERAGES = (0.5, 0.7, 0.9)
GiB = 2 ** 30


def eval_sets(mimic_test_csv):
    # # name -> dataset definition. MIMIC: file A layout (column 0 path, 41 labels 1/0/-1 from column 1)
    from train_kad import QUERIES_41
    return {
        "chexpert_test": {"csv": os.path.join(P["chexpert_derived"], "kad_test_chexpert_v2.csv"), "label_cols": CHEX_COLS,
                          "queries": CHEX_Q, "transform": "square", "log_dir": P["chexpert_logs"]},
        "chexpert_val": {"csv": os.path.join(P["chexpert_derived"], "kad_val_chexpert_v2.csv"), "label_cols": CHEX_COLS,
                         "queries": CHEX_Q, "transform": "square", "log_dir": P["chexpert_logs"]},
        "nih_test": {"csv": os.path.join(P["nih_derived"], "kad_test_official_v2.csv"), "label_start": 3,
                     "queries": NIH_Q, "transform": "shorter_side", "log_dir": P["nih_logs"]},
        "nih_val5000": {"csv": P["nih_val5000"], "label_start": 3, "queries": NIH_Q, "transform": "shorter_side",
                        "log_dir": P["nih_logs"]},
        "mimic_test": {"csv": mimic_test_csv, "label_start": 1, "queries": list(QUERIES_41), "transform": "square",
                       "log_dir": P["physionet_logs"], "uncertain": True},
    }


# ============================== metrics (pure numpy; tested on synthetic arrays) ==============================

def sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * np.asarray(x, dtype=np.float64)))


def auroc(y, s):
    # # Mann-Whitney AUROC with average ranks for ties (= sklearn roc_auc_score); nan if one class is missing
    from scipy.stats import rankdata
    y = np.asarray(y) > 0.5
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def ece(y, p, n_bins=N_BINS):
    # # equal-width bins on p in [0, 1]; bin i = [i/n, (i+1)/n), the last bin includes 1.0
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    b = np.minimum((p * n_bins).astype(np.int64), n_bins - 1)
    sp = np.bincount(b, weights=p, minlength=n_bins)
    sy = np.bincount(b, weights=y, minlength=n_bins)
    return float(np.abs(sy - sp).sum() / len(p))


def brier(y, p):
    return float(np.mean((np.asarray(p, dtype=np.float64) - np.asarray(y, dtype=np.float64)) ** 2))


def selective(y, p, coverages=COVERAGES):
    # # confidence max(p, 1-p), risk (p - y)^2; sorted by confidence (descending, stable). Selective risk at
    # # coverage k/N = mean risk of the k most confident samples. AURC = mean over k = 1..N.
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    conf = np.maximum(p, 1.0 - p)
    order = np.argsort(-conf, kind="stable")
    risk = (p[order] - y[order]) ** 2
    n = len(risk)
    sel = np.cumsum(risk) / np.arange(1, n + 1)
    out = {"aurc": float(sel.mean())}
    for c in coverages:
        k = max(1, int(math.ceil(c * n)))
        out[f"brier@{int(round(c * 100))}"] = float(sel[k - 1])
    return out


def fit_temperature(d, y):
    # # one temperature T > 0 minimising the mean binary NLL of sigmoid(d / T) over all given entries
    from scipy.optimize import minimize_scalar
    d = np.asarray(d, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()

    def nll(log_t):
        z = d / math.exp(log_t)
        # # -[y log s(z) + (1-y) log(1 - s(z))] = softplus(z) - y z, stable form
        return float(np.mean(np.logaddexp(0.0, z) - y * z))

    r = minimize_scalar(nll, bounds=(math.log(0.05), math.log(20.0)), method="bounded",
                        options={"xatol": 1e-6, "maxiter": 500})
    return float(math.exp(r.x)), float(r.fun), nll(0.0)


def label_metrics(y, d, temperature):
    # # per-label dict for binary entries (y in {0, 1})
    p = sigmoid(d)
    pt = sigmoid(d / temperature)
    out = {"n": int(len(y)), "n_pos": int((y > 0.5).sum()), "auroc": auroc(y, p), "ece": ece(y, p),
           "brier": brier(y, p), "ece_T": ece(y, pt), "brier_T": brier(y, pt)}
    s = selective(y, p)
    st = selective(y, pt)
    out.update(s)
    out.update({f"{k}_T": v for k, v in st.items()})
    return out


METRIC_KEYS = ("auroc", "ece", "brier", "ece_T", "brier_T", "aurc", "brier@50", "brier@70", "brier@90", "aurc_T",
               "brier@50_T", "brier@70_T", "brier@90_T")


def set_metrics(labels, d, queries, temperature, uncertain=False):
    # # labels (N, K) in {1, 0} (and -1 if uncertain); d (N, K) logit differences
    per = {}
    for k, q in enumerate(queries):
        y = labels[:, k]
        m = (y == 0) | (y == 1)
        if m.sum() == 0 or len(np.unique(y[m])) < 2:
            per[q] = {"n": int(m.sum()), "n_pos": int((y[m] == 1).sum()), "skipped": "one class only"}
            continue
        per[q] = label_metrics(y[m], d[m, k], temperature)
    valid = [v for v in per.values() if "skipped" not in v]
    macro = {k: float(np.mean([v[k] for v in valid])) for k in METRIC_KEYS}
    macro["labels"] = len(valid)
    out = {"n_images": int(labels.shape[0]), "per_label": per, "macro": macro}
    if uncertain:
        out["mean_p_by_label_value"] = mean_p_by_value(labels, d, queries, temperature)
    return out


def mean_p_by_value(labels, d, queries, temperature):
    # # MIMIC: mean predicted probability of the entries labelled 1, -1, 0 (per label + macro over the labels that
    # # have all three values); ordering check positive > uncertain > negative
    p = sigmoid(d)
    per, full = {}, []
    for k, q in enumerate(queries):
        y = labels[:, k]
        row = {}
        for v, name in ((1, "pos"), (-1, "unc"), (0, "neg")):
            m = y == v
            row[f"n_{name}"] = int(m.sum())
            row[f"p_{name}"] = float(p[m, k].mean()) if m.any() else float("nan")
        row["ordered"] = bool(row["n_pos"] and row["n_unc"] and row["n_neg"]
                              and row["p_pos"] > row["p_unc"] > row["p_neg"])
        per[q] = row
        if row["n_pos"] and row["n_unc"] and row["n_neg"]:
            full.append(row)
    macro = {f"p_{n}": float(np.mean([r[f"p_{n}"] for r in full])) if full else float("nan")
             for n in ("pos", "unc", "neg")}
    macro.update({"labels_with_all_three": len(full), "labels_ordered": int(sum(r["ordered"] for r in full)),
                  "macro_ordered": bool(full and macro["p_pos"] > macro["p_unc"] > macro["p_neg"])})
    # # pooled over all entries (micro), for reference
    flat_y, flat_p = labels.ravel(), p.ravel()
    macro.update({f"micro_p_{n}": float(flat_p[flat_y == v].mean()) if (flat_y == v).any() else float("nan")
                  for v, n in ((1, "pos"), (-1, "unc"), (0, "neg"))})
    return {"per_label": per, "macro": macro}


def all_metrics(preds, model_name):
    # # preds: {set: {"d": (N, K), "labels": (N, K), "queries": [...], "uncertain": bool}}
    tv = preds["nih_val5000"]
    t, nll_t, nll_1 = fit_temperature(tv["d"], tv["labels"])
    res = {"model": model_name, "temperature": {"T": t, "fitted_on": "nih_val5000 (14 labels, binary NLL)",
                                                "nll_at_T": nll_t, "nll_at_1": nll_1},
           "sets": {}}
    for name, pr in preds.items():
        res["sets"][name] = set_metrics(pr["labels"], pr["d"], pr["queries"], t, pr.get("uncertain", False))
    return res


# ============================== bootstrap ==============================

def macro_on(idx, labels, d, temperature):
    # # macro AUROC / ECE / Brier / ECE_T on a resample (labels with both classes in the resample)
    a, e, b, et = [], [], [], []
    for k in range(labels.shape[1]):
        y = labels[idx, k]
        if y.min() == y.max():
            continue
        dd = d[idx, k]
        p = sigmoid(dd)
        a.append(auroc(y, p))
        e.append(ece(y, p))
        b.append(brier(y, p))
        et.append(ece(y, sigmoid(dd / temperature)))
    return np.array([np.mean(a), np.mean(e), np.mean(b), np.mean(et)])


def paired_bootstrap(labels, d_base, d_arm, t_base, t_arm, n_boot=1000, seed=0):
    # # the same image resample for both models; returns mean difference (arm - base) and percentile 95 % CI
    rng = np.random.default_rng(seed)
    n = labels.shape[0]
    diffs = np.empty((n_boot, 4))
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[i] = macro_on(idx, labels, d_arm, t_arm) - macro_on(idx, labels, d_base, t_base)
    full = np.arange(n)
    point = macro_on(full, labels, d_arm, t_arm) - macro_on(full, labels, d_base, t_base)
    out = {}
    for j, k in enumerate(("auroc", "ece", "brier", "ece_T")):
        out[k] = {"point": float(point[j]), "mean": float(diffs[:, j].mean()),
                  "ci95": [float(np.percentile(diffs[:, j], 2.5)), float(np.percentile(diffs[:, j], 97.5))],
                  "share_below_0": float((diffs[:, j] < 0).mean())}
    return out


# ============================== inference ==============================

def predict_set(models, tokenizer, ds_def, device, batch_size, num_workers, log):
    import torch
    from kadwrap.datasets import KadCsvDataset, eval_transform, kad_cxr14_test_transform, make_eval_loader
    from kadwrap.zeroshot import text_features
    image_encoder, text_encoder, tqn = models
    tf_img = kad_cxr14_test_transform(224) if ds_def["transform"] == "shorter_side" else eval_transform(224)
    ds = KadCsvDataset(ds_def["csv"], 224, ds_def["log_dir"], transform=tf_img, label_cols=ds_def.get("label_cols"),
                       label_start=ds_def.get("label_start", 3))
    assert ds.labels.shape[1] == len(ds_def["queries"]), "label columns and queries differ in number"
    tf = text_features(text_encoder, tokenizer, ds_def["queries"], 256, device, True)
    loader = make_eval_loader(ds, batch_size, num_workers)
    ds_out, idx_all, lab_all = [], [], []
    t0 = time.perf_counter()
    with torch.no_grad():
        for batch in loader:
            with torch.autocast("cuda", dtype=torch.float16, enabled=True):
                img_feats, _ = image_encoder(batch["image"].to(device, non_blocking=True))
                logits = tqn(img_feats, tf)
            lg = logits.float()
            ds_out.append((lg[..., 1] - lg[..., 0]).cpu())
            idx_all.append(batch["index"])
            lab_all.append(batch["label"])
    d = torch.cat(ds_out).numpy().astype(np.float64)
    idx = torch.cat(idx_all).numpy()
    labels = torch.cat(lab_all).numpy().astype(np.float64)
    assert len(idx) == len(ds) and np.array_equal(idx, np.arange(len(idx))), "not every image was evaluated in order"
    return d, labels, time.perf_counter() - t0


def load_models(checkpoint, device):
    from kadwrap.kad_models import build_kad, load_kad_checkpoint, load_tokenizer
    image_encoder, text_encoder, tqn = build_kad(224, P["med_kebert"], device)
    info = load_kad_checkpoint(image_encoder, text_encoder, tqn, checkpoint)
    for m in (image_encoder, text_encoder, tqn):
        m.eval()
    return (image_encoder, text_encoder, tqn), load_tokenizer(P["med_kebert"]), info


def save_preds(model_dir, preds):
    for name, pr in preds.items():
        np.savez(model_dir / f"pred_{name}.npz", d=pr["d"].astype(np.float32), labels=pr["labels"].astype(np.int8),
                 queries=np.array(pr["queries"]), uncertain=np.array(bool(pr.get("uncertain", False))))


def load_preds(model_dir):
    preds = {}
    for f in sorted(model_dir.glob("pred_*.npz")):
        with np.load(f) as z:                        # # closes the file (Windows cannot delete open files)
            preds[f.stem[5:]] = {"d": z["d"].astype(np.float64), "labels": z["labels"].astype(np.float64),
                                 "queries": [str(q) for q in z["queries"]], "uncertain": bool(z["uncertain"])}
    return preds


def summarise(res, log):
    log.summary(f"[{res['model']}] temperature T = {res['temperature']['T']:.4f} (fitted on NIH val5000; NLL "
                f"{res['temperature']['nll_at_1']:.4f} -> {res['temperature']['nll_at_T']:.4f})")
    for name, s in res["sets"].items():
        m = s["macro"]
        log.summary(f"[{res['model']}] {name} (n {s['n_images']}, {m['labels']} labels): AUROC {m['auroc']:.4f} | ECE "
                    f"{m['ece']:.4f} -> T {m['ece_T']:.4f} | Brier {m['brier']:.4f} -> T {m['brier_T']:.4f} | AURC "
                    f"{m['aurc']:.4f} | Brier@50/70/90 {m['brier@50']:.4f}/{m['brier@70']:.4f}/{m['brier@90']:.4f}")
        if "mean_p_by_label_value" in s:
            mp = s["mean_p_by_label_value"]["macro"]
            log.summary(f"[{res['model']}] {name} mean p (macro over {mp['labels_with_all_three']} labels with 1/-1/0): "
                        f"pos {mp['p_pos']:.4f} | unc {mp['p_unc']:.4f} | neg {mp['p_neg']:.4f}; ordered labels "
                        f"{mp['labels_ordered']}/{mp['labels_with_all_three']}")


# ============================== subcommands ==============================

def cmd_predict(a, log):
    import torch
    out_dir = Path(a.out) / a.name
    if out_dir.exists() and any(out_dir.glob("pred_*.npz")) and not a.overwrite:
        raise FileExistsError("predictions for this model name exist; use a new --name (or --overwrite)")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()
    models, tokenizer, info = load_models(a.checkpoint, device)
    log.summary(f"[{a.name}] checkpoint loaded (epoch {info.get('epoch')}); sets {a.sets}")
    defs = eval_sets(a.mimic_test_csv)
    if a.set_defs:                                     # # tests: synthetic dataset definitions
        defs = json.load(open(a.set_defs, encoding="utf-8"))
    preds = {}
    for name in a.sets:
        dd = defs[name]
        d, labels, secs = predict_set(models, tokenizer, dd, device, a.batch_size, a.num_workers, log)
        preds[name] = {"d": d, "labels": labels, "queries": dd["queries"], "uncertain": dd.get("uncertain", False)}
        log.summary(f"[{a.name}] {name}: {len(d)} images, {d.shape[1]} labels, {secs:.1f} s ({len(d) / secs:.1f} img/s)")
    save_preds(out_dir, preds)
    gpu = {"peak_alloc_GiB": torch.cuda.max_memory_allocated() / GiB,
           "peak_reserved_GiB": torch.cuda.max_memory_reserved() / GiB}
    res = all_metrics(load_preds(out_dir), a.name)     # # metrics from the saved (float32) arrays: reproducible
    res.update({"checkpoint_epoch": info.get("epoch"), "gpu": gpu,
                "created": datetime.datetime.now().isoformat(timespec="seconds")})
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    summarise(res, log)
    log.summary(f"[{a.name}] GPU peak {gpu['peak_alloc_GiB']:.2f}/{gpu['peak_reserved_GiB']:.2f} GiB; "
                f"metrics.json written")
    return 0


def cmd_metrics(a, log):
    out_dir = Path(a.out) / a.name
    res = all_metrics(load_preds(out_dir), a.name)
    old = out_dir / "metrics.json"
    if old.is_file():
        prev = json.load(open(old, encoding="utf-8"))
        res.update({k: prev[k] for k in ("checkpoint_epoch", "gpu") if k in prev})
    res["created"] = datetime.datetime.now().isoformat(timespec="seconds")
    with open(old, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    summarise(res, log)
    return 0


def cmd_compare(a, log):
    root = Path(a.out)
    base = load_preds(root / a.base)
    t_base = json.load(open(root / a.base / "metrics.json", encoding="utf-8"))["temperature"]["T"]
    res = {"base": a.base, "n_boot": a.n_boot, "seed": a.seed, "metrics": "macro over labels; difference = arm - base",
           "comparisons": {}}
    for arm in a.arms:
        pa = load_preds(root / arm)
        t_arm = json.load(open(root / arm / "metrics.json", encoding="utf-8"))["temperature"]["T"]
        for name in a.sets:
            assert np.array_equal(base[name]["labels"], pa[name]["labels"]), "label arrays differ between models"
            t0 = time.perf_counter()
            r = paired_bootstrap(base[name]["labels"], base[name]["d"], pa[name]["d"], t_base, t_arm, a.n_boot, a.seed)
            res["comparisons"][f"{arm}-{a.base}/{name}"] = r
            log.summary(f"{arm}-{a.base} {name}: " + " | ".join(
                f"{k} {v['mean']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]" for k, v in r.items())
                + f" ({time.perf_counter() - t0:.0f} s)")
    out = root / f"bootstrap_{a.base}_vs_{'_'.join(a.arms)}.json"
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    log.summary(f"bootstrap written: {out.name}")
    return 0


def main():
    ap = argparse.ArgumentParser(description="KAD calibration + selective prediction evaluation (Task 15).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("predict", "metrics", "compare"):
        s = sub.add_parser(name)
        s.add_argument("--out", default=os.path.join(P["kad_runs"], "task15_eval"))
        s.add_argument("--log-dir", default=P["physionet_logs"])
        if name in ("predict", "metrics"):
            s.add_argument("--name", required=True)
        if name == "predict":
            s.add_argument("--checkpoint", required=True)
            s.add_argument("--sets", nargs="+", default=["nih_val5000", "chexpert_test", "chexpert_val", "nih_test",
                                                         "mimic_test"])
            s.add_argument("--mimic-test-csv",
                           default=os.path.join(P["kad_build"], "v2_testsplit", "fg_radgraph_metric.csv"))
            s.add_argument("--batch-size", type=int, default=64)
            s.add_argument("--num-workers", type=int, default=4)
            s.add_argument("--overwrite", action="store_true")
            s.add_argument("--set-defs", default=None, help="# JSON with dataset definitions (tests only)")
        if name == "compare":
            s.add_argument("--base", default="A")
            s.add_argument("--arms", nargs="+", default=["B", "C"])
            s.add_argument("--sets", nargs="+", default=["chexpert_test", "nih_test"])
            s.add_argument("--n-boot", type=int, default=1000)
            s.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    for p in (a.out, a.log_dir):
        if is_inside(p, REPO_ROOT):
            print("SUMMARY REFUSED: --out and --log-dir must be outside the repository")
            return 1
    if is_inside(a.out, P["physionet"]):
        print("SUMMARY REFUSED: --out must be outside the PhysioNet folder (it is a run folder)")
        return 1
    os.makedirs(a.log_dir, exist_ok=True)
    tag = a.name if hasattr(a, "name") else a.base
    log = RunLog(Path(a.log_dir) / f"eval_calibration_{a.cmd}_{tag}_{datetime.datetime.now():%Y%m%d_%H%M%S}.log")
    log.summary(f"full log: {log.path}")
    try:
        return {"predict": cmd_predict, "metrics": cmd_metrics, "compare": cmd_compare}[a.cmd](a, log)
    except BaseException as err:  # noqa: BLE001
        log.info(traceback.format_exc())
        log.summary(f"FAILED {type(err).__name__} (traceback in the log file only)")
        return 1
    finally:
        log.close()


if __name__ == "__main__":
    sys.exit(main())
