# Task 16: seed robustness and q-dose analysis of the uncertainty pilot. Reads ONLY saved predictions and metrics
# (pred_*.npz, metrics.json written by scripts/eval_calibration.py) and writes one aggregate JSON. No GPU, no images.
#
#   1. per run (A s0/s1/s2, C s0/s1/s2, C03 s0): macro AUROC, ECE, ECE after T, Brier, Brier after T, AURC and the
#      selective Brier at 50/70/90 % coverage on CheXpert test and NIH test (copied from each metrics.json);
#   2. mean and sample standard deviation (ddof 1) over the 3 seeds for A and for C;
#   3. seed-paired differences C - A for seeds 0, 1, 2 and whether the sign is the same in all three;
#   4. paired bootstrap (1000 image resamples, seed 0) of C - A
#        a) per seed, exactly as Task 15 (eval_calibration.paired_bootstrap, each model with its own T), and
#        b) for the 3-seed ENSEMBLE of each arm: p_arm = mean over seeds of sigmoid(d_s) (probability mean); after
#           temperature scaling p_arm_T = mean over seeds of sigmoid(d_s / T_s) (each seed with its own T);
#   5. C03 (soft q 0.3, seed 0) against A s0 and C s0: values, differences, seed-paired bootstrap; MIMIC test mean p
#      for entries labelled 1 / -1 / 0 (macro, micro and the "aspiration" label line) for every run.
# The probability-based bootstrap used for 4b and 5 also covers AURC; on single models it reproduces
# eval_calibration.paired_bootstrap exactly (checked at run time against the Task 15 bootstrap JSON).
#
# DATA PROTECTION: aggregates only. The predictions are per-sample arrays under <RUNS_ROOT> (they contain test labels
# derived from MIMIC); this script never prints rows. Run it teed to <physionet>\_logs\ and filter for SUMMARY.
#
# Usage: python -I scripts/task16_seed_analysis.py [--t15 <runs>\task15_eval] [--t16 <runs>\task16_eval]
#            [--n-boot 1000] [--seed 0]
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(1, str(Path(__file__).resolve().parent))
import kadwrap  # noqa: E402,F401
import numpy as np  # noqa: E402

import eval_calibration as ec  # noqa: E402
from kadwrap.paths import P, REPO_ROOT, is_inside  # noqa: E402

SETS = ("chexpert_test", "nih_test")
TABLE_KEYS = ("auroc", "ece", "ece_T", "brier", "brier_T", "aurc", "brier@50", "brier@70", "brier@90")
BOOT_KEYS = ("auroc", "ece", "brier", "ece_T", "aurc")
SEEDS = (0, 1, 2)


def summary(msg):
    print(f"SUMMARY {msg}", flush=True)


# ============================== metrics on probabilities (pure numpy) ==============================

def macro_p(idx, labels, p, p_t, with_aurc=True):
    # # macro over labels with both classes in the resample: AUROC, ECE, Brier, ECE after T, AURC.
    # # Same label filter and same per-label functions as eval_calibration.macro_on.
    a, e, b, et, r = [], [], [], [], []
    for k in range(labels.shape[1]):
        y = labels[idx, k]
        if y.min() == y.max():
            continue
        pk = p[idx, k]
        a.append(ec.auroc(y, pk))
        e.append(ec.ece(y, pk))
        b.append(ec.brier(y, pk))
        et.append(ec.ece(y, p_t[idx, k]))
        r.append(ec.selective(y, pk, ())["aurc"] if with_aurc else 0.0)
    return np.array([np.mean(a), np.mean(e), np.mean(b), np.mean(et), np.mean(r)])


def bootstrap_p(labels, p_base, pt_base, p_arm, pt_arm, n_boot=1000, seed=0, with_aurc=True):
    # # identical resampling scheme to eval_calibration.paired_bootstrap (same rng calls in the same order)
    rng = np.random.default_rng(seed)
    n = labels.shape[0]
    diffs = np.empty((n_boot, len(BOOT_KEYS)))
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[i] = macro_p(idx, labels, p_arm, pt_arm, with_aurc) - macro_p(idx, labels, p_base, pt_base, with_aurc)
    full = np.arange(n)
    point = macro_p(full, labels, p_arm, pt_arm, with_aurc) - macro_p(full, labels, p_base, pt_base, with_aurc)
    out = {}
    for j, k in enumerate(BOOT_KEYS):
        if k == "aurc" and not with_aurc:
            continue
        out[k] = {"point": float(point[j]), "mean": float(diffs[:, j].mean()),
                  "ci95": [float(np.percentile(diffs[:, j], 2.5)), float(np.percentile(diffs[:, j], 97.5))],
                  "share_below_0": float((diffs[:, j] < 0).mean())}
    return out


def macro_full(labels, p, p_t):
    # # point metrics of a probability matrix (used for the ensembles), keys as in TABLE_KEYS
    vals = {k: [] for k in TABLE_KEYS}
    for k in range(labels.shape[1]):
        y = labels[:, k]
        if y.min() == y.max():
            continue
        s = ec.selective(y, p[:, k])
        vals["auroc"].append(ec.auroc(y, p[:, k]))
        vals["ece"].append(ec.ece(y, p[:, k]))
        vals["ece_T"].append(ec.ece(y, p_t[:, k]))
        vals["brier"].append(ec.brier(y, p[:, k]))
        vals["brier_T"].append(ec.brier(y, p_t[:, k]))
        for c in ("aurc", "brier@50", "brier@70", "brier@90"):
            vals[c].append(s[c])
    return {k: float(np.mean(v)) for k, v in vals.items()}


def ensemble(models, set_name):
    # # models: list of (preds, T); probability mean over models, raw and after each model's own temperature
    p = np.mean([ec.sigmoid(m[0][set_name]["d"]) for m in models], axis=0)
    p_t = np.mean([ec.sigmoid(m[0][set_name]["d"] / m[1]) for m in models], axis=0)
    return p, p_t


def seed_stats(values):
    v = np.asarray(values, dtype=np.float64)
    return {"values": [float(x) for x in v], "mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0}


def sign_consistency(diffs):
    s = np.sign(diffs)
    return {"diffs": [float(x) for x in diffs], "signs": [int(x) for x in s],
            "same_sign_all": bool(np.all(s > 0) or np.all(s < 0))}


# ============================== main ==============================

def load_run(root, name):
    d = Path(root) / name
    with open(d / "metrics.json", encoding="utf-8") as fh:
        m = json.load(fh)
    return m, ec.load_preds(d)


def main():
    ap = argparse.ArgumentParser(description="Task 16 seed robustness / q-dose analysis (aggregates only).")
    ap.add_argument("--t15", default=os.path.join(P["kad_runs"], "task15_eval"))
    ap.add_argument("--t16", default=os.path.join(P["kad_runs"], "task16_eval"))
    ap.add_argument("--out", default=None, help="# default <t16>\\task16_analysis.json")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--t15-bootstrap", default=None, help="# default <t15>\\bootstrap_A_vs_B_C.json")
    a = ap.parse_args()
    out = Path(a.out or Path(a.t16) / "task16_analysis.json")
    if is_inside(out, REPO_ROOT) or is_inside(out, P["physionet"]):
        summary("REFUSED: --out must be outside the repository and outside the PhysioNet folder")
        return 1
    t_start = time.perf_counter()
    runs = {("A", 0): (a.t15, "A"), ("A", 1): (a.t16, "task16_A_s1"), ("A", 2): (a.t16, "task16_A_s2"),
            ("C", 0): (a.t15, "C"), ("C", 1): (a.t16, "task16_C_s1"), ("C", 2): (a.t16, "task16_C_s2"),
            ("C03", 0): (a.t16, "task16_C03_s0")}
    M, PR = {}, {}
    for key, (root, name) in runs.items():
        M[key], PR[key] = load_run(root, name)
    ref = PR[("A", 0)]
    for key in runs:
        for s in list(SETS) + ["mimic_test"]:
            assert np.array_equal(PR[key][s]["labels"], ref[s]["labels"]), "label arrays differ between runs"
    summary(f"loaded {len(runs)} runs; label arrays identical across runs on {', '.join(SETS)}, mimic_test")
    res = {"runs": {f"{k[0]} s{k[1]}": {"folder": str(Path(r) / n), "T": M[k]["temperature"]["T"]}
                    for k, (r, n) in runs.items()},
           "n_boot": a.n_boot, "boot_seed": a.seed}

    # # 1. per-run table
    res["table"] = {s: {f"{k[0]} s{k[1]}": {m: M[k]["sets"][s]["macro"][m] for m in TABLE_KEYS} for k in runs}
                    for s in SETS + ("chexpert_val", "nih_val5000", "mimic_test")}
    # # 2. mean / sd over seeds; 3. seed-paired differences
    res["seed_stats"], res["paired_diff"] = {}, {}
    for s in SETS:
        res["seed_stats"][s] = {arm: {m: seed_stats([M[(arm, sd)]["sets"][s]["macro"][m] for sd in SEEDS])
                                      for m in TABLE_KEYS} for arm in ("A", "C")}
        res["paired_diff"][s] = {m: sign_consistency(np.array([M[("C", sd)]["sets"][s]["macro"][m]
                                                               - M[("A", sd)]["sets"][s]["macro"][m] for sd in SEEDS]))
                                 for m in TABLE_KEYS}
        pd_ = res["paired_diff"][s]
        summary(f"{s}: C-A per seed AUROC {pd_['auroc']['diffs'][0]:+.4f} / {pd_['auroc']['diffs'][1]:+.4f} / "
                f"{pd_['auroc']['diffs'][2]:+.4f} (same sign {pd_['auroc']['same_sign_all']}); ECE "
                f"{pd_['ece']['diffs'][0]:+.4f} / {pd_['ece']['diffs'][1]:+.4f} / {pd_['ece']['diffs'][2]:+.4f} "
                f"(same sign {pd_['ece']['same_sign_all']})")

    # # check: the probability bootstrap reproduces the Task 15 bootstrap (C - A, seed 0) exactly
    t15b = Path(a.t15_bootstrap or Path(a.t15) / "bootstrap_A_vs_B_C.json")
    T = {k: M[k]["temperature"]["T"] for k in runs}

    def pp(key, s):
        d = PR[key][s]["d"]
        return ec.sigmoid(d), ec.sigmoid(d / T[key])

    res["bootstrap_per_seed"], res["bootstrap_ensemble"], res["bootstrap_c03"] = {}, {}, {}
    if t15b.is_file() and a.n_boot == 1000 and a.seed == 0:
        with open(t15b, encoding="utf-8") as fh:
            old = json.load(fh)["comparisons"]
    else:
        old = None
    for s in SETS:
        labels = ref[s]["labels"]
        for sd in SEEDS:
            t0 = time.perf_counter()
            r = bootstrap_p(labels, *pp(("A", sd), s), *pp(("C", sd), s), a.n_boot, a.seed)
            res["bootstrap_per_seed"][f"C-A s{sd}/{s}"] = r
            line = " | ".join(f"{k} {v['mean']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]" for k, v in r.items())
            summary(f"bootstrap C-A seed {sd} {s}: {line} ({time.perf_counter() - t0:.0f} s)")
            if sd == 0 and old is not None:
                o = old[f"C-A/{s}"]
                dev = max(abs(o[k][f] - r[k][f]) if f != "ci95" else max(abs(o[k][f][0] - r[k][f][0]),
                                                                          abs(o[k][f][1] - r[k][f][1]))
                          for k in ("auroc", "ece", "brier", "ece_T") for f in ("point", "mean", "ci95", "share_below_0"))
                res.setdefault("check_reproduces_task15", {})[s] = dev
                summary(f"check: seed-0 bootstrap vs Task 15 JSON ({s}): max abs difference {dev:.2e}")
                if dev > 1e-12:
                    raise AssertionError("the probability bootstrap does not reproduce the Task 15 bootstrap")
        # # ensemble over seeds
        ens = {arm: ensemble([(PR[(arm, sd)], T[(arm, sd)]) for sd in SEEDS], s) for arm in ("A", "C")}
        res.setdefault("ensemble_metrics", {})[s] = {arm: macro_full(labels, *ens[arm]) for arm in ("A", "C")}
        t0 = time.perf_counter()
        r = bootstrap_p(labels, *ens["A"], *ens["C"], a.n_boot, a.seed)
        res["bootstrap_ensemble"][f"C-A ensemble/{s}"] = r
        line = " | ".join(f"{k} {v['mean']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]" for k, v in r.items())
        summary(f"bootstrap C-A 3-seed ensemble {s}: {line} ({time.perf_counter() - t0:.0f} s)")
        # # C03
        for base in (("A", 0), ("C", 0)):
            t0 = time.perf_counter()
            r = bootstrap_p(labels, *pp(base, s), *pp(("C03", 0), s), a.n_boot, a.seed)
            res["bootstrap_c03"][f"C03-{base[0]} s0/{s}"] = r
            line = " | ".join(f"{k} {v['mean']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]" for k, v in r.items())
            summary(f"bootstrap C03-{base[0]} s0 {s}: {line} ({time.perf_counter() - t0:.0f} s)")

    # # 5. MIMIC mean p (all runs), aspiration line
    res["mimic_mean_p"] = {}
    for k in runs:
        mp = M[k]["sets"]["mimic_test"]["mean_p_by_label_value"]
        res["mimic_mean_p"][f"{k[0]} s{k[1]}"] = {"macro": mp["macro"], "aspiration": mp["per_label"]["aspiration"],
                                                   "per_label": mp["per_label"]}
        m, asp = mp["macro"], mp["per_label"]["aspiration"]
        summary(f"MIMIC mean p {k[0]} s{k[1]}: macro pos {m['p_pos']:.4f} unc {m['p_unc']:.4f} neg {m['p_neg']:.4f}, "
                f"ordered {m['labels_ordered']}/{m['labels_with_all_three']}; aspiration {asp['p_pos']:.3f}/"
                f"{asp['p_unc']:.3f}/{asp['p_neg']:.3f} ordered {asp['ordered']}")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    summary(f"written {out.name}; {(time.perf_counter() - t_start) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as err:  # noqa: BLE001
        print(f"SUMMARY FAILED {type(err).__name__}")
        sys.exit(1)
