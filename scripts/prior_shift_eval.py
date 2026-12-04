# Task 17: post-hoc prior-shift (label-shift) analysis of the uncertainty pilot on SAVED predictions. No training, no
# GPU, no images. Reads only pred_*.npz / metrics.json (scripts/eval_calibration.py) from task15_eval and task16_eval,
# the Task 16 analysis JSON (for the exact-reproduction checks) and, in the subcommand train-prior, the label matrix of
# the MIMIC training cache (aggregate counts only). Writes aggregate JSON files under <kad_runs>\task17_eval.
#
# Subcommands
#   train-prior  per-label counts of 1 / 0 / -1 in the MIMIC training cache (labels.npy, 41 labels in QUERIES_41
#                order; checked against the cache manifest) -> <out>\mimic_train_label_counts.json.
#   analyze      everything else (needs the counts file):
#     1. calibration in the large: per label and macro, mean predicted p versus observed prevalence (and their ratio)
#        on CheXpert test, NIH test and MIMIC test for A s0/s1/s2, C s0/s1/s2, C03 s0, R0 (+ the 3-seed ensembles).
#     2. unsupervised prior adaptation per binary label, p' = (r1 p) / (r1 p + r0 (1 - p)) with r1 = pi_t / pi_s,
#        r0 = (1 - pi_t) / (1 - pi_s); computed in the equivalent logit form logit p' = logit p + logit pi_t -
#        logit pi_s.
#          V0 no adaptation (Task 15/16 numbers, checked to match exactly)
#          V1 EM (Saerens, Latinne, Decaestecker 2002), pi_s = mean p of the same model on the MIMIC official test
#             split (all images, no labels), pi_t by EM on the unlabeled target predictions (start pi_s, stop at
#             |change| < 1e-6 or 1000 iterations)
#          V2 EM with pi_s = MIMIC training-split prevalence (n_pos / n_rows; -1 counted as not positive)
#          V3 ORACLE pi_t = true target prevalence (USES LABELS: upper bound), pi_s as in V1
#          V4 V1 followed by the model's temperature T (fitted on NIH val5000): p'' = sigmoid(logit(p') / T)
#        Target labels without a MIMIC counterpart are skipped for V1-V4 (NIH "fibrosis"); every variant (also V0)
#        is reported as the macro over the MATCHED labels, and V0 additionally over all labels.
#     3. macro AUROC, ECE (15 bins), Brier, AURC with the eval_calibration functions; AUROC invariance check;
#        paired bootstrap C - A (1000 image resamples, seed 0) for V0 and V1, per seed and for the 3-seed ensembles,
#        with task16_seed_analysis.bootstrap_p (pi_t, like T, is estimated once on the full test set and held fixed).
#   Ensembles: p_ens = mean over seeds of sigmoid(d_s) (Task 16). The prior adaptation treats the ensemble as one
#   model: pi_s = mean p_ens on MIMIC test, EM on p_ens. V4 for an ensemble = mean over seeds of each seed's V4
#   probabilities (the Task 16 "ensemble after T" definition).
#
# DATA PROTECTION: aggregates only. The predictions are per-sample arrays (they contain test labels derived from
# MIMIC); this script never prints rows. The console gets only "SUMMARY ..." lines. Run it teed to
# <physionet>\_logs\ and filter for SUMMARY (RUN_TRAINING.md, Run-Summary).
#
# Usage:
#   python -I scripts/prior_shift_eval.py train-prior
#   python -I scripts/prior_shift_eval.py analyze [--n-boot 1000] [--seed 0]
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
import task16_seed_analysis as t16  # noqa: E402
from kadwrap.paths import P, REPO_ROOT, is_inside  # noqa: E402

SETS = ("chexpert_test", "nih_test", "mimic_test")
BOOT_SETS = ("chexpert_test", "nih_test")
VARIANTS = ("V0", "V1", "V2", "V3", "V4")
POINT_KEYS = ("auroc", "ece", "brier", "aurc")
SEEDS = (0, 1, 2)
EM_TOL = 1e-6
EM_MAX_ITER = 1000
# # target query -> MIMIC query (QUERIES_41). None = no MIMIC counterpart (skipped for V1-V4).
TARGET_TO_MIMIC = {"lung mass": "mass", "lung nodule": "nodule", "fibrosis": None}
# # Task 15 step 1.4 totals of the training cache (1 / 0 / -1 over all 41 labels)
T15_TOTALS = {"pos": 818590, "neg": 13760871, "unc": 115226}


def summary(msg):
    print(f"SUMMARY {msg}", flush=True)


# ============================== prior adaptation (pure numpy; tested on synthetic arrays) ==============================

def logit(p):
    p = np.asarray(p, dtype=np.float64)
    return np.log(p) - np.log1p(-p)


def adjust_prior(p, pi_s, pi_t):
    # # literal formula of the task: p' = (pi_t/pi_s) p / [(pi_t/pi_s) p + ((1-pi_t)/(1-pi_s)) (1-p)]
    p = np.asarray(p, dtype=np.float64)
    r1 = pi_t / pi_s
    r0 = (1.0 - pi_t) / (1.0 - pi_s)
    return r1 * p / (r1 * p + r0 * (1.0 - p))


def prior_shift_logit(pi_s, pi_t):
    # # logit p' = logit p + delta  (algebraically identical to adjust_prior)
    # # grouped so that pi_t == pi_s gives exactly 0 (then p' = p bit for bit)
    return float((math.log(pi_t) - math.log(pi_s)) - (math.log1p(-pi_t) - math.log1p(-pi_s)))


def em_prior(z, pi_s, tol=EM_TOL, max_iter=EM_MAX_ITER):
    # # Saerens et al. 2002 EM for one binary label. z: logits of the source-calibrated positive probability on the
    # # UNLABELED target samples. pi^(0) = pi_s; pi^(k+1) = mean_i p'_i(pi^(k)); stop when |pi^(k+1) - pi^(k)| < tol.
    z = np.asarray(z, dtype=np.float64)
    lo, hi = 1e-12, 1.0 - 1e-12
    pi = float(pi_s)
    for it in range(1, max_iter + 1):
        new = float(np.mean(ec.sigmoid(z + prior_shift_logit(pi_s, pi))))
        new = min(max(new, lo), hi)
        if abs(new - pi) < tol:
            return new, it, True
        pi = new
    return pi, max_iter, False


# ============================== metrics (eval_calibration functions) ==============================

def binary_mask(y):
    return (y == 0) | (y == 1)


def label_point(y, p):
    # # y in {0, 1}; same functions as eval_calibration.label_metrics
    return {"auroc": ec.auroc(y, p), "ece": ec.ece(y, p), "brier": ec.brier(y, p),
            "aurc": ec.selective(y, p, ())["aurc"]}


def set_point(labels, p, cols):
    # # macro over the given label columns (binary entries only; labels with one class skipped), in column order
    per = {}
    for k in cols:
        y = labels[:, k]
        m = binary_mask(y)
        if m.sum() == 0 or len(np.unique(y[m])) < 2:
            continue
        per[k] = label_point(y[m], p[m, k])
    macro = {key: float(np.mean([v[key] for v in per.values()])) for key in POINT_KEYS}
    macro["labels"] = len(per)
    return per, macro


def prevalence(labels, k):
    y = labels[:, k]
    m = binary_mask(y)
    return float(y[m].mean()), int(m.sum())


# ============================== analysis ==============================

def match_columns(queries, mimic_queries):
    # # -> list of (target column, mimic column or None)
    out = []
    for k, q in enumerate(queries):
        mq = TARGET_TO_MIMIC.get(q, q)
        out.append((k, mimic_queries.index(mq) if mq in mimic_queries else None))
    return out


def adapt_model(base, mimic_p, train_prev, labels_by_set, queries_by_set, mimic_queries):
    # # base: {set: {"z": logits (N, K) of the model's positive probability, "p": probabilities (N, K)}}
    # # mimic_p: (N_mimic, 41) probabilities of the same model on MIMIC test (all images) -> pi_s for V1/V3/V4.
    # # Returns {set: {"p": {variant: (N, K) probabilities, unmatched columns = V0}, "em": per-label details,
    # #                "matched": [cols], "unmatched": [queries]}}; V4 needs the caller (temperature).
    pi_s_v1 = mimic_p.mean(axis=0)
    out = {}
    for s in SETS:
        z, p0 = base[s]["z"], base[s]["p"]
        labels, queries = labels_by_set[s], queries_by_set[s]
        pairs = match_columns(queries, mimic_queries)
        res = {"p": {v: p0.copy() for v in ("V0", "V1", "V2", "V3")}, "delta": {v: np.zeros(len(queries))
                                                                                 for v in ("V1", "V2", "V3")},
               "em": {}, "matched": [k for k, j in pairs if j is not None],
               "unmatched": [queries[k] for k, j in pairs if j is None]}
        for k, j in pairs:
            if j is None:
                continue
            prev, n_bin = prevalence(labels, k)
            ps1, ps2 = float(pi_s_v1[j]), float(train_prev[j])
            pt1, it1, ok1 = em_prior(z[:, k], ps1)
            pt2, it2, ok2 = em_prior(z[:, k], ps2)
            d1, d2, d3 = prior_shift_logit(ps1, pt1), prior_shift_logit(ps2, pt2), prior_shift_logit(ps1, prev)
            res["p"]["V1"][:, k] = ec.sigmoid(z[:, k] + d1)
            res["p"]["V2"][:, k] = ec.sigmoid(z[:, k] + d2)
            res["p"]["V3"][:, k] = ec.sigmoid(z[:, k] + d3)
            res["delta"]["V1"][k], res["delta"]["V2"][k], res["delta"]["V3"][k] = d1, d2, d3
            res["em"][queries[k]] = {"mimic_label": mimic_queries[j], "true_prev": prev, "n_binary": n_bin,
                                     "mean_p_all": float(p0[:, k].mean()),
                                     "V1": {"pi_s": ps1, "pi_t": pt1, "iterations": it1, "converged": ok1},
                                     "V2": {"pi_s": ps2, "pi_t": pt2, "iterations": it2, "converged": ok2},
                                     "V3": {"pi_s": ps1, "pi_t": prev}}
        out[s] = res
    return out


def calib_in_large(labels, p, queries):
    per = {}
    for k, q in enumerate(queries):
        y = labels[:, k]
        m = binary_mask(y)
        if m.sum() == 0:
            continue
        mp, prev = float(p[m, k].mean()), float(y[m].mean())
        per[q] = {"mean_p": mp, "prev": prev, "ratio": mp / prev if prev > 0 else float("nan")}
    mp = float(np.mean([v["mean_p"] for v in per.values()]))
    pv = float(np.mean([v["prev"] for v in per.values()]))
    ratios = [v["ratio"] for v in per.values() if np.isfinite(v["ratio"]) and v["ratio"] > 0]
    macro = {"mean_p": mp, "prev": pv, "ratio_of_means": mp / pv,
             "geo_mean_ratio": float(np.exp(np.mean(np.log(ratios)))), "labels": len(per)}
    return {"per_label": per, "macro": macro}


def boot_line(r):
    return " | ".join(f"{k} {v['mean']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]" for k, v in r.items())


def cmd_train_prior(a):
    cache = Path(a.cache)
    with open(cache / "manifest.json", encoding="utf-8") as fh:
        man = json.load(fh)
    from train_kad import QUERIES_41
    names_ok = list(man["label_names"]) == list(QUERIES_41)
    summary(f"cache label names equal QUERIES_41: {names_ok}")
    if not names_ok:
        raise AssertionError("label order of the cache differs from QUERIES_41")
    lab = np.load(cache / "labels.npy", mmap_mode="r")
    n, k = lab.shape
    pos, neg, unc = np.zeros(k, np.int64), np.zeros(k, np.int64), np.zeros(k, np.int64)
    for a0 in range(0, n, 50000):
        blk = np.asarray(lab[a0:a0 + 50000])
        pos += (blk == 1).sum(0)
        neg += (blk == 0).sum(0)
        unc += (blk == -1).sum(0)
    other = n * k - int(pos.sum() + neg.sum() + unc.sum())
    tot = {"pos": int(pos.sum()), "neg": int(neg.sum()), "unc": int(unc.sum())}
    summary(f"training cache: {n} rows x {k} labels; 1: {tot['pos']}, 0: {tot['neg']}, -1: {tot['unc']}, other: {other}")
    match = tot == T15_TOTALS and other == 0
    summary(f"totals equal the Task 15 step 1.4 counts: {match}")
    per = {}
    for j, q in enumerate(QUERIES_41):
        per[q] = {"n_pos": int(pos[j]), "n_neg": int(neg[j]), "n_unc": int(unc[j]),
                  "prev_pos_over_rows": pos[j] / n,                       # # used for V2 (-1 counted as not positive)
                  "prev_pos_over_binary": pos[j] / (pos[j] + neg[j]) if pos[j] + neg[j] else float("nan"),
                  "soft_q05_target_mean": (pos[j] + 0.5 * unc[j]) / n}
    res = {"rows": n, "labels": k, "totals": tot, "other": other, "matches_task15_totals": match,
           "label_names_match_queries_41": names_ok, "per_label": per,
           "note": "aggregate counts of the MIMIC training cache (captions_only_interim, official train split)"}
    out = Path(a.out) / "mimic_train_label_counts.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    summary(f"written {out.name}")
    return 0


def load_runs(a):
    runs = {"A s0": (a.t15, "A"), "A s1": (a.t16, "task16_A_s1"), "A s2": (a.t16, "task16_A_s2"),
            "C s0": (a.t15, "C"), "C s1": (a.t16, "task16_C_s1"), "C s2": (a.t16, "task16_C_s2"),
            "C03 s0": (a.t16, "task16_C03_s0"), "R0": (a.t15, "R0")}
    M, PR = {}, {}
    for key, (root, name) in runs.items():
        M[key], PR[key] = t16.load_run(root, name)
    return runs, M, PR


def cmd_analyze(a):
    t_start = time.perf_counter()
    from train_kad import QUERIES_41
    mimic_q = list(QUERIES_41)
    out_dir = Path(a.out)
    with open(out_dir / "mimic_train_label_counts.json", encoding="utf-8") as fh:
        counts = json.load(fh)
    train_prev = np.array([counts["per_label"][q]["prev_pos_over_rows"] for q in mimic_q])
    runs, M, PR = load_runs(a)
    ref = PR["A s0"]
    for key in runs:
        for s in SETS:
            assert np.array_equal(PR[key][s]["labels"], ref[s]["labels"]), "label arrays differ between runs"
            assert PR[key][s]["queries"] == ref[s]["queries"], "queries differ between runs"
    assert ref["mimic_test"]["queries"] == mimic_q, "MIMIC test queries differ from QUERIES_41"
    labels = {s: ref[s]["labels"] for s in SETS}
    queries = {s: ref[s]["queries"] for s in SETS}
    summary(f"loaded {len(runs)} runs; label arrays identical across runs on {', '.join(SETS)}")
    T = {k: M[k]["temperature"]["T"] for k in runs}
    res = {"runs": {k: {"folder": str(Path(r) / n), "T": T[k]} for k, (r, n) in runs.items()},
           "n_boot": a.n_boot, "boot_seed": a.seed, "em": {"tol": EM_TOL, "max_iter": EM_MAX_ITER},
           "train_prev_definition": "n_pos / n_rows of the MIMIC training cache (-1 counted as not positive)",
           "target_to_mimic": TARGET_TO_MIMIC}

    # # ---------- per model: probabilities and variants ----------
    models = {}
    for k in runs:
        base = {s: {"z": PR[k][s]["d"], "p": ec.sigmoid(PR[k][s]["d"])} for s in SETS}
        ad = adapt_model(base, base["mimic_test"]["p"], train_prev, labels, queries, mimic_q)
        for s in SETS:
            ad[s]["p"]["V4"] = ec.sigmoid((base[s]["z"] + ad[s]["delta"]["V1"][None, :]) / T[k])
            ad[s]["p0_T"] = ec.sigmoid(base[s]["z"] / T[k])
            ad[s]["z"] = base[s]["z"]
            ad[s]["T"] = T[k]
        models[k] = ad
    for arm in ("A", "C"):
        base = {}
        for s in SETS:
            pe = np.mean([ec.sigmoid(PR[f"{arm} s{sd}"][s]["d"]) for sd in SEEDS], axis=0)
            base[s] = {"z": logit(pe), "p": pe}
        ad = adapt_model(base, base["mimic_test"]["p"], train_prev, labels, queries, mimic_q)
        for s in SETS:
            ad[s]["p"]["V4"] = np.mean([models[f"{arm} s{sd}"][s]["p"]["V4"] for sd in SEEDS], axis=0)
            ad[s]["p0_T"] = np.mean([ec.sigmoid(PR[f"{arm} s{sd}"][s]["d"] / T[f"{arm} s{sd}"]) for sd in SEEDS], axis=0)
            ad[s]["z"] = base[s]["z"]
            ad[s]["T"] = None              # # ensemble V4 is a mean of per-seed probabilities, not monotone in p_ens
        models[f"{arm} ens"] = ad
    matched = {s: models["A s0"][s]["matched"] for s in SETS}
    unmatched = {s: models["A s0"][s]["unmatched"] for s in SETS}
    res["matched_labels"] = {s: [queries[s][k] for k in matched[s]] for s in SETS}
    res["unmatched_labels"] = unmatched
    summary("matched labels: " + "; ".join(f"{s} {len(matched[s])}/{len(queries[s])} (skipped: "
                                          f"{', '.join(unmatched[s]) or 'none'})" for s in SETS))

    # # ---------- 1. calibration in the large ----------
    res["calib_in_large"] = {s: {k: calib_in_large(labels[s], models[k][s]["p"]["V0"], queries[s]) for k in models}
                             for s in SETS}
    res["train_prev_per_label"] = counts["per_label"]
    for s in SETS:
        c = res["calib_in_large"][s]
        summary(f"calib-in-large {s}: macro prevalence {c['A s0']['macro']['prev']:.4f}; mean p " + ", ".join(
            f"{k} {c[k]['macro']['mean_p']:.4f} ({c[k]['macro']['ratio_of_means']:.2f}x)" for k in models))

    # # ---------- 2/3. EM details and point metrics ----------
    res["em_details"] = {k: {s: models[k][s]["em"] for s in SETS} for k in models}
    res["em_error"] = {}
    for k in models:
        for s in SETS:
            em = models[k][s]["em"]
            err = {v: float(np.mean([abs(e[v]["pi_t"] - e["true_prev"]) for e in em.values()])) for v in ("V1", "V2")}
            err["source_V1"] = float(np.mean([abs(e["V1"]["pi_s"] - e["true_prev"]) for e in em.values()]))
            err["source_V2"] = float(np.mean([abs(e["V2"]["pi_s"] - e["true_prev"]) for e in em.values()]))
            err["mean_p"] = float(np.mean([abs(e["mean_p_all"] - e["true_prev"]) for e in em.values()]))
            err["not_converged"] = int(sum(not e[v]["converged"] for e in em.values() for v in ("V1", "V2")))
            err["max_iterations"] = int(max(e[v]["iterations"] for e in em.values() for v in ("V1", "V2")))
            res["em_error"].setdefault(k, {})[s] = err
    for s in SETS:
        e = [res["em_error"][k][s] for k in models]
        summary(f"EM {s}: macro |pi_t - prevalence| V1 {np.mean([x['V1'] for x in e]):.4f}, V2 "
                f"{np.mean([x['V2'] for x in e]):.4f} (mean over models); unconverged {sum(x['not_converged'] for x in e)}"
                f", max iterations {max(x['max_iterations'] for x in e)}")

    # # AUROC invariance, two checks per (model, set, variant), per label:
    # #   p scale     AUROC of the adapted probabilities (what the metrics use) vs V0; can only differ if float64
    # #               saturation (p' rounded to exactly 0 or 1) creates ties -> reported, with the saturated count
    # #   logit scale AUROC of the adapted logit (z + delta, or (z + delta) / T) vs V0: must be identical (hard check)
    # # Ensemble V4 is excluded: it is a mean of per-seed probabilities, not a transform of p_ens.
    res["metrics"], res["metrics_all_labels_V0"], res["auroc_invariance"] = {}, {}, {}
    inv_p, inv_z, n_sat = 0.0, 0.0, 0
    for k in models:
        for s in SETS:
            per0 = None
            m = models[k][s]
            for v in VARIANTS:
                per, mac = set_point(labels[s], m["p"][v], matched[s])
                res["metrics"].setdefault(k, {}).setdefault(s, {})[v] = mac
                if v == "V0":
                    per0 = per
                    continue
                if v == "V4" and m["T"] is None:
                    continue
                zv = m["z"] + (m["delta"]["V1" if v == "V4" else v][None, :])
                if v == "V4":
                    zv = zv / m["T"]
                dp = max(abs(per[c]["auroc"] - per0[c]["auroc"]) for c in per0)
                dz = 0.0
                for c in per0:
                    y = labels[s][:, c]
                    msk = binary_mask(y)
                    dz = max(dz, abs(ec.auroc(y[msk], zv[msk, c]) - per0[c]["auroc"]))
                sat = int(sum(((m["p"][v][:, c] == 0.0) | (m["p"][v][:, c] == 1.0)).sum() for c in per0))
                res["auroc_invariance"].setdefault(k, {}).setdefault(s, {})[v] = {"p_scale": dp, "logit_scale": dz,
                                                                                  "saturated_p": sat}
                inv_p, inv_z, n_sat = max(inv_p, dp), max(inv_z, dz), n_sat + sat
            _, mac_all = set_point(labels[s], m["p"]["V0"], range(len(queries[s])))
            res["metrics_all_labels_V0"].setdefault(k, {})[s] = mac_all
    res["auroc_invariance_max_abs"] = {"p_scale": inv_p, "logit_scale": inv_z, "saturated_p_total": n_sat}
    summary(f"AUROC invariance: max |per-label AUROC(Vx) - AUROC(V0)| over all models, sets, labels, variants: "
            f"probability scale {inv_p:.2e} (saturated p' values: {n_sat}), adapted-logit scale {inv_z:.2e}")
    if inv_z > 1e-12:
        raise AssertionError("prior adaptation changed the ranking of a label")

    # # V0 reproduction checks: single runs vs metrics.json (all labels), ensembles vs Task 16 ensemble_metrics
    dev = 0.0
    for k in runs:
        for s in SETS:
            m_old = M[k]["sets"][s]["macro"]
            m_new = res["metrics_all_labels_V0"][k][s]
            dev = max(dev, max(abs(m_old[x] - m_new[x]) for x in POINT_KEYS), abs(m_old["labels"] - m_new["labels"]))
    t16a = None
    t16_path = Path(a.t16) / "task16_analysis.json"
    if t16_path.is_file():
        with open(t16_path, encoding="utf-8") as fh:
            t16a = json.load(fh)
        for arm in ("A", "C"):
            for s in BOOT_SETS:
                m_old = t16a["ensemble_metrics"][s][arm]
                m_new = res["metrics_all_labels_V0"][f"{arm} ens"][s]
                dev = max(dev, max(abs(m_old[x] - m_new[x]) for x in POINT_KEYS))
    res["check_v0_reproduces"] = {"max_abs_diff": dev, "ensembles_checked": t16a is not None}
    summary(f"check: V0 (all labels) vs Task 15/16 metrics.json and Task 16 ensemble metrics: max abs diff {dev:.2e}"
            f" (ensembles checked: {t16a is not None})")
    if dev > 0.0:
        raise AssertionError("V0 does not reproduce the Task 15/16 numbers exactly")

    for s in SETS:
        for k in ("A s0", "C s0", "A ens", "C ens"):
            mm = res["metrics"][k][s]
            summary(f"{s} {k} ECE " + " ".join(f"{v} {mm[v]['ece']:.4f}" for v in VARIANTS) + " | Brier "
                    + " ".join(f"{v} {mm[v]['brier']:.4f}" for v in VARIANTS))

    # # ---------- 3. paired bootstrap C - A for V0 and V1 ----------
    res["bootstrap"], res["check_bootstrap_reproduces_task16"] = {}, {}
    for s in BOOT_SETS:
        cols = matched[s]
        lab = labels[s][:, cols]
        pairs = [(f"s{sd}", f"A s{sd}", f"C s{sd}") for sd in SEEDS] + [("ensemble", "A ens", "C ens")]
        for tag, ka, kc in pairs:
            for v in ("V0", "V1"):
                def pp(key):
                    m = models[key][s]
                    return (m["p"]["V0"][:, cols], m["p0_T"][:, cols]) if v == "V0" else \
                        (m["p"]["V1"][:, cols], m["p"]["V4"][:, cols])
                t0 = time.perf_counter()
                r = t16.bootstrap_p(lab, *pp(ka), *pp(kc), a.n_boot, a.seed)
                res["bootstrap"][f"C-A {tag} {v}/{s}"] = r
                summary(f"bootstrap C-A {tag} {v} {s} ({len(cols)} labels; ece_T = after T, for V1 = V4): "
                        f"{boot_line(r)} ({time.perf_counter() - t0:.0f} s)")
        # # exact-reproduction check against Task 16 on ALL labels (CheXpert: matched = all labels, free)
        if t16a is not None and a.n_boot == 1000 and a.seed == 0:
            if len(cols) == len(queries[s]):
                checks = [("s0", f"C-A s0/{s}", "bootstrap_per_seed"), ("s1", f"C-A s1/{s}", "bootstrap_per_seed"),
                          ("s2", f"C-A s2/{s}", "bootstrap_per_seed"), ("ensemble", f"C-A ensemble/{s}",
                                                                         "bootstrap_ensemble")]
                for tag, okey, sec in checks:
                    old, new = t16a[sec][okey], res["bootstrap"][f"C-A {tag} V0/{s}"]
                    res["check_bootstrap_reproduces_task16"][f"{tag}/{s}"] = boot_dev(old, new)
            else:
                t0 = time.perf_counter()
                full = list(range(len(queries[s])))
                new = t16.bootstrap_p(labels[s], models["A s0"][s]["p"]["V0"], models["A s0"][s]["p0_T"],
                                      models["C s0"][s]["p"]["V0"], models["C s0"][s]["p0_T"], a.n_boot, a.seed)
                res["check_bootstrap_reproduces_task16"][f"s0/{s} (all {len(full)} labels)"] = boot_dev(
                    t16a["bootstrap_per_seed"][f"C-A s0/{s}"], new)
                summary(f"check bootstrap (all labels, s0, {s}) took {time.perf_counter() - t0:.0f} s")
    if res["check_bootstrap_reproduces_task16"]:
        mx = max(res["check_bootstrap_reproduces_task16"].values())
        summary(f"check: V0 bootstrap vs Task 16 JSON ({len(res['check_bootstrap_reproduces_task16'])} comparisons): "
                f"max abs difference {mx:.2e}")
        if mx > 1e-12:
            raise AssertionError("the V0 bootstrap does not reproduce Task 16")

    out = out_dir / "task17_analysis.json"
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, default=float)
    summary(f"written {out.name}; {(time.perf_counter() - t_start) / 60:.1f} min")
    return 0


def boot_dev(old, new):
    return max(abs(old[k][f] - new[k][f]) if f != "ci95" else max(abs(old[k][f][0] - new[k][f][0]),
                                                                    abs(old[k][f][1] - new[k][f][1]))
               for k in t16.BOOT_KEYS for f in ("point", "mean", "ci95", "share_below_0"))


def main():
    ap = argparse.ArgumentParser(description="Task 17 prior-shift analysis on saved predictions (aggregates only).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("train-prior", "analyze"):
        s = sub.add_parser(name)
        s.add_argument("--out", default=os.path.join(P["kad_runs"], "task17_eval"))
        if name == "train-prior":
            s.add_argument("--cache", default=P["kad_cache_v2_captions_only"])
        else:
            s.add_argument("--t15", default=os.path.join(P["kad_runs"], "task15_eval"))
            s.add_argument("--t16", default=os.path.join(P["kad_runs"], "task16_eval"))
            s.add_argument("--n-boot", type=int, default=1000)
            s.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if is_inside(a.out, REPO_ROOT) or is_inside(a.out, P["physionet"]):
        summary("REFUSED: --out must be outside the repository and outside the PhysioNet folder")
        return 1
    if a.cmd == "analyze" and (is_inside(a.out, a.t15) or is_inside(a.out, a.t16)):
        summary("REFUSED: --out must not be a Task 15 or Task 16 folder")
        return 1
    return {"train-prior": cmd_train_prior, "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as err:  # noqa: BLE001
        print(f"SUMMARY FAILED {type(err).__name__}")
        sys.exit(1)
