# Task 19: robust prior estimation and few-label site calibration on SAVED predictions. No training, no GPU, no
# images. Reads only pred_*.npz / metrics.json under task15_eval and task16_eval, and task17_analysis.json plus
# mimic_train_label_counts.json under task17_eval (exact-reproduction checks). Writes ONE aggregate JSON under
# <kad_runs>\task19_eval. Does not modify scripts\prior_shift_eval.py (Task 17); it imports its functions.
#
# Variants, per binary label (same prior formula as Task 17: logit p' = logit p + logit pi_t - logit pi_s)
#   V0-V4  Task 17, rebuilt with the Task 17 code and checked to reproduce task17_analysis.json exactly
#   V5     BCTS + EM: per MIMIC label, logistic recalibration u = a z + b fitted by NLL (no penalty) on the binary
#          entries of the MIMIC official test split (the only saved in-distribution predictions: the fit and pi_s are
#          IN-SAMPLE); pi_s = mean sigmoid(a z + b) over all MIMIC test images; EM (Task 17 em_prior) on the
#          calibrated target logits a z_t + b; p' = sigmoid(a z_t + b + logit pi_t - logit pi_s)
#   V6     BBSE: hard prediction sigmoid(a z + b) >= 0.5 (V5 calibration); TPR, FPR on the MIMIC test binary entries;
#          pi_t = (q_t - FPR) / (TPR - FPR) with q_t the predicted-positive rate on the target test set; clipped to
#          [1e-4, 1 - 1e-4] (counted); if TPR - FPR <= 0 the estimate is undefined -> pi_t = pi_s (counted).
#          Same calibrated p and pi_s as V5 (V5 and V6 differ only in pi_t).
#   V7(k)  few-label prior: pi_t = (n1 + 1) / (k + 2) from k labeled images of the target VALIDATION set (NIH
#          val5000 for NIH test, CheXpert val for CheXpert test); pi_s as V1 (mean p on MIMIC test, all images)
#   V8(k)  few-label Platt: per label (a, b) minimising mean NLL + 1e-3 (a^2 + b^2) with a >= 1e-6 on the same k
#          images; p' = sigmoid(a z + b)
#   k in {25, 50, 100, 200, all}; draw d (0..49) = np.random.default_rng(d).choice(n_val, k, replace=False), the
#   same images for every model and label; k = all is one deterministic draw.
# Ensembles (A, C, 3 seeds) are treated as one model, as in Task 17: p = mean of sigmoid(d_s), z = logit(p).
# Macro over MATCHED labels (CheXpert 5, NIH 13; NIH fibrosis has no MIMIC label), as in Task 17.
# Paired bootstrap C - A (1000 resamples, seed 0, task16 resampling) for V5, V6, V7(100) and V8(100) with the prior
# or Platt parameters of draw 0 held fixed; the spread over the 50 draws is reported separately.
#
# DATA PROTECTION: aggregates only; the console gets only "SUMMARY ..." lines; the full log (stdout and stderr)
# goes to --log-dir (default <physionet>\_logs\).
# CPU: at most 4 worker processes (--procs, capped at 4).
#
# Usage: python -I scripts/robust_prior_eval.py analyze [--n-boot 1000] [--seed 0] [--draws 50] [--procs 4]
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
import prior_shift_eval as pse  # noqa: E402
from kadwrap.paths import P, REPO_ROOT, is_inside  # noqa: E402

TEST_SETS = ("chexpert_test", "nih_test")
VAL_OF = {"chexpert_test": "chexpert_val", "nih_test": "nih_val5000"}
KS = (25, 50, 100, 200, "all")
N_DRAWS = 50
BBSE_CLIP = (1e-4, 1.0 - 1e-4)
PLATT_L2 = 1e-3
A_MIN = 1e-6
BOOT_K = 100
BOOT_DRAW = 0
COLLAPSE = 1e-3
MAX_PROCS = 4
MODELS = ("A s0", "A s1", "A s2", "C s0", "C s1", "C s2", "C03 s0", "R0", "A ens", "C ens")
PAIRS = (("s0", "A s0", "C s0"), ("s1", "A s1", "C s1"), ("s2", "A s2", "C s2"), ("ensemble", "A ens", "C ens"))
MET = ("auroc", "ece", "brier", "aurc")


_LOG = {"fh": None}


def summary(msg):
    # # console: SUMMARY lines only; with --log-dir also into the full log file
    sys.__stdout__.write(f"SUMMARY {msg}\n")
    sys.__stdout__.flush()
    if _LOG["fh"] is not None:
        _LOG["fh"].write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} SUMMARY {msg}\n")
        _LOG["fh"].flush()


def open_log(log_dir):
    # # full log (stdout + stderr of this process) in <log_dir>/task19_analyze_<time>.log; console unchanged
    if is_inside(log_dir, REPO_ROOT):
        raise ValueError("the log folder must be outside the repository")
    os.makedirs(log_dir, exist_ok=True)
    path = Path(log_dir) / f"task19_analyze_{time.strftime('%Y%m%d_%H%M%S')}.log"
    _LOG["fh"] = open(path, "a", encoding="utf-8", buffering=1)
    sys.stdout = sys.stderr = _LOG["fh"]
    return path


# ============================== estimators (pure numpy; tested on synthetic arrays) ==============================

def _nll_grad_hess(a, b, z, y, lam):
    u = a * z + b
    p = ec.sigmoid(u)
    loss = float(np.mean(np.logaddexp(0.0, u) - y * u) + lam * (a * a + b * b))
    r = p - y
    g = np.array([np.mean(r * z) + 2 * lam * a, np.mean(r) + 2 * lam * b])
    w = p * (1.0 - p)
    h = np.array([[np.mean(w * z * z) + 2 * lam, np.mean(w * z)], [np.mean(w * z), np.mean(w) + 2 * lam]])
    return loss, g, h


def _newton(z, y, lam, a0, b0, fix_a=False, max_iter=200, tol=1e-10):
    a, b = float(a0), float(b0)
    loss, g, h = _nll_grad_hess(a, b, z, y, lam)
    for it in range(1, max_iter + 1):
        if fix_a:
            step = np.array([0.0, g[1] / h[1, 1]]) if h[1, 1] > 0 else np.array([0.0, g[1]])
            gn = abs(g[1])
        else:
            try:
                step = np.linalg.solve(h + 1e-15 * np.eye(2), g)
            except np.linalg.LinAlgError:
                step = g
            gn = float(np.max(np.abs(g)))
        if gn < tol:
            return a, b, True, it
        t = 1.0
        while True:
            an, bn = a - t * step[0], b - t * step[1]
            ln, gn2, hn = _nll_grad_hess(an, bn, z, y, lam)
            if ln <= loss + 1e-4 * t * float(-(g @ step)) or t < 1e-12:
                break
            t *= 0.5
        if t < 1e-12 or max(abs(an - a), abs(bn - b)) <= 1e-15 * (1.0 + abs(a) + abs(b)):
            return an, bn, gn < 1e-8, it           # # no further progress possible in float64
        a, b, loss, g, h = an, bn, ln, gn2, hn
    return a, b, False, max_iter


def fit_logistic(z, y, lam=0.0, a_min=None):
    # # (a, b) = argmin mean NLL of sigmoid(a z + b) + lam (a^2 + b^2), optionally subject to a >= a_min.
    # # Damped Newton (convex problem). With the bound: if the unconstrained optimum has a < a_min the constrained
    # # optimum lies on a = a_min (convexity), then only b is optimised. Returns a, b, converged, iterations, at_bound.
    z = np.asarray(z, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    a, b, ok, it = _newton(z, y, lam, 1.0, 0.0)
    if a_min is not None and a < a_min:
        a, b, ok, it2 = _newton(z, y, lam, a_min, b, fix_a=True)
        return a, b, ok, it + it2, True
    return a, b, ok, it, False


def bbse_prior(tpr, fpr, q_t, clip=BBSE_CLIP):
    # # binary black-box shift estimation (Lipton et al. 2018): q_t = TPR pi_t + FPR (1 - pi_t)
    # # -> (pi_t or None, raw estimate or None, status in {"ok", "clipped", "undefined"})
    den = tpr - fpr
    if not den > 0:
        return None, None, "undefined"
    raw = (q_t - fpr) / den
    pi = min(max(raw, clip[0]), clip[1])
    return pi, raw, ("clipped" if pi != raw else "ok")


def laplace_prior(y):
    # # (n1 + 1) / (k + 2) on the binary entries of a label column
    y = np.asarray(y, dtype=np.float64)
    m = pse.binary_mask(y)
    return float(((y[m] == 1).sum() + 1) / (m.sum() + 2))


def draw_indices(n_val, k, n_draws):
    if k == "all":
        return [np.arange(n_val)]
    return [np.random.default_rng(d).choice(n_val, size=int(k), replace=False) for d in range(n_draws)]


def bcts_source(z_src, y_src, p_shape_cols):
    # # per MIMIC column j: BCTS fit on binary entries of the source set; pi_s, TPR, FPR, source ECE before/after
    out = {}
    for j in p_shape_cols:
        y = y_src[:, j]
        m = pse.binary_mask(y)
        a, b, ok, it, _ = fit_logistic(z_src[m, j], y[m])
        pc = ec.sigmoid(a * z_src[:, j] + b)
        yh = pc[m] >= 0.5
        yb = y[m]
        out[j] = {"a": a, "b": b, "converged": ok, "iterations": it, "pi_s": float(pc.mean()),
                  "tpr": float(yh[yb == 1].mean()) if (yb == 1).any() else float("nan"),
                  "fpr": float(yh[yb == 0].mean()) if (yb == 0).any() else float("nan"),
                  "src_ece_before": ec.ece(yb, ec.sigmoid(z_src[m, j])), "src_ece_after": ec.ece(yb, pc[m]),
                  "src_prev_binary": float(yb.mean())}
    return out


# ============================== per-model worker ==============================

def _point(labels, p, cols):
    per, mac = pse.set_point(labels, p, cols)
    return per, {k: mac[k] for k in MET}


def _invariance(per, per0, labels, zt):
    # # max |AUROC diff| on the probability scale; if > 0, re-check on the transformed-logit scale (must be exact)
    dp = max(abs(per[c]["auroc"] - per0[c]["auroc"]) for c in per0)
    dz = 0.0
    if dp > 0:
        for c in per0:
            y = labels[:, c]
            m = pse.binary_mask(y)
            dz = max(dz, abs(ec.auroc(y[m], zt[m, c]) - per0[c]["auroc"]))
    return dp, dz


def _sat(p, cols):
    return int(sum(((p[:, c] == 0.0) | (p[:, c] == 1.0)).sum() for c in cols))


def _inv_update(acc, per, per0, lab, zt, p, cols):
    dp, dz = _invariance(per, per0, lab, zt)
    acc["p_scale"], acc["logit_scale"] = max(acc["p_scale"], dp), max(acc["logit_scale"], dz)
    acc["saturated"] += _sat(p, cols)


def model_job(job):
    t0 = time.perf_counter()
    src = job["src"]
    needed = sorted({j for s in job["sets"].values() for _, j in s["pairs"] if j is not None})
    pi_s_v1 = src["p"].mean(axis=0)
    bc = bcts_source(src["z"], src["labels"], needed)
    res = {"name": job["name"], "bcts": {int(j): bc[j] for j in needed}, "sets": {}}
    inv = {v: {"p_scale": 0.0, "logit_scale": 0.0, "saturated": 0} for v in ("V5", "V6", "V7", "V8")}
    inv["v8_a_min"] = float("inf")
    for s, d in job["sets"].items():
        z, p, lab, zv, labv = d["z"], d["p"], d["labels"], d["zv"], d["labels_v"]
        pairs = [(c, j) for c, j in d["pairs"] if j is not None]
        cols = [c for c, _ in pairs]
        per0, mac0 = _point(lab, p, cols)
        true = {c: pse.prevalence(lab, c)[0] for c in cols}
        r = {"V0": mac0, "true_prev": {int(c): true[c] for c in cols}}
        # # ---- V5 BCTS+EM and V6 BBSE ----
        p5, p6, z5, z6 = p.copy(), p.copy(), z.copy(), z.copy()
        pri = {"V5": {}, "V6": {}}
        for c, j in pairs:
            b = bc[j]
            zc = b["a"] * z[:, c] + b["b"]
            pt5, it5, ok5 = pse.em_prior(zc, b["pi_s"])
            q = float((ec.sigmoid(zc) >= 0.5).mean())
            pt6, raw6, st6 = bbse_prior(b["tpr"], b["fpr"], q)
            if pt6 is None:
                pt6 = b["pi_s"]
            z5[:, c] = zc + pse.prior_shift_logit(b["pi_s"], pt5)
            z6[:, c] = zc + pse.prior_shift_logit(b["pi_s"], pt6)
            p5[:, c], p6[:, c] = ec.sigmoid(z5[:, c]), ec.sigmoid(z6[:, c])
            pri["V5"][int(c)] = {"pi_s": b["pi_s"], "pi_t": pt5, "iterations": it5, "converged": ok5}
            pri["V6"][int(c)] = {"pi_s": b["pi_s"], "pi_t": pt6, "raw": raw6, "status": st6, "q_t": q}
        for v, pv, zv_ in (("V5", p5, z5), ("V6", p6, z6)):
            per, mac = _point(lab, pv, cols)
            _inv_update(inv[v], per, per0, lab, zv_, pv, cols)
            pts = [pri[v][int(c)]["pi_t"] for c in cols]
            r[v] = {**mac, "prior_err": float(np.mean([abs(pri[v][int(c)]["pi_t"] - true[c]) for c in cols])),
                    "collapsed": int(sum(x < COLLAPSE for x in pts)), "prior": pri[v]}
        r["V6"]["n_clipped"] = int(sum(x["status"] == "clipped" for x in pri["V6"].values()))
        r["V6"]["n_undefined"] = int(sum(x["status"] == "undefined" for x in pri["V6"].values()))
        res.setdefault("probs", {})[s] = {"V5": p5[:, cols], "V6": p6[:, cols]}
        # # ---- V7 few-label prior and V8 few-label Platt ----
        for v in ("V7", "V8"):
            r[v] = {}
        for k in KS:
            vals = {v: {m: [] for m in MET} for v in ("V7", "V8")}
            perr, coll, a_list, b_list, at_bound, unconv = [], [], [], [], 0, 0
            for di, idx in enumerate(d["draws"][str(k)]):
                p7, p8, z7, z8 = p.copy(), p.copy(), z.copy(), z.copy()
                pts = []
                for c, j in pairs:
                    yv = labv[idx, c]
                    pt7 = laplace_prior(yv)
                    pts.append(pt7)
                    z7[:, c] = z[:, c] + pse.prior_shift_logit(float(pi_s_v1[j]), pt7)
                    p7[:, c] = ec.sigmoid(z7[:, c])
                    m = pse.binary_mask(yv)
                    a8, b8, ok8, _, bnd = fit_logistic(zv[idx, c][m], yv[m], lam=PLATT_L2, a_min=A_MIN)
                    a_list.append(a8)
                    b_list.append(b8)
                    at_bound += int(bnd)
                    unconv += int(not ok8)
                    inv["v8_a_min"] = min(inv["v8_a_min"], a8)
                    z8[:, c] = a8 * z[:, c] + b8
                    p8[:, c] = ec.sigmoid(z8[:, c])
                perr.append(float(np.mean([abs(x - true[c]) for x, c in zip(pts, cols)])))
                coll.append(int(sum(x < COLLAPSE for x in pts)))
                for v, pv, zz in (("V7", p7, z7), ("V8", p8, z8)):
                    per, mac = _point(lab, pv, cols)
                    _inv_update(inv[v], per, per0, lab, zz, pv, cols)
                    for m_ in MET:
                        vals[v][m_].append(mac[m_])
                if k == BOOT_K and di == BOOT_DRAW:
                    res["probs"][s]["V7"], res["probs"][s]["V8"] = p7[:, cols], p8[:, cols]
            r["V7"][str(k)] = {**vals["V7"], "prior_err": perr, "collapsed": coll}
            r["V8"][str(k)] = {**vals["V8"], "a_mean": float(np.mean(a_list)), "a_min": float(np.min(a_list)),
                               "b_mean": float(np.mean(b_list)), "at_bound": at_bound, "unconverged": unconv,
                               "fits": len(a_list)}
        res["sets"][s] = r
    res["invariance"] = inv
    res["seconds"] = time.perf_counter() - t0
    return res


# ============================== Task 17 rebuild (identical code path) ==============================

def task17_models(PR, M, runs, labels, queries, mimic_q, train_prev):
    # # literal copy of prior_shift_eval.cmd_analyze model construction (V0-V4), so the values can be compared
    T = {k: M[k]["temperature"]["T"] for k in runs}
    models = {}
    for k in runs:
        base = {s: {"z": PR[k][s]["d"], "p": ec.sigmoid(PR[k][s]["d"])} for s in pse.SETS}
        ad = pse.adapt_model(base, base["mimic_test"]["p"], train_prev, labels, queries, mimic_q)
        for s in pse.SETS:
            ad[s]["p"]["V4"] = ec.sigmoid((base[s]["z"] + ad[s]["delta"]["V1"][None, :]) / T[k])
            ad[s]["p0_T"] = ec.sigmoid(base[s]["z"] / T[k])
        models[k] = ad
    for arm in ("A", "C"):
        base = {}
        for s in pse.SETS:
            pe = np.mean([ec.sigmoid(PR[f"{arm} s{sd}"][s]["d"]) for sd in pse.SEEDS], axis=0)
            base[s] = {"z": pse.logit(pe), "p": pe}
        ad = pse.adapt_model(base, base["mimic_test"]["p"], train_prev, labels, queries, mimic_q)
        for s in pse.SETS:
            ad[s]["p"]["V4"] = np.mean([models[f"{arm} s{sd}"][s]["p"]["V4"] for sd in pse.SEEDS], axis=0)
            ad[s]["p0_T"] = np.mean([ec.sigmoid(PR[f"{arm} s{sd}"][s]["d"] / T[f"{arm} s{sd}"]) for sd in pse.SEEDS],
                                    axis=0)
        models[f"{arm} ens"] = ad
    return models


def model_inputs(PR, key, s):
    # # z and p of a model (or ensemble) on a set; ensembles: p = mean sigmoid(d_s), z = logit(p)
    if key.endswith(" ens"):
        arm = key.split()[0]
        p = np.mean([ec.sigmoid(PR[f"{arm} s{sd}"][s]["d"]) for sd in pse.SEEDS], axis=0)
        return pse.logit(p), p
    d = PR[key][s]["d"]
    return d, ec.sigmoid(d)


def dist(v):
    v = np.asarray(v, dtype=np.float64)
    return {"mean": float(v.mean()), "p2.5": float(np.percentile(v, 2.5)), "p97.5": float(np.percentile(v, 97.5)),
            "n": int(len(v))}


# ============================== main analysis ==============================

def cmd_analyze(a):
    import multiprocessing as mp
    from padchest_task18 import bootstrap_p_parallel
    from train_kad import QUERIES_41
    t_start = time.perf_counter()
    procs = max(1, min(int(a.procs), MAX_PROCS))
    mimic_q = list(QUERIES_41)
    out_dir = Path(a.out)
    with open(Path(a.t17) / "mimic_train_label_counts.json", encoding="utf-8") as fh:
        counts = json.load(fh)
    train_prev = np.array([counts["per_label"][q]["prev_pos_over_rows"] for q in mimic_q])
    runs, M, PR = pse.load_runs(a)
    ref = PR["A s0"]
    all_sets = list(pse.SETS) + [VAL_OF[s] for s in TEST_SETS]
    for key in runs:
        for s in all_sets:
            assert np.array_equal(PR[key][s]["labels"], ref[s]["labels"]), "label arrays differ between runs"
            assert PR[key][s]["queries"] == ref[s]["queries"], "queries differ between runs"
    for s in TEST_SETS:
        assert ref[VAL_OF[s]]["queries"] == ref[s]["queries"], "validation and test queries differ"
    labels = {s: ref[s]["labels"] for s in all_sets}
    queries = {s: ref[s]["queries"] for s in all_sets}
    summary(f"loaded {len(runs)} runs; label arrays identical across runs on {', '.join(all_sets)}; sizes "
            + ", ".join(f"{s} {labels[s].shape[0]}" for s in all_sets))
    for s in TEST_SETS:
        v = labels[VAL_OF[s]]
        summary(f"{VAL_OF[s]}: binary entries {int(pse.binary_mask(v).sum())} of {v.size}")
    res = {"n_boot": a.n_boot, "boot_seed": a.seed, "n_draws": a.draws, "ks": [str(k) for k in KS],
           "bbse_clip": BBSE_CLIP, "platt_l2": PLATT_L2, "a_min": A_MIN, "collapse_threshold": COLLAPSE,
           "boot_k": BOOT_K, "boot_draw": BOOT_DRAW, "procs": procs,
           "definitions": {
               "V5": "BCTS (u = a z + b, NLL, MIMIC test binary entries, in-sample) + EM; pi_s = mean calibrated p on "
                     "all MIMIC test images",
               "V6": "BBSE at calibrated p >= 0.5, TPR/FPR on MIMIC test binary entries, clip [1e-4, 1-1e-4], "
                     "undefined (TPR <= FPR) -> pi_t = pi_s; same calibrated p and pi_s as V5",
               "V7": "pi_t = (n1 + 1) / (k + 2) on k target-validation images, pi_s = mean p on MIMIC test (V1)",
               "V8": "Platt (a, b) on the same k images, mean NLL + 1e-3 (a^2 + b^2), a >= 1e-6",
               "draw": "np.random.default_rng(d).choice(n_val, k, replace=False), d = 0..n_draws-1; k = all: 1 draw",
               "ensemble": "one model: p = mean sigmoid(d_s), z = logit(p) (Task 17)"}}

    # # ---------- 1. rebuild V0-V4 with the Task 17 code and check against task17_analysis.json ----------
    t17m = task17_models(PR, M, runs, labels, queries, mimic_q, train_prev)
    matched = {s: t17m["A s0"][s]["matched"] for s in pse.SETS}
    t17_new = {}
    for k in MODELS:
        for s in pse.SETS:
            for v in pse.VARIANTS:
                _, mac = pse.set_point(labels[s], t17m[k][s]["p"][v], matched[s])
                t17_new.setdefault(k, {}).setdefault(s, {})[v] = mac
    t17_path = Path(a.t17) / "task17_analysis.json"
    t17a = None
    if t17_path.is_file():
        with open(t17_path, encoding="utf-8") as fh:
            t17a = json.load(fh)
        dev = max(abs(t17a["metrics"][k][s][v][m] - t17_new[k][s][v][m]) for k in MODELS for s in pse.SETS
                  for v in pse.VARIANTS for m in list(MET) + ["labels"])
        res["check_reproduces_task17"] = {"max_abs_diff_V0_V4": dev, "models": len(MODELS), "sets": len(pse.SETS),
                                          "variants": list(pse.VARIANTS)}
        summary(f"check: V0-V4 rebuilt vs task17_analysis.json ({len(MODELS)} models x {len(pse.SETS)} sets x 5 "
                f"variants x AUROC/ECE/Brier/AURC): max abs diff {dev:.2e}")
        if dev > 0.0:
            raise AssertionError("V0-V4 do not reproduce Task 17 exactly")
    else:
        res["check_reproduces_task17"] = {"max_abs_diff_V0_V4": None}
        summary("check: task17_analysis.json not found, Task 17 reproduction NOT checked")
    res["t17_metrics"] = {k: {s: t17_new[k][s] for s in TEST_SETS} for k in MODELS}
    # # V1 prior error and collapse (Task 17 EM), matched labels
    res["v1_prior"] = {}
    for k in MODELS:
        for s in TEST_SETS:
            em = t17m[k][s]["em"]
            pts = [e["V1"]["pi_t"] for e in em.values()]
            res["v1_prior"].setdefault(k, {})[s] = {
                "prior_err": float(np.mean([abs(e["V1"]["pi_t"] - e["true_prev"]) for e in em.values()])),
                "source_err": float(np.mean([abs(e["V1"]["pi_s"] - e["true_prev"]) for e in em.values()])),
                "collapsed": int(sum(x < COLLAPSE for x in pts)), "labels": len(pts)}

    # # ---------- 2. V5-V8 per model (worker processes) ----------
    draws = {s: {str(k): draw_indices(labels[VAL_OF[s]].shape[0], k, a.draws) for k in KS} for s in TEST_SETS}
    for s in TEST_SETS:
        nv = labels[VAL_OF[s]].shape[0]
        summary(f"{s}: validation set {VAL_OF[s]} n {nv}; draws per k: "
                + ", ".join(f"{k} {len(draws[s][str(k)])}" for k in KS))
    pairs = {s: pse.match_columns(queries[s], mimic_q) for s in TEST_SETS}
    jobs = []
    for key in MODELS:
        zs, ps_ = model_inputs(PR, key, "mimic_test")
        job = {"name": key, "src": {"z": zs, "p": ps_, "labels": labels["mimic_test"]}, "sets": {}}
        for s in TEST_SETS:
            z, p = model_inputs(PR, key, s)
            zv, _ = model_inputs(PR, key, VAL_OF[s])
            job["sets"][s] = {"z": z, "p": p, "labels": labels[s], "zv": zv, "labels_v": labels[VAL_OF[s]],
                              "pairs": pairs[s], "draws": draws[s]}
        jobs.append(job)
    t0 = time.perf_counter()
    with mp.Pool(procs) as pool:
        out = {r["name"]: r for r in pool.imap_unordered(model_job, jobs)}
    summary(f"V5-V8 computed for {len(out)} models with {procs} processes in {(time.perf_counter() - t0) / 60:.1f} min")

    # # V0 inside the workers must equal Task 17 V0
    dv0 = max(abs(out[k]["sets"][s]["V0"][m] - t17_new[k][s]["V0"][m]) for k in MODELS for s in TEST_SETS for m in MET)
    inv = {v: {"p_scale": max(out[k]["invariance"][v]["p_scale"] for k in MODELS),
               "logit_scale": max(out[k]["invariance"][v]["logit_scale"] for k in MODELS),
               "saturated": int(sum(out[k]["invariance"][v]["saturated"] for k in MODELS)),
               "per_model_saturated": {k: out[k]["invariance"][v]["saturated"] for k in MODELS}}
           for v in ("V5", "V6", "V7", "V8")}
    inv["p_scale"] = max(inv[v]["p_scale"] for v in ("V5", "V6", "V7", "V8"))
    inv["logit_scale"] = max(inv[v]["logit_scale"] for v in ("V5", "V6", "V7", "V8"))
    inv["saturated"] = int(sum(inv[v]["saturated"] for v in ("V5", "V6", "V7", "V8")))
    inv["v8_min_a"] = float(min(out[k]["invariance"]["v8_a_min"] for k in MODELS))
    res["check_worker_v0"] = dv0
    res["auroc_invariance_V5_V8"] = inv
    summary(f"check: V0 in workers vs Task 17 V0: max abs diff {dv0:.2e}")
    summary(f"AUROC invariance V5-V8 (all models, sets, k, draws, labels): probability scale {inv['p_scale']:.2e} "
            f"(saturated p: " + ", ".join(f"{v} {inv[v]['saturated']}" for v in ("V5", "V6", "V7", "V8"))
            + f"), transformed-logit scale {inv['logit_scale']:.2e}; V8 min a "
            f"{inv['v8_min_a']:.4f} (> 0: monotone)")
    if dv0 > 0.0:
        raise AssertionError("worker V0 differs from Task 17 V0")
    if inv["logit_scale"] > 1e-12 or not inv["v8_min_a"] > 0:
        raise AssertionError("a variant changed the ranking of a label")

    # # BCTS source diagnostics
    res["bcts"] = {}
    for k in MODELS:
        b = out[k]["bcts"]
        res["bcts"][k] = {"per_mimic_label": {mimic_q[j]: v for j, v in ((int(j), v) for j, v in b.items())},
                          "a_mean": float(np.mean([v["a"] for v in b.values()])),
                          "a_min": float(min(v["a"] for v in b.values())),
                          "b_mean": float(np.mean([v["b"] for v in b.values()])),
                          "unconverged": int(sum(not v["converged"] for v in b.values())),
                          "src_ece_before": float(np.mean([v["src_ece_before"] for v in b.values()])),
                          "src_ece_after": float(np.mean([v["src_ece_after"] for v in b.values()]))}
        if not res["bcts"][k]["a_min"] > 0:
            raise AssertionError("BCTS slope not positive")
    for k in ("A ens", "C ens"):
        b = res["bcts"][k]
        summary(f"BCTS {k} on MIMIC test (in-sample, {len(out[k]['bcts'])} labels): a mean {b['a_mean']:.3f} (min "
                f"{b['a_min']:.3f}), b mean {b['b_mean']:+.3f}; source ECE {b['src_ece_before']:.4f} -> "
                f"{b['src_ece_after']:.4f}; unconverged {b['unconverged']}")

    # # ---------- 3. tables ----------
    res["metrics"], res["prior_error"], res["v8_fit"] = {}, {}, {}
    for k in MODELS:
        for s in TEST_SETS:
            r = out[k]["sets"][s]
            row = {"V0": t17_new[k][s]["V0"], "V1": t17_new[k][s]["V1"], "V3": t17_new[k][s]["V3"],
                   "V5": {m: r["V5"][m] for m in MET}, "V6": {m: r["V6"][m] for m in MET}}
            for v in ("V7", "V8"):
                for kk in KS:
                    row[f"{v}@{kk}"] = {m: dist(r[v][str(kk)][m]) for m in MET}
            res["metrics"].setdefault(k, {})[s] = row
            pe = {"V1": res["v1_prior"][k][s],
                  "V5": {"prior_err": r["V5"]["prior_err"], "collapsed": r["V5"]["collapsed"], "prior": r["V5"]["prior"]},
                  "V6": {"prior_err": r["V6"]["prior_err"], "collapsed": r["V6"]["collapsed"], "prior": r["V6"]["prior"],
                         "n_clipped": r["V6"]["n_clipped"], "n_undefined": r["V6"]["n_undefined"]},
                  "labels": len(matched[s]), "true_prev": r["true_prev"]}
            for kk in KS:
                pe[f"V7@{kk}"] = {"prior_err": dist(r["V7"][str(kk)]["prior_err"]),
                                  "collapsed": dist(r["V7"][str(kk)]["collapsed"])}
                res["v8_fit"].setdefault(k, {}).setdefault(s, {})[str(kk)] = {
                    x: r["V8"][str(kk)][x] for x in ("a_mean", "a_min", "b_mean", "at_bound", "unconverged", "fits")}
            res["prior_error"].setdefault(k, {})[s] = pe
    for s in TEST_SETS:
        for k in ("A ens", "C ens"):
            m = res["metrics"][k][s]
            summary(f"{s} {k} ECE V0 {m['V0']['ece']:.4f} V3 {m['V3']['ece']:.4f} V5 {m['V5']['ece']:.4f} V6 "
                    f"{m['V6']['ece']:.4f} V7@100 {m['V7@100']['ece']['mean']:.4f} V8@100 {m['V8@100']['ece']['mean']:.4f}"
                    f" | Brier V0 {m['V0']['brier']:.4f} V3 {m['V3']['brier']:.4f} V5 {m['V5']['brier']:.4f} V6 "
                    f"{m['V6']['brier']:.4f} V7@100 {m['V7@100']['brier']['mean']:.4f} V8@100 "
                    f"{m['V8@100']['brier']['mean']:.4f}")
            pe = res["prior_error"][k][s]
            summary(f"{s} {k} prior error V1 {pe['V1']['prior_err']:.4f} ({pe['V1']['collapsed']} collapsed) V5 "
                    f"{pe['V5']['prior_err']:.4f} ({pe['V5']['collapsed']}) V6 {pe['V6']['prior_err']:.4f} "
                    f"({pe['V6']['collapsed']}; clipped {pe['V6']['n_clipped']}, undefined {pe['V6']['n_undefined']})"
                    f" V7@100 {pe['V7@100']['prior_err']['mean']:.4f} V7@all {pe['V7@all']['prior_err']['mean']:.4f}")

    # # ---------- 4. C - A point differences (per draw for V7/V8) ----------
    res["c_minus_a"] = {}
    for s in TEST_SETS:
        for tag, ka, kc in PAIRS:
            d = {}
            for v in ("V0", "V1", "V3", "V5", "V6"):
                ma, mc = res["metrics"][ka][s][v], res["metrics"][kc][s][v]
                d[v] = {m: mc[m] - ma[m] for m in MET}
            for v in ("V7", "V8"):
                for kk in KS:
                    ra, rc = out[ka]["sets"][s][v][str(kk)], out[kc]["sets"][s][v][str(kk)]
                    d[f"{v}@{kk}"] = {m: dist(np.array(rc[m]) - np.array(ra[m])) for m in MET}
                    d[f"{v}@{kk}"]["share_draws_C_better_ece"] = float(np.mean(np.array(rc["ece"]) < np.array(ra["ece"])))
                    d[f"{v}@{kk}"]["share_draws_C_better_brier"] = float(np.mean(np.array(rc["brier"])
                                                                                 < np.array(ra["brier"])))
            res["c_minus_a"][f"{tag}/{s}"] = d
        e = res["c_minus_a"][f"ensemble/{s}"]
        summary(f"C-A ensemble {s} ECE: V0 {e['V0']['ece']:+.4f} V3 {e['V3']['ece']:+.4f} V5 {e['V5']['ece']:+.4f} "
                f"V6 {e['V6']['ece']:+.4f} V7@100 {e['V7@100']['ece']['mean']:+.4f} [{e['V7@100']['ece']['p2.5']:+.4f},"
                f" {e['V7@100']['ece']['p97.5']:+.4f}] V8@100 {e['V8@100']['ece']['mean']:+.4f} "
                f"[{e['V8@100']['ece']['p2.5']:+.4f}, {e['V8@100']['ece']['p97.5']:+.4f}]")

    # # ---------- 5. paired bootstrap C - A (parameters of draw 0 held fixed) ----------
    res["bootstrap"] = {}
    for s in TEST_SETS:
        cols = matched[s]
        lab = labels[s][:, cols]
        if s == "chexpert_test" and t17a is not None and a.n_boot == 1000 and a.seed == 0:
            # # check: the parallel bootstrap reproduces Task 17's V0 bootstrap (s0, CheXpert) exactly
            pa = (t17m["A s0"][s]["p"]["V0"][:, cols], t17m["A s0"][s]["p0_T"][:, cols])
            pc = (t17m["C s0"][s]["p"]["V0"][:, cols], t17m["C s0"][s]["p0_T"][:, cols])
            r = bootstrap_p_parallel(lab, *pa, *pc, a.n_boot, a.seed, procs=procs)
            res["check_bootstrap_reproduces_task17"] = pse.boot_dev(t17a["bootstrap"][f"C-A s0 V0/{s}"], r)
            summary(f"check: parallel bootstrap vs Task 17 V0 bootstrap (s0, {s}): max abs diff "
                    f"{res['check_bootstrap_reproduces_task17']:.2e}")
            if res["check_bootstrap_reproduces_task17"] > 1e-12:
                raise AssertionError("bootstrap does not reproduce Task 17")
        for tag, ka, kc in PAIRS:
            for v in ("V5", "V6", "V7", "V8"):
                t0 = time.perf_counter()
                pa, pc = out[ka]["probs"][s][v], out[kc]["probs"][s][v]
                r = bootstrap_p_parallel(lab, pa, pa, pc, pc, a.n_boot, a.seed, procs=procs)
                r.pop("ece_T", None)
                name = v if v in ("V5", "V6") else f"{v}@{BOOT_K} draw {BOOT_DRAW}"
                res["bootstrap"][f"C-A {tag} {name}/{s}"] = r
                summary(f"bootstrap C-A {tag} {name} {s}: {pse.boot_line(r)} ({time.perf_counter() - t0:.0f} s)")

    # # ---------- 6. verdict helpers ----------
    ver = {}
    for s in TEST_SETS:
        for k in MODELS:
            m = res["metrics"][k][s]
            gain = m["V0"]["ece"] - m["V3"]["ece"]
            frac = {str(kk): ((m["V0"]["ece"] - m[f"V7@{kk}"]["ece"]["mean"]) / gain if gain > 0 else float("nan"))
                    for kk in KS}
            ok = [kk for kk in KS if np.isfinite(frac[str(kk)]) and frac[str(kk)] >= 0.8]
            ver.setdefault("v7_fraction_of_oracle_ece_gain", {}).setdefault(s, {})[k] = {
                "v0_minus_v3": gain, "fraction": frac, "smallest_k_80pct": str(ok[0]) if ok else None}
    # # best practical variant (pre-registered): among V5, V6, V7@100, V8@100, lowest mean ECE over A ens and C ens
    # # averaged over both test sets
    cand = {"V5": lambda m: m["V5"]["ece"], "V6": lambda m: m["V6"]["ece"],
            "V7@100": lambda m: m["V7@100"]["ece"]["mean"], "V8@100": lambda m: m["V8@100"]["ece"]["mean"]}
    score = {c: float(np.mean([f(res["metrics"][k][s]) for k in ("A ens", "C ens") for s in TEST_SETS]))
             for c, f in cand.items()}
    ver["best_practical"] = {"rule": "lowest mean ECE over A ens and C ens and both test sets among V5, V6, V7@100, "
                                     "V8@100", "scores": score, "best": min(score, key=score.get)}
    res["verdict_helpers"] = ver
    summary(f"best practical variant (pre-registered rule): {ver['best_practical']['best']}; mean ECE "
            + ", ".join(f"{c} {v:.4f}" for c, v in score.items()))
    for s in TEST_SETS:
        x = ver["v7_fraction_of_oracle_ece_gain"][s]
        summary(f"{s} V7 smallest k with >= 80 % of the V0->V3 ECE gain: A ens {x['A ens']['smallest_k_80pct']}, "
                f"C ens {x['C ens']['smallest_k_80pct']}")

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "task19_analysis.json"
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, default=float)
    summary(f"written {path.name}; {(time.perf_counter() - t_start) / 60:.1f} min")
    return 0


def main():
    ap = argparse.ArgumentParser(description="Task 19 robust prior estimation (aggregates only).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("analyze")
    s.add_argument("--out", default=os.path.join(P["kad_runs"], "task19_eval"))
    s.add_argument("--t15", default=os.path.join(P["kad_runs"], "task15_eval"))
    s.add_argument("--t16", default=os.path.join(P["kad_runs"], "task16_eval"))
    s.add_argument("--t17", default=os.path.join(P["kad_runs"], "task17_eval"))
    s.add_argument("--n-boot", type=int, default=1000)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--draws", type=int, default=N_DRAWS)
    s.add_argument("--procs", type=int, default=MAX_PROCS)
    s.add_argument("--log-dir", default=P["physionet_logs"], help="# full log file here; '' = no log file")
    a = ap.parse_args()
    if is_inside(a.out, REPO_ROOT) or is_inside(a.out, P["physionet"]):
        summary("REFUSED: --out must be outside the repository and outside the PhysioNet folder")
        return 1
    if any(is_inside(a.out, x) for x in (a.t15, a.t16, a.t17)):
        summary("REFUSED: --out must not be a Task 15, 16 or 17 folder")
        return 1
    if a.log_dir:
        open_log(a.log_dir)
        summary("full log opened in the log folder")
    return cmd_analyze(a)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as err:  # noqa: BLE001
        if _LOG["fh"] is not None:
            import traceback
            traceback.print_exc(file=_LOG["fh"])
        summary(f"FAILED {type(err).__name__}")
        sys.exit(1)
