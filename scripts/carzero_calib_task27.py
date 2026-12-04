# Task 27: the Task 17 / 19 / 21 / 22 / 26 calibration analysis, run on CARZero's predictions (second zero-shot model).
# Runs in .venv. Reuses the earlier scripts' functions unchanged (imported, never modified):
#   site_calibration_task21: SiteEval, site_job (V9 m grid), select_m, gain_share, shrink_prior, clip_prior,
#                            binary_counts, _getp_shift, DET10_TO_NIH, det10_config, M_GRID, KS, SEL_K
#   calibprompt_task26:      metrics_job (V0, V3, V7, V9t, V9s, V8 with ECE, ACE, MCE, KDE-ECE, Brier, AURC over the
#                            same default_rng(d) draws, d = 0..49), per_class, macros, FULL_KEYS, DRAW_KEYS
#   prior_shift_eval:        em_prior (V1), prior_shift_logit, prevalence, binary_mask, match_columns
#   robust_prior_eval:       bcts_source, bbse_prior (V5, V6), laplace_prior, draw_indices, COLLAPSE
#   eval_calibration:        fit_temperature (one T on NIH val5000, as Tasks 15/16), sigmoid, auroc
# Inputs: <runs>\carzero\preds\pred_*.npz (carzero_task27.py predict), the Task 21 / 22 split masks (read only) and,
# for the side-by-side, the KAD analysis JSONs of Tasks 19, 21, 22 and 26 (read only).
# Probability: p = sigmoid(CARZero score) (see carzero_task27.py); z = score.
# Classes and pools exactly as for KAD: NIH 13 (Task 17 match), CheXpert 5, PadChest test part 192 (16 seen / 176
# unseen), ChestX-Det10 8 calibratable, Open-I 18; pools NIH val5000, CheXpert val, PadChest 20 % patients,
# NIH val5000 minus the 19 shared patients, Open-I 20 % reports.
# V1 / V5 / V6 need a MIMIC label for the class (source fit / pi_s on MIMIC test): NIH 13, CheXpert 5, PadChest seen 16,
# ChestX-Det10 and Open-I by class-name match (Task 17 rule + the listed synonyms).
#
# DATA PROTECTION: console = SUMMARY lines with aggregates only; full log in <physionet>\_logs (MIMIC predictions are
# read). Output: <runs>\carzero\task27_analysis.json (aggregates only).
#
# Usage: .venv\Scripts\python.exe -I scripts\carzero_calib_task27.py analyze [--procs 6]
import argparse
import datetime
import json
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(1, str(Path(__file__).resolve().parent))
import kadwrap  # noqa: E402,F401  (first: offline env + stubs)
import numpy as np  # noqa: E402

import calibprompt_task26 as ct  # noqa: E402
import eval_calibration as ec  # noqa: E402
import padchest_task18 as t18  # noqa: E402
import prior_shift_eval as pse  # noqa: E402
import robust_prior_eval as rpe  # noqa: E402
import site_calibration_task21 as sc  # noqa: E402
from kadwrap.paths import P, REPO_ROOT, is_inside  # noqa: E402

SITES = ("nih", "chexpert", "padchest", "det10", "openi")
KS = sc.KS                      # # (10, 25, 50, 100, 200, 500)
N_DRAWS = 50
DET10_TO_MIMIC = {"Atelectasis": "atelectasis", "Calcification": "calcification", "Consolidation": "consolidation",
                  "Effusion": "pleural effusion", "Emphysema": "emphysema", "Fibrosis": None, "Fracture": "fracture",
                  "Mass": "mass", "Nodule": "nodule", "Pneumothorax": "pneumothorax"}
SHARE = 0.8


def out_root():
    return Path(P["runs"]) / "carzero"


def check_out(path):
    if not is_inside(path, out_root()) or is_inside(path, REPO_ROOT):
        raise ValueError("refusing to write outside <runs>\\carzero")


class Log:
    def __init__(self, tag):
        d = Path(P["physionet_logs"])
        os.makedirs(d, exist_ok=True)
        self.path = d / f"task27_{tag}_{datetime.datetime.now():%Y%m%d_%H%M%S}.log"
        self.fh = open(self.path, "a", encoding="utf-8", buffering=1)

    def info(self, msg):
        self.fh.write(f"{datetime.datetime.now():%H:%M:%S} {msg}\n")

    def summary(self, msg):
        self.info("SUMMARY " + msg)
        print(f"SUMMARY {msg}", file=sys.__stdout__, flush=True)


def load_cz():
    out = {}
    for f in sorted((out_root() / "preds").glob("pred_*.npz")):
        with np.load(f) as z:
            out[f.stem[5:]] = {"d": z["d"].astype(np.float64), "labels": z["labels"].astype(np.float64),
                               "queries": [str(q) for q in z["queries"]],
                               "label_names": [str(q) for q in z["label_names"]]}
    return out


def kad_labels():
    # # the label arrays of the KAD prediction sets (A s0), to check that CARZero saw the same rows
    k = {}
    a = ec.load_preds(Path(P["kad_runs"]) / "task15_eval" / "A")
    for s in ("nih_test", "nih_val5000", "chexpert_test", "chexpert_val"):
        k[s] = a[s]["labels"]
    k["padchest"] = ec.load_preds(Path(P["kad_runs"]) / "task20_eval" / "A")["padchest"]["labels"]
    k["chestxdet10_test"] = ec.load_preds(Path(P["kad_runs"]) / "task21_eval" / "A")["chestxdet10_test"]["labels"]
    k["openi"] = ec.load_preds(Path(P["kad_runs"]) / "task22_eval" / "A")["openi_kad"]["labels"]
    return k


def build_sites(CZ):
    # # per site: job inputs in the Task 21 / 22 layout (z, p, lab, zv, labv, pi_s, pi0, true, cols, groups) plus
    # # the MIMIC source columns for V1 / V5 / V6
    from kadwrap.padchest import kad_padchest_queries
    from train_kad import QUERIES_41
    import openi_task22 as op
    mimic_q = list(QUERIES_41)
    m = CZ["mimic_test"]
    mq = m["queries"]
    S = {}

    def src(prompts):
        cols = [mq.index(p) for p in prompts]
        return m["d"][:, cols], m["labels"]

    def mk(site, z, lab, zv, labv, prompts, cols, groups, mimic_cols, extra=None):
        zs, ylab = src(prompts)
        p = ec.sigmoid(z)
        pi_s = ec.sigmoid(zs).mean(axis=0)
        S[site] = {"site": site, "model": "CARZero", "z": z, "p": p, "lab": lab, "zv": zv, "labv": labv,
                   "pi_s": pi_s, "pi0": p.mean(axis=0), "true": {c: pse.prevalence(lab, c)[0] for c in cols},
                   "cols": cols, "groups": groups, "n_draws": N_DRAWS, "z_src": zs, "y_src": ylab,
                   "mimic_cols": mimic_cols, "prompts": prompts, **(extra or {})}

    # # NIH / CheXpert: Task 17 matching against the 41 MIMIC labels (NIH fibrosis has none -> 13 classes)
    for site, test, val in (("nih", "nih_test", "nih_val5000"), ("chexpert", "chexpert_test", "chexpert_val")):
        t, v = CZ[test], CZ[val]
        names = list(ec.NIH_Q) if site == "nih" else list(ec.CHEX_Q)
        K = len(names)
        pairs = pse.match_columns(names, mimic_q)
        lab = t["labels"]
        cols = [c for c, j in pairs if j is not None and len(np.unique(lab[:, c][pse.binary_mask(lab[:, c])])) == 2]
        mk(site, t["d"][:, :K], lab, v["d"][:, :K], v["labels"], t["queries"][:K], cols, {"all": cols},
           {c: j for c, j in pairs if j is not None})
    # # PadChest: Task 21 patient split
    q193 = kad_padchest_queries()
    split = np.load(Path(P["kad_runs"]) / "task21_eval" / "padchest_split.npz")["calibration_pool"]
    te, po = np.where(~split)[0], np.where(split)[0]
    pc = CZ["padchest"]
    lab = pc["labels"][te]
    cols = [c for c in range(len(q193)) if 0 < lab[:, c].sum() < len(lab)]
    seen = t18.seen_mapping(q193, mimic_q)
    mk("padchest", pc["d"][te], lab, pc["d"][po], pc["labels"][po], pc["queries"], cols,
       {"all": cols, "seen": [c for c in cols if c in seen], "unseen": [c for c in cols if c not in seen]},
       dict(seen), {"excluded_classes": len(q193) - len(cols)})
    # # ChestX-Det10: pool = NIH val5000 minus the overlapping patients, labels mapped from NIH (Task 21)
    classes, _ = sc.det10_config()
    det10_pool = np.load(Path(P["kad_runs"]) / "task21_eval" / "det10_nih_match.npz")["val5000_pool"]
    pool_rows = np.where(det10_pool)[0]
    v = CZ["nih_val5000"]
    nd = len(classes)
    zv = v["d"][pool_rows][:, len(ec.NIH_Q):len(ec.NIH_Q) + nd]
    labv = np.full((len(pool_rows), nd), np.nan)
    for c, cl in enumerate(classes):
        if sc.DET10_TO_NIH[cl] is not None:
            labv[:, c] = v["labels"][pool_rows, list(ec.NIH_Q).index(sc.DET10_TO_NIH[cl])]
    d = CZ["chestxdet10_test"]
    lab = d["labels"]
    cols = [c for c, cl in enumerate(classes) if sc.DET10_TO_NIH[cl] is not None and 0 < lab[:, c].sum() < len(lab)]
    mk("det10", d["d"], lab, zv, labv, d["queries"], cols, {"all": cols},
       {c: mimic_q.index(DET10_TO_MIMIC[cl]) for c, cl in enumerate(classes) if DET10_TO_MIMIC[cl] is not None})
    # # Open-I: Task 22 report split
    cal = np.load(Path(P["kad_runs"]) / "task22_eval" / "openi_split.npz")["calibration_pool"]
    te, po = np.where(~cal)[0], np.where(cal)[0]
    o = CZ["openi"]
    lab = o["labels"][te]
    cols = [c for c in range(lab.shape[1]) if 0 < lab[:, c].sum() < len(lab)]
    pairs = pse.match_columns(list(op.Q_KAD), mimic_q)
    mk("openi", o["d"][te], lab, o["d"][po], o["labels"][po], o["queries"], cols, {"all": cols},
       {c: j for c, j in pairs if j is not None})
    return S


# ============================== unsupervised variants and extras (one job per site) ==============================

def extras_job(job):
    # # TS (job["T"]), V1 (EM, Task 17), V5 (BCTS + EM) and V6 (BBSE) (Task 19), V9t@0, prior errors and zero-positive
    # # shares of V7 / V9t / V9s for every k, AUROC invariance of every prior variant
    t0 = time.perf_counter()
    z, p, lab, labv = job["z"], job["p"], job["lab"], job["labv"]
    cols, pi_s, pi0, true = job["cols"], job["pi_s"], job["pi0"], job["true"]
    se = sc.SiteEval(lab, cols, job["groups"])
    keys = ct.FULL_KEYS
    res = {"site": job["site"]}
    per0 = ct.per_class(se, lambda c: p[:, c], ("auroc",))
    inv = {"max_abs_auroc_diff": 0.0, "saturated": 0}

    def check(getp, cc):
        for c in cc:
            pc = getp(c)
            inv["saturated"] += int(((pc == 0.0) | (pc == 1.0)).sum())
            y = lab[:, c]
            m = pse.binary_mask(y)
            inv["max_abs_auroc_diff"] = max(inv["max_abs_auroc_diff"], abs(ec.auroc(y[m], pc[m]) - per0[c][0]))

    # # temperature scaling (one T for the model, fitted on NIH val5000 like Tasks 15/16)
    T = job["T"]
    res["TS"] = ct.macros(se, ct.per_class(se, lambda c: ec.sigmoid(z[:, c] / T), keys), keys)
    # # V9t@0
    d90 = {c: pse.prior_shift_logit(pi_s[c], sc.clip_prior(pi0[c])) for c in cols}
    res["V9t@0"] = ct.macros(se, ct.per_class(se, sc._getp_shift(z, d90), keys), keys)
    res["V9t@0_prior_err"] = float(np.mean([abs(pi0[c] - true[c]) for c in cols]))
    check(sc._getp_shift(z, d90), cols)
    # # V1 / V5 / V6 on the classes with a MIMIC label; other classes keep V0 inside the macro
    mc = {c: j for c, j in job["mimic_cols"].items() if c in cols}
    res["unsup_classes"] = sorted(int(c) for c in mc)
    js = sorted(set(range(job["z_src"].shape[1])))
    ysrc = np.full((job["z_src"].shape[0], job["z_src"].shape[1]), np.nan)
    for c, j in mc.items():
        ysrc[:, c] = job["y_src"][:, j]
    bc = rpe.bcts_source(job["z_src"], ysrc, [c for c in js if c in mc])
    pri = {"V1": {}, "V5": {}, "V6": {}}
    dl = {"V1": {}, "V5": {}, "V6": {}}
    zt = {"V5": {}, "V6": {}}
    for c in mc:
        pt1, it1, ok1 = pse.em_prior(z[:, c], float(pi_s[c]))
        dl["V1"][c] = pse.prior_shift_logit(float(pi_s[c]), pt1)
        pri["V1"][c] = {"pi_s": float(pi_s[c]), "pi_t": pt1, "iterations": it1, "converged": ok1}
        b = bc[c]
        zc = b["a"] * z[:, c] + b["b"]
        pt5, it5, ok5 = pse.em_prior(zc, b["pi_s"])
        q = float((ec.sigmoid(zc) >= 0.5).mean())
        pt6, raw6, st6 = rpe.bbse_prior(b["tpr"], b["fpr"], q)
        if pt6 is None:
            pt6 = b["pi_s"]
        zt["V5"][c] = zc + pse.prior_shift_logit(b["pi_s"], pt5)
        zt["V6"][c] = zc + pse.prior_shift_logit(b["pi_s"], pt6)
        pri["V5"][c] = {"pi_s": b["pi_s"], "pi_t": pt5, "iterations": it5, "converged": ok5}
        pri["V6"][c] = {"pi_s": b["pi_s"], "pi_t": pt6, "raw": raw6, "status": st6}

    def gp(v):
        if v == "V1":
            return lambda c: ec.sigmoid(z[:, c] + dl["V1"][c]) if c in mc else p[:, c]
        return lambda c: ec.sigmoid(zt[v][c]) if c in mc else p[:, c]

    for v in ("V1", "V5", "V6"):
        res[v] = ct.macros(se, ct.per_class(se, gp(v), keys), keys)
        check(gp(v), list(mc))
        pts = [pri[v][c]["pi_t"] for c in mc]
        res[f"{v}_prior"] = {"prior_err": float(np.mean([abs(pri[v][c]["pi_t"] - true[c]) for c in mc])),
                             "prior_err_none": float(np.mean([abs(pi_s[c] - true[c]) for c in mc])),
                             "collapsed": int(sum(x < rpe.COLLAPSE for x in pts)), "of": len(pts),
                             "per_class": {int(c): {**pri[v][c], "true": true[c]} for c in mc}}
    res["V6_prior"]["n_clipped"] = int(sum(pri["V6"][c]["status"] == "clipped" for c in mc))
    res["V6_prior"]["n_undefined"] = int(sum(pri["V6"][c]["status"] == "undefined" for c in mc))
    res["bcts"] = {int(c): {k: bc[c][k] for k in ("a", "b", "converged", "src_ece_before", "src_ece_after")} for c in mc}
    # # V3 invariance
    d3 = {c: pse.prior_shift_logit(pi_s[c], true[c]) for c in cols}
    check(sc._getp_shift(z, d3), cols)
    # # prior errors and zero-positive shares of V7 / V9t / V9s
    n_pool = labv.shape[0]
    msel = job["m_sel"]
    res["prior_err"], res["zero_pos"] = {}, {}
    for k in KS:
        if k > n_pool:
            continue
        acc = {v: [] for v in ("V7", "V9t", "V9s")}
        zero = 0
        for idx in rpe.draw_indices(n_pool, k, N_DRAWS):
            cnt = {c: sc.binary_counts(labv[idx, c]) for c in cols}
            zero += sum(cnt[c][0] == 0 for c in cols)
            pis = {"V7": {c: rpe.laplace_prior(labv[idx, c]) for c in cols},
                   "V9t": {c: sc.shrink_prior(cnt[c][0], cnt[c][1], msel["V9t"], pi0[c]) for c in cols},
                   "V9s": {c: sc.shrink_prior(cnt[c][0], cnt[c][1], msel["V9s"], pi_s[c]) for c in cols}}
            for v in acc:
                acc[v].append(float(np.mean([abs(pis[v][c] - true[c]) for c in cols])))
        res["prior_err"][str(k)] = {v: rpe.dist(x) for v, x in acc.items()}
        res["zero_pos"][str(k)] = zero / (N_DRAWS * len(cols))
    res["invariance"] = inv
    res["seconds"] = time.perf_counter() - t0
    return res


def draw0_invariance(job, r, k):
    # # AUROC of draw 0 of V7 / V9t / V9s / V8 (deltas and Platt parameters returned by metrics_job) against V0
    z, lab, cols = job["z"], job["lab"], job["cols"]
    mx, sat = 0.0, 0
    for v, d0 in r["draw0"].items():
        for c in cols:
            pc = ec.sigmoid(d0[c][0] * z[:, c] + d0[c][1]) if v == "V8" else ec.sigmoid(z[:, c] + d0[c])
            sat += int(((pc == 0.0) | (pc == 1.0)).sum())
            y = lab[:, c]
            m = pse.binary_mask(y)
            mx = max(mx, abs(ec.auroc(y[m], pc[m]) - ec.auroc(y[m], z[m, c])))
    return mx, sat


def _g(arr, groups, keys):
    return {g: {k: float(arr[gi, j]) for j, k in enumerate(keys)} for gi, g in enumerate(groups)}


def _gd(arrs, groups, keys):
    a = np.asarray(arrs)
    return {g: {k: rpe.dist(a[:, gi, j]) for j, k in enumerate(keys)} for gi, g in enumerate(groups)}


def smallest_k(shares, v):
    for k in KS:
        s = shares.get(f"{v}@{k}")
        if s is not None and s >= SHARE:
            return k
    return None


# ============================== KAD side-by-side (read only) ==============================

def kad_side(log):
    R = Path(P["kad_runs"])
    t19 = json.load(open(R / "task19_eval" / "task19_analysis.json", encoding="utf-8"))
    t21 = json.load(open(R / "task21_eval" / "task21_analysis.json", encoding="utf-8"))
    t22 = json.load(open(R / "task22_eval" / "task22_analysis.json", encoding="utf-8"))
    t26 = json.load(open(R / "task26_eval" / "task26_metrics.json", encoding="utf-8"))
    return {"t19": t19, "t21": t21, "t22": t22, "t26": t26}


# ============================== analyze ==============================

def cmd_analyze(a, log):
    import multiprocessing as mp
    t_start = time.perf_counter()
    CZ = load_cz()
    need = ("nih_test", "nih_val5000", "chexpert_test", "chexpert_val", "padchest", "chestxdet10_test", "openi",
            "mimic_test")
    missing = [s for s in need if s not in CZ]
    if missing:
        raise RuntimeError(f"missing CARZero prediction sets: {missing}")
    KL = kad_labels()
    lab_eq = {s: bool(np.array_equal(np.nan_to_num(CZ[s]["labels"], nan=-9), np.nan_to_num(KL[s], nan=-9)))
              for s in KL}
    log.summary(f"labels equal to the KAD prediction sets (same images, same order): {lab_eq}")
    if not all(lab_eq.values()):
        raise AssertionError("CARZero labels differ from the KAD prediction sets")
    # # temperature: one T on NIH val5000 (14 NIH prompts, all entries), as eval_calibration did for KAD
    v = CZ["nih_val5000"]
    T, nll_t, nll_1 = ec.fit_temperature(v["d"][:, :len(ec.NIH_Q)], v["labels"])
    log.summary(f"temperature on NIH val5000: T = {T:.4f} (NLL {nll_1:.4f} -> {nll_t:.4f})")
    S = build_sites(CZ)
    res = {"model": "CARZero", "probability": "sigmoid(score)", "n_draws": N_DRAWS, "ks": list(KS),
           "temperature": {"T": T, "nll_at_1": nll_1, "nll_at_T": nll_t}, "labels_equal_kad": lab_eq, "sites": {}}
    for site in SITES:
        s = S[site]
        pv = [abs(float(np.nanmean(s["labv"][:, c][pse.binary_mask(s["labv"][:, c])])) - s["true"][c])
              for c in s["cols"]]
        res["sites"][site] = {"n_test": int(s["lab"].shape[0]), "n_pool": int(s["labv"].shape[0]),
                              "classes": len(s["cols"]), "groups": {g: len(c) for g, c in s["groups"].items()},
                              "pool_vs_test_prev_absdiff": float(np.mean(pv)),
                              "unsup_classes": len([c for c in s["mimic_cols"] if c in s["cols"]]),
                              "mean_p_test": float(np.mean([s["p"][:, c].mean() for c in s["cols"]])),
                              "prevalence_test": float(np.mean([s["true"][c] for c in s["cols"]])),
                              "mean_pi_s": float(np.mean([s["pi_s"][c] for c in s["cols"]]))}
        log.summary(f"site {site}: test {s['lab'].shape[0]}, pool {s['labv'].shape[0]}, classes "
                    f"{ {g: len(c) for g, c in s['groups'].items()} }, V1/V5/V6 classes "
                    f"{res['sites'][site]['unsup_classes']}; mean p {res['sites'][site]['mean_p_test']:.4f}, "
                    f"prevalence {res['sites'][site]['prevalence_test']:.4f}, pi_s {res['sites'][site]['mean_pi_s']:.4f}"
                    f"; |pool - test prev| {np.mean(pv):.4f}")
    lean = {site: {k: v_ for k, v_ in S[site].items() if k not in ("z_src", "y_src")} for site in SITES}
    procs = max(1, int(a.procs))
    # # ---------- phase 1: V9 m grid at k = 25 (Task 21 site_job) and leave-one-site-out m ----------
    t0 = time.perf_counter()
    with mp.Pool(min(procs, len(SITES))) as pool:
        grid = {r["site"]: r for r in pool.imap_unordered(sc.site_job, [{**lean[s], "mode": "grid"} for s in SITES])}
    msel, res["m_selection"] = {s: {} for s in SITES}, {}
    for v in sc.PI0_VARIANTS:
        crit = {s: grid[s]["grid"][v]["ece_mean"] for s in SITES}
        res["m_selection"][v] = {"criterion_per_site": crit, "per_site": {}}
        for s in SITES:
            m, scores = sc.select_m(crit, s)
            m_in, _ = sc.select_m({s: crit[s], "_": crit[s]}, "_")
            msel[s][v] = m
            res["m_selection"][v]["per_site"][s] = {"m": m, "loso_scores": scores, "in_sample_m": m_in}
    log.summary(f"phase 1 m grid {(time.perf_counter() - t0) / 60:.1f} min; m (leave-one-site-out over CARZero's 5 "
                f"sites): " + "; ".join(f"{s} V9t {msel[s]['V9t']} V9s {msel[s]['V9s']}" for s in SITES))
    # # ---------- phase 2: metrics_job (base + every k) and extras_job ----------
    t0 = time.perf_counter()
    jobs = []
    for s in SITES:
        jobs.append({**lean[s], "part": "base", "m_sel": msel[s]})
        for k in KS:
            if k <= S[s]["labv"].shape[0]:
                jobs.append({**lean[s], "part": k, "m_sel": msel[s]})
    jobs.sort(key=lambda j: -(j["z"].size * (1 if j["part"] == "base" else 3)))
    ejobs = [{**S[s], "T": T, "m_sel": msel[s]} for s in SITES]
    full, extra = {}, {}
    with mp.Pool(procs, maxtasksperchild=4) as pool:
        ar = pool.map_async(extras_job, ejobs, chunksize=1)
        for r in pool.imap_unordered(ct.metrics_job, jobs):
            full[(r["site"], r["part"])] = r
            log.info(f"metrics job {r['site']} {r['part']} done in {r['seconds']:.0f} s")
        for r in ar.get():
            extra[r["site"]] = r
    log.summary(f"phase 2 ({len(jobs)} metric jobs + {len(ejobs)} extras jobs): {(time.perf_counter() - t0) / 60:.1f} min")
    # # ---------- tables ----------
    res["metrics"], res["prior"], res["gain_share"], res["smallest_k_80"], res["v8_fit"] = {}, {}, {}, {}, {}
    inv_max, sat = 0.0, 0
    for s in SITES:
        G = list(S[s]["groups"])
        b = full[(s, "base")]
        e = extra[s]
        out = {"V0": _g(b["V0"], G, ct.FULL_KEYS), "V3": _g(b["V3"], G, ct.FULL_KEYS),
               "TS": _g(e["TS"], G, ct.FULL_KEYS), "V9t@0": _g(e["V9t@0"], G, ct.FULL_KEYS)}
        for v in ("V1", "V5", "V6"):
            out[v] = _g(e[v], G, ct.FULL_KEYS)
        for k in KS:
            if (s, k) not in full:
                continue
            r = full[(s, k)]
            for v in ("V7", "V9t", "V9s", "V8"):
                out[f"{v}@{k}"] = _gd(r[f"{v}@{k}"], G, ct.DRAW_KEYS)
            res["v8_fit"].setdefault(s, {})[str(k)] = {x: float(r["v8_info"][x]) for x in r["v8_info"]}
            mx, st = draw0_invariance(S[s], r, k)
            inv_max, sat = max(inv_max, mx), sat + st
        res["metrics"][s] = out
        res["prior"][s] = {"V9t@0": e["V9t@0_prior_err"], "V1": e["V1_prior"], "V5": e["V5_prior"],
                           "V6": e["V6_prior"], "by_k": e["prior_err"], "zero_pos": e["zero_pos"], "bcts": e["bcts"]}
        inv_max, sat = max(inv_max, e["invariance"]["max_abs_auroc_diff"]), sat + e["invariance"]["saturated"]
        v0, v3 = out["V0"]["all"]["ece"], out["V3"]["all"]["ece"]
        sh = {"oracle_gain": v0 - v3, "V9t@0": sc.gain_share(v0, v3, out["V9t@0"]["all"]["ece"])}
        for v in ("V7", "V9t", "V9s", "V8"):
            for k in KS:
                if f"{v}@{k}" in out:
                    sh[f"{v}@{k}"] = sc.gain_share(v0, v3, out[f"{v}@{k}"]["all"]["ece"]["mean"])
        res["gain_share"][s] = sh
        res["smallest_k_80"][s] = {v: smallest_k(sh, v) for v in ("V7", "V9t", "V9s", "V8")}
        log.summary(f"{s}: V0 AUROC {out['V0']['all']['auroc']:.4f} ECE {v0:.4f} | V3 {v3:.4f} | TS "
                    f"{out['TS']['all']['ece']:.4f} | V1 {out['V1']['all']['ece']:.4f} V5 {out['V5']['all']['ece']:.4f}"
                    f" V6 {out['V6']['all']['ece']:.4f} | V7@25 {out['V7@25']['all']['ece']['mean']:.4f} V7@100 "
                    f"{out['V7@100']['all']['ece']['mean']:.4f} | V8@100 {out['V8@100']['all']['ece']['mean']:.4f}"
                    f" | smallest k for 80 %: {res['smallest_k_80'][s]}")
    res["auroc_invariance"] = {"max_abs_auroc_diff_vs_V0": inv_max, "saturated_probabilities": sat}
    log.summary(f"AUROC invariance (V1, V3, V5, V6, V9t@0, draw 0 of V7/V9t/V9s/V8 at every k): max |dAUROC| "
                f"{inv_max:.2e}; saturated probabilities {sat}")
    # # ---------- KAD side-by-side ----------
    K = kad_side(log)
    res["kad"] = kad_extract(K)
    res["seconds"] = time.perf_counter() - t_start
    f = out_root() / "task27_analysis.json"
    check_out(f)
    with open(f, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, default=float)
    log.summary(f"written task27_analysis.json; total {res['seconds'] / 60:.1f} min")
    return 0


def kad_extract(K):
    # # KAD (A ensemble, R0): oracle gain, smallest k for 80 % (V7, V9t, V9s), V1 / V5 / V6 prior collapse
    t19, t21, t22, t26 = K["t19"], K["t21"], K["t22"], K["t26"]
    out = {}
    for key in ("A ens", "R0"):
        o = {}
        for s in ("nih", "chexpert", "padchest", "det10"):
            gs = t21["gain_share"][s][key]
            o[s] = {"oracle_gain": gs["oracle_gain"], "smallest_k_80": {v: smallest_k(gs, v) for v in ("V7", "V9t", "V9s")},
                    "V0_ece": t21["metrics"][s][key]["V0"]["all"]["ece"],
                    "V3_ece": t21["metrics"][s][key]["V3"]["all"]["ece"],
                    "V0_auroc": t21["metrics"][s][key]["V0"]["all"]["auroc"]}
        c22 = t22["calibration"]
        gs = c22["gain_share"][key]
        o["openi"] = {"oracle_gain": gs["oracle_gain"],
                      "smallest_k_80": {v: smallest_k(gs, v) for v in ("V7", "V9t", "V9s")},
                      "V0_ece": c22["metrics"][key]["V0"]["all"]["ece"] if "all" in c22["metrics"][key]["V0"]
                      else c22["metrics"][key]["V0"]["ece"],
                      "V3_ece": c22["metrics"][key]["V3"]["all"]["ece"] if "all" in c22["metrics"][key]["V3"]
                      else c22["metrics"][key]["V3"]["ece"]}
        for s, ts in (("nih", "nih_test"), ("chexpert", "chexpert_test")):
            pe = t19["prior_error"][key][ts]
            n = pe["labels"]
            o[s]["unsup"] = {v: {"ece": t19["metrics"][key][ts][v]["ece"],
                                 "brier": t19["metrics"][key][ts][v]["brier"],
                                 "prior_err": pe[v]["prior_err"], "collapsed": pe[v]["collapsed"], "of": n}
                             for v in ("V1", "V5", "V6")}
        # # four ECE-type metrics (Task 26, 50 draws): V0, V3, V7@25/100, V8@25/100, V9t/V9s@25/100
        o["four_metrics"] = {s: {v: t26["metrics"][s][key][v]["all"] for v in t26["metrics"][s][key]}
                             for s in t26["metrics"]}
        out[key] = o
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("analyze")
    p.add_argument("--procs", type=int, default=6)
    a = ap.parse_args(argv)
    log = Log(a.cmd)
    try:
        rc = cmd_analyze(a, log)
    except Exception as err:  # noqa: BLE001
        log.info(traceback.format_exc())
        where = " <- ".join(f"{os.path.basename(f.filename)}:{f.lineno}:{f.name}"
                            for f in reversed(traceback.extract_tb(err.__traceback__)[-4:]))
        print(f"SUMMARY FAILED {a.cmd}: {type(err).__name__} at {where}", file=sys.__stdout__, flush=True)
        rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
