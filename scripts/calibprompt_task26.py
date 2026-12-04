# Task 26: CalibPrompt (Basu et al., BMVC 2025, arXiv 2509.15226; code github.com/iabh1shekbasu/CalibPrompt, commit
# c6ec13ec) as a few-label calibration baseline on KAD, and CalibPrompt's calibration metrics (ECE / ACE / MCE /
# KDE-ECE, kadwrap/calib_metrics.py) for every variant of Tasks 21 and 22.
# Imports the Task 15-22 scripts and does NOT modify them or their outputs. New outputs only under <kad_runs>\task26_eval.
#
# Subcommands
#   metrics   Step 1 (CPU): V0, V3, V7, V8, V9t, V9s at k = 10, 25, 100 (50 draws, Task 19/21 draws) for the 8
#             checkpoints and the A / C ensembles on NIH, CheXpert, PadChest (test part, 192 classes; seen / unseen),
#             ChestX-Det10 (8 classes) and Open-I (test part): AUROC (V0 / V3), our ECE, Brier, AURC and CalibPrompt's
#             top-label ECE, ACE, MCE, KDE-ECE. Checks that ECE / Brier / AURC (and V0 / V3 AUROC) reproduce
#             task21_analysis.json and task22_analysis.json exactly. V8 at k = 10 and 25 is new (Task 21 had k >= 100).
#   features  Step 2.2 (GPU): image-side features (KAD ModelRes output, 196 x 768, fp16 under autocast, exactly what
#             the TQN receives in the Tasks 15-22 forward pass) once per checkpoint and image set.
#   train     Step 2.1 / 2.3 (GPU): CalibPrompt prompt learning on the cached features (see the CalibPrompt section).
#   analyze   Step 2.4 / 3: metrics of the CalibPrompt runs, comparisons with V0 / V7 / V8 / best V9, C - A, paired
#             bootstraps.
#
# DATA PROTECTION: console = "SUMMARY ..." lines with aggregates only. Full logs: <physionet>\_logs for metrics and
# analyze (they read MIMIC test predictions for pi_s), the data roots' _logs for features. Per-image arrays (features,
# probabilities) only under <kad_runs>\task26_eval. No file name, ID, report text or per-image row is printed.
#
# Usage: python -I scripts/calibprompt_task26.py {metrics|features|train|analyze} [options]
import argparse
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

import eval_calibration as ec  # noqa: E402
import openi_task22 as op  # noqa: E402  (sets sc.out_root to task22_eval on import; reset below)
import padchest_task18 as t18  # noqa: E402
import prior_shift_eval as pse  # noqa: E402
import robust_prior_eval as rpe  # noqa: E402
import site_calibration_task21 as sc  # noqa: E402
from kadwrap import calib_metrics as cm  # noqa: E402
from kadwrap.paths import P, REPO_ROOT, is_inside  # noqa: E402

SITES = ("nih", "chexpert", "padchest", "det10", "openi")
KS = (10, 25, 100)
CP_KS = (25, 100)
N_DRAWS = 50
DRAW0_KS = (25, 100)
FULL_KEYS = ("auroc", "ece", "brier", "aurc") + cm.CP_KEYS + ("mce_unw",)
DRAW_KEYS = ("ece", "brier", "aurc") + cm.CP_KEYS + ("mce_unw",)
CP_RUNS = ("A", "task16_A_s1", "task16_A_s2", "C", "task16_C_s1", "task16_C_s2")     # # t18.run_table names
CP_LABELS = ("A s0", "A s1", "A s2", "C s0", "C s1", "C s2")


def out_root():
    return Path(P["kad_runs"]) / "task26_eval"


def check_out(path):
    if not is_inside(path, out_root()) or is_inside(path, REPO_ROOT):
        raise ValueError("refusing to write outside <kad_runs>\\task26_eval")


# # Task 21's bootstrap guards its temporary folder with its own out_root(); point it at task26_eval (a runtime
# # attribute of the imported module; the Task 21 and Task 22 files are unchanged)
sc.out_root = out_root


def summary(msg):
    print(f"SUMMARY {msg}", file=sys.__stdout__, flush=True)


def write_json(path, obj):
    check_out(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, default=float)
    os.replace(tmp, path)


def save_npz(path, **arrays):
    check_out(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, **arrays)


class Log(t18.Log):
    def __init__(self, log_dir, tag):
        if is_inside(log_dir, REPO_ROOT):
            raise ValueError("the log folder must be outside the repository")
        os.makedirs(log_dir, exist_ok=True)
        self.path = Path(log_dir) / f"task26_{tag}_{datetime.datetime.now():%Y%m%d_%H%M%S}.log"
        self.fh = open(self.path, "a", encoding="utf-8", buffering=1)

    def summary(self, msg):
        self.info("SUMMARY " + msg)
        summary(msg)


# ============================== per-class metric values ==============================

def class_values(y, p, keys):
    out = []
    for k in keys:
        if k == "auroc":
            out.append(ec.auroc(y, p))
        elif k == "ece":
            out.append(ec.ece(y, p))
        elif k == "brier":
            out.append(ec.brier(y, p))
        elif k == "aurc":
            out.append(ec.selective(y, p, ())["aurc"])
        elif k == "mce_unw":
            out.append(cm.mce_unweighted(y, p))
        else:
            out.append(cm.CP_FUNCS[k](y, p))
    return out


def per_class(se, getp, keys):
    # # sc.SiteEval masks and class order; values from class_values (ECE / Brier / AURC / AUROC: the Task 21 functions)
    per = {}
    for c in se.cols:
        pc = getp(c)
        if se.m[c] is not None:
            pc = pc[se.m[c]]
        per[c] = class_values(se.y[c], pc, keys)
    return per


def macros(se, per, keys):
    return se.macros(per, keys)        # # (G, len(keys)); np.mean over the group's classes in column order


# ============================== Step 1: metrics job ==============================

def metrics_job(job):
    # # one (site, model, part); part "base" = V0 and V3, otherwise an int k (V7, V9t, V9s, V8 over N_DRAWS draws)
    t0 = time.perf_counter()
    z, p, lab, zv, labv = job["z"], job["p"], job["lab"], job["zv"], job["labv"]
    cols, pi_s, pi0, true = job["cols"], job["pi_s"], job["pi0"], job["true"]
    se = sc.SiteEval(lab, cols, job["groups"])
    res = {"site": job["site"], "model": job["model"], "part": job["part"]}
    if job["part"] == "base":
        res["V0"] = macros(se, per_class(se, lambda c: p[:, c], FULL_KEYS), FULL_KEYS)
        d3 = {c: pse.prior_shift_logit(pi_s[c], true[c]) for c in cols}
        res["V3"] = macros(se, per_class(se, sc._getp_shift(z, d3), FULL_KEYS), FULL_KEYS)
        res["seconds"] = time.perf_counter() - t0
        return res
    k = int(job["part"])
    msel = job["m_sel"]
    n_pool = labv.shape[0]
    draws = rpe.draw_indices(n_pool, k, job.get("n_draws_run", N_DRAWS))
    acc = {v: [] for v in ("V7", "V9t", "V9s", "V8")}
    draw0 = {}
    v8_info = {"a_min": np.inf, "at_bound": 0, "unconverged": 0, "fits": 0}
    for di, idx in enumerate(draws):
        cnt = {c: sc.binary_counts(labv[idx, c]) for c in cols}
        pis = {"V7": {c: rpe.laplace_prior(labv[idx, c]) for c in cols},
               "V9t": {c: sc.shrink_prior(cnt[c][0], cnt[c][1], msel["V9t"], pi0[c]) for c in cols},
               "V9s": {c: sc.shrink_prior(cnt[c][0], cnt[c][1], msel["V9s"], pi_s[c]) for c in cols}}
        for v, pv in pis.items():
            deltas = {c: pse.prior_shift_logit(float(pi_s[c]), sc.clip_prior(pv[c]) if v != "V7" else pv[c])
                      for c in cols}
            acc[v].append(macros(se, per_class(se, sc._getp_shift(z, deltas), DRAW_KEYS), DRAW_KEYS))
            if di == 0:
                draw0[v] = {int(c): float(deltas[c]) for c in cols}
        ab = {}
        for c in cols:
            yv = labv[idx, c]
            msk = pse.binary_mask(yv)
            a8, b8, ok8, _, bnd = rpe.fit_logistic(zv[idx, c][msk], yv[msk], lam=rpe.PLATT_L2, a_min=rpe.A_MIN)
            ab[c] = (a8, b8)
            v8_info["a_min"] = min(v8_info["a_min"], a8)
            v8_info["at_bound"] += int(bnd)
            v8_info["unconverged"] += int(not ok8)
            v8_info["fits"] += 1

        def getp8(c, ab=ab):
            return ec.sigmoid(ab[c][0] * z[:, c] + ab[c][1])
        acc["V8"].append(macros(se, per_class(se, getp8, DRAW_KEYS), DRAW_KEYS))
        if di == 0:
            draw0["V8"] = {int(c): [float(ab[c][0]), float(ab[c][1])] for c in cols}
    for v in acc:
        res[f"{v}@{k}"] = np.array(acc[v])          # # (draws, G, len(DRAW_KEYS))
    res["draw0"] = draw0
    res["v8_info"] = v8_info
    res["seconds"] = time.perf_counter() - t0
    return res


def t21_jobs():
    # # the Task 21 sites: inputs exactly as site_calibration_task21.cmd_analyze builds them
    sc.out_root = lambda: Path(P["kad_runs"]) / "task21_eval"     # # sc.load_all reads Task 21 predictions there
    try:
        runs, PR = sc.load_all()
    finally:
        sc.out_root = out_root
    split =np.load(Path(P["kad_runs"]) / "task21_eval" / "padchest_split.npz")["calibration_pool"]
    det10_pool = np.load(Path(P["kad_runs"]) / "task21_eval" / "det10_nih_match.npz")["val5000_pool"]
    S = sc.site_data(PR, split, det10_pool)
    t21 = json.load(open(Path(P["kad_runs"]) / "task21_eval" / "task21_analysis.json", encoding="utf-8"))
    out = {}
    for site in sc.SITES:
        msel = {v: t21["m_selection"][v]["per_site"][site]["m"] for v in sc.PI0_VARIANTS}
        for key in sc.MODELS:
            j = sc.model_site(PR, S, site, key)
            j["m_sel"] = msel
            out[(site, key)] = j
    return out, S, t21


def openi_jobs():
    # # Open-I: inputs exactly as openi_task22.cmd_analyze builds them
    PR = op.load_all()
    lab_all = PR["A s0"]["openi_kad"]["labels"]
    cal = np.load(Path(P["kad_runs"]) / "task22_eval" / "openi_split.npz")["calibration_pool"]
    te, po = np.where(~cal)[0], np.where(cal)[0]
    lab, labv = lab_all[te], lab_all[po]
    cols = [c for c in range(lab_all.shape[1]) if 0 < lab[:, c].sum() < len(lab)]
    t22 = json.load(open(Path(P["kad_runs"]) / "task22_eval" / "task22_analysis.json", encoding="utf-8"))
    msel = {v: t22["m_selection"][v]["m"] for v in sc.PI0_VARIANTS}
    out = {}
    for key in sc.MODELS:
        zt, pt = rpe.model_inputs(PR, key, "openi_kad")
        _, ps = rpe.model_inputs(PR, key, "mimic_test_openi_kad")
        out[("openi", key)] = {"site": "openi", "model": key, "z": zt[te], "p": pt[te], "lab": lab, "zv": zt[po],
                               "labv": labv, "pi_s": ps.mean(axis=0), "pi0": pt[te].mean(axis=0),
                               "true": {c: pse.prevalence(lab, c)[0] for c in cols}, "cols": cols,
                               "groups": {"all": cols}, "n_draws": N_DRAWS, "m_sel": msel}
    return out, {"te": te, "po": po, "cols": cols}, t22


def _g(arr, groups, keys):
    return {g: {k: float(arr[gi, j]) for j, k in enumerate(keys)} for gi, g in enumerate(groups)}


def _gd(arrs, groups, keys):
    a = np.asarray(arrs)
    return {g: {k: rpe.dist(a[:, gi, j]) for j, k in enumerate(keys)} for gi, g in enumerate(groups)}


def cmd_metrics(a, log):
    import multiprocessing as mp
    t_start = time.perf_counter()
    jobs21, S, t21 = t21_jobs()
    jobs22, oinfo, t22 = openi_jobs()
    base = {**jobs21, **jobs22}
    if a.quick:
        base = {k: v for k, v in base.items() if k[1] in ("A s0", "C ens")}
    groups = {site: list(S[site]["groups"]) if site in S else ["all"] for site in SITES}
    jobs = []
    for (site, key), j in base.items():
        for part in ("base",) + KS:
            if part != "base" and part > j["labv"].shape[0]:
                continue
            jj = dict(j)
            jj["part"] = part
            jj["n_draws_run"] = 2 if a.quick else N_DRAWS
            jobs.append(jj)
    jobs.sort(key=lambda j: -(j["z"].size * (1 if j["part"] == "base" else 4)))
    log.summary(f"metrics: {len(jobs)} jobs (5 sites x 10 models x V0/V3 + k {list(KS)}), {N_DRAWS} draws, "
                f"{a.procs} processes")
    # # Task 26B: every finished job is stored at once, so a restart (e.g. with fewer processes) resumes from it
    import pickle
    parts = out_root() / "_parts" / ("metrics_quick" if a.quick else "metrics")
    check_out(parts / "x")
    parts.mkdir(parents=True, exist_ok=True)

    def part_file(site, model, part):
        return parts / f"{site}__{model.replace(' ', '_')}__{part}.pkl"
    out = {}
    todo = []
    for j in jobs:
        pf = part_file(j["site"], j["model"], j["part"])
        if pf.is_file():
            with open(pf, "rb") as fh:
                r = pickle.load(fh)
            out[(r["site"], r["model"], r["part"])] = r
        else:
            todo.append(j)
    log.summary(f"metrics: {len(out)} jobs already stored, {len(todo)} to run")
    with mp.Pool(a.procs, maxtasksperchild=4) as pool:
        for i, r in enumerate(pool.imap_unordered(metrics_job, todo), 1):
            out[(r["site"], r["model"], r["part"])] = r
            pf = part_file(r["site"], r["model"], r["part"])
            with open(str(pf) + ".tmp", "wb") as fh:
                pickle.dump(r, fh)
            os.replace(str(pf) + ".tmp", pf)
            if i % 10 == 0 or i == len(todo):
                log.summary(f"metrics: {len(out)}/{len(jobs)} jobs done, {(time.perf_counter() - t_start) / 60:.1f} min")
    res = {"keys_full": list(FULL_KEYS), "keys_draws": list(DRAW_KEYS), "ks": list(KS), "n_draws": N_DRAWS,
           "metrics": {}, "draw0": {}, "v8_fit": {},
           "metric_definitions": "ece = ours (15 equal-width bins on p, positive class); ece_cp, ace, mce, kde_ece = "
                                 "CalibPrompt tools/metrics.py on the two-way softmax (top label); mce_unw = textbook "
                                 "unweighted MCE on CalibPrompt's bins (information only)"}
    for (site, key), j in base.items():
        G = groups[site]
        r0 = out[(site, key, "base")]
        m = {"V0": _g(r0["V0"], G, FULL_KEYS), "V3": _g(r0["V3"], G, FULL_KEYS)}
        for k in KS:
            r = out.get((site, key, k))
            if r is None:
                continue
            for v in ("V7", "V9t", "V9s", "V8"):
                m[f"{v}@{k}"] = _gd(r[f"{v}@{k}"], G, DRAW_KEYS)
            res["draw0"].setdefault(site, {}).setdefault(key, {})[str(k)] = r["draw0"]
            res["v8_fit"].setdefault(site, {}).setdefault(key, {})[str(k)] = r["v8_info"]
        res["metrics"].setdefault(site, {})[key] = m
    # # ---------- exact reproduction checks (Task 21 sites against task21_analysis.json, Open-I against task22) ----------
    dev = {"V0_V3_auroc_ece_brier_aurc": 0.0, "draws_ece_brier_aurc": 0.0}
    compared = 0
    for site in SITES:
        old_site = t22["calibration"]["metrics"] if site == "openi" else t21["metrics"][site]
        for key in sc.MODELS:
            if key not in res["metrics"][site]:
                continue
            mine, old = res["metrics"][site][key], old_site[key]
            for v in ("V0", "V3"):
                for g in old[v]:
                    for k in sc.BKEYS:
                        dev["V0_V3_auroc_ece_brier_aurc"] = max(dev["V0_V3_auroc_ece_brier_aurc"],
                                                                abs(mine[v][g][k] - old[v][g][k]))
                        compared += 1
            for v in ("V7", "V9t", "V9s", "V8"):
                for k in KS:
                    name = f"{v}@{k}"
                    if name not in old or name not in mine or a.quick:
                        continue
                    for g in old[name]:
                        for mm in sc.VKEYS:
                            for f in ("mean", "p2.5", "p97.5"):
                                dev["draws_ece_brier_aurc"] = max(dev["draws_ece_brier_aurc"],
                                                                  abs(mine[name][g][mm][f] - old[name][g][mm][f]))
                                compared += 1
    res["check_vs_task21_task22"] = {**dev, "values_compared": compared,
                                     "compared": "V0 / V3 (AUROC, ECE, Brier, AURC), V7 / V9t / V9s at k 10, 25, 100 and "
                                                 "V8 at k 100 (ECE, Brier, AURC: mean, p2.5, p97.5), every group, 10 "
                                                 "models, 5 sites"}
    log.summary(f"check vs task21/task22_analysis.json ({compared} values): V0/V3 max |diff| "
                f"{dev['V0_V3_auroc_ece_brier_aurc']:.1e}; draws max |diff| {dev['draws_ece_brier_aurc']:.1e}")
    res["seconds"] = time.perf_counter() - t_start
    write_json(out_root() / ("task26_metrics_quick.json" if a.quick else "task26_metrics.json"), res)
    for site in SITES:
        mt = res["metrics"][site]
        for key in [k for k in ("A s0", "A ens", "C ens") if k in mt and "V7@25" in mt[k]]:
            log.summary(f"{site} {key} V0 " + " ".join(f"{k} {mt[key]['V0']['all'][k]:.4f}" for k in FULL_KEYS[1:])
                        + " | V7@25 " + " ".join(f"{k} {mt[key]['V7@25']['all'][k]['mean']:.4f}" for k in DRAW_KEYS))
    log.summary(f"written task26_metrics.json; {(time.perf_counter() - t_start) / 60:.1f} min")
    if max(dev.values()) > 0.0:
        raise AssertionError("Task 21 / 22 values are not reproduced exactly")
    return 0


# ============================== shared: predictions, site specs ==============================

IMSETS = ("nih_test", "nih_val5000", "chexpert_test", "chexpert_val", "padchest", "chestxdet10_test", "openi")
# # stored prediction set -> image-feature set
PRED_TO_IMSET = {"nih_test": "nih_test", "nih_val5000": "nih_val5000", "nih_val5000_det10": "nih_val5000",
                 "chexpert_test": "chexpert_test", "chexpert_val": "chexpert_val", "padchest": "padchest",
                 "chestxdet10_test": "chestxdet10_test", "openi_kad": "openi"}


def load_pr():
    # # PR[label][pred set] (Tasks 15/16, 20, 21) + Open-I (Task 22)
    sc.out_root = lambda: Path(P["kad_runs"]) / "task21_eval"
    try:
        runs, PR = sc.load_all()
    finally:
        sc.out_root = out_root
    PRo = op.load_all()
    for key in PR:
        PR[key]["openi_kad"] = PRo[key]["openi_kad"]
    return runs, PR


def site_specs(PR):
    # # per site: query list, train (pool) and test feature sets and rows, pool labels (NaN outside the evaluated
    # # columns), test labels, evaluated columns, groups; identical selections to Tasks 21 / 22
    split = np.load(Path(P["kad_runs"]) / "task21_eval" / "padchest_split.npz")["calibration_pool"]
    det10_pool = np.load(Path(P["kad_runs"]) / "task21_eval" / "det10_nih_match.npz")["val5000_pool"]
    S = sc.site_data(PR, split, det10_pool)
    out = {}
    for site in sc.SITES:
        s = S[site]
        ref = PR["A s0"]
        n_test = len(ref[s["test"][0]]["d"])
        n_pool = len(ref[s["pool"][0]]["d"])
        te = s["test"][1] if s["test"][1] is not None else np.arange(n_test)
        po = s["pool"][1] if s["pool"][1] is not None else np.arange(n_pool)
        out[site] = {"queries": list(ref[s["test"][0]]["queries"]), "test_set": s["test"][0], "pool_set": s["pool"][0],
                     "te": np.asarray(te), "po": np.asarray(po), "lab": s["lab"], "labv": s["labv"],
                     "cols": list(s["cols"]), "groups": s["groups"]}
        assert ref[s["pool"][0]]["queries"] == out[site]["queries"], "pool and test query lists differ"
    lab_all = PR["A s0"]["openi_kad"]["labels"]
    cal = np.load(Path(P["kad_runs"]) / "task22_eval" / "openi_split.npz")["calibration_pool"]
    te, po = np.where(~cal)[0], np.where(cal)[0]
    lab = lab_all[te]
    cols = [c for c in range(lab_all.shape[1]) if 0 < lab[:, c].sum() < len(lab)]
    out["openi"] = {"queries": list(PR["A s0"]["openi_kad"]["queries"]), "test_set": "openi_kad",
                    "pool_set": "openi_kad", "te": te, "po": po, "lab": lab, "labv": lab_all[po], "cols": cols,
                    "groups": {"all": cols}}
    for site, s in out.items():
        lv = np.full(s["labv"].shape, np.nan)
        lv[:, s["cols"]] = s["labv"][:, s["cols"]]
        s["train_labels"] = lv                       # # only the evaluated columns are trained on
    return out


def feat_root():
    return out_root() / "features"


def feat_path(run, imset):
    return feat_root() / run / f"{imset}.npy"


def build_dataset(name):
    from kadwrap.datasets import ChestXDet10Dataset, KadCsvDataset, eval_transform, kad_cxr14_test_transform
    import padchest_task20 as t20
    if name in ("nih_test", "nih_val5000", "chexpert_test", "chexpert_val"):
        d = ec.eval_sets("")[name]
        tf = kad_cxr14_test_transform(224) if d["transform"] == "shorter_side" else eval_transform(224)
        return KadCsvDataset(d["csv"], 224, d["log_dir"], transform=tf, label_cols=d.get("label_cols"),
                             label_start=d.get("label_start", 3))
    if name == "padchest":
        return KadCsvDataset(str(t20.cache_csv()), 224, P["padchest_logs"], label_start=3,
                             transform=eval_transform(224))
    if name == "chestxdet10_test":
        classes, _ = sc.det10_config()
        return ChestXDet10Dataset(P["chestx_det10_test_json"], P["chestx_det10_images"], classes, 224,
                                  P["chestx_det10_logs"])
    if name == "openi":
        return KadCsvDataset(str(op.label_csv()), 224, os.path.join(P["openi"], "_logs"), label_start=3,
                             transform=eval_transform(224))
    raise KeyError(name)


def iter_rows(mm, rows, bs):
    rows = np.asarray(rows)
    for i in range(0, len(rows), bs):
        r = rows[i:i + bs]
        if len(r) and r[-1] - r[0] == len(r) - 1 and np.all(np.diff(r) == 1):
            yield np.ascontiguousarray(mm[r[0]:r[-1] + 1])
        else:
            yield np.ascontiguousarray(mm[r])


# ============================== Step 2.2: image-side feature cache ==============================

def avail_gb():
    # # available physical memory (GiB), system-wide aggregate
    import psutil
    return psutil.virtual_memory().available / 2 ** 30


class Budget:
    # # Task 26C: a foreground command must end within the tool's 10-minute limit, and the feature step must stop
    # # cleanly when available memory falls below a threshold. Every command resumes from what it has stored.
    def __init__(self, max_minutes=0.0, min_avail_gb=0.0, check_s=30.0):
        self.t0 = time.perf_counter()
        self.max_s = float(max_minutes) * 60.0
        self.min_gb, self.check_s = float(min_avail_gb), float(check_s)
        self.t_last = -1e18
        self.samples = []
        self.reason = None

    def stop(self):
        # # True once the time budget is used up or available memory was below the threshold at a check
        now = time.perf_counter()
        if self.reason is None and self.min_gb > 0 and now - self.t_last >= self.check_s:
            self.t_last = now
            av = avail_gb()
            self.samples.append(av)
            if av < self.min_gb:
                self.reason = f"available memory {av:.1f} GB < {self.min_gb:.1f} GB"
        if self.reason is None and self.max_s > 0 and now - self.t0 >= self.max_s:
            self.reason = f"time budget {self.max_s / 60:.1f} min"
        return self.reason is not None

    def mem_text(self):
        if not self.samples:
            return "no memory samples"
        return (f"available memory over {len(self.samples)} checks (every {self.check_s:.0f} s): "
                f"min {min(self.samples):.1f} GB, last {self.samples[-1]:.1f} GB")


EXIT_STOPPED = 3        # # stopped cleanly (time budget or memory); rerun the same command to resume


class NpyStreamWriter:
    # # a C-order .npy file written strictly sequentially: header first, then rows appended; flushed and fsynced
    # # every `sync_bytes` so that written pages do not pile up in memory. np.load(..., mmap_mode="r") reads it.
    # # Task 26C: start_row > 0 resumes an interrupted <path>.part (truncated to whole rows); pause() closes the .part
    # # without renaming it.
    def __init__(self, path, shape, dtype, sync_bytes=1 << 30, start_row=0):
        self.path, self.shape, self.dtype = Path(path), tuple(shape), np.dtype(dtype)
        self.tmp = Path(str(path) + ".part")
        self.row_bytes = int(np.prod(self.shape[1:])) * self.dtype.itemsize
        if start_row:
            off = self.part_offset(self.tmp, self.shape, self.dtype)
            if off is None or start_row > (self.tmp.stat().st_size - off) // self.row_bytes:
                raise ValueError("cannot resume: .part header or size does not match")
            self.fh = open(self.tmp, "r+b")
            self.fh.truncate(off + start_row * self.row_bytes)
            self.fh.seek(0, os.SEEK_END)
        else:
            self.fh = open(self.tmp, "wb")
            np.lib.format.write_array_header_1_0(self.fh, {"descr": np.lib.format.dtype_to_descr(self.dtype),
                                                           "fortran_order": False, "shape": self.shape})
        self.rows, self.pending, self.sync_bytes = int(start_row), 0, int(sync_bytes)

    @staticmethod
    def part_offset(tmp, shape, dtype):
        # # data offset of an existing .part whose header declares exactly (shape, dtype, C order); else None
        try:
            with open(tmp, "rb") as fh:
                ver = np.lib.format.read_magic(fh)
                rd = np.lib.format.read_array_header_1_0 if ver == (1, 0) else np.lib.format.read_array_header_2_0
                shp, fortran, dt = rd(fh)
                off = fh.tell()
        except (OSError, ValueError):
            return None
        if tuple(shp) != tuple(shape) or fortran or np.dtype(dt) != np.dtype(dtype):
            return None
        return off

    @classmethod
    def rows_in_part(cls, path, shape, dtype):
        # # whole rows stored in <path>.part (0 if it does not exist or its header does not match)
        tmp = Path(str(path) + ".part")
        if not tmp.is_file():
            return 0
        off = cls.part_offset(tmp, shape, dtype)
        if off is None:
            return 0
        row_bytes = int(np.prod(tuple(shape)[1:])) * np.dtype(dtype).itemsize
        return int(min(shape[0], max(0, (tmp.stat().st_size - off) // row_bytes)))

    def pause(self):
        self.fh.flush()
        os.fsync(self.fh.fileno())
        self.fh.close()

    def write(self, arr):
        arr = np.ascontiguousarray(arr, dtype=self.dtype)
        if arr.shape[1:] != self.shape[1:] or self.rows + arr.shape[0] > self.shape[0]:
            raise ValueError("chunk does not fit the declared shape")
        self.fh.write(arr.tobytes())
        self.rows += arr.shape[0]
        self.pending += arr.nbytes
        if self.pending >= self.sync_bytes:
            self.fh.flush()
            os.fsync(self.fh.fileno())
            self.pending = 0

    def close(self):
        if self.rows != self.shape[0]:
            self.fh.close()
            raise ValueError(f"{self.rows} rows written, {self.shape[0]} declared")
        self.fh.flush()
        os.fsync(self.fh.fileno())
        self.fh.close()
        os.replace(self.tmp, self.path)


def cmd_features(a, log):
    import torch
    from kadwrap.datasets import make_eval_loader
    from kadwrap.zeroshot import text_features
    t_start = time.perf_counter()
    bud = Budget(a.max_minutes, a.min_avail_gb, a.mem_check_s)
    if bud.stop():
        log.summary(f"features: not started ({bud.reason}); {bud.mem_text()}")
        return EXIT_STOPPED
    dev = torch.device("cuda")
    runs = t18.run_table()
    names = list(CP_RUNS)
    _, PR = load_pr()
    total_bytes = 0
    res = {"sets": {}, "check_V0": {}}
    for imset in a.sets:
        paths = [feat_path(n, imset) for n in names]
        done = [Path(str(p) + ".done") for p in paths]
        ds = build_dataset(imset)
        n = len(ds)
        pred_key = [k for k, v in PRED_TO_IMSET.items() if v == imset][0]
        lab_ref = PR["A s0"][pred_key]["labels"]
        lab_ok = ds.labels.shape == lab_ref.shape and np.array_equal(np.nan_to_num(ds.labels, nan=-9),
                                                                     np.nan_to_num(lab_ref, nan=-9))
        if not lab_ok:
            raise AssertionError(f"{imset}: dataset labels differ from the stored predictions' labels")
        if all(d.is_file() for d in done) and not a.overwrite:
            log.summary(f"features {imset}: exists for all {len(names)} checkpoints, skipped")
        else:
            import gc
            encs = []
            for nm in names:
                models, _, _ = ec.load_models(str(runs[nm][0]), dev)
                encs.append(models[0])
                del models
                gc.collect()                       # # Task 26B: one checkpoint's CPU copy at a time
            torch.cuda.empty_cache()
            shape = (n, 196, 768)
            for p in paths:
                check_out(p)
                os.makedirs(p.parent, exist_ok=True)
                olds = [p, Path(str(p) + ".done")] + ([Path(str(p) + ".part")] if a.overwrite else [])
                for old in olds:
                    if old.is_file():
                        old.unlink()
            # # Task 26C: resume from the .part files of a cleanly stopped run (the same whole-row count in all six)
            start = min(NpyStreamWriter.rows_in_part(p, shape, np.float16) for p in paths)
            if start:
                log.summary(f"features {imset}: resuming at image {start} of {n}")
            # # Task 26B: sequential .npy writers instead of open_memmap(w+), whose final-byte write makes NTFS
            # # zero-fill the whole file (71 GB for PadChest x 6) through the file cache
            mms = [NpyStreamWriter(p, shape, np.float16, start_row=start) for p in paths]
            ds_run = torch.utils.data.Subset(ds, range(start, n)) if start else ds
            loader = make_eval_loader(ds_run, a.batch_size, a.num_workers)
            t0 = time.perf_counter()
            seen = start
            dtypes = set()
            with torch.no_grad():
                for batch in loader:
                    idx = batch["index"].numpy()
                    assert np.array_equal(idx, np.arange(seen, seen + len(idx))), "loader order"
                    img = batch["image"].to(dev, non_blocking=True)
                    for e, mm in zip(encs, mms):
                        with torch.autocast("cuda", dtype=torch.float16, enabled=True):
                            f, _ = e(img)
                        dtypes.add(str(f.dtype))
                        mm.write(f.to(torch.float16).cpu().numpy())
                    seen += len(idx)
                    if seen < n and bud.stop():
                        break
            del loader
            if seen < n:
                for mm in mms:
                    mm.pause()
                sec = time.perf_counter() - t0
                log.summary(f"features {imset}: STOPPED cleanly ({bud.reason}) after {seen} of {n} images "
                            f"({(seen - start) / max(sec, 1e-9):.0f} img/s this run, {sec / 60:.1f} min); "
                            f"{bud.mem_text()}; rerun the same command to resume")
                return EXIT_STOPPED
            assert seen == n
            for mm in mms:
                mm.close()
            del mms, encs
            gc.collect()
            torch.cuda.empty_cache()
            for d in done:
                d.write_text("ok")
            sec = time.perf_counter() - t0
            log.summary(f"features {imset}: {n - start} images x {len(names)} checkpoints in {sec / 60:.1f} min "
                        f"({(n - start) / sec:.0f} img/s); encoder output dtype under autocast {sorted(dtypes)}; "
                        f"{bud.mem_text()}")
        size = sum(p.stat().st_size for p in paths)
        total_bytes += size
        res["sets"][imset] = {"images": n, "bytes_6_checkpoints": size, "labels_equal_stored": lab_ok}
    res = save_feat_summary(res, t_start)
    # # ---------- V0 reproduced from the cache: original text features (max_length 256) + TQN on cached features ----------
    # # Task 26C: stored after each checkpoint; entries already in features_summary.json are not recomputed
    if not a.skip_check:
        for nm in names:
            label = runs[nm][2]
            want = [pk for pk, im in PRED_TO_IMSET.items() if im in a.sets
                    and (a.overwrite or pk not in res["check_V0"].get(label, {}))]
            if not want:
                continue
            if bud.stop():
                log.summary(f"features: V0 check STOPPED cleanly ({bud.reason}) before [{label}]; {bud.mem_text()}; "
                            f"rerun the same command to resume")
                return EXIT_STOPPED
            models, tok, _ = ec.load_models(str(runs[nm][0]), dev)
            _, te_, tqn = models
            for pred_key, imset in PRED_TO_IMSET.items():
                if pred_key not in want:
                    continue
                q = PR[label][pred_key]["queries"]
                tf = text_features(te_, tok, q, 256, dev, True)
                mm = np.load(feat_path(nm, imset), mmap_mode="r")
                import kadwrap.calibprompt_kad as ck
                d = ck.predict_d(tqn, tf, iter_rows(mm, np.arange(mm.shape[0]), a.batch_size), dev)
                ref = PR[label][pred_key]["d"]
                dd = np.abs(d.astype(np.float32).astype(np.float64) - ref)
                dp = np.abs(ec.sigmoid(d) - ec.sigmoid(ref))
                res["check_V0"].setdefault(label, {})[pred_key] = {"max_abs_d": float(dd.max()),
                                                                  "mean_abs_d": float(dd.mean()),
                                                                  "max_abs_p": float(dp.max()),
                                                                  "exact_share": float((dd == 0).mean())}
            del models, te_, tqn, mm
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            new = {pk: res["check_V0"][label][pk] for pk in want}
            res = save_feat_summary(res, t_start)
            w = max(v["max_abs_d"] for v in new.values())
            wp = max(v["max_abs_p"] for v in new.values())
            ex = min(v["exact_share"] for v in new.values())
            log.summary(f"V0 from cache [{label}] {sorted(PRED_TO_IMSET[pk] for pk in new)}: max |d - stored d| "
                        f"{w:.2e}, max |p diff| {wp:.2e}; share of identical d >= {ex:.3f}")
    res = save_feat_summary(res, t_start)
    log.summary(f"feature cache: {res['cache_bytes_total'] / 1e9:.1f} GB on disk ({len(names)} checkpoints, "
                f"{len(res['sets'])} image sets, fp16 196 x 768 per image); {bud.mem_text()}; "
                f"{(time.perf_counter() - t_start) / 60:.1f} min")
    return 0


def save_feat_summary(res, t_start):
    # # merge into features_summary.json (sets, V0 check per model and prediction set) and return the merged dict
    res["cache_bytes_total"] = int(sum(p.stat().st_size for p in feat_root().rglob("*.npy")))
    res["seconds"] = time.perf_counter() - t_start
    prev = out_root() / "features_summary.json"
    if prev.is_file():
        old = json.load(open(prev, encoding="utf-8"))
        old["sets"].update(res["sets"])
        for k, v in res["check_V0"].items():
            old["check_V0"].setdefault(k, {}).update(v)
        old["cache_bytes_total"] = res["cache_bytes_total"]
        old["seconds"] = res["seconds"]
        res = old
    write_json(prev, res)
    return res


# ============================== Step 2.3: CalibPrompt training and test prediction ==============================

def cp_root():
    return out_root() / "calibprompt"


def cp_path(site, run, k, d):
    return cp_root() / site / run / f"k{k}_d{d:02d}.npz"


def cmd_train(a, log):
    import torch
    import kadwrap.calibprompt_kad as ck
    t_start = time.perf_counter()
    bud = Budget(a.max_minutes, a.min_avail_gb, a.mem_check_s)
    dev = torch.device("cuda")
    runs = t18.run_table()
    _, PR = load_pr()
    SP = site_specs(PR)
    timing = {}
    n_done = 0

    def todo_of(nm):
        return [(s, k, di) for s in a.sites for k in a.ks for di in range(a.first_draw, a.draws)
                if a.overwrite or not cp_path(s, nm, k, di).is_file()]
    total = len(a.runs) * len(a.sites) * len(a.ks) * max(0, a.draws - a.first_draw)
    for nm in a.runs:
        label = runs[nm][2]
        if not todo_of(nm) or bud.reason:
            continue                                   # # Task 26C: nothing to do for this checkpoint, or stopped
        models, tok, _ = ec.load_models(str(runs[nm][0]), dev)
        _, te_, tqn = models
        ck.freeze(*models)
        for site in a.sites:
            if bud.reason or not any(t[0] == site for t in todo_of(nm)):
                continue
            s = SP[site]
            pool_mm = np.load(feat_path(nm, PRED_TO_IMSET[s["pool_set"]]), mmap_mode="r")
            test_mm = np.load(feat_path(nm, PRED_TO_IMSET[s["test_set"]]), mmap_mode="r")
            prompt = ck.PromptText(te_, tok, s["queries"], ck.N_CTX, dev)
            for k in a.ks:
                draws = rpe.draw_indices(len(s["po"]), k, a.draws)
                for di in range(a.first_draw, a.draws):
                    out = cp_path(site, nm, k, di)
                    if out.is_file() and not a.overwrite:
                        continue
                    if bud.stop():
                        break
                    t0 = time.perf_counter()
                    idx = draws[di]
                    rows = s["po"][idx]
                    feats = torch.from_numpy(np.ascontiguousarray(pool_mm[rows])).to(dev)
                    ctx, info = ck.train_context(te_, tqn, prompt, feats, s["train_labels"][idx], seed=di, device=dev)
                    t1 = time.perf_counter()
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                        tf = prompt.features(ctx)
                    d = ck.predict_d(tqn, tf, iter_rows(test_mm, s["te"], a.eval_batch), dev)
                    t2 = time.perf_counter()
                    check_out(out)
                    os.makedirs(out.parent, exist_ok=True)
                    tmp = str(out)[:-4] + ".tmp.npz"
                    np.savez(tmp, d=d.astype(np.float32), ctx=ctx.cpu().numpy().astype(np.float32),
                             info=np.array(json.dumps({**info, "train_s": t1 - t0, "eval_s": t2 - t1})))
                    os.replace(tmp, out)
                    timing.setdefault(f"{site}@{k}", []).append((t1 - t0, t2 - t1))
                    n_done += 1
                    del feats
                if timing.get(f"{site}@{k}"):
                    tt = np.array(timing[f"{site}@{k}"])
                    log.summary(f"train [{label}] {site} k {k}: {len(tt)} runs; mean train {tt[:, 0].mean():.1f} s, "
                                f"eval {tt[:, 1].mean():.1f} s; elapsed {(time.perf_counter() - t_start) / 60:.1f} min")
                    timing[f"{site}@{k}"] = []
        del models, te_, tqn
        torch.cuda.empty_cache()
    left = sum(len(todo_of(nm)) for nm in a.runs)
    log.summary(f"train: {n_done} new runs in {(time.perf_counter() - t_start) / 60:.1f} min; {total - left} of {total} "
                f"runs stored, {left} left" + (f"; STOPPED cleanly ({bud.reason}), rerun the same command to resume"
                                               if left and bud.reason else "") + f"; {bud.mem_text()}")
    return EXIT_STOPPED if left else 0


# ============================== Step 2.4 / 3: analysis ==============================

ENS = {"A ens": ("A", "task16_A_s1", "task16_A_s2"), "C ens": ("C", "task16_C_s1", "task16_C_s2")}
RUN_OF = dict(zip(CP_LABELS, CP_RUNS))
CP_MODELS = CP_LABELS + ("A ens", "C ens")
METHODS = ("V0", "V7", "V8", "V9best", "CP")
RANK_KEYS = ("ece", "ece_cp", "ace", "mce", "kde_ece", "brier")


def cp_job(job):
    # # metrics of CalibPrompt for one (site, model, k) over the draws; ensembles: mean p of the 3 seeds
    t0 = time.perf_counter()
    se = sc.SiteEval(job["lab"], job["cols"], job["groups"])
    arr = []
    for di in range(job["n_draws"]):
        ps = []
        for run in job["runs"]:
            with np.load(cp_path(job["site"], run, job["k"], di)) as z:
                ps.append(ec.sigmoid(z["d"].astype(np.float64)))
        p = np.mean(ps, axis=0) if len(ps) > 1 else ps[0]
        arr.append(macros(se, per_class(se, lambda c: p[:, c], FULL_KEYS), FULL_KEYS))
    return {"site": job["site"], "model": job["model"], "k": job["k"], "arr": np.array(arr),
            "seconds": time.perf_counter() - t0}


def cp_probs(site, model, k, di):
    runs = ENS[model] if model in ENS else (RUN_OF[model],)
    ps = []
    for run in runs:
        with np.load(cp_path(site, run, k, di)) as z:
            ps.append(ec.sigmoid(z["d"].astype(np.float64)))
    return np.mean(ps, axis=0)


def _dist(v):
    return rpe.dist(np.asarray(v, dtype=np.float64))


BOOT_CHUNK = 25


def resumable_bootstrap(labels, probs, keys, groups, n_boot, seed, procs, tmp_dir, chunk_dir, bud=None):
    # # Task 26C: sc.grouped_bootstrap with every chunk of resamples stored in chunk_dir, so that a run stopped by the
    # # budget resumes. Same Task 21 functions (_bt_init, _bt_chunk, boot_resample), same resamples (each chunk
    # # regenerates the default_rng(seed) stream from the start), hence the same result. None if stopped.
    import multiprocessing as mp
    tmp_dir, chunk_dir = Path(tmp_dir), Path(chunk_dir)
    check_out(tmp_dir / "x")
    check_out(chunk_dir / "x")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    chunk_dir.mkdir(parents=True, exist_ok=True)
    spec = {"labels": str(tmp_dir / "labels.npy"), "p": [], "keys": [list(k) for k in keys],
            "groups": [list(g) for g in groups]}
    np.save(spec["labels"], np.ascontiguousarray(labels.T.astype(np.float64)))
    for e, p in enumerate(probs):
        np.save(tmp_dir / f"p{e}.npy", np.ascontiguousarray(p.T.astype(np.float64)))
        spec["p"].append(str(tmp_dir / f"p{e}.npy"))
    jobs = [(lo, min(lo + BOOT_CHUNK, n_boot), n_boot, seed) for lo in range(0, n_boot, BOOT_CHUNK)]

    def cfile(lo):
        return chunk_dir / f"chunk_{lo:05d}.npy"
    todo = [j for j in jobs if not cfile(j[0]).is_file()]
    if todo and not (bud is not None and bud.stop()):
        if procs <= 1:
            sc._bt_init(spec)
            for j in todo:
                lo, arr = sc._bt_chunk(j)
                tmp = chunk_dir / f"chunk_{lo:05d}.tmp.npy"
                np.save(tmp, arr)
                os.replace(tmp, cfile(lo))
                if bud is not None and bud.stop():
                    break
        else:
            with mp.Pool(min(procs, len(todo)), initializer=sc._bt_init, initargs=(spec,)) as pool:
                for lo, arr in pool.imap_unordered(sc._bt_chunk, todo):
                    tmp = chunk_dir / f"chunk_{lo:05d}.tmp.npy"
                    np.save(tmp, arr)
                    os.replace(tmp, cfile(lo))
                    if bud is not None and bud.stop():
                        break
    sc._B.clear()
    if any(not cfile(j[0]).is_file() for j in jobs):
        return None
    out = np.empty((n_boot, len(probs), len(groups), len(sc.BKEYS)))
    for lo, hi, _, _ in jobs:
        arr = np.load(cfile(lo))
        if arr.shape[0] != hi - lo:
            raise ValueError("stored bootstrap chunk has the wrong length")
        out[lo:hi] = arr
    point = sc.boot_resample(np.arange(labels.shape[0]), np.ascontiguousarray(labels.T.astype(np.float64)),
                             [np.ascontiguousarray(p.T.astype(np.float64)) for p in probs], spec["keys"],
                             spec["groups"])
    return out, point


def cmd_analyze(a, log):
    import multiprocessing as mp
    from scipy.stats import kendalltau
    t_start = time.perf_counter()
    bud = Budget(a.max_minutes, a.min_avail_gb, a.mem_check_s)
    N = int(a.draws)
    sites = list(a.sites)
    m1 = json.load(open(out_root() / "task26_metrics.json", encoding="utf-8"))
    _, PR = load_pr()
    SP = site_specs(PR)
    # # ---------- completeness ----------
    missing = [(s, r, k, d) for s in sites for r in CP_RUNS for k in CP_KS for d in range(N)
               if not cp_path(s, r, k, d).is_file()]
    if missing:
        raise RuntimeError(f"{len(missing)} CalibPrompt runs missing")
    infos = []
    for s in sites:
        for r in CP_RUNS:
            for k in CP_KS:
                for d in range(N):
                    with np.load(cp_path(s, r, k, d)) as z:
                        infos.append({"site": s, "k": k, **json.loads(str(z["info"]))})
    res = {"n_draws": N, "ks": list(CP_KS), "models": list(CP_MODELS), "methods": list(METHODS),
           "keys": list(FULL_KEYS), "train_runs": len(infos)}
    res["run_time"] = {f"{s}@{k}": {"runs": sum(1 for i in infos if i["site"] == s and i["k"] == k),
                                     "train_s_mean": float(np.mean([i["train_s"] for i in infos
                                                                    if i["site"] == s and i["k"] == k])),
                                     "eval_s_mean": float(np.mean([i["eval_s"] for i in infos
                                                                   if i["site"] == s and i["k"] == k]))}
                       for s in sites for k in CP_KS}
    res["run_time"]["total_train_eval_hours"] = float(sum(i["train_s"] + i["eval_s"] for i in infos) / 3600)
    res["train_final"] = {f"{s}@{k}": {f: _dist([i[f] for i in infos if i["site"] == s and i["k"] == k])
                                       for f in ("final_loss", "final_ls", "final_smac", "final_as", "ctx_norm", "steps")}
                          for s in sites for k in CP_KS}
    nonfinite = sum(1 for i in infos if not np.isfinite(i["final_loss"]))
    res["train_nonfinite_final_loss"] = nonfinite
    # # ---------- CalibPrompt metrics per draw ----------
    jobs = []
    for s in sites:
        sp = SP[s]
        for mdl in CP_MODELS:
            runs = ENS[mdl] if mdl in ENS else (RUN_OF[mdl],)
            for k in CP_KS:
                jobs.append({"site": s, "model": mdl, "k": k, "runs": runs, "n_draws": N, "lab": sp["lab"],
                             "cols": sp["cols"], "groups": sp["groups"]})
    # # ---------- V-variants on the same N draws (per-draw arrays) ----------
    jobs21, S, _ = t21_jobs()
    jobs22, _, _ = openi_jobs()
    vjobs = []
    for (site, key), j in {**jobs21, **jobs22}.items():
        if key not in CP_MODELS or site not in sites:
            continue
        for k in CP_KS:
            jj = dict(j)
            jj["part"] = k
            jj["n_draws_run"] = N
            vjobs.append(jj)
    jobs.sort(key=lambda j: -j["lab"].size * len(j["runs"]))
    # # Task 26C: every finished cell is stored under _parts\analyze_N<N> and reused, so that a run stopped by the
    # # time budget (--max-minutes) resumes; --fresh deletes the stored cells first
    import pickle
    parts = out_root() / "_parts" / f"analyze_N{N}"
    check_out(parts / "x")
    if a.fresh and parts.is_dir():
        shutil.rmtree(parts)
    parts.mkdir(parents=True, exist_ok=True)

    def pfile(kind, site, model, k):
        return parts / f"{kind}__{site}__{model.replace(' ', '_')}__{k}.pkl"

    def stored(kind, site, model, k):
        f = pfile(kind, site, model, k)
        if not f.is_file():
            return None
        with open(f, "rb") as fh:
            return pickle.load(fh)

    def store(kind, site, model, k, obj):
        f = pfile(kind, site, model, k)
        with open(str(f) + ".tmp", "wb") as fh:
            pickle.dump(obj, fh)
        os.replace(str(f) + ".tmp", f)

    CPR, VR = {}, {}
    todo_cp, todo_v = [], []
    for j in jobs:
        r = stored("cp", j["site"], j["model"], j["k"])
        if r is None:
            todo_cp.append(j)
        else:
            CPR[(j["site"], j["model"], j["k"])] = r
    for j in vjobs:
        r = stored("v", j["site"], j["model"], j["part"])
        if r is None:
            todo_v.append(j)
        else:
            VR[(j["site"], j["model"], j["part"])] = r
    log.summary(f"analyze: {len(CPR) + len(VR)} metric cells stored, {len(todo_cp) + len(todo_v)} to run")
    if (todo_cp or todo_v) and not bud.stop():
        with mp.Pool(a.procs, maxtasksperchild=4) as pool:
            for r in pool.imap_unordered(cp_job, todo_cp):
                CPR[(r["site"], r["model"], r["k"])] = r["arr"]
                store("cp", r["site"], r["model"], r["k"], r["arr"])
                if bud.stop():
                    break
            if not bud.reason:
                for r in pool.imap_unordered(metrics_job, todo_v):
                    VR[(r["site"], r["model"], r["part"])] = r
                    store("v", r["site"], r["model"], r["part"], r)
                    if bud.stop():
                        break
    if len(CPR) < len(jobs) or len(VR) < len(vjobs):
        log.summary(f"analyze: STOPPED cleanly ({bud.reason}); {len(CPR) + len(VR)} of {len(jobs) + len(vjobs)} metric "
                    f"cells stored; rerun the same command to resume; {(time.perf_counter() - t_start) / 60:.1f} min")
        return EXIT_STOPPED
    log.summary(f"analyze: metrics of {len(jobs)} CalibPrompt (site, model, k) cells and {len(vjobs)} V-variant cells "
                f"over {N} draws; {(time.perf_counter() - t_start) / 60:.1f} min")
    groups = {s: list(SP[s]["groups"]) for s in sites}
    # # per-draw arrays per method: (N, G, len(FULL_KEYS)); V0 constant over draws
    di_full = {k: i for i, k in enumerate(FULL_KEYS)}
    di_draw = {k: i for i, k in enumerate(DRAW_KEYS)}

    def method_arr(s, mdl, k, meth):
        G = len(groups[s])
        if meth == "CP":
            return CPR[(s, mdl, k)]
        if meth == "V0":
            v0 = m1["metrics"][s][mdl]["V0"]
            row = np.array([[v0[g][kk] for kk in FULL_KEYS] for g in groups[s]])
            return np.repeat(row[None], N, axis=0)
        name = res["v9_best"][s][str(k)][mdl] if meth == "V9best" else meth
        a_ = VR[(s, mdl, k)][f"{name}@{k}"]                     # # (N, G, len(DRAW_KEYS))
        out = np.full((N, G, len(FULL_KEYS)), np.nan)
        for kk, j in di_draw.items():
            out[:, :, di_full[kk]] = a_[:, :, j]
        v0 = m1["metrics"][s][mdl]["V0"]                        # # prior shift / Platt keep each class's AUROC
        out[:, :, di_full["auroc"]] = np.array([v0[g]["auroc"] for g in groups[s]])[None]
        return out

    # # ---------- best V9 per site, leave-one-site-out (mean ECE of the same model at the same k, Step 1, 50 draws) ----------
    res["v9_best"] = {}
    for s in sites:
        for k in CP_KS:
            for mdl in CP_MODELS:
                score = {v: float(np.mean([m1["metrics"][o][mdl][f"{v}@{k}"]["all"]["ece"]["mean"]
                                           for o in SITES if o != s])) for v in ("V9t", "V9s")}
                res["v9_best"].setdefault(s, {}).setdefault(str(k), {})[mdl] = min(score, key=score.get)
    res["v9_rule"] = ("per target site, k and model: V9t or V9s, whichever has the lower mean ECE (Step 1, 50 draws) "
                      "averaged over the other four sites")
    # # ---------- tables: every method, every model ----------
    res["metrics"] = {}
    for s in sites:
        for mdl in CP_MODELS:
            for k in CP_KS:
                for meth in METHODS:
                    arr = method_arr(s, mdl, k, meth)
                    res["metrics"].setdefault(s, {}).setdefault(mdl, {}).setdefault(str(k), {})[meth] = {
                        g: {kk: _dist(arr[:, gi, j]) for j, kk in enumerate(FULL_KEYS)} for gi, g in enumerate(groups[s])}
    # # ---------- paired differences over draws: CP - X ----------
    res["cp_minus"] = {}
    for s in sites:
        for mdl in ("A ens", "C ens"):
            for k in CP_KS:
                cp = method_arr(s, mdl, k, "CP")
                for meth in ("V0", "V7", "V8", "V9best"):
                    diff = cp - method_arr(s, mdl, k, meth)
                    res["cp_minus"].setdefault(s, {}).setdefault(mdl, {}).setdefault(str(k), {})[meth] = {
                        g: {kk: {**_dist(diff[:, gi, j]), "share_below_0": float((diff[:, gi, j] < 0).mean())}
                            for j, kk in enumerate(FULL_KEYS)} for gi, g in enumerate(groups[s])}
    # # ---------- C - A under CalibPrompt ----------
    res["c_minus_a"] = {}
    for s in sites:
        for k in CP_KS:
            for tag, am, cm_ in (("s0", "A s0", "C s0"), ("s1", "A s1", "C s1"), ("s2", "A s2", "C s2"),
                                 ("ensemble", "A ens", "C ens")):
                diff = CPR[(s, cm_, k)] - CPR[(s, am, k)]
                res["c_minus_a"].setdefault(s, {}).setdefault(str(k), {})[tag] = {
                    g: {kk: _dist(diff[:, gi, j]) for j, kk in enumerate(FULL_KEYS)} for gi, g in enumerate(groups[s])}
    # # ---------- ranking of the methods by each calibration metric (means over draws, group "all") ----------
    res["ranking"] = {}
    for s in sites:
        for mdl in ("A ens", "C ens"):
            for k in CP_KS:
                means = {meth: {kk: res["metrics"][s][mdl][str(k)][meth]["all"][kk]["mean"] for kk in RANK_KEYS}
                         for meth in METHODS}
                order = {kk: sorted(METHODS, key=lambda m_: means[m_][kk]) for kk in RANK_KEYS}
                tau = {kk: float(kendalltau([means[m_]["ece"] for m_ in METHODS],
                                            [means[m_][kk] for m_ in METHODS]).statistic) for kk in RANK_KEYS}
                res["ranking"].setdefault(s, {}).setdefault(mdl, {})[str(k)] = {
                    "order": order, "kendall_tau_vs_ece": tau,
                    "same_best_as_ece": {kk: order[kk][0] == order["ece"][0] for kk in RANK_KEYS},
                    "cp_rank": {kk: order[kk].index("CP") + 1 for kk in RANK_KEYS}}
    # # ---------- paired bootstrap: C ensemble, draw 0, CP - V7 and CP - V8 (Task 16 resampling, 1,000, seed 0) ----------
    res["bootstrap"] = {}
    for s in sites:
        sp = SP[s]
        site_m = m1["draw0"][s]["C ens"]
        z = None
        for (site, key), j in {**jobs21, **jobs22}.items():
            if site == s and key == "C ens":
                z = j["z"]
        for k in CP_KS:
            d0 = site_m[str(k)]
            p_cp = cp_probs(s, "C ens", k, 0)
            p7 = np.column_stack([ec.sigmoid(z[:, c] + d0["V7"][str(c)]) if str(c) in d0["V7"] else
                                  np.full(len(z), 0.5) for c in range(z.shape[1])])
            p8 = np.column_stack([ec.sigmoid(d0["V8"][str(c)][0] * z[:, c] + d0["V8"][str(c)][1])
                                  if str(c) in d0["V8"] else np.full(len(z), 0.5) for c in range(z.shape[1])])
            G = list(sp["groups"].values())
            bt = resumable_bootstrap(sp["lab"], [p_cp, p7, p8], [list(sc.BKEYS)] * 3, G, 1000, 0, a.procs,
                                     out_root() / "_boot_tmp", parts / f"boot__{s}__{k}", bud)
            if bt is None:
                log.summary(f"analyze: bootstrap STOPPED cleanly ({bud.reason}) at {s} k {k}; rerun the same command "
                            f"to resume; {(time.perf_counter() - t_start) / 60:.1f} min")
                return EXIT_STOPPED
            boot, point = bt
            out = {}
            for e, meth in ((1, "V7"), (2, "V8")):
                for gi, g in enumerate(sp["groups"]):
                    for j, kk in enumerate(sc.BKEYS):
                        out.setdefault(f"CP-{meth}", {}).setdefault(g, {})[kk] = sc.diff_summary(
                            boot[:, 0, gi, j] - boot[:, e, gi, j], point[0, gi, j] - point[e, gi, j])
            res["bootstrap"].setdefault(s, {})[str(k)] = out
            log.summary(f"bootstrap {s} k {k}: CP - V7 ECE {out['CP-V7']['all']['ece']['point']:+.4f} "
                        f"[{out['CP-V7']['all']['ece']['ci95'][0]:+.4f}, {out['CP-V7']['all']['ece']['ci95'][1]:+.4f}]; "
                        f"CP - V8 ECE {out['CP-V8']['all']['ece']['point']:+.4f} "
                        f"[{out['CP-V8']['all']['ece']['ci95'][0]:+.4f}, {out['CP-V8']['all']['ece']['ci95'][1]:+.4f}]")
    shutil.rmtree(out_root() / "_boot_tmp", ignore_errors=True)
    res["seconds"] = time.perf_counter() - t_start
    write_json(out_root() / ("task26_analysis.json" if sites == list(SITES) else "task26_analysis_partial.json"), res)
    for s in sites:
        for k in CP_KS:
            mt = res["metrics"][s]["C ens"][str(k)]
            log.summary(f"{s} k {k} C ens ECE: " + ", ".join(f"{m_} {mt[m_]['all']['ece']['mean']:.4f}" for m_ in METHODS)
                        + f" | AUROC V0 {mt['V0']['all']['auroc']['mean']:.4f} CP {mt['CP']['all']['auroc']['mean']:.4f}")
    log.summary(f"written task26_analysis.json; {(time.perf_counter() - t_start) / 60:.1f} min")
    return 0


# ============================== main ==============================

def main(argv=None):
    ap = argparse.ArgumentParser(description="Task 26 CalibPrompt on KAD and calibration metrics (aggregates only).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("metrics")
    s.add_argument("--log-dir", default=P["physionet_logs"])
    s.add_argument("--procs", type=int, default=20)
    s.add_argument("--quick", action="store_true", help="# 2 models, 2 draws: code check only")
    s = sub.add_parser("features")
    s.add_argument("--log-dir", default=P["physionet_logs"])
    s.add_argument("--sets", nargs="+", default=list(IMSETS), choices=IMSETS)
    s.add_argument("--batch-size", type=int, default=64)
    s.add_argument("--num-workers", type=int, default=8)
    s.add_argument("--overwrite", action="store_true")
    s.add_argument("--skip-check", action="store_true")
    s = sub.add_parser("train")
    s.add_argument("--log-dir", default=P["physionet_logs"])
    s.add_argument("--runs", nargs="+", default=list(CP_RUNS), choices=CP_RUNS)
    s.add_argument("--sites", nargs="+", default=list(SITES), choices=SITES)
    s.add_argument("--ks", nargs="+", type=int, default=list(CP_KS))
    s.add_argument("--draws", type=int, default=10)
    s.add_argument("--first-draw", type=int, default=0)
    s.add_argument("--eval-batch", type=int, default=256)
    s.add_argument("--overwrite", action="store_true")
    s = sub.add_parser("analyze")
    s.add_argument("--log-dir", default=P["physionet_logs"])
    s.add_argument("--draws", type=int, default=10)
    s.add_argument("--procs", type=int, default=20)
    s.add_argument("--sites", nargs="+", default=list(SITES), choices=SITES)
    for name, gb in (("features", 6.0), ("train", 4.0), ("analyze", 4.0)):
        s = sub.choices[name]
        s.add_argument("--max-minutes", type=float, default=0.0,
                       help="# Task 26C: stop cleanly after this many minutes (0 = no limit); rerun to resume")
        s.add_argument("--min-avail-gb", type=float, default=gb,
                       help="# Task 26C: stop cleanly when available physical memory falls below this (GB)")
        s.add_argument("--mem-check-s", type=float, default=30.0, help="# seconds between memory checks")
    sub.choices["analyze"].add_argument("--fresh", action="store_true", help="# delete the stored analyze cells first")
    a = ap.parse_args(argv)
    log = Log(a.log_dir, a.cmd)
    sys.stdout = sys.stderr = log.fh
    try:
        return {"metrics": cmd_metrics, "features": cmd_features, "train": cmd_train,
                "analyze": cmd_analyze}[a.cmd](a, log)
    except BaseException as err:  # noqa: BLE001
        log.info(traceback.format_exc())
        # # console: the exception type and OUR code locations only (file:line:function), never the message
        frames = traceback.extract_tb(err.__traceback__)
        locs = " > ".join(f"{Path(f.filename).name}:{f.lineno}:{f.name}" for f in frames[-6:])
        summary(f"FAILED {type(err).__name__}; code locations: {locs}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
