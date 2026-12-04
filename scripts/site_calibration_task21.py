# Task 21: few-label site calibration on all external sites (NIH test, CheXpert test, PadChest, ChestX-Det10) plus a
# Beta-binomial shrinkage prior estimator (V9). Short GPU inference with the existing checkpoints, no training.
# Imports the Task 17-20 scripts (prior_shift_eval, robust_prior_eval, padchest_task18, eval_calibration,
# task16_seed_analysis) and does NOT modify them or their outputs. New outputs only under <kad_runs>\task21_eval.
#
# Subcommands
#   overlap  ChestX-Det10 test images vs NIH ChestX-ray14 (all 112,120 images). ChestX-Det10 files are renumbered, so
#            images are matched by content: SHA-1 of the decoded 8-bit grey pixels (exact) or, if no exact match, the
#            nearest 32x32 box-filtered thumbnail (cosine distance d1 <= NEAR_D and d1 <= NEAR_RATIO * second best).
#            Counts image and patient overlap with NIH val5000 and the NIH official test split; writes the
#            ChestX-Det10 calibration pool (NIH val5000 minus every image of an overlapping patient).
#   split    PadChest patient-wise split (seed 0): 20 % of patients -> calibration pool, 80 % -> test part.
#   predict  8 checkpoints, fp16 (Tasks 15/16 forward pass): MIMIC official test split with the 193 PadChest queries
#            and with the 10 ChestX-Det10 queries (source priors), ChestX-Det10 test (542 images, KAD's 10 classes and
#            query texts), NIH val5000 with the 10 ChestX-Det10 queries. Code-path checks: MIMIC test with the 41
#            MIMIC queries and NIH val5000 with the 14 NIH queries are recomputed and compared with Task 15/16 files.
#   analyze  estimators V0, V3 (oracle), V7(k), V8(k), V9(k) on the four sites; leave-one-site-out choice of m;
#            C - A over draws and paired bootstrap; exact reproduction checks against Task 19 and Task 20.
#
# Estimators (per class; prior formula of Task 17: logit p' = logit p + logit pi_t - logit pi_s, pi_s = mean p of the
# same model on all MIMIC test images for the same query; Task 17 matching for NIH / CheXpert)
#   V0 none; V3 pi_t = test prevalence (oracle, upper bound only)
#   V7(k) pi_t = (n1 + 1) / (k + 2) from k labeled calibration-pool images (Task 19)
#   V9(k) pi_t = (n1 + m pi_0) / (k + m); pi_0 = mean p of the model on the unlabeled target test part ("V9t") or
#         pi_0 = pi_s ("V9s"); m from {0, 1, 2, 5, 10, 20, 50, 100, 200} chosen leave-one-site-out: for each target site
#         the m minimising the mean over the OTHER sites of the k = 25 macro ECE (mean over 50 draws and over the 8
#         checkpoints). pi_t is clipped to [1e-6, 1 - 1e-6] before the logit (only m = 0 can reach 0 or 1).
#   V8(k) few-label Platt (Task 19), k in {100, 200, 500}, reference only
#   k in {10, 25, 50, 100, 200, 500} (only k <= pool size); draw d = default_rng(d).choice(n_pool, k, replace=False),
#   d = 0..49, the same images for every model and class (Task 19). Ensembles: p = mean of the 3 seeds' sigmoid, z =
#   logit p (Task 17).
#
# DATA PROTECTION: the console gets only "SUMMARY ..." lines with aggregates. Full logs go to the data roots' _logs
# folders (predict / analyze: <physionet>\_logs because MIMIC predictions are read). Per-image arrays (predictions,
# masks, match indices) are written only under <kad_runs>\task21_eval. No file name, ImageID, PatientID, report text
# or per-image row is printed or written into the repository.
#
# Usage: python -I scripts/site_calibration_task21.py {overlap|split|predict|analyze} [options]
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
import padchest_task18 as t18  # noqa: E402
import prior_shift_eval as pse  # noqa: E402
import robust_prior_eval as rpe  # noqa: E402
import task16_seed_analysis as ts  # noqa: E402
from kadwrap.paths import P, REPO_ROOT, is_inside  # noqa: E402

SITES = ("nih", "chexpert", "padchest", "det10")
SITE_LABEL = {"nih": "NIH test", "chexpert": "CheXpert test", "padchest": "PadChest test part (80 %)",
              "det10": "ChestX-Det10 test"}
KS = (10, 25, 50, 100, 200, 500)
PLATT_KS = (100, 200, 500)
M_GRID = (0, 1, 2, 5, 10, 20, 50, 100, 200)
SEL_K = 25
N_DRAWS = 50
BOOT_KS = (25, 100)
BOOT_DRAW = 0
BOOT_VARIANTS = ("V7", "V9t")
PI_CLIP = 1e-6
CAL_SHARE = 0.2
SPLIT_SEED = 0
SEEDS = (0, 1, 2)
SINGLE = ("R0", "A s0", "A s1", "A s2", "C s0", "C s1", "C s2", "C03 s0")
MODELS = SINGLE + ("A ens", "C ens")
PAIRS = (("s0", "A s0", "C s0"), ("s1", "A s1", "C s1"), ("s2", "A s2", "C s2"), ("ensemble", "A ens", "C ens"))
BOOT_MODELS = ("A s0", "A s1", "A s2", "C s0", "C s1", "C s2", "A ens", "C ens")
VKEYS = ("ece", "brier", "aurc")
BKEYS = ("auroc", "ece", "brier", "aurc")
PI0_VARIANTS = {"V9t": "target", "V9s": "source"}
NEAR_D, NEAR_RATIO = 0.02, 0.5
N_MIMIC_TEST = 4968
# # ChestX-Det10 class -> NIH ChestX-ray14 label (eval_calibration.NIH_Q wording); None = no NIH label
DET10_TO_NIH = {"Atelectasis": "atelectasis", "Calcification": None, "Consolidation": "consolidation",
                "Effusion": "pleural effusion", "Emphysema": "emphysema", "Fibrosis": "fibrosis", "Fracture": None,
                "Mass": "lung mass", "Nodule": "lung nodule", "Pneumothorax": "pneumothorax"}
OUT_SETS = ("mimic_test_padchest193", "mimic_test_det10", "chestxdet10_test", "nih_val5000_det10")


def summary(msg):
    print(f"SUMMARY {msg}", file=sys.__stdout__, flush=True)


def out_root():
    return Path(P["kad_runs"]) / "task21_eval"


def check_out(path):
    # # every file this script writes must lie under task21_eval (outside the repository and the data folders)
    if not is_inside(path, out_root()) or is_inside(path, REPO_ROOT):
        raise ValueError("refusing to write outside <kad_runs>\\task21_eval")


def write_json(path, obj):
    check_out(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, default=float)


def save_npz(path, **arrays):
    check_out(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, **arrays)


class Log(t18.Log):
    def __init__(self, log_dir, tag):
        if is_inside(log_dir, REPO_ROOT):
            raise ValueError("the log folder must be outside the repository")
        os.makedirs(log_dir, exist_ok=True)
        self.path = Path(log_dir) / f"task21_{tag}_{datetime.datetime.now():%Y%m%d_%H%M%S}.log"
        self.fh = open(self.path, "a", encoding="utf-8", buffering=1)

    def summary(self, msg):
        self.info("SUMMARY " + msg)
        summary(msg)


def det10_config():
    from kadwrap.config import load_config
    cfg = load_config(str(REPO_ROOT / "configs" / "kad224_zeroshot_chestxdet10.yaml"))
    classes = list(cfg["data"]["classes"])
    queries = list(cfg["prompt_sets"][cfg["primary_prompt_set"]])
    assert list(DET10_TO_NIH) == classes, "ChestX-Det10 class list changed"
    return classes, queries


# ============================== estimators and helpers (pure numpy; tested on synthetic data) ==============================

def shrink_prior(n1, k, m, pi0):
    # # Beta-binomial posterior mean with prior Beta(m pi0, m (1 - pi0)): (n1 + m pi0) / (k + m)
    if k + m <= 0:
        raise ValueError("k + m must be positive")
    return (n1 + m * pi0) / (k + m)


def binary_counts(yv):
    y = np.asarray(yv, dtype=np.float64)
    msk = pse.binary_mask(y)
    return int((y[msk] == 1).sum()), int(msk.sum())


def v9_prior(yv, m, pi0):
    n1, nb = binary_counts(yv)
    return shrink_prior(n1, nb, m, pi0)


def clip_prior(pi):
    return min(max(float(pi), PI_CLIP), 1.0 - PI_CLIP)


def select_m(crit, target, grid=M_GRID):
    # # leave-one-site-out: crit {site: values over grid}; the target site's values are never read.
    # # Returns (m, scores over grid); ties -> the smallest m (first minimum).
    others = [s for s in crit.keys() if s != target]
    if not others:
        raise ValueError("no other site to select m on")
    scores = [float(np.mean([crit[s][i] for s in others])) for i in range(len(grid))]
    return grid[int(np.argmin(scores))], scores


def gain_share(v0, v3, v):
    # # share of the V0 -> V3 ECE improvement reached by v; None where the oracle gain is not positive
    d = v0 - v3
    return (v0 - v) / d if d > 0 else None


def patient_split(patient_ids, share=CAL_SHARE, seed=SPLIT_SEED):
    # # True = calibration pool. Sorted unique patients, permuted with default_rng(seed); the first round(share * n)
    # # patients form the pool; every image of a patient goes to the same part.
    uniq = sorted(set(patient_ids))
    perm = np.random.default_rng(seed).permutation(len(uniq))
    n_cal = int(round(share * len(uniq)))
    cal = {uniq[i] for i in perm[:n_cal]}
    return np.array([p in cal for p in patient_ids], dtype=bool)


def dist(v):
    return rpe.dist(v)


# ============================== image fingerprints (ChestX-Det10 <-> NIH) ==============================

def fingerprint(path):
    import hashlib
    from PIL import Image
    with Image.open(path) as im:
        g = im.convert("L")
        a = np.ascontiguousarray(np.asarray(g))
        h = hashlib.sha1(a.tobytes() + repr(a.shape).encode()).digest()
        t = np.asarray(g.resize((32, 32), Image.BOX), dtype=np.float32).ravel()
    return h, t


def _fp_job(job):
    i, path = job
    try:
        h, t = fingerprint(path)
        return i, h, t, None
    except Exception as err:  # noqa: BLE001
        return i, None, None, type(err).__name__


def fingerprints(paths, procs):
    import multiprocessing as mp
    n = len(paths)
    H = [None] * n
    T = np.zeros((n, 1024), dtype=np.float32)
    errs = {}
    jobs = list(enumerate(paths))
    if procs <= 1:
        res = map(_fp_job, jobs)
        for i, h, t, e in res:
            H[i] = h
            if t is not None:
                T[i] = t
            if e:
                errs[e] = errs.get(e, 0) + 1
    else:
        with mp.Pool(procs) as pool:
            for i, h, t, e in pool.imap_unordered(_fp_job, jobs, chunksize=64):
                H[i] = h
                if t is not None:
                    T[i] = t
                if e:
                    errs[e] = errs.get(e, 0) + 1
    return H, T, errs


def normalise_thumbs(T):
    T = T.astype(np.float64) - T.mean(axis=1, keepdims=True)
    n = np.linalg.norm(T, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return T / n


def match_images(Hq, Tq, Hr, Tr, near_d=NEAR_D, near_ratio=NEAR_RATIO, chunk=20000):
    # # -> ref index per query (-1 = none), kind ("exact" / "near" / "none" / "failed"), d1, d2 (cosine distances)
    by_hash = {}
    for j, h in enumerate(Hr):
        if h is not None:
            by_hash.setdefault(h, []).append(j)
    qn, rn = normalise_thumbs(Tq), normalise_thumbs(Tr)
    nq = len(Hq)
    best = np.full(nq, -1)
    d1 = np.full(nq, np.inf)
    d2 = np.full(nq, np.inf)
    for lo in range(0, len(Hr), chunk):
        s = qn @ rn[lo:lo + chunk].T
        d = 2.0 - 2.0 * s
        top2 = np.argsort(d, axis=1)[:, :2]
        for q in range(nq):
            for j in top2[q]:
                dj = d[q, j]
                if dj < d1[q]:
                    d2[q], d1[q], best[q] = d1[q], dj, lo + j
                elif dj < d2[q]:
                    d2[q] = dj
    idx = np.full(nq, -1)
    kind, multi = [], 0
    for q in range(nq):
        if Hq[q] is None:
            kind.append("failed")
        elif Hq[q] in by_hash:
            idx[q] = by_hash[Hq[q]][0]
            multi += int(len(by_hash[Hq[q]]) > 1)
            kind.append("exact")
        elif d1[q] <= near_d and d1[q] <= near_ratio * d2[q]:
            idx[q] = best[q]
            kind.append("near")
        else:
            kind.append("none")
    return idx, np.array(kind), d1, d2, multi


# ============================== per-site evaluation (worker) ==============================

def _class_values(y, p, keys):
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
    return out


class SiteEval:
    # # macro metrics over a site's evaluated classes and groups, with the same functions and summation order as
    # # prior_shift_eval.set_point (binary entries; classes in column order; np.mean of the per-class list)
    def __init__(self, lab, cols, groups):
        self.cols = list(cols)
        self.groups = {g: list(c) for g, c in groups.items()}
        self.y, self.m = {}, {}
        for c in self.cols:
            y = lab[:, c]
            msk = pse.binary_mask(y)
            self.m[c] = None if msk.all() else msk
            self.y[c] = y if msk.all() else y[msk]

    def per_class(self, getp, keys):
        per = {}
        for c in self.cols:
            pc = getp(c)
            if self.m[c] is not None:
                pc = pc[self.m[c]]
            per[c] = _class_values(self.y[c], pc, keys)
        return per

    def macros(self, per, keys):
        # # -> array (G, len(keys))
        return np.array([[float(np.mean([per[c][j] for c in gc])) for j in range(len(keys))]
                         for gc in self.groups.values()])


def _getp_shift(z, deltas):
    return lambda c: ec.sigmoid(z[:, c] + deltas[c])


def site_job(job):
    # # one (site, model): mode "grid" (V9 at k = SEL_K over the m grid, ECE and Brier) or "full"
    t0 = time.perf_counter()
    z, p, lab, zv, labv = job["z"], job["p"], job["lab"], job["zv"], job["labv"]
    cols, pi_s, pi0, true = job["cols"], job["pi_s"], job["pi0"], job["true"]
    se = SiteEval(lab, cols, job["groups"])
    n_pool = labv.shape[0]
    res = {"site": job["site"], "model": job["model"], "mode": job["mode"]}
    if job["mode"] == "grid":
        draws = rpe.draw_indices(n_pool, SEL_K, job["n_draws"])
        g = {v: np.full((len(M_GRID), len(draws), 2), np.nan) for v in PI0_VARIANTS}
        for di, idx in enumerate(draws):
            cnt = {c: binary_counts(labv[idx, c]) for c in cols}
            for v, src in PI0_VARIANTS.items():
                base = pi0 if src == "target" else pi_s
                for mi, m in enumerate(M_GRID):
                    deltas = {c: pse.prior_shift_logit(pi_s[c], clip_prior(shrink_prior(cnt[c][0], cnt[c][1], m,
                                                                                         base[c]))) for c in cols}
                    per = se.per_class(_getp_shift(z, deltas), ("ece", "brier"))
                    g[v][mi, di] = se.macros(per, ("ece", "brier"))[0]
        res["grid"] = {v: {"ece_mean": g[v][:, :, 0].mean(axis=1).tolist(),
                           "brier_mean": g[v][:, :, 1].mean(axis=1).tolist()} for v in PI0_VARIANTS}
        res["seconds"] = time.perf_counter() - t0
        return res

    # # ---------- full ----------
    per0 = se.per_class(lambda c: p[:, c], BKEYS)
    res["V0"] = se.macros(per0, BKEYS)
    auc0 = {c: per0[c][0] for c in cols}
    d3 = {c: pse.prior_shift_logit(pi_s[c], true[c]) for c in cols}
    per3 = se.per_class(_getp_shift(z, d3), BKEYS)
    res["V3"] = se.macros(per3, BKEYS)
    inv = {"max_abs_auroc_diff": max(abs(per3[c][0] - auc0[c]) for c in cols), "saturated": 0, "checked": 1}

    def check_inv(getp):
        sat = 0
        for c in cols:
            pc = getp(c)
            sat += int(((pc == 0.0) | (pc == 1.0)).sum())
            y = lab[:, c]
            msk = pse.binary_mask(y)
            inv["max_abs_auroc_diff"] = max(inv["max_abs_auroc_diff"], abs(ec.auroc(y[msk], pc[msk]) - auc0[c]))
        inv["saturated"] += sat
        inv["checked"] += 1

    # # V9 at k = 0 with the target pi_0 (no labels at all)
    d90 = {c: pse.prior_shift_logit(pi_s[c], clip_prior(pi0[c])) for c in cols}
    res["V9t@0"] = {"macros": se.macros(se.per_class(_getp_shift(z, d90), VKEYS), VKEYS),
                    "prior_err": float(np.mean([abs(pi0[c] - true[c]) for c in cols]))}
    check_inv(_getp_shift(z, d90))
    msel = job["m_sel"]
    res["boot_pi"] = {}
    for k in KS:
        if k > n_pool:
            continue
        draws = rpe.draw_indices(n_pool, k, job["n_draws"])
        acc = {v: {"macros": [], "prior_err": []} for v in ("V7", "V9t", "V9s")}
        acc8 = {"macros": [], "a": [], "at_bound": 0, "unconverged": 0}
        zero_pos = 0
        for di, idx in enumerate(draws):
            cnt = {c: binary_counts(labv[idx, c]) for c in cols}
            zero_pos += sum(cnt[c][0] == 0 for c in cols)
            pis = {"V7": {c: rpe.laplace_prior(labv[idx, c]) for c in cols},
                   "V9t": {c: shrink_prior(cnt[c][0], cnt[c][1], msel["V9t"], pi0[c]) for c in cols},
                   "V9s": {c: shrink_prior(cnt[c][0], cnt[c][1], msel["V9s"], pi_s[c]) for c in cols}}
            for v, pv in pis.items():
                deltas = {c: pse.prior_shift_logit(float(pi_s[c]), clip_prior(pv[c]) if v != "V7" else pv[c])
                          for c in cols}
                getp = _getp_shift(z, deltas)
                acc[v]["macros"].append(se.macros(se.per_class(getp, VKEYS), VKEYS))
                acc[v]["prior_err"].append(float(np.mean([abs(pv[c] - true[c]) for c in cols])))
                if di == 0:
                    check_inv(getp)
                if di == BOOT_DRAW and k in BOOT_KS and v in BOOT_VARIANTS:
                    res["boot_pi"][f"{v}@{k}"] = {int(c): float(deltas[c]) for c in cols}
            if k in PLATT_KS:
                ab = {}
                for c in cols:
                    yv = labv[idx, c]
                    msk = pse.binary_mask(yv)
                    a8, b8, ok8, _, bnd = rpe.fit_logistic(zv[idx, c][msk], yv[msk], lam=rpe.PLATT_L2,
                                                           a_min=rpe.A_MIN)
                    ab[c] = (a8, b8)
                    acc8["a"].append(a8)
                    acc8["at_bound"] += int(bnd)
                    acc8["unconverged"] += int(not ok8)

                def getp8(c, ab=ab):
                    return ec.sigmoid(ab[c][0] * z[:, c] + ab[c][1])
                acc8["macros"].append(se.macros(se.per_class(getp8, VKEYS), VKEYS))
                if di == 0:
                    check_inv(getp8)
        for v in acc:
            res[f"{v}@{k}"] = {"macros": np.array(acc[v]["macros"]), "prior_err": acc[v]["prior_err"]}
        res[f"zero_pos@{k}"] = {"count": int(zero_pos), "of": int(len(draws) * len(cols))}
        if k in PLATT_KS:
            res[f"V8@{k}"] = {"macros": np.array(acc8["macros"]), "a_min": float(np.min(acc8["a"])),
                              "at_bound": acc8["at_bound"], "unconverged": acc8["unconverged"],
                              "fits": len(acc8["a"])}
    res["invariance"] = inv
    res["seconds"] = time.perf_counter() - t0
    return res


# ============================== grouped paired bootstrap (Task 16 resampling) ==============================

_B = {}


def _bt_init(spec):
    _B.clear()
    _B["labT"] = np.load(spec["labels"], mmap_mode="r")
    _B["pT"] = [np.load(x, mmap_mode="r") for x in spec["p"]]
    _B["keys"] = spec["keys"]
    _B["groups"] = spec["groups"]


def boot_resample(idx, labT, pTs, keys, groups):
    # # -> (E, G, 4) macros in BKEYS order (nan where an entry does not compute a key); per resample only the
    # # classes with both values enter (task16_seed_analysis.macro_p rule), means in class order
    E, K = len(pTs), labT.shape[0]
    per = np.full((E, K, len(BKEYS)), np.nan)
    valid = np.zeros(K, dtype=bool)
    for k in range(K):
        y = np.asarray(labT[k])[idx]
        if y.min() == y.max():
            continue
        valid[k] = True
        for e in range(E):
            pk = np.asarray(pTs[e][k])[idx]
            for j, key in enumerate(BKEYS):
                if key in keys[e]:
                    per[e, k, j] = _class_values(y, pk, (key,))[0]
    out = np.full((E, len(groups), len(BKEYS)), np.nan)
    for gi, cols in enumerate(groups):
        v = [k for k in cols if valid[k]]
        if not v:
            continue
        for e in range(E):
            for j, key in enumerate(BKEYS):
                if key in keys[e]:
                    out[e, gi, j] = np.mean([per[e, k, j] for k in v])
    return out


def _bt_chunk(job):
    lo, hi, n_boot, seed = job
    n = _B["labT"].shape[1]
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        if i < lo:
            continue
        if i >= hi:
            break
        out.append(boot_resample(idx, _B["labT"], _B["pT"], _B["keys"], _B["groups"]))
    return lo, np.array(out)


def grouped_bootstrap(labels, probs, keys, groups, n_boot, seed, procs, tmp_dir):
    # # labels (N, K) binary; probs: list of (N, K); keys: per entry the subset of BKEYS to compute.
    # # Same image resamples as task16_seed_analysis.bootstrap_p (default_rng(seed), integers(0, n, n) per resample).
    import multiprocessing as mp
    tmp_dir = Path(tmp_dir)
    check_out(tmp_dir / "x")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    spec = {"labels": str(tmp_dir / "labels.npy"), "p": [], "keys": [list(k) for k in keys],
            "groups": [list(g) for g in groups]}
    np.save(spec["labels"], np.ascontiguousarray(labels.T.astype(np.float64)))
    for e, p in enumerate(probs):
        np.save(tmp_dir / f"p{e}.npy", np.ascontiguousarray(p.T.astype(np.float64)))
        spec["p"].append(str(tmp_dir / f"p{e}.npy"))
    step = int(math.ceil(n_boot / max(1, procs * 4)))
    jobs = [(lo, min(lo + step, n_boot), n_boot, seed) for lo in range(0, n_boot, step)]
    out = np.empty((n_boot, len(probs), len(groups), len(BKEYS)))
    if procs <= 1:
        _bt_init(spec)
        res = [_bt_chunk(j) for j in jobs]
    else:
        with mp.Pool(min(procs, len(jobs)), initializer=_bt_init, initargs=(spec,)) as pool:
            res = list(pool.imap_unordered(_bt_chunk, jobs))
    for lo, arr in res:
        out[lo:lo + len(arr)] = arr
    _B.clear()
    point = boot_resample(np.arange(labels.shape[0]), np.ascontiguousarray(labels.T.astype(np.float64)),
                          [np.ascontiguousarray(p.T.astype(np.float64)) for p in probs], spec["keys"], spec["groups"])
    return out, point


def diff_summary(boot, point):
    # # boot (n_boot,), point float -> the task16 bootstrap_p fields
    return {"point": float(point), "mean": float(boot.mean()),
            "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "share_below_0": float((boot < 0).mean())}


# ============================== subcommand: overlap ==============================

def cmd_overlap(a, log):
    import pandas as pd
    t0 = time.perf_counter()
    classes, _ = det10_config()
    with open(P["chestx_det10_test_json"], encoding="utf-8") as fh:
        entries = json.load(fh)
    d10_paths = [os.path.join(P["chestx_det10_images"], e["file_name"]) for e in entries]
    de = pd.read_csv(os.path.join(P["nih_metadata"], "Data_Entry_2017_v2020.csv"), usecols=["Image Index", "Patient ID"])
    nih_names = de["Image Index"].astype(str).tolist()
    nih_pat = de["Patient ID"].to_numpy()
    nih_paths = [os.path.join(P["nih_images"], x) for x in nih_names]
    log.summary(f"overlap: ChestX-Det10 test {len(d10_paths)} images; NIH Data_Entry {len(nih_paths)} images, "
                f"{len(set(nih_pat.tolist()))} patients; fingerprinting with {a.procs} processes")
    Hq, Tq, eq = fingerprints(d10_paths, a.procs)
    Hr, Tr, er = fingerprints(nih_paths, a.procs)
    log.summary(f"overlap: fingerprints done in {(time.perf_counter() - t0) / 60:.1f} min; failures ChestX-Det10 {eq}, "
                f"NIH {er}")
    idx, kind, d1, d2, multi = match_images(Hq, Tq, Hr, Tr)
    kinds = {k: int((kind == k).sum()) for k in ("exact", "near", "none", "failed")}
    row_of = {n: i for i, n in enumerate(nih_names)}
    val = pd.read_csv(P["nih_val5000"], usecols=["image_index"])["image_index"].astype(str).tolist()
    tst = pd.read_csv(os.path.join(P["nih_derived"], "kad_test_official_v2.csv"),
                      usecols=["image_index"])["image_index"].astype(str).tolist()
    val_rows = np.array([row_of[n] for n in val])
    tst_rows = np.array([row_of[n] for n in tst])
    m_rows = idx[idx >= 0]
    m_pat = set(nih_pat[m_rows].tolist())
    val_pat, tst_pat = nih_pat[val_rows], nih_pat[tst_rows]
    res = {"det10_images": len(d10_paths), "nih_images": len(nih_paths), "match_kinds": kinds,
           "exact_hash_with_several_nih_images": multi, "matched_images": int(len(m_rows)),
           "matched_distinct_nih_images": int(len(set(m_rows.tolist()))), "matched_patients": len(m_pat),
           "rule": {"exact": "SHA-1 of decoded 8-bit grey pixels", "near": f"32x32 box thumbnail, cosine distance "
                    f"d1 <= {NEAR_D} and d1 <= {NEAR_RATIO} x second best"},
           "d1_exact": t18.dist(d1[kind == "exact"]) if (kind == "exact").any() else None,
           "d1_near": t18.dist(d1[kind == "near"]) if (kind == "near").any() else None,
           "d1_none": t18.dist(d1[kind == "none"]) if (kind == "none").any() else None,
           "ratio_d1_d2_matched": t18.dist(d1[idx >= 0] / np.maximum(d2[idx >= 0], 1e-12)) if len(m_rows) else None}
    for name, rows, pats in (("nih_val5000", val_rows, val_pat), ("nih_test_official", tst_rows, tst_pat)):
        res[name] = {"images": int(len(rows)), "patients": int(len(set(pats.tolist()))),
                     "det10_images_in_set": int(np.isin(m_rows, rows).sum()),
                     "det10_patients_in_set": int(len(m_pat & set(pats.tolist()))),
                     "set_images_of_det10_patients": int(np.isin(pats, list(m_pat)).sum())}
    pool = ~np.isin(val_pat, list(m_pat))
    res["det10_pool"] = {"definition": "NIH val5000 minus every image of a patient with a matched ChestX-Det10 image",
                         "excluded_images": int((~pool).sum()), "pool_images": int(pool.sum()),
                         "unmatched_det10_images_not_checkable": int(kinds["none"] + kinds["failed"])}
    save_npz(out_root() / "det10_nih_match.npz", nih_row=idx, kind=kind, d1=d1, d2=d2, val5000_pool=pool)
    write_json(out_root() / "det10_overlap.json", res)
    log.summary(f"overlap: matches exact {kinds['exact']}, near {kinds['near']}, none {kinds['none']}, failed "
                f"{kinds['failed']}; matched patients {len(m_pat)}")
    for name in ("nih_val5000", "nih_test_official"):
        r = res[name]
        log.summary(f"overlap with {name} ({r['images']} images, {r['patients']} patients): ChestX-Det10 images in it "
                    f"{r['det10_images_in_set']}; shared patients {r['det10_patients_in_set']}; its images of those "
                    f"patients {r['set_images_of_det10_patients']}")
    log.summary(f"ChestX-Det10 calibration pool: NIH val5000 {len(val)} - {res['det10_pool']['excluded_images']} "
                f"excluded = {res['det10_pool']['pool_images']} images; {(time.perf_counter() - t0) / 60:.1f} min")
    return 0


# ============================== subcommand: split ==============================

def cmd_split(a, log):
    import pandas as pd
    from kadwrap.padchest import kad_padchest_queries, read_labels_csv
    from train_kad import QUERIES_41
    orig_csv = t18.csv_paths()[0]
    df = pd.read_csv(orig_csv)
    queries = kad_padchest_queries()
    assert list(df.columns[3:]) == list(queries), "PadChest CSV label columns differ from the 193 queries"
    ids = df["ImageID"].astype(str).tolist()
    meta, _ = read_labels_csv(Path(P["padchest_metadata"]) / t18.LABELS_CSV, ["ImageID", "PatientID"])
    meta = meta.drop_duplicates()
    assert meta["ImageID"].is_unique, "an ImageID has several PatientIDs"
    pmap = dict(zip(meta["ImageID"], meta["PatientID"]))
    pids = [pmap.get(i) for i in ids]
    missing = sum(p is None or p == "" for p in pids)
    if missing:
        raise ValueError(f"{missing} images without PatientID")
    cal = patient_split(pids)
    lab = df.iloc[:, 3:].to_numpy(dtype=np.float64)
    seen = sorted(t18.seen_mapping(queries, list(QUERIES_41)))
    unseen = [k for k in range(len(queries)) if k not in seen]
    res = {"rule": f"patient-wise; sorted unique PatientIDs permuted with default_rng({SPLIT_SEED}); first "
                   f"round({CAL_SHARE} x n_patients) -> calibration pool", "images": len(ids),
           "patients": len(set(pids))}
    for name, msk in (("calibration_pool", cal), ("test_part", ~cal)):
        pos = lab[msk].sum(axis=0)
        res[name] = {"images": int(msk.sum()), "patients": len({p for p, m in zip(pids, msk) if m}),
                     "positives_total": int(pos.sum()), "positives_seen16": int(pos[seen].sum()),
                     "positives_unseen177": int(pos[unseen].sum()),
                     "classes_with_0_positives": int((pos == 0).sum()),
                     "classes_with_1_positive": int((pos == 1).sum()),
                     "classes_with_ge_10_positives": int((pos >= 10).sum()),
                     "positives_per_class": dist(pos)}
    res["patients_in_both_parts"] = len({p for p, m in zip(pids, cal) if m} & {p for p, m in zip(pids, cal) if not m})
    assert res["patients_in_both_parts"] == 0
    save_npz(out_root() / "padchest_split.npz", calibration_pool=cal)
    write_json(out_root() / "padchest_split.json", res)
    for name in ("calibration_pool", "test_part"):
        r = res[name]
        log.summary(f"PadChest {name}: {r['images']} images, {r['patients']} patients, positives {r['positives_total']} "
                    f"(seen {r['positives_seen16']}, unseen {r['positives_unseen177']}); classes with 0 / 1 / >= 10 "
                    f"positives {r['classes_with_0_positives']} / {r['classes_with_1_positive']} / "
                    f"{r['classes_with_ge_10_positives']}")
    log.summary(f"PadChest split: {res['images']} images, {res['patients']} patients; patients in both parts 0")
    return 0


# ============================== subcommand: predict ==============================

def predict_multi(models, tokenizer, ds, query_sets, device, batch_size, num_workers):
    # # the eval_calibration.predict_set forward pass (fp16 autocast, d = logit_1 - logit_0), with the image features
    # # of a batch computed once and fed to the TQN once per query set
    import torch
    from kadwrap.datasets import make_eval_loader
    from kadwrap.zeroshot import text_features
    image_encoder, text_encoder, tqn = models
    tfs = {n: text_features(text_encoder, tokenizer, q, 256, device, True) for n, q in query_sets.items()}
    loader = make_eval_loader(ds, batch_size, num_workers)
    outs = {n: [] for n in query_sets}
    idx_all = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for batch in loader:
            with torch.autocast("cuda", dtype=torch.float16, enabled=True):
                img_feats, _ = image_encoder(batch["image"].to(device, non_blocking=True))
                logits = {n: tqn(img_feats, tf) for n, tf in tfs.items()}
            for n, lgt in logits.items():
                lg = lgt.float()
                outs[n].append((lg[..., 1] - lg[..., 0]).cpu())
            idx_all.append(batch["index"])
    idx = torch.cat(idx_all).numpy()
    assert len(idx) == len(ds) and np.array_equal(idx, np.arange(len(idx))), "not every image was evaluated in order"
    return {n: torch.cat(v).numpy().astype(np.float64) for n, v in outs.items()}, time.perf_counter() - t0


def _save_pred(path, d, labels, queries, label_names=None):
    save_npz(path, d=d.astype(np.float32), labels=np.asarray(labels).astype(np.int8), queries=np.array(queries),
             uncertain=np.array(False), label_names=np.array(label_names or []))


def cmd_predict(a, log):
    import torch
    from kadwrap.datasets import ChestXDet10Dataset, KadCsvDataset, eval_transform, kad_cxr14_test_transform
    from kadwrap.padchest import kad_padchest_queries
    from train_kad import QUERIES_41
    classes, qd = det10_config()
    q193 = kad_padchest_queries()
    device = torch.device("cuda")
    mimic_csv = os.path.join(P["kad_build"], "v2_testsplit", "fg_radgraph_metric.csv")
    ds_m = KadCsvDataset(mimic_csv, 224, P["physionet_logs"], label_start=1, transform=eval_transform(224))
    ds_d = ChestXDet10Dataset(P["chestx_det10_test_json"], P["chestx_det10_images"], classes, 224,
                              P["chestx_det10_logs"])
    ds_n = KadCsvDataset(P["nih_val5000"], 224, P["nih_logs"], label_start=3, transform=kad_cxr14_test_transform(224))
    assert len(ds_m) == N_MIMIC_TEST, "MIMIC test split size differs"
    assert ds_n.label_names == list(ec.NIH_Q), "NIH val5000 label columns differ from the NIH queries"
    log.summary(f"predict: MIMIC test {len(ds_m)}, ChestX-Det10 test {len(ds_d)}, NIH val5000 {len(ds_n)} images; "
                f"queries PadChest {len(q193)}, ChestX-Det10 {len(qd)} (KAD's list)")
    runs = t18.run_table()
    checks_path = out_root() / "predict_checks.json"
    checks = json.load(open(checks_path, encoding="utf-8")) if checks_path.is_file() else {}
    for name in a.runs:
        ckpt, mdir, label = runs[name]
        od = out_root() / name
        if all((od / f"pred_{s}.npz").is_file() for s in OUT_SETS) and not a.overwrite:
            log.summary(f"predict [{label}]: outputs exist, skipped")
            continue
        t0 = time.perf_counter()
        models, tok, info = ec.load_models(str(ckpt), device)
        old = ec.load_preds(Path(mdir))
        rm, sm = predict_multi(models, tok, ds_m, {"p193": q193, "det10": qd, "q41": list(QUERIES_41)}, device,
                               a.batch_size, a.num_workers)
        rd, sd = predict_multi(models, tok, ds_d, {"det10": qd}, device, a.batch_size, a.num_workers)
        rn, sn = predict_multi(models, tok, ds_n, {"det10": qd, "nih14": list(ec.NIH_Q)}, device, a.batch_size,
                               a.num_workers)
        f32 = lambda x: x.astype(np.float32).astype(np.float64)  # noqa: E731
        c = {"mimic_q41_vs_task15_16_max_abs_d": float(np.abs(f32(rm["q41"]) - old["mimic_test"]["d"]).max()),
             "nih_val5000_q14_vs_task15_16_max_abs_d": float(np.abs(f32(rn["nih14"]) - old["nih_val5000"]["d"]).max()),
             "nih_val5000_labels_equal": bool(np.array_equal(ds_n.labels, old["nih_val5000"]["labels"])),
             "seconds": {"mimic": sm, "det10": sd, "nih_val5000": sn}}
        auc = [ec.auroc(ds_d.labels[:, k], ec.sigmoid(rd["det10"][:, k])) for k in range(len(classes))]
        c["det10_macro_auroc"] = float(np.mean(auc))
        _save_pred(od / "pred_mimic_test_padchest193.npz", rm["p193"], np.zeros((len(ds_m), 0)), q193)
        _save_pred(od / "pred_mimic_test_det10.npz", rm["det10"], np.zeros((len(ds_m), 0)), qd)
        _save_pred(od / "pred_chestxdet10_test.npz", rd["det10"], ds_d.labels, qd, classes)
        _save_pred(od / "pred_nih_val5000_det10.npz", rn["det10"], ds_n.labels, qd, ds_n.label_names)
        checks[label] = c
        write_json(checks_path, checks)
        log.summary(f"predict [{label}]: MIMIC {len(ds_m) / sm:.0f} img/s, Det10 {len(ds_d) / sd:.0f} img/s, NIH val "
                    f"{len(ds_n) / sn:.0f} img/s; check vs Task 15/16 files: MIMIC 41 queries max |d diff| "
                    f"{c['mimic_q41_vs_task15_16_max_abs_d']:.2e}, NIH val5000 14 queries "
                    f"{c['nih_val5000_q14_vs_task15_16_max_abs_d']:.2e} (labels equal "
                    f"{c['nih_val5000_labels_equal']}); ChestX-Det10 macro AUROC {c['det10_macro_auroc']:.4f}; "
                    f"{time.perf_counter() - t0:.0f} s")
        del models
        torch.cuda.empty_cache()
    return 0


# ============================== subcommand: analyze ==============================

def load_all():
    # # PR[label][set] = {"d", "labels", "queries"}; sets from Task 15/16, Task 20 and this task
    runs = t18.run_table()
    PR = {}
    for name, (_, mdir, label) in runs.items():
        pr = ec.load_preds(Path(mdir))
        pr["padchest"] = ec.load_preds(Path(P["kad_runs"]) / "task20_eval" / name)["padchest"]
        for s, v in ec.load_preds(out_root() / name).items():
            pr[s] = v
        PR[label] = pr
    return runs, PR


def zp(PR, key, s):
    return rpe.model_inputs(PR, key, s)


def site_data(PR, split_cal, det10_pool):
    # # per site: test / pool row selections, labels, evaluated columns, groups, pi_s source, pi_s column mapping
    from kadwrap.padchest import kad_padchest_queries
    from train_kad import QUERIES_41
    mimic_q = list(QUERIES_41)
    ref = PR["A s0"]
    S = {}
    for site, test, val in (("nih", "nih_test", "nih_val5000"), ("chexpert", "chexpert_test", "chexpert_val")):
        pairs = pse.match_columns(ref[test]["queries"], mimic_q)
        cols = [c for c, j in pairs if j is not None and len(np.unique(ref[test]["labels"][:, c][
            pse.binary_mask(ref[test]["labels"][:, c])])) == 2]
        S[site] = {"test": (test, None), "pool": (val, None), "lab": ref[test]["labels"], "labv": ref[val]["labels"],
                   "src": "mimic_test", "src_col": {c: j for c, j in pairs if j is not None}, "cols": cols,
                   "groups": {"all": cols}, "queries": ref[test]["queries"]}
    q193 = kad_padchest_queries()
    lab_all = ref["padchest"]["labels"]
    te, po = np.where(~split_cal)[0], np.where(split_cal)[0]
    lab = lab_all[te]
    cols = [c for c in range(len(q193)) if 0 < lab[:, c].sum() < len(lab)]
    seen = set(t18.seen_mapping(q193, mimic_q))
    S["padchest"] = {"test": ("padchest", te), "pool": ("padchest", po), "lab": lab, "labv": lab_all[po],
                     "src": "mimic_test_padchest193", "src_col": {c: c for c in range(len(q193))}, "cols": cols,
                     "groups": {"all": cols, "seen": [c for c in cols if c in seen],
                                "unseen": [c for c in cols if c not in seen]}, "queries": q193,
                     "excluded_classes": len(q193) - len(cols)}
    classes, qd = det10_config()
    lab = ref["chestxdet10_test"]["labels"]
    nih_lab = ref["nih_val5000_det10"]["labels"]
    nih_names = list(ec.NIH_Q)               # # NIH val5000 label columns (asserted equal in predict)
    assert nih_lab.shape[1] == len(nih_names)
    pool_rows = np.where(det10_pool)[0]
    labv = np.full((len(pool_rows), len(classes)), np.nan)
    for c, cl in enumerate(classes):
        if DET10_TO_NIH[cl] is not None:
            labv[:, c] = nih_lab[pool_rows, nih_names.index(DET10_TO_NIH[cl])]
    cols = [c for c, cl in enumerate(classes) if DET10_TO_NIH[cl] is not None and 0 < lab[:, c].sum() < len(lab)]
    S["det10"] = {"test": ("chestxdet10_test", None), "pool": ("nih_val5000_det10", pool_rows), "lab": lab,
                  "labv": labv, "src": "mimic_test_det10", "src_col": {c: c for c in range(len(classes))},
                  "cols": cols, "groups": {"all": cols}, "queries": qd,
                  "not_calibratable": [cl for cl in classes if DET10_TO_NIH[cl] is None]}
    return S


def model_site(PR, S, site, key):
    s = S[site]
    z, p = zp(PR, key, s["test"][0])
    zv, _ = zp(PR, key, s["pool"][0])
    if s["test"][1] is not None:
        z, p = z[s["test"][1]], p[s["test"][1]]
    if s["pool"][1] is not None:
        zv = zv[s["pool"][1]]
    _, psrc = zp(PR, key, s["src"])
    mean_src = psrc.mean(axis=0)
    K = z.shape[1]
    pi_s = np.full(K, np.nan)
    for c, j in s["src_col"].items():
        pi_s[c] = float(mean_src[j])
    pi0 = p.mean(axis=0)
    true = {c: pse.prevalence(s["lab"], c)[0] for c in s["cols"]}
    return {"site": site, "model": key, "z": z, "p": p, "lab": s["lab"], "zv": zv, "labv": s["labv"], "pi_s": pi_s,
            "pi0": pi0, "true": true, "cols": s["cols"], "groups": s["groups"], "n_draws": N_DRAWS}


def _mac(arr, groups, keys):
    return {g: {k: float(arr[gi, j]) for j, k in enumerate(keys)} for gi, g in enumerate(groups)}


def _macdist(arrs, groups):
    a = np.asarray(arrs)          # # (draws, G, 3)
    return {g: {k: dist(a[:, gi, j]) for j, k in enumerate(VKEYS)} for gi, g in enumerate(groups)}


def cmd_analyze(a, log):
    import multiprocessing as mp
    t_start = time.perf_counter()
    procs = max(1, int(a.procs))
    runs, PR = load_all()
    split = np.load(out_root() / "padchest_split.npz")["calibration_pool"]
    det10_pool = np.load(out_root() / "det10_nih_match.npz")["val5000_pool"]
    for key in SINGLE:
        for s in PR["A s0"]:
            assert np.array_equal(PR[key][s]["labels"], PR["A s0"][s]["labels"]), "labels differ between runs"
            assert PR[key][s]["queries"] == PR["A s0"][s]["queries"], "queries differ between runs"
    S = site_data(PR, split, det10_pool)
    res = {"n_draws": N_DRAWS, "ks": list(KS), "platt_ks": list(PLATT_KS), "m_grid": list(M_GRID), "sel_k": SEL_K,
           "boot": {"n_boot": a.n_boot, "seed": a.seed, "ks": list(BOOT_KS), "draw": BOOT_DRAW,
                    "variants": list(BOOT_VARIANTS)}, "pi_clip": PI_CLIP, "models": list(MODELS), "sites": {}}
    for site in SITES:
        s = S[site]
        res["sites"][site] = {"label": SITE_LABEL[site], "n_test": int(s["lab"].shape[0]),
                              "n_pool": int(s["labv"].shape[0]), "classes_evaluated": len(s["cols"]),
                              "groups": {g: len(c) for g, c in s["groups"].items()},
                              "ks_available": [k for k in KS if k <= s["labv"].shape[0]]}
        for extra in ("excluded_classes", "not_calibratable"):
            if extra in s:
                res["sites"][site][extra] = s[extra]
        pv = [abs(float(np.nanmean(s["labv"][:, c][pse.binary_mask(s["labv"][:, c])])) - pse.prevalence(s["lab"], c)[0])
              for c in s["cols"]]
        res["sites"][site]["pool_vs_test_prevalence_abs_diff_macro"] = float(np.mean(pv))
        log.summary(f"site {site}: test {s['lab'].shape[0]} images, pool {s['labv'].shape[0]}, classes "
                    f"{len(s['cols'])} " + str({g: len(c) for g, c in s["groups"].items()})
                    + f"; |pool - test prevalence| macro {np.mean(pv):.4f}")

    # # ---------- V0 links to Task 19 and Task 20 (exact) ----------
    t19 = json.load(open(Path(P["kad_runs"]) / "task19_eval" / "task19_analysis.json", encoding="utf-8"))
    t20 = json.load(open(Path(P["kad_runs"]) / "task20_eval" / "task20_analysis.json", encoding="utf-8"))
    lab_all = PR["A s0"]["padchest"]["labels"]
    se_all = SiteEval(lab_all, list(range(lab_all.shape[1])), {"all": list(range(lab_all.shape[1]))})
    dev20, v0_all = 0.0, {}
    for key in MODELS:
        _, p = zp(PR, key, "padchest")
        m = se_all.macros(se_all.per_class(lambda c: p[:, c], BKEYS), BKEYS)
        v0_all[key] = _mac(m, ["all"], BKEYS)["all"]
        ref = t20["table"]["R0 fp16" if key == "R0" else key]["all"]
        dev20 = max(dev20, max(abs(v0_all[key][k] - ref[k]) for k in BKEYS))
    res["padchest_V0_all_39053"] = v0_all
    res["check_V0_padchest_all_vs_task20"] = dev20
    log.summary(f"check: PadChest V0 on all 39,053 vs task20_analysis.json (10 models x AUROC/ECE/Brier/AURC): max abs "
                f"diff {dev20:.2e}")
    classes, _ = det10_config()
    lab_d = S["det10"]["lab"]
    se_d = SiteEval(lab_d, list(range(len(classes))), {"all": list(range(len(classes)))})
    res["det10_V0_all_10"] = {}
    for key in MODELS:
        _, p = zp(PR, key, "chestxdet10_test")
        res["det10_V0_all_10"][key] = _mac(se_d.macros(se_d.per_class(lambda c: p[:, c], BKEYS), BKEYS), ["all"],
                                           BKEYS)["all"]

    # # ---------- phase 1: V9 m grid at k = 25 ----------
    t0 = time.perf_counter()
    jobs = []
    for site in SITES:
        for key in MODELS:
            j = model_site(PR, S, site, key)
            j["mode"] = "grid"
            jobs.append(j)
    jobs.sort(key=lambda j: -j["z"].size)
    with mp.Pool(procs) as pool:
        grid = {(r["site"], r["model"]): r for r in pool.imap_unordered(site_job, jobs)}
    log.summary(f"phase 1 (V9 m grid at k = {SEL_K}, {len(jobs)} site-model jobs): {(time.perf_counter() - t0) / 60:.1f} "
                f"min")
    res["grid"], res["m_selection"] = {}, {}
    msel = {site: {} for site in SITES}
    for v in PI0_VARIANTS:
        crit = {site: np.mean([grid[(site, key)]["grid"][v]["ece_mean"] for key in SINGLE], axis=0).tolist()
                for site in SITES}
        crit_ens = {site: np.mean([grid[(site, key)]["grid"][v]["ece_mean"] for key in ("A ens", "C ens")],
                                  axis=0).tolist() for site in SITES}
        sel = {}
        for site in SITES:
            m, scores = select_m(crit, site)
            m_in, _ = select_m({site: crit[site], "_": crit[site]}, "_")      # # in-sample choice, information only
            m_ens, _ = select_m(crit_ens, site)
            sel[site] = {"m": m, "loso_scores": scores, "in_sample_m_information_only": m_in,
                         "m_if_criterion_were_ensembles_only": m_ens}
            msel[site][v] = m
        res["m_selection"][v] = {"criterion": "mean over the other sites of (mean over the 8 checkpoints of the mean "
                                              f"over {N_DRAWS} draws of the k = {SEL_K} macro ECE)",
                                 "criterion_per_site": crit, "per_site": sel}
        res["grid"][v] = {site: {key: grid[(site, key)]["grid"][v] for key in MODELS} for site in SITES}
        log.summary(f"m chosen leave-one-site-out for {v} (pi_0 = {PI0_VARIANTS[v]}): "
                    + ", ".join(f"{site} {sel[site]['m']} (in-sample {sel[site]['in_sample_m_information_only']})"
                                for site in SITES))

    # # ---------- phase 2: full evaluation ----------
    t0 = time.perf_counter()
    jobs = []
    for site in SITES:
        for key in MODELS:
            j = model_site(PR, S, site, key)
            j["mode"] = "full"
            j["m_sel"] = msel[site]
            jobs.append(j)
    jobs.sort(key=lambda j: -j["z"].size)
    with mp.Pool(procs) as pool:
        full = {(r["site"], r["model"]): r for r in pool.imap_unordered(site_job, jobs)}
    log.summary(f"phase 2 (V0, V3, V7, V8, V9 for {len(jobs)} site-model jobs): {(time.perf_counter() - t0) / 60:.1f} min")

    # # ---------- tables ----------
    res["metrics"], res["prior_error"], res["zero_positive_draws"], res["v8_fit"] = {}, {}, {}, {}
    inv_max, sat = 0.0, 0
    for site in SITES:
        G = list(S[site]["groups"])
        for key in MODELS:
            r = full[(site, key)]
            out = {"V0": _mac(r["V0"], G, BKEYS), "V3": _mac(r["V3"], G, BKEYS),
                   "V9t@0": _mac(r["V9t@0"]["macros"], G, VKEYS)}
            pe = {"V9t@0": r["V9t@0"]["prior_err"]}
            for k in KS:
                for v in ("V7", "V9t", "V9s", "V8"):
                    if f"{v}@{k}" in r:
                        out[f"{v}@{k}"] = _macdist(r[f"{v}@{k}"]["macros"], G)
                        if v != "V8":
                            pe[f"{v}@{k}"] = dist(r[f"{v}@{k}"]["prior_err"])
                if f"V8@{k}" in r:
                    res["v8_fit"].setdefault(site, {}).setdefault(key, {})[str(k)] = {
                        x: r[f"V8@{k}"][x] for x in ("a_min", "at_bound", "unconverged", "fits")}
            res["metrics"].setdefault(site, {})[key] = out
            res["prior_error"].setdefault(site, {})[key] = pe
            inv_max = max(inv_max, r["invariance"]["max_abs_auroc_diff"])
            sat += r["invariance"]["saturated"]
        r0 = full[(site, "A s0")]
        res["zero_positive_draws"][site] = {str(k): {**r0[f"zero_pos@{k}"], "share": r0[f"zero_pos@{k}"]["count"] /
                                                     r0[f"zero_pos@{k}"]["of"]} for k in KS if f"zero_pos@{k}" in r0}
        log.summary(f"{site}: draws x classes with no positive in the calibration draw: " + ", ".join(
            f"k {k} {v['share'] * 100:.1f} %" for k, v in res["zero_positive_draws"][site].items()))
    res["auroc_invariance"] = {"max_abs_auroc_diff_vs_V0": inv_max, "saturated_probabilities": sat,
                               "checked": "V3, V9t@0, and draw 0 of every V7 / V9t / V9s / V8 k, every site and model"}
    log.summary(f"AUROC invariance (V3, V9t@0, draw 0 of every variant and k): max |AUROC - V0 AUROC| {inv_max:.2e}; "
                f"saturated probabilities {sat}")

    # # ---------- exact checks against Task 19 (NIH, CheXpert) ----------
    dev19 = 0.0
    smap = {"nih": "nih_test", "chexpert": "chexpert_test"}
    for site in ("nih", "chexpert"):
        for key in MODELS:
            mine, old = res["metrics"][site][key], t19["metrics"][key][smap[site]]
            dev19 = max(dev19, max(abs(mine["V0"]["all"][k] - old["V0"][k]) for k in BKEYS))
            for v, ks in (("V7", (25, 50, 100, 200)), ("V8", (100, 200))):
                for k in ks:
                    if f"{v}@{k}" not in mine:
                        continue
                    for m in VKEYS:
                        for f in ("mean", "p2.5", "p97.5"):
                            dev19 = max(dev19, abs(mine[f"{v}@{k}"]["all"][m][f] - old[f"{v}@{k}"][m][f]))
    res["check_vs_task19"] = {"max_abs_diff": dev19, "compared": "V0 (AUROC/ECE/Brier/AURC), V7@25/50/100/200 and "
                              "V8@100/200 (ECE/Brier/AURC mean and percentiles over draws), 10 models, NIH and CheXpert"}
    log.summary(f"check: V0, V7@25-200, V8@100-200 vs task19_analysis.json (NIH, CheXpert, 10 models): max abs diff "
                f"{dev19:.2e}")
    if dev19 > 0.0 or dev20 > 0.0:
        raise AssertionError("V0 / V7 / V8 do not reproduce Task 19 / Task 20 exactly")

    # # ---------- shares of the oracle gain, C - A over draws ----------
    res["gain_share"], res["c_minus_a"] = {}, {}
    for site in SITES:
        for key in MODELS:
            mt = res["metrics"][site][key]
            v0, v3 = mt["V0"]["all"]["ece"], mt["V3"]["all"]["ece"]
            sh = {"oracle_gain": v0 - v3}
            for v in ("V7", "V9t", "V9s", "V8"):
                for k in KS:
                    if f"{v}@{k}" in mt:
                        sh[f"{v}@{k}"] = gain_share(v0, v3, mt[f"{v}@{k}"]["all"]["ece"]["mean"])
            sh["V9t@0"] = gain_share(v0, v3, mt["V9t@0"]["all"]["ece"])
            res["gain_share"].setdefault(site, {})[key] = sh
        G = list(S[site]["groups"])
        for pname, ka, kc in PAIRS:
            ra, rc = full[(site, ka)], full[(site, kc)]
            out = {"V0": {g: {k: float(rc["V0"][gi, j] - ra["V0"][gi, j]) for j, k in enumerate(BKEYS)}
                          for gi, g in enumerate(G)},
                   "V3": {g: {k: float(rc["V3"][gi, j] - ra["V3"][gi, j]) for j, k in enumerate(BKEYS)}
                          for gi, g in enumerate(G)}}
            for v in ("V7", "V9t", "V9s", "V8"):
                for k in KS:
                    if f"{v}@{k}" not in ra:
                        continue
                    dd = rc[f"{v}@{k}"]["macros"] - ra[f"{v}@{k}"]["macros"]
                    out[f"{v}@{k}"] = {g: {m: {**dist(dd[:, gi, j]), "share_C_better": float((dd[:, gi, j] < 0).mean())}
                                           for j, m in enumerate(VKEYS)} for gi, g in enumerate(G)}
            res["c_minus_a"].setdefault(site, {})[pname] = out
    for site in SITES:
        mt = res["metrics"][site]
        log.summary(f"{site} ECE A/C ens: V0 {mt['A ens']['V0']['all']['ece']:.4f}/{mt['C ens']['V0']['all']['ece']:.4f}"
                    f" | V3 {mt['A ens']['V3']['all']['ece']:.4f}/{mt['C ens']['V3']['all']['ece']:.4f} | " + " | ".join(
                        f"{v}@{k} {mt['A ens'][f'{v}@{k}']['all']['ece']['mean']:.4f}/"
                        f"{mt['C ens'][f'{v}@{k}']['all']['ece']['mean']:.4f}"
                        for v in ("V7", "V9t", "V9s") for k in (10, 25, 100) if f"{v}@{k}" in mt["A ens"]))

    # # ---------- verdict helpers (rules fixed before the run) ----------
    vh = {"v7_smallest_k_80pct": {}, "v9_vs_v7": {}, "best_practical_k25": None, "worse_than_V0": []}
    for site in SITES:
        for key in ("A ens", "C ens"):
            sh = res["gain_share"][site][key]
            ks = [k for k in KS if sh.get(f"V7@{k}") is not None and sh[f"V7@{k}"] >= 0.8]
            vh["v7_smallest_k_80pct"].setdefault(site, {})[key] = {
                "oracle_gain": sh["oracle_gain"], "k": ks[0] if ks else None,
                "shares": {str(k): sh.get(f"V7@{k}") for k in KS if f"V7@{k}" in sh}}
        for k in (10, 25):
            for v in ("V9t", "V9s"):
                d = {key: res["metrics"][site][key][f"{v}@{k}"]["all"]["ece"]["mean"]
                     - res["metrics"][site][key][f"V7@{k}"]["all"]["ece"]["mean"] for key in ("A ens", "C ens")}
                db = {key: res["metrics"][site][key][f"{v}@{k}"]["all"]["brier"]["mean"]
                      - res["metrics"][site][key][f"V7@{k}"]["all"]["brier"]["mean"] for key in ("A ens", "C ens")}
                vh["v9_vs_v7"].setdefault(site, {})[f"{v}@{k}"] = {"ece_minus_v7": d, "brier_minus_v7": db,
                                                                    "beats_v7_ece_both_ens": all(x < 0 for x in d.values())}
    cands = ("V7@25", "V9t@25", "V9s@25")
    score = {c: float(np.mean([res["metrics"][s][key][c]["all"]["ece"]["mean"] for s in SITES
                               for key in ("A ens", "C ens")])) for c in cands}
    vh["best_practical_k25"] = {"rule": "lowest mean ECE over the 4 sites x {A ens, C ens} among V7@25, V9t@25, V9s@25",
                                "scores": score, "best": min(score, key=score.get)}
    for site in SITES:
        for key in ("A ens", "C ens"):
            mt = res["metrics"][site][key]
            for v in ("V7", "V9t", "V9s"):
                for k in KS:
                    if f"{v}@{k}" not in mt:
                        continue
                    d = mt[f"{v}@{k}"]["all"]["ece"]["mean"] - mt["V0"]["all"]["ece"]
                    db = mt[f"{v}@{k}"]["all"]["brier"]["mean"] - mt["V0"]["all"]["brier"]
                    if d > 0 or db > 0:
                        vh["worse_than_V0"].append({"site": site, "model": key, "variant": f"{v}@{k}",
                                                    "ece_minus_V0": d, "brier_minus_V0": db})
    res["verdict_helpers"] = vh
    log.summary(f"best practical variant at k = 25: {vh['best_practical_k25']['best']} (mean ECE "
                + ", ".join(f"{c} {v:.4f}" for c, v in score.items()) + ")")

    # # ---------- paired bootstrap C - A (draw 0 held fixed) ----------
    res["bootstrap"] = {}
    check_b = 0.0
    for site in SITES:
        t0 = time.perf_counter()
        s = S[site]
        cols = s["cols"]
        lab = s["lab"][:, cols]
        assert np.isin(lab, (0.0, 1.0)).all(), "bootstrap needs binary test labels"
        pos = {c: i for i, c in enumerate(cols)}
        groups = [[pos[c] for c in gc] for gc in s["groups"].values()]
        G = list(s["groups"])
        probs, keys, names = [], [], []
        for key in BOOT_MODELS:
            j = model_site(PR, S, site, key)
            probs.append(j["p"][:, cols])
            keys.append(("auroc",))
            names.append(("V0", key))
            for v in BOOT_VARIANTS:
                for k in BOOT_KS:
                    dl = full[(site, key)]["boot_pi"].get(f"{v}@{k}")
                    if dl is None:
                        continue
                    probs.append(np.stack([ec.sigmoid(j["z"][:, c] + dl[c]) for c in cols], axis=1))
                    keys.append(VKEYS)
                    names.append((f"{v}@{k}", key))
        tmp = out_root() / f"_boot_tmp_{site}"
        boot, point = grouped_bootstrap(lab, probs, keys, groups, a.n_boot, a.seed, procs, tmp)
        shutil.rmtree(tmp, ignore_errors=True)
        ix = {n: i for i, n in enumerate(names)}
        for pname, ka, kc in PAIRS:
            for v in BOOT_VARIANTS:
                for k in BOOT_KS:
                    if (f"{v}@{k}", ka) not in ix:
                        continue
                    for gi, g in enumerate(G):
                        r = {"auroc": diff_summary(boot[:, ix[("V0", kc)], gi, 0] - boot[:, ix[("V0", ka)], gi, 0],
                                                   point[ix[("V0", kc)], gi, 0] - point[ix[("V0", ka)], gi, 0])}
                        ea, ec_ = ix[(f"{v}@{k}", ka)], ix[(f"{v}@{k}", kc)]
                        for j, m in enumerate(BKEYS):
                            if m == "auroc":
                                continue
                            r[m] = diff_summary(boot[:, ec_, gi, j] - boot[:, ea, gi, j], point[ec_, gi, j] - point[ea, gi, j])
                        res["bootstrap"][f"{site}/{pname}/{v}@{k}/{g}"] = r
                        if site in smap and v == "V7" and k == 100:
                            old = t19["bootstrap"][f"C-A {pname} V7@100 draw 0/{smap[site]}"]
                            for m in BKEYS:
                                for f in ("point", "mean", "share_below_0"):
                                    check_b = max(check_b, abs(old[m][f] - r[m][f]))
                                check_b = max(check_b, abs(old[m]["ci95"][0] - r[m]["ci95"][0]),
                                              abs(old[m]["ci95"][1] - r[m]["ci95"][1]))
        e = res["bootstrap"][f"{site}/ensemble/V7@25/all"]
        log.summary(f"bootstrap {site} ({len(probs)} entries, {(time.perf_counter() - t0) / 60:.1f} min): ensemble V7@25 "
                    + " | ".join(f"{m} {e[m]['mean']:+.4f} [{e[m]['ci95'][0]:+.4f}, {e[m]['ci95'][1]:+.4f}]" for m in BKEYS))
    res["check_bootstrap_vs_task19_V7_100"] = check_b
    log.summary(f"check: bootstrap C - A V7@100 (NIH, CheXpert; s0/s1/s2/ensemble) vs task19_analysis.json: max abs "
                f"diff {check_b:.2e}")
    if check_b > 1e-12:
        raise AssertionError("bootstrap does not reproduce Task 19")
    res["seconds"] = time.perf_counter() - t_start
    write_json(out_root() / "task21_analysis.json", res)
    log.summary(f"written task21_analysis.json; {(time.perf_counter() - t_start) / 60:.1f} min")
    return 0


# ============================== main ==============================

def main(argv=None):
    ap = argparse.ArgumentParser(description="Task 21 few-label site calibration on all sites (aggregates only).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    defaults = {"overlap": P["chestx_det10_logs"], "split": P["padchest_logs"], "predict": P["physionet_logs"],
                "analyze": P["physionet_logs"]}
    for name, ld in defaults.items():
        s = sub.add_parser(name)
        s.add_argument("--log-dir", default=ld)
        if name == "overlap":
            s.add_argument("--procs", type=int, default=12)
        if name == "predict":
            s.add_argument("--runs", nargs="+", default=list(t18.run_table()))
            s.add_argument("--batch-size", type=int, default=64)
            s.add_argument("--num-workers", type=int, default=6)
            s.add_argument("--overwrite", action="store_true")
        if name == "analyze":
            s.add_argument("--n-boot", type=int, default=1000)
            s.add_argument("--seed", type=int, default=0)
            s.add_argument("--procs", type=int, default=16)
    a = ap.parse_args(argv)
    if is_inside(str(out_root()), REPO_ROOT) or is_inside(str(out_root()), P["physionet"]):
        summary("REFUSED: the output folder must be outside the repository and the PhysioNet folder")
        return 1
    log = Log(a.log_dir, a.cmd)
    log.summary("full log opened in the log folder")
    old = sys.stdout, sys.stderr
    sys.stdout = sys.stderr = log.fh
    try:
        return {"overlap": cmd_overlap, "split": cmd_split, "predict": cmd_predict, "analyze": cmd_analyze}[a.cmd](a, log)
    except BaseException as err:  # noqa: BLE001
        log.info(traceback.format_exc())
        log.summary(f"FAILED {type(err).__name__} (traceback in the log file only)")
        return 1
    finally:
        sys.stdout, sys.stderr = old
        log.fh.close()


if __name__ == "__main__":
    sys.exit(main())
