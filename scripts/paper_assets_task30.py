# Task 30: final paper tables and figures with the verified KAD paper values in T1 (copy of paper_assets_task29.py;
# only KAD_PAPER, the T1 footnotes, the output folder and two CI checks differ).
#
# Imports paper_assets_task28 unchanged; its output root is redirected to <runs>\paper_assets\task30 at run time, so
# the Task 28 folder is never written. task30 holds the complete final asset set (every table and figure is
# regenerated here).
#
# Subcommands
#   compute  (.venv)  new bootstrap CIs (1,000 image resamples, seed 0, Task 16 / 21 resampling and class rule):
#                     KAD_224 on ChestX-Det10 (10 classes) and Open-I (18 classes, 7,470 images); CARZero on all five
#                     sites from its reproduction scores (CARZero's lists, classes and labels, as in its inference.py);
#                     paired C ens - A ens on ChestX-Det10. Fix 4: AUROC invariance on logits for the PadChest A ens.
#                     Reads MIMIC-derived predictions: full log in <physionet>\_logs, console = SUMMARY lines only.
#                     Writes new_cis.json and fix4_invariance.json (aggregates only).
#   index             provenance.csv and figure_data.json
#   tables            tables\T1..T7 (.csv, .tex)
#   figures           figures\F1..F5 (.pdf, .png 300 dpi) and figure_layout_check.json; needs matplotlib (run with
#                     an existing interpreter that has it; reads only figure_data.json)
#   check             provenance (tolerance 1e-9), the 11 Task 28 anchors plus the NIH CI anchors, text and layout
#                     checks; exit code 3 on any failure
#
# Usage: .venv\Scripts\python.exe -I scripts\paper_assets_task30.py compute [--procs 8]
#        .venv\Scripts\python.exe -I scripts\paper_assets_task30.py index | tables | check
#        <python with matplotlib> -I scripts\paper_assets_task30.py figures
import argparse
import csv
import datetime
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_assets_task28 as pa  # noqa: E402

REPO = pa.REPO
P = pa.P
KR = pa.KR
OUT = Path(P["runs"]) / "paper_assets" / "task30"
pa.OUT = OUT                       # # every pa writer (check_out, write_json, Reg.write_csv) now targets task30 only
CZ_REPRO = pa.CR / "reproduce"
CZ_LISTS = Path(P["external"]) / "carzero_dataset"

SRC = {**pa.SRC, "t29ci": OUT / "new_cis.json", "t29inv": OUT / "fix4_invariance.json"}
SITES, SITE_NAME, KS = pa.SITES, pa.SITE_NAME, pa.KS
GAIN_MIN = 0.01                    # # Fix 3: no share / k80 when the oracle gain is below this
N_BOOT, BOOT_SEED = 1000, 0
EM_DASH = pa.EM_DASH
BAD_TEXT = ("<=", ">=", EM_DASH)
INV_VARIANTS = ("V1", "V3", "V5", "V6", "V9t@0")

# # KAD paper (Zhang et al., Nat Commun 14:4542, 2023): only values read in the paper are entered as "stated".
# # status: stated (value, ci, location) | any other status is written as the cell text (location kept here)
# # values verified in the peer-reviewed Nature Communications text (Task 30 brief)
KAD_PAPER = {
    "nih": {"status": "stated", "value": 0.786, "ci": [0.770, 0.808],
            "location": "Results, ChestX-ray14 zero-shot (Fig. 3; Supplementary Tables 1 and 2)"},
    "chexpert": {"status": "stated", "value": 0.906, "ci": None,
                 "location": "Ablation study, cross-modal contrastive learning without entity extraction (Table 1): "
                             "0.897 without, 0.906 with entity extraction; resolution not stated"},
    "padchest": {"status": "not stated",
                 "location": "Results, PadChest (Fig. 2a): five seen-class AUCs only, no macro value"},
    "det10": {"status": "not stated in the text",
              "location": "Fig. 5a and Supplementary Table 4 (graphical; not read)"},
    "openi": {"status": "not evaluated", "location": "Open-I is not used in the KAD paper"},
}
ARXIV_NOTE = ("The KAD arXiv version (2302.14042) and CARZero Table 1 give 0.789 (ChestX-ray14) and 0.905 (CheXpert); "
              "the peer-reviewed Nature Communications text gives 0.786 and 0.906.")
KAD_PAPER_REF = "KAD paper, Zhang et al., Nat Commun 14:4542 (2023)"

ANCHORS = pa.ANCHORS + (
    ("KAD_224 NIH AUROC CI low", "t7", ["mean_auroc_ci95", 0], 0.7784),
    ("KAD_224 NIH AUROC CI high", "t7", ["mean_auroc_ci95", 1], 0.7865),
)


def check_out(path):
    if not pa._PM.is_inside(path, OUT) or pa._PM.is_inside(path, REPO):
        raise ValueError("refusing to write outside <runs>\\paper_assets\\task30")


def write_json(path, obj):
    check_out(path)
    os.makedirs(path.parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, default=float)


# ============================== pure helpers (tested on synthetic data) ==============================

def pair_status_diff(y, a, b):
    # # number of (positive, negative) pairs whose order or tie status differs between scores a and b:
    # # sign(a_i - a_j) != sign(b_i - b_j) for i positive, j negative. Exact; O(n log n).
    y = np.asarray(y) > 0.5
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    npos, nneg = int(y.sum()), int((~y).sum())
    if npos == 0 or nneg == 0:
        return 0
    o = np.lexsort((b, a))
    da, db = np.diff(a[o]), np.diff(b[o])
    if np.all(db >= 0) and np.array_equal(da == 0, db == 0):
        return 0                    # # identical weak orderings: no pair can differ
    ra = np.unique(a, return_inverse=True)[1].ravel()
    rb = np.unique(b, return_inverse=True)[1].ravel()
    nb = int(rb.max()) + 1
    # # pairs tied in both
    key = ra.astype(np.int64) * nb + rb
    _, inv = np.unique(key, return_inverse=True)
    inv = inv.ravel()
    cp = np.bincount(inv[y], minlength=inv.max() + 1)
    cn = np.bincount(inv[~y], minlength=inv.max() + 1)
    n00 = int((cp * cn).sum())
    # # pairs ordered the same way in both (both >, both <): sweep over a, Fenwick trees over b ranks
    bit_n = [0] * (nb + 1)
    bit_p = [0] * (nb + 1)

    def add(bit, i):
        i += 1
        while i <= nb:
            bit[i] += 1
            i += i & -i

    def below(bit, i):
        # # count of inserted ranks < i
        s = 0
        while i > 0:
            s += bit[i]
            i -= i & -i
        return s

    order = np.argsort(ra, kind="stable")
    ras, rbs, ys = ra[order].tolist(), rb[order].tolist(), y[order].tolist()
    n11 = nmm = 0
    i, n = 0, len(ras)
    while i < n:
        j = i
        while j < n and ras[j] == ras[i]:
            j += 1
        for t in range(i, j):
            if ys[t]:
                n11 += below(bit_n, rbs[t])      # # earlier negatives (smaller a) with smaller b
            else:
                nmm += below(bit_p, rbs[t])      # # earlier positives (smaller a) with smaller b
        for t in range(i, j):
            add(bit_p if ys[t] else bit_n, rbs[t])
        i = j
    return npos * nneg - n11 - nmm - n00


def pair_status_diff_brute(y, a, b):
    y = np.asarray(y) > 0.5
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    sa = np.sign(a[y][:, None] - a[~y][None, :])
    sb = np.sign(b[y][:, None] - b[~y][None, :])
    return int((sa != sb).sum())


def k80_cells(g, ks, gain_min=GAIN_MIN):
    # # k80 cells of T4: "n.d." when the oracle gain is missing or below gain_min, "none" when never reached
    if g is None or g < gain_min:
        return ["n.d."] * len(ks)
    return ["none" if k is None else str(k) for k in ks]


def share_shown(g, gain_min=GAIN_MIN):
    return g is not None and g >= gain_min


def kad_paper_cell(entry):
    # # -> (cell text, value or None)
    st = entry["status"]
    if st == "stated":
        ci = entry.get("ci")
        return (f"{entry['value']:.3f}" + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "")), entry["value"]
    return st, None


def diff_cell(ours, kad_paper_value, quote):
    # # T1 difference: ours minus the KAD paper where it states a value (a), else ours minus the quotation (b)
    def f(x):
        return "0.000" if round(x, 3) == 0 else pa.fs(x)
    if kad_paper_value is not None:
        return f(ours - kad_paper_value) + " (a)", "a"
    return f(ours - quote) + " (b)", "b"


def within(x, ci):
    # # x inside the closed interval ci = [lo, hi]
    return ci is not None and ci[0] <= x <= ci[1]


def clean_text(s):
    return not any(b in str(s) for b in BAD_TEXT)


def tex_lt(s):
    return s.replace("<", "$<$").replace(">", "$>$")


def ci_from_boot(v):
    v = np.asarray(v, dtype=np.float64)
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


# ============================== CARZero labels (CARZero inference.py, reimplemented read-only) ==============================

def cz_labels_openi(path):
    import pandas as pd
    pathologies = ["Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia",
                   "Pneumothorax", "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia", "Fracture",
                   "Opacity", "Lesion", "Calcified Granuloma", "Granuloma", "No_Finding"]
    mapping = {"Pleural_Thickening": ["pleural thickening"], "Infiltration": ["Infiltrate"],
               "Atelectasis": ["Atelectases"]}
    df = pd.read_csv(path)
    df = df.replace(np.nan, "-1")
    gt = []
    for pathology in pathologies:
        mask = df["labels_automatic"].str.contains(pathology.lower())
        for syn in mapping.get(pathology, []):
            mask |= df["labels_automatic"].str.contains(syn.lower())
        gt.append(mask.values)
    gt = np.asarray(gt).T.astype(np.float32)
    gt[np.where(np.sum(gt, axis=1) == 0), -1] = 1
    return gt[:, :-1]


def cz_labels_padchest(path):
    from sklearn.preprocessing import MultiLabelBinarizer
    with open(path, "r") as fh:
        data = json.load(fh)
    label = []
    for k in data.keys():
        label += data[k]
    first = {}
    for i, x in enumerate(label):
        first.setdefault(x, i)
    sorted_strings = sorted(set(label), key=lambda x: (x, first[x]))      # # = sorted(.., (x, label.index(x)))
    index = sorted_strings.index("normal")
    enc = MultiLabelBinarizer(classes=sorted_strings).fit_transform([data[k] for k in data.keys()])
    return np.delete(enc, index, axis=1)


def cz_labels_nih(path):
    import pandas as pd
    head = ["path", "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Lung Mass", "Lung Nodule", "Pneumonia",
            "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis", "Pleural Thickening", "Hernia"]
    return pd.read_csv(path, sep=" ", names=head)[head[1:]].values


def cz_labels_chexpert(path):
    import pandas as pd
    return pd.read_csv(path)[["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]].values


def cz_labels_det10(path):
    from sklearn.preprocessing import MultiLabelBinarizer
    with open(path, "r") as fh:
        data = json.load(fh)
    classes = ["Atelectasis", "Calcification", "Consolidation", "Effusion", "Emphysema", "Fibrosis", "Fracture", "Mass",
               "Nodule", "Pneumothorax"]
    return np.asarray(MultiLabelBinarizer(classes=classes).fit_transform([d["syms"] for d in data]))


CZ_LABELS = {"nih": (cz_labels_nih, ("ChestXray14", "test_list.txt")),
             "chexpert": (cz_labels_chexpert, ("Chexpert", "test_labels.csv")),
             "padchest": (cz_labels_padchest, ("PadChest", "manual_image.json")),
             "det10": (cz_labels_det10, ("ChestXDet10", "test.json")),
             "openi": (cz_labels_openi, ("OpenI", "custom.csv"))}


# ============================== bootstrap (sc._bt_chunk / sc.boot_resample, unchanged) ==============================

def _bt_init29(spec):
    sc = pa._imports()[-1]
    sc._B.clear()
    sc._B.update(spec)


def _bt_chunk29(job):
    sc = pa._imports()[-1]
    return sc._bt_chunk(job)


def run_boot(labels, probs, cols, n_boot, seed, procs):
    # # identical to site_calibration_task21.grouped_bootstrap (AUROC only, one group), arrays passed in memory
    import multiprocessing as mp
    sc = pa._imports()[-1]
    labT = np.ascontiguousarray(np.asarray(labels, dtype=np.float64).T)
    pT = [np.ascontiguousarray(np.asarray(p, dtype=np.float64).T) for p in probs]
    spec = {"labT": labT, "pT": pT, "keys": [["auroc"]] * len(probs), "groups": [list(cols)]}
    step = int(math.ceil(n_boot / max(1, procs * 4)))
    jobs = [(lo, min(lo + step, n_boot), n_boot, seed) for lo in range(0, n_boot, step)]
    out = np.empty((n_boot, len(probs), 1, len(sc.BKEYS)))
    if procs <= 1:
        _bt_init29(spec)
        res = [sc._bt_chunk(j) for j in jobs]
        sc._B.clear()
    else:
        with mp.Pool(min(procs, len(jobs)), initializer=_bt_init29, initargs=(spec,)) as pool:
            res = list(pool.imap_unordered(_bt_chunk29, jobs))
    for lo, arr in res:
        out[lo:lo + len(arr)] = arr
    point = sc.boot_resample(np.arange(labT.shape[1]), labT, pT, spec["keys"], spec["groups"])
    # # class-resamples skipped (a class with one label value in a resample), same rng stream
    rng = np.random.default_rng(seed)
    lab = np.asarray(labels, dtype=np.float64)[:, list(cols)]
    skipped = 0
    for _ in range(n_boot):
        idx = rng.integers(0, lab.shape[0], lab.shape[0])
        y = lab[idx]
        skipped += int((y.min(axis=0) == y.max(axis=0)).sum())
    return out[:, :, 0, 0], point[:, 0, 0], skipped


# ============================== compute ==============================

class Log:
    def __init__(self, tag):
        d = Path(P["physionet_logs"])
        os.makedirs(d, exist_ok=True)
        self.path = d / f"task30_{tag}_{datetime.datetime.now():%Y%m%d_%H%M%S}.log"
        self.fh = open(self.path, "a", encoding="utf-8", buffering=1)

    def info(self, msg):
        self.fh.write(f"{datetime.datetime.now():%H:%M:%S} {msg}\n")

    def summary(self, msg):
        self.info("SUMMARY " + msg)
        print(f"SUMMARY {msg}", file=sys.__stdout__, flush=True)


def fix4(PR, S, ec, pse, rpe, sc, t18, log):
    from train_kad import QUERIES_41
    mimic_q = list(QUERIES_41)
    key = "A ens"
    j = sc.model_site(PR, S, "padchest", key)
    z, p, lab, cols, pi_s, pi0, true = (j[k] for k in ("z", "p", "lab", "cols", "pi_s", "pi0", "true"))
    q193 = S["padchest"]["queries"]
    mc = {c: jj for c, jj in dict(t18.seen_mapping(q193, mimic_q)).items() if c in cols}
    zs, _ = rpe.model_inputs(PR, key, S["padchest"]["src"])
    y_src = PR["A s0"]["mimic_test"]["labels"]
    ysrc = np.full((zs.shape[0], zs.shape[1]), np.nan)
    for c, jj in mc.items():
        ysrc[:, c] = y_src[:, jj]
    bc = rpe.bcts_source(zs, ysrc, [c for c in range(zs.shape[1]) if c in mc])
    # # shifted logits exactly as carzero_calib_task27.extras_job builds them
    L = {v: {} for v in INV_VARIANTS}
    for c in cols:
        L["V9t@0"][c] = z[:, c] + pse.prior_shift_logit(pi_s[c], sc.clip_prior(pi0[c]))
        L["V3"][c] = z[:, c] + pse.prior_shift_logit(pi_s[c], true[c])
    for c in mc:
        pt1, _, _ = pse.em_prior(z[:, c], float(pi_s[c]))
        L["V1"][c] = z[:, c] + pse.prior_shift_logit(float(pi_s[c]), pt1)
        b = bc[c]
        zc = b["a"] * z[:, c] + b["b"]
        pt5, _, _ = pse.em_prior(zc, b["pi_s"])
        q = float((ec.sigmoid(zc) >= 0.5).mean())
        pt6, _, _ = rpe.bbse_prior(b["tpr"], b["fpr"], q)
        if pt6 is None:
            pt6 = b["pi_s"]
        L["V5"][c] = zc + pse.prior_shift_logit(b["pi_s"], pt5)
        L["V6"][c] = zc + pse.prior_shift_logit(b["pi_s"], pt6)
    res = {"site": "padchest", "model": key, "classes_evaluated": len(cols), "unsup_classes": len(mc),
           "definitions": {
               "V0 probability": "p = mean over seeds of sigmoid(d_s) (the ensemble probability)",
               "V0 logit": "z = logit(p) (robust_prior_eval.model_inputs), the logit every prior shift is added to",
               "variant logit": "z + delta (V1, V3, V9t@0) or a z + b + delta (V5, V6, BCTS), as in extras_job",
               "pairs": "(positive, negative) pairs whose order or tie status differs between V0 and the variant"},
           "variants": {}}
    t0 = time.perf_counter()
    rt = {"pairs_p_vs_z": 0, "max_abs_auroc_z_minus_p": 0.0, "classes_with_pairs": 0}
    per0p, per0z, ym = {}, {}, {}
    for c in cols:
        y = lab[:, c]
        m = pse.binary_mask(y)
        ym[c] = m
        per0p[c] = ec.auroc(y[m], p[m, c])
        per0z[c] = ec.auroc(y[m], z[m, c])
        n = pair_status_diff(y[m], p[m, c], z[m, c])
        rt["pairs_p_vs_z"] += n
        rt["classes_with_pairs"] += int(n > 0)
        rt["max_abs_auroc_z_minus_p"] = max(rt["max_abs_auroc_z_minus_p"], abs(per0z[c] - per0p[c]))
    res["V0_logit_vs_probability"] = rt
    total_inv_p = 0.0
    for v in INV_VARIANTS:
        o = {"classes": len(L[v]), "max_abs_dauroc_logit": 0.0, "max_abs_dauroc_prob": 0.0,
             "pairs_logit": 0, "pairs_prob": 0, "classes_pairs_logit": 0, "classes_pairs_prob": 0, "pairs_total": 0,
             "per_class": {}}
        for c, lc in L[v].items():
            m = ym[c]
            y = lab[:, c][m]
            l_m = lc[m]
            pv = ec.sigmoid(lc)[m]
            dl = ec.auroc(y, l_m) - per0z[c]
            dp = ec.auroc(y, pv) - per0p[c]
            nl = pair_status_diff(y, z[m, c], l_m)
            npr = pair_status_diff(y, p[m, c], pv)
            npos = int((y > 0.5).sum())
            o["pairs_total"] += npos * (len(y) - npos)
            o["max_abs_dauroc_logit"] = max(o["max_abs_dauroc_logit"], abs(dl))
            o["max_abs_dauroc_prob"] = max(o["max_abs_dauroc_prob"], abs(dp))
            o["pairs_logit"] += nl
            o["pairs_prob"] += npr
            o["classes_pairs_logit"] += int(nl > 0)
            o["classes_pairs_prob"] += int(npr > 0)
            if nl or npr or dl or dp:
                o["per_class"][int(c)] = {"pairs_logit": nl, "pairs_prob": npr, "dauroc_logit": dl, "dauroc_prob": dp}
        res["variants"][v] = o
        total_inv_p = max(total_inv_p, o["max_abs_dauroc_prob"])
        log.summary(f"fix4 {v}: {o['classes']} classes; logits: max |dAUROC| {o['max_abs_dauroc_logit']:.3e}, pairs "
                    f"changed {o['pairs_logit']} in {o['classes_pairs_logit']} classes; probabilities: max |dAUROC| "
                    f"{o['max_abs_dauroc_prob']:.3e}, pairs changed {o['pairs_prob']} in {o['classes_pairs_prob']} "
                    f"classes (of {o['pairs_total']} pairs)")
    res["max_abs_dauroc_prob_all"] = total_inv_p
    res["max_abs_dauroc_logit_all"] = max(o["max_abs_dauroc_logit"] for o in res["variants"].values())
    with open(SRC["t28u"], encoding="utf-8") as fh:
        t28 = json.load(fh)
    res["task28_invariance"] = t28["results"]["padchest"][key]["invariance"]["max_abs_auroc_diff"]
    res["seconds"] = time.perf_counter() - t0
    log.summary(f"fix4: V0 p vs V0 logit z: pairs changed {rt['pairs_p_vs_z']} in {rt['classes_with_pairs']} classes, "
                f"max |AUROC(z) - AUROC(p)| {rt['max_abs_auroc_z_minus_p']:.3e}; probabilities max |dAUROC| "
                f"{total_inv_p:.3e} (Task 28: {res['task28_invariance']:.3e}); logits max |dAUROC| "
                f"{res['max_abs_dauroc_logit_all']:.3e}")
    return res


def cmd_compute(a, log):
    ct, ccz, ec, op, t18, pse, rpe, sc = pa._imports()
    from sklearn.metrics import roc_auc_score
    t_start = time.perf_counter()
    procs = max(1, int(a.procs))
    with open(SRC["t21"], encoding="utf-8") as fh:
        t21 = json.load(fh)
    with open(SRC["t22"], encoding="utf-8") as fh:
        t22 = json.load(fh)
    with open(SRC["czr"], encoding="utf-8") as fh:
        czr = json.load(fh)
    res = {"settings": {"n_boot": N_BOOT, "seed": BOOT_SEED, "resampling": "images with replacement, "
                        "numpy default_rng(seed).integers(0, n, n) per resample (task16_seed_analysis.bootstrap_p, "
                        "site_calibration_task21.grouped_bootstrap)", "ci": "2.5 and 97.5 percentiles",
                        "class rule": "per resample, a class with only one label value is skipped (Task 16 rule); "
                                      "the macro is the mean over the remaining classes", "auroc":
                            "eval_calibration.auroc (Mann-Whitney with average ranks = sklearn roc_auc_score)"},
           "kad_r0": {}, "carzero": {}, "c_minus_a": {}}
    # # ---- KAD: Task 21 predictions (ChestX-Det10) ----
    orig = sc.out_root
    sc.out_root = lambda: KR / "task21_eval"
    try:
        runs, PR = sc.load_all()
    finally:
        sc.out_root = orig
    lab_d = PR["A s0"]["chestxdet10_test"]["labels"]
    for key in sc.SINGLE:
        assert np.array_equal(PR[key]["chestxdet10_test"]["labels"], lab_d)
    allc = list(range(lab_d.shape[1]))
    probs = [rpe.model_inputs(PR, k, "chestxdet10_test")[1] for k in ("R0", "A ens", "C ens")]
    boot, point, skipped = run_boot(lab_d, probs, allc, N_BOOT, BOOT_SEED, procs)
    ref = {k: t21["det10_V0_all_10"][k]["auroc"] for k in ("R0", "A ens", "C ens")}
    res["kad_r0"]["det10"] = {"point": float(point[0]), "ci95": ci_from_boot(boot[:, 0]), "mean": float(boot[:, 0].mean()),
                              "images": int(lab_d.shape[0]), "classes": len(allc), "skipped_class_resamples": skipped,
                              "point_minus_task21": float(point[0] - ref["R0"])}
    d = sc.diff_summary(boot[:, 2] - boot[:, 1], point[2] - point[1])
    res["c_minus_a"]["det10"] = {"auroc": d, "images": int(lab_d.shape[0]), "classes": len(allc),
                                 "skipped_class_resamples": skipped,
                                 "point_minus_task21": float(d["point"] - (ref["C ens"] - ref["A ens"]))}
    log.summary(f"KAD R0 ChestX-Det10 (10 classes, {lab_d.shape[0]} images): {point[0]:.4f} "
                f"[{res['kad_r0']['det10']['ci95'][0]:.4f}, {res['kad_r0']['det10']['ci95'][1]:.4f}]; point - Task 21 "
                f"{point[0] - ref['R0']:.1e}; skipped class-resamples {skipped}")
    log.summary(f"C ens - A ens ChestX-Det10: point {d['point']:+.4f}, mean {d['mean']:+.4f}, CI [{d['ci95'][0]:+.4f}, "
                f"{d['ci95'][1]:+.4f}]; point - Task 21 {res['c_minus_a']['det10']['point_minus_task21']:.1e}")
    # # ---- Fix 4 (PadChest A ens, Task 21 inputs) ----
    split = np.load(KR / "task21_eval" / "padchest_split.npz")["calibration_pool"]
    det10_pool = np.load(KR / "task21_eval" / "det10_nih_match.npz")["val5000_pool"]
    S = sc.site_data(PR, split, det10_pool)
    inv = fix4(PR, S, ec, pse, rpe, sc, t18, log)
    del PR, S
    # # ---- KAD: Open-I, all 7,470 images ----
    PRo = op.load_all()
    lab_o = PRo["A s0"]["openi_kad"]["labels"]
    allo = list(range(lab_o.shape[1]))
    p0 = rpe.model_inputs(PRo, "R0", "openi_kad")[1]
    boot, point, skipped = run_boot(lab_o, [p0], allo, N_BOOT, BOOT_SEED, procs)
    refo = t22["zero_shot"]["openi_kad"]["R0"]["auroc"]
    res["kad_r0"]["openi"] = {"point": float(point[0]), "ci95": ci_from_boot(boot[:, 0]), "mean": float(boot[:, 0].mean()),
                              "images": int(lab_o.shape[0]), "classes": len(allo), "skipped_class_resamples": skipped,
                              "point_minus_task22": float(point[0] - refo)}
    log.summary(f"KAD R0 Open-I (18 classes, {lab_o.shape[0]} images): {point[0]:.4f} [{res['kad_r0']['openi']['ci95'][0]:.4f}, "
                f"{res['kad_r0']['openi']['ci95'][1]:.4f}]; point - Task 22 {point[0] - refo:.1e}; skipped {skipped}")
    del PRo
    # # ---- CARZero: reproduction scores with CARZero's own lists, classes and labels ----
    import pandas as pd
    for site in SITES:
        fn, rel = CZ_LABELS[site]
        lab = np.asarray(fn(CZ_LISTS.joinpath(*rel)), dtype=np.float64)
        sco = pd.read_csv(CZ_REPRO / f"{site}.csv").values.astype(np.float64)
        assert sco.shape == lab.shape, f"{site}: scores and labels differ in shape"
        sk = float(roc_auc_score(lab, sco, average="macro"))
        ref = czr["sites"][site]["total_auc"]
        cc = list(range(lab.shape[1]))
        boot, point, skipped = run_boot(lab, [sco], cc, N_BOOT, BOOT_SEED, procs)
        res["carzero"][site] = {"point": float(point[0]), "ci95": ci_from_boot(boot[:, 0]), "mean": float(boot[:, 0].mean()),
                                "images": int(lab.shape[0]), "classes": len(cc), "skipped_class_resamples": skipped,
                                "sklearn_macro": sk, "sklearn_minus_reproduce": sk - ref,
                                "point_minus_reproduce": float(point[0] - ref)}
        r = res["carzero"][site]
        log.summary(f"CARZero {site} ({len(cc)} classes, {lab.shape[0]} images): {point[0]:.4f} [{r['ci95'][0]:.4f}, "
                    f"{r['ci95'][1]:.4f}]; sklearn - reproduce.json {r['sklearn_minus_reproduce']:.1e}, bootstrap point - "
                    f"reproduce.json {r['point_minus_reproduce']:.1e}; skipped {skipped}")
    res["seconds"] = time.perf_counter() - t_start
    write_json(OUT / "new_cis.json", res)
    write_json(OUT / "fix4_invariance.json", inv)
    bad = [k for k, v in (("det10 KAD", res["kad_r0"]["det10"]["point_minus_task21"]),
                          ("openi KAD", res["kad_r0"]["openi"]["point_minus_task22"]),
                          ("det10 C-A", res["c_minus_a"]["det10"]["point_minus_task21"]),
                          *[(f"CARZero {s}", res["carzero"][s]["point_minus_reproduce"]) for s in SITES]) if abs(v) > 1e-9]
    log.summary(f"written new_cis.json and fix4_invariance.json; point checks failing: {bad or 'none'}; "
                f"{res['seconds'] / 60:.1f} min")
    return 0 if not bad else 2


# ============================== tables and figure data ==============================

def build29(R):
    T, F = pa.build(R)
    # # T1 and T4 are rebuilt below: drop their Task 28 provenance rows
    R.rows = [r for r in R.rows if r[0] not in ("T1", "T4")]
    meta = {}
    # ---------------- T1 ----------------
    rows, notes_used = [], set()
    kad = {"nih": ("t7", ["mean_auroc"], ["mean_auroc_ci95"], "Task 7, seed 42"),
           "chexpert": ("t9", ["mean_auroc"], ["mean_auroc_ci95"], "Task 9, seed 42"),
           "padchest": ("t20", ["r0", "fp32", "groups", "all", "macro_auroc"], ["r0", "fp32", "groups", "all", "ci95"],
                        "Task 20, seed 0"),
           "det10": ("t21", ["det10_V0_all_10", "R0", "auroc"], ["kad_r0", "det10", "ci95"], "new, seed 0"),
           "openi": ("t22", ["zero_shot", "openi_kad", "R0", "auroc"], ["kad_r0", "openi", "ci95"], "new, seed 0")}
    note_kad = {"nih": "official test split, 25,596 images, 14 classes",
                "chexpert": "CheXpert test (CheXlocalize release), 668 images, 5 classes",
                "padchest": "39,053 manually labelled images, 193 classes incl. normal",
                "det10": "542 test images, 10 classes; pipeline check (Task 5), not a protocol of the KAD paper",
                "openi": "all 7,470 images, 18 classes, KAD-style queries"}
    for s in SITES:
        src, pth, pci, ci_src = kad[s]
        a = R.v("T1", f"KAD_224/{s}/auroc", src, *pth)
        cs = "t29ci" if s in ("det10", "openi") else src
        lo = R.v("T1", f"KAD_224/{s}/ci_lo", cs, *pci, 0)
        hi = R.v("T1", f"KAD_224/{s}/ci_hi", cs, *pci, 1)
        if s == "nih":
            rr = R.v("T1", "KAD_224/nih/task13_rerun", "t13n", "mean_auroc")
        elif s == "chexpert":
            rr = R.v("T1", "KAD_224/chexpert/task13_rerun", "t13c", "mean_auroc")
        elif s == "det10":
            rr = R.v("T1", "KAD_224/det10/task21_predict_check", "t21pc", "R0", "det10_macro_auroc")
        else:
            rr = None
        q = R.lit("T1", f"KAD_224/{s}/CARZero Table 1 quotation", pa.PAPER["KAD_224"][s])
        cell, kv = kad_paper_cell(KAD_PAPER[s])
        if kv is not None:
            ref = KAD_PAPER_REF + ", " + KAD_PAPER[s].get("location", "")
            R.lit("T1", f"KAD_224/{s}/KAD paper", kv, ref)
            if KAD_PAPER[s].get("ci"):
                R.lit("T1", f"KAD_224/{s}/KAD paper CI lo", KAD_PAPER[s]["ci"][0], ref)
                R.lit("T1", f"KAD_224/{s}/KAD paper CI hi", KAD_PAPER[s]["ci"][1], ref)
        dc, basis = diff_cell(a, kv, q)
        notes_used.add(basis)
        ci = pa.fci(lo, hi) + (" (c)" if s == "openi" else "")
        if s == "openi":
            R.lit("T1", "KAD_224/openi/report-clustered CI lo (footnote c)", 0.7816, "Task 22 report text")
            R.lit("T1", "KAD_224/openi/report-clustered CI hi (footnote c)", 0.8190, "Task 22 report text")
        if KAD_PAPER[s]["status"] == "not verified":
            cell += " (d)"
            notes_used.add("d")
        rows.append(["KAD_224 (released)", SITE_NAME[s], pa.f3(a), ci, pa.f3(rr), pa.f3(q), cell, dc,
                     f"{note_kad[s]}; CI: {ci_src}"])
    note_cz = {"nih": "CARZero's 22,433-image test list, 14 classes",
               "chexpert": "668 test images, 5 classes",
               "padchest": "39,053 images, 192 classes (normal removed); PadChest20 0.8365 vs paper 0.837",
               "det10": "542 test images, 10 classes", "openi": "7,470 images, 18 classes"}
    for s in SITES:
        a = R.v("T1", f"CARZero/{s}/auroc", "czr", "sites", s, "total_auc")
        if s == "padchest":
            R.v("T1", "CARZero/padchest/padchest20", "czr", "sites", s, "padchest20_auc")
        lo = R.v("T1", f"CARZero/{s}/ci_lo", "t29ci", "carzero", s, "ci95", 0)
        hi = R.v("T1", f"CARZero/{s}/ci_hi", "t29ci", "carzero", s, "ci95", 1)
        q = R.lit("T1", f"CARZero/{s}/CARZero Table 1", pa.PAPER["CARZero"][s])
        dc, basis = diff_cell(a, None, q)
        rows.append(["CARZero (released)", SITE_NAME[s], pa.f3(a), pa.fci(lo, hi), "n/a", pa.f3(q), "n/a", dc,
                     note_cz[s] + "; CARZero's own lists, prompts and evaluation code; CI: new, seed 0"])
    foot = {"a": "(a) Ours minus the KAD paper value.",
            "b": "(b) Ours minus the value in CARZero Table 1 (for KAD_224: the KAD paper column has no value for this site).",
            "c": "(c) The report-clustered 95% CI of Task 22 is [0.782, 0.819].",
            "d": "(d) Not verified: the KAD paper could not be opened; see the report."}
    T["T1"] = {"columns": ["Model", "Site", "AUROC (ours)", "95% CI", "Rerun / check",
                           "as quoted by CARZero Table 1", "KAD paper (Nat Commun 2023)", "Difference",
                           "Protocol note"], "rows": rows, "align": "llrrrrrrp{4.6cm}",
               "footnotes": [foot[k] for k in ("a", "b", "c", "d") if k in notes_used or k == "c"] + [ARXIV_NOTE]}
    # ---------------- T2 / F5: ChestX-Det10 C - A CI ----------------
    lo = R.v("T2", "det10/C-A lo", "t29ci", "c_minus_a", "det10", "auroc", "ci95", 0)
    hi = R.v("T2", "det10/C-A hi", "t29ci", "c_minus_a", "det10", "auroc", "ci95", 1)
    R.v("T2", "det10/C-A point (bootstrap file)", "t29ci", "c_minus_a", "det10", "auroc", "point")
    for r in T["T2"]["rows"]:
        if r[0] == "ChestX-Det10":
            r[-1] = pa.fci(lo, hi, 4, True)
    for e in F["F5"]:
        if e["label"] == "ChestX-Det10":
            e["lo"], e["hi"] = lo, hi
    # ---------------- T4 + F2 (Fix 3) ----------------
    rows, f2, changes = [], {}, []
    for s in SITES:
        for key in ("A ens", "C ens", "CARZero"):
            cell = f"{s}/{key}"
            if key == "CARZero":
                v0 = R.v("T4", f"{cell}/V0", "t27", "metrics", s, "V0", "all", "ece")
                v3 = R.v("T4", f"{cell}/V3", "t27", "metrics", s, "V3", "all", "ece")
                g = R.v("T4", f"{cell}/oracle_gain", "t27", "gain_share", s, "oracle_gain")
                ks = {v: R.v("T4", f"{cell}/smallest_k {v}", "t27", "smallest_k_80", s, v)
                      for v in ("V7", "V9t", "V9s", "V8")}
                shares = {v: {k: R.opt("T4", f"{cell}/share {v}@{k}", "t27", "gain_share", s, f"{v}@{k}")
                              for k in KS} for v in ("V7", "V9t")}
                fam = "CARZero"
            else:
                v0 = pa.t21_or_t22(R, "T4", f"{cell}/V0", s, key, "metrics", "V0", "all", "ece")
                v3 = pa.t21_or_t22(R, "T4", f"{cell}/V3", s, key, "metrics", "V3", "all", "ece")
                g = pa.t21_or_t22(R, "T4", f"{cell}/oracle_gain", s, key, "gain_share", "oracle_gain")
                shares, ks = {}, {}
                for v in ("V7", "V9t", "V9s", "V8"):
                    sh = {}
                    for k in KS:
                        x = pa.t21_or_t22(R, "T4", f"{cell}/share {v}@{k}", s, key, "gain_share", f"{v}@{k}")
                        if x is None and v == "V8" and k in (10, 25) and g is not None and g > 0:
                            e8 = R.opt("T4", f"{cell}/V8@{k} ece mean (Task 26)", "t26m", "metrics", s, key,
                                       f"V8@{k}", "all", "ece", "mean")
                            x = None if e8 is None else pa.gain_share(v0, v3, e8)
                        sh[k] = x
                    shares[v] = sh
                    ks[v] = pa.smallest_k(sh, KS) if g is not None and g > 0 else None
                fam = "KAD"
            old = [("none" if ks[v] is None else str(ks[v])) if (g is not None and g > 0) else "n.d."
                   for v in ("V7", "V9t", "V9s", "V8")]
            kk = k80_cells(g, [ks[v] for v in ("V7", "V9t", "V9s", "V8")])
            name = key if key == "CARZero" else f"KAD {key}"
            for v, o_, n_ in zip(("V7", "V9t", "V9s", "V8"), old, kk):
                if o_ != n_:
                    changes.append({"site": SITE_NAME[s], "model": name, "column": f"k80 {v}", "before": o_,
                                    "after": n_, "oracle_gain": g})
            note = []
            if s == "openi":
                note.append("Open-I: prevalence site for CARZero, score-spread site for KAD")
            if not share_shown(g):
                note.append("oracle gain below 0.01")
            rows.append([SITE_NAME[s], name, pa.f3(v0), pa.f3(v3), pa.fs(g, 4), *kk, pa.SHIFT[(s, fam)],
                         "; ".join(note)])
            if key in ("C ens", "CARZero"):
                f2.setdefault(s, {})["KAD C ens" if key == "C ens" else "CARZero"] = {
                    "defined": share_shown(g), "defined_task28": g is not None and g > 0, "oracle_gain": g,
                    **{v: {str(k): shares[v].get(k) for k in KS} for v in ("V7", "V9t")}}
    T["T4"] = {"columns": ["Site", "Model", "V0 ECE", "V3 ECE", "Oracle gain", "k80 V7", "k80 V9t", "k80 V9s",
                           "k80 V8", "Shift type", "Note"], "rows": rows, "align": "llrrrrrrrlp{4cm}",
               "footnotes": ["n.d.: not defined, because the oracle gain is below 0.01 (the share of a gain this "
                             "small is not stable); none: 80% of the gain is never reached."]}
    F["F2"] = f2
    meta["t4_changes"] = changes
    meta["f2_hidden"] = [{"site": SITE_NAME[s], "model": m, "oracle_gain": o["oracle_gain"],
                          "hidden_in_task28": not o["defined_task28"]}
                         for s, d in f2.items() for m, o in d.items() if not o["defined"]]
    return T, F, meta


CAPTIONS = dict(pa.CAPTIONS)
CAPTIONS["T1"] = ("Reproduction of the released zero-shot models. Macro AUROC of the released KAD_224 checkpoint "
                  "and of CARZero on five external test sets with its image-level bootstrap 95% CI (1,000 "
                  "resamples), against the values quoted in CARZero Table 1 and stated in the KAD paper.")
CAPTIONS["T2"] = ("Uncertainty-aware soft targets. Macro AUROC of the released model (R0) and of our retrained arms "
                  "(A: uncertain labels as negative, B: ignored, C: soft target 0.5, C03: soft target 0.3; A and C "
                  "are 3-seed ensembles, B and C03 single seeds), with the paired image-level bootstrap 95% CI of C "
                  "minus A (1,000 resamples, seed 0).")
CAPTIONS["T4"] = ("Site-shift taxonomy. The oracle gain is ECE(V0) minus ECE(V3); k80 is the smallest label budget "
                  "k at which the mean ECE over 50 draws reaches 80% of the oracle gain.")


def write_tables29(T):
    d = OUT / "tables"
    os.makedirs(d, exist_ok=True)
    for name, t in T.items():
        cap = CAPTIONS[name]
        foot = t.get("footnotes", [])
        for x in [cap, *foot, *t["columns"], *[c for r in t["rows"] for c in r]]:
            if not clean_text(x):
                raise ValueError(f"forbidden text in {name}")
        f = d / f"{name}.csv"
        check_out(f)
        with open(f, "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(t["columns"])
            w.writerows(t["rows"])
            for x in foot:
                w.writerow([x])
        tex = pa.to_latex(t["columns"], t["rows"], cap, f"tab:{name.lower()}", t.get("align"), t.get("long", False),
                          "\\scriptsize" if len(t["columns"]) > 8 or t.get("long") else "\\small")
        tex = tex_lt(tex)
        if foot:
            fl = "\\par\\smallskip{\\footnotesize " + " \\\\ ".join(tex_lt(pa.tex_escape(x)) for x in foot) + "}"
            end = "\\end{longtable}" if t.get("long") else "\\end{table*}"
            tex = tex.replace(end, fl + "\n" + end)
        f = d / f"{name}.tex"
        check_out(f)
        with open(f, "w", encoding="utf-8") as fh:
            fh.write(tex)


def cmd_index(a):
    R = pa.Reg(SRC)
    T, F, meta = build29(R)
    R.write_csv(OUT / "provenance.csv")
    write_json(OUT / "figure_data.json", F)
    write_json(OUT / "fix3_changes.json", meta)
    n_new = sum(1 for r in R.rows if r[3] == str(SRC["t29ci"]))
    print(f"SUMMARY provenance rows {len(R.rows)} (literature {sum(1 for r in R.rows if r[3].startswith('literature'))},"
          f" from new_cis.json {n_new}); missing sources: {sorted(R.missing) or 'none'}")
    print(f"SUMMARY Fix 3: T4 cells changed {len(meta['t4_changes'])}; F2 curves hidden "
          f"{[(x['site'], x['model']) for x in meta['f2_hidden']]}")
    return 0


def cmd_tables(a):
    R = pa.Reg(SRC)
    T, F, meta = build29(R)
    write_tables29(T)
    print("SUMMARY tables written: " + ", ".join(f"{k} ({len(t['rows'])} rows)" for k, t in T.items()))
    return 0


# ============================== figures ==============================

def _densify(d, step=1.0):
    if len(d) < 2:
        return d
    out = [d[:1]]
    for p0, p1 in zip(d[:-1], d[1:]):
        n = max(2, int(np.hypot(*(p1 - p0)) / step) + 1)
        out.append(np.linspace(p0, p1, n)[1:])
    return np.vstack(out)


def text_hits(fig, ax, bb, r):
    # # what a text box (display coords) overlaps inside ax: line segments, markers, bars, bands
    from matplotlib.collections import LineCollection, PolyCollection
    hits = []
    clip = ax.get_window_extent(r)

    def inside(pts, pad=0.0):
        if len(pts) == 0:
            return False
        inb = ((pts[:, 0] >= bb.x0 - pad) & (pts[:, 0] <= bb.x1 + pad) & (pts[:, 1] >= bb.y0 - pad)
               & (pts[:, 1] <= bb.y1 + pad))
        inc = ((pts[:, 0] >= clip.x0) & (pts[:, 0] <= clip.x1) & (pts[:, 1] >= clip.y0) & (pts[:, 1] <= clip.y1))
        return bool((inb & inc).any())

    for ln in ax.lines:
        if not ln.get_visible():
            continue
        xy = np.asarray(ln.get_xydata(), dtype=float)
        if xy.size == 0:
            continue
        dd = ln.get_transform().transform(xy)
        dd = dd[np.all(np.isfinite(dd), axis=1)]
        if ln.get_linestyle() not in ("None", "none", "", " ") and inside(_densify(dd)):
            hits.append("line")
        if ln.get_marker() not in (None, "None", "none", "", " "):
            if inside(dd, ln.get_markersize() * fig.dpi / 72 / 2):
                hits.append("marker")
    for pt in ax.patches:
        e = pt.get_window_extent(r)
        if e.width > 0 and e.height > 0 and e.overlaps(bb):
            hits.append("bar")
    for col in ax.collections:
        if isinstance(col, LineCollection):
            for seg in col.get_segments():
                if inside(_densify(col.get_transform().transform(np.asarray(seg)))):
                    hits.append("line")
        elif isinstance(col, PolyCollection):
            gx, gy = np.meshgrid(np.linspace(bb.x0, bb.x1, 7), np.linspace(bb.y0, bb.y1, 5))
            g = np.c_[gx.ravel(), gy.ravel()]
            for path in col.get_paths():
                if path.transformed(col.get_transform()).contains_points(g).any():
                    hits.append("band")
    return hits


def layout_check(fig, name):
    # # every text inside or around the axes: overlaps with data artists and with other texts
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    issues, texts, strings = [], [], []
    for ax in fig.axes:
        for t in ax.texts:
            if t.get_visible() and t.get_text().strip():
                bb = t.get_window_extent(r)
                texts.append((t.get_text(), bb))
                strings.append(t.get_text())
                for h in sorted(set(text_hits(fig, ax, bb, r))):
                    issues.append({"figure": name, "text": t.get_text(), "overlaps": h})
                # # a text anchored inside the axes must also end inside them
                xa, ya = t.get_transform().transform(t.get_position())
                ab = ax.get_window_extent(r)
                if ab.contains(xa, ya) and not (bb.x0 >= ab.x0 - 0.5 and bb.x1 <= ab.x1 + 0.5
                                                and bb.y0 >= ab.y0 - 0.5 and bb.y1 <= ab.y1 + 0.5):
                    issues.append({"figure": name, "text": t.get_text(), "overlaps": "axes border"})
        for lab in (ax.xaxis.label, ax.yaxis.label):
            if lab.get_text().strip():
                texts.append((lab.get_text(), lab.get_window_extent(r)))
                strings.append(lab.get_text())
        for tl in ax.get_xticklabels() + ax.get_yticklabels():
            if tl.get_visible() and tl.get_text().strip():
                texts.append((tl.get_text(), tl.get_window_extent(r)))
                strings.append(tl.get_text())
        if ax.get_legend():
            texts.append(("legend", ax.get_legend().get_window_extent(r)))
    for lg in fig.legends:
        texts.append(("figure legend", lg.get_window_extent(r)))
        strings += [t.get_text() for t in lg.get_texts()]
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            if texts[i][1].overlaps(texts[j][1]):
                issues.append({"figure": name, "text": texts[i][0], "overlaps": "text: " + texts[j][0]})
    bad = [s for s in strings if not clean_text(s)]
    return issues, strings, bad


def place_text(fig, ax, s, candidates, **kw):
    # # first candidate position (axes coords) whose box overlaps no line, marker, bar, band or other text
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    others = [t.get_window_extent(r) for t in ax.texts]
    best = None
    for (x, y, ha, va) in candidates:
        t = ax.text(x, y, s, transform=ax.transAxes, ha=ha, va=va, **kw)
        fig.canvas.draw()
        bb = t.get_window_extent(r)
        ab = ax.get_window_extent(r)
        n = len(text_hits(fig, ax, bb.padded(2), r)) + sum(o.overlaps(bb) for o in others)
        n += int(not (bb.x0 >= ab.x0 and bb.x1 <= ab.x1 and bb.y0 >= ab.y0 and bb.y1 <= ab.y1))
        if n == 0:
            return t
        if best is None or n < best[0]:
            best = (n, (x, y, ha, va))
        t.remove()
    x, y, ha, va = best[1]
    return ax.text(x, y, s, transform=ax.transAxes, ha=ha, va=va, **kw)


CAND = [(0.97, 0.04, "right", "bottom"), (0.03, 0.04, "left", "bottom"), (0.97, 0.96, "right", "top"),
        (0.03, 0.96, "left", "top"), (0.97, 0.30, "right", "center"), (0.03, 0.30, "left", "center"),
        (0.5, 0.04, "center", "bottom"), (0.5, 0.96, "center", "top"), (0.97, 0.60, "right", "center"),
        (0.03, 0.60, "left", "center")]


def cmd_figures(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
                         "legend.fontsize": 6, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.6,
                         "lines.linewidth": 1.0})
    with open(OUT / "figure_data.json", encoding="utf-8") as fh:
        F = json.load(fh)
    d = OUT / "figures"
    os.makedirs(d, exist_ok=True)
    OI, VCOL, N_BINS = pa.OI, pa.VCOL, pa.N_BINS
    written, layout = [], {"issues": [], "texts_checked": 0, "forbidden_text": []}

    def save(fig, name):
        iss, strings, bad = layout_check(fig, name)
        layout["issues"] += iss
        layout["texts_checked"] += len(strings)
        layout["forbidden_text"] += bad
        for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
            f = d / f"{name}.{ext}"
            check_out(f)
            fig.savefig(f, bbox_inches="tight", **kw)
        plt.close(fig)
        written.append(name)

    def col_label(ax, text):
        # # panel label above the axes, outside the data area
        ax.text(0.5, 1.03, text, transform=ax.transAxes, va="bottom", ha="center", fontsize=7, fontweight="bold")

    # ---------------- F1 ----------------
    fig, axs = plt.subplots(2, 5, figsize=(7.1, 3.5), sharex=True)
    rows = ("KAD C ens", "CARZero")
    for j, s in enumerate(SITES):
        lo_hi = []
        for i, m in enumerate(rows):
            ax = axs[i, j]
            o = F["F1"][s][m]
            for v in ("V7", "V9t", "V9s", "V8"):
                pts = [(int(k), x) for k, x in o[v].items() if x is not None]
                if not pts:
                    continue
                ks = [p[0] for p in pts]
                ax.plot(ks, [p[1]["mean"] for p in pts], color=VCOL[v], marker="o", ms=2, label=v)
                ax.fill_between(ks, [p[1]["p2.5"] for p in pts], [p[1]["p97.5"] for p in pts], color=VCOL[v],
                                alpha=0.15, lw=0)
                lo_hi += [p[1]["p2.5"] for p in pts] + [p[1]["p97.5"] for p in pts]
            ax.axhline(o["V0"], color=OI["black"], ls="--", lw=0.8, label="V0 (none)")
            ax.axhline(o["V3"], color=OI["grey"], ls=":", lw=1.0, label="V3 (oracle prior)")
            lo_hi += [o["V0"], o["V3"]]
            ax.set_xscale("log")
            ax.set_xlim(9, 550)
            ax.set_xticks([10, 25, 100, 500])
            ax.set_xticklabels(["10", "25", "100", "500"])
            ax.minorticks_off()
            if i == 0:
                col_label(ax, SITE_NAME[s])
            if j == 0:
                ax.set_ylabel(f"{m}\nECE (probability)")
            if i == 1:
                ax.set_xlabel("k (labelled images)")
        top = max(lo_hi) * 1.15
        for i in range(2):
            axs[i, j].set_ylim(0, top)
            # # no tick label at the top edge: it would touch the 0 label of the panel above
            axs[i, j].yaxis.set_major_locator(MaxNLocator(nbins=4, prune="upper"))
    h, lab = axs[1, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "F1_label_budget_curves")

    # ---------------- F2 ----------------
    fig, axs = plt.subplots(1, 5, figsize=(7.1, 2.1), sharey=True)
    YL = (-100, 130)
    notes = {}
    for j, s in enumerate(SITES):
        ax = axs[j]
        for m, ls in (("KAD C ens", "-"), ("CARZero", "--")):
            o = F["F2"][s][m]
            if not o["defined"]:
                notes.setdefault(j, []).append(("KAD" if m.startswith("KAD") else m))
                continue
            for v in ("V7", "V9t"):
                pts = [(int(k), 100 * x) for k, x in o[v].items() if x is not None]
                ks = [p[0] for p in pts]
                ys = [min(max(p[1], YL[0]), YL[1]) for p in pts]
                ax.plot(ks, ys, color=VCOL[v], ls=ls, marker="o", ms=2, label=f"{v}, {m}")
                cl = [(k, y) for (k, y0), y in zip(pts, ys) if y0 != y]
                if cl:
                    ax.plot([c[0] for c in cl], [c[1] for c in cl], ls="none", marker="v" if cl[0][1] < 0 else "^",
                            mfc="none", color=VCOL[v], ms=4)
        ax.axhline(80, color=OI["black"], ls=":", lw=0.8)
        ax.axhline(0, color=OI["grey"], lw=0.5)
        ax.set_xscale("log")
        ax.set_xlim(9, 550)
        ax.set_xticks([10, 25, 100, 500])
        ax.set_xticklabels(["10", "25", "100", "500"])
        ax.minorticks_off()
        ax.set_ylim(*YL)
        ax.set_xlabel("k (labelled images)")
        col_label(ax, SITE_NAME[s])
    axs[0].set_ylabel("Share of oracle gain (%)")
    h, lab = [], []
    for ax in axs:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in lab:
                h.append(hh)
                lab.append(ll)
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    for j, ms in notes.items():
        txt = " and ".join(ms) + ":\noracle gain < 0.01,\n" + ("shares" if len(ms) > 1 else "share") + " not shown"
        place_text(fig, axs[j], txt, CAND, fontsize=5.5)
    save(fig, "F2_oracle_gain_share")

    # ---------------- F3 ----------------
    fig, axs = plt.subplots(3, 1, figsize=(3.5, 4.4), sharex=True)
    x = np.arange(len(SITES))
    for i, v in enumerate(("V1", "V5", "V6")):
        ax = axs[i]
        for jm, (m, col) in enumerate((("KAD A ens", OI["blue"]), ("CARZero", OI["verm"]))):
            vals, labs = [], []
            for s in SITES:
                e = F["F3"][m].get(s, {}).get(v)
                vals.append(np.nan if e is None else 100 * e[0] / e[1])
                labs.append("n/a" if e is None else f"{e[0]}/{e[1]}")
            xs = x + (jm - 0.5) * 0.38
            ax.bar(xs, np.nan_to_num(vals), width=0.36, color=col, label=m)
            for xx, vv, ll in zip(xs, vals, labs):
                ax.text(xx, (0 if np.isnan(vv) else vv) + 3, ll, ha="center", va="bottom", fontsize=4.8, rotation=90)
        ax.set_ylim(0, 140)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_ylabel({"V1": "V1 EM", "V5": "V5 BCTS+EM", "V6": "V6 BBSE"}[v] + "\ncollapsed (%)")
    axs[-1].set_xticks(x)
    axs[-1].set_xticklabels([SITE_NAME[s] for s in SITES], rotation=20)
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, "F3_prior_collapse")

    # ---------------- F4 ----------------
    fig, axs = plt.subplots(2, 4, figsize=(7.1, 3.1), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
    cols = [("nih", "KAD C ens"), ("nih", "CARZero"), ("padchest", "KAD C ens"), ("padchest", "CARZero")]
    vc = {"V0": OI["black"], "V7@25 draw 0": OI["blue"], "V3": OI["orange"]}
    vl = {"V0": "V0 (none)", "V7@25 draw 0": "V7, k = 25 (draw 0)", "V3": "V3 (oracle prior)"}
    centers = (np.arange(N_BINS) + 0.5) / N_BINS
    for j, (s, m) in enumerate(cols):
        ax, hx = axs[0, j], axs[1, j]
        ax.plot([0, 1], [0, 1], color=OI["grey"], lw=0.6)
        for v in ("V0", "V7@25 draw 0", "V3"):
            o = F["F4"][s][m][v]
            ok = [i for i in range(N_BINS) if o["count"][i] >= pa.REL_MIN_COUNT]
            ax.plot([o["mean_conf"][i] for i in ok], [o["obs_freq"][i] for i in ok], color=vc[v], marker="o",
                    ms=2, label=vl[v])
            hx.step(centers, np.maximum(o["count"], 0.5), where="mid", color=vc[v], lw=0.8)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_yticks([0.25, 0.5, 0.75, 1.0])         # # no 0 label: it would touch the count axis below
        col_label(ax, f"{SITE_NAME[s]}, {m}")
        hx.set_yscale("log")
        # # decade ticks that keep their labels inside the small count axis (none at the top edge)
        lo_, hi_ = hx.get_ylim()
        dec = [10.0 ** e for e in range(int(math.ceil(math.log10(lo_))), int(math.floor(math.log10(hi_))) + 1)
               if 10.0 ** e <= hi_ / 2.5]
        dec = dec[::2] if len(dec) > 3 else dec
        hx.set_yticks(dec)
        hx.minorticks_off()
        hx.set_ylim(lo_, hi_)
        hx.set_xlabel("Mean predicted probability")
        if j == 0:
            ax.set_ylabel("Observed frequency")
            hx.set_ylabel("Count")
    h, lab = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "F4_reliability")

    # ---------------- F5 ----------------
    rows5 = F["F5"]
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    ys = np.arange(len(rows5))[::-1]
    for y, e in zip(ys, rows5):
        if e["lo"] is not None:
            ax.errorbar(e["d"], y, xerr=[[e["d"] - e["lo"]], [e["hi"] - e["d"]]], fmt="o", color=OI["blue"], ms=3,
                        capsize=2, lw=0.8)
        else:
            ax.plot(e["d"], y, "o", mfc="none", color=OI["blue"], ms=3)
    ax.axvline(0, color=OI["black"], lw=0.6, ls="--")
    ax.set_yticks(ys)
    ax.set_yticklabels([e["label"] + ("" if e["lo"] is not None else " (no CI)") for e in rows5])
    ax.set_xlabel("C minus A ensemble AUROC (difference, 95% CI)")
    fig.tight_layout()
    save(fig, "F5_c_minus_a_auroc")
    layout["no_ci_rows_in_F5"] = sum(1 for e in rows5 if e["lo"] is None)
    write_json(OUT / "figure_layout_check.json", layout)
    print(f"SUMMARY figures written: {', '.join(written)} (pdf + png 300 dpi)")
    print(f"SUMMARY layout: {layout['texts_checked']} texts checked, {len(layout['issues'])} overlaps "
          f"{[(i['figure'], i['overlaps']) for i in layout['issues']][:10]}; forbidden text {layout['forbidden_text']}; "
          f"F5 rows without CI {layout['no_ci_rows_in_F5']}")
    return 0 if not layout["issues"] and not layout["forbidden_text"] else 6


# ============================== check ==============================

def cmd_check(a):
    fails = []
    f = OUT / "provenance.csv"
    checked, lit, bad = pa.check_provenance(f)
    print(f"SUMMARY provenance: {checked} JSON-sourced rows re-read, {len(bad)} differ (tolerance 1e-9); {lit} "
          f"literature or derived rows")
    if bad:
        fails.append(f"provenance ({len(bad)} rows; first {bad[:3]})")
    with open(f, encoding="utf-8", newline="") as fh:
        prov = list(csv.DictReader(fh))
    n_new = sum(1 for r in prov if r["source_file"] == str(SRC["t29ci"]))
    need_cells = ["KAD_224/det10/ci_lo", "KAD_224/det10/ci_hi", "KAD_224/openi/ci_lo", "KAD_224/openi/ci_hi",
                  "det10/C-A lo", "det10/C-A hi"] + [f"CARZero/{s}/ci_{x}" for s in SITES for x in ("lo", "hi")]
    have = {r["cell"] for r in prov if r["source_file"] == str(SRC["t29ci"])}
    miss_cells = [c for c in need_cells if c not in have]
    print(f"SUMMARY new CIs in provenance: {n_new} rows from new_cis.json; required cells missing: {miss_cells or 'none'}")
    if miss_cells:
        fails.append("new CI cells missing")
    R = pa.Reg(SRC)
    for name, s, path, want in ANCHORS:
        got = pa.get_path(R.js(s), path)
        ok = round(got, 4) == want
        print(f"SUMMARY anchor {name}: {got:.4f} (expected {want:.4f}) {'pass' if ok else 'FAIL'}")
        if not ok:
            fails.append(f"anchor {name}")
    # # text: no em dash and no '<=' / '>=' in tables, figure data or figure texts; files present; layout clean
    txt_bad = []
    for p in sorted((OUT / "tables").glob("*")) + [OUT / "figure_data.json"]:
        if not clean_text(p.read_text(encoding="utf-8")):
            txt_bad.append(p.name)
    need = [OUT / "tables" / f"T{i}.{e}" for i in range(1, 8) for e in ("csv", "tex")]
    need += [OUT / "figures" / f"{n}.{e}" for n in ("F1_label_budget_curves", "F2_oracle_gain_share",
                                                     "F3_prior_collapse", "F4_reliability", "F5_c_minus_a_auroc")
             for e in ("pdf", "png")]
    need += [OUT / x for x in ("provenance.csv", "figure_data.json", "new_cis.json", "fix4_invariance.json",
                               "fix3_changes.json", "figure_layout_check.json")]
    miss = [p.name for p in need if not p.is_file()]
    lay = {"issues": ["missing"], "forbidden_text": [], "no_ci_rows_in_F5": -1}
    if (OUT / "figure_layout_check.json").is_file():
        with open(OUT / "figure_layout_check.json", encoding="utf-8") as fh:
            lay = json.load(fh)
    print(f"SUMMARY forbidden text (em dash, '<=', '>=') in: {txt_bad or 'none'}; figure texts: "
          f"{lay['forbidden_text'] or 'none'}; missing files: {miss or 'none'}; figure overlaps: {len(lay['issues'])}; "
          f"F5 rows without CI: {lay['no_ci_rows_in_F5']}")
    if txt_bad or lay["forbidden_text"]:
        fails.append("forbidden text")
    if miss:
        fails.append("missing files")
    if lay["issues"]:
        fails.append("figure overlaps")
    if lay["no_ci_rows_in_F5"] != 0:
        fails.append("F5 row without CI")
    # # Fix 5 values as shown in task30
    with open(OUT / "tables" / "T4.csv", encoding="utf-8", newline="") as fh:
        t4 = list(csv.reader(fh))
    g_oi = [r[4] for r in t4 if len(r) > 4 and r[0] == "Open-I" and r[1] == "KAD A ens"]
    with open(OUT / "tables" / "T3.csv", encoding="utf-8", newline="") as fh:
        t3 = list(csv.reader(fh))
    v0_pc = [r[2] for r in t3 if len(r) > 2 and r[0].startswith("PadChest") and r[1] == "CARZero"]
    ok5 = g_oi == ["-0.0008"] and v0_pc == ["0.117"]
    print(f"SUMMARY Fix 5: T4 Open-I A ens oracle gain {g_oi}, T3 CARZero PadChest seen V0 ECE {v0_pc}: "
          f"{'pass' if ok5 else 'FAIL'}")
    if not ok5:
        fails.append("Fix 5 values")
    # # Task 30: the KAD paper values against our CIs, and the T1 differences now against the KAD paper (a)
    nih = pa.get_path(R.js("t7"), ["mean_auroc"])
    chx_ci = pa.get_path(R.js("t9"), ["mean_auroc_ci95"])
    c1 = within(nih, KAD_PAPER["nih"]["ci"])
    c2 = within(KAD_PAPER["chexpert"]["value"], chx_ci)
    print(f"SUMMARY CI check: our NIH AUROC {nih:.4f} inside the paper CI {KAD_PAPER['nih']['ci']}: "
          f"{'pass' if c1 else 'FAIL'}")
    print(f"SUMMARY CI check: paper CheXpert {KAD_PAPER['chexpert']['value']:.3f} inside our CI "
          f"[{chx_ci[0]:.4f}, {chx_ci[1]:.4f}]: {'pass' if c2 else 'FAIL'}")
    with open(OUT / "tables" / "T1.csv", encoding="utf-8", newline="") as fh:
        t1 = {(r[0], r[1]): r for r in csv.reader(fh) if len(r) > 7}
    d_nih = t1[("KAD_224 (released)", "NIH")][7]
    d_chx = t1[("KAD_224 (released)", "CheXpert")][7]
    c3 = d_nih == "-0.003 (a)" and d_chx == "-0.009 (a)"
    print(f"SUMMARY T1 KAD differences vs the KAD paper: NIH {d_nih}, CheXpert {d_chx}: {'pass' if c3 else 'FAIL'}")
    if not (c1 and c2):
        fails.append("KAD paper CI checks")
    if not c3:
        fails.append("T1 differences")
    if fails:
        print(f"SUMMARY CHECK FAILED: {fails}")
        return 3
    print("SUMMARY check passed")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("compute")
    p.add_argument("--procs", type=int, default=8)
    for c in ("index", "tables", "figures", "check"):
        sub.add_parser(c)
    a = ap.parse_args(argv)
    if a.cmd == "compute":
        log = Log(a.cmd)
        sys.stdout = sys.stderr = log.fh          # # library output goes to the log; console gets SUMMARY lines only
        try:
            return cmd_compute(a, log)
        except Exception as err:  # noqa: BLE001
            log.info(traceback.format_exc())
            print(f"SUMMARY FAILED compute: {type(err).__name__}", file=sys.__stdout__, flush=True)
            return 1
    return {"index": cmd_index, "tables": cmd_tables, "figures": cmd_figures, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
