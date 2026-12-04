# Task 28: paper tables and figures from the aggregate JSON outputs of Tasks 7 to 27, plus the missing KAD
# unsupervised label-shift baselines (V1 EM, V5 BCTS + EM, V6 BBSE) on PadChest, ChestX-Det10 and Open-I.
#
# Subcommands
#   kadunsup  (.venv)  Step 2: V1 / V5 / V6 for KAD (A ens, C ens, R0) on PadChest (16 seen), ChestX-Det10 (7 with a
#                      MIMIC label) and Open-I (15 with a MIMIC label), with carzero_calib_task27.extras_job (which
#                      calls prior_shift_eval.em_prior, robust_prior_eval.bcts_source and robust_prior_eval.bbse_prior
#                      unchanged) on the Task 21 / 22 inputs (prediction files, pools, splits, per-site pi_s).
#                      Also: KAD temperature scaling on the five test parts (Task 16 definition, new) and the pooled
#                      reliability-diagram bins of Figure 4 (aggregates only).
#                      Reads MIMIC-derived predictions and labels: full log in <physionet>\_logs, console = SUMMARY.
#   index              writes provenance.csv (one row per number in any table or figure) and figure_data.json
#   tables             writes tables\T1..T7 (.csv and .tex, booktabs)
#   figures            writes figures\F1..F5 (.pdf and .png, 300 dpi) from figure_data.json; needs matplotlib
#                      (not installed in .venv; run with an existing interpreter that has it, nothing is installed)
#   check              re-reads every provenance value from its JSON source (tolerance 1e-9) and asserts the
#                      anchors; exit code 3 if an anchor differs, 4 if a provenance value differs
#
# Inputs (read only): <runs>\kad\task7, task9, task13, task15_eval, task16_eval, task19_eval, task20_eval,
# task21_eval, task22_eval, task26_eval; <runs>\carzero\task27_analysis.json, reproduce\reproduce.json.
# Outputs: <runs>\paper_assets\task28\ only. Only aggregates are written (macro metrics, class counts, bin counts).
#
# Usage: .venv\Scripts\python.exe -I scripts\paper_assets_task28.py kadunsup [--procs 4]
#        .venv\Scripts\python.exe -I scripts\paper_assets_task28.py index | tables | check
#        <python with matplotlib> -I scripts\paper_assets_task28.py figures
import argparse
import csv
import datetime
import importlib.util
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]


def _load_paths():
    # # kadwrap/paths.py is standard library only; loaded directly so 'figures' works in any interpreter
    spec = importlib.util.spec_from_file_location("_kad_paths_task28", REPO / "kadwrap" / "paths.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


_PM = _load_paths()
P = _PM.P
KR = Path(P["kad_runs"])
CR = Path(P["runs"]) / "carzero"
OUT = Path(P["runs"]) / "paper_assets" / "task28"

SITES = ("nih", "chexpert", "padchest", "det10", "openi")
SITE_NAME = {"nih": "NIH", "chexpert": "CheXpert", "padchest": "PadChest", "det10": "ChestX-Det10", "openi": "Open-I"}
KS = (10, 25, 50, 100, 200, 500)
SHARE = 0.8
UNSUP_SITES = ("padchest", "det10", "openi")
UNSUP_MODELS = ("A ens", "C ens", "R0")
KAD_MODELS = ("A ens", "C ens", "R0")
METRICS5 = ("ece", "ace", "mce", "kde_ece", "brier")
METRIC_NAME = {"ece": "ECE", "ace": "ACE", "mce": "MCE (CP)", "kde_ece": "KDE-ECE", "brier": "Brier"}
T5_VARIANTS = ("V0", "TS", "V3", "V7@25", "V9t@25", "V9s@25", "V8@25", "V7@100", "V8@100")
N_BINS = 15
REL_MIN_COUNT = 20          # # reliability points are drawn only for bins with at least this many (class, image) pairs
EM_DASH = chr(0x2014)

SRC = {
    "t7": KR / "task7" / "results_kad224_nih_test_20261127_154215.json",
    "t9": KR / "task9" / "results_kad224_chexpert_test_20261127_164423.json",
    "t13n": KR / "task13" / "results_kad224_nih_test_20261129_120032.json",
    "t13c": KR / "task13" / "results_kad224_chexpert_test_20261129_120439.json",
    "t15R0": KR / "task15_eval" / "R0" / "metrics.json",
    "t15B": KR / "task15_eval" / "B" / "metrics.json",
    "t16": KR / "task16_eval" / "task16_analysis.json",
    "t19": KR / "task19_eval" / "task19_analysis.json",
    "t20": KR / "task20_eval" / "task20_analysis.json",
    "t21": KR / "task21_eval" / "task21_analysis.json",
    "t21pc": KR / "task21_eval" / "predict_checks.json",
    "t22": KR / "task22_eval" / "task22_analysis.json",
    "t26m": KR / "task26_eval" / "task26_metrics.json",
    "t26a": KR / "task26_eval" / "task26_analysis.json",
    "t27": CR / "task27_analysis.json",
    "czr": CR / "reproduce" / "reproduce.json",
    "t28u": OUT / "kad_unsup_extra.json",
    "t28r": OUT / "reliability_bins.json",
}

# # paper values: KAD row and CARZero row of CARZero Table 1 (Lai et al., CVPR 2024, arXiv 2402.17417), AUC
LIT_REF = "CARZero Table 1 (arXiv 2402.17417)"
PAPER = {"KAD_224": {"nih": 0.789, "chexpert": 0.905, "padchest": 0.750, "det10": 0.735, "openi": 0.807},
         "CARZero": {"nih": 0.811, "chexpert": 0.923, "padchest": 0.810, "det10": 0.796, "openi": 0.838}}

# # shift type per site and model, as the Task 21, 22 and 27 reports name it
SHIFT = {("nih", "KAD"): "prevalence shift", ("nih", "CARZero"): "prevalence shift",
         ("chexpert", "KAD"): "score-spread shift", ("chexpert", "CARZero"): "score-spread shift",
         ("padchest", "KAD"): "prevalence shift", ("padchest", "CARZero"): "prevalence shift",
         ("det10", "KAD"): "label-definition shift", ("det10", "CARZero"): "label-definition shift",
         ("openi", "KAD"): "score-spread shift", ("openi", "CARZero"): "prevalence shift"}

ANCHORS = (
    ("KAD_224 NIH AUROC", "t7", ["mean_auroc"], 0.7826),
    ("KAD_224 PadChest macro 193", "t20", ["r0", "fp32", "groups", "all", "macro_auroc"], 0.7498),
    ("CARZero reproduced NIH", "czr", ["sites", "nih", "total_auc"], 0.8113),
    ("CARZero reproduced CheXpert", "czr", ["sites", "chexpert", "total_auc"], 0.9148),
    ("CARZero reproduced PadChest", "czr", ["sites", "padchest", "total_auc"], 0.8097),
    ("CARZero reproduced ChestX-Det10", "czr", ["sites", "det10", "total_auc"], 0.7962),
    ("CARZero reproduced Open-I", "czr", ["sites", "openi", "total_auc"], 0.8376),
    ("CARZero V0 ECE NIH", "t27", ["metrics", "nih", "V0", "all", "ece"], 0.1497),
    ("CARZero V0 ECE PadChest", "t27", ["metrics", "padchest", "V0", "all", "ece"], 0.1572),
    ("CARZero V0 ECE ChestX-Det10", "t27", ["metrics", "det10", "V0", "all", "ece"], 0.1962),
    ("CARZero V3 ECE Open-I", "t27", ["metrics", "openi", "V3", "all", "ece"], 0.0204),
)


def check_out(path):
    if not _PM.is_inside(path, OUT) or _PM.is_inside(path, REPO):
        raise ValueError("refusing to write outside <runs>\\paper_assets\\task28")


def write_json(path, obj):
    check_out(path)
    os.makedirs(path.parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, default=float)


# ============================== pure helpers (tested on synthetic data) ==============================

def f3(x):
    return "n/a" if x is None else f"{x:.3f}"


def f4(x):
    return "n/a" if x is None else f"{x:.4f}"


def fs(x, nd=3):
    # # signed difference
    return "n/a" if x is None else f"{x:+.{nd}f}"


def fci(lo, hi, nd=3, signed=False):
    if lo is None or hi is None:
        return "n/a"
    f = (lambda v: f"{v:+.{nd}f}") if signed else (lambda v: f"{v:.{nd}f}")
    return f"[{f(lo)}, {f(hi)}]"


def frange(d, nd=3):
    # # mean [p2.5, p97.5] of a draw distribution dict, or a deterministic float
    if d is None:
        return "n/a"
    if isinstance(d, dict):
        return f"{d['mean']:.{nd}f} [{d['p2.5']:.{nd}f}, {d['p97.5']:.{nd}f}]"
    return f"{d:.{nd}f}"


def smallest_k(shares, ks, share=SHARE):
    # # first k (ascending) whose share of the oracle gain is >= share; None if never reached or not defined
    for k in ks:
        s = shares.get(k)
        if s is not None and s >= share:
            return k
    return None


def gain_share(v0, v3, v):
    # # identical to site_calibration_task21.gain_share
    d = v0 - v3
    return (v0 - v) / d if d > 0 else None


def get_path(obj, path):
    for p in path:
        obj = obj[p] if isinstance(obj, dict) else obj[int(p)]
    return obj


def values_equal(a, b, tol=1e-9):
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if math.isnan(a) or math.isnan(b):
            return math.isnan(a) and math.isnan(b)
        return abs(a - b) <= tol
    return a == b


def parse_value(s):
    if s == "None":
        return None
    if s in ("True", "False"):
        return s == "True"
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        return s


def tex_escape(s):
    s = str(s)
    for a, b in (("&", "\\&"), ("%", "\\%"), ("_", "\\_"), ("#", "\\#"), ("$", "\\$")):
        s = s.replace(a, b)
    return s


def tex_cell(s):
    # # numbers: a leading minus becomes a proper minus sign; everything else escaped
    s = tex_escape(s)
    out, prev = [], " "
    for ch in s:
        if ch == "-" and prev in " [(":
            out.append("$-$")
        elif ch == "+" and prev in " [(":
            out.append("$+$")
        else:
            out.append(ch)
        prev = ch
    return "".join(out)


def to_latex(columns, rows, caption, label, align=None, long=False, size="\\small"):
    align = align or ("l" * 2 + "r" * (len(columns) - 2))
    head = " & ".join(f"\\textbf{{{tex_escape(c)}}}" for c in columns) + " \\\\"
    body = [" & ".join(tex_cell(x) for x in r) + " \\\\" for r in rows]
    if long:
        lines = ["% requires \\usepackage{booktabs,longtable}", "{" + size,
                 f"\\begin{{longtable}}{{{align}}}", f"\\caption{{{tex_escape(caption)}}}\\label{{{label}}}\\\\",
                 "\\toprule", head, "\\midrule", "\\endfirsthead", "\\toprule", head, "\\midrule", "\\endhead",
                 "\\bottomrule", "\\endfoot", *body, "\\end{longtable}", "}"]
    else:
        lines = ["% requires \\usepackage{booktabs}", "\\begin{table*}[t]", "\\centering", size,
                 f"\\caption{{{tex_escape(caption)}}}\\label{{{label}}}", f"\\begin{{tabular}}{{{align}}}",
                 "\\toprule", head, "\\midrule", *body, "\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    return "\n".join(lines) + "\n"


def reliability_bins(ys, ps, n_bins=N_BINS):
    # # pooled over classes: per equal-width bin the count, mean confidence and observed frequency
    # # (bin i = [i/n, (i+1)/n), last bin includes 1.0, as eval_calibration.ece)
    cnt = np.zeros(n_bins)
    sp = np.zeros(n_bins)
    sy = np.zeros(n_bins)
    for y, p in zip(ys, ps):
        y = np.asarray(y, dtype=np.float64)
        p = np.asarray(p, dtype=np.float64)
        b = np.minimum((p * n_bins).astype(np.int64), n_bins - 1)
        cnt += np.bincount(b, minlength=n_bins)
        sp += np.bincount(b, weights=p, minlength=n_bins)
        sy += np.bincount(b, weights=y, minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        mc = np.where(cnt > 0, sp / np.maximum(cnt, 1), np.nan)
        of = np.where(cnt > 0, sy / np.maximum(cnt, 1), np.nan)
    return {"count": [int(c) for c in cnt], "mean_conf": [None if np.isnan(v) else float(v) for v in mc],
            "obs_freq": [None if np.isnan(v) else float(v) for v in of]}


# ============================== registry: every number used, with its source ==============================

class Reg:
    def __init__(self, src=None):
        self.src = dict(SRC if src is None else src)
        self.cache = {}
        self.rows = []
        self.missing = set()

    def has(self, s):
        return Path(self.src[s]).is_file()

    def js(self, s):
        if s not in self.cache:
            with open(self.src[s], encoding="utf-8") as fh:
                self.cache[s] = json.load(fh)
        return self.cache[s]

    def v(self, asset, cell, s, *path):
        # # value at the JSON key path; recorded as one provenance row
        if not self.has(s):
            self.missing.add(s)
            return None
        val = get_path(self.js(s), list(path))
        if isinstance(val, (dict, list)):
            raise TypeError(f"not a scalar: {s} {path}")
        self.rows.append((asset, cell, val, str(self.src[s]), json.dumps(list(path))))
        return val

    def opt(self, asset, cell, s, *path):
        # # like v, None if the key path does not exist
        if not self.has(s):
            self.missing.add(s)
            return None
        try:
            get_path(self.js(s), list(path))
        except (KeyError, IndexError, TypeError):
            return None
        return self.v(asset, cell, s, *path)

    def auto(self, asset, cell, s, *path):
        # # a scalar, or a draw distribution if the key path holds {mean, p2.5, p97.5}; None if absent
        if not self.has(s):
            self.missing.add(s)
            return None
        try:
            o = get_path(self.js(s), list(path))
        except (KeyError, IndexError, TypeError):
            return None
        if isinstance(o, dict):
            return self.dist(asset, cell, s, *path)
        return self.v(asset, cell, s, *path)

    def dist(self, asset, cell, s, *path):
        # # a draw distribution {mean, p2.5, p97.5}
        o = {q: self.opt(asset, f"{cell} {q}", s, *path, q) for q in ("mean", "p2.5", "p97.5")}
        return None if o["mean"] is None else o

    def lit(self, asset, cell, value, ref=LIT_REF):
        self.rows.append((asset, cell, value, f"literature: {ref}", "n/a"))
        return value

    def write_csv(self, path):
        check_out(path)
        os.makedirs(path.parent, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["asset", "cell", "value", "source_file", "json_key_path"])
            for a, c, v, f, k in self.rows:
                w.writerow([a, c, repr(v) if isinstance(v, float) else str(v), f, k])


def check_provenance(path, tol=1e-9):
    # # re-read every JSON-sourced row; returns (checked, literature or derived rows, mismatches)
    cache, checked, lit, bad = {}, 0, 0, []
    with open(path, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if row["source_file"].startswith(("literature:", "derived:")):
                lit += 1
                continue
            f = row["source_file"]
            if f not in cache:
                with open(f, encoding="utf-8") as jf:
                    cache[f] = json.load(jf)
            src = get_path(cache[f], json.loads(row["json_key_path"]))
            if not values_equal(parse_value(row["value"]), src, tol):
                bad.append((row["asset"], row["cell"]))
            checked += 1
    return checked, lit, bad


# ============================== table and figure content ==============================

def t21_or_t22(R, asset, cell, site, key, *path):
    # # KAD calibration results: Task 21 for NIH / CheXpert / PadChest / ChestX-Det10, Task 22 for Open-I
    if site == "openi":
        return R.opt(asset, cell, "t22", "calibration", path[0], key, *path[1:])
    return R.opt(asset, cell, "t21", path[0], site, key, *path[1:])


def kad_ece(R, asset, cell, site, key, variant, group="all"):
    # # ECE of a KAD variant: a float (V0, V3) or a draw distribution (V7 / V9t / V9s / V8); None if not computed
    if site == "openi":
        return R.auto(asset, cell, "t22", "calibration", "metrics", key, variant, group, "ece")
    return R.auto(asset, cell, "t21", "metrics", site, key, variant, group, "ece")


def build(R):
    T, F = {}, {}
    # ---------------- T1 reproduction ----------------
    rows = []
    note_kad = {"nih": "official test split, 25,596 images, 14 classes",
                "chexpert": "CheXpert test (CheXlocalize release), 668 images, 5 classes",
                "padchest": "39,053 manually labelled images, 193 classes incl. normal; the KAD paper states no "
                            "macro value, 0.750 is the value quoted in CARZero Table 1",
                "det10": "542 test images, 10 classes; pipeline check (Task 5), no CI stored",
                "openi": "all 7,470 images, 18 classes, KAD-style queries; the report-clustered CI "
                         "[0.782, 0.819] (Task 22) is not stored in a JSON"}
    kad = {"nih": ("t7", ["mean_auroc"], ["mean_auroc_ci95"]),
           "chexpert": ("t9", ["mean_auroc"], ["mean_auroc_ci95"]),
           "padchest": ("t20", ["r0", "fp32", "groups", "all", "macro_auroc"], ["r0", "fp32", "groups", "all", "ci95"]),
           "det10": ("t21", ["det10_V0_all_10", "R0", "auroc"], None),
           "openi": ("t22", ["zero_shot", "openi_kad", "R0", "auroc"], None)}
    for s in SITES:
        src, p, pc = kad[s]
        a = R.v("T1", f"KAD_224/{s}/auroc", src, *p)
        lo = R.v("T1", f"KAD_224/{s}/ci_lo", src, *pc, 0) if pc else None
        hi = R.v("T1", f"KAD_224/{s}/ci_hi", src, *pc, 1) if pc else None
        if s == "nih":
            rr = R.v("T1", "KAD_224/nih/task13_rerun", "t13n", "mean_auroc")
        elif s == "chexpert":
            rr = R.v("T1", "KAD_224/chexpert/task13_rerun", "t13c", "mean_auroc")
        elif s == "det10":
            rr = R.v("T1", "KAD_224/det10/task21_predict_check", "t21pc", "R0", "det10_macro_auroc")
        else:
            rr = None
        pv = R.lit("T1", f"KAD_224/{s}/paper", PAPER["KAD_224"][s])
        rows.append(["KAD_224 (released)", SITE_NAME[s], f3(a), fci(lo, hi), f3(rr), f3(pv), fs(a - pv),
                     note_kad[s]])
    note_cz = {"nih": "CARZero's 22,433-image test list, 14 classes",
               "chexpert": "668 test images, 5 classes",
               "padchest": "39,053 images, 192 classes (normal removed); PadChest20 0.8365 vs paper 0.837",
               "det10": "542 test images, 10 classes", "openi": "7,470 images, 18 classes"}
    for s in SITES:
        a = R.v("T1", f"CARZero/{s}/auroc", "czr", "sites", s, "total_auc")
        if s == "padchest":
            R.v("T1", "CARZero/padchest/padchest20", "czr", "sites", s, "padchest20_auc")
        pv = R.lit("T1", f"CARZero/{s}/paper", PAPER["CARZero"][s])
        rows.append(["CARZero (released)", SITE_NAME[s], f3(a), "n/a", "n/a", f3(pv), fs(a - pv),
                     note_cz[s] + "; CARZero's own lists, prompts and evaluation code"])
    T["T1"] = {"columns": ["Model", "Site", "AUROC (ours)", "95% CI", "Rerun / check", "Paper", "Difference",
                           "Protocol note"], "rows": rows, "align": "llrrrrrp{5.2cm}"}

    # ---------------- T2 uncertainty targets ----------------
    rows, f5 = [], []
    for s, ts in (("nih", "nih_test"), ("chexpert", "chexpert_test")):
        r0 = R.v("T2", f"{s}/R0", "t15R0", "sets", ts, "macro", "auroc")
        a = R.v("T2", f"{s}/A ens", "t16", "ensemble_metrics", ts, "A", "auroc")
        b = R.v("T2", f"{s}/B s0", "t15B", "sets", ts, "macro", "auroc")
        c = R.v("T2", f"{s}/C ens", "t16", "ensemble_metrics", ts, "C", "auroc")
        c03 = R.v("T2", f"{s}/C03 s0", "t16", "table", ts, "C03 s0", "auroc")
        d = R.v("T2", f"{s}/C-A point", "t16", "bootstrap_ensemble", f"C-A ensemble/{ts}", "auroc", "point")
        lo = R.v("T2", f"{s}/C-A lo", "t16", "bootstrap_ensemble", f"C-A ensemble/{ts}", "auroc", "ci95", 0)
        hi = R.v("T2", f"{s}/C-A hi", "t16", "bootstrap_ensemble", f"C-A ensemble/{ts}", "auroc", "ci95", 1)
        n = 14 if s == "nih" else 5
        rows.append([SITE_NAME[s], "all", str(n), f3(r0), f3(a), f3(b), f3(c), f3(c03), fs(d, 4),
                     fci(lo, hi, 4, True)])
        f5.append({"label": SITE_NAME[s], "d": d, "lo": lo, "hi": hi})
    for g, n in (("all", 193), ("seen", 16), ("unseen", 177)):
        r0 = R.v("T2", f"padchest/{g}/R0", "t20", "r0", "fp32", "groups", g, "macro_auroc")
        a = R.v("T2", f"padchest/{g}/A ens", "t20", "table", "A ens", g, "auroc")
        c = R.v("T2", f"padchest/{g}/C ens", "t20", "table", "C ens", g, "auroc")
        c03 = R.v("T2", f"padchest/{g}/C03 s0", "t20", "table", "C03 s0", g, "auroc")
        k = f"C-A ensemble/{g}"
        d = R.v("T2", f"padchest/{g}/C-A point", "t20", "bootstrap", k, "auroc", "point")
        lo = R.v("T2", f"padchest/{g}/C-A lo", "t20", "bootstrap", k, "auroc", "ci95", 0)
        hi = R.v("T2", f"padchest/{g}/C-A hi", "t20", "bootstrap", k, "auroc", "ci95", 1)
        rows.append(["PadChest", g, str(n), f3(r0), f3(a), "n/a", f3(c), f3(c03), fs(d, 4), fci(lo, hi, 4, True)])
        f5.append({"label": f"PadChest {g}", "d": d, "lo": lo, "hi": hi})
    vals = {k: R.v("T2", f"det10/{k}", "t21", "det10_V0_all_10", k, "auroc") for k in ("R0", "A ens", "C ens", "C03 s0")}
    d = vals["C ens"] - vals["A ens"]
    rows.append(["ChestX-Det10", "all", "10", f3(vals["R0"]), f3(vals["A ens"]), "n/a", f3(vals["C ens"]),
                 f3(vals["C03 s0"]), fs(d, 4), "n/a (no bootstrap)"])
    f5.append({"label": "ChestX-Det10", "d": d, "lo": None, "hi": None})
    vals = {k: R.v("T2", f"openi/{k}", "t22", "zero_shot", "openi_kad", k, "auroc") for k in ("R0", "A ens", "C ens",
                                                                                              "C03 s0")}
    d = R.v("T2", "openi/C-A point", "t22", "zero_shot_bootstrap", "ensemble", "auroc", "point")
    lo = R.v("T2", "openi/C-A lo", "t22", "zero_shot_bootstrap", "ensemble", "auroc", "ci95", 0)
    hi = R.v("T2", "openi/C-A hi", "t22", "zero_shot_bootstrap", "ensemble", "auroc", "ci95", 1)
    rows.append(["Open-I", "all", "18", f3(vals["R0"]), f3(vals["A ens"]), "n/a", f3(vals["C ens"]),
                 f3(vals["C03 s0"]), fs(d, 4), fci(lo, hi, 4, True)])
    f5.append({"label": "Open-I", "d": d, "lo": lo, "hi": hi})
    T["T2"] = {"columns": ["Site", "Group", "Classes", "R0", "A ens", "B s0", "C ens", "C03 s0", "C - A",
                           "C - A 95% CI"], "rows": rows}
    for e in f5:
        R.rows.append(("F5", f"{e['label']}/C-A (same values as T2)", e["d"], "derived: see T2 rows", "n/a"))
    F["F5"] = f5

    # ---------------- T3 unsupervised estimators ----------------
    rows, f3d = [], {"KAD A ens": {}, "CARZero": {}}
    for s in SITES:
        grp = "seen" if s == "padchest" else "all"
        for key in KAD_MODELS + ("CARZero",):
            cell = f"{s}/{key}"
            res = {}
            if key == "CARZero":
                v0 = R.v("T3", f"{cell}/V0", "t27", "metrics", s, "V0", grp, "ece")
                v3 = R.v("T3", f"{cell}/V3", "t27", "metrics", s, "V3", grp, "ece")
                for v in ("V1", "V5", "V6"):
                    res[v] = {"ece": R.v("T3", f"{cell}/{v}/ece", "t27", "metrics", s, v, grp, "ece"),
                              "pe": R.v("T3", f"{cell}/{v}/prior_err", "t27", "prior", s, v, "prior_err"),
                              "col": R.v("T3", f"{cell}/{v}/collapsed", "t27", "prior", s, v, "collapsed"),
                              "of": R.v("T3", f"{cell}/{v}/of", "t27", "prior", s, v, "of")}
                res["V6"]["clip"] = R.v("T3", f"{cell}/V6/n_clipped", "t27", "prior", s, "V6", "n_clipped")
                res["V6"]["undef"] = R.v("T3", f"{cell}/V6/n_undefined", "t27", "prior", s, "V6", "n_undefined")
            elif s in ("nih", "chexpert"):
                ts = f"{s}_test"
                v0 = R.v("T3", f"{cell}/V0", "t19", "metrics", key, ts, "V0", "ece")
                v3 = R.v("T3", f"{cell}/V3", "t19", "metrics", key, ts, "V3", "ece")
                n = R.v("T3", f"{cell}/labels", "t19", "prior_error", key, ts, "labels")
                for v in ("V1", "V5", "V6"):
                    res[v] = {"ece": R.v("T3", f"{cell}/{v}/ece", "t19", "metrics", key, ts, v, "ece"),
                              "pe": R.v("T3", f"{cell}/{v}/prior_err", "t19", "prior_error", key, ts, v, "prior_err"),
                              "col": R.v("T3", f"{cell}/{v}/collapsed", "t19", "prior_error", key, ts, v, "collapsed"),
                              "of": n}
                res["V6"]["clip"] = R.v("T3", f"{cell}/V6/n_clipped", "t19", "prior_error", key, ts, "V6", "n_clipped")
                res["V6"]["undef"] = R.v("T3", f"{cell}/V6/n_undefined", "t19", "prior_error", key, ts, "V6",
                                         "n_undefined")
            else:
                v0 = t21_or_t22(R, "T3", f"{cell}/V0", s, key, "metrics", "V0", grp, "ece")
                v3 = t21_or_t22(R, "T3", f"{cell}/V3", s, key, "metrics", "V3", grp, "ece")
                for v in ("V1", "V5", "V6"):
                    res[v] = {"ece": R.opt("T3", f"{cell}/{v}/ece", "t28u", "results", s, key, v, grp, "ece"),
                              "pe": R.opt("T3", f"{cell}/{v}/prior_err", "t28u", "results", s, key, f"{v}_prior",
                                          "prior_err"),
                              "col": R.opt("T3", f"{cell}/{v}/collapsed", "t28u", "results", s, key, f"{v}_prior",
                                           "collapsed"),
                              "of": R.opt("T3", f"{cell}/{v}/of", "t28u", "results", s, key, f"{v}_prior", "of")}
                res["V6"]["clip"] = R.opt("T3", f"{cell}/V6/n_clipped", "t28u", "results", s, key, "V6_prior",
                                          "n_clipped")
                res["V6"]["undef"] = R.opt("T3", f"{cell}/V6/n_undefined", "t28u", "results", s, key, "V6_prior",
                                           "n_undefined")
            name = key if key == "CARZero" else f"KAD {key}"
            row = [SITE_NAME[s] + (" (16 seen)" if s == "padchest" else ""), name, f3(v0), f3(v3)]
            for v in ("V1", "V5", "V6"):
                r = res[v]
                cc = "n/a" if r["col"] is None else f"{r['col']}/{r['of']}"
                if v == "V6" and r.get("clip") is not None:
                    cc += f" ({r['clip']} clipped, {r['undef']} undef.)"
                row += [f3(r["ece"]), f3(r["pe"]), cc]
            rows.append(row)
            if key in ("A ens", "CARZero"):
                f3d["KAD A ens" if key == "A ens" else "CARZero"][s] = {
                    v: (None if res[v]["col"] is None else [res[v]["col"], res[v]["of"]]) for v in ("V1", "V5", "V6")}
    T["T3"] = {"columns": ["Site", "Model", "V0 ECE", "V3 ECE", "V1 ECE", "V1 prior err", "V1 collapsed",
                           "V5 ECE", "V5 prior err", "V5 collapsed", "V6 ECE", "V6 prior err", "V6 collapsed"],
               "rows": rows, "align": "llrrrrrrrrrrl"}
    F["F3"] = f3d
    for m, d in f3d.items():
        for s, e in d.items():
            for v, x in e.items():
                R.rows.append(("F3", f"{s}/{m}/{v} collapsed/of (same values as T3)", None if x is None else
                               f"{x[0]}/{x[1]}", "derived: see T3 rows", "n/a"))

    # ---------------- T4 taxonomy + F2 ----------------
    rows, f2 = [], {}
    for s in SITES:
        for key in ("A ens", "C ens", "CARZero"):
            cell = f"{s}/{key}"
            if key == "CARZero":
                v0 = R.v("T4", f"{cell}/V0", "t27", "metrics", s, "V0", "all", "ece")
                v3 = R.v("T4", f"{cell}/V3", "t27", "metrics", s, "V3", "all", "ece")
                g = R.v("T4", f"{cell}/oracle_gain", "t27", "gain_share", s, "oracle_gain")
                ks = {}
                for v in ("V7", "V9t", "V9s", "V8"):
                    ks[v] = R.v("T4", f"{cell}/smallest_k {v}", "t27", "smallest_k_80", s, v)
                shares = {v: {k: R.opt("T4", f"{cell}/share {v}@{k}", "t27", "gain_share", s, f"{v}@{k}")
                              for k in KS} for v in ("V7", "V9t")}
                fam = "CARZero"
            else:
                v0 = t21_or_t22(R, "T4", f"{cell}/V0", s, key, "metrics", "V0", "all", "ece")
                v3 = t21_or_t22(R, "T4", f"{cell}/V3", s, key, "metrics", "V3", "all", "ece")
                g = t21_or_t22(R, "T4", f"{cell}/oracle_gain", s, key, "gain_share", "oracle_gain")
                shares, ks = {}, {}
                for v in ("V7", "V9t", "V9s", "V8"):
                    sh = {}
                    for k in KS:
                        x = t21_or_t22(R, "T4", f"{cell}/share {v}@{k}", s, key, "gain_share", f"{v}@{k}")
                        if x is None and v == "V8" and k in (10, 25) and g is not None and g > 0:
                            e8 = R.opt("T4", f"{cell}/V8@{k} ece mean (Task 26)", "t26m", "metrics", s, key, f"V8@{k}",
                                       "all", "ece", "mean")
                            x = None if e8 is None else gain_share(v0, v3, e8)
                        sh[k] = x
                    shares[v] = sh
                    ks[v] = smallest_k(sh, KS) if g is not None and g > 0 else None
                fam = "KAD"
            defined = g is not None and g > 0
            kk = [("none" if ks[v] is None else str(ks[v])) if defined else "n.d." for v in ("V7", "V9t", "V9s", "V8")]
            note = ""
            if s == "openi":
                note = "Open-I: prevalence site for CARZero, score-spread site for KAD"
            if not defined:
                note = (note + "; " if note else "") + "oracle gain <= 0: share not defined"
            rows.append([SITE_NAME[s], key if key == "CARZero" else f"KAD {key}", f3(v0), f3(v3), fs(g), *kk,
                         SHIFT[(s, fam)], note])
            if key in ("C ens", "CARZero"):
                f2.setdefault(s, {})["KAD C ens" if key == "C ens" else "CARZero"] = {
                    "defined": defined, "oracle_gain": g,
                    **{v: {str(k): shares[v].get(k) for k in KS} for v in ("V7", "V9t")}}
    T["T4"] = {"columns": ["Site", "Model", "V0 ECE", "V3 ECE", "Oracle gain", "k80 V7", "k80 V9t", "k80 V9s",
                           "k80 V8", "Shift type", "Note"], "rows": rows, "align": "llrrrrrrrlp{4cm}"}
    F["F2"] = f2

    # ---------------- F1 label-budget curves ----------------
    f1 = {}
    for s in SITES:
        for m in ("KAD C ens", "CARZero"):
            o = {}
            if m == "CARZero":
                o["V0"] = R.v("F1", f"{s}/{m}/V0", "t27", "metrics", s, "V0", "all", "ece")
                o["V3"] = R.v("F1", f"{s}/{m}/V3", "t27", "metrics", s, "V3", "all", "ece")
                for v in ("V7", "V9t", "V9s", "V8"):
                    o[v] = {str(k): R.dist("F1", f"{s}/{m}/{v}@{k}", "t27", "metrics", s, f"{v}@{k}", "all", "ece")
                            for k in KS}
            else:
                key = "C ens"
                o["V0"] = kad_ece(R, "F1", f"{s}/{m}/V0", s, key, "V0")
                o["V3"] = kad_ece(R, "F1", f"{s}/{m}/V3", s, key, "V3")
                for v in ("V7", "V9t", "V9s", "V8"):
                    o[v] = {}
                    for k in KS:
                        if v == "V8" and k in (10, 25):
                            o[v][str(k)] = R.dist("F1", f"{s}/{m}/{v}@{k} (Task 26)", "t26m", "metrics", s, key,
                                                  f"{v}@{k}", "all", "ece")
                        else:
                            o[v][str(k)] = kad_ece(R, "F1", f"{s}/{m}/{v}@{k}", s, key, f"{v}@{k}")
            f1.setdefault(s, {})[m] = o
    F["F1"] = f1

    # ---------------- T5 main calibration results ----------------
    rows = []
    for s in SITES:
        for key in ("C ens", "A ens", "R0", "CARZero"):
            for v in T5_VARIANTS:
                cell = f"{s}/{key}/{v}"
                vals = {}
                for mt in METRICS5:
                    if key == "CARZero":
                        src, path = "t27", ("metrics", s, v, "all", mt)
                    elif v == "TS":
                        src, path = "t28u", ("ts", s, key, "all", mt)
                    else:
                        src, path = "t26m", ("metrics", s, key, v, "all", mt)
                    vals[mt] = R.auto("T5", f"{cell}/{mt}", src, *path)
                name = key if key == "CARZero" else f"KAD {key}"
                rows.append([SITE_NAME[s], name, v + (" (new)" if v == "TS" and key != "CARZero" else "")]
                            + [frange(vals[mt]) for mt in METRICS5])
    T["T5"] = {"columns": ["Site", "Model", "Variant"] + [METRIC_NAME[m] for m in METRICS5], "rows": rows,
               "align": "lll" + "r" * 5, "long": True}

    # ---------------- T6 arm C vs arm A after calibration ----------------
    rows = []
    for s in SITES:
        for v in ("V0", "V7@25", "V9t@25", "V8@100"):
            ab = {}
            for key in ("A ens", "C ens"):
                path = ("metrics", s, key, v, "all", "ece") + (() if v == "V0" else ("mean",))
                ab[key] = R.v("T6", f"{s}/{key}/{v}/ece", "t26m", *path)
            rows.append([SITE_NAME[s], v, f3(ab["A ens"]), f3(ab["C ens"]), fs(ab["C ens"] - ab["A ens"])])
    T["T6"] = {"columns": ["Site", "Variant", "A ens ECE", "C ens ECE", "C - A"], "rows": rows}

    # ---------------- T7 CalibPrompt ----------------
    rows = []
    for s in SITES:
        for key in ("C ens", "A ens"):
            for k in ("25", "100"):
                cell = f"{s}/{key}/k{k}"
                if not R.has("t26a") or k not in get_path(R.js("t26a"), ["metrics", s, key]):
                    continue
                cp = {mt: R.v("T7", f"{cell}/CP/{mt}", "t26a", "metrics", s, key, k, "CP", "all", mt, "mean")
                      for mt in ("ece", "ace", "mce", "kde_ece")}
                cpd = R.v("T7", f"{cell}/CP-V0 auroc", "t26a", "cp_minus", s, key, k, "V0", "all", "auroc", "mean")
                cand = {}
                for meth in ("V7", "V8", "V9best"):
                    cand[meth] = R.v("T7", f"{cell}/{meth}/ece (best search)", "t26a", "metrics", s, key, k, meth,
                                     "all", "ece", "mean")
                best = min(cand, key=lambda x: cand[x])
                bv = {mt: (cand[best] if mt == "ece" else
                           R.v("T7", f"{cell}/{best}/{mt}", "t26a", "metrics", s, key, k, best, "all", mt, "mean"))
                      for mt in ("ece", "ace", "mce", "kde_ece")}
                v0a = R.v("T7", f"{cell}/V0 auroc", "t26a", "metrics", s, key, k, "V0", "all", "auroc", "mean")
                ba = R.v("T7", f"{cell}/{best} auroc", "t26a", "metrics", s, key, k, best, "all", "auroc", "mean")
                bname = best
                if best == "V9best":
                    bname = R.js("t26a")["v9_best"][s][k][key]
                rows.append([SITE_NAME[s], f"KAD {key}", k, *[f3(cp[m]) for m in ("ece", "ace", "mce", "kde_ece")],
                             fs(cpd), bname, *[f3(bv[m]) for m in ("ece", "ace", "mce", "kde_ece")], fs(ba - v0a)])
    T["T7"] = {"columns": ["Site", "Model", "k", "CP ECE", "CP ACE", "CP MCE", "CP KDE-ECE", "CP dAUROC",
                           "Best ours", "Best ECE", "Best ACE", "Best MCE", "Best KDE-ECE", "Best dAUROC"],
               "rows": rows, "align": "llr" + "r" * 5 + "l" + "r" * 5}

    # ---------------- F4 reliability bins ----------------
    f4d = {}
    if R.has("t28r"):
        rb = R.js("t28r")
        for s in ("nih", "padchest"):
            for m in ("KAD C ens", "CARZero"):
                for v in ("V0", "V7@25 draw 0", "V3"):
                    o = {}
                    for q in ("count", "mean_conf", "obs_freq"):
                        o[q] = [R.v("F4", f"{s}/{m}/{v}/{q}/bin{i}", "t28r", "bins", s, m, v, q, i)
                                for i in range(len(rb["bins"][s][m][v][q]))]
                    f4d.setdefault(s, {}).setdefault(m, {})[v] = o
    else:
        R.missing.add("t28r")
    F["F4"] = f4d
    return T, F


CAPTIONS = {
    "T1": ("Reproduction of the released zero-shot models. Macro AUROC of the released KAD_224 checkpoint and of "
           "CARZero on five external test sets against the values in CARZero Table 1; the 95% CI is the "
           "image-level bootstrap where one is stored."),
    "T2": ("Uncertainty-aware soft targets. Macro AUROC of the released model (R0) and of our retrained arms "
           "(A: uncertain labels as negative, B: ignored, C: soft target 0.5, C03: soft target 0.3; A and C are "
           "3-seed ensembles, B and C03 single seeds), with the paired-bootstrap 95% CI of C minus A."),
    "T3": ("Unsupervised label-shift estimators do not repair calibration. ECE of V0 (none), V3 (oracle prior), V1 "
           "(EM), V5 (BCTS + EM) and V6 (BBSE) with the mean absolute prior error and the number of collapsed "
           "class priors (below 0.001) over the classes with a MIMIC label."),
    "T4": ("Site-shift taxonomy. Oracle gain is ECE(V0) minus ECE(V3); k80 is the smallest label budget k at "
           "which the mean ECE over 50 draws reaches 80% of the oracle gain (none: never; n.d.: gain not "
           "positive)."),
    "T5": ("Main calibration results. Macro ECE, ACE, MCE (CP), KDE-ECE and Brier per site and model; "
           "stochastic variants give the mean and the 2.5 to 97.5% range over 50 label draws."),
    "T6": ("Arm C against arm A after calibration. Macro ECE of the A and C ensembles before (V0) and after few-"
           "label calibration (mean over 50 draws), with the difference C minus A."),
    "T7": ("CalibPrompt against our best few-label variant. Means over the 10 CalibPrompt draws of Task 26; the "
           "best variant is the one with the lowest mean ECE among V7, V8 and the better V9; dAUROC is the change "
           "against V0."),
}


def write_tables(T):
    d = OUT / "tables"
    for name, t in T.items():
        cap = CAPTIONS[name]
        for x in [cap, *t["columns"], *[c for r in t["rows"] for c in r]]:
            if EM_DASH in str(x):
                raise ValueError(f"em dash in {name}")
        f = d / f"{name}.csv"
        check_out(f)
        os.makedirs(d, exist_ok=True)
        with open(f, "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(t["columns"])
            w.writerows(t["rows"])
        tex = to_latex(t["columns"], t["rows"], cap, f"tab:{name.lower()}", t.get("align"), t.get("long", False),
                       "\\scriptsize" if len(t["columns"]) > 8 or t.get("long") else "\\small")
        f = d / f"{name}.tex"
        check_out(f)
        with open(f, "w", encoding="utf-8") as fh:
            fh.write(tex)


# ============================== Step 2: KAD V1 / V5 / V6 (and TS, reliability bins) ==============================

class Log:
    def __init__(self, tag):
        d = Path(P["physionet_logs"])
        os.makedirs(d, exist_ok=True)
        self.path = d / f"task28_{tag}_{datetime.datetime.now():%Y%m%d_%H%M%S}.log"
        self.fh = open(self.path, "a", encoding="utf-8", buffering=1)

    def info(self, msg):
        self.fh.write(f"{datetime.datetime.now():%H:%M:%S} {msg}\n")

    def summary(self, msg):
        self.info("SUMMARY " + msg)
        print(f"SUMMARY {msg}", file=sys.__stdout__, flush=True)


def _imports():
    sys.path.insert(0, str(REPO))
    sys.path.insert(1, str(REPO / "scripts"))
    import kadwrap  # noqa: F401  (first: offline env + stubs)
    import calibprompt_task26 as ct
    import carzero_calib_task27 as ccz
    import eval_calibration as ec
    import openi_task22 as op
    import padchest_task18 as t18
    import prior_shift_eval as pse
    import robust_prior_eval as rpe
    import site_calibration_task21 as sc
    return ct, ccz, ec, op, t18, pse, rpe, sc


def ts_job(job):
    # # temperature scaling on a test part: p = mean_s sigmoid(d_s / T_s) (Task 16 ensemble-after-T definition)
    ct, ccz, ec, op, t18, pse, rpe, sc = _imports()
    se = sc.SiteEval(job["lab"], job["cols"], job["groups"])
    p = job["p_ts"]
    per = ct.per_class(se, lambda c: p[:, c], ct.FULL_KEYS)
    return {"site": job["site"], "model": job["model"], "TS": ct.macros(se, per, ct.FULL_KEYS)}


def extras_wrap(job):
    ct, ccz, ec, op, t18, pse, rpe, sc = _imports()
    r = ccz.extras_job(job)
    r["model"] = job["model"]
    # # V0 point check against the Task 21 / 22 inputs
    se = sc.SiteEval(job["lab"], job["cols"], job["groups"])
    r["V0_check"] = ct.macros(se, ct.per_class(se, lambda c: job["p"][:, c], ("auroc", "ece")), ("auroc", "ece"))
    return r


def rel_job(job):
    ct, ccz, ec, op, t18, pse, rpe, sc = _imports()
    z, p, lab, labv, cols, pi_s, true = (job[k] for k in ("z", "p", "lab", "labv", "cols", "pi_s", "true"))
    idx = rpe.draw_indices(labv.shape[0], 25, 1)[0]                        # # draw 0 = default_rng(0)
    d7 = {c: pse.prior_shift_logit(float(pi_s[c]), rpe.laplace_prior(labv[idx, c])) for c in cols}
    d3 = {c: pse.prior_shift_logit(float(pi_s[c]), true[c]) for c in cols}
    out = {}
    for v, getp in (("V0", lambda c: p[:, c]), ("V7@25 draw 0", sc._getp_shift(z, d7)), ("V3", sc._getp_shift(z, d3))):
        ys, ps = [], []
        for c in cols:
            y = lab[:, c]
            m = pse.binary_mask(y)
            ys.append(y[m])
            ps.append(getp(c)[m])
        out[v] = reliability_bins(ys, ps)
    return {"site": job["site"], "model": job["model"], "bins": out}


def cmd_kadunsup(a, log):
    import multiprocessing as mp
    ct, ccz, ec, op, t18, pse, rpe, sc = _imports()
    from train_kad import QUERIES_41
    t_start = time.perf_counter()
    mimic_q = list(QUERIES_41)
    # # ---- Task 21 inputs, exactly as calibprompt_task26.t21_jobs builds them (PR kept for the MIMIC sources) ----
    orig = sc.out_root
    sc.out_root = lambda: KR / "task21_eval"
    try:
        runs, PR = sc.load_all()
    finally:
        sc.out_root = orig
    split = np.load(KR / "task21_eval" / "padchest_split.npz")["calibration_pool"]
    det10_pool = np.load(KR / "task21_eval" / "det10_nih_match.npz")["val5000_pool"]
    S = sc.site_data(PR, split, det10_pool)
    with open(SRC["t21"], encoding="utf-8") as fh:
        t21 = json.load(fh)
    with open(SRC["t22"], encoding="utf-8") as fh:
        t22 = json.load(fh)
    with open(SRC["t26m"], encoding="utf-8") as fh:
        t26 = json.load(fh)
    # # MIMIC test labels (41 columns): one array for every run (checked), rows in the order of every MIMIC set
    y_src = PR["A s0"]["mimic_test"]["labels"]
    for key in sc.SINGLE:
        assert np.array_equal(np.nan_to_num(PR[key]["mimic_test"]["labels"], nan=-9), np.nan_to_num(y_src, nan=-9))
    # # temperatures (Task 15 / 16, fitted on NIH val5000)
    Tm = {}
    for name, (_, mdir, label) in runs.items():
        with open(Path(mdir) / "metrics.json", encoding="utf-8") as fh:
            Tm[label] = float(json.load(fh)["temperature"]["T"])
    log.summary("temperatures: " + ", ".join(f"{k} {v:.3f}" for k, v in Tm.items()))

    def members(key):
        return [f"{key.split()[0]} s{sd}" for sd in pse.SEEDS] if key.endswith(" ens") else [key]

    def p_ts(PRx, key, setname, rows):
        p = np.mean([ec.sigmoid(PRx[k][setname]["d"] / Tm[k]) for k in members(key)], axis=0)
        return p if rows is None else p[rows]

    q193 = S["padchest"]["queries"]
    classes, _ = sc.det10_config()
    mimic_cols = {"padchest": dict(t18.seen_mapping(q193, mimic_q)),
                  "det10": {c: mimic_q.index(ccz.DET10_TO_MIMIC[cl]) for c, cl in enumerate(classes)
                            if ccz.DET10_TO_MIMIC[cl] is not None},
                  "openi": {c: j for c, j in pse.match_columns(list(op.Q_KAD), mimic_q) if j is not None}}
    ejobs, tjobs, rjobs, info = [], [], [], {}
    for site in ("nih", "chexpert", "padchest", "det10"):
        msel = {v: t21["m_selection"][v]["per_site"][site]["m"] for v in sc.PI0_VARIANTS}
        for key in KAD_MODELS:
            j = sc.model_site(PR, S, site, key)
            j["m_sel"] = msel
            tjobs.append({"site": site, "model": key, "lab": j["lab"], "cols": j["cols"], "groups": j["groups"],
                          "p_ts": p_ts(PR, key, S[site]["test"][0], S[site]["test"][1])})
            if site in UNSUP_SITES:
                zs, _ = rpe.model_inputs(PR, key, S[site]["src"])
                assert zs.shape[0] == y_src.shape[0] == sc.N_MIMIC_TEST
                ejobs.append({**j, "z_src": zs, "y_src": y_src, "mimic_cols": mimic_cols[site], "T": 1.0})
            if site in ("nih", "padchest") and key == "C ens":
                rjobs.append(dict(j))
        info[site] = {"pi_s_source": S[site]["src"], "n_test": int(S[site]["lab"].shape[0]),
                      "n_pool": int(S[site]["labv"].shape[0]),
                      "groups": {g: len(c) for g, c in S[site]["groups"].items()},
                      "unsup_classes": len([c for c in mimic_cols.get(site, {}) if c in S[site]["cols"]])}
    # # ---- Open-I inputs, exactly as calibprompt_task26.openi_jobs builds them ----
    oj, osp, _ = ct.openi_jobs()
    PRo = op.load_all()
    for key in KAD_MODELS:
        j = oj[("openi", key)]
        tjobs.append({"site": "openi", "model": key, "lab": j["lab"], "cols": j["cols"], "groups": j["groups"],
                      "p_ts": p_ts(PRo, key, "openi_kad", osp["te"])})
        zs, _ = rpe.model_inputs(PRo, key, "mimic_test_openi_kad")
        assert zs.shape[0] == y_src.shape[0]
        ejobs.append({**j, "z_src": zs, "y_src": y_src, "mimic_cols": mimic_cols["openi"], "T": 1.0})
    info["openi"] = {"pi_s_source": "mimic_test_openi_kad", "n_test": int(len(osp["te"])), "n_pool": int(len(osp["po"])),
                     "groups": {"all": len(osp["cols"])},
                     "unsup_classes": len([c for c in mimic_cols["openi"] if c in osp["cols"]])}
    for s in UNSUP_SITES:
        log.summary(f"{s}: test {info[s]['n_test']}, pool {info[s]['n_pool']}, groups {info[s]['groups']}, V1/V5/V6 "
                    f"classes {info[s]['unsup_classes']}, pi_s from the site's MIMIC query set")
    # # CARZero sites for the reliability bins (Task 27 construction)
    CZ = ccz.load_cz()
    CS = ccz.build_sites(CZ)
    for s in ("nih", "padchest"):
        rjobs.append({**{k: v for k, v in CS[s].items() if k not in ("z_src", "y_src")}, "model": "CARZero"})
    del CZ
    procs = max(1, int(a.procs))
    with mp.Pool(procs, maxtasksperchild=2) as pool:
        ar_t = pool.map_async(ts_job, tjobs, chunksize=1)
        ar_r = pool.map_async(rel_job, rjobs, chunksize=1)
        extra = {(r["site"], r["model"]): r for r in pool.imap_unordered(extras_wrap, ejobs)}
        tsr = {(r["site"], r["model"]): r for r in ar_t.get()}
        rel = {(r["site"], r["model"]): r for r in ar_r.get()}
    # # ---- assemble ----
    res = {"definitions": {
        "V1": "EM prior adaptation (prior_shift_eval.em_prior) with pi_s = mean p on MIMIC test with the site's query "
              "set (Task 21 / 22 inputs)",
        "V5": "BCTS on MIMIC test (robust_prior_eval.bcts_source, binary entries) + EM",
        "V6": "BBSE (robust_prior_eval.bbse_prior) at calibrated p >= 0.5; undefined -> pi_s, clipped counted",
        "collapsed": "estimated prior < 0.001", "macro": "classes without a MIMIC label keep V0 inside the macro",
        "TS": "new: p = mean over seeds of sigmoid(d_s / T_s), T_s fitted on NIH val5000 (Tasks 15 / 16)",
        "job": "carzero_calib_task27.extras_job, unchanged"},
        "models": list(KAD_MODELS), "temperatures": Tm, "sites": info, "results": {}, "ts": {}}
    inv, chk = 0.0, 0.0
    for (s, key), r in sorted(extra.items()):
        G = list(S[s]["groups"]) if s != "openi" else ["all"]
        o = {v: ccz._g(r[v], G, ct.FULL_KEYS) for v in ("V1", "V5", "V6")}
        for v in ("V1", "V5", "V6"):
            o[f"{v}_prior"] = r[f"{v}_prior"]
        o["bcts"] = r["bcts"]
        o["unsup_classes"] = r["unsup_classes"]
        o["invariance"] = r["invariance"]
        v0c = ccz._g(r["V0_check"], G, ("auroc", "ece"))
        ref = t26["metrics"][s][key]["V0"]["all"]
        d = max(abs(v0c["all"]["ece"] - ref["ece"]), abs(v0c["all"]["auroc"] - ref["auroc"]))
        o["V0_check_vs_task26_max_abs"] = d
        chk = max(chk, d)
        inv = max(inv, r["invariance"]["max_abs_auroc_diff"])
        res["results"].setdefault(s, {})[key] = o
        g = "seen" if s == "padchest" else "all"
        log.summary(f"{s} {key} ({g}): V0 ECE {v0c[g]['ece']:.4f} | " + " | ".join(
            f"{v} ECE {o[v][g]['ece']:.4f} prior err {o[f'{v}_prior']['prior_err']:.4f} collapsed "
            f"{o[f'{v}_prior']['collapsed']}/{o[f'{v}_prior']['of']}" for v in ("V1", "V5", "V6"))
            + f" | V6 clipped {o['V6_prior']['n_clipped']} undefined {o['V6_prior']['n_undefined']}")
    for (s, key), r in sorted(tsr.items()):
        G = list(S[s]["groups"]) if s != "openi" else ["all"]
        res["ts"].setdefault(s, {})[key] = ccz._g(r["TS"], G, ct.FULL_KEYS)
    log.summary("TS ECE (new, test parts): " + "; ".join(
        f"{s} " + ", ".join(f"{k} {res['ts'][s][k]['all']['ece']:.4f}" for k in KAD_MODELS) for s in SITES))
    res["auroc_invariance_max_abs_diff"] = inv
    res["check_V0_vs_task26_max_abs_diff"] = chk
    log.summary(f"AUROC invariance (V1, V3, V5, V6, V9t@0) max |dAUROC| = {inv:.3e}; V0 check vs Task 26 max |diff| "
                f"= {chk:.3e}")
    res["seconds"] = time.perf_counter() - t_start
    write_json(OUT / "kad_unsup_extra.json", res)
    rb = {"n_bins": N_BINS, "k": 25, "draw": 0, "pooled": "over the evaluated classes (binary entries)",
          "bins": {}}
    for (s, m), r in rel.items():
        rb["bins"].setdefault(s, {})["KAD C ens" if m == "C ens" else m] = r["bins"]
    write_json(OUT / "reliability_bins.json", rb)
    log.summary(f"written kad_unsup_extra.json and reliability_bins.json; {res['seconds'] / 60:.1f} min")
    return 0 if inv == 0.0 else 2


# ============================== index / tables / figures / check ==============================

def cmd_index(a):
    R = Reg()
    T, F = build(R)
    R.write_csv(OUT / "provenance.csv")
    write_json(OUT / "figure_data.json", F)
    print(f"SUMMARY provenance rows {len(R.rows)} (literature {sum(1 for r in R.rows if r[3].startswith('literature'))});"
          f" missing sources: {sorted(R.missing) or 'none'}")
    return 0


def cmd_tables(a):
    R = Reg()
    T, F = build(R)
    write_tables(T)
    print("SUMMARY tables written: " + ", ".join(f"{k} ({len(t['rows'])} rows)" for k, t in T.items()))
    return 0


OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
      "blue": "#0072B2", "verm": "#D55E00", "purple": "#CC79A7", "grey": "#999999"}
VCOL = {"V7": OI["blue"], "V9t": OI["green"], "V9s": OI["purple"], "V8": OI["verm"]}


def cmd_figures(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
                         "legend.fontsize": 6, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.6,
                         "lines.linewidth": 1.0})
    with open(OUT / "figure_data.json", encoding="utf-8") as fh:
        F = json.load(fh)
    d = OUT / "figures"
    os.makedirs(d, exist_ok=True)
    written = []

    def save(fig, name):
        for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
            f = d / f"{name}.{ext}"
            check_out(f)
            fig.savefig(f, bbox_inches="tight", **kw)
        plt.close(fig)
        written.append(name)

    def panel_label(ax, text):
        ax.text(0.03, 0.97, text, transform=ax.transAxes, va="top", ha="left", fontsize=7, fontweight="bold")

    # ---------------- F1 ----------------
    fig, axs = plt.subplots(2, 5, figsize=(7.1, 3.4), sharex=True)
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
            panel_label(ax, f"{SITE_NAME[s]}")
            if j == 0:
                ax.set_ylabel(f"{m}\nECE (probability)")
            if i == 1:
                ax.set_xlabel("k (labelled images)")
        top = max(lo_hi) * 1.3
        for i in range(2):
            axs[i, j].set_ylim(0, top)
    h, lab = axs[1, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "F1_label_budget_curves")

    # ---------------- F2 ----------------
    fig, axs = plt.subplots(1, 5, figsize=(7.1, 2.0), sharey=True)
    YL = (-100, 130)
    for j, s in enumerate(SITES):
        ax = axs[j]
        for m, ls in (("KAD C ens", "-"), ("CARZero", "--")):
            o = F["F2"][s][m]
            if not o["defined"]:
                ax.text(0.97, 0.06, f"{m}: oracle gain <= 0,\nshare not defined", transform=ax.transAxes,
                        ha="right", va="bottom", fontsize=5.5)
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
        ax.set_ylim(*YL)
        ax.set_xlabel("k (labelled images)")
        panel_label(ax, SITE_NAME[s])
    axs[0].set_ylabel("Share of oracle gain (%)")
    h, lab = [], []
    for ax in axs:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in lab:
                h.append(hh)
                lab.append(ll)
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, "F2_oracle_gain_share")

    # ---------------- F3 ----------------
    fig, axs = plt.subplots(3, 1, figsize=(3.5, 4.2), sharex=True)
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
                ax.text(xx, (0 if np.isnan(vv) else vv) + 2, ll, ha="center", va="bottom", fontsize=4.8)
        ax.set_ylim(0, 112)
        ax.set_ylabel(f"{v}: collapsed (%)")
        panel_label(ax, {"V1": "V1 EM", "V5": "V5 BCTS+EM", "V6": "V6 BBSE"}[v])
    axs[-1].set_xticks(x)
    axs[-1].set_xticklabels([SITE_NAME[s] for s in SITES], rotation=20)
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, "F3_prior_collapse")

    # ---------------- F4 ----------------
    if F.get("F4"):
        fig, axs = plt.subplots(2, 4, figsize=(7.1, 3.0), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
        cols = [("nih", "KAD C ens"), ("nih", "CARZero"), ("padchest", "KAD C ens"), ("padchest", "CARZero")]
        vc = {"V0": OI["black"], "V7@25 draw 0": OI["blue"], "V3": OI["orange"]}
        vl = {"V0": "V0 (none)", "V7@25 draw 0": "V7, k = 25 (draw 0)", "V3": "V3 (oracle prior)"}
        centers = (np.arange(N_BINS) + 0.5) / N_BINS
        for j, (s, m) in enumerate(cols):
            ax, hx = axs[0, j], axs[1, j]
            ax.plot([0, 1], [0, 1], color=OI["grey"], lw=0.6)
            for v in ("V0", "V7@25 draw 0", "V3"):
                o = F["F4"][s][m][v]
                ok = [i for i in range(N_BINS) if o["count"][i] >= REL_MIN_COUNT]
                ax.plot([o["mean_conf"][i] for i in ok], [o["obs_freq"][i] for i in ok], color=vc[v], marker="o",
                        ms=2, label=vl[v])
                hx.step(centers, np.maximum(o["count"], 0.5), where="mid", color=vc[v], lw=0.8)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_aspect("auto")
            panel_label(ax, f"{SITE_NAME[s]}, {m}")
            hx.set_yscale("log")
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
    print(f"SUMMARY figures written: {', '.join(written)} (pdf + png 300 dpi)")
    return 0


def cmd_check(a):
    f = OUT / "provenance.csv"
    checked, lit, bad = check_provenance(f)
    print(f"SUMMARY provenance: {checked} JSON-sourced rows re-read, {len(bad)} differ (tolerance 1e-9); "
          f"{lit} literature or derived rows (paper values; F3 / F5 rows that repeat T3 / T2 cells)")
    R = Reg()
    fails = []
    for name, s, path, want in ANCHORS:
        got = get_path(R.js(s), path)
        ok = round(got, 4) == want
        print(f"SUMMARY anchor {name}: {got:.4f} (expected {want:.4f}) {'pass' if ok else 'FAIL'}")
        if not ok:
            fails.append(name)
    # # text checks: no em dash in tables or figure data; every asset file present
    em = []
    for p in sorted((OUT / "tables").glob("*")) + [OUT / "figure_data.json"]:
        if EM_DASH in p.read_text(encoding="utf-8"):
            em.append(p.name)
    need = [OUT / "tables" / f"T{i}.{e}" for i in range(1, 8) for e in ("csv", "tex")]
    need += [OUT / "figures" / f"{n}.{e}" for n in ("F1_label_budget_curves", "F2_oracle_gain_share",
                                                     "F3_prior_collapse", "F4_reliability", "F5_c_minus_a_auroc")
             for e in ("pdf", "png")]
    miss = [p.name for p in need if not p.is_file()]
    print(f"SUMMARY em dash found in: {em or 'none'}; missing asset files: {miss or 'none'}")
    if fails:
        print(f"SUMMARY ANCHORS FAILED: {fails}")
        return 3
    if bad:
        print(f"SUMMARY PROVENANCE MISMATCH in {len(bad)} rows; first: {bad[:5]}")
        return 4
    return 0 if not em and not miss else 5


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("kadunsup")
    p.add_argument("--procs", type=int, default=4)
    for c in ("index", "tables", "figures", "check"):
        sub.add_parser(c)
    a = ap.parse_args(argv)
    if a.cmd == "kadunsup":
        log = Log(a.cmd)
        try:
            return cmd_kadunsup(a, log)
        except Exception as err:  # noqa: BLE001
            log.info(traceback.format_exc())
            print(f"SUMMARY FAILED kadunsup: {type(err).__name__}", file=sys.__stdout__, flush=True)
            return 1
    return {"index": cmd_index, "tables": cmd_tables, "figures": cmd_figures, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
