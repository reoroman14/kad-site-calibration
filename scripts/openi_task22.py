# Task 22: Open-I (Indiana University chest X-ray collection) with the CARZero 18-class protocol: label CSV, zero-shot
# evaluation of the 8 checkpoints, and few-label site calibration (Task 21 estimators and code).
#
# Protocol (CARZero, CVPR 2024, inference.py tripple_openi_rusult_merge; labels parsed as in TorchXRayVision
# Openi_Dataset; reused by RadZero, GLINT, CoNNS, SentZero):
#   one row per <parentImage> of every XML report (all views, 7,470 images of 3,851 reports); every image gets its
#   report's labels; labels_automatic = "|".join(np.unique([t.lower() for t in MeSH/automatic])); class k is positive
#   iff labels_automatic contains the lower-cased class keyword or one of its synonyms (plain substring match, the
#   pandas str.contains of CARZero); missing automatic terms -> no class positive. 18 classes (No_Finding not scored).
#
# Subcommands
#   labels   parse the XML reports (read only), build the label CSV (KadCsvDataset layout: path, uid, no_finding, 18
#            classes) under <openi>\derived, compare it with CARZero's public custom.csv (--reference, aggregates only),
#            and write the report-wise split (seed 0: 20 % of reports -> calibration pool) under task22_eval.
#   predict  8 checkpoints, fp16, Tasks 15/16 forward pass and eval transform (square Resize 224): Open-I with the
#            KAD-style query set and with CARZero's prompt texts (sensitivity), MIMIC official test with the KAD-style
#            set (pi_s; TQN outputs depend on the query set).
#   analyze  zero-shot table on all 7,470 images, C - A AUROC bootstrap, and Task 21's V0 / V3 / V7 / V8 / V9 on the
#            80 % test part with m chosen leave-one-site-out from the Task 21 sites only.
#
# DATA PROTECTION: console = SUMMARY lines with aggregates only. Per-image files only under <openi>\derived and
# <kad_runs>\task22_eval. The originals (NLMCXR_png, NLMCXR_reports) are opened read only.
#
# Usage: python -I scripts/openi_task22.py {labels|predict|analyze} [options]
import argparse
import datetime
import json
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
import site_calibration_task21 as sc  # noqa: E402
from kadwrap.paths import P, REPO_ROOT, is_inside  # noqa: E402

# # CARZero class order (inference.py lines 41-67), No_Finding last and dropped
CLASSES = ["Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia", "Pneumothorax",
           "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia", "Fracture", "Opacity", "Lesion",
           "Calcified Granuloma", "Granuloma"]
SYNONYMS = {"Pleural_Thickening": ["pleural thickening"], "Infiltration": ["Infiltrate"], "Atelectasis": ["Atelectases"]}
# # KAD-style queries: KAD's ChestX-ray14 test wording (test_chestxray14.py:105) for the 13 NIH classes, KAD training
# # query terms (QUERIES_41) for fracture / opacity / lesion, the plain class name for the two granuloma classes
Q_KAD = ["atelectasis", "cardiomegaly", "pleural effusion", "infiltration", "lung mass", "lung nodule", "pneumonia",
         "pneumothorax", "edema", "emphysema", "fibrosis", "pleural thicken", "hernia", "fracture", "opacity", "lesion",
         "calcified granuloma", "granuloma"]
# # CARZero's prompt file openi_multi_label_text.json (verbatim), same class order
Q_CARZERO = ["There is Atelectasis", "There is Cardiomegaly", "There is Pleural Effusion", "There is Lung Infiltration",
             "There is Pulmonary Mass", "There is Lung Nodule", "There is Pneumonia", "There is Pneumothorax",
             "There is Pulmonary Edema", "There is Pulmonary Emphysema", "There is Pulmonary Fibrosis",
             "There is Pleural Thickening", "There is Hernia", "There is Bone Fracture", "There is Lung Opacity",
             "There is Abnormal Lesion", "There is Calcified Granuloma", "There is Lung Granuloma"]
QUOTED_R0 = 0.807
CAL_SHARE, SPLIT_SEED = 0.2, 0
N_PNG, N_XML = 7470, 3955
SITE = "openi"


def summary(msg):
    print(f"SUMMARY {msg}", file=sys.__stdout__, flush=True)


def out_root():
    return Path(P["kad_runs"]) / "task22_eval"


def derived_dir():
    return Path(P["openi"]) / "derived"


def label_csv():
    return derived_dir() / "openi_carzero18_all.csv"


def check_out(path):
    ok = any(is_inside(path, r) for r in (out_root(), derived_dir()))
    if not ok or is_inside(path, REPO_ROOT):
        raise ValueError("refusing to write outside task22_eval and <openi>\\derived")


# # Task 21's bootstrap guards its temporary folder with its own out_root(); point that guard at task22_eval
# # (a runtime attribute of the imported module, the Task 21 file itself is unchanged)
sc.out_root = out_root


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
        self.path = Path(log_dir) / f"task22_{tag}_{datetime.datetime.now():%Y%m%d_%H%M%S}.log"
        self.fh = open(self.path, "a", encoding="utf-8", buffering=1)

    def summary(self, msg):
        self.info("SUMMARY " + msg)
        summary(msg)


# ============================== protocol (pure; tested on synthetic XML) ==============================

def parse_report(path):
    # # TorchXRayVision Openi_Dataset parsing (datasets.py lines 1291-1310): uid, image ids, joined MeSH strings
    import xml.etree.ElementTree as ET
    root = ET.parse(path).getroot()
    uid = root.find("uId").attrib["id"]
    major = "|".join(np.unique([n.text.lower() for n in root.findall(".//MeSH/major")]))
    auto = "|".join(np.unique([n.text.lower() for n in root.findall(".//MeSH/automatic")]))
    images = [n.attrib["id"] for n in root.findall(".//parentImage")]
    return uid, images, major, auto


def label_vector(labels_automatic):
    # # CARZero: str.contains(class.lower()) | str.contains(synonym.lower()); NaN -> "-1" (no class matches)
    s = labels_automatic if isinstance(labels_automatic, str) and labels_automatic != "" else "-1"
    out = []
    for c in CLASSES:
        hit = c.lower() in s
        for syn in SYNONYMS.get(c, []):
            hit = hit or syn.lower() in s
        out.append(1 if hit else 0)
    return out


def report_cluster_auroc_diff(labels, probs, groups, n_boot, seed):
    # # probs in sc.BOOT_MODELS order; resample reports (clusters) with replacement, default_rng(seed); per resample
    # # macro AUROC over the classes with both values; returns C - A per pair as diff_summary
    uniq, inv = np.unique(np.asarray(groups), return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(uniq))]
    rng = np.random.default_rng(seed)
    K = labels.shape[1]

    def macro(idx):
        out = []
        for p in probs:
            v = [ec.auroc(labels[idx, c], p[idx, c]) for c in range(K) if 0 < labels[idx, c].sum() < len(idx)]
            out.append(float(np.mean(v)))
        return np.array(out)
    point = macro(np.arange(len(labels)))
    boot = np.empty((n_boot, len(probs)))
    for b in range(n_boot):
        boot[b] = macro(np.concatenate([members[g] for g in rng.integers(0, len(uniq), len(uniq))]))
    ix = {k: i for i, k in enumerate(sc.BOOT_MODELS)}
    return {pname: sc.diff_summary(boot[:, ix[kc]] - boot[:, ix[ka]], point[ix[kc]] - point[ix[ka]])
            for pname, ka, kc in sc.PAIRS}


# ============================== labels ==============================

def cmd_labels(a, log):
    import pandas as pd
    xml_dir, png_dir = Path(P["openi"]) / "NLMCXR_reports", Path(P["openi"]) / "NLMCXR_png"
    xmls = sorted(os.listdir(xml_dir))
    pngs = set(os.listdir(png_dir))
    n_xml = sum(x.lower().endswith(".xml") for x in xmls)
    n_png = sum(x.lower().endswith(".png") for x in pngs)
    rows, n_img_per = [], {}
    fails = 0
    for x in xmls:
        try:
            uid, images, major, auto = parse_report(xml_dir / x)
        except Exception:  # noqa: BLE001
            fails += 1
            continue
        n_img_per[len(images)] = n_img_per.get(len(images), 0) + 1
        for im in images:
            rows.append({"path": str(png_dir / f"{im}.png"), "uid": uid, "file_name": f"{im}.png",
                         "labels_major": major, "labels_automatic": auto})
    df = pd.DataFrame(rows)
    missing = int((~df["file_name"].isin(pngs)).sum())
    lab = np.array([label_vector(s) for s in df["labels_automatic"]], dtype=np.int64)
    nofind = (lab.sum(axis=1) == 0).astype(int)
    copy = {"png_files": n_png, "xml_files": n_xml, "expected": {"png": N_PNG, "xml": N_XML},
            "xml_parse_failures": fails, "images_per_report": {str(k): v for k, v in sorted(n_img_per.items())},
            "reports_with_images": int(sum(v for k, v in n_img_per.items() if k > 0)),
            "image_rows": len(df), "unique_images": int(df["file_name"].nunique()),
            "referenced_png_missing": missing, "png_not_referenced": len(pngs - set(df["file_name"])),
            "decode_failures": a.decode_failures}
    log.summary(f"copy: {n_png} PNG (expected {N_PNG}), {n_xml} XML (expected {N_XML}); parse failures {fails}; "
                f"reports with images {copy['reports_with_images']}; image rows {len(df)}; referenced PNG missing "
                f"{missing}; PNG not referenced {copy['png_not_referenced']}")
    # # comparison with CARZero's public custom.csv (aggregates only)
    cmp = None
    if a.reference:
        import re
        ref = pd.read_csv(a.reference)
        ref_lab = np.array([label_vector(s) for s in ref["labels_automatic"]], dtype=np.int64)
        # # CARZero's file names drop an inner "_<n>" after "CXR<id>" for a few images: compare on the normalised key
        norm = lambda s: re.sub(r"^(CXR\d+)_\d+_IM", r"\1_IM", s)  # noqa: E731
        mine = df.assign(key=df["file_name"].map(norm)).set_index("key")
        same_files = set(ref["file_name"]) == set(mine.index) and mine.index.is_unique
        r = ref.set_index("file_name").loc[mine.index] if same_files else None
        cmp = {"reference_rows": len(ref), "same_image_set": bool(same_files),
               "names_differing_before_normalising": int((~df["file_name"].isin(set(ref["file_name"]))).sum()),
               "same_row_order_as_reference": bool(same_files and list(mine.index) == list(ref["file_name"]))}
        if same_files:
            fill = lambda s: s.fillna("")  # noqa: E731
            cmp.update({
                "uid_equal": int((r["uid"].astype(str) == mine["uid"].astype(str)).sum()),
                "labels_automatic_equal": int((fill(r["labels_automatic"]) == fill(mine["labels_automatic"])).sum()),
                "labels_major_equal": int((fill(r["labels_major"]) == fill(mine["labels_major"])).sum()),
                "label_matrix_equal_rows": int((np.array([label_vector(s) for s in r["labels_automatic"]]) ==
                                                lab).all(axis=1).sum()),
                "reference_positives_per_class": dict(zip(CLASSES, ref_lab.sum(axis=0).tolist()))})
        log.summary(f"reference custom.csv: {len(ref)} rows; same image set {same_files} ({cmp['names_differing_before_normalising']} names differ before normalising; same row order {cmp['same_row_order_as_reference']}); equal uid / automatic / major "
                    f"/ 18-class rows: {cmp.get('uid_equal')} / {cmp.get('labels_automatic_equal')} / "
                    f"{cmp.get('labels_major_equal')} / {cmp.get('label_matrix_equal_rows')} of {len(df)}")
    out = pd.concat([df[["path", "uid"]], pd.DataFrame({"no_finding": nofind}),
                     pd.DataFrame(lab, columns=CLASSES)], axis=1)
    check_out(label_csv())
    os.makedirs(derived_dir(), exist_ok=True)
    out.to_csv(label_csv(), index=False)
    # # report-wise split (one report = one study; no patient IDs exist)
    cal = sc.patient_split(df["uid"].tolist(), CAL_SHARE, SPLIT_SEED)
    save_npz(out_root() / "openi_split.npz", calibration_pool=cal)
    per = lab.sum(axis=0)
    rep = df.assign(**{c: lab[:, i] for i, c in enumerate(CLASSES)}).groupby("uid")[CLASSES].max().sum(axis=0)
    res = {"copy": copy, "reference_check": cmp, "classes": CLASSES, "queries_kad": Q_KAD, "queries_carzero": Q_CARZERO,
           "positives_images": dict(zip(CLASSES, per.tolist())), "positives_reports": rep.astype(int).to_dict(),
           "images_with_no_class": int(nofind.sum()), "images_with_any_class": int((1 - nofind).sum()),
           "empty_automatic_images": int((df["labels_automatic"] == "").sum()),
           "split": {"rule": f"report-wise; sorted unique uids permuted with default_rng({SPLIT_SEED}); first "
                             f"round({CAL_SHARE} x n_reports) -> calibration pool"}}
    for name, m in (("calibration_pool", cal), ("test_part", ~cal)):
        res["split"][name] = {"images": int(m.sum()), "reports": int(df.loc[m, "uid"].nunique()),
                              "positives": dict(zip(CLASSES, lab[m].sum(axis=0).tolist()))}
    write_json(derived_dir() / "openi_carzero18_counts.json", res)
    write_json(out_root() / "openi_labels_summary.json", res)
    log.summary("positives per class (images): " + ", ".join(f"{c} {v}" for c, v in zip(CLASSES, per.tolist()))
                + f"; images with no class {int(nofind.sum())}")
    for name in ("calibration_pool", "test_part"):
        s = res["split"][name]
        log.summary(f"split {name}: {s['images']} images, {s['reports']} reports; classes with 0 positives "
                    f"{sum(v == 0 for v in s['positives'].values())}; min positives {min(s['positives'].values())}")
    return 0


# ============================== predict ==============================

def cmd_predict(a, log):
    import torch
    from kadwrap.datasets import KadCsvDataset, eval_transform
    device = torch.device("cuda")
    logs = os.path.join(P["openi"], "_logs")
    ds_o = KadCsvDataset(str(label_csv()), 224, logs, label_start=3, transform=eval_transform(224))
    assert ds_o.label_names == CLASSES and len(ds_o) == N_PNG
    mimic_csv = os.path.join(P["kad_build"], "v2_testsplit", "fg_radgraph_metric.csv")
    ds_m = KadCsvDataset(mimic_csv, 224, P["physionet_logs"], label_start=1, transform=eval_transform(224))
    assert len(ds_m) == sc.N_MIMIC_TEST
    runs = t18.run_table()
    for name in a.runs:
        ckpt, mdir, label = runs[name]
        od = out_root() / name
        outs = [od / f"pred_{s}.npz" for s in ("openi_kad", "openi_carzero", "mimic_test_openi_kad")]
        if all(o.is_file() for o in outs) and not a.overwrite:
            log.summary(f"predict [{label}]: outputs exist, skipped")
            continue
        t0 = time.perf_counter()
        models, tok, _ = ec.load_models(str(ckpt), device)
        ro, so = sc.predict_multi(models, tok, ds_o, {"kad": Q_KAD, "carzero": Q_CARZERO}, device, a.batch_size,
                                  a.num_workers)
        rm, sm = sc.predict_multi(models, tok, ds_m, {"kad": Q_KAD}, device, a.batch_size, a.num_workers)
        for path, d, labels, q in ((outs[0], ro["kad"], ds_o.labels, Q_KAD), (outs[1], ro["carzero"], ds_o.labels,
                                                                               Q_CARZERO),
                                   (outs[2], rm["kad"], np.zeros((len(ds_m), 0)), Q_KAD)):
            save_npz(path, d=d.astype(np.float32), labels=np.asarray(labels).astype(np.int8), queries=np.array(q),
                     uncertain=np.array(False))
        auc = {k: float(np.mean([ec.auroc(ds_o.labels[:, c], ec.sigmoid(ro[k][:, c])) for c in range(len(CLASSES))]))
               for k in ro}
        log.summary(f"predict [{label}]: Open-I {len(ds_o) / so:.0f} img/s, MIMIC {len(ds_m) / sm:.0f} img/s; macro "
                    f"AUROC all 7,470: KAD-style {auc['kad']:.4f}, CARZero prompts {auc['carzero']:.4f}; "
                    f"{time.perf_counter() - t0:.0f} s")
        del models
        torch.cuda.empty_cache()
    return 0


# ============================== analyze ==============================

def load_all():
    runs = t18.run_table()
    PR = {}
    for name, (_, _, label) in runs.items():
        pr = ec.load_preds(out_root() / name)
        PR[label] = pr
    return PR


def cmd_analyze(a, log):
    import multiprocessing as mp
    t_start = time.perf_counter()
    PR = load_all()
    ref = PR["A s0"]
    for key in sc.SINGLE:
        for s in ref:
            assert np.array_equal(PR[key][s]["labels"], ref[s]["labels"]) and PR[key][s]["queries"] == ref[s]["queries"]
    lab_all = ref["openi_kad"]["labels"]
    K = lab_all.shape[1]
    res = {"classes": CLASSES, "queries_kad": Q_KAD, "queries_carzero": Q_CARZERO, "quoted_kad_openi": QUOTED_R0}

    # # ---------- 1. zero-shot on all 7,470 images ----------
    allc = list(range(K))
    se = sc.SiteEval(lab_all, allc, {"all": allc})
    res["zero_shot"] = {}
    for qs in ("openi_kad", "openi_carzero"):
        for key in sc.MODELS:
            _, p = rpe.model_inputs(PR, key, qs)
            per = se.per_class(lambda c: p[:, c], sc.BKEYS)
            res["zero_shot"].setdefault(qs, {})[key] = {
                **{k: float(np.mean([per[c][j] for c in allc])) for j, k in enumerate(sc.BKEYS)},
                "per_class_auroc": {CLASSES[c]: per[c][0] for c in allc}}
    from sklearn.metrics import roc_auc_score
    _, p0 = rpe.model_inputs(PR, "R0", "openi_kad")
    res["sklearn_macro_R0"] = float(roc_auc_score(lab_all, p0, average="macro"))
    z = res["zero_shot"]["openi_kad"]
    log.summary(f"zero-shot all 7,470 (KAD-style queries): R0 AUROC {z['R0']['auroc']:.4f} (quoted {QUOTED_R0}; sklearn "
                f"macro {res['sklearn_macro_R0']:.4f}); " + ", ".join(f"{k} {z[k]['auroc']:.4f}" for k in sc.MODELS[1:]))
    zc = res["zero_shot"]["openi_carzero"]
    log.summary("zero-shot with CARZero prompts: " + ", ".join(f"{k} {zc[k]['auroc']:.4f}" for k in sc.MODELS))
    # # C - A AUROC bootstrap on all 7,470 (V0, image resamples as Task 16)
    probs = [rpe.model_inputs(PR, k, "openi_kad")[1] for k in sc.BOOT_MODELS]
    tmp = out_root() / "_boot_tmp_zs"
    boot, point = sc.grouped_bootstrap(lab_all, probs, [("auroc", "ece", "brier", "aurc")] * len(probs), [allc],
                                       a.n_boot, a.seed, a.procs, tmp)
    shutil.rmtree(tmp, ignore_errors=True)
    ix = {k: i for i, k in enumerate(sc.BOOT_MODELS)}
    res["zero_shot_bootstrap"] = {}
    for pname, ka, kc in sc.PAIRS:
        res["zero_shot_bootstrap"][pname] = {
            m: sc.diff_summary(boot[:, ix[kc], 0, j] - boot[:, ix[ka], 0, j], point[ix[kc], 0, j] - point[ix[ka], 0, j])
            for j, m in enumerate(sc.BKEYS)}
    log.summary("zero-shot C - A AUROC (bootstrap, all 7,470): " + ", ".join(
        f"{p} {r['auroc']['mean']:+.4f} [{r['auroc']['ci95'][0]:+.4f}, {r['auroc']['ci95'][1]:+.4f}]"
        for p, r in res["zero_shot_bootstrap"].items()))
    # # sensitivity: report-clustered bootstrap (images of one report share labels), AUROC only
    import pandas as pd
    uids = pd.read_csv(label_csv(), usecols=["uid"])["uid"].astype(str).to_numpy()
    res["zero_shot_bootstrap_report_clustered"] = report_cluster_auroc_diff(lab_all, probs, uids, a.n_boot, a.seed)
    log.summary("zero-shot C - A AUROC (report-clustered bootstrap): " + ", ".join(
        f"{p} {r['mean']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]"
        for p, r in res["zero_shot_bootstrap_report_clustered"].items()))

    # # ---------- 2. few-label calibration on the 80 % test part ----------
    cal = np.load(out_root() / "openi_split.npz")["calibration_pool"]
    te, po = np.where(~cal)[0], np.where(cal)[0]
    lab, labv = lab_all[te], lab_all[po]
    cols = [c for c in range(K) if 0 < lab[:, c].sum() < len(lab)]
    t21 = json.load(open(Path(P["kad_runs"]) / "task21_eval" / "task21_analysis.json", encoding="utf-8"))
    msel, res["m_selection"] = {}, {}
    for v in sc.PI0_VARIANTS:
        crit = t21["m_selection"][v]["criterion_per_site"]
        assert set(crit) == set(sc.SITES) and SITE not in crit
        m, scores = sc.select_m(crit, SITE)
        msel[v] = m
        res["m_selection"][v] = {"m": m, "scores_over_grid": scores, "grid": list(sc.M_GRID),
                                 "sites_used": list(crit)}
    log.summary(f"Open-I split: test part {len(te)} images, pool {len(po)}; classes evaluated {len(cols)} of {K}; m "
                f"from the Task 21 sites only: V9t {msel['V9t']}, V9s {msel['V9s']}")
    jobs = []
    for key in sc.MODELS:
        zt, pt = rpe.model_inputs(PR, key, "openi_kad")
        _, ps = rpe.model_inputs(PR, key, "mimic_test_openi_kad")
        jobs.append({"site": SITE, "model": key, "z": zt[te], "p": pt[te], "lab": lab, "zv": zt[po], "labv": labv,
                     "pi_s": ps.mean(axis=0), "pi0": pt[te].mean(axis=0),
                     "true": {c: pse.prevalence(lab, c)[0] for c in cols}, "cols": cols, "groups": {"all": cols},
                     "n_draws": sc.N_DRAWS, "mode": "full", "m_sel": msel})
    with mp.Pool(min(a.procs, len(jobs))) as pool:
        full = {r["model"]: r for r in pool.imap_unordered(sc.site_job, jobs)}
    G = ["all"]
    res["calibration"] = {"n_test": int(len(te)), "n_pool": int(len(po)), "classes_evaluated": [CLASSES[c] for c in cols],
                          "pool_vs_test_prevalence_abs_diff_macro": float(np.mean(
                              [abs(labv[:, c].mean() - lab[:, c].mean()) for c in cols])),
                          "metrics": {}, "prior_error": {}, "gain_share": {}, "c_minus_a": {}}
    inv = 0.0
    for key in sc.MODELS:
        r = full[key]
        out = {"V0": sc._mac(r["V0"], G, sc.BKEYS), "V3": sc._mac(r["V3"], G, sc.BKEYS),
               "V9t@0": sc._mac(r["V9t@0"]["macros"], G, sc.VKEYS)}
        pe = {"V9t@0": r["V9t@0"]["prior_err"]}
        for k in sc.KS:
            for v in ("V7", "V9t", "V9s", "V8"):
                if f"{v}@{k}" in r:
                    out[f"{v}@{k}"] = sc._macdist(r[f"{v}@{k}"]["macros"], G)
                    if v != "V8":
                        pe[f"{v}@{k}"] = sc.dist(r[f"{v}@{k}"]["prior_err"])
        res["calibration"]["metrics"][key] = out
        res["calibration"]["prior_error"][key] = pe
        v0, v3 = out["V0"]["all"]["ece"], out["V3"]["all"]["ece"]
        sh = {"oracle_gain": v0 - v3, "V9t@0": sc.gain_share(v0, v3, out["V9t@0"]["all"]["ece"])}
        for kk, vv in out.items():
            if "@" in kk and kk != "V9t@0":
                sh[kk] = sc.gain_share(v0, v3, vv["all"]["ece"]["mean"])
        res["calibration"]["gain_share"][key] = sh
        inv = max(inv, r["invariance"]["max_abs_auroc_diff"])
    r0 = full["A s0"]
    res["calibration"]["zero_positive_draws"] = {str(k): {**r0[f"zero_pos@{k}"], "share": r0[f"zero_pos@{k}"]["count"]
                                                          / r0[f"zero_pos@{k}"]["of"]} for k in sc.KS}
    res["calibration"]["auroc_invariance_max_abs_diff"] = inv
    for pname, ka, kc in sc.PAIRS:
        ra, rc = full[ka], full[kc]
        o = {"V0": {m: float(rc["V0"][0, j] - ra["V0"][0, j]) for j, m in enumerate(sc.BKEYS)},
             "V3": {m: float(rc["V3"][0, j] - ra["V3"][0, j]) for j, m in enumerate(sc.BKEYS)}}
        for v in ("V7", "V9t", "V9s", "V8"):
            for k in sc.KS:
                if f"{v}@{k}" in ra:
                    dd = rc[f"{v}@{k}"]["macros"] - ra[f"{v}@{k}"]["macros"]
                    o[f"{v}@{k}"] = {m: {**sc.dist(dd[:, 0, j]), "share_C_better": float((dd[:, 0, j] < 0).mean())}
                                     for j, m in enumerate(sc.VKEYS)}
        res["calibration"]["c_minus_a"][pname] = o
    # # smallest k reaching 80 % of the oracle gain
    vh = {}
    for key in ("A ens", "C ens"):
        sh = res["calibration"]["gain_share"][key]
        for v in ("V7", "V9t", "V9s"):
            ks = [k for k in sc.KS if sh.get(f"{v}@{k}") is not None and sh[f"{v}@{k}"] >= 0.8]
            vh.setdefault(key, {})[v] = ks[0] if ks else None
    res["calibration"]["smallest_k_80pct"] = vh
    m = res["calibration"]["metrics"]
    log.summary(f"Open-I test part ECE A/C ens: V0 {m['A ens']['V0']['all']['ece']:.4f}/{m['C ens']['V0']['all']['ece']:.4f}"
                f" | V3 {m['A ens']['V3']['all']['ece']:.4f}/{m['C ens']['V3']['all']['ece']:.4f} | " + " | ".join(
                    f"{v}@{k} {m['A ens'][f'{v}@{k}']['all']['ece']['mean']:.4f}/{m['C ens'][f'{v}@{k}']['all']['ece']['mean']:.4f}"
                    for v in ("V7", "V9t", "V9s") for k in (10, 25, 100)))
    log.summary(f"smallest k with 80 % of the oracle ECE gain: {vh}; AUROC invariance {inv:.2e}")
    # # bootstrap C - A at k = 25 / 100, draw 0 fixed (Task 21)
    probs, keys, names = [], [], []
    for key in sc.BOOT_MODELS:
        j = jobs[sc.MODELS.index(key)]
        probs.append(j["p"][:, cols])
        keys.append(("auroc",))
        names.append(("V0", key))
        for v in sc.BOOT_VARIANTS:
            for k in sc.BOOT_KS:
                dl = full[key]["boot_pi"][f"{v}@{k}"]
                probs.append(np.stack([ec.sigmoid(j["z"][:, c] + dl[c]) for c in cols], axis=1))
                keys.append(sc.VKEYS)
                names.append((f"{v}@{k}", key))
    tmp = out_root() / "_boot_tmp_cal"
    boot, point = sc.grouped_bootstrap(lab[:, cols], probs, keys, [list(range(len(cols)))], a.n_boot, a.seed, a.procs,
                                       tmp)
    shutil.rmtree(tmp, ignore_errors=True)
    ix = {n: i for i, n in enumerate(names)}
    res["calibration"]["bootstrap"] = {}
    for pname, ka, kc in sc.PAIRS:
        for v in sc.BOOT_VARIANTS:
            for k in sc.BOOT_KS:
                r = {"auroc": sc.diff_summary(boot[:, ix[("V0", kc)], 0, 0] - boot[:, ix[("V0", ka)], 0, 0],
                                              point[ix[("V0", kc)], 0, 0] - point[ix[("V0", ka)], 0, 0])}
                ea, ec_ = ix[(f"{v}@{k}", ka)], ix[(f"{v}@{k}", kc)]
                for j, mm in enumerate(sc.BKEYS):
                    if mm != "auroc":
                        r[mm] = sc.diff_summary(boot[:, ec_, 0, j] - boot[:, ea, 0, j], point[ec_, 0, j] - point[ea, 0, j])
                res["calibration"]["bootstrap"][f"{pname}/{v}@{k}"] = r
    e = res["calibration"]["bootstrap"]["ensemble/V7@25"]
    log.summary("calibration bootstrap ensemble V7@25: " + " | ".join(
        f"{mm} {e[mm]['mean']:+.4f} [{e[mm]['ci95'][0]:+.4f}, {e[mm]['ci95'][1]:+.4f}]" for mm in sc.BKEYS))
    res["seconds"] = time.perf_counter() - t_start
    write_json(out_root() / "task22_analysis.json", res)
    log.summary(f"written task22_analysis.json; {(time.perf_counter() - t_start) / 60:.1f} min")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="Task 22 Open-I labels, zero-shot and few-label calibration.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    openi_logs = os.path.join(P["openi"], "_logs")
    for name, ld in (("labels", openi_logs), ("predict", P["physionet_logs"]), ("analyze", P["physionet_logs"])):
        s = sub.add_parser(name)
        s.add_argument("--log-dir", default=ld)
        if name == "labels":
            s.add_argument("--reference", default=None, help="# CARZero's public custom.csv (comparison only)")
            s.add_argument("--decode-failures", type=int, default=None, help="# from the separate decode check")
        if name == "predict":
            s.add_argument("--runs", nargs="+", default=list(t18.run_table()))
            s.add_argument("--batch-size", type=int, default=64)
            s.add_argument("--num-workers", type=int, default=6)
            s.add_argument("--overwrite", action="store_true")
        if name == "analyze":
            s.add_argument("--n-boot", type=int, default=1000)
            s.add_argument("--seed", type=int, default=0)
            s.add_argument("--procs", type=int, default=12)
    a = ap.parse_args(argv)
    log = Log(a.log_dir, a.cmd)
    log.summary("full log opened in the log folder")
    old = sys.stdout, sys.stderr
    sys.stdout = sys.stderr = log.fh
    try:
        return {"labels": cmd_labels, "predict": cmd_predict, "analyze": cmd_analyze}[a.cmd](a, log)
    except BaseException as err:  # noqa: BLE001
        log.info(traceback.format_exc())
        log.summary(f"FAILED {type(err).__name__} (traceback in the log file only)")
        return 1
    finally:
        sys.stdout, sys.stderr = old
        log.fh.close()


if __name__ == "__main__":
    sys.exit(main())
