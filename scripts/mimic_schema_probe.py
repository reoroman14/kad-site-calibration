# Script 1 (Task 10): print the STRUCTURE of the MIMIC-CXR inputs so the formats can be confirmed before
# anything is built. Roman runs it and pastes the output to Claude chat.
#
# Prints ONLY aggregates: row counts, column names, dtypes, numbers of unique IDs, value counts of short
# categorical fields (ViewPosition, split, RadGraph labels / relation types / data_source / data_split,
# normalised section names), key and path formats with every digit and every character of a hex-like
# identifier (dicom_id) replaced by '#' (3 most common patterns only). Never prints an ID, a
# path of an individual file, report text, a sentence or an entity token. Writes nothing.
#
# Usage (from the code folder, <CODE_ROOT>; defaults from configs/paths.yaml):
#   .\.venv\Scripts\python.exe -I .\scripts\mimic_schema_probe.py
#       [--jpg-root <mimic_cxr_jpg>] [--reports-root <mimic_cxr>]
#       [--radgraph <radgraph_graphs_json>] [--upstream-section-parser <file>]
import argparse
import collections
import json
import os
import re
import statistics
import sys
import time
import zipfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd  # noqa: E402

import mimic_common as mc  # noqa: E402

KAD_ROWS = 348900
ID_COLS = ("subject_id", "study_id", "dicom_id")
CAT_COLS = ("ViewPosition", "split")


def probe_csv(path):
    if not os.path.isfile(path):
        print(f"  {os.path.basename(path)}: NOT FOUND")
        return None
    df = pd.read_csv(path, low_memory=False)
    print(f"  {os.path.basename(path)}: rows {len(df)}, columns ({len(df.columns)}): {list(df.columns)}")
    print(f"     dtypes: {dict((c, str(t)) for c, t in df.dtypes.items())}")
    ids = {c: int(df[c].nunique()) for c in ID_COLS if c in df.columns}
    if ids:
        print(f"     unique IDs: {ids}")
    for c in CAT_COLS:
        if c in df.columns:
            vc = df[c].fillna("<missing>").value_counts()
            print(f"     {c} value counts: {dict((str(k), int(v)) for k, v in vc.items())}")
    return df


# # Task 11 fix: the v1 probe masked digits only, so the hex letters (a-f) of dicom IDs in IMAGE_FILENAMES
# # survived. Now every character of a hex-like identifier is masked (dashes and underscores kept), every
# # remaining digit is masked too, and only the 3 most common patterns are printed.
# # Original kept in scripts/archive/mimic_schema_probe_v1.py.
_SEG_SPLIT = re.compile(r"([/\\])")
_EXT = re.compile(r"^(.*?)((?:\.(?:jpg|jpeg|png|dcm|txt|json|csv|gz|zip))*)$", re.IGNORECASE)
_HEX_ID = re.compile(r"[0-9A-Fa-f]+(?:[-_.][0-9A-Fa-f]+)*")
_HEX_RUN = re.compile(r"(?<![0-9A-Za-z])[0-9A-Fa-f]{6,}(?![0-9A-Za-z])")
_HEXCHAR = re.compile(r"[0-9A-Fa-f]")
TOP_K = 3


def mask_id_pattern(s):
    # # 1) a path segment whose stem (known extension removed) consists only of hex characters and '-' '_' '.'
    # #    (e.g. a dicom_id) -> all its hex characters become '#';
    # # 2) any stand-alone run of >= 6 hex characters elsewhere -> '#' per character;
    # # 3) every remaining digit -> '#'.
    # # Over-masking (e.g. a hex-only English word) is harmless; under-masking is not.
    parts = _SEG_SPLIT.split(str(s))
    out = []
    for seg in parts:
        if seg in ("/", "\\"):
            out.append(seg)
            continue
        stem, ext = _EXT.match(seg).groups()
        if stem and _HEX_ID.fullmatch(stem):
            stem = _HEXCHAR.sub("#", stem)
        else:
            stem = _HEX_RUN.sub(lambda m: "#" * len(m.group(0)), stem)
        out.append(stem + ext)
    return mc.mask_digits("".join(out))


def top_patterns(strings, k=TOP_K):
    c = collections.Counter(mask_id_pattern(s) for s in strings)
    return dict(c.most_common(k)), len(c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jpg-root", default=mc.P["mimic_cxr_jpg"])
    ap.add_argument("--reports-root", default=mc.P["mimic_cxr"])
    ap.add_argument("--radgraph", default=mc.P["radgraph_graphs_json"])
    ap.add_argument("--upstream-section-parser", default=None,
                    help="# optional local copy of MIT-LCP section_parser.py (outside the repo) for its custom rules")
    a = ap.parse_args()
    t0 = time.perf_counter()
    jr, rr = Path(a.jpg_root), Path(a.reports_root)

    # # ---------------- CSV files ----------------
    print("1) CSV files")
    meta = probe_csv(jr / "mimic-cxr-2.0.0-metadata.csv.gz")
    split = probe_csv(jr / "mimic-cxr-2.0.0-split.csv.gz")
    probe_csv(jr / "mimic-cxr-2.0.0-chexpert.csv.gz")
    probe_csv(jr / "mimic-cxr-2.0.0-negbio.csv.gz")
    probe_csv(rr / "cxr-record-list.csv.gz")
    probe_csv(rr / "cxr-study-list.csv.gz")
    fn = jr / "IMAGE_FILENAMES"
    if fn.is_file():
        lines = [ln.strip() for ln in fn.read_text(encoding="utf-8").splitlines() if ln.strip()]
        pats, npat = top_patterns(lines)
        print(f"  IMAGE_FILENAMES: {len(lines)} lines; {npat} distinct masked patterns; most common: {pats}")

    # # ---------------- reports zip ----------------
    print("2) reports zip")
    custom_names, custom_idx = mc.load_upstream_custom_rules(a.upstream_section_parser)
    if a.upstream_section_parser:
        print(f"   upstream custom rules loaded: {len(custom_names)} section-name rules, {len(custom_idx)} index rules")
    report_studies = set()
    zpath = rr / "mimic-cxr-reports.zip"
    if zpath.is_file():
        with zipfile.ZipFile(zpath) as z:
            infos = z.infolist()
            txt = [i for i in infos if i.filename.lower().endswith(".txt")]
            pats, npat = top_patterns([i.filename for i in txt])
            print(f"   members {len(infos)}, .txt members {len(txt)}, other files "
                  f"{sum(1 for i in infos if not i.is_dir() and not i.filename.lower().endswith('.txt'))}; "
                  f"{npat} masked .txt path patterns; most common: {pats}")
            flags = collections.Counter()
            modes = collections.Counter()
            unparsed = 0
            for i in txt:
                sid = mc.study_id_from_path(i.filename)
                if sid is None:
                    unparsed += 1
                    continue
                if sid in report_studies:
                    flags["duplicate study id"] += 1
                report_studies.add(sid)
                text = z.read(i).decode("utf-8", errors="replace")
                f, im = mc.report_section_flags(text)
                flags["both" if f and im else "findings only" if f else "impression only" if im else "neither"] += 1
                _, mode = mc.findings_impression(text, f"s{sid}", custom_names, custom_idx)
                modes[mode] += 1
            print(f"   reports with FINDINGS and IMPRESSION / only one / neither: {dict(flags)}; "
                  f"study id not parseable from path: {unparsed}")
            print(f"   caption source (FINDINGS+IMPRESSION, fallbacks): {dict(modes)}")
    else:
        print("   mimic-cxr-reports.zip: NOT FOUND")

    # # ---------------- RadGraph ----------------
    print("3) RadGraph MIMIC-CXR_graphs.json")
    graph_studies = set()
    if os.path.isfile(a.radgraph):
        with open(a.radgraph, "r", encoding="utf-8") as fh:
            g = json.load(fh)
        print(f"   top-level type {type(g).__name__}, {len(g)} keys")
        assert isinstance(g, dict), "expected a dict keyed by report path"
        pats, npat = top_patterns(g.keys())
        print(f"   {npat} masked key patterns; most common: {pats}")
        first = next(iter(g.values()))
        print(f"   field names in one value: {sorted(first.keys())}")
        efields, labels, rels, srcs, splits = set(), collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
        n_ent = []
        sec_names = collections.Counter()
        scope_modes = collections.Counter()
        kept = total = 0
        bad_key = dup = 0
        for n, (k, v) in enumerate(g.items()):
            sid = mc.study_id_from_path(k)
            if sid is None:
                bad_key += 1
            elif sid in graph_studies:
                dup += 1
            else:
                graph_studies.add(sid)
            ents = mc.graph_entities(v)
            n_ent.append(len(ents))
            srcs[str(v.get("data_source"))] += 1
            splits[str(v.get("data_split"))] += 1
            for e in ents.values():
                if n < 1000:
                    efields.update(e.keys())
                labels[str(mc.entity_label(e))] += 1
                for r in e.get("relations", []) or []:
                    rels[str(r[0])] += 1
            secs = mc.graph_sections(v.get("text", ""))
            sec_names.update({name for name, _, _ in secs})
            ids, mode = mc.scope_entity_ids(v, "findings_impression")
            scope_modes[mode] += 1
            kept += len(ids)
            total += len(ents)
        print(f"   entity field names (first 1000 reports): {sorted(efields)}")
        print(f"   data_source: {dict(srcs)}; data_split: {dict(splits)}")
        print(f"   entity label counts: {dict(labels)}")
        print(f"   relation type counts: {dict(rels)}")
        print(f"   entities per report: min {min(n_ent)}, median {statistics.median(n_ent)}, max {max(n_ent)}, "
              f"reports with 0 entities {sum(1 for x in n_ent if x == 0)}")
        print(f"   keys without a parseable study id: {bad_key}; duplicate study ids: {dup}")
        print(f"   reports whose graph text has a section header (normalised name: reports): {dict(sec_names.most_common(12))}")
        print(f"   FINDINGS/IMPRESSION scope: {dict(scope_modes)}; entities kept {kept} of {total} "
              f"({100 * kept / max(total, 1):.1f}%)")
        del g
    else:
        print("   NOT FOUND")

    # # ---------------- join coverage ----------------
    print("4) join coverage (images)")
    if meta is not None and split is not None:
        for c in ("dicom_id", "study_id", "subject_id", "ViewPosition"):
            assert c in meta.columns, f"metadata column {c} missing"
        assert "split" in split.columns and "dicom_id" in split.columns, "split file columns missing"
        assert meta["dicom_id"].is_unique, "dicom_id is not unique in the metadata"
        df = meta[["dicom_id", "study_id", "subject_id", "ViewPosition"]].merge(
            split[["dicom_id", "split"]], on="dicom_id", how="left")
        print(f"   images {len(df)}; images without a split row {int(df['split'].isna().sum())}")
        print(f"   images per split: {dict((str(k), int(v)) for k, v in df['split'].fillna('<none>').value_counts().items())}")
        df["has_report"] = df["study_id"].isin(report_studies)
        df["has_graph"] = df["study_id"].isin(graph_studies)
        df["frontal"] = df["ViewPosition"].isin(["PA", "AP"])
        train = df["split"] == "train"
        cands = [
            ("all images", df.index == df.index),
            ("has report", df["has_report"]),
            ("has graph", df["has_graph"]),
            ("frontal (PA, AP)", df["frontal"]),
            ("frontal + graph", df["frontal"] & df["has_graph"]),
            ("train", train),
            ("train + report", train & df["has_report"]),
            ("train + graph", train & df["has_graph"]),
            ("train + frontal", train & df["frontal"]),
            ("train + frontal + graph", train & df["frontal"] & df["has_graph"]),
            ("train + validate", df["split"].isin(["train", "validate"])),
            ("train + validate + graph", df["split"].isin(["train", "validate"]) & df["has_graph"]),
            ("not test + graph", (df["split"] != "test") & df["has_graph"]),
        ]
        print(f"   {'filter':<28}{'images':>9}{'studies':>9}{'minus 348,900':>15}")
        for name, mask in cands:
            n = int(mask.sum())
            print(f"   {name:<28}{n:>9}{int(df.loc[mask, 'study_id'].nunique()):>9}{n - KAD_ROWS:>+15,}")
        print(f"   studies with a report {len(report_studies)}; with a graph {len(graph_studies)}; "
              f"graph studies without a report {len(graph_studies - report_studies)}")
    print(f"done in {time.perf_counter() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
