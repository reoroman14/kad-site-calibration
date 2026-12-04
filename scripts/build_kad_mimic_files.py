# Script 2 (Task 10): build KAD's MIMIC-CXR training files A and C. Roman runs it; Claude Code never does.
#
#   A  fg_radgraph_metric.csv       header, then one row per image: image path + the 41 query labels (1/0/-1)
#   C  radgraph_entity_graphs.json  {image path: {"entities": {"1": {...}, ..., "N": {...}}}}
#   (B radgraph_umls.json, scispaCy + UMLS linker, is NOT built here -> TODO in a later task. The row order of
#    file A is fixed (sorted by subject_id, study_id, dicom_id) and row_index.csv records it, so that file B can
#    be aligned positionally, as KAD's dataset requires: external/KAD/A3_CLIP/dataset/dataset.py:83.)
#
# Also writes (all under the NEW output folder, outside the repository):
#   row_index.csv          row number -> subject_id, study_id, dicom_id, split, ViewPosition (for aligning file B)
#   study_captions.jsonl   per study: caption source mode and FINDINGS+IMPRESSION text (input for file B later)
#   build_summary.json     aggregates only
#
# DATA PROTECTION: prints aggregates only. Per-file problems go only to <log-dir> (physionet_logs in configs/paths.yaml).
# Runs fully offline; no text is sent anywhere. Inputs are only read, never modified.
#
# Usage (from the code folder, <CODE_ROOT>): see RUN_MIMIC_PREPROCESS.md. Defaults come from configs/paths.yaml.
import argparse
import ast
import collections
import csv
import datetime
import json
import os
import statistics
import sys
import time
import zipfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

import mimic_common as mc  # noqa: E402

KAD_TRAIN_FG = mc.REPO_ROOT / "external" / "KAD" / "A3_CLIP" / "engine" / "train_fg.py"


def kad_query_order():
    # # the 41-entry text_list of KAD's train() (engine/train_fg.py:97-99), read at run time
    if not KAD_TRAIN_FG.is_file():
        return None
    src = KAD_TRAIN_FG.read_text(encoding="utf-8")
    i = src.find("text_list = ['normal'")
    j = src.find("]", i)
    return ast.literal_eval(src[i + len("text_list = "):j + 1]) if i >= 0 else None


def log_line(log_dir, name, text):
    os.makedirs(log_dir, exist_ok=True)
    with open(os.path.join(log_dir, name), "a", encoding="utf-8") as fh:
        fh.write(text + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jpg-root", default=mc.P["mimic_cxr_jpg"])
    ap.add_argument("--reports-zip", default=mc.P["mimic_cxr_reports_zip"])
    ap.add_argument("--radgraph", default=mc.P["radgraph_graphs_json"])
    ap.add_argument("--image-root", default=mc.P["mimic_cxr_jpg_512"],
                    help="# root holding files\\p1#\\... (pre-resized copy, or the original --jpg-root)")
    ap.add_argument("--out", default=mc.P["kad_build_v1"], help="# NEW versioned output folder (refused if it exists)")
    ap.add_argument("--log-dir", default=mc.P["physionet_logs"])
    ap.add_argument("--keywords", default=str(mc.REPO_ROOT / "configs" / "kad_query_keywords.yaml"))
    ap.add_argument("--split", nargs="+", default=["train"], help="# split values to keep, or 'all'")
    ap.add_argument("--views", nargs="+", default=["all"], help="# ViewPosition values to keep, or 'all'")
    ap.add_argument("--missing-graph", choices=["drop", "keep_empty"], default="drop")
    ap.add_argument("--graph-scope", choices=["findings_impression", "all"], default="findings_impression")
    ap.add_argument("--no-image-check", action="store_true", help="# do not check that every image file exists")
    ap.add_argument("--upstream-section-parser", default=None)
    a = ap.parse_args()

    t0 = time.perf_counter()
    out = Path(a.out)
    tmp = Path(str(out) + ".incomplete")
    mc.refuse_inside_repo(out, tmp, a.log_dir)
    if out.exists() or tmp.exists():
        raise SystemExit("REFUSED: the output folder (or its .incomplete twin) already exists; use a new version")
    for p in (a.jpg_root, a.reports_zip, a.radgraph, a.keywords):
        assert os.path.exists(p), "an input path does not exist (check the arguments)"

    # # ---- keyword table / query order
    cfg = yaml.safe_load(open(a.keywords, encoding="utf-8"))
    labeler = mc.QueryLabeler(cfg)
    queries = labeler.queries
    assert len(queries) == 41, "file A must have exactly 41 query columns"
    kad_order = kad_query_order()
    if kad_order is not None:
        assert queries == kad_order, "keyword table order differs from KAD's text_list (engine/train_fg.py:97-99)"

    # # ---- a) image list
    jr = Path(a.jpg_root)
    meta = pd.read_csv(jr / "mimic-cxr-2.0.0-metadata.csv.gz", usecols=["dicom_id", "subject_id", "study_id", "ViewPosition"])
    split = pd.read_csv(jr / "mimic-cxr-2.0.0-split.csv.gz", usecols=["dicom_id", "split"])
    assert meta["dicom_id"].is_unique, "dicom_id is not unique in the metadata file"
    assert split["dicom_id"].is_unique, "dicom_id is not unique in the split file"
    df = meta.merge(split, on="dicom_id", how="left")
    drops = collections.OrderedDict()
    n_all = len(df)
    drops["no split row"] = int(df["split"].isna().sum())
    df = df[df["split"].notna()]
    if a.split != ["all"]:
        m = df["split"].isin(a.split)
        drops[f"split not in {a.split}"] = int((~m).sum())
        df = df[m]
    if a.views != ["all"]:
        m = df["ViewPosition"].isin(a.views)
        drops[f"view not in {a.views}"] = int((~m).sum())
        df = df[m]
    df = df.sort_values(["subject_id", "study_id", "dicom_id"]).reset_index(drop=True)

    # # ---- b) reports (read from the zip, never extracted)
    custom_names, custom_idx = mc.load_upstream_custom_rules(a.upstream_section_parser)
    captions = {}
    with zipfile.ZipFile(a.reports_zip) as z:
        for info in z.infolist():
            if not info.filename.lower().endswith(".txt"):
                continue
            sid = mc.study_id_from_path(info.filename)
            if sid is None:
                continue
            text = z.read(info).decode("utf-8", errors="replace")
            captions[sid] = mc.findings_impression(text, f"s{sid}", custom_names, custom_idx)

    # # ---- RadGraph graphs per study
    with open(a.radgraph, "r", encoding="utf-8") as fh:
        graphs_raw = json.load(fh)
    assert isinstance(graphs_raw, dict), "MIMIC-CXR_graphs.json is expected to be a dict keyed by report path"
    graphs = {}
    bad_keys = dup = 0
    for k, v in graphs_raw.items():
        sid = mc.study_id_from_path(k)
        if sid is None:
            bad_keys += 1
            continue
        if sid in graphs:
            dup += 1
            continue
        graphs[sid] = v
    assert bad_keys < 0.01 * max(len(graphs_raw), 1), "more than 1% of RadGraph keys have no parseable study id"

    # # ---- c) + d) per study: scoped + renumbered graph (file C value) and query labels (file A row)
    study_ids = df["study_id"].unique()
    study_value, study_labels = {}, {}
    scope_modes = collections.Counter()
    rel_dropped = bad_label = 0
    no_graph = set()
    for sid in study_ids:
        v = graphs.get(int(sid))
        if v is None:
            no_graph.add(int(sid))
            continue
        keep, mode = mc.scope_entity_ids(v, a.graph_scope)
        scope_modes[mode] += 1
        ents, rd, bl = mc.renumber_graph(v, keep)
        rel_dropped += rd
        bad_label += bl
        study_value[int(sid)] = json.dumps({"entities": ents}, ensure_ascii=False)
        study_labels[int(sid)] = labeler.label(ents)
    del graphs_raw, graphs

    no_graph_mask = df["study_id"].isin(no_graph)
    if a.missing_graph == "drop":
        drops["study has no RadGraph graph"] = int(no_graph_mask.sum())
        df = df[~no_graph_mask]
    else:
        empty_value = json.dumps({"entities": {}})
        for sid in no_graph:
            study_value[sid] = empty_value
            study_labels[sid] = [labeler.not_mentioned if q != "normal" else 0 for q in queries]
    df = df.reset_index(drop=True)

    # # image paths (pre-resized copy by default)
    img_root = os.path.abspath(a.image_root)
    paths = [os.path.normpath(os.path.join(img_root, *mc.jpg_relpath(s, st, d).split("/")))
             for s, st, d in zip(df["subject_id"], df["study_id"], df["dicom_id"])]
    df["image_path"] = paths
    if not a.no_image_check:
        exists = [os.path.isfile(p) for p in paths]
        missing = [p for p, e in zip(paths, exists) if not e]
        drops["image file missing"] = len(missing)
        for p in missing:
            log_line(a.log_dir, "kad_build_missing_images.log", f"{datetime.datetime.now().isoformat()}\t{p}")
        df = df[exists].reset_index(drop=True)
    assert df["image_path"].is_unique, "image paths are not unique"

    # # ---- write outputs into <out>.incomplete, then rename
    tmp.mkdir(parents=True)
    file_a = tmp / "fg_radgraph_metric.csv"
    file_c = tmp / "radgraph_entity_graphs.json"
    label_rows = []
    with open(file_a, "w", encoding="utf-8", newline="") as fa, open(file_c, "w", encoding="utf-8") as fc, \
            open(tmp / "row_index.csv", "w", encoding="utf-8", newline="") as fr:
        wa, wr = csv.writer(fa), csv.writer(fr)
        wa.writerow(["image_path"] + queries)
        wr.writerow(["row", "subject_id", "study_id", "dicom_id", "split", "ViewPosition"])
        fc.write("{")
        for i, r in enumerate(df.itertuples(index=False)):
            labs = study_labels[int(r.study_id)]
            label_rows.append(labs)
            wa.writerow([r.image_path] + labs)
            wr.writerow([i, int(r.subject_id), int(r.study_id), r.dicom_id, r.split,
                         "" if pd.isna(r.ViewPosition) else r.ViewPosition])
            fc.write(("," if i else "") + json.dumps(r.image_path, ensure_ascii=False) + ":" + study_value[int(r.study_id)])
        fc.write("}")
    cap_modes = collections.Counter()
    with open(tmp / "study_captions.jsonl", "w", encoding="utf-8") as fs:
        for sid in sorted(df["study_id"].unique()):
            cap, mode = captions.get(int(sid), ("", "no_report"))
            cap_modes[mode] += 1
            fs.write(json.dumps({"study_id": int(sid), "mode": mode, "caption": cap}, ensure_ascii=False) + "\n")

    # # ---- e) verification + aggregates
    a_keys = list(df["image_path"])
    with open(file_c, "r", encoding="utf-8") as fh:
        c_obj = json.load(fh)
    key_diff = len(set(a_keys) ^ set(c_obj.keys())) + sum(1 for k1, k2 in zip(a_keys, c_obj.keys()) if k1 != k2)
    bad_numbering = sum(1 for v in c_obj.values() if list(v["entities"].keys()) != [str(i + 1) for i in range(len(v["entities"]))])
    n_ent = [len(v["entities"]) for v in c_obj.values()]
    del c_obj
    per_query = {q: {"1": 0, "0": 0, "-1": 0} for q in queries}
    for labs in label_rows:
        for q, v in zip(queries, labs):
            per_query[q][str(v)] += 1
    pos_per_row = [sum(1 for v in labs[1:] if v == 1) for labs in label_rows]
    summary = {
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "settings": {"split": a.split, "views": a.views, "missing_graph": a.missing_graph, "graph_scope": a.graph_scope,
                     "image_root_is_resized_copy": "mimic-cxr-jpg-512" in img_root, "image_check": not a.no_image_check,
                     "labels": cfg["labels"], "upstream_custom_rules": bool(a.upstream_section_parser)},
        "images_in_metadata": n_all, "dropped": drops, "rows_written": len(df),
        "studies_written": int(df["study_id"].nunique()),
        "radgraph": {"reports": len(study_value) - (len(no_graph) if a.missing_graph == "keep_empty" else 0),
                     "keys_without_study_id": bad_keys, "duplicate_study_ids": dup, "scope_modes": dict(scope_modes),
                     "relations_dropped": rel_dropped, "entities_dropped_bad_label": bad_label,
                     "entities_per_image": {"min": min(n_ent) if n_ent else 0,
                                            "median": statistics.median(n_ent) if n_ent else 0,
                                            "max": max(n_ent) if n_ent else 0}},
        "caption_modes_per_study": dict(cap_modes),
        "label_counts_per_query": per_query,
        "positives_per_row_excluding_normal": {
            "min": min(pos_per_row) if pos_per_row else 0, "median": statistics.median(pos_per_row) if pos_per_row else 0,
            "mean": round(statistics.mean(pos_per_row), 3) if pos_per_row else 0, "max": max(pos_per_row) if pos_per_row else 0,
            "rows_with_none": sum(1 for x in pos_per_row if x == 0)},
        "file_a_vs_c_key_differences": key_diff, "file_c_values_not_numbered_1_to_n": bad_numbering,
        "file_b": "TODO (scispaCy + UMLS linker); align positionally with file A using row_index.csv",
        "seconds": round(time.perf_counter() - t0, 1),
    }
    with open(tmp / "build_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    assert key_diff == 0, "file A and file C keys differ"
    assert bad_numbering == 0, "file C entity ids are not 1..N"
    os.rename(tmp, out)

    # # ---- console: aggregates only
    print(f"images in metadata {n_all}; rows written {len(df)} ({summary['studies_written']} studies)")
    print(f"dropped: {dict(drops)}")
    print(f"caption source per study: {dict(cap_modes)}")
    print(f"RadGraph scope ({a.graph_scope}): {dict(scope_modes)}; relations dropped {rel_dropped}; "
          f"entities dropped (unknown label) {bad_label}; entities per image {summary['radgraph']['entities_per_image']}")
    print(f"{'query':<27}{'1':>8}{'0':>9}{'-1':>9}")
    for q in queries:
        c = per_query[q]
        print(f"{q:<27}{c['1']:>8}{c['0']:>9}{c['-1']:>9}")
    print(f"positives per row (without 'normal'): {summary['positives_per_row_excluding_normal']}")
    print(f"file A vs file C key differences: {key_diff}; file C values not numbered 1..N: {bad_numbering}")
    print(f"written to the new folder {out.name} under {out.parent} in {summary['seconds']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
