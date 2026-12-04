# Task 14 step 1: INTERIM file B (captions only). TEMPORARY - for engineering checks only.
#
#   *** This is NOT the real file B. ***
#   The real file B (scripts/build_kad_umls_file.py, docs/KAD_file_B_spec.md) needs the scispaCy UMLS linker and
#   therefore the UMLS licence. Until it exists, this script writes a file in the SAME FORMAT with
#   "entities": [] in every element, so KAD's dataset takes its caption fallback (external/KAD/A3_CLIP/dataset/
#   dataset.py:115-118): the training text becomes "<sentence 1> [SEP] <sentence 2> [SEP] ...".
#   Never report a result trained on this file as a KAD reproduction.
#
# How it is kept apart from the real file B:
#   - its own folder name: <kad_build>\v2_captions_only (paths.yaml key kad_build_captions_only), never v2_umls;
#   - every element carries the extra key "interim_captions_only": true (KAD ignores extra keys);
#   - the folder holds README_INTERIM_CAPTIONS_ONLY.txt and build_summary_interim.json saying so;
#   - scripts/build_kad_umls_file.py writes to v2_umls and is unaffected.
#
# Format (docs/KAD_file_B_spec.md section 3): a JSON list, element i <-> data row i of file A, in file A order:
#   {"study_id": <int>, "interim_captions_only": true, "caption": [<sentence>, ...], "entities": []}
# Sentences: study_captions.jsonl caption (FINDINGS + IMPRESSION, Task 10), whitespace collapsed, split by a simple
# deterministic rule (after . ! ? followed by whitespace; a fragment ending in a list marker like "1." is joined to the
# next sentence).
# The real file B uses scispaCy's sentence splitter; the split differs only in where [SEP] markers fall.
#
# Data protection: reads PhysioNet-derived files; prints ONLY aggregate SUMMARY lines (rows, rows with zero
# sentences, sentences per row). New output folder only (an existing one is refused); built in <out>.incomplete
# and renamed after the checks pass. Run with stdout/stderr teed to <physionet>\_logs\ (see RUN_TRAINING.md).
#
# Usage: python -I scripts/build_interim_file_b.py [--build-dir <kad_build_v2>] [--out <kad_build_captions_only>]
import argparse
import csv
import datetime
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mimic_common as mc  # noqa: E402  (paths.yaml loader; does not import the kadwrap package)

OUT_NAME = "radgraph_umls.json"
WS = re.compile(r"\s+")
SENT_END = re.compile(r"(?<=[.!?])\s+(?=\S)")
# # a fragment that ENDS in a list marker ("1." or "IMPRESSION: 1.") is joined to the following sentence
LIST_MARKER = re.compile(r"(?:.*\s)?\(?\d{1,2}[.)]")

README = """INTERIM FILE B - CAPTIONS ONLY - TEMPORARY - NOT THE REAL FILE B

Built by scripts/build_interim_file_b.py (Task 14, {date}).
Every element has "entities": [] and "interim_captions_only": true, so KAD's MIMIC dataset uses the report
sentences ("caption") as the training text (dataset.py:115-118). There are NO UMLS entities and no RadGraph
labels in the text. Use this folder ONLY for engineering checks (loader, memory, speed, smoke runs) until the
UMLS-linked file B (scripts/build_kad_umls_file.py -> v2_umls) exists. Results trained on it are not a KAD
reproduction. Contains MIMIC-CXR report text: PhysioNet Credentialed Health Data Use Agreement 1.5.0 applies.
"""


def split_sentences(text):
    text = WS.sub(" ", text or "").strip()
    if not text:
        return []
    out = []
    for p in (x.strip() for x in SENT_END.split(text)):
        if not p:
            continue
        if out and LIST_MARKER.fullmatch(out[-1]):
            out[-1] = out[-1] + " " + p
        else:
            out.append(p)
    return out


def element_ok(e):
    return (isinstance(e, dict) and e.get("interim_captions_only") is True and e.get("entities") == []
            and isinstance(e.get("caption"), list)
            and all(isinstance(s, str) and s.strip() for s in e["caption"]))


def main():
    ap = argparse.ArgumentParser(description="Build the INTERIM captions-only file B (temporary).")
    ap.add_argument("--build-dir", default=mc.P["kad_build_v2"], help="# Task 10/13 build (read only)")
    ap.add_argument("--out", default=mc.P["kad_build_captions_only"], help="# NEW folder (refused if it exists)")
    a = ap.parse_args()
    t0 = time.perf_counter()

    build, out = Path(a.build_dir), Path(a.out)
    tmp = Path(str(out) + ".incomplete")
    mc.refuse_inside_repo(out, tmp)
    if "umls" in out.name.lower():
        raise SystemExit("REFUSED: the interim file B must not go into a *umls* folder (reserved for the real file B)")
    if mc.is_inside(out, build) or mc.is_inside(build, out):
        raise SystemExit("REFUSED: the output folder must be a NEW folder next to the build folder")
    if out.exists() or tmp.exists():
        raise SystemExit("REFUSED: the output folder (or its .incomplete) already exists")
    inputs = {n: build / n for n in ("study_captions.jsonl", "row_index.csv", "fg_radgraph_metric.csv")}
    if not all(p.is_file() for p in inputs.values()):
        raise SystemExit("REFUSED: study_captions.jsonl, row_index.csv or fg_radgraph_metric.csv missing in --build-dir")

    # # row order (row_index.csv) and one caption per study
    row_study, row_dicom = [], []
    with open(inputs["row_index.csv"], encoding="utf-8", newline="") as fh:
        for i, rec in enumerate(csv.DictReader(fh)):
            if int(rec["row"]) != i:
                raise SystemExit("FAILED: row_index.csv rows are not numbered 0..N-1 in order")
            row_study.append(int(rec["study_id"]))
            row_dicom.append(rec["dicom_id"])
    needed = set(row_study)
    study_json, study_nsent = {}, {}
    with open(inputs["study_captions.jsonl"], encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            sid = int(rec["study_id"])
            if sid in needed:
                sents = split_sentences(rec.get("caption"))
                study_nsent[sid] = len(sents)
                study_json[sid] = json.dumps({"study_id": sid, "interim_captions_only": True, "caption": sents,
                                              "entities": []}, ensure_ascii=True)
    no_record = needed - set(study_json)
    for sid in no_record:
        study_nsent[sid] = 0
        study_json[sid] = json.dumps({"study_id": sid, "interim_captions_only": True, "caption": [],
                                      "entities": []}, ensure_ascii=True)

    tmp.mkdir(parents=True)
    fb = tmp / OUT_NAME
    with open(fb, "w", encoding="ascii") as fh:
        fh.write("[")
        for i, sid in enumerate(row_study):
            fh.write(("," if i else "") + study_json[sid])
        fh.write("]")
    del study_json

    # # checks (as for the real file B, docs/KAD_file_B_spec.md rule 11)
    with open(inputs["fg_radgraph_metric.csv"], encoding="utf-8", newline="") as fh:
        rd = csv.reader(fh)
        next(rd)
        a_paths = [row[0] for row in rd]
    with open(fb, encoding="ascii") as fh:
        b = json.load(fh)
    per_row = [len(e["caption"]) for e in b]
    checks = {
        "rows_file_b": len(b), "rows_file_a": len(a_paths), "rows_row_index": len(row_study),
        "file_b_study_order_mismatches": sum(1 for e, s in zip(b, row_study) if e.get("study_id") != s),
        "file_a_path_vs_row_index_mismatches": sum(
            1 for p, s, d in zip(a_paths, row_study, row_dicom) if not p.replace("\\", "/").endswith(f"/s{s}/{d}.jpg")),
        "elements_bad": sum(1 for e in b if not element_ok(e)),
        "studies_without_caption_record": len(no_record),
    }
    del b, a_paths
    ok = (checks["rows_file_b"] == checks["rows_file_a"] == checks["rows_row_index"]
          and checks["file_b_study_order_mismatches"] == 0 and checks["file_a_path_vs_row_index_mismatches"] == 0
          and checks["elements_bad"] == 0)
    zero = sum(1 for n in per_row if n == 0)
    stats = {"min": min(per_row), "median": statistics.median(per_row), "max": max(per_row),
             "mean": round(statistics.mean(per_row), 3)}
    summary = {
        "WARNING": "INTERIM captions-only file B; NOT the real UMLS file B; engineering checks only",
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "sentence_split": "regex: after . ! ? + whitespace; list markers joined to the next sentence",
        "rows": len(per_row), "studies": len(needed), "rows_with_zero_sentences": zero,
        "sentences_per_row": stats,
        "studies_zero_sentences": sum(1 for s in needed if study_nsent[s] == 0),
        "checks": checks, "checks_passed": ok, "seconds": round(time.perf_counter() - t0, 1),
        "file_b_bytes": fb.stat().st_size,
    }
    with open(tmp / "build_summary_interim.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    with open(tmp / "README_INTERIM_CAPTIONS_ONLY.txt", "w", encoding="utf-8") as fh:
        fh.write(README.format(date=datetime.date.today().isoformat()))
    if not ok:
        print("SUMMARY FAILED: verification failed; the .incomplete folder was kept, nothing renamed")
        return 4
    os.rename(tmp, out)
    print(f"SUMMARY rows {len(per_row)}")
    print(f"SUMMARY rows_with_zero_sentences {zero}")
    print(f"SUMMARY sentences_per_row min {stats['min']} median {stats['median']} max {stats['max']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
