# Task 14 step 2: build the compact per-row KAD training cache from files A, B and C (see kadwrap/mimic_cache.py).
#
# The text of every row is produced by KAD's OWN MIMIC_Dataset.__getitem__ code (external/KAD/A3_CLIP/dataset/
# dataset.py:80-126), run once here on an instance whose image loading is stubbed out, so the cached text is by
# construction KAD's text. Labels are file A columns 1.. parsed exactly as KAD does (pd.read_csv + np.asarray).
# Differences from KAD, on purpose: files B and C are read as UTF-8 (KAD's open() without an encoding means cp1252
# on Windows); KAD's bare `except:` fallbacks are COUNTED (rows with entities whose RadGraph lookup fails).
#
# Data protection: reads PhysioNet-derived files and writes only under <physionet>\derived\; prints only SUMMARY
# lines with counts, sizes, seconds and RAM. New output folder only; built in <out>.incomplete, renamed after checks.
#
# Usage: python -I scripts/build_mimic_cache.py [--build-dir <kad_build_v2>] [--file-b <...\radgraph_umls.json>]
#            [--out <kad_cache_v2>\<variant>]
#   (the real file B later: --file-b <kad_build_umls>\radgraph_umls.json --out <kad_cache_v2>\umls_v1)
import argparse
import datetime
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kadwrap  # noqa: E402,F401  (first: offline env + stubs)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import psutil  # noqa: E402

from kadwrap.mimic_cache import (CACHE_FORMAT, LABELS, MANIFEST, OFFSETS, RECORDS, KadMimicCacheDataset,  # noqa: E402
                                 file_fingerprint, kad_random_augment_class)
from kadwrap.paths import P, REPO_ROOT, is_inside  # noqa: E402

KAD_QUERIES = ['normal', 'pleural effusion', 'opacity', 'pneumothorax', 'edema', 'atelectasis', 'tube',
               'consolidation', 'enlarged cardiomediastinum', 'tip', 'pneumonia', 'line', 'cardiomegaly', 'fracture',
               'calcification', 'device', 'engorgement', 'nodule', 'wire', 'pacemaker', 'pleural thicken', 'marking',
               'scar', 'hyperinflate', 'blunt', 'collapse', 'emphysema', 'aerate', 'mass', 'infiltration', 'obscure',
               'deformity', 'hernia', 'drainage', 'distention', 'shift', 'stent', 'lesion', 'hardware', 'dilation',
               'aspiration']


def sha256(path, bufsize=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(bufsize)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def rss():
    return psutil.Process(os.getpid()).memory_info().rss


def kad_instance(kd, file_b_obj, file_c_obj, img_path_list, class_list):
    # # a real KAD MIMIC_Dataset object (KAD's methods), filled with our UTF-8-loaded JSON; image loading stubbed
    inst = object.__new__(kd.MIMIC_Dataset)
    inst.umls_json_info = file_b_obj
    inst.radgraph_json_info = file_c_obj
    inst.entity_label_dict = {'ANAT-DP': 'Anatomy Definitely Present', 'OBS-DP': 'Observation Definitely Present',
                              'OBS-DA': 'Observation Definitely Absent', 'OBS-U': 'Observation Uncertain'}
    inst.img_path_list = img_path_list
    inst.class_list = class_list
    inst.transform = lambda img: None
    return inst


def main():
    ap = argparse.ArgumentParser(description="Build the compact KAD MIMIC training cache (files A+B+C).")
    ap.add_argument("--build-dir", default=P["kad_build_v2"], help="# holds file A and file C (read only)")
    ap.add_argument("--file-b", default=str(Path(P["kad_build_captions_only"]) / "radgraph_umls.json"))
    ap.add_argument("--out", default=P["kad_cache_v2_captions_only"], help="# NEW folder")
    a = ap.parse_args()
    t0 = time.perf_counter()
    file_a = Path(a.build_dir) / "fg_radgraph_metric.csv"
    file_c = Path(a.build_dir) / "radgraph_entity_graphs.json"
    file_b = Path(a.file_b)
    out = Path(a.out)
    tmp = Path(str(out) + ".incomplete")
    for p in (out, tmp):
        if is_inside(p, REPO_ROOT):
            raise SystemExit("REFUSED: the cache must be outside the repository")
    if out.exists() or tmp.exists():
        raise SystemExit("REFUSED: the output folder (or its .incomplete) already exists")
    for p in (file_a, file_b, file_c):
        if not p.is_file():
            raise SystemExit("REFUSED: file A, B or C is missing")

    # # ---- KAD's own dataset module (open_jpg stubbed: no image is opened here)
    kad_random_augment_class()          # # puts external/KAD/A3_CLIP on sys.path (no __pycache__ written)
    from dataset import dataset as kd   # noqa: E402  (KAD code)

    class _Img:
        def convert(self, mode):
            return None
    kd.open_jpg = lambda url: _Img()

    # # ---- file A exactly as KAD reads it (dataset.py:40-42)
    data_info = pd.read_csv(file_a)
    img_path_list = np.asarray(data_info.iloc[:, 0])
    class_list = np.asarray(data_info.iloc[:, 1:])
    label_names = list(data_info.columns[1:])
    n = len(img_path_list)
    if label_names != KAD_QUERIES:
        raise SystemExit("FAILED: file A label columns are not KAD's 41 queries in KAD's order")
    if class_list.dtype != np.int64 or not np.isin(class_list, (-1, 0, 1)).all():
        raise SystemExit("FAILED: file A labels are not int64 values in {-1, 0, 1}")
    del data_info

    r0 = rss()
    with open(file_b, encoding="utf-8") as fh:
        b_obj = json.load(fh)
    r_b = rss()
    with open(file_c, encoding="utf-8") as fh:
        c_obj = json.load(fh)
    r_c = rss()
    if len(b_obj) != n:
        raise SystemExit("FAILED: file B length differs from file A rows")
    variant = "interim_captions_only" if all(e.get("interim_captions_only") is True for e in b_obj) else (
        "mixed" if any(e.get("interim_captions_only") for e in b_obj) else "real_file_b")
    if variant == "mixed":
        raise SystemExit("FAILED: file B mixes interim and real elements")
    if (variant == "interim_captions_only") != ("interim" in out.name.lower()):
        raise SystemExit("REFUSED: an interim (captions-only) file B needs an output folder name containing "
                         "'interim', and a real file B must not use one")

    # # ---- counters for KAD's silent fallbacks
    inst = kad_instance(kd, b_obj, c_obj, img_path_list, class_list)
    cnt = {"rows_entity_path": 0, "rows_caption_path": 0, "entity_rows_radgraph_fallback": 0,
           "rows_empty_text": 0, "label_object_mismatch": 0}
    tmp.mkdir(parents=True)
    offsets = np.zeros(n + 1, dtype=np.int64)
    texts = []
    tl = time.perf_counter()
    with open(tmp / RECORDS, "wb") as fr:
        pos = 0
        for i in range(n):
            ents = b_obj[i]["entities"]
            if len(ents) != 0:
                cnt["rows_entity_path"] += 1
                try:
                    inst.get_entity_list(c_obj[img_path_list[i]]["entities"])
                except Exception:  # noqa: BLE001  (the same lookups KAD's try-block does first)
                    cnt["entity_rows_radgraph_fallback"] += 1
            else:
                cnt["rows_caption_path"] += 1
            s = inst[i]                                   # # KAD's own __getitem__ (text + label)
            text = s["entity"]
            if not (s["label"] is class_list[i] or np.array_equal(s["label"], class_list[i])):
                cnt["label_object_mismatch"] += 1
            cnt["rows_empty_text"] += text == ""
            texts.append(text)
            rec = json.dumps([str(img_path_list[i]), text], ensure_ascii=False).encode("utf-8")
            fr.write(rec)
            pos += len(rec)
            offsets[i + 1] = pos
    t_text = time.perf_counter() - tl
    np.save(tmp / OFFSETS, offsets)
    np.save(tmp / LABELS, class_list.astype(np.int8))
    r_peak = psutil.Process(os.getpid()).memory_info()
    peak = getattr(r_peak, "peak_wset", r_peak.rss)
    del inst, b_obj, c_obj

    th = time.perf_counter()
    inputs = {"A": file_fingerprint(file_a, sha256(file_a)), "B": file_fingerprint(file_b, sha256(file_b)),
              "C": file_fingerprint(file_c, sha256(file_c))}
    t_hash = time.perf_counter() - th
    tlen = [len(t) for t in texts]
    manifest = {
        "format": CACHE_FORMAT, "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "rows": n, "n_labels": len(label_names), "label_names": label_names, "file_b_variant": variant,
        "inputs": inputs, "counters": cnt,
        "text_chars": {"min": int(min(tlen)), "median": float(np.median(tlen)), "max": int(max(tlen))},
        "bytes": {RECORDS: int(offsets[-1]), OFFSETS: (tmp / OFFSETS).stat().st_size,
                  LABELS: (tmp / LABELS).stat().st_size},
        "ram": {"file_b_json_in_memory_GiB": round((r_b - r0) / 2**30, 3),
                "file_c_json_in_memory_GiB": round((r_c - r_b) / 2**30, 3),
                "builder_peak_GiB": round(peak / 2**30, 3)},
        "seconds": {"kad_text": round(t_text, 1), "sha256": round(t_hash, 1)},
        "note": "text = KAD MIMIC_Dataset.__getitem__ 'entity'; B and C read as UTF-8",
    }
    with open(tmp / MANIFEST, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    # # ---- verification: read every row back through the dataset class
    ds = KadMimicCacheDataset(tmp, inputs={"A": file_a, "B": file_b, "C": file_c})
    ds._open()
    text_mm = path_mm = 0
    for i in range(n):
        p, t = ds.record(i)
        text_mm += t != texts[i]
        path_mm += p != str(img_path_list[i])
    label_mm = int((np.asarray(ds._labels, dtype=np.int64) != class_list).any(axis=1).sum())
    ds.close()
    del ds
    ok = text_mm == 0 and path_mm == 0 and label_mm == 0 and cnt["label_object_mismatch"] == 0
    manifest["verification"] = {"text_mismatches": int(text_mm), "path_mismatches": int(path_mm),
                                "label_row_mismatches": label_mm, "passed": ok}
    manifest["seconds"]["total"] = round(time.perf_counter() - t0, 1)
    with open(tmp / MANIFEST, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    if not ok:
        print("SUMMARY FAILED: verification failed; .incomplete kept, nothing renamed")
        return 4
    os.rename(tmp, out)
    gb = sum(manifest["bytes"].values()) / 1e9
    print(f"SUMMARY rows {n} labels {len(label_names)} variant {variant}")
    print(f"SUMMARY counters {json.dumps(cnt)}")
    print(f"SUMMARY text_chars {json.dumps(manifest['text_chars'])}")
    print(f"SUMMARY cache_GB {gb:.3f} verification text_mismatches {text_mm} path_mismatches {path_mm} "
          f"label_row_mismatches {label_mm}")
    print(f"SUMMARY ram {json.dumps(manifest['ram'])}")
    print(f"SUMMARY seconds {json.dumps(manifest['seconds'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
