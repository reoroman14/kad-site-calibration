# Task 13: make a re-pointed copy of a KAD MIMIC build folder (default v1 -> v2) after the data moved to a new
# root. ONLY the image-path prefix changes; every other byte stays as it is:
#   fg_radgraph_metric.csv       (file A)  column 0 of every data row: old prefix -> new prefix
#   radgraph_entity_graphs.json  (file C)  every top-level key: old prefix -> new prefix (JSON-escaped)
#   row_index.csv                          cells that start with the old prefix (Task 10's layout has none)
#   study_captions.jsonl, build_summary.json   copied unchanged
# The new folder is built in <dst>.incomplete and renamed only after all checks pass; an existing <dst> (or
# <dst>.incomplete) is refused. The source folder is only read.
#
# DATA PROTECTION: prints aggregate numbers only, on lines starting with "SUMMARY". Names of image files that
# do not exist under the new prefix go only to <log-dir>\repath_missing_images.log. Never prints a path of an
# individual file, an ID or any content.
#
# Usage (run with stdout/stderr redirected to a log under the PhysioNet _logs folder, see CLAUDE.md):
#   .\.venv\Scripts\python.exe -I .\scripts\repath_kad_build.py --old-prefix "<old root>\derived\mimic-cxr-jpg-512"
#       [--src <kad_build_v1>] [--dst <kad_build_v2>] [--new-prefix <mimic_cxr_jpg_512>] [--log-dir <physionet_logs>]
import argparse
import datetime
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mimic_common as mc  # noqa: E402

FILE_A = "fg_radgraph_metric.csv"
FILE_C = "radgraph_entity_graphs.json"
ROW_INDEX = "row_index.csv"
COPY_UNCHANGED = ["study_captions.jsonl", "build_summary.json"]
EXPECTED = [FILE_A, FILE_C, ROW_INDEX] + COPY_UNCHANGED


def say(msg):
    print(f"SUMMARY {msg}", flush=True)


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def json_escaped(s):
    # # the prefix exactly as json.dumps writes it inside a string, without the quotes
    return json.dumps(s, ensure_ascii=False)[1:-1].encode("utf-8")


def repath_file_a(src, dst, old, new):
    # # binary, line by line, so that line endings and label bytes are kept exactly
    old_b, new_b = old.encode("utf-8"), new.encode("utf-8")
    sep = (old + "\\").encode("utf-8")
    keys, quoted, foreign = [], 0, 0
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        header = fi.readline()
        fo.write(header)
        for line in fi:
            if line.startswith(b'"'):
                quoted += 1
            col0, comma, rest = line.partition(b",")
            if not col0.startswith(sep):
                foreign += 1
                fo.write(line)
                continue
            col0 = new_b + col0[len(old_b):]
            keys.append(col0.decode("utf-8"))
            fo.write(col0 + comma + rest)
    return header, keys, quoted, foreign


def compare_a_labels(src, dst):
    # # every line of the new file A equals the old one after column 0 (header: identical)
    lines = diff = 0
    with open(src, "rb") as f1, open(dst, "rb") as f2:
        h1, h2 = f1.readline(), f2.readline()
        header_same = h1 == h2
        while True:
            l1, l2 = f1.readline(), f2.readline()
            if not l1 and not l2:
                break
            if not l1 or not l2:
                diff += 1
                break
            lines += 1
            if l1.partition(b",")[2] != l2.partition(b",")[2]:
                diff += 1
    return header_same, lines, diff


def file_c_keys(path):
    # # top-level keys in file order; inner objects collapse to their key lists (memory-light)
    with open(path, "r", encoding="utf-8") as fh:
        obj = json.load(fh, object_pairs_hook=lambda pairs: [k for k, _ in pairs])
    return obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=mc.P["kad_build_v1"], help="# existing build folder (read only)")
    ap.add_argument("--dst", default=mc.P["kad_build_v2"], help="# NEW build folder (refused if it exists)")
    ap.add_argument("--old-prefix", required=True, help="# image root used when --src was built")
    ap.add_argument("--new-prefix", default=mc.P["mimic_cxr_jpg_512"], help="# image root now")
    ap.add_argument("--log-dir", default=mc.P["physionet_logs"])
    ap.add_argument("--no-exist-check", action="store_true", help="# do not check that the new paths exist")
    a = ap.parse_args()

    t0 = time.perf_counter()
    src, dst = Path(a.src), Path(a.dst)
    tmp = Path(str(dst) + ".incomplete")
    old, new = os.path.normpath(a.old_prefix), os.path.normpath(a.new_prefix)
    mc.refuse_inside_repo(dst, tmp, a.log_dir)
    if dst.exists() or tmp.exists():
        raise SystemExit("REFUSED: the output folder (or its .incomplete twin) already exists; use a new version")
    if mc.is_inside(dst, src) or mc.is_inside(src, dst):
        raise SystemExit("REFUSED: --src and --dst must be separate folders")
    if old == new:
        raise SystemExit("REFUSED: --old-prefix equals --new-prefix")
    missing_inputs = [n for n in EXPECTED if not (src / n).is_file()]
    if missing_inputs:
        raise SystemExit(f"REFUSED: {len(missing_inputs)} of the {len(EXPECTED)} expected build files are missing in --src")
    other = [p for p in src.iterdir() if p.name not in EXPECTED]
    say(f"source build: {len(EXPECTED)} expected files present; other entries {len(other)} (not copied)")
    src_hash_before = {n: sha256_file(src / n) for n in EXPECTED}

    tmp.mkdir(parents=True)
    ok = True

    # # ---- file A
    header, keys_a, quoted, foreign = repath_file_a(src / FILE_A, tmp / FILE_A, old, new)
    rows = len(keys_a) + foreign
    say(f"file A: rows {rows}; column-0 paths re-pointed {len(keys_a)}; rows without the old prefix {foreign}; "
        f"quoted column-0 cells {quoted}")
    ok &= foreign == 0 and quoted == 0
    header_same, n_lines, label_diff = compare_a_labels(src / FILE_A, tmp / FILE_A)
    say(f"file A: header identical {header_same}; data lines compared {n_lines}; lines whose label columns differ "
        f"from the source (everything after column 0) {label_diff}")
    ok &= header_same and label_diff == 0 and n_lines == rows

    # # ---- file C (keys only; values untouched)
    raw = (src / FILE_C).read_bytes()
    old_e, new_e = json_escaped(old), json_escaped(new)
    key_pat_old = b'"' + old_e + b'\\\\'
    n_old_any, n_old_key, n_new_before = raw.count(old_e), raw.count(key_pat_old), raw.count(new_e)
    out = raw.replace(key_pat_old, b'"' + new_e + b'\\\\')
    (tmp / FILE_C).write_bytes(out)
    back = out.replace(b'"' + new_e + b'\\\\', key_pat_old)
    c_bytes_restore = sha256_bytes(back) == src_hash_before[FILE_C]
    del raw, out, back
    say(f"file C: old prefix occurrences {n_old_any} (as key starts {n_old_key}); new prefix already present before "
        f"{n_new_before}; replacing the new prefix back gives the source bytes exactly: {c_bytes_restore}")
    ok &= n_old_any == n_old_key == rows and n_new_before == 0 and c_bytes_restore
    keys_c = file_c_keys(tmp / FILE_C)
    key_diff = len(set(keys_a) ^ set(keys_c)) + sum(1 for k1, k2 in zip(keys_a, keys_c) if k1 != k2) \
        + abs(len(keys_a) - len(keys_c))
    say(f"file C: keys {len(keys_c)}; file A vs file C key differences (set + order) {key_diff}")
    ok &= key_diff == 0 and len(keys_c) == rows
    del keys_c

    # # ---- row_index.csv (Task 10's layout holds IDs, not paths; prefix replaced only where present)
    ri = (src / ROW_INDEX).read_bytes()
    n_ri = ri.count(old.encode("utf-8"))
    (tmp / ROW_INDEX).write_bytes(ri.replace(old.encode("utf-8"), new.encode("utf-8")))
    del ri
    say(f"row_index.csv: old-prefix occurrences replaced {n_ri}; identical to the source: "
        f"{sha256_file(tmp / ROW_INDEX) == src_hash_before[ROW_INDEX]}")

    # # ---- unchanged copies
    for n in COPY_UNCHANGED:
        shutil.copyfile(src / n, tmp / n)
        same = sha256_file(tmp / n) == src_hash_before[n]
        b = (tmp / n).read_bytes()
        say(f"{n}: copied unchanged, identical {same}; old-prefix occurrences in it {b.count(old.encode('utf-8'))}")
        ok &= same
        del b

    # # ---- new paths exist?
    if not a.no_exist_check:
        exist = 0
        os.makedirs(a.log_dir, exist_ok=True)
        with open(os.path.join(a.log_dir, "repath_missing_images.log"), "a", encoding="utf-8") as lg:
            for k in keys_a:
                if os.path.isfile(k):
                    exist += 1
                else:
                    lg.write(f"{datetime.datetime.now().isoformat()}\t{k}\n")
        say(f"new image paths that exist on disk {exist} of {len(keys_a)} rows (missing {len(keys_a) - exist})")
        ok &= exist == rows

    # # ---- source untouched?
    unchanged = all(sha256_file(src / n) == h for n, h in src_hash_before.items())
    say(f"source build files unchanged (SHA256 before == after): {unchanged}")
    ok &= unchanged
    sizes = sum((tmp / n).stat().st_size for n in EXPECTED)
    if not ok:
        say(f"RESULT FAILED: checks did not pass; the new folder stays as {tmp.name} for inspection, nothing renamed")
        return 4
    os.rename(tmp, dst)
    say(f"RESULT OK: new build folder {dst.name} written next to {src.name}: {len(EXPECTED)} files, "
        f"{sizes / 1e9:.3f} GB, {time.perf_counter() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
