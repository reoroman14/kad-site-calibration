# compare_trees.py: verify that a copied folder tree is byte-identical to its source.
# For every file under --src it computes SHA256 of the source file and of the same relative path under --dst.
# Prints ONLY aggregate counts (ok, different, missing, extra, bytes, time). Never prints a file name.
# Relative paths of problem files are written only to the log file given by --log (keep it outside the repo).
#
# Usage (PowerShell, from the code folder <CODE_ROOT>; example: compare a backup copy with the D: data):
#   .\.venv\Scripts\python.exe -I .\scripts\compare_trees.py --src <copy>\physionet --dst <DATA_ROOT>\physionet --log <DATA_ROOT>\physionet\_logs\compare_copy_to_D.log
import argparse
import hashlib
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

CHUNK = 4 * 1024 * 1024


def sha256_file(path):
    # # stream the file in 4 MB chunks so memory stays small
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(CHUNK)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def list_files(root):
    # # relative paths of all regular files under root (kept in memory only, never printed)
    out = []
    for d, _, files in os.walk(root):
        for f in files:
            full = os.path.join(d, f)
            out.append(os.path.relpath(full, root))
    return out


def check(args):
    rel, src, dst = args
    s = os.path.join(src, rel)
    t = os.path.join(dst, rel)
    if not os.path.isfile(t):
        return "missing", rel, 0
    try:
        size = os.path.getsize(s)
        if size != os.path.getsize(t):
            return "different", rel, size
        return ("ok" if sha256_file(s) == sha256_file(t) else "different"), rel, size
    except OSError as err:
        return "error", rel + "\t" + type(err).__name__, 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--log", required=True, help="# file for relative paths of problems (outside the repo)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    for p in (a.src, a.dst):
        if not os.path.isdir(p):
            print(f"STOP: folder not found ({'src' if p == a.src else 'dst'})")
            return 2
    if os.path.abspath(a.log).lower().startswith(os.path.abspath(os.path.dirname(os.path.dirname(__file__))).lower()):
        print("STOP: --log must be outside the code folder")
        return 2
    os.makedirs(os.path.dirname(os.path.abspath(a.log)), exist_ok=True)
    t0 = time.time()
    src_files = list_files(a.src)
    dst_files = set(list_files(a.dst))
    print(f"files in source: {len(src_files)}; files in destination: {len(dst_files)}")
    counts = {"ok": 0, "different": 0, "missing": 0, "error": 0}
    total_bytes = 0
    jobs = [(r, a.src, a.dst) for r in src_files]
    with open(a.log, "w", encoding="utf-8") as log, ThreadPoolExecutor(a.workers) as pool:
        for i, (status, rel, size) in enumerate(pool.map(check, jobs, chunksize=256), 1):
            counts[status] += 1
            total_bytes += size
            if status != "ok":
                log.write(f"{status}\t{rel}\n")
            if i % 50000 == 0:
                el = time.time() - t0
                print(f"  {i}/{len(jobs)} checked; ok {counts['ok']}, problems {i - counts['ok']}; {total_bytes / 1e9:.1f} GB; {el / 60:.1f} min")
        extra = dst_files - set(src_files)
        for r in sorted(extra):
            log.write(f"extra\t{r}\n")
    el = time.time() - t0
    print(f"SUMMARY ok {counts['ok']}, different {counts['different']}, missing {counts['missing']}, "
          f"error {counts['error']}, extra in destination {len(extra)}; {total_bytes / 1e9:.1f} GB hashed twice in {el / 60:.1f} min")
    return 0 if counts["ok"] == len(src_files) else 1


if __name__ == "__main__":
    sys.exit(main())
