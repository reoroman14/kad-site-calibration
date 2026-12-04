# Safely extract .tar.gz archives FLAT into a NEW folder (generic). Prints aggregates only.
#
# Usage: python -I scripts/extract_tar_archives.py --archives <a.tar.gz> ... --out <NEW folder>
#            --strip-top images [--ext .png] [--workers 6] [--min-free-gb 60] [--need-bytes N] [--log-dir <dir>]
#
# Rules:
#   - refuses if --out exists or is inside this repository; never overwrites a file (open mode "xb");
#   - every member must be <strip-top>/<file name> with the wanted extension; anything else is skipped
#     and counted (names go only to <log-dir>); unsafe members (absolute, drive letter, "..", links,
#     devices) are refused by our own checks AND by Python's tarfile "data" filter;
#   - checks free disk space first: stops if less than --min-free-gb would remain afterwards;
#   - archives are opened read-only; size and modification time are compared before and after.
import argparse
import os
import shutil
import sys
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def is_inside(path, root):
    p, r = Path(path).resolve(), Path(root).resolve()
    return p == r or r in p.parents


def extract_one(job):
    archive, out, strip_top, ext = job
    out = os.path.realpath(out)
    res = {"archive": os.path.basename(archive), "files": 0, "bytes": 0, "skipped": [], "error": None}
    try:
        with tarfile.open(archive, mode="r|gz") as tf:
            for m in tf:
                name = m.name.replace("\\", "/")
                parts = [p for p in name.split("/") if p not in ("", ".")]
                if m.isdir() and parts == [strip_top]:
                    continue
                reason = None
                if name.startswith("/") or (len(name) > 1 and name[1] == ":") or ".." in parts \
                        or any(":" in p for p in parts):
                    reason = "unsafe path"
                elif not m.isfile():
                    reason = "not a regular file"
                elif len(parts) != 2 or parts[0] != strip_top:
                    reason = "not directly under the top folder"
                elif not parts[1].lower().endswith(ext):
                    reason = "unexpected extension"
                if reason:
                    res["skipped"].append((m.name, reason))
                    continue
                flat = m.replace(name=parts[1], deep=False)
                # # Python's own safety filter (raises on absolute paths, links, devices, escaping paths)
                flat = tarfile.data_filter(flat, out)
                dest = os.path.realpath(os.path.join(out, flat.name))
                if os.path.dirname(dest) != out:
                    res["skipped"].append((m.name, "resolves outside the output folder"))
                    continue
                src = tf.extractfile(m)
                with open(dest, "xb") as dst:
                    shutil.copyfileobj(src, dst, 8 << 20)
                res["files"] += 1
                res["bytes"] += m.size
    except Exception as err:  # noqa: BLE001
        res["error"] = f"{type(err).__name__}"
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archives", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--strip-top", required=True)
    ap.add_argument("--ext", default=".png")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--min-free-gb", type=float, default=60.0)
    ap.add_argument("--need-bytes", type=int, default=None)
    ap.add_argument("--log-dir", default=None)
    a = ap.parse_args()

    if os.path.exists(a.out):
        print("REFUSED: --out already exists")
        return 1
    if is_inside(a.out, REPO_ROOT) or (a.log_dir and is_inside(a.log_dir, REPO_ROOT)):
        print("REFUSED: --out / --log-dir inside the repository")
        return 1
    archives = sorted(a.archives)
    need = a.need_bytes if a.need_bytes is not None else sum(os.path.getsize(p) for p in archives)
    drive = os.path.splitdrive(os.path.abspath(a.out))[0] + os.sep
    free = shutil.disk_usage(drive).free
    remain = free - need
    print(f"free on {drive}: {free / 1e9:.1f} GB ({free / 2**30:.1f} GiB); needed {need / 1e9:.1f} GB; "
          f"would remain {remain / 1e9:.1f} GB (minimum {a.min_free_gb:.0f} GB)")
    if remain < a.min_free_gb * 1e9:
        print("STOPPED: not enough free space")
        return 3

    before = {p: (os.stat(p).st_size, os.stat(p).st_mtime_ns) for p in archives}
    os.makedirs(a.out)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        results = list(ex.map(extract_one, [(p, a.out, a.strip_top, a.ext.lower()) for p in archives]))
    secs = time.perf_counter() - t0
    after = {p: (os.stat(p).st_size, os.stat(p).st_mtime_ns) for p in archives}

    files = sum(r["files"] for r in results)
    nbytes = sum(r["bytes"] for r in results)
    skipped = sum(len(r["skipped"]) for r in results)
    errors = [r["archive"] for r in results if r["error"]]
    for r in results:
        print(f"  {r['archive']:<20} files {r['files']:>6}  bytes {r['bytes']:>15,}  skipped {len(r['skipped'])}"
              + (f"  ERROR {r['error']}" if r["error"] else ""))
    if a.log_dir and skipped:
        os.makedirs(a.log_dir, exist_ok=True)
        with open(os.path.join(a.log_dir, "tar_extract_skipped.log"), "a", encoding="utf-8") as fh:
            for r in results:
                for name, reason in r["skipped"]:
                    fh.write(f"{r['archive']}\t{reason}\t{name}\n")
    on_disk = sum(1 for e in os.scandir(a.out) if e.is_file())
    on_disk_bytes = sum(e.stat().st_size for e in os.scandir(a.out) if e.is_file())
    print(f"extracted: {files} files, {nbytes:,} bytes in {secs:.0f} s; skipped {skipped}; errors {len(errors)}")
    print(f"on disk in output folder: {on_disk} files, {on_disk_bytes:,} bytes")
    print(f"archives unchanged (size + mtime): {before == after}")
    ok = not errors and skipped == 0 and on_disk == files and before == after
    print("RESULT:", "OK" if ok else "PROBLEM")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
