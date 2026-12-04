# Read-only integrity check of .tar.gz archives (generic). Prints aggregates only, never member names.
#
# Usage: python -I scripts/verify_tar_archives.py --archives <a.tar.gz> [<b.tar.gz> ...]
#                                                 [--sha256-out <file outside the repo>] [--workers 4]
#                                                 [--expect-png N] [--log-dir <folder outside the repo>]
#
# For each archive, in ONE streaming pass over the file:
#   - SHA256 of the compressed file;
#   - full decompression through gzip to EOF (checks the gzip CRC-32 and length trailer);
#   - full tar parse (checks the tar headers / structure), every member's data is read;
#   - counts: members, .png files, other members; unsafe members (absolute path, drive letter, "..",
#     symlink, hard link, device / fifo). Unsafe member names go only to <log-dir>.
# Exit code 0 only if every archive is OK (and, with --expect-png, the PNG total matches).
import argparse
import collections
import gzip
import hashlib
import os
import sys
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def is_inside(path, root):
    p, r = Path(path).resolve(), Path(root).resolve()
    return p == r or r in p.parents


class HashingReader:
    # # file wrapper that hashes every byte read from the compressed archive
    def __init__(self, fh):
        self.fh = fh
        self.h = hashlib.sha256()
        self.n = 0

    def read(self, size=-1):
        b = self.fh.read(size)
        self.h.update(b)
        self.n += len(b)
        return b


def unsafe_reason(m):
    name = m.name.replace("\\", "/")
    parts = name.split("/")
    if name.startswith("/") or (len(name) > 1 and name[1] == ":"):
        return "absolute path or drive letter"
    if ".." in parts:
        return "'..' segment"
    if any(":" in p for p in parts):
        return "':' in name"
    if m.issym():
        return "symlink"
    if m.islnk():
        return "hard link"
    if m.isdev():
        return "device or fifo"
    return None


def check_archive(path):
    # # returns a dict of aggregates (+ unsafe names for the log only)
    t0 = time.perf_counter()
    res = {"archive": os.path.basename(path), "size": os.path.getsize(path), "ok": False, "error": None,
           "members": 0, "png": 0, "other": 0, "dirs": 0, "unsafe": [], "png_bytes": 0, "top": collections.Counter()}
    st0 = os.stat(path)
    try:
        with open(path, "rb") as raw:
            hr = HashingReader(raw)
            with gzip.GzipFile(fileobj=hr, mode="rb") as gz:
                with tarfile.open(fileobj=gz, mode="r|") as tf:
                    for m in tf:
                        res["members"] += 1
                        res["top"][m.name.replace("\\", "/").lstrip("./").split("/")[0]] += 1
                        reason = unsafe_reason(m)
                        if reason:
                            res["unsafe"].append((m.name, reason))
                        if m.isfile():
                            f = tf.extractfile(m)
                            while f.read(8 << 20):
                                pass
                            if m.name.lower().endswith(".png"):
                                res["png"] += 1
                                res["png_bytes"] += m.size
                            else:
                                res["other"] += 1
                        elif m.isdir():
                            res["dirs"] += 1
                            res["other"] += 1
                        else:
                            res["other"] += 1
                # # drain the gzip stream to EOF so its CRC-32 / length trailer is verified
                while gz.read(8 << 20):
                    pass
            # # any bytes after the gzip stream are still hashed
            while hr.read(8 << 20):
                pass
            res["sha256"] = hr.h.hexdigest()
            res["bytes_hashed"] = hr.n
        res["ok"] = not res["unsafe"] and res["bytes_hashed"] == res["size"]
    except Exception as err:  # noqa: BLE001
        res["error"] = type(err).__name__
    st1 = os.stat(path)
    res["unchanged"] = (st0.st_size, st0.st_mtime_ns) == (st1.st_size, st1.st_mtime_ns)
    res["seconds"] = time.perf_counter() - t0
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archives", nargs="+", required=True)
    ap.add_argument("--sha256-out", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--expect-png", type=int, default=None)
    ap.add_argument("--log-dir", default=None)
    a = ap.parse_args()
    for p in (a.sha256_out, a.log_dir):
        if p and is_inside(p, REPO_ROOT):
            print("ERROR: --sha256-out / --log-dir must be outside the repository")
            return 1
    archives = sorted(a.archives)
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        results = list(ex.map(check_archive, archives))

    all_ok = True
    tot = collections.Counter()
    print(f"{'archive':<20}{'bytes':>16}  {'members':>8}{'png':>8}{'other':>7}{'unsafe':>7}  {'gzip+tar':<9}{'s':>6}  sha256")
    for r in results:
        ok = r["ok"] and r["unchanged"]
        all_ok &= ok
        status = "OK" if ok else f"FAIL({r['error'] or ('unsafe' if r['unsafe'] else 'changed')})"
        print(f"{r['archive']:<20}{r['size']:>16,}  {r['members']:>8}{r['png']:>8}{r['other']:>7}{len(r['unsafe']):>7}  "
              f"{status:<9}{r['seconds']:>6.0f}  {r.get('sha256', '-')}")
        for k in ("size", "members", "png", "other", "png_bytes", "dirs"):
            tot[k] += r[k]
        tot["unsafe"] += len(r["unsafe"])
        tops = dict(r["top"])
        if len(tops) > 1 or (tops and next(iter(tops)) != "images"):
            print(f"    note: top-level names in {r['archive']}: {len(tops)} distinct (expected only 'images')")
    print(f"{'TOTAL':<20}{tot['size']:>16,}  {tot['members']:>8}{tot['png']:>8}{tot['other']:>7}{tot['unsafe']:>7}")
    print(f"PNG payload bytes (uncompressed): {tot['png_bytes']:,} ({tot['png_bytes'] / 2**30:.2f} GiB); "
          f"directory members: {tot['dirs']}")
    if a.expect_png is not None:
        match = tot["png"] == a.expect_png
        print(f"PNG total {tot['png']} vs expected {a.expect_png}: {'MATCH' if match else 'MISMATCH'}")
        all_ok &= match
    if a.log_dir and tot["unsafe"]:
        os.makedirs(a.log_dir, exist_ok=True)
        with open(os.path.join(a.log_dir, "tar_unsafe_members.log"), "a", encoding="utf-8") as fh:
            for r in results:
                for name, reason in r["unsafe"]:
                    fh.write(f"{r['archive']}\t{reason}\t{name}\n")
    if a.sha256_out:
        os.makedirs(os.path.dirname(os.path.abspath(a.sha256_out)), exist_ok=True)
        with open(a.sha256_out, "w", encoding="utf-8", newline="\n") as fh:
            for r in sorted(results, key=lambda r: r["archive"]):
                if "sha256" in r:
                    fh.write(f"{r['sha256']}  {r['archive']}\n")
        print(f"SHA256 list written ({sum('sha256' in r for r in results)} lines)")
    print("RESULT:", "ALL ARCHIVES OK" if all_ok else "FAILURE (see lines above)")
    return 0 if all_ok else 2


if __name__ == "__main__":
    sys.exit(main())
