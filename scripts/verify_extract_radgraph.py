# Verify and extract the PhysioNet RadGraph 1.0.0 zip. Roman runs this himself on the real file;
# Claude Code only tests it on synthetic zips.
#
# Usage (see RUN_RADGRAPH.md):
#   python -I scripts/verify_extract_radgraph.py --zip <RadGraph zip> --out <NEW folder> --log-dir <log folder>
#
# What it does (console output = aggregates only, never anything from inside a file):
#   1. refuses to run if --zip does not exist, if --out exists, or if --out / --log-dir are inside this repo;
#   2. prints the zip's size and SHA256 (the zip is opened read-only and never modified);
#   3. CRC-tests every member (what zipfile.testzip does, but counting all bad members);
#   4. refuses archives with unsafe member paths (absolute, drive letter, '..'), then extracts with the
#      same rules as scripts/extract_zip_safe.py, stripping a single top-level folder;
#   5. verifies every file listed in SHA256SUMS.txt: prints counts ok / bad / missing / extra;
#      names of failing or extra files go ONLY to <log-dir>/radgraph_verify_failures.log;
#   6. prints names and sizes of the entries at the top level of the extracted folder only.
# Exit code 0 only if CRC is OK and bad = missing = 0 (and SHA256SUMS.txt was found, no unsafe members).
import argparse
import datetime
import hashlib
import os
import re
import sys
import zipfile
import zlib
from pathlib import Path

# # our own helper module in the same folder (python -I does not add the script folder automatically)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_zip_safe import extract_members, single_top_folder, unsafe_members  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
SUMS_NAME = "sha256sums.txt"
SUMS_LINE = re.compile(r"^([0-9a-fA-F]{64})\s+\*?(.+?)\s*$")
EXIT_OK, EXIT_ARGS, EXIT_CRC, EXIT_UNSAFE, EXIT_NO_SUMS, EXIT_VERIFY, EXIT_ZIP_CHANGED = 0, 1, 2, 3, 4, 5, 6


def is_inside(path, root):
    p, r = Path(path).resolve(), Path(root).resolve()
    return p == r or r in p.parents


def sha256_file(path, chunk=8 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


class FailureLog:
    # # the only place where individual file / member names are written
    def __init__(self, log_dir):
        self.path = os.path.join(log_dir, "radgraph_verify_failures.log")
        self.n = 0
        os.makedirs(log_dir, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(f"\n=== verify_extract_radgraph run {datetime.datetime.now().isoformat()} ===\n")

    def write(self, kind, name):
        self.n += 1
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(f"{kind}\t{name}\n")


def crc_test(z, flog):
    # # reads every member completely; zipfile raises on a CRC-32 mismatch at the end of a member
    bad = 0
    for info in z.infolist():
        if info.is_dir():
            continue
        try:
            with z.open(info) as fh:
                while fh.read(8 << 20):
                    pass
        except (zipfile.BadZipFile, zlib.error, EOFError, OSError) as err:
            bad += 1
            flog.write(f"CRC_FAIL ({type(err).__name__})", info.filename)
    return bad


def find_sums(out_dir):
    # # shallowest SHA256SUMS.txt in the extracted tree (case-insensitive)
    found = []
    for dirpath, _dirs, files in os.walk(out_dir):
        for fn in files:
            if fn.lower() == SUMS_NAME:
                found.append(os.path.join(dirpath, fn))
    found.sort(key=lambda p: (p.count(os.sep), p))
    return found[0] if found else None


def verify_sums(sums_path, out_dir, flog):
    base = Path(sums_path).parent
    listed = {}
    malformed = 0
    with open(sums_path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.strip():
                continue
            m = SUMS_LINE.match(line)
            if not m:
                malformed += 1
                continue
            rel = m.group(2).replace("\\", "/")
            if rel.startswith("./"):
                rel = rel[2:]
            listed[rel] = m.group(1).lower()
    ok = bad = missing = 0
    for rel, digest in sorted(listed.items()):
        p = base / rel
        if not is_inside(p, base):
            bad += 1
            flog.write("BAD_LISTED_PATH", rel)
        elif not p.is_file():
            missing += 1
            flog.write("MISSING", rel)
        elif sha256_file(p) != digest:
            bad += 1
            flog.write("BAD_HASH", rel)
        else:
            ok += 1
    extra = 0
    sums_resolved = Path(sums_path).resolve()
    for dirpath, _dirs, files in os.walk(out_dir):
        for fn in files:
            p = Path(dirpath, fn).resolve()
            if p == sums_resolved:
                continue
            rel = p.relative_to(base.resolve()).as_posix() if is_inside(p, base) else None
            if rel is None or rel not in listed:
                extra += 1
                flog.write("EXTRA", Path(dirpath, fn).relative_to(out_dir).as_posix())
    return ok, bad, missing, extra, malformed, len(listed)


def top_level_summary(out_dir):
    lines = []
    for entry in sorted(os.scandir(out_dir), key=lambda e: e.name.lower()):
        if entry.is_file():
            lines.append(f"  file    {entry.name:<45} {entry.stat().st_size:>16,} bytes")
        elif entry.is_dir():
            n = b = 0
            for dirpath, _d, files in os.walk(entry.path):
                for fn in files:
                    n += 1
                    b += os.path.getsize(os.path.join(dirpath, fn))
            lines.append(f"  folder  {entry.name + '/':<45} {b:>16,} bytes in {n} files")
    return lines


def main():
    ap = argparse.ArgumentParser(description="Verify and extract the PhysioNet RadGraph zip (aggregates only).")
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--log-dir", required=True)
    a = ap.parse_args()

    # # 1. refusals
    if not os.path.isfile(a.zip):
        print("REFUSED: --zip does not exist")
        return EXIT_ARGS
    if os.path.exists(a.out):
        print("REFUSED: --out already exists (it must be a NEW folder)")
        return EXIT_ARGS
    if is_inside(a.out, REPO_ROOT):
        print("REFUSED: --out is inside the code repository")
        return EXIT_ARGS
    if is_inside(a.log_dir, REPO_ROOT):
        print("REFUSED: --log-dir is inside the code repository")
        return EXIT_ARGS
    flog = FailureLog(a.log_dir)
    try:
        return run(a, flog)
    except Exception as err:  # noqa: BLE001
        # # sanitised: the message (which may contain a path) goes to the log only
        flog.write(f"EXCEPTION {type(err).__name__}", str(err))
        print(f"FAILED with {type(err).__name__} (details in the log)")
        return EXIT_VERIFY


def run(a, flog):
    st0 = os.stat(a.zip)

    # # 2. size and SHA256
    print(f"zip size: {st0.st_size:,} bytes ({st0.st_size / 2**20:.1f} MiB)")
    print(f"zip SHA256: {sha256_file(a.zip)}")

    with zipfile.ZipFile(a.zip, "r") as z:
        infos = z.infolist()
        n_files = sum(not i.is_dir() for i in infos)
        print(f"zip members: {len(infos)} ({n_files} files), uncompressed {sum(i.file_size for i in infos):,} bytes")

        # # 3. CRC test
        n_bad_crc = crc_test(z, flog)
        print("CRC test: OK" if n_bad_crc == 0 else f"CRC test: {n_bad_crc} bad member(s) (names in the log)")
        if n_bad_crc:
            print("nothing extracted")
            return EXIT_CRC

        # # 4. safe extraction (refuse the whole archive if any member is unsafe)
        top = single_top_folder(infos)
        unsafe = unsafe_members(infos, top)
        if unsafe:
            for name, reason in unsafe:
                flog.write(f"UNSAFE_MEMBER ({reason})", name)
            print(f"REFUSED: {len(unsafe)} unsafe member path(s) (names in the log); nothing extracted")
            return EXIT_UNSAFE
        os.makedirs(a.out)
        n_x, b_x, n_skip = extract_members(z, a.out, top)
        print(f"extracted: {n_x} files, {b_x:,} bytes; single top-level folder stripped: {'yes' if top else 'no'}")

    # # 5. SHA256SUMS.txt verification
    sums = find_sums(a.out)
    ok = bad = missing = extra = 0
    if sums is None:
        print("SHA256SUMS.txt: NOT FOUND in the extracted tree")
    else:
        ok, bad, missing, extra, malformed, n_listed = verify_sums(sums, a.out, flog)
        where = "top level" if Path(sums).parent.resolve() == Path(a.out).resolve() else "subfolder"
        print(f"SHA256SUMS.txt ({where}): {n_listed} files listed; ok {ok}, bad {bad}, missing {missing}, "
              f"extra {extra}" + (f", malformed lines {malformed}" if malformed else ""))

    # # 6. top-level entries only
    print("top level of the extracted folder:")
    for line in top_level_summary(a.out):
        print(line)

    st1 = os.stat(a.zip)
    zip_unchanged = (st1.st_size, st1.st_mtime_ns) == (st0.st_size, st0.st_mtime_ns)
    print(f"zip unchanged (size and modification time): {zip_unchanged}")
    print(f"detail log entries written: {flog.n}  ->  {flog.path}")

    if sums is None:
        return EXIT_NO_SUMS
    if not zip_unchanged:
        return EXIT_ZIP_CHANGED
    if bad or missing:
        return EXIT_VERIFY
    print("RESULT: OK")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
