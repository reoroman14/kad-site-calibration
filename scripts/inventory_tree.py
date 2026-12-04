# Aggregate inventory of a folder tree. Prints ONLY aggregates: counts, bytes, extensions,
# and folder names down to --max-name-depth. Folder names that look like patient / study / view IDs
# are never shown: they are replaced by <id-folder> and aggregated.
#
# Usage:
#   python -I scripts/inventory_tree.py --root <folder> [--max-name-depth 2] [--out-manifest <file>]
#                                       [--describe-tables]
#
# --out-manifest     writes one line per file (relative path <TAB> bytes) to a file that must be OUTSIDE
#                    this repository (individual file names never go to the console or into the repo).
# --describe-tables  for every .csv: data-row count and column names (header only, never a row);
#                    for every .json: size and number of top-level keys (or list length). Files deeper
#                    than --max-name-depth, or with ID-like names, are shown as <file #n>.
import argparse
import collections
import csv
import json
import os
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# # names that look like patient / study / view / subject IDs, long numbers or hashes
ID_PATTERN = re.compile(
    r"(?i)^(patient|pat|study|subject|sub|case|view|p|s)[-_]?\d+([-_.].*)?$"
    r"|^\d{3,}([-_.].*)?$"
    r"|^[0-9a-f]{8,}$")
ARCHIVE_EXTS = {".zip", ".tar", ".gz", ".tgz", ".bz2", ".xz", ".7z", ".rar",
                ".pkl", ".pickle", ".pt", ".pth", ".npy", ".npz", ".h5", ".hdf5", ".parquet", ".joblib"}


def is_id(name):
    return bool(ID_PATTERN.match(name))


def display_parts(rel_parts):
    # # folder path for display, with ID-like components hidden
    return "/".join("<id-folder>" if is_id(p) else p for p in rel_parts)


def is_inside(path, root):
    p, r = Path(path).resolve(), Path(root).resolve()
    return p == r or r in p.parents


def ext_of(name):
    low = name.lower()
    for double in (".tar.gz", ".nii.gz", ".csv.gz"):
        if low.endswith(double):
            return double
    return os.path.splitext(low)[1] or "<none>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--max-name-depth", type=int, default=2)
    ap.add_argument("--out-manifest", default=None)
    ap.add_argument("--describe-tables", action="store_true")
    a = ap.parse_args()

    root = Path(a.root).resolve()
    if not root.is_dir():
        print("ERROR: root folder not found")
        return 1
    if a.out_manifest and is_inside(a.out_manifest, REPO_ROOT):
        print("ERROR: --out-manifest must be outside the repository")
        return 1

    total_files = total_bytes = 0
    by_ext = collections.defaultdict(lambda: [0, 0])
    # # folder key (displayed path, depth <= max) -> files, bytes, ext counter, set of real folders merged
    by_folder = collections.defaultdict(lambda: {"files": 0, "bytes": 0, "ext": collections.Counter(), "merged": set()})
    tables = []
    manifest = []

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        rel_dir = Path(dirpath).relative_to(root).parts
        for fn in sorted(filenames):
            full = os.path.join(dirpath, fn)
            size = os.path.getsize(full)
            ext = ext_of(fn)
            total_files += 1
            total_bytes += size
            by_ext[ext][0] += 1
            by_ext[ext][1] += size
            # # attribute the file to every ancestor folder down to max depth
            for d in range(1, min(len(rel_dir), a.max_name_depth) + 1):
                key = display_parts(rel_dir[:d])
                f = by_folder[key]
                f["files"] += 1
                f["bytes"] += size
                f["ext"][ext] += 1
                f["merged"].add(rel_dir[:d])
            if not rel_dir:
                by_folder["<root files>"]["files"] += 1
                by_folder["<root files>"]["bytes"] += size
                by_folder["<root files>"]["ext"][ext] += 1
            if a.out_manifest:
                manifest.append((Path(full).relative_to(root).as_posix(), size))
            if a.describe_tables and ext in (".csv", ".json"):
                tables.append((rel_dir, fn, full, ext, size))

    print(f"root: {root}")
    print(f"total files: {total_files}   total bytes: {total_bytes:,} ({total_bytes / 2**30:.3f} GiB)")
    print("\nby extension:")
    for ext, (n, b) in sorted(by_ext.items(), key=lambda kv: -kv[1][1]):
        print(f"  {ext:<10} files {n:>7}   bytes {b:>16,}")
    print(f"\nby folder (names down to depth {a.max_name_depth}; ID-like names hidden as <id-folder>):")
    for key in sorted(by_folder):
        f = by_folder[key]
        merged = len(f["merged"])
        tag = f"  [{merged} folders aggregated]" if merged > 1 else ""
        exts = ", ".join(f"{e} {n}" for e, n in f["ext"].most_common())
        print(f"  {key:<45} files {f['files']:>7}   bytes {f['bytes']:>16,}   ({exts}){tag}")

    archives = {e: v for e, v in by_ext.items() if e in ARCHIVE_EXTS}
    print("\narchive / serialized files:", "none" if not archives else
          ", ".join(f"{e}: {n} files, {b:,} bytes" for e, (n, b) in archives.items()))

    if a.describe_tables:
        print("\ntables (.csv: data rows + column names; .json: size + top-level keys):")
        hidden = 0
        for rel_dir, fn, full, ext, size in tables:
            if len(rel_dir) + 1 <= a.max_name_depth and not is_id(fn) and not any(is_id(p) for p in rel_dir):
                label = "/".join(list(rel_dir) + [fn])
            else:
                hidden += 1
                label = f"{display_parts(rel_dir)}/<file #{hidden}>"
            if ext == ".csv":
                with open(full, "r", encoding="utf-8-sig", newline="") as fh:
                    reader = csv.reader(fh)
                    header = next(reader, [])
                    rows = sum(1 for _ in reader)
                print(f"  {label}: {rows} data rows, {len(header)} columns: {header}")
            else:
                with open(full, "r", encoding="utf-8") as fh:
                    obj = json.load(fh)
                if isinstance(obj, dict):
                    shape = f"dict with {len(obj)} top-level keys"
                elif isinstance(obj, list):
                    shape = f"list with {len(obj)} elements"
                else:
                    shape = type(obj).__name__
                print(f"  {label}: {size:,} bytes, {shape}")

    if a.out_manifest:
        os.makedirs(os.path.dirname(os.path.abspath(a.out_manifest)), exist_ok=True)
        with open(a.out_manifest, "w", encoding="utf-8") as fh:
            for rel, size in manifest:
                fh.write(f"{rel}\t{size}\n")
        print(f"\nper-file manifest written outside the repository ({len(manifest)} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
