# Safely extract a zip archive into a NEW folder, printing only aggregate counts.
#
# Usage: python -I scripts/extract_zip_safe.py <zip> <new_output_dir> [--strip-top DIRNAME] [--inspect]
#
# - Refuses to run if the output folder already exists.
# - Rejects absolute paths, drive letters and ".." components (zip-slip).
# - --strip-top removes one leading folder name from every member, so that an archive whose
#   members all start with "test_data/" can be extracted directly into ...\test_data\.
# - Never prints member names; prints only counts and sizes.
#
# The safety rules live in member_parts() / extract_members() and are reused by
# scripts/verify_extract_radgraph.py.
import argparse
import collections
import os
import shutil
import sys
import zipfile


def member_parts(name, strip_top=None):
    # # returns (list_of_path_parts, None) for a safe member, or (None, reason) for an unsafe one.
    # # An empty list means "nothing to write" (the stripped top folder itself).
    norm = name.replace("\\", "/")
    if norm.startswith("/") or (len(norm) > 1 and norm[1] == ":"):
        return None, "absolute path or drive letter"
    raw_parts = norm.split("/")
    if ".." in raw_parts:
        return None, "'..' segment"
    parts = [p for p in raw_parts if p not in ("", ".")]
    if any(":" in p for p in parts):
        return None, "drive letter or ':' in name"
    if strip_top is not None:
        if not parts or parts[0] != strip_top:
            return None, "outside the expected top-level folder"
        parts = parts[1:]
    return parts, None


def single_top_folder(infos):
    # # the one top-level folder shared by every member, or None
    tops = {i.filename.replace("\\", "/").lstrip("/").split("/")[0] for i in infos}
    if len(tops) == 1:
        top = next(iter(tops))
        if all("/" in i.filename.replace("\\", "/") or i.is_dir() for i in infos):
            return top
    return None


def unsafe_members(infos, strip_top=None):
    # # list of (member_name, reason) for every unsafe member (names are for log files only)
    out = []
    for i in infos:
        _parts, reason = member_parts(i.filename, strip_top)
        if reason:
            out.append((i.filename, reason))
    return out


def extract_members(z, out_root, strip_top=None):
    # # extracts every safe member below out_root (which must already exist); returns
    # # (n_files, n_bytes, n_skipped_unsafe). Callers should refuse archives with unsafe members first.
    out_root = os.path.realpath(out_root)
    n_files = n_bytes = n_unsafe = 0
    for i in z.infolist():
        parts, reason = member_parts(i.filename, strip_top)
        if reason:
            n_unsafe += 1
            continue
        if not parts or i.is_dir():
            continue
        dest = os.path.realpath(os.path.join(out_root, *parts))
        if os.path.commonpath([dest, out_root]) != out_root:
            n_unsafe += 1
            continue
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with z.open(i) as src, open(dest, "xb") as dst:
            shutil.copyfileobj(src, dst, 8 << 20)
        n_files += 1
        n_bytes += i.file_size
    return n_files, n_bytes, n_unsafe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zip")
    ap.add_argument("out")
    ap.add_argument("--strip-top", default=None)
    ap.add_argument("--inspect", action="store_true", help="# only print structure counts, extract nothing")
    a = ap.parse_args()

    with zipfile.ZipFile(a.zip) as z:
        infos = z.infolist()
        tops = collections.Counter(i.filename.replace("\\", "/").split("/")[0] for i in infos)
        exts = collections.Counter(os.path.splitext(i.filename)[1].lower() for i in infos if not i.is_dir())
        print(f"members: {len(infos)}  dirs: {sum(i.is_dir() for i in infos)}  "
              f"files by extension: {dict(exts)}  distinct top-level names: {len(tops)}  "
              f"uncompressed GB: {sum(i.file_size for i in infos) / 1e9:.3f}")
        if a.strip_top is not None:
            print(f"members under '{a.strip_top}/': {tops.get(a.strip_top, 0)} of {len(infos)}")
        if a.inspect:
            # # only reveal the top-level name if there is exactly one (a folder name, not a file name)
            if len(tops) == 1:
                print("single top-level folder:", next(iter(tops)))
            return 0

        if os.path.exists(a.out):
            print("ERROR: output folder already exists; refusing to overwrite")
            return 1
        os.makedirs(a.out)
        n_files, n_bytes, n_unsafe = extract_members(z, a.out, a.strip_top)
        print(f"extracted files: {n_files}  bytes: {n_bytes}  skipped unsafe/outside-prefix: {n_unsafe}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
