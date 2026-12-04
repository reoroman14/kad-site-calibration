# Write a SHA256 manifest of every file under --root (sha256sum format: "<hash>  <relative/path>",
# forward slashes, sorted by path). The manifest lists individual files, so it must be written
# OUTSIDE this repository and outside --root. Prints only the file count, total bytes and the
# SHA256 of the manifest file itself.
#
# Usage: python -I scripts/sha256_manifest.py --root <folder> --out <manifest.txt>
import argparse
import hashlib
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def is_inside(path, root):
    p, r = Path(path).resolve(), Path(root).resolve()
    return p == r or r in p.parents


def sha256_file(path, chunk=8 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = Path(a.root).resolve()
    if not root.is_dir():
        print("ERROR: root folder not found")
        return 1
    if is_inside(a.out, REPO_ROOT) or is_inside(a.out, root):
        print("ERROR: --out must be outside the repository and outside --root")
        return 1

    rels = []
    for dirpath, _dirs, files in os.walk(root):
        for fn in files:
            rels.append(Path(dirpath, fn).relative_to(root).as_posix())
    rels.sort()
    total = 0
    lines = []
    for rel in rels:
        full = root / rel
        total += full.stat().st_size
        lines.append(f"{sha256_file(full)}  {rel}\n")

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        fh.writelines(lines)
    print(f"files hashed: {len(lines)}   total bytes: {total:,}")
    print(f"manifest SHA256: {sha256_file(a.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
