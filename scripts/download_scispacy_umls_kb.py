# Task 11: ONE-TIME download of the scispaCy UMLS entity-linker files (UMLS 2022AB, scispaCy 2023-04-23 build).
# Roman runs it, ONLY AFTER his UMLS licence is approved. Claude Code never runs it against the real server.
#
# The files are derived from the UMLS Metathesaurus (NLM). The UMLS licence forbids redistributing them, so they
# go to a local folder OUTSIDE the repository (default scispacy_umls_kb in configs/paths.yaml) and are never committed
# or shared. Nothing is uploaded: these are plain HTTPS GETs of public scispaCy URLs, with no data and no
# personal details. build_kad_umls_file.py then loads these local files fully offline.
#
# Usage: see RUN_UMLS_FILE_B.md, step 1. Exit codes: 0 OK, 2 licence flag missing, 3 not enough disk, 4 failure.
import argparse
import hashlib
import os
import shutil
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mimic_common as mc  # noqa: E402

BASE_URL = "https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy"
# # (relative URL, local name, size in bytes seen with a HEAD request on 2026-11-28)
FILES = [
    ("data/umls_semantic_type_tree.tsv", "umls_semantic_type_tree.tsv", 4_359),
    ("data/linkers/2023-04-23/umls/tfidf_vectorizer.joblib", "tfidf_vectorizer.joblib", 1_385_230),
    ("data/linkers/2023-04-23/umls/concept_aliases.json", "concept_aliases.json", 276_824_753),
    ("data/linkers/2023-04-23/umls/tfidf_vectors_sparse.npz", "tfidf_vectors_sparse.npz", 516_307_709),
    ("data/kbs/2023-04-23/umls_2022_ab_cat0129.jsonl", "umls_2022_ab_cat0129.jsonl", 658_702_592),
    ("data/linkers/2023-04-23/umls/nmslib_index.bin", "nmslib_index.bin", 759_058_072),
]
UA = {"User-Agent": "kad-reproduction-kb-download"}
MSG = ("STOPPED: --licence-approved was not given. The scispaCy UMLS linker files are derived from the UMLS\n"
       "Metathesaurus; download them only after the UMLS licence (UTS account) has been APPROVED.")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url, part, expected):
    # # download into <part>; resumes with an HTTP Range request when the server supports it
    have = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, headers=dict(UA, **({"Range": f"bytes={have}-"} if have else {})))
    with urllib.request.urlopen(req, timeout=60) as r:
        if have and r.status != 206:
            have = 0  # # no range support: start again
        total = int(r.headers.get("Content-Length", 0)) + have
        with open(part, "ab" if have else "wb") as fh:
            shutil.copyfileobj(r, fh, length=1 << 20)
    size = part.stat().st_size
    if total and size != total:
        raise IOError("incomplete download (size differs from Content-Length)")
    if expected and size != expected:
        print(f"   note: size {size} differs from the size recorded on 2026-11-28 ({expected})")
    return size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--licence-approved", action="store_true", help="# REQUIRED: the UMLS licence is approved")
    ap.add_argument("--dest", default=mc.P["scispacy_umls_kb"])
    ap.add_argument("--min-free-gb", type=float, default=5.0)
    ap.add_argument("--base-url", default=BASE_URL, help=argparse.SUPPRESS)  # # tests: local server
    a = ap.parse_args()
    if not a.licence_approved:
        print(MSG, file=sys.stderr)
        return 2
    dest = Path(a.dest)
    mc.refuse_inside_repo(dest)
    if "physionet" in str(dest.resolve()).lower():
        raise SystemExit("REFUSED: keep the UMLS linker files out of the PhysioNet data folders")
    need = sum(s for _, n, s in FILES if not (dest / n).is_file())
    probe = dest
    while not probe.exists():  # # nearest existing folder: check space before creating anything
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    if free - need < a.min_free_gb * 1e9:
        print(f"not enough disk: {free / 1e9:.1f} GB free, {need / 1e9:.2f} GB needed + {a.min_free_gb} GB margin",
              file=sys.stderr)
        return 3
    dest.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    got = 0
    try:
        for rel, name, expected in FILES:
            final, part = dest / name, dest / (name + ".part")
            if final.is_file():
                print(f"{name}: present ({final.stat().st_size / 1e6:.1f} MB), skipped")
                continue
            t = time.perf_counter()
            size = fetch(f"{a.base_url.rstrip('/')}/{rel}", part, expected if a.base_url == BASE_URL else 0)
            os.replace(part, final)
            got += size
            dt = time.perf_counter() - t
            print(f"{name}: {size / 1e6:.1f} MB in {dt:.0f} s ({size / 1e6 / max(dt, 1e-9):.1f} MB/s)")
    except Exception as e:  # noqa: BLE001
        print(f"FAILED: {type(e).__name__}: {e}. Run the same command again to resume.", file=sys.stderr)
        return 4
    with open(dest / "kb_sha256.txt", "w", encoding="utf-8") as fh:
        for _, name, _ in FILES:
            fh.write(f"{sha256(dest / name)}  {name}\n")
    total = sum((dest / n).stat().st_size for _, n, _ in FILES)
    print(f"done: {len(FILES)} files, {total / 1e9:.2f} GB in the folder ({got / 1e9:.2f} GB downloaded now) in "
          f"{time.perf_counter() - t0:.0f} s; SHA256 list written to kb_sha256.txt in the same folder")
    return 0


if __name__ == "__main__":
    sys.exit(main())
