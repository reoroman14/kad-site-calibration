# Script 3 (Task 10): pre-resized copy of MIMIC-CXR-JPG. Roman runs it; Claude Code never does.
#
# Mirrors <src-root>\files\p1#\...\*.jpg into <dst-root>\files\... so that the SHORTER side is --size px
# (aspect ratio kept, Lanczos, no crop). Images whose shorter side is already <= --size are copied byte for byte.
# JPEG quality 95; the image mode is kept (MIMIC-CXR-JPG is 8-bit grayscale, mode 'L').
# - resumable: an output that already exists and decodes correctly is skipped; existing files are NEVER
#   overwritten (writes go to '<name>.part', then an atomic rename that fails if the target exists);
# - checks free disk space first and stops if less than --min-free-gb would remain;
# - prints progress as counts and images/s only; per-file failures go only to <log-dir>\resize_failures.log;
# - optional --manifest: SHA256 list of all outputs under <manifest-dir> at the end.
#
# Usage (from the code folder, <CODE_ROOT>): see RUN_MIMIC_PREPROCESS.md. Defaults come from configs/paths.yaml.
import argparse
import datetime
import hashlib
import os
import shutil
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image  # noqa: E402

import mimic_common as mc  # noqa: E402


def list_sources(src_root):
    # # relative paths "files/p1#/p########/s########/<dicom>.jpg": from IMAGE_FILENAMES if present, else a walk
    # # of <src-root>\files (never of a drive root)
    fn = Path(src_root) / "IMAGE_FILENAMES"
    if fn.is_file():
        rels = [ln.strip().replace("\\", "/") for ln in fn.read_text(encoding="utf-8").splitlines() if ln.strip()]
        return [r for r in rels if r.lower().endswith(".jpg")], "IMAGE_FILENAMES"
    files_dir = Path(src_root) / "files"
    assert files_dir.is_dir(), "neither IMAGE_FILENAMES nor a files folder was found under --src-root"
    rels = []
    for d, _dirs, fs in os.walk(files_dir):
        for f in fs:
            if f.lower().endswith(".jpg"):
                rels.append(Path(d, f).relative_to(src_root).as_posix())
    return sorted(rels), "walk"


def output_ok(path, size):
    # # an existing output counts as done if it decodes fully and its shorter side is <= size
    try:
        with Image.open(path) as im:
            im.load()
            return min(im.size) <= size
    except Exception:  # noqa: BLE001
        return False


def work(job):
    # # returns (status, rel, info): status in {done, skipped, failed}
    rel, src_root, dst_root, size, quality = job
    src = os.path.join(src_root, *rel.split("/"))
    dst = os.path.join(dst_root, *rel.split("/"))
    if os.path.exists(dst):
        return ("skipped", rel, "") if output_ok(dst, size) else ("failed", rel, "existing output invalid (not overwritten)")
    part = dst + ".part"
    try:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with Image.open(src) as im:
            w, h = im.size
            if min(w, h) <= size:
                shutil.copyfile(src, part)
                kind = "copied"
            else:
                if w <= h:
                    nw, nh = size, max(1, round(h * size / w))
                else:
                    nw, nh = max(1, round(w * size / h)), size
                im.load()
                out = im.resize((nw, nh), Image.Resampling.LANCZOS)
                save_kw = {"quality": quality}
                if out.mode not in ("L", "RGB"):
                    out = out.convert("L" if out.mode in ("I", "I;16", "F", "LA") else "RGB")
                if out.mode == "RGB":
                    save_kw["subsampling"] = 0
                out.save(part, "JPEG", **save_kw)
                kind = "resized"
        os.rename(part, dst)
        return "done", rel, kind
    except FileExistsError:
        if os.path.exists(part):
            os.remove(part)
        return "failed", rel, "target appeared meanwhile (not overwritten)"
    except Exception as err:  # noqa: BLE001
        if os.path.exists(part):
            try:
                os.remove(part)
            except OSError:
                pass
        return "failed", rel, type(err).__name__


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-root", default=mc.P["mimic_cxr_jpg"])
    ap.add_argument("--dst-root", default=mc.P["mimic_cxr_jpg_512"])
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--quality", type=int, default=95)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--log-dir", default=mc.P["physionet_logs"])
    ap.add_argument("--min-free-gb", type=float, default=20.0)
    ap.add_argument("--est-kb-per-image", type=float, default=65.0, help="# size estimate of one output image")
    ap.add_argument("--manifest", action="store_true")
    ap.add_argument("--manifest-dir", default=mc.P["derived_manifests"])
    ap.add_argument("--limit", type=int, default=None, help="# only the first N images (testing)")
    a = ap.parse_args()

    mc.refuse_inside_repo(a.dst_root, a.log_dir, a.manifest_dir)
    if mc.is_inside(a.dst_root, a.src_root):
        raise SystemExit("REFUSED: --dst-root must not be inside --src-root (inputs are never modified)")
    rels, source = list_sources(a.src_root)
    if a.limit is not None:
        rels = rels[:a.limit]
    assert rels, "no source images found"
    todo = [r for r in rels if not os.path.exists(os.path.join(a.dst_root, *r.split("/")))]
    need = len(todo) * a.est_kb_per_image * 1024
    os.makedirs(a.dst_root, exist_ok=True)
    free = shutil.disk_usage(a.dst_root).free
    print(f"source list: {len(rels)} images ({source}); outputs already present {len(rels) - len(todo)}; "
          f"estimated need {need / 1e9:.1f} GB; free {free / 1e9:.1f} GB")
    if free - need < a.min_free_gb * 1e9:
        print(f"STOPPED: less than {a.min_free_gb:.0f} GB would remain free")
        return 3

    jobs = [(r, a.src_root, a.dst_root, a.size, a.quality) for r in rels]
    counts = {"done": 0, "skipped": 0, "failed": 0, "resized": 0, "copied": 0}
    t0 = time.perf_counter()
    every = max(1000, len(jobs) // 100)
    os.makedirs(a.log_dir, exist_ok=True)
    log_path = os.path.join(a.log_dir, "resize_failures.log")
    with Pool(a.workers) as pool, open(log_path, "a", encoding="utf-8") as log:
        for i, (status, rel, info) in enumerate(pool.imap_unordered(work, jobs, chunksize=64), 1):
            counts[status] += 1
            if status == "done":
                counts[info] += 1
            elif status == "failed":
                log.write(f"{datetime.datetime.now().isoformat()}\t{info}\t{rel}\n")
            if i % every == 0 or i == len(jobs):
                el = time.perf_counter() - t0
                print(f"  {i}/{len(jobs)}: done {counts['done']} (resized {counts['resized']}, copied {counts['copied']}), "
                      f"skipped {counts['skipped']}, failed {counts['failed']}; {i / el:.0f} images/s", flush=True)
    el = time.perf_counter() - t0
    print(f"finished in {el / 60:.1f} min: {counts}")

    if a.manifest:
        mc.refuse_inside_repo(a.manifest_dir)
        os.makedirs(a.manifest_dir, exist_ok=True)
        mpath = os.path.join(a.manifest_dir, f"{Path(a.dst_root).name}_sha256.txt")
        n = 0
        with open(mpath, "w", encoding="utf-8", newline="\n") as fh:
            for r in sorted(rels):
                p = os.path.join(a.dst_root, *r.split("/"))
                if os.path.isfile(p):
                    fh.write(f"{sha256_file(p)}  {r}\n")
                    n += 1
        print(f"manifest: {n} files; manifest SHA256 {sha256_file(mpath)}")
    return 0 if counts["failed"] == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
