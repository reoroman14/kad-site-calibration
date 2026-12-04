# Download ONLY the PadChest images listed in the KAD subset plan, member by member, with HTTP Range
# requests (no full zip download). Roman runs this; see RUN_PADCHEST.md.
#
# - resumable: a member whose final file already exists (correct size) is skipped; existing files are
#   never overwritten (data goes to "<name>.part" first, then an atomic rename that fails if the target exists);
# - every member is checked against the CRC-32 and size from the zip's central directory;
# - at most 2 connections (one requests.Session per worker), a short pause after every request;
# - console output: aggregate progress only. Per-file failures go ONLY to <log-dir>\padchest_range_failures.log;
# - the private base link is read at run time and never printed or logged.
#
# Usage: python -I scripts/padchest_range_download.py [--plan ...kad_subset_plan.tsv]
#            [--out <padchest_images_subset>] [--log-dir <padchest_logs>]   (defaults: configs/paths.yaml)
#            [--connections 2] [--pause 0.2] [--limit N] [--zips 0 1 ...] [--min-free-gb 20]
import argparse
import collections
import datetime
import json
import os
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import padchest_http_zip as hz  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
DEF_PLAN = hz.P["padchest_subset_plan"]
DEF_OUT = hz.P["padchest_images_subset"]
DEF_LOGS = hz.P["padchest_logs"]
DEF_CD = hz.P["padchest_central_dirs"]
MAX_CONNECTIONS = 2


def is_inside(path, root):
    p, r = Path(path).resolve(), Path(root).resolve()
    return p == r or r in p.parents


class FailLog:
    def __init__(self, log_dir):
        os.makedirs(log_dir, exist_ok=True)
        self.path = os.path.join(log_dir, "padchest_range_failures.log")
        self.lock = threading.Lock()
        self.n = 0

    def write(self, z, name, reason):
        with self.lock:
            self.n += 1
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(f"{datetime.datetime.now().isoformat()}\tzip {z}\t{reason}\t{name}\n")


def central_dir(client, z, cache_dir):
    # # cached copy of the central directory (member names, offsets, CRCs) outside the repository
    os.makedirs(cache_dir, exist_ok=True)
    p = os.path.join(cache_dir, f"{z}.cd.json")
    if os.path.isfile(p):
        with open(p, "r", encoding="utf-8") as fh:
            return json.load(fh)
    cd = hz.read_central_directory(client, z)
    entries = {e["name"]: e for e in cd["entries"]}
    with open(p + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(entries, fh)
    os.replace(p + ".tmp", p)
    return entries


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default=DEF_PLAN)
    ap.add_argument("--out", default=DEF_OUT)
    ap.add_argument("--log-dir", default=DEF_LOGS)
    ap.add_argument("--cd-cache-dir", default=DEF_CD)
    ap.add_argument("--base-file", default=hz.DEFAULT_BASE_FILE)
    ap.add_argument("--connections", type=int, default=2)
    ap.add_argument("--pause", type=float, default=0.2)
    ap.add_argument("--limit", type=int, default=None, help="# only the first N planned members (testing)")
    ap.add_argument("--zips", type=int, nargs="*", default=None, help="# restrict to these zip numbers")
    ap.add_argument("--min-free-gb", type=float, default=20.0)
    a = ap.parse_args()

    for p in (a.out, a.log_dir, a.cd_cache_dir):
        if is_inside(p, REPO_ROOT):
            print("REFUSED: --out / --log-dir / --cd-cache-dir must be outside the repository")
            return 1
    conns = max(1, min(a.connections, MAX_CONNECTIONS))

    plan = []
    with open(a.plan, "r", encoding="utf-8") as fh:
        next(fh)
        for line in fh:
            z, member, size = line.rstrip("\n").split("\t")
            if a.zips is None or int(z) in a.zips:
                plan.append((int(z), member, int(size)))
    if a.limit is not None:
        plan = plan[:a.limit]

    os.makedirs(a.out, exist_ok=True)
    todo, done_before, bad_existing = [], 0, 0
    flog = FailLog(a.log_dir)
    for z, member, size in plan:
        dest = os.path.join(a.out, os.path.basename(member))
        if os.path.exists(dest):
            if os.path.getsize(dest) == size:
                done_before += 1
            else:
                bad_existing += 1
                flog.write(z, member, "existing file has a different size (not overwritten)")
            continue
        todo.append((z, member, size))
    need = sum(s for _, _, s in todo)
    free = shutil.disk_usage(os.path.abspath(a.out)).free
    print(f"planned {len(plan)} members; already present {done_before}; existing with wrong size {bad_existing}; "
          f"to download {len(todo)} ({need / 1e9:.2f} GB); free {free / 1e9:.1f} GB; connections {conns}")
    if free - need < a.min_free_gb * 1e9:
        print(f"STOPPED: less than {a.min_free_gb:.0f} GB would remain free on the target drive")
        return 3
    if not todo:
        print("nothing to do")
        return 0 if bad_existing == 0 else 2

    base = hz.load_base(a.base_file)
    clients = [hz.RangeClient(base, pause_s=a.pause) for _ in range(conns)]
    try:
        cds = {z: central_dir(clients[0], z, a.cd_cache_dir) for z in sorted({z for z, _, _ in todo})}
    except hz.NetError as err:
        print(f"network problem while reading central directories: {err}")
        return 3

    lock = threading.Lock()
    stats = collections.Counter()
    t0 = time.perf_counter()
    local = threading.local()
    pool_ids = iter(range(conns))

    def client():
        if not hasattr(local, "c"):
            with lock:
                local.c = clients[next(pool_ids)]
        return local.c

    def work(item):
        z, member, size = item
        e = cds[z].get(member)
        if e is None:
            flog.write(z, member, "not in the remote central directory")
            return "failed", 0
        if e["usize"] != size:
            flog.write(z, member, "central-directory size differs from the listing")
            return "failed", 0
        dest = os.path.join(a.out, os.path.basename(member))
        for attempt in range(3):
            try:
                raw, ok = hz.fetch_member(client(), z, e)
            except (hz.NetError, ValueError, Exception) as err:  # noqa: BLE001
                reason = f"{type(err).__name__}"
                time.sleep(2 * (attempt + 1))
                continue
            if not ok:
                reason = "CRC-32 or size mismatch"
                continue
            part = dest + ".part"
            with open(part, "wb") as fh:
                fh.write(raw)
            try:
                os.rename(part, dest)  # # fails if dest exists: never overwrite
            except FileExistsError:
                os.remove(part)
                flog.write(z, member, "target appeared meanwhile (not overwritten)")
                return "failed", 0
            return "ok", len(raw)
        flog.write(z, member, f"failed after 3 attempts ({reason})")
        return "failed", 0

    with ThreadPoolExecutor(max_workers=conns) as ex:
        futs = [ex.submit(work, it) for it in todo]
        for i, f in enumerate(as_completed(futs), 1):
            status, nbytes = f.result()
            with lock:
                stats[status] += 1
                stats["bytes"] += nbytes
            if i % 200 == 0 or i == len(futs):
                el = time.perf_counter() - t0
                rate = stats["bytes"] / el if el else 0
                eta = (need - stats["bytes"]) / rate if rate else 0
                print(f"  {i}/{len(futs)} done (ok {stats['ok']}, failed {stats['failed']}), "
                      f"{stats['bytes'] / 1e9:.2f} GB, {rate / 1e6:.1f} MB/s, ETA {eta / 3600:.1f} h", flush=True)

    el = time.perf_counter() - t0
    print(f"finished: ok {stats['ok']}, failed {stats['failed']}, already present {done_before}; "
          f"{stats['bytes'] / 1e9:.2f} GB in {el:.0f} s ({stats['bytes'] / max(el, 1e-9) / 1e6:.1f} MB/s); "
          f"requests {sum(c.n_requests for c in clients)}; failure log entries this run {flog.n}")
    return 0 if stats["failed"] == 0 and bad_existing == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
