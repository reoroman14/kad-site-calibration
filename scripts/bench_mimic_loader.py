# Task 14 step 2: RAM per DataLoader worker and loader-only throughput on the real cache (aggregates only).
# Iterates --batches batches of the training loader (KAD transforms, shuffled, batch 64) with --workers spawned
# workers, sampling the resident memory of the main process and of every worker. No GPU work.
#
# Usage: python -I scripts/bench_mimic_loader.py [--cache <kad_cache_v2_captions_only>] [--workers 8] [--batches 150]
import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kadwrap  # noqa: E402,F401
import psutil  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from kadwrap.mimic_cache import KadMimicCacheDataset, ResumableRandomSampler  # noqa: E402
from kadwrap.paths import P  # noqa: E402

GiB = 2 ** 30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=P["kad_cache_v2_captions_only"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--batches", type=int, default=150)
    ap.add_argument("--batch-size", type=int, default=64)
    a = ap.parse_args()
    ds = KadMimicCacheDataset(a.cache, img_res=224, log_dir=P["physionet_logs"])
    loader = DataLoader(ds, batch_size=a.batch_size, sampler=ResumableRandomSampler(len(ds), seed=42),
                        num_workers=a.workers, pin_memory=True, drop_last=True, persistent_workers=False,
                        generator=torch.Generator().manual_seed(42), prefetch_factor=4)
    main_p = psutil.Process(os.getpid())
    peaks = {}          # # pid -> peak rss seen (sampled)
    win_peak = {}       # # pid -> Windows peak working set
    commit = {}         # # pid -> Windows commit charge (private bytes)
    stop = threading.Event()

    def sampler():
        while not stop.is_set():
            for ch in main_p.children(recursive=True):
                try:
                    mi = ch.memory_info()
                    peaks[ch.pid] = max(peaks.get(ch.pid, 0), mi.rss)
                    win_peak[ch.pid] = max(win_peak.get(ch.pid, 0), getattr(mi, "peak_wset", mi.rss))
                    commit[ch.pid] = max(commit.get(ch.pid, 0), getattr(mi, "private", 0))
                except psutil.Error:
                    pass
            time.sleep(0.2)

    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    t0 = time.perf_counter()
    t_first = None
    n_img = 0
    for i, batch in enumerate(loader):
        if t_first is None:
            t_first = time.perf_counter()
        if i >= 1:
            n_img += batch["image"].shape[0]
        if i + 1 >= a.batches:
            break
    t_end = time.perf_counter()
    stop.set()
    th.join()
    mi = main_p.memory_info()
    w = sorted(win_peak.values())
    res = {
        "workers": a.workers, "batches": a.batches, "batch_size": a.batch_size,
        "worker_processes_seen": len(w),
        "worker_peak_GiB": {"max": round(max(w) / GiB, 3), "mean": round(sum(w) / len(w) / GiB, 3),
                            "min": round(min(w) / GiB, 3)} if w else None,
        "workers_total_peak_GiB_sum": round(sum(w) / GiB, 3) if w else None,
        "main_process_peak_GiB": round(getattr(mi, "peak_wset", mi.rss) / GiB, 3),
        "worker_commit_GiB_max": round(max(commit.values()) / GiB, 3) if commit else None,
        "main_commit_GiB": round(getattr(mi, "private", 0) / GiB, 3),
        "first_batch_s": round(t_first - t0, 2),
        "loader_images_per_s_after_first_batch": round(n_img / (t_end - t_first), 1),
        "cpu_logical": os.cpu_count(),
    }
    ds.close()
    print("SUMMARY " + json.dumps(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
