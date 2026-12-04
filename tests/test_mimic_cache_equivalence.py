# Task 14 step 2: KadMimicCacheDataset (our cache) must produce EXACTLY what KAD's own MIMIC_Dataset produces:
# texts and label tensors exactly equal for every row, images equal under a fixed seed (per index and through
# DataLoaders with spawned workers). Synthetic dummy data only, in a temporary folder that is deleted afterwards.
# Usage: python -I tests/test_mimic_cache_equivalence.py
import os
import pickle
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))
import kadwrap  # noqa: E402,F401
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from kadwrap.kad_models import patch_kad_datasets  # noqa: E402
from kadwrap.mimic_cache import KadMimicCacheDataset, ResumableRandomSampler, StaleCacheError  # noqa: E402
from kadwrap.paths import KAD_A3_DIR  # noqa: E402
import synthetic_kad as syn  # noqa: E402

MRSTY = KAD_A3_DIR.parent / "A1_DATA" / "UMLS" / "MRSTY.csv"
N_OK = 0


def check(name, cond):
    global N_OK
    if not cond:
        raise AssertionError(name)
    N_OK += 1
    print(f"PASS {name}")


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def fix_kad_open_jpg(worker_id):
    # # worker_init_fn: spawned workers re-import KAD's dataset module, which still has the Image.opem typo
    from kadwrap.kad_models import _open_jpg_fixed
    from dataset import dataset as kd
    kd.open_jpg = _open_jpg_fixed


def main():
    tmp = Path(tempfile.mkdtemp(prefix="kad_cache_equiv_"))
    try:
        syn_files = syn.make_mimic(tmp / "build", n_studies=18)
        n = syn_files["n_rows"]
        cache = tmp / "cache_synth"
        log_dir = tmp / "_logs"
        r = subprocess.run([sys.executable, "-I", str(REPO / "scripts" / "build_mimic_cache.py"),
                            "--build-dir", str(tmp / "build"), "--file-b", str(syn_files["file_b"]), "--out", str(cache)],
                           capture_output=True, text=True)
        out_lines = r.stdout.strip().splitlines()
        check("cache builder exit 0", r.returncode == 0)
        check("cache builder prints SUMMARY lines only", out_lines and all(l.startswith("SUMMARY ") for l in out_lines))
        print("  (synthetic builder output)", *out_lines, sep="\n    ")
        check("fallbacks counted (gap, bad label, missing in C)", '"entity_rows_radgraph_fallback": 12' in r.stdout)
        r2 = subprocess.run([sys.executable, "-I", str(REPO / "scripts" / "build_mimic_cache.py"),
                             "--build-dir", str(tmp / "build"), "--file-b", str(syn_files["file_b"]), "--out", str(cache)],
                            capture_output=True, text=True)
        check("builder refuses an existing cache", r2.returncode != 0 and "REFUSED" in r2.stdout + r2.stderr)
        r3 = subprocess.run([sys.executable, "-I", str(REPO / "scripts" / "build_mimic_cache.py"),
                             "--build-dir", str(tmp / "build"), "--file-b", str(syn_files["file_b"]),
                             "--out", str(tmp / "cache_interim")], capture_output=True, text=True)
        check("builder refuses an 'interim' name for a non-interim file B", r3.returncode != 0)

        patch_kad_datasets()
        from dataset import dataset as kd  # noqa: E402  (KAD code)
        kad = kd.MIMIC_Dataset(str(syn_files["file_b"]), str(syn_files["file_c"]), str(syn_files["file_a"]),
                               str(MRSTY), 224)
        ours = KadMimicCacheDataset(cache, img_res=224, log_dir=log_dir,
                                    inputs={"A": syn_files["file_a"], "B": syn_files["file_b"], "C": syn_files["file_c"]})
        check("same length", len(kad) == len(ours) == n)
        check("dataset pickles small (no JSON inside)", len(pickle.dumps(ours)) < 20000)

        text_eq = label_eq = img_eq = 0
        kinds = set()
        for i in range(n):
            for rep in range(2):
                s = 1000 * rep + i
                seed_all(s)
                k = kad[i]
                seed_all(s)
                o = ours[i]
                text_eq += k["entity"] == o["entity"]
                label_eq += (type(k["label"]) is type(o["label"]) and k["label"].dtype == o["label"].dtype
                             and np.array_equal(k["label"], o["label"]))
                img_eq += k["image"].dtype == o["image"].dtype and torch.equal(k["image"], o["image"])
                kinds.add("caption" if "[ENT]" not in k["entity"] else "entity")
        check(f"texts exactly equal for every row ({text_eq}/{2 * n})", text_eq == 2 * n)
        check(f"label arrays exactly equal, same dtype ({label_eq}/{2 * n})", label_eq == 2 * n)
        check(f"images equal under a fixed seed ({img_eq}/{2 * n})", img_eq == 2 * n)
        check("both text paths exercised", kinds == {"caption", "entity"})
        check("empty-caption rows give '' in both", sum(kad[i]["entity"] == "" for i in range(n)) > 0)
        seed_all(5)
        a = ours[0]["image"]
        seed_all(6)
        b = ours[0]["image"]
        check("augmentation is random (different seeds -> different images)", not torch.equal(a, b))

        # # through DataLoaders with spawned workers, same sampler order and generator seed
        order = list(ResumableRandomSampler(n, seed=7))
        def loader(ds, init=None):
            return DataLoader(ds, batch_size=4, sampler=order, num_workers=2, drop_last=False,
                              generator=torch.Generator().manual_seed(123), worker_init_fn=init)
        t = time.perf_counter()
        kb = list(loader(kad, fix_kad_open_jpg))
        ob = list(loader(ours))
        same = all(torch.equal(x["image"], y["image"]) and torch.equal(x["label"], y["label"])
                   and x["label"].dtype == y["label"].dtype == torch.int64 and list(x["entity"]) == list(y["entity"])
                   for x, y in zip(kb, ob)) and len(kb) == len(ob)
        check(f"DataLoader batches identical with 2 spawned workers ({len(kb)} batches, {time.perf_counter() - t:.1f} s)", same)
        check("batch index = sampler order", torch.cat([x["index"] for x in ob]).tolist() == order)
        check("no path in our batches", set(ob[0].keys()) == {"image", "label", "entity", "index"})

        # # sampler resume: skipping the first k samples gives the tail of the same permutation
        s1 = ResumableRandomSampler(n, seed=3, epoch=2)
        s2 = ResumableRandomSampler(n, seed=3, epoch=2, start=5)
        check("resumable sampler", list(s2) == list(s1)[5:] and list(ResumableRandomSampler(n, 3, 1)) != list(s1))

        # # failure: missing image -> error names the index only, path goes to the log folder
        p0, _ = ours.record(0)
        os.rename(p0, p0 + ".moved")
        try:
            ours[0]
            check("missing image raises", False)
        except RuntimeError as err:
            check("error message has no path", str(Path(p0).name) not in str(err) and "index 0" in str(err))
        os.rename(p0 + ".moved", p0)
        check("failure logged outside the repo", (log_dir / "kadwrap_load_failures.log").is_file())

        # # stale input detection
        os.utime(syn_files["file_a"], ns=(time.time_ns(), time.time_ns() + 10**9))
        try:
            KadMimicCacheDataset(cache, inputs={"A": syn_files["file_a"]})
            check("stale cache detected", False)
        except StaleCacheError:
            check("stale cache detected", True)
        ours.close()
        del kad, ours, kb, ob
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    check("temporary folder deleted", not tmp.exists())
    print(f"ALL {N_OK} CHECKS PASSED")


if __name__ == "__main__":
    main()
