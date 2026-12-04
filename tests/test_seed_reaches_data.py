# Task 16: confirms that the config `seed` of scripts/train_kad.py changes BOTH the model-side randomness (dropout via
# seed_everything) AND the data side (shuffling order of ResumableRandomSampler, per-sample augmentation seeds of
# KadMimicCacheDataset), and that the same seed reproduces the same run. Also checks that the Task 16 seed configs
# differ from the Task 15 config ONLY in `seed`. No code path is added. SYNTHETIC data only (temporary folder,
# deleted afterwards); the end-to-end part uses the released KAD_224 weights (no data) and needs the GPU.
# Usage: python -I tests/test_seed_reaches_data.py [--no-e2e]
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(REPO / "scripts"))
import kadwrap  # noqa: E402,F401
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from kadwrap.mimic_cache import KadMimicCacheDataset, ResumableRandomSampler  # noqa: E402
from train_kad import config_hash, seed_everything  # noqa: E402

TRAIN = REPO / "scripts" / "train_kad.py"
N_OK = 0


def check(name, cond):
    global N_OK
    if not cond:
        raise AssertionError(name)
    N_OK += 1
    print(f"PASS {name}", flush=True)


def config_tests():
    def load(name):
        with open(REPO / "configs" / name, encoding="utf-8") as fh:
            return yaml.safe_load(fh)
    base = load("kad224_task15_uncertainty_pilot.yaml")
    for s in (1, 2):
        c = load(f"kad224_task16_seed{s}.yaml")
        check(f"config seed {s}: seed = {s}", c["seed"] == s and base["seed"] == 0)
        check(f"config seed {s}: identical to the Task 15 config except seed", dict(c, seed=0) == base)
        check(f"config seed {s}: config hash differs from Task 15 (resume of a Task 15 run is refused)",
              config_hash(c) != config_hash(base))


def sampler_and_dropout_tests():
    n = 1000
    orders = {s: list(ResumableRandomSampler(n, s, encode_epoch=True)) for s in (0, 1, 2)}
    check("sampler: same seed -> same order", list(ResumableRandomSampler(n, 1, encode_epoch=True)) == orders[1])
    check("sampler: seeds 0 / 1 / 2 give three different orders",
          orders[0] != orders[1] and orders[1] != orders[2] and orders[0] != orders[2])
    check("sampler: each order is a permutation", all(sorted(o) == list(range(n)) for o in orders.values()))
    # # model side: dropout masks drawn after seed_everything(seed) (the text encoder runs in train mode)
    drop = torch.nn.Dropout(0.1).train()
    x = torch.ones(4096, device="cuda")
    masks = {}
    for s in (0, 1, 0):
        seed_everything(s)
        masks.setdefault(s, []).append(drop(x).cpu())
    check("dropout: same seed -> same mask", torch.equal(masks[0][0], masks[0][1]))
    check("dropout: seed 0 vs seed 1 -> different masks", not torch.equal(masks[0][0], masks[1][0]))


def dataset_tests(tmp, cache, mimic):
    inputs = {"A": mimic["file_a"], "B": mimic["file_b"], "C": mimic["file_c"]}
    ds = {s: KadMimicCacheDataset(cache, 224, log_dir=tmp / "logs", inputs=inputs, sample_seed=s) for s in (0, 1)}
    n = len(ds[0])
    same, diff, meta = 0, 0, 0
    for i in range(n):
        torch.manual_seed(1000 + i)                       # # global RNG state must not matter
        a = ds[0][i]
        torch.manual_seed(7)
        a2 = ds[0][i]
        b = ds[1][i]
        same += torch.equal(a["image"], a2["image"])
        diff += not torch.equal(a["image"], b["image"])
        meta += a["entity"] == b["entity"] and np.array_equal(a["label"], b["label"])
    check(f"augmentation: same sample seed -> identical image regardless of global RNG ({same}/{n})", same == n)
    check(f"augmentation: sample seed 0 vs 1 -> different image for every row ({diff}/{n})", diff == n)
    check("augmentation: texts and labels do not depend on the seed", meta == n)
    for d in ds.values():
        d.close()


def e2e_tests(tmp, cache, mimic):
    import synthetic_kad as syn
    from test_train_kad_synthetic import base_cfg, write_cfg
    chex = syn.make_chexpert_val(tmp / "chex", n=16)
    nih = syn.make_nih_val(tmp / "nih", n=16)
    over = {"deterministic": True, "validation.at_start": False, "validation.every_steps": 0,
            "train.batch_size": 4, "train.max_steps": 4}
    steps = {}
    for name, seed in (("s0", 0), ("s0_again", 0), ("s1", 1)):
        cfg = base_cfg(tmp, cache, mimic, chex, nih, run_name=name, seed=seed, **over)
        r = subprocess.run([sys.executable, "-I", str(TRAIN), "--config", str(write_cfg(tmp, name, cfg)),
                            "--log-dir", str(tmp / "logs")], capture_output=True, text=True, timeout=1800)
        lines = [l for l in r.stdout.splitlines() if l.strip()]
        check(f"e2e seed run {name}: exit 0, SUMMARY lines only",
              r.returncode == 0 and lines and all(l.startswith("SUMMARY ") for l in lines) and not r.stderr.strip())
        with open(tmp / "runs" / name / "metrics.jsonl", encoding="utf-8") as fh:
            steps[name] = [x for x in (json.loads(l) for l in fh) if x["type"] == "step"]
    key = ("loss", "ce_image", "ce_text", "clip")
    check("e2e: same seed -> same batches and bit-identical losses",
          [x["batch_sha256"] for x in steps["s0"]] == [x["batch_sha256"] for x in steps["s0_again"]]
          and all(a[k] == b[k] for a, b in zip(steps["s0"], steps["s0_again"]) for k in key))
    check("e2e: seed 1 -> different batch order than seed 0 (the seed reaches the training loader)",
          [x["batch_sha256"] for x in steps["s0"]] != [x["batch_sha256"] for x in steps["s1"]])
    check("e2e: seed 1 -> different losses", any(a["loss"] != b["loss"] for a, b in zip(steps["s0"], steps["s1"])))


def main():
    config_tests()
    sampler_and_dropout_tests()
    import synthetic_kad as syn
    tmp = Path(tempfile.mkdtemp(prefix="kad_seed_synth_"))
    try:
        mimic = syn.make_mimic(tmp / "build", n_studies=16)
        cache = tmp / "cache_synth"
        r = subprocess.run([sys.executable, "-I", str(REPO / "scripts" / "build_mimic_cache.py"), "--build-dir",
                            str(tmp / "build"), "--file-b", str(mimic["file_b"]), "--out", str(cache)],
                           capture_output=True, text=True)
        check("synthetic cache built", r.returncode == 0)
        dataset_tests(tmp, cache, mimic)
        if "--no-e2e" not in sys.argv:
            e2e_tests(tmp, cache, mimic)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    check("temporary folder deleted", not tmp.exists())
    print(f"ALL {N_OK} CHECKS PASSED")


if __name__ == "__main__":
    main()
