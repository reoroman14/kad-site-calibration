# Task 5 step 5: KAD-224 zero-shot sanity check on the ChestX-Det10 test images.
# NOT a reproduction of a number in the KAD paper; it only checks that the pipeline works.
#
# Usage: python -I scripts/zeroshot_chestxdet10.py [--config configs/kad224_zeroshot_chestxdet10.yaml]
# Prints and saves aggregates only (AUROCs, counts, memory, speed) to <kad_runs>\<run>\results.json
# (kad_runs from configs/paths.yaml).
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kadwrap  # noqa: E402  (first: offline env + stubs)
import numpy as np  # noqa: E402
import psutil  # noqa: E402
import torch  # noqa: E402

from kadwrap.config import load_config, make_run_dir  # noqa: E402
from kadwrap.datasets import ChestXDet10Dataset, make_eval_loader  # noqa: E402
from kadwrap.kad_models import build_kad, count_params, load_kad_checkpoint, load_tokenizer  # noqa: E402
from kadwrap.zeroshot import per_class_auroc, predict, text_features  # noqa: E402


class RamSampler:
    # # peak resident memory of this process and its DataLoader worker processes (sampled)
    def __init__(self):
        self.proc = psutil.Process(os.getpid())
        self.peak_total = 0

    def sample(self):
        total = self.proc.memory_info().rss
        for ch in self.proc.children(recursive=True):
            try:
                total += ch.memory_info().rss
            except psutil.Error:
                pass
        self.peak_total = max(self.peak_total, total)

    def main_peak(self):
        mi = self.proc.memory_info()
        return getattr(mi, "peak_wset", mi.rss)


def run_pass(loader, image_encoder, tqn, text_feats_by_set, device, amp, ram):
    # # one full pass; returns (labels, {set: scores}, n_images, wall_s, gpu_s)
    labels, scores = [], {k: [] for k in text_feats_by_set}
    seen = 0
    gpu_s = 0.0
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        torch.cuda.synchronize()
        g0 = time.perf_counter()
        for name, tf in text_feats_by_set.items():
            scores[name].append(predict(image_encoder, tqn, images, tf, amp=amp).cpu())
        torch.cuda.synchronize()
        gpu_s += time.perf_counter() - g0
        labels.append(batch["label"])
        seen += images.shape[0]
        ram.sample()
    wall_s = time.perf_counter() - t0
    return (torch.cat(labels).numpy(), {k: torch.cat(v).numpy() for k, v in scores.items()}, seen, wall_s, gpu_s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs" / "kad224_zeroshot_chestxdet10.yaml"))
    args = ap.parse_args()
    cfg = load_config(args.config)
    mcfg, dcfg, ecfg = cfg["model"], cfg["data"], cfg["eval"]
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    ram = RamSampler()
    t_start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    # # model
    image_encoder, text_encoder, tqn = build_kad(mcfg["img_res"], mcfg["bert_model_dir"], device)
    load_info = load_kad_checkpoint(image_encoder, text_encoder, tqn, mcfg["checkpoint"])
    for m in (image_encoder, text_encoder, tqn):
        m.eval()
    tokenizer = load_tokenizer(mcfg["bert_model_dir"])
    t_model = time.perf_counter() - t_start
    mem_after_load = torch.cuda.memory_allocated()

    # # query text features, once per prompt set
    tf_by_set = {name: text_features(text_encoder, tokenizer, texts, mcfg["max_length"], device, ecfg["amp"])
                 for name, texts in cfg["prompt_sets"].items()}
    for name, texts in cfg["prompt_sets"].items():
        assert len(texts) == len(dcfg["classes"]), f"prompt set {name} has the wrong length"
    # # the text encoder is not needed any more for image inference
    text_encoder.cpu()
    torch.cuda.empty_cache()

    # # data
    ds = ChestXDet10Dataset(dcfg["test_json"], dcfg["image_dir"], dcfg["classes"], mcfg["img_res"], dcfg["log_dir"])
    loader = make_eval_loader(ds, ecfg["batch_size"], ecfg["num_workers"])

    # # pass 1 (cold: includes worker start-up and cuDNN autotuning) -> metrics
    labels, scores, n1, wall1, gpu1 = run_pass(loader, image_encoder, tqn, tf_by_set, device, ecfg["amp"], ram)
    assert n1 == len(ds), "not every image was evaluated"
    # # pass 2 (warm) -> throughput only
    _, scores2, n2, wall2, gpu2 = run_pass(loader, image_encoder, tqn, tf_by_set, device, ecfg["amp"], ram)
    max_diff = float(max(np.abs(scores[k] - scores2[k]).max() for k in scores))

    results = {
        "note": "Sanity check of the pipeline only; NOT a reproduction of a number in the KAD paper.",
        "dataset": dcfg["name"], "n_images": int(n1), "n_images_with_no_finding": int((labels.sum(1) == 0).sum()),
        "checkpoint_epoch": load_info["epoch"], "extra_safe_globals": load_info["extra_safe_globals"],
        "ignored_legacy_keys": load_info["ignored_legacy_keys"],
        "params": {"image_encoder": count_params(image_encoder), "text_encoder": count_params(text_encoder),
                   "tqn": count_params(tqn)},
        "img_res": mcfg["img_res"], "batch_size": ecfg["batch_size"], "num_workers": ecfg["num_workers"],
        "amp": ecfg["amp"], "primary_prompt_set": cfg["primary_prompt_set"], "auroc": {},
        "pass_to_pass_max_score_diff": max_diff,
        "timing": {
            "model_build_and_load_s": round(t_model, 2),
            "pass1_cold_total_s": round(wall1, 2), "pass1_images_per_s": round(n1 / wall1, 1),
            "pass2_warm_total_s": round(wall2, 2), "pass2_images_per_s": round(n2 / wall2, 1),
            "pass2_gpu_only_images_per_s_per_prompt_set": round(n2 * len(tf_by_set) / gpu2, 1),
            "script_total_s": round(time.perf_counter() - t_start, 2),
        },
        "gpu_memory": {
            "after_model_load_GiB": round(mem_after_load / 2**30, 3),
            "peak_allocated_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 3),
            "peak_reserved_GiB": round(torch.cuda.max_memory_reserved() / 2**30, 3),
        },
        "cpu_ram": {"main_process_peak_GiB": round(ram.main_peak() / 2**30, 2),
                    "main_plus_workers_peak_rss_GiB_sampled": round(ram.peak_total / 2**30, 2)},
    }
    for name in tf_by_set:
        per_class, mean = per_class_auroc(labels, scores[name], dcfg["classes"])
        results["auroc"][name] = {"mean": mean, "per_class": per_class}

    run_dir = make_run_dir(cfg, "task5_zeroshot_chestxdet10")
    with open(run_dir / "results.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    # # console: aggregates only
    print(f"images evaluated: {n1} (no finding: {results['n_images_with_no_finding']}); checkpoint epoch {load_info['epoch']}")
    print(f"ignored legacy keys: {load_info['ignored_legacy_keys']}")
    for name, r in results["auroc"].items():
        print(f"[{name}] mean AUROC {r['mean']:.4f}")
        for c, v in r["per_class"].items():
            print(f"    {c:<14} AUROC {v['auroc']:.4f}   pos {v['n_pos']:>3}  neg {v['n_neg']:>3}")
    print("timing:", json.dumps(results["timing"]))
    print("gpu_memory:", json.dumps(results["gpu_memory"]))
    print("cpu_ram:", json.dumps(results["cpu_ram"]))
    print("params:", json.dumps(results["params"]), " pass-to-pass max score diff:", max_diff)
    print("results saved in the run folder under", cfg["output"]["runs_root"])


if __name__ == "__main__":
    main()
