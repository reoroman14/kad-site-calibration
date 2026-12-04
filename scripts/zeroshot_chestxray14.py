# Zero-shot evaluation of a released KAD checkpoint on a ChestX-ray14 split in KAD's CSV layout.
# Follows KAD's zero-shot test script (test_chestxray14.py) and its test dataset transform
# (dataset/test_dataset.py: Resize(img_res) shorter side, bicubic, ImageNet normalisation), with
# drop_last=False, eval mode and fp16 autocast. Prints aggregates only; per-image predictions are saved
# outside the repository under <runs_root>/<run_subdir>/.
#
# Usage: python -I scripts/zeroshot_chestxray14.py [--config configs/kad224_zeroshot_nih_test.yaml]
import argparse
import datetime
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kadwrap  # noqa: E402  (first: offline env + stubs)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from kadwrap.config import load_config  # noqa: E402
from kadwrap.datasets import KadCsvDataset, kad_cxr14_test_transform, make_eval_loader  # noqa: E402
from kadwrap.kad_models import build_kad, load_kad_checkpoint, load_tokenizer  # noqa: E402
from kadwrap.monitor import RamSampler  # noqa: E402
from kadwrap.paths import REPO_ROOT, is_inside  # noqa: E402
from kadwrap.zeroshot import bootstrap_auroc, per_class_auroc, predict, text_features  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "kad224_zeroshot_nih_test.yaml"))
    ap.add_argument("--run-subdir", default=None, help="# overrides output.run_subdir of the config")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.run_subdir:
        cfg["output"]["run_subdir"] = args.run_subdir
    mcfg, dcfg, ecfg, ocfg = cfg["model"], cfg["data"], cfg["eval"], cfg["output"]
    out_dir = Path(ocfg["runs_root"]) / ocfg["run_subdir"]
    if is_inside(out_dir, REPO_ROOT):
        raise ValueError("output folder must be outside the repository")
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    ram = RamSampler()
    t_start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    # # model (released weights, weights_only=True inside load_kad_checkpoint)
    image_encoder, text_encoder, tqn = build_kad(mcfg["img_res"], mcfg["bert_model_dir"], device)
    load_info = load_kad_checkpoint(image_encoder, text_encoder, tqn, mcfg["checkpoint"])
    for m in (image_encoder, text_encoder, tqn):
        m.eval()
    tokenizer = load_tokenizer(mcfg["bert_model_dir"])
    tf = text_features(text_encoder, tokenizer, cfg["queries"], mcfg["max_length"], device, ecfg["amp"])
    text_encoder.cpu()
    torch.cuda.empty_cache()
    t_model = time.perf_counter() - t_start

    # # data in KAD's layout; label columns must be exactly the query order
    ds = KadCsvDataset(dcfg["csv"], mcfg["img_res"], dcfg["log_dir"], dcfg["label_start"],
                       transform=kad_cxr14_test_transform(mcfg["img_res"]))
    if [c.strip() for c in ds.label_names] != list(cfg["queries"]):
        raise ValueError("CSV label columns do not match the query order")
    loader = make_eval_loader(ds, ecfg["batch_size"], ecfg["num_workers"])

    idx_all, scores, labels = [], [], []
    gpu_s = 0.0
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        torch.cuda.synchronize()
        g0 = time.perf_counter()
        scores.append(predict(image_encoder, tqn, images, tf, amp=ecfg["amp"]).cpu())
        torch.cuda.synchronize()
        gpu_s += time.perf_counter() - g0
        labels.append(batch["label"])
        idx_all.append(batch["index"])
        ram.sample()
    wall = time.perf_counter() - t0
    scores = torch.cat(scores).numpy()
    labels = torch.cat(labels).numpy()
    idx_all = torch.cat(idx_all).numpy()
    n = len(idx_all)
    assert n == len(ds) and np.array_equal(idx_all, np.arange(n)), "not every image was evaluated in order"

    classes = list(cfg["queries"])
    per_class, mean_auc = per_class_auroc(labels, scores, classes)
    tb = time.perf_counter()
    boot = bootstrap_auroc(labels, scores, n_boot=ecfg["bootstrap"], seed=ecfg["seed"])
    boot_s = time.perf_counter() - tb

    # # per-image predictions: outside the repository only
    names = pd.read_csv(dcfg["csv"], usecols=[1]).iloc[:, 0].tolist()
    pred_df = pd.DataFrame({"image_index": names})
    for i, c in enumerate(classes):
        pred_df[f"label_{c}"] = labels[:, i].astype(int)
    for i, c in enumerate(classes):
        pred_df[f"prob_{c}"] = scores[:, i]
    pred_path = out_dir / f"predictions_kad224_nih_test_{stamp}.csv"
    pred_df.to_csv(pred_path, index=False)

    results = {
        "note": "Zero-shot evaluation of the released KAD_224 on the official NIH ChestX-ray14 test split.",
        "followed": "KAD zero-shot test script: test_chestxray14.py + dataset/test_dataset.py transform "
                    "(Resize(224) shorter side, bicubic, ImageNet mean/std); not the training validation loader (Resize 512)",
        "n_images": int(n), "checkpoint_epoch": load_info["epoch"],
        "extra_safe_globals": load_info["extra_safe_globals"], "ignored_legacy_keys": load_info["ignored_legacy_keys"],
        "img_res": mcfg["img_res"], "batch_size": ecfg["batch_size"], "num_workers": ecfg["num_workers"],
        "amp_fp16": ecfg["amp"], "drop_last": False,
        "auroc": {c: {**per_class[c], "ci95": boot["per_class"][i]} for i, c in enumerate(classes)},
        "mean_auroc": mean_auc, "mean_auroc_ci95": boot["mean"],
        "bootstrap": {"n": boot["n_boot"], "seed": boot["seed"], "skipped_class_resamples": boot["skipped_class_resamples"],
                      "seconds": round(boot_s, 1)},
        "timing": {"model_build_load_and_text_s": round(t_model, 2), "eval_total_s": round(wall, 1),
                   "images_per_s": round(n / wall, 1), "gpu_only_images_per_s": round(n / gpu_s, 1),
                   "script_total_s": round(time.perf_counter() - t_start, 1)},
        "gpu_memory": {"peak_allocated_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                       "peak_reserved_GiB": round(torch.cuda.max_memory_reserved() / 2**30, 3)},
        "cpu_ram": {"main_process_peak_GiB": round(ram.main_peak() / 2**30, 2),
                    "main_plus_workers_peak_rss_GiB_sampled": round(ram.peak_total / 2**30, 2)},
    }
    with open(out_dir / f"results_kad224_nih_test_{stamp}.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    # # console: aggregates only
    print(f"images evaluated: {n}; checkpoint epoch {load_info['epoch']}; followed: KAD zero-shot test script")
    print(f"{'class':<17}{'AUROC':>8}   {'95% CI':<17}{'pos':>7}{'neg':>8}")
    for i, c in enumerate(classes):
        r = results["auroc"][c]
        print(f"{c:<17}{r['auroc']:>8.4f}   [{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}]{r['n_pos']:>7}{r['n_neg']:>8}")
    print(f"{'MEAN (14)':<17}{mean_auc:>8.4f}   [{boot['mean'][0]:.4f}, {boot['mean'][1]:.4f}]")
    print("bootstrap:", json.dumps(results["bootstrap"]))
    print("timing:", json.dumps(results["timing"]))
    print("gpu_memory:", json.dumps(results["gpu_memory"]))
    print("cpu_ram:", json.dumps(results["cpu_ram"]))
    print(f"predictions and results saved under {out_dir}")


if __name__ == "__main__":
    main()
