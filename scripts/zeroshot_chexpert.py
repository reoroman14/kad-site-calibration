# Zero-shot evaluation of a released KAD checkpoint on CheXpert, following KAD's CheXpert test code
# (test_chexpert.py + the CheXpert dataset class): per image, frontal and lateral, square Resize to img_res,
# 5 queries; AUROC plus KAD's MCC / F1 / accuracy at per-class thresholds tuned on the evaluated set.
# drop_last=False, eval mode, fp16 autocast. Prints aggregates only; per-image predictions are saved outside
# the repository under <runs_root>/<run_subdir>/.
#
# Usage: python -I scripts/zeroshot_chexpert.py [--config configs/kad224_zeroshot_chexpert.yaml] [--splits test val]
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
from kadwrap.datasets import KadCsvDataset, eval_transform, make_eval_loader  # noqa: E402
from kadwrap.kad_metrics import (bootstrap_all, kad_threshold_metrics, kad_thresholds_exact,  # noqa: E402
                                 kad_thresholds_fast)
from kadwrap.kad_models import build_kad, load_kad_checkpoint, load_tokenizer  # noqa: E402
from kadwrap.monitor import RamSampler  # noqa: E402
from kadwrap.paths import REPO_ROOT, is_inside  # noqa: E402
from kadwrap.zeroshot import per_class_auroc, predict, text_features  # noqa: E402


def evaluate(split, csv, cfg, image_encoder, tqn, tf, device, out_dir, stamp, ram):
    mcfg, ecfg = cfg["model"], cfg["eval"]
    classes = list(cfg["queries"])
    # # KAD's CheXpert transform: Resize([img_res, img_res]) bicubic + ImageNet normalisation
    ds = KadCsvDataset(csv, mcfg["img_res"], cfg["data"]["log_dir"], transform=eval_transform(mcfg["img_res"]),
                       label_cols=cfg["label_cols"])
    loader = make_eval_loader(ds, ecfg["batch_size"], ecfg["num_workers"])
    torch.cuda.reset_peak_memory_stats()
    scores, labels, idx_all = [], [], []
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        scores.append(predict(image_encoder, tqn, images, tf, amp=ecfg["amp"]).cpu())
        labels.append(batch["label"])
        idx_all.append(batch["index"])
        ram.sample()
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    pred = torch.cat(scores).numpy().astype(np.float64)
    gt = torch.cat(labels).numpy().astype(np.float64)
    idx_all = torch.cat(idx_all).numpy()
    n = len(idx_all)
    assert n == len(ds) and np.array_equal(idx_all, np.arange(n)), "not every image was evaluated in order"

    per_class, mean_auc = per_class_auroc(gt, pred, classes)
    thr = kad_thresholds_exact(gt, pred)                 # # KAD's literal rule (sklearn loop)
    thr_fast = kad_thresholds_fast(gt, pred)             # # vectorised version used in the bootstrap
    tm = kad_threshold_metrics(gt, pred, thr)
    tb = time.perf_counter()
    ci = bootstrap_all(gt, pred, n_boot=ecfg["bootstrap"], seed=ecfg["seed"])
    boot_s = time.perf_counter() - tb

    # # per-image predictions: outside the repository only (row index refers to the derived CSV)
    pdf = pd.DataFrame({"row": np.arange(n)})
    for i, c in enumerate(classes):
        pdf[f"label_{c}"] = gt[:, i].astype(int)
    for i, c in enumerate(classes):
        pdf[f"prob_{c}"] = pred[:, i]
    pdf.to_csv(out_dir / f"predictions_kad224_chexpert_{split}_{stamp}.csv", index=False)

    res = {
        "split": split, "n_images": int(n), "classes": classes,
        "auroc": {c: {**per_class[c], "ci95": ci["auroc"]["per_class"][i]} for i, c in enumerate(classes)},
        "mean_auroc": mean_auc, "mean_auroc_ci95": ci["auroc"]["mean"],
        "kad_thresholds": [float(t) for t in thr],
        "fast_thresholds_identical": bool(np.array_equal(thr, thr_fast)),
        "mcc": {"per_class": tm["mcc"].tolist(), "mean": float(tm["mcc"].mean()), "ci95": ci["mcc"]},
        "f1": {"per_class": tm["f1"].tolist(), "mean": float(tm["f1"].mean()), "ci95": ci["f1"]},
        "acc": {"per_class": tm["acc"].tolist(), "mean": float(tm["acc"].mean()), "ci95": ci["acc"]},
        "bootstrap": {"n": ecfg["bootstrap"], "seed": ecfg["seed"], "seconds": round(boot_s, 1),
                      "skipped_auroc_resamples": ci["skipped_auroc_resamples"],
                      "note": "thresholds re-tuned on every resample, as KAD does"},
        "timing": {"eval_total_s": round(wall, 2), "images_per_s": round(n / wall, 1)},
        "gpu_memory": {"peak_allocated_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                       "peak_reserved_GiB": round(torch.cuda.max_memory_reserved() / 2**30, 3)},
    }
    with open(out_dir / f"results_kad224_chexpert_{split}_{stamp}.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)

    # # console: aggregates only
    print(f"\n=== CheXpert {split}: {n} images (per image, frontal + lateral)")
    print(f"{'class':<17}{'AUROC':>8}  {'95% CI':<17}{'MCC':>7}  {'95% CI':<17}{'F1':>7}{'Acc':>7}{'thr':>8}{'pos':>5}")
    for i, c in enumerate(classes):
        a = res["auroc"][c]
        mc = ci["mcc"]["per_class"][i]
        print(f"{c:<17}{a['auroc']:>8.4f}  [{a['ci95'][0]:.3f}, {a['ci95'][1]:.3f}] {tm['mcc'][i]:>7.4f}  "
              f"[{mc[0]:.3f}, {mc[1]:.3f}] {tm['f1'][i]:>7.4f}{tm['acc'][i]:>7.4f}{thr[i]:>8.4f}{a['n_pos']:>5}")
    print(f"{'MEAN':<17}{mean_auc:>8.4f}  [{ci['auroc']['mean'][0]:.3f}, {ci['auroc']['mean'][1]:.3f}] "
          f"{tm['mcc'].mean():>7.4f}  [{ci['mcc']['mean'][0]:.3f}, {ci['mcc']['mean'][1]:.3f}] "
          f"{tm['f1'].mean():>7.4f}{tm['acc'].mean():>7.4f}")
    print(f"mean F1 95% CI [{ci['f1']['mean'][0]:.3f}, {ci['f1']['mean'][1]:.3f}]; mean Acc 95% CI "
          f"[{ci['acc']['mean'][0]:.3f}, {ci['acc']['mean'][1]:.3f}]; fast thresholds identical to KAD loop: "
          f"{res['fast_thresholds_identical']}")
    print("timing:", json.dumps(res["timing"]), " gpu_memory:", json.dumps(res["gpu_memory"]),
          " bootstrap:", json.dumps({k: v for k, v in res["bootstrap"].items() if k != 'note'}))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "kad224_zeroshot_chexpert.yaml"))
    ap.add_argument("--splits", nargs="+", default=["test", "val"])
    ap.add_argument("--run-subdir", default=None, help="# overrides output.run_subdir of the config")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.run_subdir:
        cfg["output"]["run_subdir"] = args.run_subdir
    for s in args.splits:
        p = Path(cfg["splits"][s]["csv"])
        if not p.is_absolute() or is_inside(p, REPO_ROOT):
            raise ValueError("split CSVs must be absolute paths outside the repository")
    out_dir = Path(cfg["output"]["runs_root"]) / cfg["output"]["run_subdir"]
    if is_inside(out_dir, REPO_ROOT):
        raise ValueError("output folder must be outside the repository")
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    ram = RamSampler()
    mcfg = cfg["model"]
    image_encoder, text_encoder, tqn = build_kad(mcfg["img_res"], mcfg["bert_model_dir"], device)
    info = load_kad_checkpoint(image_encoder, text_encoder, tqn, mcfg["checkpoint"])
    for m in (image_encoder, text_encoder, tqn):
        m.eval()
    tokenizer = load_tokenizer(mcfg["bert_model_dir"])
    tf = text_features(text_encoder, tokenizer, cfg["queries"], mcfg["max_length"], device, cfg["eval"]["amp"])
    text_encoder.cpu()
    torch.cuda.empty_cache()
    print(f"checkpoint epoch {info['epoch']}; extra safe globals {info['extra_safe_globals']}; "
          f"ignored legacy keys {info['ignored_legacy_keys']}")
    for s in args.splits:
        evaluate(s, cfg["splits"][s]["csv"], cfg, image_encoder, tqn, tf, device, out_dir, stamp, ram)
    print(f"\nCPU RAM peak: main {ram.main_peak() / 2**30:.2f} GiB, main+workers {ram.peak_total / 2**30:.2f} GiB (sampled)")
    print(f"predictions and results saved under {out_dir}")


if __name__ == "__main__":
    main()
