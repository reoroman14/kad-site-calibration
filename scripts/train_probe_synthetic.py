# Task 5 step 6: training feasibility probe with SYNTHETIC data only (random tensors, random dummy texts).
# Runs N training steps of the KAD image-text model exactly like engine/train_fg.py:train()
# (41 query texts, entity texts, CE on image + entity branches, CLIP loss), at 224x224, AMP, AdamW,
# frozen text encoder (released Knowledge_Encoder weights). No checkpoint is saved.
#
# Usage: python -I scripts/train_probe_synthetic.py [--batch-size 64] [--steps 30] [--train-text]
# --train-text: also train the text encoder (the released KAD_224 optimizer state suggests it was not frozen)
import argparse
import json
import os
import random
import string
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kadwrap  # noqa: E402  (first: offline env + stubs)
import psutil  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from kadwrap.kad_models import build_kad, import_kad, load_knowledge_encoder, load_tokenizer, tokenize  # noqa: E402
from kadwrap.paths import P, RUNS_ROOT  # noqa: E402

BERT_DIR = P["med_kebert"]
KNOWLEDGE_ENCODER = str(Path(P["knowledge_encoder"]) / "epoch_latest.pt")
# # the 41 query entities, as in external/KAD/A3_CLIP/engine/train_fg.py:97-99
QUERY_TEXTS = ['normal', 'pleural effusion', 'opacity', 'pneumothorax', 'edema', 'atelectasis', 'tube',
               'consolidation', 'enlarged cardiomediastinum', 'tip', 'pneumonia', 'line', 'cardiomegaly',
               'fracture', 'calcification', 'device', 'engorgement', 'nodule', 'wire', 'pacemaker',
               'pleural thicken', 'marking', 'scar', 'hyperinflate', 'blunt', 'collapse', 'emphysema', 'aerate',
               'mass', 'infiltration', 'obscure', 'deformity', 'hernia', 'drainage', 'distention', 'shift',
               'stent', 'lesion', 'hardware', 'dilation', 'aspiration']


def random_text(rng, n_min=8, n_max=60):
    # # dummy text: random lowercase pseudo-words (no real data)
    n = rng.randint(n_min, n_max)
    return " ".join("".join(rng.choices(string.ascii_lowercase, k=rng.randint(2, 9))) for _ in range(n))


def run(batch_size, steps, device, warmup=5, seed=0, train_text=False):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    clip_tqn = import_kad()
    from factory.loss import ClipLoss  # noqa: E402  (KAD code)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    image_encoder, text_encoder, tqn = build_kad(224, BERT_DIR, device)
    ke_info = load_knowledge_encoder(text_encoder, KNOWLEDGE_ENCODER, freeze=not train_text)
    tokenizer = load_tokenizer(BERT_DIR)
    image_encoder.train(); text_encoder.train(); tqn.train()  # # as in train_fg.py

    trainable = [p for m in (image_encoder, tqn) for p in m.parameters() if p.requires_grad]
    trainable += [p for p in text_encoder.parameters() if p.requires_grad]
    n_text_trainable = sum(p.requires_grad for p in text_encoder.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=1e-4, weight_decay=0.02)  # # paper: AdamW, lr 1e-4
    scaler = torch.amp.GradScaler("cuda")
    clip_loss = ClipLoss()
    ce_loss = nn.CrossEntropyLoss(ignore_index=-1)

    # # a small pool of pinned synthetic image batches, transferred every step like real loader output
    pool = [torch.randn(batch_size, 3, 224, 224).pin_memory() for _ in range(2)]
    step_times, losses = [], []
    for step in range(steps):
        images_cpu = pool[step % 2]
        entity = [random_text(rng) for _ in range(batch_size)]
        label = torch.randint(-1, 2, (batch_size, len(QUERY_TEXTS)))
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        image = images_cpu.to(device, non_blocking=True)
        label = label.to(device)
        label[label == -1] = 0  # # default (no --ignore_index), as in train_fg.py
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            text_features = text_encoder.encode_text(tokenize(tokenizer, QUERY_TEXTS, 256, device))
            entity_features = text_encoder.encode_text(tokenize(tokenizer, entity, 256, device))
            image_features, image_features_pool = image_encoder(image)
            pred_class_image = tqn(image_features, text_features)
            loss_ce_image = ce_loss(pred_class_image.view(-1, 2).float(), label.view(-1))
            pred_class_text = tqn(entity_features.unsqueeze(1), text_features)
            loss_ce_text = ce_loss(pred_class_text.view(-1, 2).float(), label.view(-1))
            loss_clip = clip_loss(image_features_pool.float(), entity_features.float())
            loss = loss_ce_image + loss_ce_text + loss_clip
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        torch.cuda.synchronize()
        step_times.append(time.perf_counter() - t0)
        losses.append(float(loss.detach()))
    timed = step_times[warmup:]
    mean_s = sum(timed) / len(timed)
    return {
        "batch_size": batch_size, "steps": steps, "status": "ok", "text_encoder_frozen": not train_text,
        "peak_allocated_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 3),
        "peak_reserved_GiB": round(torch.cuda.max_memory_reserved() / 2**30, 3),
        "first_step_s": round(step_times[0], 3),
        "mean_step_s_after_warmup": round(mean_s, 4),
        "images_per_s": round(batch_size / mean_s, 1),
        "loss_first_last": [round(losses[0], 4), round(losses[-1], 4)],
        "all_losses_finite": all(l == l and abs(l) != float("inf") for l in losses),
        "trainable_param_tensors": {"image_encoder+tqn": len(trainable) - n_text_trainable, "text_encoder": n_text_trainable},
        "trainable_params": sum(p.numel() for p in trainable),
        "knowledge_encoder_extra_safe_globals": ke_info["extra_safe_globals"],
        "ignored_legacy_keys": ke_info["ignored_legacy_keys"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--train-text", action="store_true")
    args = ap.parse_args()
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    # # cap PyTorch at the VRAM that is actually free, so an over-sized run raises OutOfMemoryError
    # # instead of silently spilling into shared system memory (Windows driver fallback, very slow)
    free_b, total_b = torch.cuda.mem_get_info()
    cap_fraction = max(0.1, (free_b - 256 * 2**20) / total_b)
    torch.cuda.set_per_process_memory_fraction(cap_fraction)
    results = []
    for bs in (args.batch_size, 32):
        try:
            results.append(run(bs, args.steps, device, train_text=args.train_text))
            break
        except torch.OutOfMemoryError:
            results.append({"batch_size": bs, "status": "out of memory", "text_encoder_frozen": not args.train_text,
                            "peak_reserved_GiB": round(torch.cuda.max_memory_reserved() / 2**30, 3)})
            torch.cuda.empty_cache()
            if bs == 32:
                break
    proc = psutil.Process(os.getpid())
    mi = proc.memory_info()
    out = {"note": "synthetic data only; no checkpoint saved", "runs": results,
           "cpu_ram_main_process_peak_GiB": round(getattr(mi, "peak_wset", mi.rss) / 2**30, 2),
           "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "vram_cap_GiB": round(cap_fraction * total_b / 2**30, 2)}
    run_dir = RUNS_ROOT / f"task5_train_probe_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True)
    with open(run_dir / "results.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
