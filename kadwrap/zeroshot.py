# Zero-shot classification with KAD: same computation as the official test scripts
# (query texts -> CLP_clinical.encode_text -> TQN decoder -> softmax[..., 1]).
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .kad_models import tokenize


@torch.no_grad()
def text_features(text_encoder, tokenizer, texts, max_length, device, amp=True):
    tokens = tokenize(tokenizer, texts, max_length, device)
    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        return text_encoder.encode_text(tokens)


@torch.no_grad()
def predict(image_encoder, tqn, images, text_feats, amp=True):
    # # returns P(class present) per image and query, shape (batch, n_queries), float32
    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        img_feats, _ = image_encoder(images)
        logits = tqn(img_feats, text_feats)
    return torch.softmax(logits.float(), dim=-1)[:, :, 1]


def bootstrap_auroc(labels, scores, n_boot=1000, seed=42, alpha=0.05):
    # # image-level bootstrap (resample images with replacement); percentile CIs for every class and
    # # for the mean over classes. Resamples where a class has only one label value are skipped for it.
    rng = np.random.default_rng(seed)
    n, k = labels.shape
    per = np.full((n_boot, k), np.nan)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        y, s = labels[idx], scores[idx]
        for c in range(k):
            pos = y[:, c].sum()
            if 0 < pos < n:
                per[b, c] = roc_auc_score(y[:, c], s[:, c])
    mean = np.nanmean(per, axis=1)
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {
        "per_class": [(float(np.nanpercentile(per[:, c], lo)), float(np.nanpercentile(per[:, c], hi))) for c in range(k)],
        "mean": (float(np.percentile(mean, lo)), float(np.percentile(mean, hi))),
        "n_boot": n_boot, "seed": seed,
        "skipped_class_resamples": int(np.isnan(per).sum()),
    }


def per_class_auroc(labels, scores, classes):
    # # aggregates only: AUROC, positives and negatives per class
    out = {}
    for i, c in enumerate(classes):
        y = labels[:, i]
        n_pos = int(y.sum())
        n_neg = int(len(y) - n_pos)
        auc = float(roc_auc_score(y, scores[:, i])) if 0 < n_pos < len(y) else float("nan")
        out[c] = {"auroc": auc, "n_pos": n_pos, "n_neg": n_neg}
    valid = [v["auroc"] for v in out.values() if not np.isnan(v["auroc"])]
    return out, float(np.mean(valid)) if valid else float("nan")
