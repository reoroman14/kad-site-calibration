# KAD's threshold-based metrics, ported from external/KAD/A3_CLIP/test_chexpert.py:267-326.
#
# KAD rule (compute_mccs): for each class, every predicted score in the evaluated set (in sample order) is
# tried as a threshold (pred >= t -> 1); the first threshold with the strictly highest MCC is kept (start:
# t = 0.0, best MCC = 0.0, so if no threshold gives MCC > 0 the threshold stays 0.0). MCC, F1 (binary) and
# accuracy are then computed at these thresholds ON THE SAME SET (optimistic: thresholds are tuned on the
# test data itself, exactly as KAD does).
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, roc_auc_score


def kad_thresholds_exact(gt, pred):
    # # literal port of KAD's loop (sklearn MCC for every candidate); slow but exact
    thr = []
    for i in range(gt.shape[1]):
        best_t, best_m = 0.0, 0.0
        for j in range(len(pred)):
            t = pred[j, i]
            m = matthews_corrcoef(gt[:, i], (pred[:, i] >= t).astype(float))
            if m > best_m:
                best_m, best_t = m, t
        thr.append(best_t)
    return np.array(thr)


def kad_thresholds_fast(gt, pred):
    # # vectorised version of the same rule (all candidate thresholds at once via sorting)
    thr = []
    for i in range(gt.shape[1]):
        y = gt[:, i] > 0.5
        s = pred[:, i]
        P, N = int(y.sum()), int((~y).sum())
        pos = np.sort(s[y])
        neg = np.sort(s[~y])
        tp = P - np.searchsorted(pos, s, side="left")
        fp = N - np.searchsorted(neg, s, side="left")
        fn, tn = P - tp, N - fp
        num = tp.astype(np.float64) * tn - fp.astype(np.float64) * fn
        den = np.sqrt((tp + fp).astype(np.float64) * (tp + fn) * (tn + fp) * (tn + fn))
        mcc = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
        j = int(np.argmax(mcc))
        thr.append(s[j] if mcc[j] > 0 else 0.0)
    return np.array(thr)


def kad_threshold_metrics(gt, pred, thr):
    # # per-class MCC, F1 (binary), accuracy at pred >= thr
    out = {"mcc": [], "f1": [], "acc": []}
    for i in range(gt.shape[1]):
        b = (pred[:, i] >= thr[i]).astype(float)
        out["mcc"].append(matthews_corrcoef(gt[:, i], b))
        out["f1"].append(f1_score(gt[:, i], b, average="binary", zero_division=0))
        out["acc"].append(accuracy_score(gt[:, i], b))
    return {k: np.array(v) for k, v in out.items()}


def bootstrap_all(gt, pred, n_boot=1000, seed=42, alpha=0.05):
    # # image-level bootstrap (same resampling as kadwrap.zeroshot.bootstrap_auroc); per resample: AUROC per
    # # class and, re-tuning the thresholds on the resample as KAD does, MCC / F1 / accuracy.
    rng = np.random.default_rng(seed)
    n, k = gt.shape
    res = {m: np.full((n_boot, k), np.nan) for m in ("auroc", "mcc", "f1", "acc")}
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        y, s = gt[idx], pred[idx]
        for c in range(k):
            if 0 < y[:, c].sum() < n:
                res["auroc"][b, c] = roc_auc_score(y[:, c], s[:, c])
        thr = kad_thresholds_fast(y, s)
        tm = kad_threshold_metrics(y, s, thr)
        for m in ("mcc", "f1", "acc"):
            res[m][b] = tm[m]
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    ci = {}
    for m, arr in res.items():
        mean = np.nanmean(arr, axis=1)
        ci[m] = {"per_class": [(float(np.nanpercentile(arr[:, c], lo)), float(np.nanpercentile(arr[:, c], hi)))
                               for c in range(k)],
                 "mean": (float(np.nanpercentile(mean, lo)), float(np.nanpercentile(mean, hi)))}
    ci["skipped_auroc_resamples"] = int(np.isnan(res["auroc"]).sum())
    return ci
