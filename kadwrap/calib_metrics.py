# Task 26: the calibration metrics of CalibPrompt (Basu et al., BMVC 2025; public code github.com/iabh1shekbasu/CalibPrompt,
# tools/metrics.py, commit c6ec13ec), re-implemented in vectorised numpy for binary per-class probabilities.
#
# CalibPrompt evaluates TOP-LABEL calibration of a softmax: conf = max_j prob_j, pred = argmax_j prob_j (first index on
# ties), correct = (pred == gt) (evaluators/vl_evaluator.py lines 111-135). KAD scores every class with a two-way
# (absent / present) softmax, p = P(present), so per class: probs = [1 - p, p], conf = max(p, 1 - p),
# pred = 1 if p > 0.5 else 0, correct = (pred == y). Every function below takes (y, p) and builds this view.
#
# What each function reproduces (with the quirks of the code, which differ from the cited papers in places):
#   ece_cp   ECE(conf, pred, gt, 10): bins = linspace(0, 1, 11); bin = digitize(conf, bins) - 1. conf == 1.0 gets bin
#            10, which the accuracy / confidence loop skips, but np.histogram counts it in the last bin's weight.
#   mce_cp   MCE(conf, pred, gt, 10): bins by digitize(conf, linspace(0, 1, 11)[1:-1]) (conf == 1.0 -> bin 9), and
#            mce = max over occupied bins of |acc_b - conf_b| * n_b / n, i.e. the bin error WEIGHTED by the bin's share
#            of samples. The textbook MCE (Naeini et al. 2015) is the unweighted max |acc_b - conf_b|; it is returned by
#            mce_unweighted for information.
#   ace_cp   AdaptiveECE(conf, pred, gt, 10): sklearn KBinsDiscretizer(n_bins=10, strategy="quantile") on conf, then
#            sum over occupied bins of |acc_b - conf_b| * n_b / n. Bin edges = np.percentile(conf, linspace(0, 100, 11))
#            with numpy's default "linear" method (what scikit-learn <= 1.7, the newest release for CalibPrompt's
#            Python 3.10 reference environment, uses; scikit-learn >= 1.9 defaults to "averaged_inverted_cdf"); edges
#            closer than 1e-8 removed; bin = searchsorted(edges[1:-1], conf, side="right"); constant conf -> one bin.
#   kde_ece_cp  ECE_KDE(conf, pred, gt, p=1): Gaussian kernel on conf with a bandwidth that depends only on n
#            (n < 100: 0.3; < 500: 0.2; < 2000: 0.1; else 0.05), self-pairs excluded (leave-one-out), rows normalised
#            (sum clamped at 1e-10), est_acc_i = sum_j K_ij correct_j / sum_j K_ij, kde = mean |conf_i - est_acc_i|.
#            This is CalibPrompt's simplified Gaussian-kernel version, NOT the Dirichlet-kernel ECE^KDE of Popordanoska
#            et al. (NeurIPS 2022) that it cites. CalibPrompt computes it in float32 torch with an n x n matrix; here it
#            is float64 and exact for n <= KDE_EXACT_MAX_N, and for larger n a linear-binning grid (KDE_GRID nodes) with
#            an FFT convolution, whose error relative to the exact value is far below the float32 rounding of the
#            original (tested).
import numpy as np

N_BINS_CP = 10
KDE_EXACT_MAX_N = 2000
KDE_GRID = 8192
ACE_EDGE_TOL = 1e-8


def top_label_view(y, p):
    # # -> conf, correct (float64) of the two-way softmax [1 - p, p]; ties p == 0.5 predict class 0 (argmax)
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    pred1 = p > 0.5
    conf = np.where(pred1, p, 1.0 - p)
    correct = (pred1 == (y > 0.5)).astype(np.float64)
    return conf, correct


def ece_cp(y, p, n_bins=N_BINS_CP):
    conf, cor = top_label_view(y, p)
    n = len(conf)
    bins = np.linspace(0, 1, n_bins + 1)
    b = np.digitize(conf, bins) - 1
    ok = (b >= 0) & (b < n_bins)
    cnt = np.bincount(b[ok], minlength=n_bins).astype(np.float64)
    sc = np.bincount(b[ok], weights=conf[ok], minlength=n_bins)
    sa = np.bincount(b[ok], weights=cor[ok], minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        acc = np.where(cnt > 0, sa / np.maximum(cnt, 1), 0.0)
        mc = np.where(cnt > 0, sc / np.maximum(cnt, 1), 0.0)
    weights = np.histogram(conf, bins)[0] / n
    return float(np.sum(weights * np.abs(mc - acc)))


def _bin_stats(b, conf, cor, nb):
    cnt = np.bincount(b, minlength=nb).astype(np.float64)
    sc = np.bincount(b, weights=conf, minlength=nb)
    sa = np.bincount(b, weights=cor, minlength=nb)
    occ = cnt > 0
    return cnt[occ], sc[occ] / cnt[occ], sa[occ] / cnt[occ]


def mce_cp(y, p, n_bins=N_BINS_CP):
    conf, cor = top_label_view(y, p)
    b = np.digitize(conf, np.linspace(0, 1, n_bins + 1)[1:-1])
    cnt, mc, acc = _bin_stats(b, conf, cor, n_bins)
    return float(np.max(np.abs(acc - mc) * cnt / len(conf)))


def mce_unweighted(y, p, n_bins=N_BINS_CP):
    # # textbook MCE on the same bins (information only; not CalibPrompt's number)
    conf, cor = top_label_view(y, p)
    b = np.digitize(conf, np.linspace(0, 1, n_bins + 1)[1:-1])
    _, mc, acc = _bin_stats(b, conf, cor, n_bins)
    return float(np.max(np.abs(acc - mc)))


def ace_bins(conf, n_bins=N_BINS_CP, method="linear"):
    # # KBinsDiscretizer(strategy="quantile") fit + transform on one column (see the header)
    conf = np.asarray(conf, dtype=np.float64)
    if conf.min() == conf.max():
        return np.zeros(len(conf), dtype=np.int64)
    levels = np.linspace(0, 100, n_bins + 1)
    edges = np.asarray(np.percentile(conf, levels) if method == "linear" else np.percentile(conf, levels, method=method),
                       dtype=np.float64)
    edges = edges[np.ediff1d(edges, to_begin=np.inf) > ACE_EDGE_TOL]
    return np.searchsorted(edges[1:-1], conf, side="right").astype(np.int64)


def ace_cp(y, p, n_bins=N_BINS_CP, method="linear"):
    conf, cor = top_label_view(y, p)
    b = ace_bins(conf, n_bins, method)
    cnt, mc, acc = _bin_stats(b, conf, cor, int(b.max()) + 1)
    return float(np.sum(np.abs(acc - mc) * cnt) / len(conf))


def kde_bandwidth(n):
    return 0.3 if n < 100 else (0.2 if n < 500 else (0.1 if n < 2000 else 0.05))


def _kde_est_exact(conf, cor, h, chunk=2048):
    n = len(conf)
    num = np.empty(n)
    den = np.empty(n)
    for lo in range(0, n, chunk):
        d = conf[lo:lo + chunk, None] - conf[None, :]
        K = np.exp(-(d * d) / (2.0 * h * h))
        idx = np.arange(lo, min(lo + chunk, n))
        K[idx - lo, idx] = 0.0
        num[lo:lo + chunk] = K @ cor
        den[lo:lo + chunk] = K.sum(axis=1)
    return num, den


def _kde_est_grid(conf, cor, h, G=KDE_GRID):
    from scipy.signal import fftconvolve
    lo, hi = float(conf.min()), float(conf.max())
    n = len(conf)
    if hi - lo <= 0.0:
        # # all equal: every off-diagonal kernel entry is 1
        return cor.sum() - cor, np.full(n, n - 1.0)
    step = (hi - lo) / (G - 1)
    t = (conf - lo) / step
    i0 = np.minimum(np.floor(t).astype(np.int64), G - 2)
    w1 = t - i0
    w0 = 1.0 - w1
    Wd = np.bincount(i0, w0, minlength=G) + np.bincount(i0 + 1, w1, minlength=G)
    Wn = np.bincount(i0, w0 * cor, minlength=G) + np.bincount(i0 + 1, w1 * cor, minlength=G)
    m = np.arange(-(G - 1), G) * step
    kern = np.exp(-(m * m) / (2.0 * h * h))
    Sd = fftconvolve(Wd, kern)[G - 1:2 * G - 1]
    Sn = fftconvolve(Wn, kern)[G - 1:2 * G - 1]
    sd = w0 * Sd[i0] + w1 * Sd[i0 + 1]
    sn = w0 * Sn[i0] + w1 * Sn[i0 + 1]
    return sn - cor, sd - 1.0           # # remove the self pair (K(0) = 1)


def kde_ece_cp(y, p, bandwidth=None, exact_max_n=KDE_EXACT_MAX_N):
    conf, cor = top_label_view(y, p)
    n = len(conf)
    h = kde_bandwidth(n) if bandwidth is None else float(bandwidth)
    num, den = (_kde_est_exact if n <= exact_max_n else _kde_est_grid)(conf, cor, h)
    est = num / np.maximum(den, 1e-10)
    return float(np.mean(np.abs(conf - est)))


CP_KEYS = ("ece_cp", "ace", "mce", "kde_ece")
CP_FUNCS = {"ece_cp": ece_cp, "ace": ace_cp, "mce": mce_cp, "kde_ece": kde_ece_cp}


def cp_metrics(y, p, keys=CP_KEYS):
    return [CP_FUNCS[k](y, p) for k in keys]
