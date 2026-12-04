# Task 26: tests of kadwrap/calib_metrics.py against CalibPrompt's own metric functions (tools/metrics.py of the public
# repository, commit c6ec13ec, cloned read only to <PROJECT_ROOT>\external_code\CalibPrompt), on SYNTHETIC data only.
# Also checks that our ECE (eval_calibration.ece) is unchanged.
# Usage: python -I tests/test_calib_metrics_task26.py [--calibprompt <PROJECT_ROOT>\external_code\CalibPrompt]
import argparse
import functools
import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
import kadwrap  # noqa: E402,F401
import numpy as np  # noqa: E402
import torch  # noqa: E402

import eval_calibration as ec  # noqa: E402
from kadwrap import calib_metrics as cm  # noqa: E402

N_OK = 0


def check(name, cond):
    global N_OK
    if not cond:
        raise AssertionError(name)
    N_OK += 1
    print(f"PASS {name}", flush=True)


def load_cp(root, quantile_method="linear"):
    # # CalibPrompt's tools/metrics.py, loaded from its file; KBinsDiscretizer pinned to the quantile method of the
    # # reference environment (scikit-learn <= 1.7: "linear"), see kadwrap/calib_metrics.py
    spec = importlib.util.spec_from_file_location("calibprompt_metrics", str(Path(root) / "tools" / "metrics.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    from sklearn.preprocessing import KBinsDiscretizer
    mod.KBinsDiscretizer = functools.partial(KBinsDiscretizer, quantile_method=quantile_method)
    return mod


def cp_view(y, p):
    # # what CalibPrompt's evaluator does with a two-way softmax: probs [1 - p, p], argmax, max
    probs = np.stack([1.0 - p, p], axis=1)
    pred = np.argmax(probs, axis=1)
    conf = probs[np.arange(len(p)), pred]
    return conf, pred, (np.asarray(y) > 0.5).astype(np.int64)


def kde_reference_f64(conf, pred, gt):
    # # CalibPrompt's ECE_KDE with every tensor in float64 (the same operations, higher precision)
    conf = torch.tensor(conf, dtype=torch.float64)
    acc = (torch.tensor(pred) == torch.tensor(gt)).double()
    n = len(conf)
    bw = 0.3 if n < 100 else (0.2 if n < 500 else (0.1 if n < 2000 else 0.05))
    d = conf.unsqueeze(1) - conf.unsqueeze(1).T
    K = torch.exp(-(d ** 2) / (2 * bw ** 2))
    K.fill_diagonal_(0)
    K = K / torch.clamp(K.sum(dim=1, keepdim=True), min=1e-10)
    return torch.mean(torch.abs(conf - K @ acc)).item()


def cases(rng):
    out = []
    for n in (12, 60, 99, 100, 300, 499, 500, 1500, 1999, 2000, 2001, 2500, 6000, 25596):
        for kind in ("beta", "rare", "sharp", "ties", "half"):
            if kind == "beta":
                p = rng.beta(0.6, 2.0, n)
                y = (rng.random(n) < p).astype(float)
            elif kind == "rare":
                p = rng.beta(0.3, 30.0, n)
                y = (rng.random(n) < 0.01).astype(float)
            elif kind == "sharp":
                z = rng.normal(0, 8, n)
                p = 1.0 / (1.0 + np.exp(-z))          # # many conf values at or very near 1.0
                p[: max(1, n // 50)] = 1.0
                y = (rng.random(n) < 0.3).astype(float)
            elif kind == "ties":
                p = rng.choice([0.05, 0.2, 0.2, 0.7, 0.93], n)
                y = (rng.random(n) < p).astype(float)
            else:
                p = np.full(n, 0.5)
                p[: n // 3] = rng.random(n // 3)
                y = (rng.random(n) < 0.5).astype(float)
            out.append((n, kind, y, p))
    out.append((40, "constant", (rng.random(40) < 0.2).astype(float), np.full(40, 0.13)))
    out.append((3000, "constant", (rng.random(3000) < 0.2).astype(float), np.full(3000, 0.87)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibprompt", default=str(Path(__import__("kadwrap.paths").paths.P["project"]) / "external_code" / "CalibPrompt"))
    a = ap.parse_args()
    import warnings
    warnings.filterwarnings("ignore")
    cp = load_cp(a.calibprompt)
    rng = np.random.default_rng(0)
    C = cases(rng)

    # # ---- top-label view equals CalibPrompt's evaluator view
    ok = True
    for n, kind, y, p in C:
        conf, pred, gt = cp_view(y, p)
        c2, cor = cm.top_label_view(y, p)
        ok &= np.array_equal(conf, c2) and np.array_equal((pred == gt).astype(float), cor)
    check(f"top-label view (conf, correct) equals CalibPrompt's argmax / max on [1-p, p] ({len(C)} cases, incl. p = 0.5)",
          ok)

    # # ---- binned metrics: exact agreement
    for name, mine, theirs in (("ECE (10 equal-width bins, top label)", cm.ece_cp, cp.ECE),
                               ("MCE (count-weighted, as coded)", cm.mce_cp, cp.MCE),
                               ("ACE (10 equal-mass bins, KBinsDiscretizer quantile)", cm.ace_cp, cp.AdaptiveECE)):
        dmax = 0.0
        for n, kind, y, p in C:
            conf, pred, gt = cp_view(y, p)
            dmax = max(dmax, abs(mine(y, p) - float(theirs(conf, pred, gt, 10))))
        check(f"{name}: max |ours - CalibPrompt| = {dmax:.1e} over {len(C)} cases (n 12-25,596)", dmax < 1e-12)

    # # ---- MCE quirk documented: weighted by the bin share, so <= the textbook MCE
    ok = all(cm.mce_cp(y, p) <= cm.mce_unweighted(y, p) + 1e-15 for _, _, y, p in C)
    check("CalibPrompt's MCE (weighted by n_b / n) never exceeds the textbook unweighted MCE", ok)

    # # ---- conf == 1.0 quirk of CalibPrompt's ECE is reproduced (sample in the weight, not in the bin means)
    y = np.array([1, 1, 0, 1, 0, 0, 1, 0], dtype=float)
    p = np.array([1.0, 0.97, 0.95, 0.4, 0.2, 0.5, 0.91, 0.99])
    conf, pred, gt = cp_view(y, p)
    check("ECE with a conf of exactly 1.0 matches CalibPrompt's quirk", abs(cm.ece_cp(y, p) - cp.ECE(conf, pred, gt, 10))
          < 1e-15)

    # # ---- KDE-ECE: exact path vs CalibPrompt (float32) and vs the same algorithm in float64; grid path vs float64
    d32 = d64 = dgrid = dgrid32 = 0.0
    n_exact = n_grid = 0
    for n, kind, y, p in C:
        if n > 6000:
            continue
        conf, pred, gt = cp_view(y, p)
        ref64 = kde_reference_f64(conf, pred, gt)
        ref32 = float(cp.ECE_KDE(conf, pred, gt, p=1))
        mine = cm.kde_ece_cp(y, p)
        if n <= cm.KDE_EXACT_MAX_N:
            n_exact += 1
            d64 = max(d64, abs(mine - ref64))
            d32 = max(d32, abs(mine - ref32))
        else:
            n_grid += 1
            dgrid = max(dgrid, abs(mine - ref64))
            dgrid32 = max(dgrid32, abs(mine - ref32))
    check(f"KDE-ECE exact path (n <= {cm.KDE_EXACT_MAX_N}): max |ours - CalibPrompt algorithm in float64| = {d64:.1e} "
          f"({n_exact} cases)", d64 < 1e-12)
    check(f"KDE-ECE exact path: max |ours - CalibPrompt's float32 function| = {d32:.1e}", d32 < 1e-5)
    check(f"KDE-ECE grid path (n > {cm.KDE_EXACT_MAX_N}, {cm.KDE_GRID} nodes): max |ours - float64 exact| = {dgrid:.1e}, "
          f"vs CalibPrompt float32 {dgrid32:.1e} ({n_grid} cases)", dgrid < 1e-6 and dgrid32 < 1e-5)
    # # the grid against the exact float64 path on one larger set (n = 25,596, the NIH test size)
    n, kind, y, p = [c for c in C if c[0] == 25596 and c[1] == "beta"][0]
    conf, cor = cm.top_label_view(y, p)
    h = cm.kde_bandwidth(n)
    num, den = cm._kde_est_exact(conf, cor, h)
    exact = float(np.mean(np.abs(conf - num / np.maximum(den, 1e-10))))
    dg = abs(cm.kde_ece_cp(y, p) - exact)
    check(f"KDE-ECE grid vs exact float64 at n = 25,596: |diff| = {dg:.1e}", dg < 1e-6)
    check("KDE bandwidth rule (n < 100: 0.3, < 500: 0.2, < 2000: 0.1, else 0.05)",
          [cm.kde_bandwidth(x) for x in (99, 100, 499, 500, 1999, 2000)] == [0.3, 0.2, 0.2, 0.1, 0.1, 0.05])

    # # ---- ACE quantile method: scikit-learn 1.9's default would differ (documented, not used)
    cp_new = load_cp(a.calibprompt, "averaged_inverted_cdf")
    dmax = 0.0
    for n, kind, y, p in C:
        conf, pred, gt = cp_view(y, p)
        dmax = max(dmax, abs(cm.ace_cp(y, p, method="averaged_inverted_cdf") - float(cp_new.AdaptiveECE(conf, pred, gt, 10))))
    check(f"ACE with method averaged_inverted_cdf also matches CalibPrompt under scikit-learn 1.9's default "
          f"(max |diff| {dmax:.1e})", dmax < 1e-12)

    # # ---- our ECE unchanged: eval_calibration.ece against an explicit loop (15 bins on p, positive class)
    ok = True
    for n, kind, y, p in C:
        b = np.minimum((p * 15).astype(int), 14)
        e = sum(abs(y[b == i].sum() - p[b == i].sum()) for i in range(15)) / len(p)
        ok &= abs(ec.ece(y, p) - e) < 1e-12
    check(f"our ECE (eval_calibration.ece: 15 equal-width bins on p, |sum y - sum p| / n) is unchanged ({len(C)} cases)",
          ok)
    check("cp_metrics returns ECE_cp, ACE, MCE, KDE-ECE in CP_KEYS order",
          cm.cp_metrics(C[0][2], C[0][3]) == [cm.ece_cp(C[0][2], C[0][3]), cm.ace_cp(C[0][2], C[0][3]),
                                               cm.mce_cp(C[0][2], C[0][3]), cm.kde_ece_cp(C[0][2], C[0][3])])
    print(f"ALL {N_OK} CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
