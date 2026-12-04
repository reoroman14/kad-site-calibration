# Task 19: tests for scripts/robust_prior_eval.py on SYNTHETIC data only (random arrays; fake run folders in a temporary
# folder that is deleted afterwards). No GPU, no real data.
# Usage: python -I tests/test_robust_prior_eval.py
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
import kadwrap  # noqa: E402,F401
import numpy as np  # noqa: E402

import eval_calibration as ec  # noqa: E402
import prior_shift_eval as pse  # noqa: E402
import robust_prior_eval as rp  # noqa: E402
from train_kad import QUERIES_41  # noqa: E402

SCRIPT = REPO / "scripts" / "robust_prior_eval.py"
PSE = REPO / "scripts" / "prior_shift_eval.py"
N_OK = 0


def check(name, cond):
    global N_OK
    if not cond:
        raise AssertionError(name)
    N_OK += 1
    print(f"PASS {name}", flush=True)


def label_shift_sample(rng, n, prior, mu=1.5):
    # # pure label shift: fixed class conditionals x | y ~ N(+-mu, 1), only the prior changes
    y = (rng.random(n) < prior).astype(np.float64)
    x = rng.normal(np.where(y == 1, mu, -mu), 1.0)
    return x, y


def unit_tests():
    rng = np.random.default_rng(0)
    # # BCTS / logistic fit recovers a known temperature (slope) and bias
    z = rng.normal(0, 2, 200000)
    for a_true, b_true in ((0.6, -0.8), (1.7, 0.5), (1.0, 0.0)):
        y = (rng.random(z.size) < ec.sigmoid(a_true * z + b_true)).astype(float)
        a, b, ok, it, bnd = rp.fit_logistic(z, y)
        check(f"BCTS recovers a={a_true}, b={b_true} (got {a:.3f}, {b:+.3f}, {it} it)",
              ok and not bnd and abs(a - a_true) < 0.03 and abs(b - b_true) < 0.03)
    # # fit equals an independent optimiser (penalised, as in V8)
    from scipy.optimize import minimize
    zs = rng.normal(-1.5, 1.2, 100)
    ys = (rng.random(100) < ec.sigmoid(0.8 * zs + 0.3)).astype(float)
    a, b, ok, _, _ = rp.fit_logistic(zs, ys, lam=rp.PLATT_L2, a_min=rp.A_MIN)

    def f(t):
        u = t[0] * zs + t[1]
        return np.mean(np.logaddexp(0, u) - ys * u) + rp.PLATT_L2 * (t[0] ** 2 + t[1] ** 2)
    ref = minimize(f, [1.0, 0.0], method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-14, "maxiter": 20000}).x
    check(f"penalised Platt equals an independent optimiser ({a:.6f}/{ref[0]:.6f}, {b:.6f}/{ref[1]:.6f})",
          ok and abs(a - ref[0]) < 1e-5 and abs(b - ref[1]) < 1e-5)
    # # all-negative sample stays finite thanks to the penalty
    a0, b0, ok0, _, _ = rp.fit_logistic(zs[:25], np.zeros(25), lam=rp.PLATT_L2, a_min=rp.A_MIN)
    check(f"Platt with 0 positives stays finite (a {a0:.3f}, b {b0:.3f})", ok0 and np.isfinite(a0) and np.isfinite(b0)
          and a0 > 0 and ec.sigmoid(a0 * zs[:25] + b0).max() < 0.05)
    # # a >= a_min: anti-correlated data -> slope on the bound, b optimal (KKT: d/db = 0)
    yn = (rng.random(zs.size) < ec.sigmoid(-2.0 * zs - 2.0)).astype(float)
    a1, b1, ok1, _, bnd1 = rp.fit_logistic(zs, yn, lam=rp.PLATT_L2, a_min=rp.A_MIN)
    _, g1, _ = rp._nll_grad_hess(a1, b1, zs, yn, rp.PLATT_L2)
    check("Platt slope held at the bound a_min for anti-correlated data, gradient in b = 0",
          bnd1 and a1 == rp.A_MIN and abs(g1[1]) < 1e-9 and g1[0] > 0)
    # # BBSE recovers a known prior under pure label shift (hard classifier x >= 0)
    xs, ys_ = label_shift_sample(rng, 400000, 0.3)
    xt, yt = label_shift_sample(rng, 400000, 0.08)
    yh = xs >= 0
    tpr, fpr = yh[ys_ == 1].mean(), yh[ys_ == 0].mean()
    pi, raw, st = rp.bbse_prior(tpr, fpr, float((xt >= 0).mean()))
    check(f"BBSE recovers the target prior 0.08 under pure label shift (got {pi:.4f})", st == "ok"
          and abs(pi - yt.mean()) < 0.005)
    check("BBSE clipping and undefined cases", rp.bbse_prior(0.5, 0.1, 0.05)[2] == "clipped"
          and rp.bbse_prior(0.5, 0.1, 0.05)[0] == rp.BBSE_CLIP[0] and rp.bbse_prior(0.5, 0.1, 0.9)[0] == rp.BBSE_CLIP[1]
          and rp.bbse_prior(0.2, 0.2, 0.3) == (None, None, "undefined"))
    # # V5 (BCTS + EM) recovers the prior when the source model is MIScalibrated; plain EM (V1) does not
    # # true posterior logit under prior 0.3 for N(+-1.5, 1): 3 x + logit(0.3); the model outputs 2 * that + 1
    zt_true = lambda x: 3.0 * x + pse.logit(0.3)  # noqa: E731
    z_src, z_tgt = 2.0 * zt_true(xs) + 1.0, 2.0 * zt_true(xt) + 1.0
    y_src = ys_[:, None]
    bc = rp.bcts_source(z_src[:, None], y_src, [0])[0]
    pt5, _, ok5 = pse.em_prior(bc["a"] * z_tgt + bc["b"], bc["pi_s"])
    pt1, _, _ = pse.em_prior(z_tgt, float(ec.sigmoid(z_src).mean()))
    check(f"V5 BCTS: a {bc['a']:.3f} ~ 0.5, b {bc['b']:+.3f} ~ -0.5", abs(bc["a"] - 0.5) < 0.01
          and abs(bc["b"] + 0.5) < 0.02)
    check(f"V5 EM recovers prior 0.08 with a miscalibrated source (V5 {pt5:.4f}, plain EM {pt1:.4f})",
          ok5 and abs(pt5 - yt.mean()) < 0.005 and abs(pt1 - yt.mean()) > 3 * abs(pt5 - yt.mean()))
    zc = bc["a"] * z_tgt + bc["b"]
    pi6, _, st6 = rp.bbse_prior(bc["tpr"], bc["fpr"], float((ec.sigmoid(zc) >= 0.5).mean()))
    check(f"V6 BBSE after BCTS recovers prior 0.08 ({pi6:.4f})", st6 == "ok" and abs(pi6 - yt.mean()) < 0.005)
    # # V7 with k = all equals V3 up to the smoothing
    y = (rng.random(3000) < 0.12).astype(float)
    n1, n = y.sum(), y.size
    lp = rp.laplace_prior(y)
    check("Laplace prior (n1 + 1) / (k + 2) and |V7(all) - V3 prior| <= 1 / (n + 2)",
          lp == (n1 + 1) / (n + 2) and abs(lp - y.mean()) <= 1 / (n + 2))
    zz = rng.normal(-2, 1, 3000)
    p3 = ec.sigmoid(zz + pse.prior_shift_logit(0.2, float(y.mean())))
    p7 = ec.sigmoid(zz + pse.prior_shift_logit(0.2, lp))
    check("V7(all) probabilities equal V3 up to the smoothing (max |dp| < 1e-3)", np.max(np.abs(p7 - p3)) < 1e-3)
    p7u = ec.sigmoid(zz + pse.prior_shift_logit(0.2, n1 / n))
    check("V7(all) without smoothing equals V3 exactly", np.array_equal(p7u, p3))
    # # draws
    d1, d2 = rp.draw_indices(500, 100, 5), rp.draw_indices(500, 100, 5)
    check("draws: deterministic, without replacement, size k, distinct across seeds",
          all(np.array_equal(x, y_) for x, y_ in zip(d1, d2)) and all(len(set(x.tolist())) == 100 for x in d1)
          and not np.array_equal(d1[0], d1[1]) and len(d1) == 5)
    da = rp.draw_indices(500, "all", 50)
    check("draws: k = all is one draw of every image", len(da) == 1 and np.array_equal(da[0], np.arange(500)))
    # # V8 is monotone (a > 0): AUROC unchanged
    yy = (rng.random(2000) < 0.2).astype(float)
    zz2 = rng.normal(0, 1, 2000) + yy
    a8, b8, _, _, _ = rp.fit_logistic(zz2[:100], yy[:100], lam=rp.PLATT_L2, a_min=rp.A_MIN)
    check("V8 monotone: AUROC of sigmoid(a z + b) equals AUROC of z", a8 > 0
          and ec.auroc(yy, ec.sigmoid(a8 * zz2 + b8)) == ec.auroc(yy, zz2))


def fake_set(rng, n, k, shift, uncertain=False, labels=None, pos=0.25):
    if labels is None:
        vals, pr = ([1, 0, -1], [pos, 0.9 - pos, 0.1]) if uncertain else ([1, 0], [pos, 1 - pos])
        labels = rng.choice(vals, size=(n, k), p=pr).astype(float)
    d = np.where(labels == 1, 1.5, np.where(labels == -1, 0.0, -1.5)) - 1.0 + shift + rng.normal(0, 1.2, (n, k))
    return labels, d


def run(args, timeout=3600):
    r = subprocess.run([sys.executable, "-I", *map(str, args)], capture_output=True, text=True, timeout=timeout)
    lines = [l for l in r.stdout.splitlines() if l.strip()]
    return r, lines


def e2e_tests():
    rng = np.random.default_rng(1)
    tmp = Path(tempfile.mkdtemp(prefix="kad_t19_synth_"))
    try:
        t15, t16, t17, out, cache = tmp / "t15", tmp / "t16", tmp / "t17", tmp / "t19", tmp / "cache"
        cache.mkdir()
        lab = rng.choice([1, 0, -1], size=(3000, 41), p=[0.2, 0.7, 0.1]).astype(np.int8)
        np.save(cache / "labels.npy", lab)
        json.dump({"format": "kad-mimic-cache-v1", "rows": 3000, "label_names": list(QUERIES_41)},
                  open(cache / "manifest.json", "w", encoding="utf-8"))
        r, lines = run([PSE, "train-prior", "--cache", cache, "--out", t17], 600)
        check("synthetic Task 17 train-prior ran", r.returncode == 0)
        sets = {"nih_val5000": (400, ec.NIH_Q, False, 0.1), "chexpert_test": (250, ec.CHEX_Q, False, 0.35),
                "nih_test": (300, ec.NIH_Q, False, 0.05), "mimic_test": (300, list(QUERIES_41), True, 0.2)}
        labs = {s: fake_set(rng, n, len(q), 0.0, u, pos=pp)[0] for s, (n, q, u, pp) in sets.items()}
        folders = {"A": t15, "C": t15, "R0": t15, "task16_A_s1": t16, "task16_A_s2": t16, "task16_C_s1": t16,
                   "task16_C_s2": t16, "task16_C03_s0": t16}
        for name, root in folders.items():
            shift = 0.4 if "C" in name else 0.0
            preds = {s: {"d": fake_set(rng, n, len(q), shift, u, labels=labs[s])[1], "labels": labs[s], "queries": q,
                         "uncertain": u} for s, (n, q, u, _) in sets.items()}
            # # CheXpert val = CheXpert test (same labels and predictions) -> V7(all) must equal V3 up to smoothing
            preds["chexpert_val"] = dict(preds["chexpert_test"])
            (root / name).mkdir(parents=True, exist_ok=True)
            ec.save_preds(root / name, preds)
            json.dump(ec.all_metrics(ec.load_preds(root / name), name),
                      open(root / name / "metrics.json", "w", encoding="utf-8"))
        r, lines = run([PSE, "analyze", "--t15", t15, "--t16", t16, "--out", t17, "--n-boot", 1000])
        check("synthetic Task 17 analysis JSON written by the real Task 17 script",
              r.returncode == 0 and (t17 / "task17_analysis.json").is_file())
        before = {str(p): p.stat().st_mtime_ns for d in (t15, t16, t17) for p in d.rglob("*") if p.is_file()}
        r, lines = run([rp_path := SCRIPT, "analyze", "--t15", t15, "--t16", t16, "--t17", t17, "--out", out,
                        "--n-boot", 1000, "--draws", 4, "--procs", 2,
                        "--log-dir", tmp / "logs"])
        if r.returncode:
            print("\n".join(lines[-3:]))
        check("e2e analyze: exit 0, SUMMARY lines only, no stderr", r.returncode == 0 and lines
              and all(l.startswith("SUMMARY ") for l in lines) and not r.stderr.strip())
        o = json.load(open(out / "task19_analysis.json", encoding="utf-8"))
        check("e2e: V0-V4 reproduce Task 17 exactly (all models, 3 sets)",
              o["check_reproduces_task17"]["max_abs_diff_V0_V4"] == 0.0)
        check("e2e: V0 inside the workers equals Task 17 V0 exactly", o["check_worker_v0"] == 0.0)
        check("e2e: parallel bootstrap reproduces the Task 17 V0 bootstrap",
              o["check_bootstrap_reproduces_task17"] <= 1e-12)
        inv = o["auroc_invariance_V5_V8"]
        sat_txt = ", ".join(f"{v} {inv[v]['saturated']}" for v in ("V5", "V6", "V7", "V8"))
        check(f"e2e: AUROC invariance V5-V8 on the transformed-logit scale, V8 slope > 0 (saturated p: {sat_txt})",
              inv["logit_scale"] <= 1e-12 and inv["v8_min_a"] > 0
              and all(inv[v]["saturated"] > 0 or inv[v]["p_scale"] <= 1e-12 for v in ("V5", "V6", "V7", "V8")))
        dev, n_sat_skip = {}, 0
        for k in rp.MODELS:
            for s in rp.TEST_SETS:
                m0 = o["metrics"][k][s]["V0"]["auroc"]
                for v in ("V5", "V6", "V7", "V8"):
                    if inv[v]["per_model_saturated"][k] > 0:      # # ties from float saturation: logit check above
                        n_sat_skip += 1
                        continue
                    if v in ("V5", "V6"):
                        dev[(k, s, v)] = abs(o["metrics"][k][s][v]["auroc"] - m0)
                        continue
                    for kk in rp.KS:
                        x = o["metrics"][k][s][f"{v}@{kk}"]["auroc"]
                        dev[(k, s, f"{v}@{kk}")] = max(abs(x["p2.5"] - m0), abs(x["p97.5"] - m0), abs(x["mean"] - m0))
        worst = max(dev, key=dev.get)
        check(f"e2e: macro AUROC of V5/V6/V7(k)/V8(k) equals V0 where no p saturates (max dev {dev[worst]:.1e}; "
              f"{len(dev)} compared, {n_sat_skip} model-variant cells with saturation skipped)",
              dev[worst] < 1e-12 and len(dev) > n_sat_skip)
        pe = o["prior_error"]["A s0"]["chexpert_test"]
        check("e2e: V7(all) on val = test equals V3 up to smoothing (prior error <= 1 / (n + 2))",
              pe["V7@all"]["prior_err"]["mean"] <= 1 / 252 + 1e-15 and pe["V7@all"]["prior_err"]["n"] == 1)
        m = o["metrics"]["A s0"]["chexpert_test"]
        check("e2e: V7(all) ECE close to V3 ECE on val = test", abs(m["V7@all"]["ece"]["mean"] - m["V3"]["ece"]) < 0.01)
        check("e2e: draws per k (4, and 1 for all)", m["V7@25"]["ece"]["n"] == 4 and m["V7@all"]["ece"]["n"] == 1)
        check("e2e: 32 bootstraps (4 variants x 4 pairs x 2 sets), no ece_T",
              len(o["bootstrap"]) == 32 and all("ece_T" not in v for v in o["bootstrap"].values()))
        check("e2e: 10 models x 2 sets in the tables", all(len(o["metrics"][k]) == 2 for k in rp.MODELS)
              and len(o["metrics"]) == 10)
        check("e2e: NIH macro over 13 matched labels", o["t17_metrics"]["A s0"]["nih_test"]["V0"]["labels"] == 13)
        check("e2e: C-A per draw for V7/V8 at every k", all(f"{v}@{k}" in o["c_minus_a"]["ensemble/nih_test"]
                                                            for v in ("V7", "V8") for k in rp.KS))
        check("e2e: only one aggregate JSON written", sorted(p.name for p in out.iterdir()) == ["task19_analysis.json"])
        after = {str(p): p.stat().st_mtime_ns for d in (t15, t16, t17) for p in d.rglob("*") if p.is_file()}
        check("e2e: Task 15/16/17 files untouched", before == after)
        logs = list((tmp / "logs").glob("task19_analyze_*.log"))
        check("e2e: full log written to --log-dir, SUMMARY lines also in the log", len(logs) == 1
              and sum(l.startswith("SUMMARY ") for l in lines) == sum(" SUMMARY " in x for x in
                                                                       logs[0].read_text(encoding="utf-8").splitlines()))
        r, lines = run([rp_path, "analyze", "--t15", t15, "--t16", t16, "--t17", t17, "--out", t17, "--log-dir", ""],
                       600)
        check("e2e: refuses to write into a Task 17 folder", r.returncode == 1 and "REFUSED" in r.stdout)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    check("temporary folder deleted", not tmp.exists())


def main():
    unit_tests()
    e2e_tests()
    print(f"ALL {N_OK} CHECKS PASSED")


if __name__ == "__main__":
    main()
