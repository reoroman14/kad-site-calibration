# Task 27: tests of carzero_calib_task27 (extras_job, draw0_invariance, smallest_k) and of the pure helpers of
# carzero_task27, on SYNTHETIC arrays only (no data file is read; nothing is written).
# Usage: .venv\Scripts\python.exe -I tests\test_carzero_calib_task27.py
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(1, str(REPO / "scripts"))
import kadwrap  # noqa: E402,F401
import numpy as np  # noqa: E402

import calibprompt_task26 as ct  # noqa: E402
import carzero_calib_task27 as cc  # noqa: E402
import eval_calibration as ec  # noqa: E402
import prior_shift_eval as pse  # noqa: E402

N_OK = 0


def check(name, cond):
    global N_OK
    if not cond:
        raise AssertionError(name)
    N_OK += 1
    print(f"PASS {name}", flush=True)


def synth(rng, n, prev, shift=0.0):
    # # score z = logit of a calibrated posterior under prior `prev`; labels drawn from it
    K = len(prev)
    y = (rng.random((n, K)) < prev).astype(np.float64)
    z = rng.normal(size=(n, K)) + np.where(y > 0, 1.5, -1.5)
    # # make z the Bayes logit for equal-variance Gaussians (means +-1.5, sd 1): log-lik ratio = 3 x, plus prior logit
    x = z
    zb = 3.0 * x + np.log(np.array(prev) / (1 - np.array(prev))) + shift
    return zb, y


def make_job(rng):
    src_prev = [0.2, 0.1, 0.3, 0.05]
    tgt_prev = [0.05, 0.25, 0.3, 0.15]
    zs, ys = synth(rng, 20000, src_prev)
    # # target: same p(x|y), other priors; scores keep the SOURCE prior term (zero-shot model trained on source)
    K = len(tgt_prev)
    y = (rng.random((20000, K)) < tgt_prev).astype(np.float64)
    x = rng.normal(size=(20000, K)) + np.where(y > 0, 1.5, -1.5)
    z = 3.0 * x + np.log(np.array(src_prev) / (1 - np.array(src_prev)))
    yv = (rng.random((800, K)) < tgt_prev).astype(np.float64)
    xv = rng.normal(size=(800, K)) + np.where(yv > 0, 1.5, -1.5)
    zv = 3.0 * xv + np.log(np.array(src_prev) / (1 - np.array(src_prev)))
    p = ec.sigmoid(z)
    cols = [0, 1, 2, 3]
    return {"site": "syn", "model": "CARZero", "z": z, "p": p, "lab": y, "zv": zv, "labv": yv,
            "pi_s": ec.sigmoid(zs).mean(axis=0), "pi0": p.mean(axis=0),
            "true": {c: pse.prevalence(y, c)[0] for c in cols}, "cols": cols, "groups": {"all": cols},
            "n_draws": 50, "z_src": zs, "y_src": ys, "mimic_cols": {0: 0, 1: 1, 2: 2}, "T": 1.0,
            "m_sel": {"V9t": 10, "V9s": 20}}, tgt_prev


def main():
    rng = np.random.default_rng(0)
    job, tgt = make_job(rng)
    r = cc.extras_job(job)
    se = __import__("site_calibration_task21").SiteEval(job["lab"], job["cols"], job["groups"])
    v0 = ct.macros(se, ct.per_class(se, lambda c: job["p"][:, c], ct.FULL_KEYS), ct.FULL_KEYS)
    check("TS with T = 1 equals V0 (all metrics)", np.allclose(r["TS"], v0, atol=0, rtol=0))
    pr = r["V1_prior"]["per_class"]
    check("V1 (EM) recovers the target prior under pure label shift (|err| < 0.01, 3 classes)",
          all(abs(pr[c]["pi_t"] - tgt[c]) < 0.01 for c in (0, 1, 2)))
    check("V5 (BCTS + EM) also recovers it (|err| < 0.01)",
          all(abs(r["V5_prior"]["per_class"][c]["pi_t"] - tgt[c]) < 0.01 for c in (0, 1, 2)))
    check("V6 (BBSE) recovers it (|err| < 0.02)",
          all(abs(r["V6_prior"]["per_class"][c]["pi_t"] - tgt[c]) < 0.02 for c in (0, 1, 2)))
    check("unsupervised variants only on classes with a MIMIC label (3 of 4)", r["unsup_classes"] == [0, 1, 2]
          and r["V1_prior"]["of"] == 3)
    check("AUROC invariance of V1/V3/V5/V6/V9t@0 is exact", r["invariance"]["max_abs_auroc_diff"] == 0.0)
    check("no collapse under pure label shift", r["V1_prior"]["collapsed"] == 0 and r["V5_prior"]["collapsed"] == 0)
    check("V1 lowers ECE vs V0 under pure label shift", r["V1"][0][1] < v0[0][1])
    check("prior errors for every k <= pool size (500 <= 800)", set(r["prior_err"]) == {"10", "25", "50", "100",
                                                                                      "200", "500"})
    mj = ct.metrics_job({**{k: v for k, v in job.items() if k not in ("z_src", "y_src")}, "part": 25})
    mx, sat = cc.draw0_invariance(job, mj, 25)
    # # (the synthetic logits reach |z| ~ 19, so V8 saturates some p to 1.0; AUROC must still be unchanged)
    check("draw-0 AUROC invariance of V7/V9t/V9s/V8 from metrics_job is exact", mx == 0.0)
    check("V7@25 metrics_job draws: 50", mj["V7@25"].shape[0] == 50)
    sh = {"V7@10": 0.5, "V7@25": 0.79, "V7@50": 0.81, "V7@100": 0.9, "V9t@10": None}
    check("smallest_k: first k reaching 80 %; None if never", cc.smallest_k(sh, "V7") == 50
          and cc.smallest_k(sh, "V9t") is None)
    # # pure helpers of the inference script (no model, no data)
    import importlib
    cz = importlib.import_module("carzero_task27")
    check("Open-I name normalisation drops the inner _<n> only", cz._openi_norm("CXR12_3_IM-0001-1001.png")
          == cz._openi_norm("CXR12_IM-0001-1001.png") and cz._openi_norm("CXR12_IM-0001-1001.png")
          == "cxr12_im-0001-1001.png")
    sp = {"nih": ["a", "b"], "chexpert": ["b", "c"], "det10": ["d"], "openi": ["a", "e"], "padchest": ["f", "c"]}
    check("MIMIC prompt union keeps order and drops duplicates", cz.set_prompts("mimic_test", sp)
          == ["a", "b", "c", "d", "e", "f"] and cz.set_prompts("nih_val5000", sp) == ["a", "b", "d"])
    print(f"ALL {N_OK} CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
