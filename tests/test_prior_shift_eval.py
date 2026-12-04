# Task 17: tests for scripts/prior_shift_eval.py on SYNTHETIC arrays only (random logits and labels; fake run folders
# and a fake training cache in a temporary folder, deleted afterwards). No GPU, no data.
# Usage: python -I tests/test_prior_shift_eval.py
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
import prior_shift_eval as ps  # noqa: E402
from train_kad import QUERIES_41  # noqa: E402

SCRIPT = REPO / "scripts" / "prior_shift_eval.py"
N_OK = 0


def check(name, cond):
    global N_OK
    if not cond:
        raise AssertionError(name)
    N_OK += 1
    print(f"PASS {name}", flush=True)


def simulate(rng, n, prior, mu=1.2, pi_ref=0.3):
    # # y ~ Bernoulli(prior); x | y ~ N(+-mu, 1). Scores = exact posterior logit under the SOURCE prior pi_ref:
    # # z = 2 mu x + logit(pi_ref). The source-calibrated classifier for prior-shift EM.
    y = (rng.random(n) < prior).astype(float)
    x = rng.normal(np.where(y == 1, mu, -mu), 1.0)
    return y, 2 * mu * x + np.log(pi_ref / (1 - pi_ref))


def unit_tests():
    rng = np.random.default_rng(0)
    p = rng.random(1000) * 0.98 + 0.01
    for pi in (0.01, 0.2, 0.5, 0.9):
        check(f"formula: pi_t = pi_s = {pi} gives p' = p", np.allclose(ps.adjust_prior(p, pi, pi), p, rtol=0, atol=1e-15))
        check(f"logit shift: pi_t = pi_s = {pi} gives delta = 0", ps.prior_shift_logit(pi, pi) == 0.0)
    for pi_s, pi_t in ((0.3, 0.05), (0.05, 0.4), (0.5, 0.5), (0.02, 0.019)):
        lhs = ps.adjust_prior(p, pi_s, pi_t)
        rhs = ec.sigmoid(ps.logit(p) + ps.prior_shift_logit(pi_s, pi_t))
        check(f"formula = logit form (pi_s {pi_s}, pi_t {pi_t})", np.max(np.abs(lhs - rhs)) < 1e-13)
    q = ps.adjust_prior(p, 0.3, 0.1)
    check("lower target prior lowers every p", np.all(q < p))
    check("adjustment is strictly monotone (order kept)", np.array_equal(np.argsort(p), np.argsort(q)))
    # # Bayes: posterior under prior pi_a, re-weighted to pi_b, equals the posterior under pi_b
    z = rng.normal(0, 2, 500)
    lr = np.exp(z)                                        # # likelihood ratio
    post = lambda pi: pi * lr / (pi * lr + (1 - pi))      # noqa: E731
    check("formula maps the posterior under pi_s to the posterior under pi_t",
          np.max(np.abs(ps.adjust_prior(post(0.2), 0.2, 0.07) - post(0.07))) < 1e-12)
    # # EM convergence to a known prior on simulated data
    for prior in (0.03, 0.1, 0.3, 0.6):
        y, zz = simulate(rng, 200000, prior)
        est, it, ok = ps.em_prior(zz, 0.3)
        check(f"EM: recovers target prior {prior} (est {est:.4f}, {it} it)", ok and abs(est - prior) < 0.01)
    y, zz = simulate(rng, 200000, 0.3)
    est, it, ok = ps.em_prior(zz, 0.3)
    check("EM: no shift -> pi_t close to pi_s", ok and abs(est - 0.3) < 0.01)
    # # EM fixed point: pi_s = mean p on the same set -> converges at once to pi_s
    pp = ec.sigmoid(zz)
    est, it, ok = ps.em_prior(zz, float(pp.mean()))
    check("EM: pi_s = mean p on the target set is a fixed point (1 iteration)", ok and it == 1
          and abs(est - pp.mean()) < 1e-6)
    est, it, ok = ps.em_prior(zz, 0.3, max_iter=2)
    check("EM: max_iter respected", it <= 2)
    # # stopping rule: last change < tol
    _, it_tight, _ = ps.em_prior(simulate(rng, 50000, 0.05)[1], 0.3, tol=1e-9)
    _, it_loose, _ = ps.em_prior(simulate(rng, 50000, 0.05)[1], 0.3, tol=1e-3)
    check("EM: a tighter tolerance needs more iterations", it_tight > it_loose)
    # # set_point = eval_calibration on a single model, AUROC invariance
    labels = rng.choice([1.0, 0.0], size=(400, 3), p=[0.2, 0.8])
    d = np.where(labels == 1, 1.0, -1.0) + rng.normal(0, 1.3, labels.shape)
    per, mac = ps.set_point(labels, ec.sigmoid(d), range(3))
    sm = ec.set_metrics(labels, d, ["a", "b", "c"], 1.3)["macro"]
    check("set_point macro = eval_calibration.set_metrics macro exactly",
          all(mac[k] == sm[k] for k in ps.POINT_KEYS) and mac["labels"] == sm["labels"])
    per2, _ = ps.set_point(labels, ec.sigmoid(d + np.array([-2.0, 0.5, 1.7])), range(3))
    check("AUROC unchanged by per-label logit shifts", all(abs(per[k]["auroc"] - per2[k]["auroc"]) < 1e-15 for k in per))
    # # matching
    pairs = ps.match_columns(ec.NIH_Q, list(QUERIES_41))
    unmatched = [ec.NIH_Q[k] for k, j in pairs if j is None]
    check("NIH matching: only fibrosis unmatched", unmatched == ["fibrosis"])
    check("NIH matching: lung mass -> mass, lung nodule -> nodule",
          QUERIES_41[dict(pairs)[ec.NIH_Q.index("lung mass")]] == "mass"
          and QUERIES_41[dict(pairs)[ec.NIH_Q.index("lung nodule")]] == "nodule")
    check("CheXpert matching: all 5 matched", all(j is not None for _, j in ps.match_columns(ec.CHEX_Q, list(QUERIES_41))))


def fake_set(rng, n, k, shift, uncertain=False, labels=None, pos=0.25):
    if labels is None:
        vals, pr = ([1, 0, -1], [pos, 0.9 - pos, 0.1]) if uncertain else ([1, 0], [pos, 1 - pos])
        labels = rng.choice(vals, size=(n, k), p=pr).astype(float)
    d = np.where(labels == 1, 1.5, np.where(labels == -1, 0.0, -1.5)) - 1.0 + shift + rng.normal(0, 1.2, (n, k))
    return labels, d


def e2e_tests():
    rng = np.random.default_rng(1)
    tmp = Path(tempfile.mkdtemp(prefix="kad_t17_prior_synth_"))
    try:
        t15, t16, out, cache = tmp / "t15", tmp / "t16", tmp / "t17", tmp / "cache"
        # # fake training cache (41 labels in QUERIES_41 order)
        cache.mkdir()
        lab = rng.choice([1, 0, -1], size=(3000, 41), p=[0.2, 0.7, 0.1]).astype(np.int8)
        np.save(cache / "labels.npy", lab)
        json.dump({"format": "kad-mimic-cache-v1", "rows": 3000, "label_names": list(QUERIES_41)},
                  open(cache / "manifest.json", "w", encoding="utf-8"))
        r = subprocess.run([sys.executable, "-I", str(SCRIPT), "train-prior", "--cache", str(cache), "--out", str(out)],
                           capture_output=True, text=True, timeout=600)
        lines = [l for l in r.stdout.splitlines() if l.strip()]
        check("e2e train-prior: exit 0, SUMMARY lines only", r.returncode == 0 and lines
              and all(l.startswith("SUMMARY ") for l in lines) and not r.stderr.strip())
        cnt = json.load(open(out / "mimic_train_label_counts.json", encoding="utf-8"))
        j = QUERIES_41.index("edema")
        check("e2e train-prior: per-label counts and prevalence",
              cnt["per_label"]["edema"]["n_pos"] == int((lab[:, j] == 1).sum())
              and abs(cnt["per_label"]["edema"]["prev_pos_over_rows"] - (lab[:, j] == 1).mean()) < 1e-15
              and cnt["totals"]["unc"] == int((lab == -1).sum()) and cnt["matches_task15_totals"] is False)
        # # fake run folders: NIH-like target with lower prevalence than the MIMIC-like source
        sets = {"nih_val5000": (200, ec.NIH_Q, False, 0.1), "chexpert_test": (150, ec.CHEX_Q, False, 0.35),
                "chexpert_val": (60, ec.CHEX_Q, False, 0.35), "nih_test": (300, ec.NIH_Q, False, 0.05),
                "mimic_test": (300, list(QUERIES_41), True, 0.2)}
        labs = {s: fake_set(rng, n, len(q), 0.0, u, pos=pp)[0] for s, (n, q, u, pp) in sets.items()}
        folders = {"A": t15, "C": t15, "R0": t15, "task16_A_s1": t16, "task16_A_s2": t16, "task16_C_s1": t16,
                   "task16_C_s2": t16, "task16_C03_s0": t16}
        P0 = {}
        for name, root in folders.items():
            shift = 0.4 if "C" in name else 0.0
            preds = {s: {"d": fake_set(rng, n, len(q), shift, u, labels=labs[s])[1], "labels": labs[s], "queries": q,
                         "uncertain": u} for s, (n, q, u, _) in sets.items()}
            (root / name).mkdir(parents=True, exist_ok=True)
            ec.save_preds(root / name, preds)
            res = ec.all_metrics(ec.load_preds(root / name), name)
            json.dump(res, open(root / name / "metrics.json", "w", encoding="utf-8"))
            P0[name] = res
        # # Task 16 JSON from the real Task 16 analysis script (for the exact-reproduction checks)
        r = subprocess.run([sys.executable, "-I", str(REPO / "scripts" / "eval_calibration.py"), "compare", "--base", "A",
                            "--arms", "C", "--out", str(t15), "--log-dir", str(tmp / "logs")],
                           capture_output=True, text=True, timeout=1800)
        (t15 / "bootstrap_A_vs_C.json").rename(t15 / "bootstrap_A_vs_B_C.json")
        r = subprocess.run([sys.executable, "-I", str(REPO / "scripts" / "task16_seed_analysis.py"), "--t15", str(t15),
                            "--t16", str(t16), "--n-boot", "1000"], capture_output=True, text=True, timeout=3600)
        check("e2e: synthetic Task 16 analysis JSON written", r.returncode == 0
              and (t16 / "task16_analysis.json").is_file())
        r = subprocess.run([sys.executable, "-I", str(SCRIPT), "analyze", "--t15", str(t15), "--t16", str(t16),
                            "--out", str(out)], capture_output=True, text=True, timeout=3600)
        lines = [l for l in r.stdout.splitlines() if l.strip()]
        if r.returncode:
            print("\n".join(lines[-3:]))
        check("e2e analyze: exit 0, SUMMARY lines only", r.returncode == 0 and lines
              and all(l.startswith("SUMMARY ") for l in lines) and not r.stderr.strip())
        o = json.load(open(out / "task17_analysis.json", encoding="utf-8"))
        check("e2e: V0 reproduces metrics.json and Task 16 ensembles exactly",
              o["check_v0_reproduces"]["max_abs_diff"] == 0.0 and o["check_v0_reproduces"]["ensembles_checked"])
        check("e2e: V0 on all labels equals metrics.json (NIH, A s0)",
              all(o["metrics_all_labels_V0"]["A s0"]["nih_test"][k] == P0["A"]["sets"]["nih_test"]["macro"][k]
                  for k in ps.POINT_KEYS))
        check("e2e: V0 bootstrap reproduces Task 16 (CheXpert 4 + NIH s0 all labels)",
              len(o["check_bootstrap_reproduces_task16"]) == 5
              and max(o["check_bootstrap_reproduces_task16"].values()) <= 1e-12)
        check("e2e: fibrosis unmatched on NIH, macro over 13 labels",
              o["unmatched_labels"]["nih_test"] == ["fibrosis"]
              and o["metrics"]["A s0"]["nih_test"]["V1"]["labels"] == 13
              and o["metrics"]["A s0"]["nih_test"]["V0"]["labels"] == 13
              and o["metrics_all_labels_V0"]["A s0"]["nih_test"]["labels"] == 14)
        inv = o["auroc_invariance_max_abs"]
        check("e2e: AUROC invariance (logit scale exact; probability scale exact when nothing saturates)",
              inv["logit_scale"] <= 1e-12 and (inv["saturated_p_total"] > 0 or inv["p_scale"] <= 1e-12))
        check("e2e: macro AUROC of V1-V3 equals V0 on NIH for every model (no saturation there)",
              all(abs(o["metrics"][k]["nih_test"][v]["auroc"] - o["metrics"][k]["nih_test"]["V0"]["auroc"]) < 1e-12
                  for k in o["metrics"] for v in ("V1", "V2", "V3")
                  if o["auroc_invariance"][k]["nih_test"][v]["saturated_p"] == 0))
        em = o["em_details"]["A s0"]["mimic_test"]["edema"]["V1"]
        check("e2e: MIMIC test V1 is the identity (pi_s = mean p on the same set)",
              abs(em["pi_t"] - em["pi_s"]) < 1e-6 and em["iterations"] == 1)
        check("e2e: V1 moves NIH EM prior towards the lower target prevalence",
              o["em_error"]["A s0"]["nih_test"]["V1"] < o["em_error"]["A s0"]["nih_test"]["source_V1"])
        check("e2e: bootstraps for V0 and V1, 3 seeds + ensemble, 2 sets", len(o["bootstrap"]) == 16)
        check("e2e: calibration-in-the-large for 8 runs + 2 ensembles on 3 sets",
              all(len(o["calib_in_large"][s]) == 10 for s in ps.SETS))
        files = sorted(p.name for p in out.iterdir())
        check("e2e: only the two aggregate JSON files written", files == ["mimic_train_label_counts.json",
                                                                         "task17_analysis.json"])
        r = subprocess.run([sys.executable, "-I", str(SCRIPT), "analyze", "--t15", str(t15), "--t16", str(t16),
                            "--out", str(t16)], capture_output=True, text=True, timeout=600)
        check("e2e: refuses to write into a Task 16 folder", r.returncode == 1 and "REFUSED" in r.stdout)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    check("temporary folder deleted", not tmp.exists())


def main():
    unit_tests()
    e2e_tests()
    print(f"ALL {N_OK} CHECKS PASSED")


if __name__ == "__main__":
    main()
