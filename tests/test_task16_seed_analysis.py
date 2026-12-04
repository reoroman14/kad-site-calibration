# Task 16: tests for scripts/task16_seed_analysis.py on SYNTHETIC arrays only (random logits and labels; fake run
# folders in a temporary folder, deleted afterwards). No GPU, no data.
# Usage: python -I tests/test_task16_seed_analysis.py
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
import task16_seed_analysis as ta  # noqa: E402
from train_kad import QUERIES_41  # noqa: E402

SCRIPT = REPO / "scripts" / "task16_seed_analysis.py"
N_OK = 0


def check(name, cond):
    global N_OK
    if not cond:
        raise AssertionError(name)
    N_OK += 1
    print(f"PASS {name}", flush=True)


def fake_set(rng, n, k, shift, uncertain=False, labels=None):
    if labels is None:
        vals, pr = ([1, 0, -1], [0.2, 0.7, 0.1]) if uncertain else ([1, 0], [0.25, 0.75])
        labels = rng.choice(vals, size=(n, k), p=pr).astype(float)
    d = np.where(labels == 1, 1.5, np.where(labels == -1, 0.0, -1.5)) + shift + rng.normal(0, 1.2, (n, k))
    return labels, d


def unit_tests():
    rng = np.random.default_rng(0)
    labels, da = fake_set(rng, 300, 4, 0.0)
    _, db = fake_set(rng, 300, 4, 0.3, labels=labels)
    ta_, tb = 1.3, 0.8
    old = ec.paired_bootstrap(labels, da, db, ta_, tb, n_boot=60, seed=0)
    new = ta.bootstrap_p(labels, ec.sigmoid(da), ec.sigmoid(da / ta_), ec.sigmoid(db), ec.sigmoid(db / tb), 60, 0)
    check("bootstrap_p = eval_calibration.paired_bootstrap exactly (auroc, ece, brier, ece_T)",
          all(old[k] == new[k] for k in ("auroc", "ece", "brier", "ece_T")))
    check("bootstrap_p also reports AURC", "aurc" in new and new["aurc"]["ci95"][0] <= new["aurc"]["ci95"][1])
    same = ta.bootstrap_p(labels, ec.sigmoid(da), ec.sigmoid(da), ec.sigmoid(da), ec.sigmoid(da), 20, 0)
    check("bootstrap_p: identical models -> zero differences", all(v["mean"] == 0 for v in same.values()))
    # # ensemble of three copies of one model = that model
    pr = {"x": {"d": da}}
    p, pt = ta.ensemble([(pr, ta_)] * 3, "x")
    check("ensemble of identical models = the model (raw and after T)",
          np.allclose(p, ec.sigmoid(da)) and np.allclose(pt, ec.sigmoid(da / ta_)))
    p2, _ = ta.ensemble([({"x": {"d": da}}, 1.0), ({"x": {"d": db}}, 1.0)], "x")
    check("ensemble = probability mean (not logit mean)", np.allclose(p2, (ec.sigmoid(da) + ec.sigmoid(db)) / 2))
    # # macro_full on a single model = set_metrics macro
    sm = ec.set_metrics(labels, da, ["a", "b", "c", "d"], ta_)["macro"]
    mf = ta.macro_full(labels, ec.sigmoid(da), ec.sigmoid(da / ta_))
    check("macro_full = eval_calibration.set_metrics macro", all(abs(sm[k] - mf[k]) < 1e-12 for k in ta.TABLE_KEYS))
    s = ta.seed_stats([1.0, 2.0, 3.0])
    check("seed_stats: mean and sample sd (ddof 1)", s["mean"] == 2.0 and abs(s["sd"] - 1.0) < 1e-12)
    check("sign_consistency", ta.sign_consistency(np.array([0.1, 0.2, 0.01]))["same_sign_all"]
          and not ta.sign_consistency(np.array([0.1, -0.2, 0.3]))["same_sign_all"]
          and not ta.sign_consistency(np.array([0.1, 0.0, 0.3]))["same_sign_all"])


def e2e_tests():
    rng = np.random.default_rng(1)
    tmp = Path(tempfile.mkdtemp(prefix="kad_t16_analysis_synth_"))
    try:
        t15, t16 = tmp / "t15", tmp / "t16"
        sets = {"nih_val5000": (200, ec.NIH_Q, False), "chexpert_test": (120, ec.CHEX_Q, False),
                "chexpert_val": (60, ec.CHEX_Q, False), "nih_test": (250, ec.NIH_Q, False),
                "mimic_test": (300, list(QUERIES_41), True)}
        lab = {s: fake_set(rng, n, len(q), 0.0, u)[0] for s, (n, q, u) in sets.items()}
        folders = {"A": t15, "C": t15, "B": t15, "task16_A_s1": t16, "task16_A_s2": t16, "task16_C_s1": t16,
                   "task16_C_s2": t16, "task16_C03_s0": t16}
        for i, (name, root) in enumerate(folders.items()):
            shift = 0.2 if "C" in name else 0.0
            preds = {s: {"d": fake_set(rng, n, len(q), shift, u, labels=lab[s])[1], "labels": lab[s], "queries": q,
                         "uncertain": u} for s, (n, q, u) in sets.items()}
            (root / name).mkdir(parents=True)
            ec.save_preds(root / name, preds)
            res = ec.all_metrics(ec.load_preds(root / name), name)
            with open(root / name / "metrics.json", "w", encoding="utf-8") as fh:
                json.dump(res, fh)
        # # a Task 15 bootstrap JSON made by eval_calibration's own compare
        r = subprocess.run([sys.executable, "-I", str(REPO / "scripts" / "eval_calibration.py"), "compare", "--base", "A",
                            "--arms", "B", "C", "--out", str(t15), "--log-dir", str(tmp / "logs")],
                           capture_output=True, text=True, timeout=1800)
        check("e2e: synthetic Task 15 bootstrap JSON written", r.returncode == 0
              and (t15 / "bootstrap_A_vs_B_C.json").is_file())
        r = subprocess.run([sys.executable, "-I", str(SCRIPT), "--t15", str(t15), "--t16", str(t16)],
                           capture_output=True, text=True, timeout=3600)
        lines = [l for l in r.stdout.splitlines() if l.strip()]
        if r.returncode:
            print("\n".join(lines[-3:]))
        check("e2e: analysis exit 0, SUMMARY lines only", r.returncode == 0 and lines
              and all(l.startswith("SUMMARY ") for l in lines) and not r.stderr.strip())
        out = json.load(open(t16 / "task16_analysis.json", encoding="utf-8"))
        check("e2e: seed-0 bootstrap reproduces the Task 15 JSON exactly",
              set(out["check_reproduces_task15"]) == {"chexpert_test", "nih_test"}
              and max(out["check_reproduces_task15"].values()) <= 1e-12)
        check("e2e: per-seed, ensemble and C03 bootstraps present",
              len(out["bootstrap_per_seed"]) == 6 and len(out["bootstrap_ensemble"]) == 2 and len(out["bootstrap_c03"]) == 4)
        m = json.load(open(t15 / "A" / "metrics.json", encoding="utf-8"))
        check("e2e: table values copied from metrics.json",
              out["table"]["nih_test"]["A s0"]["auroc"] == m["sets"]["nih_test"]["macro"]["auroc"])
        st = out["seed_stats"]["chexpert_test"]["C"]["auroc"]
        check("e2e: seed mean over the three C runs", abs(st["mean"] - np.mean(st["values"])) < 1e-15
              and len(st["values"]) == 3)
        check("e2e: aspiration line present for every run", len(out["mimic_mean_p"]) == 7
              and all("p_unc" in v["aspiration"] for v in out["mimic_mean_p"].values()))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    check("temporary folder deleted", not tmp.exists())


def main():
    unit_tests()
    e2e_tests()
    print(f"ALL {N_OK} CHECKS PASSED")


if __name__ == "__main__":
    main()
