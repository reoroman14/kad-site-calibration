# Task 15 step 2: tests for scripts/eval_calibration.py on SYNTHETIC data only (random arrays; dummy images and CSVs
# in a temporary folder, deleted afterwards). The end-to-end part uses the released KAD_224 weights (no data) and
# needs the GPU.
# Usage: python -I tests/test_eval_calibration.py [--no-e2e]
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(REPO / "scripts"))
import kadwrap  # noqa: E402,F401
import numpy as np  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

import eval_calibration as ec  # noqa: E402

N_OK = 0
SCRIPT = REPO / "scripts" / "eval_calibration.py"


def check(name, cond):
    global N_OK
    if not cond:
        raise AssertionError(name)
    N_OK += 1
    print(f"PASS {name}", flush=True)


def unit_tests():
    rng = np.random.default_rng(0)
    # # AUROC = sklearn, including ties
    for i in range(5):
        y = rng.integers(0, 2, 500)
        s = np.round(rng.random(500) + 0.3 * y, 1 if i % 2 else 6)
        check(f"auroc = sklearn (case {i}, ties {i % 2 == 1})", abs(ec.auroc(y, s) - roc_auc_score(y, s)) < 1e-12)
    check("auroc nan with one class", math.isnan(ec.auroc(np.zeros(5), np.arange(5))))

    # # ECE: hand example. p in bins: 0.05,0.05 (bin 0), 0.95 (bin 14), 1.0 (bin 14: last bin includes 1)
    y = np.array([0, 1, 1, 0])
    p = np.array([0.05, 0.05, 0.95, 1.0])
    # # bin 0: |1 - 0.1| = 0.9; bin 14: |1 - 1.95| = 0.95; total / 4
    check("ece hand example", abs(ec.ece(y, p) - (0.9 + 0.95) / 4) < 1e-12)
    check("ece = 0 for perfectly calibrated bins", ec.ece(np.array([0, 1, 0, 1]), np.array([.5, .5, .5, .5])) == 0.0)
    pb = np.array([0.0, 1 / 15, 0.9999, 14 / 15 - 1e-12])
    check("ece bin edges: 1/15 goes to bin 1, 1.0 to bin 14", np.array_equal(
        np.minimum((np.append(pb, 1.0) * 15).astype(int), 14), [0, 1, 14, 13, 14]))
    check("brier", abs(ec.brier([0, 1], [0.2, 0.6]) - (0.04 + 0.16) / 2) < 1e-12)

    # # selective prediction: confidence ordering and coverage points
    y = np.array([1, 0, 1, 0])
    p = np.array([0.9, 0.2, 0.4, 0.55])         # # conf 0.9, 0.8, 0.6, 0.55; risk .01, .04, .36, .3025
    r = ec.selective(y, p)
    sel = np.cumsum([.01, .04, .36, .3025]) / np.arange(1, 5)
    check("selective: AURC = mean selective risk", abs(r["aurc"] - sel.mean()) < 1e-12)
    check("selective: Brier@50 = 2 most confident, @70 = 3, @90 = 4",
          abs(r["brier@50"] - sel[1]) < 1e-12 and abs(r["brier@70"] - sel[2]) < 1e-12 and abs(r["brier@90"] - sel[3]) < 1e-12)
    check("selective: Brier@100 equals plain Brier", abs(ec.selective(y, p, (1.0,))["brier@100"] - ec.brier(y, p)) < 1e-12)

    # # temperature: recovers a known T
    d = rng.normal(0, 3, 200000)
    yt = (rng.random(len(d)) < ec.sigmoid(d / 2.5)).astype(float)
    t, nll_t, nll_1 = ec.fit_temperature(d, yt)
    check(f"temperature recovered (T {t:.3f} vs 2.5) and NLL improved", abs(t - 2.5) < 0.05 and nll_t < nll_1)
    check("sigmoid(d) = softmax([0, d])[1]", np.allclose(ec.sigmoid(np.array([-30., -1., 0., 2., 40.])),
                                                     1 / (1 + np.exp(-np.array([-30., -1., 0., 2., 40.])))))
    check("temperature scaling lowers ECE of an over-confident model",
          ec.ece(yt, ec.sigmoid(d / t)) < ec.ece(yt, ec.sigmoid(d)))

    # # set metrics with -1 entries: excluded from binary metrics, used in mean-p table
    n, k = 300, 3
    labels = rng.choice([1, 0, -1], size=(n, k), p=[0.3, 0.5, 0.2]).astype(float)
    dd = np.where(labels == 1, 2.0, np.where(labels == -1, 0.0, -2.0)) + rng.normal(0, 0.5, (n, k))
    labels[:, 2] = np.where(labels[:, 2] == 1, 0, labels[:, 2])          # # label 2: no positives -> skipped
    sm = ec.set_metrics(labels, dd, ["a", "b", "c"], 1.0, uncertain=True)
    m0 = (labels[:, 0] == 0) | (labels[:, 0] == 1)
    check("set_metrics: -1 excluded from AUROC", abs(sm["per_label"]["a"]["auroc"]
                                                     - roc_auc_score(labels[m0, 0], dd[m0, 0])) < 1e-12)
    check("set_metrics: a label with one class is skipped, macro over the rest",
          "skipped" in sm["per_label"]["c"] and sm["macro"]["labels"] == 2)
    mp = sm["mean_p_by_label_value"]
    check("mean p: ordered pos > unc > neg for the synthetic model",
          mp["per_label"]["a"]["ordered"] and mp["macro"]["labels_with_all_three"] == 2 and mp["macro"]["macro_ordered"])
    check("mean p: values = direct means", abs(mp["per_label"]["b"]["p_unc"]
                                              - ec.sigmoid(dd[labels[:, 1] == -1, 1]).mean()) < 1e-12)
    check("T = 1: *_T metrics equal raw", sm["macro"]["ece"] == sm["macro"]["ece_T"]
          and sm["macro"]["aurc"] == sm["macro"]["aurc_T"])

    # # paired bootstrap
    lab = rng.integers(0, 2, (400, 4)).astype(float)
    da = rng.normal(0, 1, (400, 4)) + lab
    r = ec.paired_bootstrap(lab, da, da, 1.0, 1.0, n_boot=50, seed=0)
    check("bootstrap: identical models -> zero differences", all(v["mean"] == 0 and v["ci95"] == [0, 0] for v in r.values()))
    db = da + lab                                      # # better separation
    r = ec.paired_bootstrap(lab, da, db, 1.0, 1.0, n_boot=200, seed=0)
    check("bootstrap: better model -> positive AUROC difference with CI above 0", r["auroc"]["ci95"][0] > 0)
    r2 = ec.paired_bootstrap(lab, da, db, 1.0, 1.0, n_boot=200, seed=0)
    check("bootstrap: deterministic for a fixed seed", r == r2)


def e2e_tests():
    import synthetic_kad as syn
    from kadwrap.paths import P
    tmp = Path(tempfile.mkdtemp(prefix="kad_evalcal_synth_"))
    try:
        chex = syn.make_chexpert_val(tmp / "chex", n=20)
        nih = syn.make_nih_val(tmp / "nih", n=24)
        mimic = syn.make_mimic(tmp / "build", n_studies=10)
        logs = str(tmp / "logs")
        defs = {
            "nih_val5000": {"csv": str(nih), "label_start": 3, "queries": syn.NIH_QUERIES, "transform": "shorter_side",
                            "log_dir": logs},
            "chexpert_test": {"csv": str(chex), "label_cols": [13, 7, 11, 10, 15], "queries": ec.CHEX_Q,
                              "transform": "square", "log_dir": logs},
            "mimic_test": {"csv": str(mimic["file_a"]), "label_start": 1, "queries": syn.KAD_QUERIES,
                           "transform": "square", "log_dir": logs, "uncertain": True},
        }
        dj = tmp / "defs.json"
        dj.write_text(json.dumps(defs), encoding="utf-8")
        out = tmp / "runs"
        ck = str(Path(P["kad_224"]) / "best_valid.pt")

        def run(*args):
            r = subprocess.run([sys.executable, "-I", str(SCRIPT), *args, "--out", str(out), "--log-dir", logs],
                               capture_output=True, text=True, timeout=1800)
            return r.returncode, [l for l in r.stdout.splitlines() if l.strip()], r.stderr

        for name in ("A", "B"):
            code, lines, err = run("predict", "--name", name, "--checkpoint", ck, "--set-defs", str(dj),
                                   "--sets", "nih_val5000", "chexpert_test", "mimic_test", "--num-workers", "0")
            if code:
                print("\n".join(lines[-3:]))
            check(f"e2e predict {name}: exit 0, SUMMARY lines only, no image paths",
                  code == 0 and all(l.startswith("SUMMARY ") for l in lines) and not err.strip()
                  and not any(str(tmp / "build") in l or str(tmp / "chex") in l for l in lines))
        m = json.load(open(out / "A" / "metrics.json", encoding="utf-8"))
        check("e2e: metrics.json has every set, a temperature and the mean-p table",
              set(m["sets"]) == {"nih_val5000", "chexpert_test", "mimic_test"} and m["temperature"]["T"] > 0
              and "mean_p_by_label_value" in m["sets"]["mimic_test"])
        with np.load(out / "A" / "pred_chexpert_test.npz") as z:
            shape, dtype = z["d"].shape, z["labels"].dtype
        check("e2e: predictions saved (20 x 5 logit differences, labels int8)", shape == (20, 5) and dtype == np.int8)
        # # AUROC from the saved logit differences = AUROC of the kadwrap.zeroshot softmax probabilities
        from test_train_kad_synthetic import direct_zero_shot
        direct = direct_zero_shot(chex)
        check(f"e2e: CheXpert macro AUROC = direct zero-shot ({m['sets']['chexpert_test']['macro']['auroc']:.6f} vs "
              f"{direct:.6f})", abs(m["sets"]["chexpert_test"]["macro"]["auroc"] - direct) < 1e-6)
        code, lines, _ = run("predict", "--name", "A", "--checkpoint", ck, "--set-defs", str(dj))
        check("e2e: refuses to overwrite existing predictions", code == 1)
        code, lines, _ = run("metrics", "--name", "A")
        m2 = json.load(open(out / "A" / "metrics.json", encoding="utf-8"))
        check("e2e: metrics recomputed identically", code == 0 and m2["sets"] == m["sets"])
        code, lines, _ = run("compare", "--base", "A", "--arms", "B", "--sets", "chexpert_test", "--n-boot", "20")
        b = json.load(open(out / "bootstrap_A_vs_B.json", encoding="utf-8"))
        check("e2e: compare of identical models -> zero differences",
              code == 0 and all(v["mean"] == 0 for v in b["comparisons"]["B-A/chexpert_test"].values()))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    check("temporary folder deleted", not tmp.exists())


def main():
    unit_tests()
    if "--no-e2e" not in sys.argv:
        e2e_tests()
    print(f"ALL {N_OK} CHECKS PASSED")


if __name__ == "__main__":
    main()
