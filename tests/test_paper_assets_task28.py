# Tests for scripts/paper_assets_task28.py: synthetic data only (temporary folder, deleted afterwards).
import csv
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import paper_assets_task28 as pa  # noqa: E402


class TestFormat(unittest.TestCase):
    def test_numbers(self):
        self.assertEqual(pa.f3(0.78261), "0.783")
        self.assertEqual(pa.f3(None), "n/a")
        self.assertEqual(pa.fs(0.0016), "+0.002")
        self.assertEqual(pa.fs(-0.00066, 4), "-0.0007")
        self.assertEqual(pa.fci(0.1, 0.2), "[0.100, 0.200]")
        self.assertEqual(pa.fci(-0.0011, 0.0003, 4, True), "[-0.0011, +0.0003]")
        self.assertEqual(pa.fci(None, 0.2), "n/a")
        self.assertEqual(pa.frange({"mean": 0.031, "p2.5": 0.021, "p97.5": 0.043}), "0.031 [0.021, 0.043]")
        self.assertEqual(pa.frange(0.05), "0.050")

    def test_latex(self):
        self.assertEqual(pa.tex_escape("A_b & 95%"), "A\\_b \\& 95\\%")
        self.assertEqual(pa.tex_cell("-0.001 [-0.002, +0.000]"), "$-$0.001 [$-$0.002, $+$0.000]")
        self.assertEqual(pa.tex_cell("ChestX-Det10"), "ChestX-Det10")        # # inner hyphen kept
        t = pa.to_latex(["Site", "Model", "x"], [["NIH", "A", "0.100"]], "Cap", "tab:x")
        self.assertIn("\\toprule", t)
        self.assertIn("\\bottomrule", t)
        self.assertNotIn(pa.EM_DASH, t)
        t = pa.to_latex(["a", "b", "c"], [["1", "2", "3"]], "Cap", "tab:y", long=True)
        self.assertIn("longtable", t)


class TestLogic(unittest.TestCase):
    def test_smallest_k(self):
        self.assertEqual(pa.smallest_k({10: 0.5, 25: 0.81, 50: 0.9}, (10, 25, 50)), 25)
        self.assertIsNone(pa.smallest_k({10: 0.5, 25: None, 50: 0.79}, (10, 25, 50)))
        self.assertEqual(pa.smallest_k({10: 0.8}, (10,)), 10)

    def test_gain_share(self):
        self.assertAlmostEqual(pa.gain_share(0.10, 0.02, 0.04), 0.75)
        self.assertIsNone(pa.gain_share(0.02, 0.03, 0.01))

    def test_values_equal(self):
        self.assertTrue(pa.values_equal(0.1, 0.1 + 1e-12))
        self.assertFalse(pa.values_equal(0.1, 0.1 + 1e-6))
        self.assertTrue(pa.values_equal(None, None))
        self.assertFalse(pa.values_equal(None, 0.0))
        self.assertTrue(pa.values_equal(25, 25))
        self.assertEqual(pa.parse_value("None"), None)
        self.assertEqual(pa.parse_value("25"), 25)
        self.assertEqual(pa.parse_value(repr(0.1 + 0.2)), 0.1 + 0.2)

    def test_reliability_bins(self):
        rng = np.random.default_rng(0)
        p1, p2 = rng.random(500), rng.random(300)
        y1, y2 = (rng.random(500) < p1).astype(float), (rng.random(300) < p2).astype(float)
        b = pa.reliability_bins([y1, y2], [p1, p2], 15)
        self.assertEqual(sum(b["count"]), 800)
        p, y = np.concatenate([p1, p2]), np.concatenate([y1, y2])
        i = np.minimum((p * 15).astype(int), 14)
        for k in range(15):
            if b["count"][k]:
                self.assertAlmostEqual(b["mean_conf"][k], p[i == k].mean())
                self.assertAlmostEqual(b["obs_freq"][k], y[i == k].mean())
        # # ECE from the pooled bins equals eval_calibration's formula on the pooled entries
        ece = sum(c * abs(o - m) for c, o, m in zip(b["count"], b["obs_freq"], b["mean_conf"]) if c) / 800
        sp = np.bincount(i, weights=p, minlength=15)
        sy = np.bincount(i, weights=y, minlength=15)
        self.assertAlmostEqual(ece, np.abs(sy - sp).sum() / 800)
        # # p = 1.0 falls in the last bin
        b = pa.reliability_bins([np.array([1.0])], [np.array([1.0])], 15)
        self.assertEqual(b["count"][14], 1)


class TestProvenance(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="t28test_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_registry_and_check(self):
        src = self.tmp / "a.json"
        src.write_text(json.dumps({"m": {"C-A ensemble/all": {"auroc": {"point": 0.0016, "ci95": [0.001, 0.002]}},
                                         "V7@25": {"all": {"ece": {"mean": 0.03, "p2.5": 0.02, "p97.5": 0.04}}},
                                         "V0": {"all": {"ece": 0.06}}, "k": None}}), encoding="utf-8")
        R = pa.Reg({"a": src, "missing": self.tmp / "nope.json"})
        self.assertEqual(R.v("T", "c1", "a", "m", "C-A ensemble/all", "auroc", "point"), 0.0016)
        self.assertEqual(R.v("T", "c2", "a", "m", "C-A ensemble/all", "auroc", "ci95", 1), 0.002)
        self.assertEqual(R.auto("T", "c3", "a", "m", "V7@25", "all", "ece")["p97.5"], 0.04)
        self.assertEqual(R.auto("T", "c4", "a", "m", "V0", "all", "ece"), 0.06)
        self.assertIsNone(R.auto("T", "c5", "a", "m", "V9@25", "all", "ece"))
        self.assertIsNone(R.v("T", "c6", "a", "m", "k"))
        self.assertIsNone(R.v("T", "c7", "missing", "x"))
        self.assertIn("missing", R.missing)
        R.lit("T", "paper", 0.811)
        with self.assertRaises(TypeError):
            R.v("T", "bad", "a", "m", "V0")
        # # write without the output-folder guard (temporary folder)
        f = self.tmp / "prov.csv"
        with open(f, "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["asset", "cell", "value", "source_file", "json_key_path"])
            for a, c, v, s, k in R.rows:
                w.writerow([a, c, repr(v) if isinstance(v, float) else str(v), s, k])
        checked, lit, bad = pa.check_provenance(f)
        self.assertEqual((checked, lit, bad), (7, 1, []))
        # # a changed source value is detected
        d = json.loads(src.read_text(encoding="utf-8"))
        d["m"]["V0"]["all"]["ece"] = 0.0600001
        src.write_text(json.dumps(d), encoding="utf-8")
        checked, lit, bad = pa.check_provenance(f)
        self.assertEqual(bad, [("T", "c4")])

    def test_output_guard(self):
        with self.assertRaises(ValueError):
            pa.check_out(self.tmp / "x.json")


if __name__ == "__main__":
    unittest.main()
