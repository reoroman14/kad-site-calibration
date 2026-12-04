# Tests for scripts/paper_assets_task29.py: synthetic data only (temporary folder, deleted afterwards).
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import paper_assets_task29 as p29  # noqa: E402


class TestPairs(unittest.TestCase):
    def test_against_brute_force(self):
        rng = np.random.default_rng(1)
        for t in range(60):
            n = int(rng.integers(5, 60))
            y = (rng.random(n) < 0.4).astype(float)
            a = np.round(rng.normal(size=n), int(rng.integers(0, 3)))          # # with ties
            if t % 3 == 0:
                b = a + 1e16 * 0 + np.round(rng.normal(size=n) * 0.3, 1)        # # unrelated order
            elif t % 3 == 1:
                b = np.floor(a * 2) / 2                                          # # monotone, creates ties
            else:
                b = 1 / (1 + np.exp(-a))                                         # # strictly monotone
            self.assertEqual(p29.pair_status_diff(y, a, b), p29.pair_status_diff_brute(y, a, b))

    def test_identical_and_monotone(self):
        y = np.array([1, 0, 1, 0, 0, 1.0])
        a = np.array([0.1, 0.2, 0.2, 0.5, 0.9, 0.9])
        self.assertEqual(p29.pair_status_diff(y, a, a + 3.0), 0)
        self.assertEqual(p29.pair_status_diff(y, a, -a), p29.pair_status_diff_brute(y, a, -a))
        # # a single created tie between one positive and one negative changes exactly one pair
        b = a.copy()
        b[0] = 0.2
        self.assertEqual(p29.pair_status_diff(y, a, b), 1)
        self.assertEqual(p29.pair_status_diff(np.ones(4), a[:4], a[:4]), 0)


class TestRules(unittest.TestCase):
    def test_gain_rule(self):
        self.assertEqual(p29.k80_cells(0.0099, [25, None]), ["n.d.", "n.d."])
        self.assertEqual(p29.k80_cells(-0.0008, [25, None]), ["n.d.", "n.d."])
        self.assertEqual(p29.k80_cells(None, [25]), ["n.d."])
        self.assertEqual(p29.k80_cells(0.01, [25, None]), ["25", "none"])
        self.assertFalse(p29.share_shown(0.003))
        self.assertTrue(p29.share_shown(0.05))

    def test_t1_cells(self):
        e = {"status": "stated", "value": 0.786, "ci": [0.770, 0.808]}
        self.assertEqual(p29.kad_paper_cell(e), ("0.786 [0.770, 0.808]", 0.786))
        self.assertEqual(p29.kad_paper_cell({"status": "not stated"}), ("not stated", None))
        self.assertEqual(p29.diff_cell(0.7826, 0.786, 0.789), ("-0.003 (a)", "a"))
        self.assertEqual(p29.diff_cell(0.7826, None, 0.789), ("-0.006 (b)", "b"))

    def test_text(self):
        self.assertFalse(p29.clean_text("gain <= 0"))
        self.assertFalse(p29.clean_text("a " + chr(0x2014) + " b"))
        self.assertTrue(p29.clean_text("oracle gain < 0.01"))
        self.assertEqual(p29.tex_lt("x < 0.01"), "x $<$ 0.01")

    def test_output_guard(self):
        with self.assertRaises(ValueError):
            p29.check_out(p29.pa.KR.parent / "paper_assets" / "task28" / "x.json")
        with self.assertRaises(ValueError):
            p29.check_out(p29.REPO / "x.json")
        p29.check_out(p29.OUT / "tables" / "T1.csv")


class TestCarzeroLabels(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="t29_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_openi(self):
        f = self.tmp / "custom.csv"
        f.write_text("labels_automatic,x\n\"atelectases;pleural thickening\",1\n,2\n\"calcified granuloma\",3\n",
                     encoding="utf-8")
        g = p29.cz_labels_openi(f)
        self.assertEqual(g.shape, (3, 18))
        self.assertEqual(g[0, 0], 1)          # # Atelectasis via the synonym
        self.assertEqual(g[0, 11], 1)         # # Pleural_Thickening via the synonym
        self.assertEqual(g[1].sum(), 0)       # # empty row: only No_Finding (dropped)
        self.assertEqual(g[2, 16], 1)         # # calcified granuloma
        self.assertEqual(g[2, 17], 1)         # # 'granuloma' substring, as in CARZero's code

    def test_padchest_order(self):
        data = {"a": ["normal"], "b": ["pneumonia", "atelectasis"], "c": ["cardiomegaly"]}
        f = self.tmp / "m.json"
        f.write_text(json.dumps(data), encoding="utf-8")
        lab = p29.cz_labels_padchest(f)
        # # classes sorted: atelectasis, cardiomegaly, (normal removed), pneumonia
        np.testing.assert_array_equal(lab, [[0, 0, 0], [1, 0, 1], [0, 1, 0]])

    def test_det10_nih_chexpert(self):
        f = self.tmp / "t.json"
        f.write_text(json.dumps([{"syms": ["Mass", "Effusion"]}, {"syms": []}]), encoding="utf-8")
        lab = p29.cz_labels_det10(f)
        np.testing.assert_array_equal(lab[0], [0, 0, 0, 1, 0, 0, 0, 1, 0, 0])
        self.assertEqual(lab[1].sum(), 0)
        f = self.tmp / "n.txt"
        f.write_text("x.png 1 0 0 0 0 0 0 0 0 0 0 0 0 1\n", encoding="utf-8")
        np.testing.assert_array_equal(p29.cz_labels_nih(f)[0], [1] + [0] * 12 + [1])
        f = self.tmp / "c.csv"
        f.write_text("Path,Atelectasis,Cardiomegaly,Consolidation,Edema,Pleural Effusion\nx,1,0,0,1,0\n",
                     encoding="utf-8")
        np.testing.assert_array_equal(p29.cz_labels_chexpert(f)[0], [1, 0, 0, 1, 0])


class TestBootstrap(unittest.TestCase):
    def test_matches_direct_loop(self):
        ec = p29.pa._imports()[2]
        rng = np.random.default_rng(3)
        n, K = 40, 4
        lab = (rng.random((n, K)) < 0.15).astype(float)
        lab[:2, 3] = 1.0
        p = rng.random((n, K))
        boot, point, skipped = p29.run_boot(lab, [p], list(range(K)), 30, 0, 1)
        r = np.random.default_rng(0)
        want, sk = [], 0
        for _ in range(30):
            idx = r.integers(0, n, n)
            v = []
            for c in range(K):
                y = lab[idx, c]
                if y.min() == y.max():
                    sk += 1
                    continue
                v.append(ec.auroc(y, p[idx, c]))
            want.append(np.mean(v))
        np.testing.assert_allclose(boot[:, 0], want, rtol=0, atol=1e-15)
        self.assertEqual(skipped, sk)
        self.assertAlmostEqual(point[0], np.mean([ec.auroc(lab[:, c], p[:, c]) for c in range(K)]), places=15)
        lo, hi = p29.ci_from_boot(boot[:, 0])
        self.assertLessEqual(lo, hi)


if __name__ == "__main__":
    unittest.main(verbosity=2)
