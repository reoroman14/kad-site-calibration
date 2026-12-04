# Tests for scripts/paper_assets_task30.py: synthetic values only (no data file is read).
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import paper_assets_task30 as p30  # noqa: E402


class TestKadPaper(unittest.TestCase):
    def test_cells(self):
        self.assertEqual(p30.kad_paper_cell(p30.KAD_PAPER["nih"]), ("0.786 [0.770, 0.808]", 0.786))
        self.assertEqual(p30.kad_paper_cell(p30.KAD_PAPER["chexpert"]), ("0.906", 0.906))
        for s, txt in (("padchest", "not stated"), ("det10", "not stated in the text"), ("openi", "not evaluated")):
            self.assertEqual(p30.kad_paper_cell(p30.KAD_PAPER[s]), (txt, None))
        for e in p30.KAD_PAPER.values():
            self.assertTrue(e.get("location"))
            self.assertTrue(p30.clean_text(e["location"]))
        self.assertTrue(p30.clean_text(p30.ARXIV_NOTE))

    def test_differences(self):
        # # synthetic AUROCs with the rounding of the real cells
        self.assertEqual(p30.diff_cell(0.78261, 0.786, 0.789), ("-0.003 (a)", "a"))
        self.assertEqual(p30.diff_cell(0.89697, 0.906, 0.905), ("-0.009 (a)", "a"))
        self.assertEqual(p30.diff_cell(0.7498, None, 0.750), ("0.000 (b)", "b"))

    def test_within(self):
        self.assertTrue(p30.within(0.7826, [0.770, 0.808]))
        self.assertTrue(p30.within(0.770, [0.770, 0.808]))
        self.assertFalse(p30.within(0.81, [0.770, 0.808]))
        self.assertFalse(p30.within(0.8, None))

    def test_output_guard(self):
        runs = p30.pa.KR.parent
        for old in ("task28", "task29"):
            with self.assertRaises(ValueError):
                p30.check_out(runs / "paper_assets" / old / "x.json")
        with self.assertRaises(ValueError):
            p30.check_out(p30.REPO / "x.json")
        p30.check_out(p30.OUT / "tables" / "T1.csv")
        self.assertEqual(p30.OUT.name, "task30")


if __name__ == "__main__":
    unittest.main(verbosity=2)
