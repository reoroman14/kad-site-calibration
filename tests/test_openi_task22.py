# Synthetic tests for scripts/openi_task22.py (no real data; temporary folder deleted afterwards).
# Usage: python -I tests/test_openi_task22.py
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "scripts"))
import numpy as np  # noqa: E402

import openi_task22 as ot  # noqa: E402
import site_calibration_task21 as sc  # noqa: E402

FAILS = []
N = [0]


def check(name, cond):
    N[0] += 1
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        FAILS.append(name)


def pandas_reference(strings):
    # # CARZero's code, verbatim logic (inference.py tripple_openi_rusult_merge)
    import pandas as pd
    csv = pd.DataFrame({"labels_automatic": strings}).replace(np.nan, "-1")
    gt = []
    for pathology in ot.CLASSES:
        mask = csv["labels_automatic"].str.contains(pathology.lower())
        for syn in ot.SYNONYMS.get(pathology, []):
            mask |= csv["labels_automatic"].str.contains(syn.lower())
        gt.append(mask.values)
    return np.asarray(gt).T.astype(int)


XML = """<?xml version="1.0" encoding="utf-8"?>
<eCitation><uId id="{uid}"/><MeSH>{mesh}</MeSH>{imgs}</eCitation>"""


def main():
    tmp = Path(tempfile.mkdtemp(prefix="t22_"))
    try:
        # # label rules and CARZero quirks
        idx = {c: i for i, c in enumerate(ot.CLASSES)}
        v = ot.label_vector("granulomatous disease|pericardial effusion")
        check("granulomatous disease -> Granuloma (substring quirk)", v[idx["Granuloma"]] == 1)
        check("pericardial effusion -> Effusion (substring quirk)", v[idx["Effusion"]] == 1)
        check("calcified granuloma -> both granuloma classes",
              ot.label_vector("calcified granuloma")[idx["Calcified Granuloma"]] == 1
              and ot.label_vector("calcified granuloma")[idx["Granuloma"]] == 1)
        check("infiltrates -> Infiltration via synonym", ot.label_vector("infiltrates")[idx["Infiltration"]] == 1)
        check("pleural thickening -> Pleural_Thickening via synonym",
              ot.label_vector("pleural thickening")[idx["Pleural_Thickening"]] == 1)
        check("atelectases -> Atelectasis via synonym", ot.label_vector("pulmonary atelectases")[idx["Atelectasis"]] == 1)
        check("empty / NaN -> no class", sum(ot.label_vector("")) == 0 and sum(ot.label_vector(float("nan"))) == 0)
        rng = np.random.default_rng(1)
        vocab = ["opacity", "granulomatous disease", "mass lesion", "pleural thickening", "infiltrates", "cardiomegaly",
                 "subcutaneous emphysema", "cystic fibrosis", "hernia, hiatal", "fractures, bone", "pneumonia",
                 "pulmonary edema", "lung, hypoinflation", "nodule", "pneumothorax", "atelectases", "normal"]
        strings = ["|".join(sorted(set(rng.choice(vocab, rng.integers(1, 4))))) for _ in range(300)] + [np.nan, ""]
        mine = np.array([ot.label_vector(s) for s in strings])
        ref = pandas_reference(strings)
        ref[-1] = 0     # # "" stays "" in pandas and matches nothing either
        check("label_vector equals CARZero pandas logic on 302 random strings", np.array_equal(mine, ref))

        # # XML parsing (TorchXRayVision rules: lower, unique, sorted, "|"-joined; one entry per parentImage)
        p = tmp / "r1.xml"
        p.write_text(XML.format(uid="CXR9", mesh="<major>Opacity/lung</major><automatic>Opacity</automatic>"
                                "<automatic>Cardiomegaly</automatic><automatic>opacity</automatic>",
                                imgs='<parentImage id="CXR9_1_IM-1"/><parentImage id="CXR9_1_IM-2"/>'),
                     encoding="utf-8")
        uid, ims, major, auto = ot.parse_report(p)
        check("parse_report uid / images", uid == "CXR9" and ims == ["CXR9_1_IM-1", "CXR9_1_IM-2"])
        check("parse_report automatic: lower, unique, sorted", auto == "cardiomegaly|opacity" and major == "opacity/lung")
        p2 = tmp / "r2.xml"
        p2.write_text(XML.format(uid="CXR10", mesh="<major>normal</major>", imgs=""), encoding="utf-8")
        check("parse_report: no automatic, no image", ot.parse_report(p2)[1:] == ([], "normal", ""))

        # # report-wise split: all images of a report in one part, ~20 % of reports
        uids = [f"CXR{i // 2}" for i in range(2000)]
        cal = sc.patient_split(uids, ot.CAL_SHARE, ot.SPLIT_SEED)
        by = {}
        for u, c in zip(uids, cal):
            by.setdefault(u, set()).add(bool(c))
        check("split: every report in one part", all(len(s) == 1 for s in by.values()))
        check("split: 20 % of reports", sum(next(iter(s)) for s in by.values()) == 200)

        # # m chosen from the Task 21 sites only (Open-I never read)
        class Spy(dict):
            def __getitem__(self, k):
                if k == ot.SITE:
                    raise AssertionError("target read")
                return dict.__getitem__(self, k)
        crit = Spy({s: list(np.random.default_rng(i).random(len(sc.M_GRID))) for i, s in enumerate(sc.SITES)})
        m, scores = sc.select_m(crit, ot.SITE)
        allmean = np.mean([dict.__getitem__(crit, s) for s in sc.SITES], axis=0)
        check("m selection for Open-I = argmin of the mean over all 4 Task 21 sites",
              m == sc.M_GRID[int(np.argmin(allmean))] and np.allclose(scores, allmean))

        # # write guards
        for bad in (ot.REPO_ROOT / "x.json", Path(ot.P["openi"]) / "NLMCXR_png" / "x.npz", Path(ot.P["kad_runs"]) / "x"):
            try:
                ot.check_out(bad)
                ok = False
            except ValueError:
                ok = True
            check(f"check_out refuses {bad.parent.name}", ok)
        ot.check_out(ot.out_root() / "a" / "b.npz")
        ot.check_out(ot.derived_dir() / "c.csv")
        check("check_out allows task22_eval and derived", True)
        check("Task 21 module guard redirected to task22_eval", sc.out_root() == ot.out_root())

        # # report-clustered bootstrap: identical probs for A and C -> zero difference; equals point on n_boot = 0 case
        lab = (rng.random((200, 3)) < 0.3).astype(float)
        pr = [rng.random((200, 3)) for _ in sc.BOOT_MODELS]
        pr = [pr[i % 3] for i in range(len(sc.BOOT_MODELS))]  # # A s_i == C s_i (index i and i + 3), ens equal
        pr[6], pr[7] = pr[0], pr[0]
        r = ot.report_cluster_auroc_diff(lab, pr, [f"u{i // 2}" for i in range(200)], 20, 0)
        check("clustered bootstrap: equal models -> zero difference",
              all(abs(v["mean"]) < 1e-15 and v["ci95"] == [0.0, 0.0] for v in r.values()))
        pr2 = list(pr)
        pr2[3] = pr[0] + 0.0  # # C s0 = A s0 exactly
        pr2[4] = np.where(lab == 1, 0.99, 0.01)  # # C s1 perfect
        r2 = ot.report_cluster_auroc_diff(lab, pr2, [f"u{i // 2}" for i in range(200)], 20, 0)
        check("clustered bootstrap: perfect C s1 -> positive difference", r2["s1"]["ci95"][0] > 0)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    check("temporary folder removed", not tmp.exists())
    print(f"{'ALL ' + str(N[0]) + ' CHECKS PASSED' if not FAILS else str(len(FAILS)) + ' FAILED'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
