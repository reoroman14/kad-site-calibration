# Compare CheXpert label sources for the 5 KAD classes (Task 9 step 2). Prints AGGREGATES ONLY:
# counts, column names, file names/sizes of the public labels repository. Never prints a row, a patient /
# study folder name or an image path.
#
# Usage: python -I scripts/chexpert_label_sources.py [--chexpert-dir <chexlocalize_chexpert>]
#            [--labels-repo <chexpert_test_labels_repo>]   (defaults from configs/paths.yaml)
import argparse
import collections
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402

from kadwrap.paths import P  # noqa: E402

KAD_CLASSES = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]
STUDY_KEY = re.compile(r"(patient\d+)[/\\](study\d+)")


def study_key(s):
    m = STUDY_KEY.search(str(s))
    return f"{m.group(1)}/{m.group(2)}" if m else None


def value_counts(df, name):
    print(f"   {name}: {len(df)} rows")
    for c in KAD_CLASSES:
        v = df[c]
        n1 = int((v == 1).sum())
        n0 = int((v == 0).sum())
        other = collections.Counter(str(x) for x in v[(v != 1) & (v != 0)])
        print(f"     {c:<17} 1: {n1:>4}   0: {n0:>4}   other: {dict(other) if other else 0}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chexpert-dir", default=P["chexlocalize_chexpert"])
    ap.add_argument("--labels-repo", default=P["chexpert_test_labels_repo"])
    a = ap.parse_args()
    cdir = Path(a.chexpert_dir)

    # # a) CheXlocalize label files
    test = pd.read_csv(cdir / "test_labels.csv")
    val = pd.read_csv(cdir / "val_labels.csv")
    print("a) CheXlocalize label files (value counts for KAD's 5 classes)")
    value_counts(test, "test_labels.csv")
    value_counts(val, "val_labels.csv")
    for name, df in (("test", test), ("val", val)):
        p = df["Path"].astype(str)
        prefixes = collections.Counter(x.replace("\\", "/").split("/")[0] for x in p)
        prefix_ok = {k: v for k, v in prefixes.items() if not re.match(r"patient\d+", k)}
        exists = sum(os.path.isfile(cdir / x) or os.path.isfile(cdir.parent / x) for x in p)
        views = collections.Counter("frontal" if "frontal" in x.lower() else "lateral" if "lateral" in x.lower() else "other"
                                    for x in p)
        print(f"   {name}: first path component {dict(prefix_ok) if prefix_ok else '(patient folder)'}; "
              f"images found on disk {exists}/{len(p)}; views {dict(views)}; studies {p.map(study_key).nunique()}")
    if "Frontal/Lateral" in val.columns:
        print(f"   val Frontal/Lateral column: {dict(val['Frontal/Lateral'].value_counts())}")

    # # b) official labels repository
    repo = Path(a.labels_repo)
    print("b) official test-set labels repository files (name: bytes)")
    for dirpath, dirs, files in os.walk(repo):
        dirs[:] = sorted(d for d in dirs if d != ".git")
        for f in sorted(files):
            p = Path(dirpath, f)
            print(f"     {p.relative_to(repo).as_posix()}: {p.stat().st_size:,}")
    gt = pd.read_csv(repo / "groundtruth.csv")
    key_col = gt.columns[0]
    per_image = gt[key_col].astype(str).str.contains(r"view\d", regex=True).mean()
    gt["_study"] = gt[key_col].map(study_key)
    print(f"   groundtruth.csv: {len(gt)} rows, columns {list(gt.columns[:-1])}")
    print(f"   key column '{key_col}': rows that name an image (view<n>): {per_image * 100:.0f}% -> "
          f"{'per image' if per_image > 0.5 else 'per study'}; unique studies {gt['_study'].nunique()}")
    print(f"   groundtruth values for KAD classes: " +
          "; ".join(f"{c}: {dict(collections.Counter(gt[c].tolist()))}" for c in KAD_CLASSES))

    # # agreement test_labels.csv (per image) vs groundtruth.csv (per study)
    test["_study"] = test["Path"].map(study_key)
    gt_by_study = gt.set_index("_study")
    in_gt = test["_study"].isin(gt_by_study.index)
    print(f"   test_labels images whose study is in groundtruth.csv: {int(in_gt.sum())}/{len(test)}; "
          f"groundtruth studies with at least one test image: {gt_by_study.index.isin(test['_study']).sum()}/{len(gt)}")
    match = differ = 0
    per_class = {}
    for c in KAD_CLASSES:
        a_ = test.loc[in_gt, c].astype(float).values
        b_ = gt_by_study.loc[test.loc[in_gt, "_study"], c].astype(float).values
        m = int((a_ == b_).sum())
        per_class[c] = (m, len(a_) - m)
        match += m
        differ += len(a_) - m
    print(f"   cell agreement (image rows mapped to their study), KAD classes: matching {match}, differing {differ}")
    print("   per class (matching, differing): " + "; ".join(f"{c}: {v}" for c, v in per_class.items()))
    # # are test_labels constant within each study?
    incons = sum(int(test.groupby("_study")[c].nunique().gt(1).sum()) for c in KAD_CLASSES)
    print(f"   test_labels.csv: (study, class) pairs whose images disagree: {incons}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
