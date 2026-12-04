# Task 14 step 3: a FIXED patient-wise 5,000-image validation subset of the NIH ChestX-ray14 official train_val list
# (never the test list), in KAD's ChestX-ray14 CSV layout (scripts/build_nih_kad_csv.py):
#   column 0 absolute image path, columns 1-2 ignored (image name, original Finding Labels), columns 3-16 the
#   14 labels in KAD's query order.
# Selection: the train_val patients are shuffled with --seed; whole patients are added in that order and a patient
# is skipped if all of its images would overshoot --n, until exactly --n images are selected. So every selected
# patient contributes ALL of his/her train_val images, and no patient is in the official test list.
# Prints aggregate counts only. An existing --out is refused.
#
# Usage: python -I scripts/build_nih_val_subset.py [--out <nih_val5000>] [--n 5000] [--seed 42]
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from kadwrap.nih import KAD_CXR14_QUERIES, KAD_TO_NIH, split_labels  # noqa: E402
from kadwrap.paths import P, REPO_ROOT, is_inside  # noqa: E402


def read_list(p):
    with open(p, "r", encoding="utf-8") as fh:
        return [ln.strip() for ln in fh if ln.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-entry", default=os.path.join(P["nih_metadata"], "Data_Entry_2017_v2020.csv"))
    ap.add_argument("--train-val-list", default=os.path.join(P["nih_metadata"], "train_val_list.txt"))
    ap.add_argument("--test-list", default=os.path.join(P["nih_metadata"], "test_list.txt"))
    ap.add_argument("--images-dir", default=P["nih_images"])
    ap.add_argument("--out", default=P["nih_val5000"])
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    if is_inside(a.out, REPO_ROOT):
        print("REFUSED: --out is inside the repository")
        return 1
    if os.path.exists(a.out):
        print("REFUSED: --out already exists (never overwritten)")
        return 1

    de = pd.read_csv(a.data_entry).set_index("Image Index")
    tv, test = read_list(a.train_val_list), read_list(a.test_list)
    if set(tv) & set(test):
        print("ERROR: train_val and test lists overlap")
        return 2
    if any(n not in de.index for n in tv):
        print("ERROR: some train_val images have no Data_Entry row")
        return 2
    tv_df = de.loc[tv]
    test_patients = set(de.loc[test, "Patient ID"])
    per_patient = tv_df.groupby("Patient ID").size()
    # # defensive: a patient who also has test images is never a candidate
    excluded_test_patients = int(sum(p in test_patients for p in per_patient.index))
    patients = np.array(sorted(p for p in per_patient.index if p not in test_patients))
    np.random.default_rng(a.seed).shuffle(patients)
    chosen, total = [], 0
    for pid in patients:
        k = int(per_patient[pid])
        if total + k <= a.n:
            chosen.append(pid)
            total += k
            if total == a.n:
                break
    if total != a.n:
        print(f"ERROR: could only reach {total} images")
        return 2
    chosen_set = set(chosen)
    # # images in the official train_val order
    names = [n for n in tv if de.at[n, "Patient ID"] in chosen_set]
    sub = de.loc[names]
    images_dir = os.path.abspath(a.images_dir)
    out = pd.DataFrame({"image_path": [os.path.join(images_dir, n) for n in names], "image_index": names,
                        "finding_labels": sub["Finding Labels"].values})
    label_sets = sub["Finding Labels"].map(lambda s: set(split_labels(s))).values
    for q in KAD_CXR14_QUERIES:
        out[q] = [int(KAD_TO_NIH[q] in ls) for ls in label_sets]
    missing = int(sum(not os.path.isfile(p) for p in out["image_path"]))
    overlap_test_images = len(set(names) & set(test))
    overlap_test_patients = len(chosen_set & test_patients)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    out.to_csv(a.out, index=False)
    print(f"SUMMARY images {len(out)} patients {len(chosen_set)} (train_val patients {len(per_patient)}, "
          f"images per chosen patient: max {int(per_patient[chosen].max())}, median {float(per_patient[chosen].median())})")
    print(f"SUMMARY overlap with test list: images {overlap_test_images}, patients {overlap_test_patients}; "
          f"images missing on disk {missing}; seed {a.seed}; train_val patients excluded because they also have "
          f"test images {excluded_test_patients}")
    print(f"SUMMARY no-finding images {int((sub['Finding Labels'] == 'No Finding').sum())}")
    print("SUMMARY positives per class:")
    for q in KAD_CXR14_QUERIES:
        print(f"SUMMARY   {q:<17} {int(out[q].sum()):>5}")
    return 0 if missing == 0 and overlap_test_images == 0 and overlap_test_patients == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
