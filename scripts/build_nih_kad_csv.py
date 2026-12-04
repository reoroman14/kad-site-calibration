# Build the official ChestX-ray14 test split in the CSV layout KAD's test code expects
# (external/KAD/A3_CLIP/dataset/test_dataset.py:28-53, test_chestxray14.py:105):
#   column 0      absolute image path (opened directly with PIL)
#   columns 1-2   ignored by KAD (we store the image name and the original "Finding Labels")
#   columns 3-16  the 14 labels (0/1) in KAD's query order: atelectasis, cardiomegaly, pleural effusion,
#                 infiltration, lung mass, lung nodule, pneumonia, pneumothorax, consolidation, edema,
#                 emphysema, fibrosis, pleural thicken, hernia
# The CSV is written OUTSIDE the repository. Prints counts only.
#
# Usage: python -I scripts/build_nih_kad_csv.py --out <nih_derived>\kad_test_official_v2.csv
#            [--data-entry <nih_metadata>\Data_Entry_2017_v2020.csv] [--split-list <nih_metadata>\test_list.txt]
#            [--images-dir <nih_images>]          (defaults from configs/paths.yaml; an existing --out is refused)
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402

from kadwrap.nih import KAD_CXR14_QUERIES, KAD_TO_NIH, split_labels  # noqa: E402
from kadwrap.paths import P, REPO_ROOT, is_inside  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-entry", default=os.path.join(P["nih_metadata"], "Data_Entry_2017_v2020.csv"))
    ap.add_argument("--split-list", default=os.path.join(P["nih_metadata"], "test_list.txt"))
    ap.add_argument("--images-dir", default=P["nih_images"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if is_inside(a.out, REPO_ROOT):
        print("REFUSED: --out is inside the repository")
        return 1
    if os.path.exists(a.out):
        print("REFUSED: --out already exists (never overwritten; use a new name, e.g. a _v2 suffix)")
        return 1

    de = pd.read_csv(a.data_entry)
    with open(a.split_list, "r", encoding="utf-8") as fh:
        split = [ln.strip() for ln in fh if ln.strip()]
    de = de.set_index("Image Index")
    missing_rows = [n for n in split if n not in de.index]
    if missing_rows:
        print(f"ERROR: {len(missing_rows)} split images have no Data_Entry row")
        return 2
    sub = de.loc[split]
    images_dir = os.path.abspath(a.images_dir)
    out = pd.DataFrame({
        "image_path": [os.path.join(images_dir, n) for n in split],
        "image_index": split,
        "finding_labels": sub["Finding Labels"].values,
    })
    label_sets = sub["Finding Labels"].map(lambda s: set(split_labels(s))).values
    for q in KAD_CXR14_QUERIES:
        out[q] = [int(KAD_TO_NIH[q] in ls) for ls in label_sets]
    missing_files = int(sum(not os.path.isfile(p) for p in out["image_path"]))

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    out.to_csv(a.out, index=False)
    print(f"rows: {len(out)}   columns: {len(out.columns)} (path, 2 ignored, 14 labels)   images missing on disk: {missing_files}")
    print("positives per class (KAD query -> NIH label):")
    for q in KAD_CXR14_QUERIES:
        print(f"   {q:<17} -> {KAD_TO_NIH[q]:<20} {int(out[q].sum()):>6}")
    return 0 if missing_files == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
