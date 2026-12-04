# Cross-check the NIH ChestX-ray14 images against the official metadata. Prints COUNTS ONLY
# (never image names, patient IDs or rows).
#
# Usage: python -I scripts/check_nih_metadata.py --metadata-dir <...\metadata> --images-dir <...\images>
import argparse
import collections
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402

from kadwrap.nih import NIH_FINDINGS, NO_FINDING, split_labels  # noqa: E402


def read_list(path):
    with open(path, "r", encoding="utf-8") as fh:
        lines = [ln.strip() for ln in fh]
    return [ln for ln in lines if ln]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata-dir", required=True)
    ap.add_argument("--images-dir", required=True)
    a = ap.parse_args()
    md = Path(a.metadata_dir)

    # # a) Data_Entry_2017_v2020.csv vs images on disk
    de = pd.read_csv(md / "Data_Entry_2017_v2020.csv")
    names = de["Image Index"].astype(str)
    entry_set = set(names)
    print("a) Data_Entry_2017_v2020.csv")
    print(f"   rows: {len(de)}   columns ({len(de.columns)}): {list(de.columns)}")
    print(f"   unique image names: {len(entry_set)}   duplicated rows by name: {len(de) - len(entry_set)}")
    print(f"   unique patients ('Patient ID'): {de['Patient ID'].nunique()}")
    prefix_pid = names.str.split("_").str[0].astype(int)
    print(f"   rows whose name prefix != Patient ID: {int((prefix_pid != de['Patient ID'].astype(int)).sum())}")
    on_disk = {e.name for e in os.scandir(a.images_dir) if e.is_file()}
    png_disk = {n for n in on_disk if n.lower().endswith(".png")}
    print(f"   files in images folder: {len(on_disk)} (png {len(png_disk)})")
    print(f"   rows whose image is missing on disk: {len(entry_set - on_disk)}")
    print(f"   PNGs on disk without a row: {len(png_disk - entry_set)}")
    labels = names.to_frame().assign(L=de["Finding Labels"].map(split_labels))
    all_labels = collections.Counter(l for ls in labels["L"] for l in ls)
    unknown = {k: v for k, v in all_labels.items() if k not in NIH_FINDINGS and k != NO_FINDING}
    print(f"   distinct labels: {len(all_labels)}; unknown labels: {len(unknown)}; "
          f"rows mixing 'No Finding' with a finding: {int(labels['L'].map(lambda ls: NO_FINDING in ls and len(ls) > 1).sum())}")
    print(f"   view positions: {dict(de['View Position'].value_counts())}")

    # # b) official split lists
    tv = read_list(md / "train_val_list.txt")
    te = read_list(md / "test_list.txt")
    tv_set, te_set = set(tv), set(te)
    print("b) official split")
    print(f"   train_val_list.txt lines: {len(tv)} (unique {len(tv_set)}; expected 86,524)")
    print(f"   test_list.txt lines: {len(te)} (unique {len(te_set)}; expected 25,596)")
    print(f"   overlap train_val & test: {len(tv_set & te_set)} (expected 0)")
    print(f"   union == Data_Entry image set: {(tv_set | te_set) == entry_set} "
          f"(in union not in Data_Entry: {len((tv_set | te_set) - entry_set)}; in Data_Entry not in union: {len(entry_set - (tv_set | te_set))})")
    pid = dict(zip(names, de["Patient ID"]))
    tv_p = {pid[n] for n in tv_set if n in pid}
    te_p = {pid[n] for n in te_set if n in pid}
    print(f"   patients: train_val {len(tv_p)}, test {len(te_p)}, in both: {len(tv_p & te_p)} (expected 0)")

    # # c) bounding boxes
    bb = pd.read_csv(md / "BBox_List_2017.csv")
    print("c) BBox_List_2017.csv")
    print(f"   rows: {len(bb)}   unique images: {bb['Image Index'].nunique()}   "
          f"images in test list: {len(set(bb['Image Index']) & te_set)}   finding types: {bb['Finding Label'].nunique()}")

    # # d) prevalence on the official test split
    test_rows = labels[labels["Image Index"].isin(te_set)]
    cnt = collections.Counter(l for ls in test_rows["L"] for l in ls)
    print(f"d) positives on the official test split ({len(test_rows)} images)")
    for c in NIH_FINDINGS + [NO_FINDING]:
        print(f"   {c:<20} {cnt.get(c, 0):>6}  ({100 * cnt.get(c, 0) / len(test_rows):.2f}%)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
