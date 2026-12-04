# Build CheXpert test / validation CSVs in the layout KAD's CheXpert dataset classes read
# (external/KAD/A3_CLIP/dataset/test_dataset.py:56-81 and dataset/dataset.py:155-179): the official CheXpert
# valid.csv layout with 19 columns
#   0 Path | 1 Sex | 2 Age | 3 Frontal/Lateral | 4 AP/PA | 5..18 the 14 observations
# KAD takes labels from columns [13, 7, 11, 10, 15] = Atelectasis, Cardiomegaly, Consolidation, Edema,
# Pleural Effusion. Column 0 holds ABSOLUTE image paths here (os.path.join(prefix, absolute) keeps the
# absolute path). All images are kept (KAD does not filter frontal/lateral). Written OUTSIDE the repo.
# Prints counts only.
#
# Usage: python -I scripts/build_chexpert_kad_csv.py [--chexpert-dir <chexlocalize_chexpert>]
#            [--out-dir <chexpert_derived>] [--suffix _v2]   (defaults from configs/paths.yaml)
# Writes kad_test_chexpert<suffix>.csv and kad_val_chexpert<suffix>.csv; existing outputs are refused.
import argparse
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402

from kadwrap.paths import P, REPO_ROOT, is_inside  # noqa: E402

OBS = ["No Finding", "Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity", "Lung Lesion", "Edema",
       "Consolidation", "Pneumonia", "Atelectasis", "Pneumothorax", "Pleural Effusion", "Pleural Other",
       "Fracture", "Support Devices"]
LAYOUT = ["Path", "Sex", "Age", "Frontal/Lateral", "AP/PA"] + OBS
KAD_COLS = [13, 7, 11, 10, 15]
KAD_NAMES = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]


def local_path(chexpert_dir, p, split):
    # # test: "test/patientX/studyY/viewZ.jpg"; val: "CheXpert-v1.0/valid/patientX/..." -> "val/patientX/..."
    p = p.replace("\\", "/")
    m = re.search(r"(patient\d+/study\d+/[^/]+)$", p)
    rel = f"{split}/{m.group(1)}" if m else p
    return os.path.join(chexpert_dir, *rel.split("/"))


def build(chexpert_dir, src_csv, split, out_csv):
    src = pd.read_csv(src_csv)
    out = pd.DataFrame(index=src.index, columns=LAYOUT)
    out["Path"] = [local_path(chexpert_dir, p, split) for p in src["Path"].astype(str)]
    for c in ["Sex", "Age", "Frontal/Lateral", "AP/PA"]:
        out[c] = src[c] if c in src.columns else ""
    if "Frontal/Lateral" not in src.columns:
        out["Frontal/Lateral"] = ["Lateral" if "lateral" in p.lower() else "Frontal" for p in src["Path"].astype(str)]
    for c in OBS:
        out[c] = src[c].astype(int)
    assert [LAYOUT[i] for i in KAD_COLS] == KAD_NAMES, "column layout does not match KAD's indices"
    missing = sum(not os.path.isfile(p) for p in out["Path"])
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    out.to_csv(out_csv, index=False)
    views = out["Frontal/Lateral"].value_counts().to_dict()
    pos = {n: int(out.iloc[:, i].sum()) for n, i in zip(KAD_NAMES, KAD_COLS)}
    print(f"{split}: rows {len(out)}, columns {len(out.columns)}, images missing on disk {missing}, "
          f"views {views} (no images excluded; KAD uses frontal and lateral)")
    print(f"   positives (KAD order): {pos}")
    return missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chexpert-dir", default=P["chexlocalize_chexpert"])
    ap.add_argument("--out-dir", default=P["chexpert_derived"])
    ap.add_argument("--suffix", default="", help="# appended to the output names, e.g. _v2")
    a = ap.parse_args()
    if is_inside(a.out_dir, REPO_ROOT):
        print("REFUSED: --out-dir is inside the repository")
        return 1
    outs = {s: os.path.join(a.out_dir, f"kad_{s}_chexpert{a.suffix}.csv") for s in ("test", "val")}
    if any(os.path.exists(p) for p in outs.values()):
        print("REFUSED: an output CSV already exists (never overwritten; use another --suffix)")
        return 1
    c = Path(a.chexpert_dir)
    m = build(str(c), c / "test_labels.csv", "test", outs["test"])
    m += build(str(c), c / "val_labels.csv", "val", outs["val"])
    return 0 if m == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
