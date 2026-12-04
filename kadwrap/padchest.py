# PadChest helpers (PadChest Dataset Research Use Agreement: aggregates only on the console / in the repo).
#
# - parse_unzip_listing: parse the output of `unzip -l <n>.zip` (member names stay in memory only)
# - read_labels_csv: loads ONLY the needed columns of the labels CSV; the free-text report column is
#   never loaded
# - parse_labels: the "Labels" column is a Python-list-like string, e.g. "['normal']"
# - kad_padchest_queries: KAD's 193 PadChest query texts, read at run time from
#   external/KAD/A3_CLIP/test_padchest.py (line 106) so the list is not copied into our repo
import ast
import re
from pathlib import Path

from .paths import KAD_A3_DIR

LISTING_LINE = re.compile(r"^\s*(\d+)\s+(\d{2}-\d{2}-\d{4})\s+(\d{2}:\d{2})\s+(.+?)\s*$")
FOOTER_LINE = re.compile(r"^\s*(\d+)\s+(\d+)\s+files?\s*$")

# # columns we may load; the report text column ("Report") is deliberately excluded
SAFE_COLUMNS = ["ImageID", "ImageDir", "StudyID", "PatientID", "Projection", "MethodProjection",
                "ViewPosition_DICOM", "MethodLabel", "Labels"]


def parse_unzip_listing(path):
    # # returns (entries [(name, size)], footer_bytes or None, footer_count or None)
    entries, footer_bytes, footer_count = [], None, None
    in_body = False
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("---------"):
                in_body = not in_body
                continue
            if in_body:
                m = LISTING_LINE.match(line)
                if m:
                    entries.append((m.group(4), int(m.group(1))))
            else:
                f = FOOTER_LINE.match(line)
                if f:
                    footer_bytes, footer_count = int(f.group(1)), int(f.group(2))
    return entries, footer_bytes, footer_count


def zip_listing_files(metadata_dir):
    # # {zip_number: listing_path} for files named "<n>.zip.unzip-l.txt"
    out = {}
    for p in Path(metadata_dir).glob("*.zip.unzip-l.txt"):
        n = p.name.split(".")[0]
        if n.isdigit():
            out[int(n)] = p
    return dict(sorted(out.items()))


def read_labels_csv(path, columns=None):
    import pandas as pd
    header = pd.read_csv(path, nrows=0).columns.tolist()
    use = [c for c in (columns or SAFE_COLUMNS) if c in header]
    df = pd.read_csv(path, usecols=use, dtype=str, keep_default_na=False, low_memory=False)
    return df, header


def parse_labels(s):
    # # "['a', ' b']" -> ["a", "b"]; returns None if the cell is not a list
    s = (s or "").strip()
    if not s or s.lower() in ("nan", "none"):
        return []
    try:
        val = ast.literal_eval(s)
    except (ValueError, SyntaxError):
        return None
    if not isinstance(val, (list, tuple)):
        return None
    return [str(x).strip() for x in val if str(x).strip()]


def kad_padchest_queries():
    # # the text_list inside test() of KAD's test_padchest.py
    src = (KAD_A3_DIR / "test_padchest.py").read_text(encoding="utf-8").splitlines()
    for line in src:
        if line.strip().startswith("text_list = ["):
            return ast.literal_eval(line.split("=", 1)[1].strip())
    raise ValueError("text_list not found in test_padchest.py")
