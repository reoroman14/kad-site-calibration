# PadChest metadata inventory (Task 8 step 1). Prints AGGREGATES ONLY: counts, bytes, column names,
# category counts of MethodLabel / Projection, zip numbers. Never prints a row, an ID, a file name or
# any report text (the report column is never even loaded).
#
# Usage: python -I scripts/padchest_metadata_inventory.py [--metadata-dir <padchest_metadata>]   (default: configs/paths.yaml)
import argparse
import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kadwrap.padchest import parse_unzip_listing, read_labels_csv, zip_listing_files  # noqa: E402
from kadwrap.paths import P  # noqa: E402

LABELS_CSV = "PADCHEST_chest_x_ray_images_labels_160K_01.02.19.csv.gz"
VERIFY_XLSX = "Verify_Zips_ImageCounts.csv.xlsx"


def read_verify_xlsx(path):
    # # returns (header, {zip_number: image_count}) from the first sheet
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb.worksheets[0]
    rows = [r for r in ws.iter_rows(values_only=True) if any(v is not None for v in r)]
    header = [str(v) for v in rows[0]]
    counts = {}
    for r in rows[1:]:
        vals = [v for v in r if v is not None]
        nums = []
        for v in vals:
            s = str(v).strip().replace(".zip", "")
            if s.replace(".", "", 1).isdigit():
                nums.append(int(float(s)))
        if len(nums) >= 2:
            counts[nums[0]] = nums[1]
    return header, counts, len(rows) - 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata-dir", default=P["padchest_metadata"])
    a = ap.parse_args()
    md = Path(a.metadata_dir)

    # # a) listings
    listings = zip_listing_files(md)
    print(f"a) listings found: {len(listings)}  zip numbers: {list(listings)}")
    per_zip = {}
    name_to_zip = collections.defaultdict(list)
    footer_mismatch = 0
    non_png = 0
    depth = collections.Counter()
    for n, p in listings.items():
        entries, fbytes, fcount = parse_unzip_listing(p)
        imgs = [(nm, sz) for nm, sz in entries if nm.lower().endswith(".png")]
        non_png += len(entries) - len(imgs)
        per_zip[n] = (len(imgs), sum(sz for _, sz in imgs), len(entries))
        if fcount is not None and (fcount != len(entries) or fbytes != sum(sz for _, sz in entries)):
            footer_mismatch += 1
        for nm, _ in imgs:
            name_to_zip[nm.rsplit("/", 1)[-1]].append(n)
            depth[nm.count("/")] += 1
    tot_imgs = sum(v[0] for v in per_zip.values())
    tot_bytes = sum(v[1] for v in per_zip.values())
    print(f"   per zip (zip: images, uncompressed bytes):")
    for n, (ci, cb, _) in per_zip.items():
        print(f"     {n:>2}: {ci:>6} images {cb:>16,} B ({cb / 1e9:6.2f} GB)")
    print(f"   TOTAL: {tot_imgs} images, {tot_bytes:,} bytes ({tot_bytes / 1e9:.1f} GB); non-PNG entries {non_png}; "
          f"listings whose footer disagrees with the parsed entries: {footer_mismatch}; path depth of names: {dict(depth)}")

    header, vcounts, vrows = read_verify_xlsx(md / VERIFY_XLSX)
    print(f"   {VERIFY_XLSX}: header {header}, {vrows} data rows, {len(vcounts)} zip counts parsed")
    diffs = {n: (vcounts.get(n), per_zip.get(n, (None,))[0]) for n in sorted(set(vcounts) | set(per_zip))
             if vcounts.get(n) != per_zip.get(n, (None,))[0]}
    print(f"   per-zip image count differences (zip: xlsx vs listing): {diffs if diffs else 'none'}")
    if vcounts:
        print(f"   xlsx total {sum(vcounts.values())} vs listing total {tot_imgs}")

    # # b) labels CSV (report column never loaded)
    df, header = read_labels_csv(md / LABELS_CSV)
    print(f"b) labels CSV: rows {len(df)}, columns ({len(header)}): {header}")
    print(f"   unique ImageIDs: {df['ImageID'].nunique()}   unique StudyIDs: {df['StudyID'].nunique()}   "
          f"unique PatientIDs: {df['PatientID'].nunique()}")
    print(f"   MethodLabel: {dict(df['MethodLabel'].value_counts())}")
    print(f"   Projection: {dict(df['Projection'].value_counts())}")

    # # c) CSV ImageIDs vs listings
    ids = df["ImageID"]
    in_one = sum(1 for i in ids if len(name_to_zip.get(i, [])) == 1)
    in_none = sum(1 for i in ids if i not in name_to_zip)
    in_many = sum(1 for i in ids if len(name_to_zip.get(i, [])) > 1)
    listing_names = set(name_to_zip)
    no_row = len(listing_names - set(ids))
    dup_names = sum(1 for v in name_to_zip.values() if len(v) > 1)
    print(f"c) CSV rows whose image is in exactly one listing: {in_one}; in no listing: {in_none}; "
          f"in more than one: {in_many}")
    print(f"   listing images without a CSV row: {no_row}; image names appearing in more than one zip: {dup_names}")
    dir_ok = sum(1 for i, d in zip(ids, df["ImageDir"]) if name_to_zip.get(i) and str(name_to_zip[i][0]) == str(d).strip())
    print(f"   CSV 'ImageDir' equals the zip number of the listing: {dir_ok} of {in_one + in_many}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
