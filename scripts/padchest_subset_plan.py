# Which PadChest images KAD evaluates on and where they sit in the 52 zips (Task 8 step 3).
# Subset (KAD's "Physician_label193_all.csv"): MethodLabel == "Physician", all projections; counts for
# PA+AP views are reported too. Prints AGGREGATES ONLY. The per-image plan (zip, member, size) is written
# OUTSIDE the repository.
#
# Usage: python -I scripts/padchest_subset_plan.py --out <padchest_manifests>\kad_subset_plan_v2.tsv
#            [--metadata-dir <padchest_metadata>] [--server-total-gb 964.1]   (defaults: configs/paths.yaml;
#            an existing --out is refused)
import argparse
import collections
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kadwrap.padchest import (kad_padchest_queries, parse_labels, parse_unzip_listing,  # noqa: E402
                              read_labels_csv, zip_listing_files)
from kadwrap.paths import P, REPO_ROOT, is_inside  # noqa: E402

LABELS_CSV = "PADCHEST_chest_x_ray_images_labels_160K_01.02.19.csv.gz"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata-dir", default=P["padchest_metadata"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--server-total-gb", type=float, default=964.1)
    a = ap.parse_args()
    if is_inside(a.out, REPO_ROOT):
        print("REFUSED: --out is inside the repository")
        return 1
    if os.path.exists(a.out):
        print("REFUSED: --out already exists (never overwritten; use a new name)")
        return 1
    md = Path(a.metadata_dir)

    where = {}
    all_bytes = 0
    for n, p in zip_listing_files(md).items():
        entries, _, _ = parse_unzip_listing(p)
        for name, size in entries:
            where[name.rsplit("/", 1)[-1]] = (n, name, size)
            all_bytes += size

    df, _ = read_labels_csv(md / LABELS_CSV, ["ImageID", "Projection", "MethodLabel", "Labels"])
    sub = df[df["MethodLabel"] == "Physician"]
    views = {"all projections": sub,
             "PA + AP": sub[sub["Projection"].isin(["PA", "AP"])],
             "PA + AP + AP_horizontal": sub[sub["Projection"].isin(["PA", "AP", "AP_horizontal"])]}
    print(f"subset definition: MethodLabel == 'Physician' (KAD config name 'Physician_label193_all.csv')")
    print(f"projection counts in the subset: {dict(sub['Projection'].value_counts())}")
    for k, v in views.items():
        b = sum(where[i][2] for i in v["ImageID"] if i in where)
        print(f"   {k:<24} images {len(v):>6}   uncompressed {b / 1e9:7.1f} GB")

    # # label coverage of KAD's 193 queries (aggregate counts only)
    queries = kad_padchest_queries()
    qset = set(queries)
    parsed = sub["Labels"].map(parse_labels)
    bad = int(parsed.map(lambda x: x is None).sum())
    pos = collections.Counter(l for ls in parsed if ls for l in set(ls))
    other = {l for l in pos if l not in qset}
    zero = [q for q in queries if pos.get(q, 0) == 0]
    no_query_label = int(sum(1 for ls in parsed if not ls or not (set(ls) & qset)))
    print(f"labels: {len(queries)} KAD queries; unparseable label cells {bad}; KAD queries with 0 positives in the "
          f"subset: {len(zero)}{' ' + str(zero) if zero else ''}; distinct subset labels outside the 193: {len(other)}; "
          f"subset images with none of the 193 labels: {no_query_label}")
    counts = sorted(pos.get(q, 0) for q in queries)
    print(f"positives per KAD query: min {counts[0]}, median {counts[len(counts) // 2]}, max {counts[-1]}; "
          f"queries with < 10 positives: {sum(c < 10 for c in counts)}")

    # # per-zip placement of the full subset
    rows = []
    missing = 0
    for img_id in sub["ImageID"]:
        if img_id not in where:
            missing += 1
            continue
        rows.append(where[img_id])
    per_zip = collections.defaultdict(lambda: [0, 0])
    for n, _, size in rows:
        per_zip[n][0] += 1
        per_zip[n][1] += size
    sub_bytes = sum(r[2] for r in rows)
    print(f"subset images located in a zip: {len(rows)} (missing {missing}); zips holding at least one: "
          f"{len(per_zip)} of {len(zip_listing_files(md))}")
    print("per zip (zip: subset images / uncompressed GB):")
    line = []
    for n in sorted(per_zip):
        line.append(f"{n}:{per_zip[n][0]}/{per_zip[n][1] / 1e9:.2f}")
    for i in range(0, len(line), 8):
        print("   " + "  ".join(line[i:i + 8]))
    print(f"subset total: {sub_bytes:,} bytes uncompressed ({sub_bytes / 1e9:.1f} GB) = "
          f"{100 * sub_bytes / all_bytes:.1f}% of all images ({all_bytes / 1e9:.1f} GB uncompressed); "
          f"server zips total {a.server_total_gb} GB (compressed)")
    est = sub_bytes * a.server_total_gb * 1e9 / all_bytes
    print(f"estimated compressed size of the subset (scaled by the overall compression ratio "
          f"{a.server_total_gb * 1e9 / all_bytes:.3f}): {est / 1e9:.1f} GB")

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("zip\tmember\tsize_uncompressed\n")
        for n, name, size in sorted(rows):
            fh.write(f"{n}\t{name}\t{size}\n")
    print(f"per-image plan written outside the repository: {len(rows)} lines")
    return 0


if __name__ == "__main__":
    sys.exit(main())
