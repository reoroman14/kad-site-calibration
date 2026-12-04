# Task 8 step 4: can single members of the remote PadChest zips be fetched with HTTP Range requests?
# One connection, a pause after every request. Prints aggregates only; the base link is never printed.
#
# Usage: python -I scripts/padchest_range_probe.py --zip 0 [--metadata-dir <padchest_metadata>]
#            [--head-all] [--plan <padchest_subset_plan>]   (defaults: configs/paths.yaml)
import argparse
import collections
import io
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import padchest_http_zip as hz  # noqa: E402
from kadwrap.padchest import parse_unzip_listing, zip_listing_files  # noqa: E402
from kadwrap.paths import P  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=int, default=0)
    ap.add_argument("--metadata-dir", default=P["padchest_metadata"])
    ap.add_argument("--plan", default=P["padchest_subset_plan"])
    ap.add_argument("--head-all", action="store_true", help="# HEAD every zip for its exact size (no download)")
    a = ap.parse_args()
    n = a.zip
    base = hz.load_base()
    print(f"base link structure (link itself not shown): {hz.describe_base(base)}")
    c = hz.RangeClient(base, pause_s=0.5)
    listing, lbytes, lcount = parse_unzip_listing(zip_listing_files(a.metadata_dir)[n])

    try:
        # # a) HEAD
        h = c.head(n)
        print(f"a) HEAD {n}.zip: status {h['status']}, Content-Length {h['content_length']:,}, "
              f"Accept-Ranges {h['accept_ranges']!r}")
        # # b) last 1 MB
        status, tail, cr = c.get_suffix(n, 1 << 20)
        total = hz.content_range_total(cr)
        print(f"b) Range last 1 MB: status {status} ({'ranges work' if status == 206 else 'NO range support'}), "
              f"bytes received {len(tail):,}, Content-Range total {total:,}" if total else
              f"b) Range last 1 MB: status {status}, no usable Content-Range")
        if status != 206:
            return 2
        print(f"   Content-Range total == HEAD Content-Length: {total == h['content_length']}")
        # # c) central directory
        cd = hz.read_central_directory(c, n)
        ents = cd["entries"]
        methods = collections.Counter({0: "stored", 8: "deflate"}.get(e["method"], str(e["method"])) for e in ents)
        csum = sum(e["csize"] for e in ents)
        usum = sum(e["usize"] for e in ents)
        names_cd = {e["name"] for e in ents}
        names_listing = {nm for nm, _ in listing}
        print(f"c) EOCD entries {cd['eocd']['entries']}, parsed central-directory entries {len(ents)}, "
              f"ZIP64 {cd['eocd']['zip64']}, central directory {cd['eocd']['cd_size']:,} bytes")
        print(f"   compression methods: {dict(methods)}; general-purpose flag bit 3 (data descriptor) set: "
              f"{sum(1 for e in ents if e['flags'] & 8)}; encrypted: {sum(1 for e in ents if e['flags'] & 1)}")
        print(f"   entries == listing count ({len(listing)}): {len(ents) == len(listing)}; same names as listing: "
              f"{names_cd == names_listing}; uncompressed sum == listing bytes: {usum == lbytes}")
        print(f"   compressed {csum:,} B vs uncompressed {usum:,} B (ratio {csum / usum:.3f})")

        # # d) one small subset member
        subset = set()
        with open(a.plan, "r", encoding="utf-8") as fh:
            next(fh)
            for line in fh:
                z, member, _ = line.rstrip("\n").split("\t")
                if int(z) == n:
                    subset.add(member)
        cand = sorted((e for e in ents if e["name"] in subset), key=lambda e: e["csize"])
        if not cand:
            print("d) no subset member in this zip")
        else:
            e = cand[0]
            tmp = Path(tempfile.gettempdir()) / "padchest_range_test"
            tmp.mkdir(exist_ok=False)
            try:
                before = c.bytes_in
                raw, crc_ok = hz.fetch_member(c, n, e)
                dest = tmp / "member.png"
                with open(dest, "xb") as fh:
                    fh.write(raw)
                from PIL import Image
                with Image.open(dest) as im:
                    w, hgt, mode = im.size[0], im.size[1], im.mode
                    im.load()
                print(f"d) one subset member: {len(raw):,} bytes (compressed {e['csize']:,}, method "
                      f"{e['method']}), bytes transferred {c.bytes_in - before:,}; CRC-32 {'OK' if crc_ok else 'MISMATCH'}; "
                      f"PNG opens: width {w}, height {hgt}, mode {mode}")
            finally:
                shutil.rmtree(tmp)
                print(f"   temporary folder deleted: {not tmp.exists()}")

        if a.head_all:
            sizes = {}
            accept = collections.Counter()
            for z in zip_listing_files(a.metadata_dir):
                hh = c.head(z)
                sizes[z] = hh["content_length"]
                accept[hh["accept_ranges"]] += 1
            print(f"HEAD of all {len(sizes)} zips: total {sum(sizes.values()):,} bytes ({sum(sizes.values()) / 1e9:.1f} GB); "
                  f"Accept-Ranges values {dict(accept)}")
            sub_zips = sorted({int(l.split(chr(9))[0]) for l in open(a.plan, encoding='utf-8').read().splitlines()[1:]})
            print("   zips holding subset images (zip: GB): " + "  ".join(f"{z}:{sizes[z] / 1e9:.2f}" for z in sub_zips)
                  + f"   -> total {sum(sizes[z] for z in sub_zips) / 1e9:.1f} GB")
            out = Path(P["padchest_manifests"]) / "zip_sizes_head.tsv"
            with open(out, "w", encoding="utf-8", newline="\n") as fh:
                fh.write("zip\tcontent_length\n")
                for z, s in sizes.items():
                    fh.write(f"{z}\t{s}\n")
    except hz.NetError as err:
        print(f"network problem: {err}")
        return 3
    finally:
        print(f"requests sent: {c.n_requests}; body bytes received: {c.bytes_in:,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
