# Task 18: tests for scripts/padchest_task18.py on SYNTHETIC data only (random 16-bit PNGs, a fake plan and fake
# folders in a temporary folder that is deleted afterwards; random arrays for the bootstraps). No GPU, no real data.
# Usage: python -I tests/test_padchest_task18.py
import os
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
import kadwrap  # noqa: E402,F401
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from torchvision import transforms  # noqa: E402

import eval_calibration as ec  # noqa: E402
import padchest_task18 as pt  # noqa: E402
import task16_seed_analysis as ts  # noqa: E402
from kadwrap.padchest import kad_padchest_queries  # noqa: E402
from train_kad import QUERIES_41  # noqa: E402

N_OK = 0


def check(name, cond):
    global N_OK
    if not cond:
        raise AssertionError(name)
    N_OK += 1
    print(f"PASS {name}", flush=True)


def kad_literal(path):
    # # the literal lines of KAD test_dataset.py Padchest_Dataset.__getitem__ (without the transform)
    img_array = np.array(Image.open(path))
    img_array = (img_array / img_array.max()) * 255
    return Image.fromarray(img_array.astype('uint8')).convert('RGB')


def png16(path, h, w, rng, hi=4095):
    arr = rng.integers(0, hi + 1, size=(h, w)).astype(np.uint16)
    Image.fromarray(arr).save(path)            # # mode I;16 PNG
    return arr


def unit_tests(tmp):
    rng = np.random.default_rng(0)
    # # resize rule = torchvision Resize(int)
    for w, h in ((1760, 2140), (2140, 1760), (600, 600), (300, 450), (2500, 2048)):
        im = Image.new("L", (w, h))
        ref = transforms.Resize(512, interpolation=transforms.InterpolationMode.BICUBIC)(im).size
        check(f"short_side_size {w}x{h} == torchvision Resize(512) {ref}", pt.short_side_size(w, h, 512) == ref)
    # # KAD conversion and cache image on synthetic 16-bit PNGs
    for i, (h, w, hi) in enumerate(((700, 560, 4095), (520, 760, 65535), (400, 380, 1023))):
        p = str(tmp / f"syn_{i}.png")
        png16(p, h, w, rng, hi)
        with Image.open(p) as im:
            check(f"synthetic PNG {i} is 16-bit (mode {im.mode})", im.mode in ("I;16", "I"))
            arr = np.array(im)
        lit = kad_literal(p)
        ours = pt.kad_load_original(p)
        check(f"kad_load_original == KAD literal code ({i})", np.array_equal(np.asarray(lit), np.asarray(ours)))
        small, _ = pt.cache_image(arr)
        ref = lit.resize(pt.short_side_size(*lit.size, 512), Image.BICUBIC)
        check(f"cache image (L) -> RGB == KAD RGB -> resize, pixel identical ({i})",
              small.mode == "L" and np.array_equal(np.asarray(small.convert("RGB")), np.asarray(ref)))
        check(f"cache shorter side 512 ({i})", min(small.size) == 512)
    # # 8-bit RGB input keeps 3 channels
    rgb = rng.integers(0, 256, size=(600, 700, 3)).astype(np.uint8)
    small, _ = pt.cache_image(rgb)
    check("RGB input stays RGB in the cache", small.mode == "RGB" and min(small.size) == 512)
    # # worker: write, resume, failure
    src, dst = str(tmp / "syn_0.png"), str(tmp / "out_0.png")
    r = pt._cache_one((7, src, dst))
    check("worker: decoded, written, stats", r["ok"] == 1 and r["written"] == 1 and r["i"] == 7 and r["w"] == 560
          and r["h"] == 700 and r["mode"] in ("I;16", "I") and r["obytes"] == os.path.getsize(dst))
    r2 = pt._cache_one((7, src, dst))
    check("worker: existing cache file not rewritten (resume)", r2["ok"] == 1 and r2["written"] == 0)
    with Image.open(dst) as im:
        got = np.asarray(im.convert("RGB"))
    ref = kad_literal(src)
    ref = np.asarray(ref.resize(pt.short_side_size(*ref.size, 512), Image.BICUBIC))
    check("worker: saved PNG == KAD RGB -> resize", np.array_equal(got, ref))
    bad = tmp / "broken.png"
    bad.write_bytes(b"not a png")
    r3 = pt._cache_one((1, str(bad), str(tmp / "out_bad.png")))
    check("worker: broken file reported as failure, nothing written",
          r3["ok"] == 0 and r3["err"] != "" and not (tmp / "out_bad.png").exists())
    # # plan + folder verification
    folder = tmp / "imgs"
    folder.mkdir()
    plan = tmp / "plan.tsv"
    rows = [(0, "a.png", 10), (0, "b.png", 20), (1, "sub/c.png", 30), (1, "d.png", 40)]
    plan.write_text("zip\tmember\tsize_uncompressed\n" + "".join(f"{z}\t{m}\t{s}\n" for z, m, s in rows),
                    encoding="utf-8")
    (folder / "a.png").write_bytes(b"x" * 10)
    (folder / "b.png").write_bytes(b"x" * 21)
    (folder / "c.png").write_bytes(b"x" * 30)
    (folder / "e.png").write_bytes(b"x" * 5)
    (folder / "d.png.part").write_bytes(b"x")
    pl = pt.read_plan(plan)
    check("read_plan: basenames, order", [m for _, m, _ in pl] == ["a.png", "b.png", "c.png", "d.png"])
    v = pt.verify_folder(pl, folder)
    check("verify_folder: matched 2, mismatch 1, missing 1, extra 1, part 1",
          (v["matched"], v["size_mismatch"], v["missing"], v["extra_files"], v["part_files"]) == (2, 1, 1, 1, 1))
    # # labels
    y, outside = pt.label_matrix([["a", "b"], [], ["b", "b", "z"]], ["a", "b", "c"])
    check("label_matrix", y.tolist() == [[1, 1, 0], [0, 0, 0], [0, 1, 0]] and dict(outside) == {"z": 1})
    # # seen classes on the real query lists (code constants only)
    q = kad_padchest_queries()
    seen = pt.seen_mapping(q, list(QUERIES_41))
    names = sorted(q[k] for k in seen)
    check(f"seen mapping: 16 PadChest classes ({len(seen)})", len(seen) == 16)
    check("seen mapping: the 4 renamed classes included",
          all(x in names for x in ("pulmonary edema", "pleural thickening", "hiatal hernia", "infiltrates")))
    check("paper classes are PadChest queries", all(c in q for c in pt.PAPER_CLASSES))


def bootstrap_tests():
    rng = np.random.default_rng(3)
    n, k = 400, 6
    labels = (rng.random((n, k)) < np.array([0.02, 0.1, 0.3, 0.5, 0.05, 0.2])).astype(np.float64)
    d_a = rng.normal(0, 1.5, (n, k)) + 1.5 * labels
    d_c = d_a + rng.normal(0, 0.5, (n, k))
    pa, pta = ec.sigmoid(d_a), ec.sigmoid(d_a / 1.3)
    pc, ptc = ec.sigmoid(d_c), ec.sigmoid(d_c / 0.8)
    ser = ts.bootstrap_p(labels, pa, pta, pc, ptc, 60, 0)
    par = pt.bootstrap_p_parallel(labels, pa, pta, pc, ptc, 60, 0, procs=3)
    dev = max(max(abs(ser[m][f] - par[m][f]) for f in ("point", "mean", "share_below_0"))
              + max(abs(ser[m]["ci95"][j] - par[m]["ci95"][j]) for j in (0, 1)) for m in ser)
    check(f"parallel bootstrap == task16 bootstrap_p exactly (max dev {dev})", dev == 0.0 and set(ser) == set(par))
    per = pt.auroc_bootstrap(labels, pa, 20, 0, procs=2)
    r = np.random.default_rng(0)
    ok = True
    for i in range(20):
        idx = r.integers(0, n, n)
        for c in range(k):
            y = labels[idx, c]
            ref = ec.auroc(y, pa[idx, c]) if y.min() != y.max() else np.nan
            ok &= (np.isnan(ref) and np.isnan(per[i, c])) or ref == per[i, c]
    check("parallel per-class AUROC bootstrap == serial", bool(ok))


def main():
    tmp = Path(tempfile.mkdtemp(prefix="t18_test_"))
    try:
        unit_tests(tmp)
        bootstrap_tests()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    check("temporary folder deleted", not tmp.exists())
    print(f"ALL {N_OK} CHECKS PASSED")


if __name__ == "__main__":
    main()
