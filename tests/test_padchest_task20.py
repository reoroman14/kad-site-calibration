# Task 20: tests for scripts/padchest_task20.py on SYNTHETIC data only (random 16-bit PNGs and random arrays in a
# temporary folder that is deleted afterwards). No GPU, no real data.
# Usage: python -I tests/test_padchest_task20.py
import os
import shutil
import sys
import tempfile
import warnings
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
import kadwrap  # noqa: E402,F401
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import eval_calibration as ec  # noqa: E402
import padchest_task18 as t18  # noqa: E402
import padchest_task20 as pt  # noqa: E402
import task16_seed_analysis as ts  # noqa: E402
from kadwrap.datasets import KadCsvDataset, eval_transform  # noqa: E402
from kadwrap.paths import P  # noqa: E402

N_OK = 0


def check(name, cond):
    global N_OK
    if not cond:
        raise AssertionError(name)
    N_OK += 1
    print(f"PASS {name}", flush=True)


def image_tests(tmp):
    rng = np.random.default_rng(0)
    tf = eval_transform(224)
    # # Resize([224, 224]) of a 224x224 PIL image is the identity in this torchvision / PIL
    same = 0
    for _ in range(10):
        im = Image.fromarray(rng.integers(0, 256, (224, 224), dtype=np.uint8)).convert("RGB")
        same += int(np.array_equal(np.asarray(tf.transforms[0](im)), np.asarray(im)))
    check("predict-path Resize([224, 224]) leaves a 224x224 image unchanged (10/10)", same == 10)
    # # synthetic 16-bit originals of several shapes, one all-zero (KAD's 0/0 case), one 8-bit RGB
    srcs, rows = [], []
    shapes = [(700, 560, 4095), (520, 760, 65535), (400, 380, 1023), (224, 224, 4095), (300, 900, 255), (500, 450, 0)]
    for i, (h, w, hi) in enumerate(shapes):
        p = tmp / f"orig_{i}.png"
        arr = (rng.integers(0, hi + 1, size=(h, w)) if hi > 0 else np.zeros((h, w))).astype(np.uint16)
        Image.fromarray(arr).save(p)
        srcs.append(str(p))
    p = tmp / "orig_rgb.png"
    Image.fromarray(rng.integers(0, 256, (330, 410, 3), dtype=np.uint8)).save(p)
    srcs.append(str(p))
    cdir = tmp / "cache224"
    cdir.mkdir()
    dsts = pt.cache_paths_for(srcs, cdir)
    check("cache paths: same basenames in the new folder", [os.path.basename(x) for x in dsts]
          == [os.path.basename(x) for x in srcs] and all(os.path.dirname(x) == str(cdir) for x in dsts))
    recs = [pt._cache_one((i, s, d)) for i, (s, d) in enumerate(zip(srcs, dsts))]
    check("worker: all decoded and written, 224x224", all(r["ok"] == 1 and r["written"] == 1 for r in recs)
          and all(Image.open(d).size == (224, 224) for d in dsts))
    check("worker: grayscale stored as L, colour RGB, all-zero max recorded",
          [r["omode"] for r in recs] == ["L"] * 6 + ["RGB"] and recs[5]["max"] == 0)
    r2 = pt._cache_one((0, srcs[0], dsts[0]))
    check("worker: existing file not rewritten (resume)", r2["ok"] == 1 and r2["written"] == 0)
    bad = tmp / "broken.png"
    bad.write_bytes(b"no png")
    r3 = pt._cache_one((9, str(bad), str(cdir / "broken.png")))
    check("worker: broken file -> failure, nothing written", r3["ok"] == 0 and r3["err"]
          and not (cdir / "broken.png").exists())
    # # input tensors: cache path (KadCsvDataset, as predict_set) == originals path (Task 18 PadchestKadOriginal)
    import pandas as pd
    labels = rng.integers(0, 2, (len(srcs), 3)).astype(np.float32)
    csv = tmp / "cache.csv"
    pd.concat([pd.DataFrame({"path": dsts, "a": 0, "b": 0}), pd.DataFrame(labels, columns=["x", "y", "z"])],
              axis=1).to_csv(csv, index=False)
    ds_c = KadCsvDataset(str(csv), 224, P["padchest_logs"], label_start=3, transform=eval_transform(224))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds_o = t18.PadchestKadOriginal(srcs, labels)
        eq = [torch.equal(ds_c[i]["image"], ds_o[i]["image"]) for i in range(len(srcs))]
    check(f"normalised input tensors identical, cache vs originals ({sum(eq)}/{len(eq)}, incl. all-zero and RGB)",
          all(eq))
    check("labels read identically from the cache CSV", np.array_equal(ds_c.labels, labels))


def bootstrap_tests(tmp):
    rng = np.random.default_rng(5)
    n, k = 300, 7
    prev = np.array([0.004, 0.01, 0.05, 0.1, 0.3, 0.5, 0.02])
    labels = (rng.random((n, k)) < prev).astype(np.float64)
    labels[0, 0] = 1                                                    # # at least one positive everywhere
    d = [rng.normal(0, 1.5, (n, k)) + 1.4 * labels + rng.normal(0, 0.3, (n, k)) for _ in range(4)]
    mods = [(ec.sigmoid(x), ec.sigmoid(x / t)) for x, t in zip(d, (1.2, 0.8, 1.0, 1.5))]
    ens = (np.mean([m[0] for m in mods[:3]], axis=0), np.mean([m[1] for m in mods[:3]], axis=0))
    models = mods + [ens, (ec.sigmoid(d[3]), None)]
    full = [True] * 5 + [False]
    groups = [list(range(k)), [1, 3, 5], [0, 2, 4, 6]]
    for procs in (1, 2):
        mac, keep = pt.grouped_bootstrap(labels, models, full, groups, 80, 0, procs, tmp / f"bt{procs}",
                                         keep_per_class=[5])
        pnt = pt.group_macros(pt.per_class_resample(np.arange(n), labels.T, [m[0].T for m in models],
                                                    [m[1].T if m[1] is not None else None for m in models], full),
                              groups)
        dev = 0.0
        for (ib, ia) in ((0, 1), (4, 2), (0, 3)):
            for gi, cols in enumerate(groups):
                new = pt.diff_summary(mac[:, ia, gi] - mac[:, ib, gi], pnt[ia, gi] - pnt[ib, gi])
                old = ts.bootstrap_p(labels[:, cols], models[ib][0][:, cols], models[ib][1][:, cols],
                                     models[ia][0][:, cols], models[ia][1][:, cols], 80, 0)
                for key in old:
                    for f in ("point", "mean", "share_below_0"):
                        dev = max(dev, abs(old[key][f] - new[key][f]))
                    dev = max(dev, abs(old[key]["ci95"][0] - new[key]["ci95"][0]),
                              abs(old[key]["ci95"][1] - new[key]["ci95"][1]))
        check(f"grouped bootstrap == task16 bootstrap_p for all classes and subgroups, incl. ensemble "
              f"(procs {procs}, max dev {dev})", dev == 0.0)
        per = t18.auroc_bootstrap(labels, models[5][0], 80, 0, procs=1)
        check(f"per-class AUROC kept for an AUROC-only model == Task 18 auroc_bootstrap (procs {procs})",
              np.array_equal(np.isnan(per), np.isnan(keep[:, 0])) and np.allclose(per, keep[:, 0], rtol=0, atol=0,
                                                                                   equal_nan=True))
        check("rare classes are skipped in some resamples (Task 16 rule exercised)", np.isnan(keep[:, 0, 0]).any())
    check("temporary memmap folders removed by the caller only (exist here)", (tmp / "bt1").exists())


def table_tests():
    rng = np.random.default_rng(2)
    n, k = 400, 6
    labels = (rng.random((n, k)) < 0.15).astype(np.float64)
    d = rng.normal(-1, 1.5, (n, k)) + 2 * labels
    T = 1.3
    queries = [f"q{i}" for i in range(k)]
    sm = ec.set_metrics(labels, d, queries, T)
    gt, _ = pt.group_table(labels, ec.sigmoid(d), ec.sigmoid(d / T), {"all": list(range(k)), "two": [1, 4]})
    check("group table 'all' == eval_calibration.set_metrics macro exactly",
          all(gt["all"][m] == sm["macro"][m] for m in pt.GROUP_KEYS) and gt["all"]["classes"] == k)
    check("group table subgroup = mean of the per-label values",
          abs(gt["two"]["ece"] - np.mean([sm["per_label"]["q1"]["ece"], sm["per_label"]["q4"]["ece"]])) < 1e-15)


def r0_tests():
    from kadwrap.padchest import kad_padchest_queries
    from train_kad import QUERIES_41
    q = kad_padchest_queries()
    rng = np.random.default_rng(3)
    n = 1000
    labels = (rng.random((n, len(q))) < 0.05).astype(np.float64)
    labels[:2, :] = 1
    labels[-1, :] = 0
    p = ec.sigmoid(rng.normal(-2, 1, labels.shape) + 1.5 * labels)
    seen = t18.seen_mapping(q, list(QUERIES_41))
    sc = sorted(seen)
    uc = [k for k in range(len(q)) if k not in seen]
    pb = np.full((5, len(q)), 0.8)
    r = pt.r0_block(labels, p, q, sc, uc, pb)
    check("R0 block: 16 seen / 177 unseen, sklearn == ec.auroc", r["groups"]["seen"]["classes"] == 16
          and r["groups"]["unseen"]["classes"] == 177 and r["sklearn_vs_ec_auroc_max_abs"] < 1e-12)
    check("R0 block: KAD drop_last keeps n - n % 64 rows", r["drop_last"]["images"] == n - n % 64
          and r["drop_last"]["dropped"] == n % 64)
    check("R0 block: paper classes and pneumothorax present", set(r["paper_classes"]) ==
          set(t18.PAPER_CLASSES) | {"pneumothorax"})


def guard_tests(tmp):
    try:
        pt.write_json(Path(P["kad_runs"]) / "task18_eval" / "x_should_not_exist.json", {})
        ok = False
    except ValueError:
        ok = True
    check("write_json refuses Task 18 output folders", ok and not (Path(P["kad_runs"]) / "task18_eval" /
                                                                   "x_should_not_exist.json").exists())
    check("cache folder is new and differs from resized_512", pt.cache_dir() != Path(P["padchest"]) / "resized_512"
          and pt.cache_csv().name != t18.csv_paths()[1].name)


def main():
    tmp = Path(tempfile.mkdtemp(prefix="t20_test_"))
    try:
        image_tests(tmp)
        bootstrap_tests(tmp)
        table_tests()
        r0_tests()
        guard_tests(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    check("temporary folder deleted", not tmp.exists())
    print(f"ALL {N_OK} CHECKS PASSED")


if __name__ == "__main__":
    main()
