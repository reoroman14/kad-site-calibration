# Task 18: PadChest verification, KAD evaluation CSV, resized cache, zero-shot evaluation and analysis.
#
# Subcommands (run in this order)
#   verify      count the image files of the downloaded subset against the plan (matched / missing / extra / size
#               mismatch / leftover .part files). Aggregates only.
#   build-csv   KAD's PadChest test CSV layout (test_dataset.py Padchest_Dataset): column 0 = absolute image path,
#               columns 1-2 ignored (ImageID, Projection), columns 3.. = the 193 labels in the order of text_list in
#               test_padchest.py. Rows = the subset plan (MethodLabel == "Physician"); labels from the metadata
#               "Labels" column. Two CSVs: originals, and the same rows pointing at the resized cache.
#   cache       open EVERY image exactly as KAD does (PIL Image.open -> np.array -> a / a.max() * 255 -> uint8 ->
#               RGB), record decode statistics (Step 1.2), resize so the shorter side is 512 px (bicubic, size rule
#               of torchvision Resize(int)) and save an 8-bit PNG under <padchest>\resized_512 (originals untouched).
#               Grayscale results are saved as 1-channel PNGs; .convert("RGB") at load time gives the identical
#               3-channel image (checked in `equiv`).
#   equiv       released KAD_224 on a fixed random 2,000-image sample (seed 0): originals (KAD loading) vs cache,
#               both through the same square Resize([224, 224]) evaluation transform. Accept if the macro AUROC
#               difference is < 0.001.
#   predict     zero-shot predictions on the cache for R0 and the Task 15/16 runs; pred_padchest.npz + metrics.json
#               (set "padchest", Task 15/16 temperature of each model) under <kad_runs>\task18_eval\<run>.
#               --source original evaluates on the original images with KAD's loading instead (R0 reference).
#   analyze     R0 vs the paper (all 193 classes, seen 16 / unseen 177, AUC thresholds), table of all runs,
#               seed-paired C - A differences, paired bootstraps exactly as Task 16 (parallel, identical numbers),
#               Task 17 V1 (EM prior adaptation) on the PadChest labels that have a MIMIC counterpart.
#
# DATA PROTECTION (PadChest research licence; CLAUDE.md): the console gets only "SUMMARY ..." lines with aggregate
# numbers. Per-image files (CSVs, decode statistics, cache, predictions) are written only under
# <padchest> or <kad_runs>, never inside the repository. No file name, ID, report text or per-image row is printed.
# The full log goes to <padchest>\_logs (analyze: <physionet>\_logs, because it reads MIMIC test predictions).
import argparse
import collections
import csv
import datetime
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(1, str(Path(__file__).resolve().parent))
import kadwrap  # noqa: E402,F401  (first: offline env + stubs)
import numpy as np  # noqa: E402

from kadwrap.paths import P, REPO_ROOT, is_inside  # noqa: E402

LABELS_CSV = "PADCHEST_chest_x_ray_images_labels_160K_01.02.19.csv.gz"
CACHE_SHORT_SIDE = 512
EVAL_RES = 224
N_EQUIV = 2000
KAD_BATCH = 64                       # # Res_train.yaml batch_size; KAD's test loader uses drop_last=True
# # PadChest query -> MIMIC query (QUERIES_41) for the 4 seen classes whose names differ; the other seen classes match
# # by exact name. Our reconstruction of the paper's "16 seen classes" (the paper does not list them).
SEEN_EXTRA = {"pulmonary edema": "edema", "pleural thickening": "pleural thicken", "hiatal hernia": "hernia",
              "infiltrates": "infiltration"}
# # paper (Nat Commun 14:4542, Results "PadChest"): five per-class AUCs with 95 % CI
PAPER_CLASSES = {"atelectasis": (0.809, 0.796, 0.822), "cardiomegaly": (0.916, 0.913, 0.919),
                 "consolidation": (0.910, 0.896, 0.924), "pulmonary edema": (0.966, 0.958, 0.974),
                 "pneumonia": (0.835, 0.829, 0.842)}
PAPER_UNSEEN = {"n_unseen": 177, "auc_ge_0.9": 31, "auc_ge_0.7": 111}
QUOTED_MEAN = 0.750
SEEDS = (0, 1, 2)


def summary(msg):
    # # always the real console (sys.stdout is redirected to the log file while a subcommand runs)
    sys.__stdout__.write(f"SUMMARY {msg}" + "\n")
    sys.__stdout__.flush()


def derived_dir():
    return Path(P["padchest"]) / "derived"


def cache_dir():
    return Path(P["padchest"]) / "resized_512"


def csv_paths():
    d = derived_dir()
    return d / "padchest_kad_physician_label193_all.csv", d / "padchest_kad_physician_label193_all_resized512.csv"


def eval_root():
    return Path(P["kad_runs"]) / "task18_eval"


def run_table():
    # # name -> (checkpoint, folder with the Task 15/16 metrics.json (temperature), label in tables)
    r, t15, t16 = Path(P["kad_runs"]), Path(P["kad_runs"]) / "task15_eval", Path(P["kad_runs"]) / "task16_eval"
    out = {"R0": (Path(P["kad_224"]) / "best_valid.pt", t15 / "R0", "R0"),
           "A": (r / "task15_armA" / "last.pt", t15 / "A", "A s0"),
           "C": (r / "task15_armC" / "last.pt", t15 / "C", "C s0")}
    for arm, sd in (("A", 1), ("A", 2), ("C", 1), ("C", 2), ("C03", 0)):
        n = f"task16_{arm}_s{sd}"
        out[n] = (r / n / "last.pt", t16 / n, f"{arm} s{sd}")
    return out


# ============================== pure helpers (tested on synthetic data) ==============================

def read_plan(path):
    # # [(zip, member basename, size)] in plan order
    rows = []
    with open(path, encoding="utf-8", newline="") as fh:
        rd = csv.reader(fh, delimiter="\t")
        header = next(rd)
        assert header[:3] == ["zip", "member", "size_uncompressed"], "unexpected plan header"
        for z, m, s in rd:
            rows.append((int(z), os.path.basename(m), int(s)))
    return rows


def verify_folder(plan, folder):
    # # aggregate comparison of the plan with the files on disk
    on_disk, parts, other = {}, 0, 0
    with os.scandir(folder) as it:
        for e in it:
            if not e.is_file():
                other += 1
                continue
            if e.name.endswith(".part"):
                parts += 1
                continue
            on_disk[e.name] = e.stat().st_size
    planned = {m: s for _, m, s in plan}
    matched = sum(1 for m, s in planned.items() if on_disk.get(m) == s)
    mismatch = sum(1 for m, s in planned.items() if m in on_disk and on_disk[m] != s)
    missing = sum(1 for m in planned if m not in on_disk)
    extra = sum(1 for m in on_disk if m not in planned)
    return {"plan_images": len(plan), "plan_unique_names": len(planned), "files_on_disk": len(on_disk),
            "matched": matched, "size_mismatch": mismatch, "missing": missing, "extra_files": extra,
            "part_files": parts, "non_file_entries": other,
            "plan_bytes": int(sum(planned.values())), "matched_bytes": int(sum(s for m, s in planned.items()
                                                                              if on_disk.get(m) == s))}


def label_matrix(label_lists, queries):
    # # label_lists: list of label lists (already parsed, stripped) -> (N, K) int8, plus labels outside the queries
    col = {q: k for k, q in enumerate(queries)}
    y = np.zeros((len(label_lists), len(queries)), dtype=np.int8)
    outside = collections.Counter()
    for i, ls in enumerate(label_lists):
        for lab in set(ls):
            if lab in col:
                y[i, col[lab]] = 1
            else:
                outside[lab] += 1
    return y, outside


def kad_convert(arr):
    # # KAD test_dataset.py Padchest_Dataset.__getitem__: (a / a.max()) * 255 -> uint8 -> PIL -> RGB
    from PIL import Image
    a = (arr / arr.max()) * 255
    return Image.fromarray(a.astype("uint8")).convert("RGB")


def short_side_size(w, h, short):
    # # torchvision Resize(int) on PIL: shorter side -> short, longer side -> int(short * long / short_side)
    if w <= h:
        return short, int(short * h / w)
    return int(short * w / h), short


def kad_load_original(path):
    from PIL import Image
    with Image.open(path) as im:
        arr = np.array(im)
    return kad_convert(arr)


def cache_image(arr):
    # # same as kad_convert, but grayscale results stay 1-channel ("L"); RGB of the resized L image == resized RGB
    from PIL import Image
    a = (arr / arr.max()) * 255
    img = Image.fromarray(a.astype("uint8"))
    if img.mode != "L":
        img = img.convert("RGB")
    w, h = img.size
    return img.resize(short_side_size(w, h, CACHE_SHORT_SIDE), Image.BICUBIC), (w, h)


def seen_mapping(queries, mimic_queries):
    # # PadChest column -> MIMIC column for the seen classes (exact name or SEEN_EXTRA)
    out = {}
    for k, q in enumerate(queries):
        mq = q if q in mimic_queries else SEEN_EXTRA.get(q)
        if mq is not None and mq in mimic_queries:
            out[k] = mimic_queries.index(mq)
    return out


# ============================== cache worker (module level for Windows spawn) ==============================

def _cache_one(job):
    i, src, dst = job
    import warnings
    from PIL import Image
    rec = {"i": i, "ok": 0, "mode": "", "dtype": "", "w": -1, "h": -1, "max": -1, "min": -1, "written": 0,
           "ow": -1, "oh": -1, "obytes": 0, "err": ""}
    try:
        with Image.open(src) as im:
            rec["mode"] = im.mode
            arr = np.array(im)
        rec["dtype"] = str(arr.dtype)
        rec["h"], rec["w"] = int(arr.shape[0]), int(arr.shape[1])
        rec["max"], rec["min"] = int(arr.max()), int(arr.min())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")              # # a.max() == 0 -> nan (counted via "max")
            img, _ = cache_image(arr)
        rec["ow"], rec["oh"] = img.size
        rec["ok"] = 1
        if not os.path.exists(dst):
            tmp = dst + ".tmp"
            img.save(tmp, format="PNG")
            os.replace(tmp, dst)
            rec["written"] = 1
        rec["obytes"] = os.path.getsize(dst)
    except Exception as err:  # noqa: BLE001
        rec["err"] = type(err).__name__
    return rec


# ============================== logging ==============================

class Log:
    # # full log in a file; console only SUMMARY lines
    def __init__(self, log_dir, tag):
        if is_inside(log_dir, REPO_ROOT):
            raise ValueError("the log folder must be outside the repository")
        os.makedirs(log_dir, exist_ok=True)
        self.path = Path(log_dir) / f"task18_{tag}_{datetime.datetime.now():%Y%m%d_%H%M%S}.log"
        self.fh = open(self.path, "a", encoding="utf-8", buffering=1)

    def info(self, msg):
        self.fh.write(f"{datetime.datetime.now().isoformat(timespec='seconds')} {msg}\n")

    def summary(self, msg):
        self.info("SUMMARY " + msg)
        summary(msg)


def dist(v):
    v = np.asarray(v)
    return {"min": float(v.min()), "median": float(np.median(v)), "max": float(v.max())}


def write_json(path, obj):
    if is_inside(path, REPO_ROOT):
        raise ValueError("refusing to write per-dataset output inside the repository")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1)


# ============================== subcommands: data ==============================

def cmd_verify(a, log):
    t0 = time.perf_counter()
    plan = read_plan(a.plan)
    r = verify_folder(plan, a.images)
    r["seconds"] = time.perf_counter() - t0
    write_json(derived_dir() / "task18_verify.json", r)
    log.summary(f"verify: plan {r['plan_images']} images ({r['plan_unique_names']} unique names, "
                f"{r['plan_bytes'] / 1e9:.2f} GB); files on disk {r['files_on_disk']}; matched (name + size) "
                f"{r['matched']} ({r['matched_bytes'] / 1e9:.2f} GB); missing {r['missing']}; size mismatch "
                f"{r['size_mismatch']}; extra files {r['extra_files']}; .part files {r['part_files']}; "
                f"non-file entries {r['non_file_entries']}; {r['seconds']:.1f} s")
    return 0 if r["matched"] == r["plan_images"] else 2


def cmd_build_csv(a, log):
    import pandas as pd
    from kadwrap.padchest import kad_padchest_queries, parse_labels, read_labels_csv
    t0 = time.perf_counter()
    queries = kad_padchest_queries()
    plan = read_plan(a.plan)
    df, _ = read_labels_csv(Path(P["padchest_metadata"]) / LABELS_CSV, ["ImageID", "Projection", "MethodLabel",
                                                                         "Labels"])
    phys = df[df["MethodLabel"] == "Physician"].set_index("ImageID")
    names = [m for _, m, _ in plan]
    in_phys = [m in phys.index for m in names]
    on_disk = [os.path.isfile(os.path.join(a.images, m)) for m in names]
    keep = [i for i in range(len(names)) if in_phys[i] and on_disk[i]]
    rows = phys.loc[[names[i] for i in keep]]
    parsed = [parse_labels(s) for s in rows["Labels"]]
    unparseable = sum(x is None for x in parsed)
    y, outside = label_matrix([x or [] for x in parsed], queries)
    orig_csv, cache_csv = csv_paths()
    for p in (orig_csv, cache_csv):
        if p.exists() and not a.overwrite:
            raise FileExistsError("the evaluation CSV exists (use --overwrite)")
        if is_inside(p, REPO_ROOT):
            raise ValueError("CSV inside the repository")
    os.makedirs(derived_dir(), exist_ok=True)
    base = pd.DataFrame({"ImageID": [names[i] for i in keep], "Projection": rows["Projection"].tolist()})
    lab = pd.DataFrame(y, columns=queries)
    for p, folder in ((orig_csv, a.images), (cache_csv, str(cache_dir()))):
        out = pd.concat([pd.DataFrame({"path": [os.path.join(folder, names[i]) for i in keep]}), base, lab], axis=1)
        out.to_csv(p, index=False)
    pos = y.sum(axis=0).astype(int)
    proj = collections.Counter(rows["Projection"].tolist())
    res = {"plan_images": len(plan), "plan_not_physician": int(len(names) - sum(in_phys)),
           "physician_rows": int(len(phys)), "physician_not_in_plan": int(len(set(phys.index) - set(names))),
           "plan_missing_on_disk": int(len(names) - sum(on_disk)), "csv_rows": len(keep),
           "unparseable_label_cells": int(unparseable), "labels_outside_193": dict(outside),
           "rows_without_any_of_193": int((y.sum(axis=1) == 0).sum()), "projection_counts": dict(proj),
           "n_pos": {q: int(pos[k]) for k, q in enumerate(queries)},
           "kad_drop_last_rows": int(len(keep) % KAD_BATCH), "seconds": time.perf_counter() - t0}
    write_json(derived_dir() / "task18_labels.json", res)
    write_json(eval_root() / "padchest_label_counts.json", res)
    log.summary(f"build-csv: plan {len(plan)}; physician rows {len(phys)}; plan rows not physician "
                f"{res['plan_not_physician']}; physician rows not in plan {res['physician_not_in_plan']}; plan "
                f"images missing on disk {res['plan_missing_on_disk']}; CSV rows {len(keep)}; 193 label columns; "
                f"unparseable {unparseable}; labels outside the 193: {len(outside)}; rows with none of the 193 "
                f"{res['rows_without_any_of_193']}")
    log.summary(f"build-csv: positives per class min {pos.min()}, median {int(np.median(pos))}, max {pos.max()}; "
                f"classes with 0 positives {int((pos == 0).sum())}, < 10: {int((pos < 10).sum())}, > 50: "
                f"{int((pos > 50).sum())}; KAD drop_last (batch {KAD_BATCH}) would drop {res['kad_drop_last_rows']} "
                f"rows; projections {dict(proj)}; {res['seconds']:.1f} s")
    return 0


def cmd_cache(a, log):
    import multiprocessing as mp
    import pandas as pd
    orig_csv, cache_csv = csv_paths()
    src = pd.read_csv(orig_csv, usecols=[0]).iloc[:, 0].astype(str).tolist()
    dst = pd.read_csv(cache_csv, usecols=[0]).iloc[:, 0].astype(str).tolist()
    assert len(src) == len(dst)
    out_dir = cache_dir()
    if is_inside(out_dir, REPO_ROOT) or os.path.normcase(os.path.abspath(out_dir)) == \
            os.path.normcase(os.path.abspath(P["padchest_images_subset"])):
        raise ValueError("cache folder must be a new folder outside the repository")
    os.makedirs(out_dir, exist_ok=True)
    jobs = [(i, s, d) for i, (s, d) in enumerate(zip(src, dst))]
    if a.limit:
        jobs = jobs[:a.limit]
    n = len(jobs)
    recs = [None] * n
    t0 = time.perf_counter()
    log.summary(f"cache: {n} images, {a.workers} worker processes, shorter side {CACHE_SHORT_SIDE} px bicubic")
    with mp.Pool(a.workers, maxtasksperchild=500) as pool:
        for k, r in enumerate(pool.imap_unordered(_cache_one, jobs, chunksize=4), 1):
            recs[r["i"]] = r
            if k % 2500 == 0 or k == n:
                el = time.perf_counter() - t0
                log.summary(f"cache: {k}/{n} ({k / el:.1f} img/s, elapsed {el / 60:.1f} min, ETA "
                            f"{(n - k) / (k / el) / 60:.1f} min)")
    el = time.perf_counter() - t0
    ok = np.array([r["ok"] for r in recs], dtype=np.int8)
    stats = {k: np.array([r[k] for r in recs]) for k in ("ok", "w", "h", "max", "min", "written", "ow", "oh",
                                                         "obytes")}
    np.savez(derived_dir() / "task18_decode_stats.npz", mode=np.array([r["mode"] for r in recs]),
             dtype=np.array([r["dtype"] for r in recs]), err=np.array([r["err"] for r in recs]), **stats)
    good = ok == 1
    w, h, mx = stats["w"][good], stats["h"][good], stats["max"][good]
    short = np.minimum(w, h)
    eff_bits = collections.Counter(int(math.ceil(math.log2(int(m) + 1))) if m > 0 else 0 for m in mx)
    res = {"images": n, "decoded_ok": int(good.sum()), "failed": int((~good).sum()),
           "errors": dict(collections.Counter(r["err"] for r in recs if r["err"])),
           "mode": dict(collections.Counter(r["mode"] for r in recs if r["ok"])),
           "dtype": dict(collections.Counter(r["dtype"] for r in recs if r["ok"])),
           "effective_bits_ceil_log2_max_plus_1": {str(k): v for k, v in sorted(eff_bits.items())},
           "max_value": dist(mx), "min_value": dist(stats["min"][good]), "max_value_zero": int((mx == 0).sum()),
           "width": dist(w), "height": dist(h), "shorter_side": dist(short),
           "shorter_side_below_512_upscaled": int((short < CACHE_SHORT_SIDE).sum()),
           "landscape": int((w > h).sum()), "square": int((w == h).sum()),
           "cache_written_now": int(stats["written"].sum()), "cache_bytes": int(stats["obytes"].sum()),
           "cache_width": dist(stats["ow"][good]), "cache_height": dist(stats["oh"][good]),
           "seconds": el, "workers": a.workers}
    write_json(derived_dir() / "task18_decode_summary.json", res)
    write_json(eval_root() / "padchest_decode_summary.json", res)
    log.summary(f"cache: decoded OK {res['decoded_ok']}, failed {res['failed']} {res['errors']}; modes {res['mode']}; "
                f"dtypes {res['dtype']}; effective bits {res['effective_bits_ceil_log2_max_plus_1']}; max==0 "
                f"{res['max_value_zero']}")
    log.summary(f"cache: width {res['width']}; height {res['height']}; shorter side {res['shorter_side']}; upscaled "
                f"{res['shorter_side_below_512_upscaled']}; written now {res['cache_written_now']}; cache "
                f"{res['cache_bytes'] / 1e9:.2f} GB; {el / 60:.1f} min")
    return 0 if res["failed"] == 0 else 2


# ============================== GPU ==============================

from kadwrap.datasets import SafeEvalDataset as _SafeEvalDataset  # noqa: E402


class PadchestKadOriginal(_SafeEvalDataset):
    # # KAD's loading of the original 16-bit PNGs, then the square Resize([224, 224]) evaluation transform.
    # # Module level so that DataLoader worker processes (Windows spawn) can unpickle it.
    def __init__(self, paths, labels):
        from kadwrap.datasets import eval_transform
        super().__init__(EVAL_RES, P["padchest_logs"], transform=eval_transform(EVAL_RES))
        self.paths, self.labels = list(paths), np.asarray(labels, dtype=np.float32)

    def _image_path(self, index):
        return self.paths[index]

    def _label(self, index):
        return self.labels[index]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        import torch
        try:
            image = self.transform(kad_load_original(self.paths[index]))
        except Exception as err:  # noqa: BLE001
            self._log_failure(index, err)
            raise RuntimeError(f"sample index {index} could not be loaded ({type(err).__name__})") from None
        return {"index": index, "image": image, "label": torch.as_tensor(self.labels[index], dtype=torch.float32)}


def _original_dataset(paths, labels):
    return PadchestKadOriginal(paths, labels)


def predict_dataset(models, tokenizer, ds, queries, device, batch_size, num_workers):
    # # same forward pass as eval_calibration.predict_set (fp16 autocast, d = logit_1 - logit_0), any dataset
    import torch
    from kadwrap.datasets import make_eval_loader
    from kadwrap.zeroshot import text_features
    image_encoder, text_encoder, tqn = models
    tf = text_features(text_encoder, tokenizer, queries, 256, device, True)
    loader = make_eval_loader(ds, batch_size, num_workers)
    outs, idx_all = [], []
    t0 = time.perf_counter()
    with torch.no_grad():
        for batch in loader:
            with torch.autocast("cuda", dtype=torch.float16, enabled=True):
                img_feats, _ = image_encoder(batch["image"].to(device, non_blocking=True))
                logits = tqn(img_feats, tf)
            lg = logits.float()
            outs.append((lg[..., 1] - lg[..., 0]).cpu())
            idx_all.append(batch["index"])
    d = torch.cat(outs).numpy().astype(np.float64)
    idx = torch.cat(idx_all).numpy()
    assert len(idx) == len(ds) and np.array_equal(idx, np.arange(len(idx)))
    return d, time.perf_counter() - t0


def cmd_equiv(a, log):
    import pandas as pd
    import torch
    from PIL import Image
    from torch.utils.data import Subset
    import eval_calibration as ec
    from kadwrap.datasets import KadCsvDataset, eval_transform
    from kadwrap.padchest import kad_padchest_queries
    queries = kad_padchest_queries()
    orig_csv, cache_csv = csv_paths()
    do = pd.read_csv(orig_csv)
    paths = do.iloc[:, 0].astype(str).tolist()
    labels = do.iloc[:, 3:].to_numpy(dtype=np.float32)
    assert list(do.columns[3:]) == queries
    n = len(paths)
    sample = np.sort(np.random.default_rng(a.seed).choice(n, size=min(a.n, n), replace=False))
    t0 = time.perf_counter()
    # # 1) pixel identity of the stored cache with the RGB path (KAD conversion -> RGB -> resize) on 50 images
    cache_paths = pd.read_csv(cache_csv, usecols=[0]).iloc[:, 0].astype(str).tolist()
    same = 0
    for i in sample[:50]:
        rgb = kad_load_original(paths[i])
        ref = np.asarray(rgb.resize(short_side_size(*rgb.size, CACHE_SHORT_SIDE), Image.BICUBIC))
        with Image.open(cache_paths[i]) as im:
            got = np.asarray(im.convert("RGB"))
        same += int(ref.shape == got.shape and np.array_equal(ref, got))
    log.summary(f"equiv: cache pixels identical to KAD-conversion -> RGB -> resize on {same}/50 images")
    # # 2) R0 on both
    device = torch.device("cuda")
    models, tokenizer, info = ec.load_models(str(run_table()["R0"][0]), device)
    ds_o = Subset(_original_dataset(paths, labels), sample.tolist())
    ds_c = Subset(KadCsvDataset(str(cache_csv), EVAL_RES, P["padchest_logs"], label_start=3,
                                transform=eval_transform(EVAL_RES)), sample.tolist())
    d_o, s_o = _predict_subset(models, tokenizer, ds_o, queries, device, a.batch_size, a.num_workers, sample)
    d_c, s_c = _predict_subset(models, tokenizer, ds_c, queries, device, a.batch_size, a.num_workers, sample)
    y = labels[sample]
    p_o, p_c = ec.sigmoid(d_o), ec.sigmoid(d_c)
    diff = np.abs(p_o - p_c)
    au_o, au_c = [], []
    for k in range(y.shape[1]):
        if y[:, k].min() == y[:, k].max():
            continue
        au_o.append(ec.auroc(y[:, k], p_o[:, k]))
        au_c.append(ec.auroc(y[:, k], p_c[:, k]))
    m_o, m_c = float(np.mean(au_o)), float(np.mean(au_c))
    res = {"n": int(len(sample)), "seed": a.seed, "pixel_identical_of_50": same,
           "max_abs_prob_diff": float(diff.max()), "mean_abs_prob_diff": float(diff.mean()),
           "p99_abs_prob_diff": float(np.percentile(diff, 99)), "labels_with_both_classes": len(au_o),
           "macro_auroc_original": m_o, "macro_auroc_cache": m_c, "macro_auroc_diff": m_c - m_o,
           "max_abs_label_auroc_diff": float(np.max(np.abs(np.array(au_c) - np.array(au_o)))),
           "accepted": bool(abs(m_c - m_o) < 0.001), "seconds_original": s_o, "seconds_cache": s_c,
           "seconds_total": time.perf_counter() - t0}
    write_json(eval_root() / "equivalence.json", res)
    if a.save_preds:                                 # # per-image arrays under <kad_runs> only
        np.savez(eval_root() / "equivalence_preds.npz", sample=sample, d_original=d_o.astype(np.float32),
                 d_cache=d_c.astype(np.float32), labels=y.astype(np.int8))
    log.summary(f"equiv: {res['n']} images (seed {a.seed}), {len(au_o)} labels with both classes; |p diff| max "
                f"{res['max_abs_prob_diff']:.5f} mean {res['mean_abs_prob_diff']:.6f} p99 {res['p99_abs_prob_diff']:.5f}; "
                f"macro AUROC original {m_o:.5f} cache {m_c:.5f} diff {m_c - m_o:+.5f}; max per-label AUROC diff "
                f"{res['max_abs_label_auroc_diff']:.5f}; ACCEPTED {res['accepted']}; original {s_o:.0f} s, cache "
                f"{s_c:.0f} s")
    return 0 if res["accepted"] else 3


def _predict_subset(models, tokenizer, ds, queries, device, batch_size, num_workers, sample):
    import torch
    from kadwrap.datasets import make_eval_loader
    from kadwrap.zeroshot import text_features
    image_encoder, text_encoder, tqn = models
    tf = text_features(text_encoder, tokenizer, queries, 256, device, True)
    outs, idx_all = [], []
    t0 = time.perf_counter()
    with torch.no_grad():
        for batch in make_eval_loader(ds, batch_size, num_workers):
            with torch.autocast("cuda", dtype=torch.float16, enabled=True):
                img_feats, _ = image_encoder(batch["image"].to(device, non_blocking=True))
                logits = tqn(img_feats, tf)
            lg = logits.float()
            outs.append((lg[..., 1] - lg[..., 0]).cpu())
            idx_all.append(batch["index"])
    idx = torch.cat(idx_all).numpy()
    assert np.array_equal(idx, sample), "subset order changed"
    return torch.cat(outs).numpy().astype(np.float64), time.perf_counter() - t0


def cmd_predict(a, log):
    import pandas as pd
    import torch
    import eval_calibration as ec
    from kadwrap.padchest import kad_padchest_queries
    queries = kad_padchest_queries()
    orig_csv, cache_csv = csv_paths()
    table = run_table()
    for name in a.runs:
        ckpt, src_dir, label = table[name]
        out_dir = eval_root() / name
        fname = "pred_padchest.npz" if a.source == "cache" else "pred_padchest_original.npz"
        if (out_dir / fname).exists() and not a.overwrite:
            log.summary(f"predict [{name}]: {fname} exists, skipped")
            continue
        os.makedirs(out_dir, exist_ok=True)
        with open(src_dir / "metrics.json", encoding="utf-8") as fh:
            src = json.load(fh)
        T = src["temperature"]["T"]
        device = torch.device("cuda")
        torch.cuda.reset_peak_memory_stats()
        models, tokenizer, info = ec.load_models(str(ckpt), device)
        if a.source == "cache":
            dd = {"csv": str(cache_csv), "label_start": 3, "queries": queries, "transform": "square",
                  "log_dir": P["padchest_logs"]}
            d, labels, secs = ec.predict_set(models, tokenizer, dd, device, a.batch_size, a.num_workers, log)
        else:
            do = pd.read_csv(orig_csv)
            labels = do.iloc[:, 3:].to_numpy(dtype=np.float32)
            ds = _original_dataset(do.iloc[:, 0].astype(str).tolist(), labels)
            d, secs = predict_dataset(models, tokenizer, ds, queries, device, a.batch_size, a.num_workers)
            labels = labels.astype(np.float64)
        np.savez(out_dir / fname, d=d.astype(np.float32), labels=labels.astype(np.int8), queries=np.array(queries),
                 uncertain=np.array(False))
        del models
        torch.cuda.empty_cache()
        if a.source == "cache":
            with np.load(out_dir / fname) as z:          # # metrics from the saved float32 arrays (as Task 15)
                d32, y8 = z["d"].astype(np.float64), z["labels"].astype(np.float64)
            res = {"model": name, "label": label, "checkpoint": str(ckpt), "checkpoint_epoch": info.get("epoch"),
                   "temperature": dict(src["temperature"], source=str(src_dir / "metrics.json")),
                   "sets": {"padchest": ec.set_metrics(y8, d32, queries, T)},
                   "seconds": secs, "gpu_peak_alloc_GiB": torch.cuda.max_memory_allocated() / 2 ** 30,
                   "created": datetime.datetime.now().isoformat(timespec="seconds")}
            write_json(out_dir / "metrics.json", res)
            m = res["sets"]["padchest"]["macro"]
            log.summary(f"predict [{name}] padchest: {len(d)} images, {m['labels']} labels, {secs:.0f} s "
                        f"({len(d) / secs:.0f} img/s); AUROC {m['auroc']:.4f} | ECE {m['ece']:.4f} -> T({T:.3f}) "
                        f"{m['ece_T']:.4f} | Brier {m['brier']:.4f} -> T {m['brier_T']:.4f} | AURC {m['aurc']:.4f}")
        else:
            y = labels
            au = [ec.auroc(y[:, k], ec.sigmoid(d[:, k])) for k in range(y.shape[1]) if y[:, k].min() != y[:, k].max()]
            log.summary(f"predict [{name}] padchest ORIGINAL images (KAD loading): {len(d)} images, {secs:.0f} s; "
                        f"macro AUROC {np.mean(au):.4f} over {len(au)} labels")
    return 0


# ============================== analysis ==============================

_W = {}


def _boot_init(arrays):
    _W.update(arrays)


def _boot_chunk(job):
    # # resamples lo..hi-1 of the SAME rng stream as task16_seed_analysis.bootstrap_p
    import task16_seed_analysis as ts
    lo, hi, n_boot, seed = job
    labels = _W["labels"]
    n = labels.shape[0]
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        if i < lo:
            continue
        if i >= hi:
            break
        out.append(ts.macro_p(idx, labels, _W["p_arm"], _W["pt_arm"], True)
                   - ts.macro_p(idx, labels, _W["p_base"], _W["pt_base"], True))
    return lo, np.array(out)


def bootstrap_p_parallel(labels, p_base, pt_base, p_arm, pt_arm, n_boot=1000, seed=0, procs=8):
    # # numerically identical to task16_seed_analysis.bootstrap_p(..., with_aurc=True), resamples split over processes
    import multiprocessing as mp
    import task16_seed_analysis as ts
    arrays = {"labels": labels, "p_base": p_base, "pt_base": pt_base, "p_arm": p_arm, "pt_arm": pt_arm}
    step = int(math.ceil(n_boot / procs))
    jobs = [(lo, min(lo + step, n_boot), n_boot, seed) for lo in range(0, n_boot, step)]
    diffs = np.empty((n_boot, len(ts.BOOT_KEYS)))
    with mp.Pool(min(procs, len(jobs)), initializer=_boot_init, initargs=(arrays,)) as pool:
        for lo, d in pool.imap_unordered(_boot_chunk, jobs):
            diffs[lo:lo + len(d)] = d
    full = np.arange(labels.shape[0])
    point = ts.macro_p(full, labels, p_arm, pt_arm, True) - ts.macro_p(full, labels, p_base, pt_base, True)
    out = {}
    for j, k in enumerate(ts.BOOT_KEYS):
        out[k] = {"point": float(point[j]), "mean": float(diffs[:, j].mean()),
                  "ci95": [float(np.percentile(diffs[:, j], 2.5)), float(np.percentile(diffs[:, j], 97.5))],
                  "share_below_0": float((diffs[:, j] < 0).mean())}
    return out


def _auc_chunk(job):
    import eval_calibration as ec
    lo, hi, n_boot, seed = job
    labels, p = _W["labels"], _W["p"]
    n, K = labels.shape
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        if i < lo:
            continue
        if i >= hi:
            break
        row = np.full(K, np.nan)
        for k in range(K):
            y = labels[idx, k]
            if y.min() != y.max():
                row[k] = ec.auroc(y, p[idx, k])
        out.append(row)
    return lo, np.array(out)


def auroc_bootstrap(labels, p, n_boot=1000, seed=0, procs=8):
    # # per-class AUROC on image resamples (nan where a class has one value in the resample)
    import multiprocessing as mp
    step = int(math.ceil(n_boot / procs))
    jobs = [(lo, min(lo + step, n_boot), n_boot, seed) for lo in range(0, n_boot, step)]
    per = np.empty((n_boot, labels.shape[1]))
    with mp.Pool(min(procs, len(jobs)), initializer=_boot_init, initargs=({"labels": labels, "p": p},)) as pool:
        for lo, d in pool.imap_unordered(_auc_chunk, jobs):
            per[lo:lo + len(d)] = d
    return per


def ci(v):
    v = np.asarray(v)
    v = v[np.isfinite(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def group_auroc(per_label, queries, cols):
    vals = [per_label[queries[k]]["auroc"] for k in cols if "skipped" not in per_label[queries[k]]]
    return float(np.mean(vals)) if vals else float("nan"), len(vals)


def cmd_analyze(a, log):
    import eval_calibration as ec
    import prior_shift_eval as pse
    import task16_seed_analysis as ts
    from sklearn.metrics import roc_auc_score
    from train_kad import QUERIES_41
    t_start = time.perf_counter()
    root = eval_root()
    table = run_table()
    M, D = {}, {}
    for name in table:
        with open(root / name / "metrics.json", encoding="utf-8") as fh:
            M[name] = json.load(fh)
        D[name] = ec.load_preds(root / name)["padchest"]
    labels = D["R0"]["labels"]
    queries = D["R0"]["queries"]
    for name in table:
        assert np.array_equal(D[name]["labels"], labels) and D[name]["queries"] == queries
    N, K = labels.shape
    mimic_q = list(QUERIES_41)
    seen = seen_mapping(queries, mimic_q)
    seen_cols = sorted(seen)
    unseen_cols = [k for k in range(K) if k not in seen]
    n_pos = labels.sum(axis=0).astype(int)
    big = [k for k in range(K) if n_pos[k] > 50]
    res = {"n_images": int(N), "n_labels": int(K), "seen_classes": [queries[k] for k in seen_cols],
           "n_seen": len(seen_cols), "n_unseen": len(unseen_cols), "classes_n_pos_gt_50": len(big),
           "n_boot": a.n_boot, "boot_seed": a.seed}
    log.summary(f"analyze: {N} images, {K} labels; seen classes (exact name or mapped) {len(seen_cols)}, unseen "
                f"{len(unseen_cols)}; classes with > 50 positives {len(big)}")

    # # ---------- R0 vs the paper ----------
    r0 = M["R0"]["sets"]["padchest"]["per_label"]
    p_r0 = ec.sigmoid(D["R0"]["d"])
    sk = [roc_auc_score(labels[:, k], p_r0[:, k]) for k in range(K)]          # # KAD's compute_AUCs
    ours = [r0[q]["auroc"] for q in queries]
    res["r0_sklearn_vs_ours_max_abs"] = float(np.max(np.abs(np.array(sk) - np.array(ours))))
    unseen_auc = np.array([r0[queries[k]]["auroc"] for k in unseen_cols])
    unseen_big = np.array([r0[queries[k]]["auroc"] for k in unseen_cols if n_pos[k] > 50])
    per_boot = auroc_bootstrap(labels, p_r0, a.n_boot, a.seed, a.procs)
    g = {"all": list(range(K)), "seen": seen_cols, "unseen": unseen_cols, "n_gt_50": big,
         "unseen_n_gt_50": [k for k in unseen_cols if n_pos[k] > 50]}
    r0res = {"macro_kad_compute_AUCs": float(np.mean(sk)), "groups": {}}
    for gname, cols in g.items():
        point = float(np.mean([sk[k] for k in cols]))
        boot = np.nanmean(per_boot[:, cols], axis=1)
        r0res["groups"][gname] = {"classes": len(cols), "macro_auroc": point, "ci95": ci(boot)}
    r0res["unseen_auc_ge_0.9"] = int((unseen_auc >= 0.9).sum())
    r0res["unseen_auc_ge_0.7"] = int((unseen_auc >= 0.7).sum())
    r0res["unseen_n_gt_50_auc_ge_0.9"] = int((unseen_big >= 0.9).sum())
    r0res["unseen_n_gt_50_auc_ge_0.7"] = int((unseen_big >= 0.7).sum())
    r0res["all_auc_ge_0.9"] = int((np.array(sk) >= 0.9).sum())
    r0res["all_auc_ge_0.7"] = int((np.array(sk) >= 0.7).sum())
    r0res["paper_classes"] = {}
    for q, (pv, plo, phi) in list(PAPER_CLASSES.items()) + [("pneumothorax", (float("nan"),) * 3)]:
        k = queries.index(q)
        r0res["paper_classes"][q] = {"ours": float(sk[k]), "ours_ci95": ci(per_boot[:, k]), "paper": pv,
                                     "paper_ci95": [plo, phi], "n_pos": int(n_pos[k])}
    keep = N - (N % KAD_BATCH)                                                 # # KAD drop_last=True
    sk_dl = [roc_auc_score(labels[:keep, k], p_r0[:keep, k]) if labels[:keep, k].min() != labels[:keep, k].max()
             else float("nan") for k in range(K)]
    r0res["drop_last"] = {"images": int(keep), "dropped": int(N - keep), "macro_auroc": float(np.nanmean(sk_dl)),
                          "classes": int(np.isfinite(sk_dl).sum())}
    orig = root / "R0" / "pred_padchest_original.npz"
    if orig.is_file():
        with np.load(orig) as z:
            d_or = z["d"].astype(np.float64)
        p_or = ec.sigmoid(d_or)
        sk_or = [roc_auc_score(labels[:, k], p_or[:, k]) for k in range(K)]
        r0res["original_images"] = {"macro_auroc": float(np.mean(sk_or)),
                                    "seen": float(np.mean([sk_or[k] for k in seen_cols])),
                                    "unseen": float(np.mean([sk_or[k] for k in unseen_cols])),
                                    "max_abs_prob_diff_vs_cache": float(np.abs(p_or - p_r0).max()),
                                    "mean_abs_prob_diff_vs_cache": float(np.abs(p_or - p_r0).mean())}
    res["r0"] = r0res
    gr = r0res["groups"]
    log.summary(f"R0: macro AUROC all {gr['all']['macro_auroc']:.4f} {gr['all']['ci95']} | seen {len(seen_cols)} "
                f"{gr['seen']['macro_auroc']:.4f} | unseen {len(unseen_cols)} {gr['unseen']['macro_auroc']:.4f} | "
                f"n>50 ({len(big)}) {gr['n_gt_50']['macro_auroc']:.4f}; unseen AUC>=0.9 {r0res['unseen_auc_ge_0.9']}, "
                f">=0.7 {r0res['unseen_auc_ge_0.7']} (paper 31 / 111 of 177); sklearn check "
                f"{res['r0_sklearn_vs_ours_max_abs']:.1e}; drop_last macro {r0res['drop_last']['macro_auroc']:.4f}")
    log.summary("R0 paper classes: " + "; ".join(f"{q} {v['ours']:.3f} (paper {v['paper']:.3f})"
                                                 for q, v in r0res["paper_classes"].items()))

    # # ---------- table of all runs ----------
    T = {name: M[name]["temperature"]["T"] for name in table}
    lab = {name: table[name][2] for name in table}
    res["runs"] = {lab[n]: {"folder": str(root / n), "T": T[n]} for n in table}
    res["table"] = {}
    for name in table:
        mac = M[name]["sets"]["padchest"]["macro"]
        per = M[name]["sets"]["padchest"]["per_label"]
        row = {k: mac[k] for k in ts.TABLE_KEYS}
        row["auroc_seen"], _ = group_auroc(per, queries, seen_cols)
        row["auroc_unseen"], _ = group_auroc(per, queries, unseen_cols)
        row["labels"] = mac["labels"]
        res["table"][lab[name]] = row
    preds = {lab[n]: D[n] for n in table}

    def pp(lbl):
        d = preds[lbl]["d"]
        n = [k for k in table if lab[k] == lbl][0]
        return ec.sigmoid(d), ec.sigmoid(d / T[n])

    ens = {}
    for arm in ("A", "C"):
        ps = [pp(f"{arm} s{sd}") for sd in SEEDS]
        ens[arm] = (np.mean([x[0] for x in ps], axis=0), np.mean([x[1] for x in ps], axis=0))
        row = ts.macro_full(labels, *ens[arm])
        for gname, cols in (("auroc_seen", seen_cols), ("auroc_unseen", unseen_cols)):
            row[gname] = float(np.mean([ec.auroc(labels[:, k], ens[arm][0][:, k]) for k in cols
                                        if labels[:, k].min() != labels[:, k].max()]))
        res["table"][f"{arm} ens"] = row
    for lbl, row in res["table"].items():
        log.summary(f"table {lbl}: AUROC {row['auroc']:.4f} (seen {row['auroc_seen']:.4f}, unseen "
                    f"{row['auroc_unseen']:.4f}) | ECE {row['ece']:.4f} -> T {row['ece_T']:.4f} | Brier "
                    f"{row['brier']:.4f} -> T {row['brier_T']:.4f} | AURC {row['aurc']:.4f}")

    # # ---------- seed-paired differences ----------
    res["seed_stats"] = {arm: {m: ts.seed_stats([res["table"][f"{arm} s{sd}"][m] for sd in SEEDS])
                               for m in list(ts.TABLE_KEYS) + ["auroc_seen", "auroc_unseen"]} for arm in ("A", "C")}
    res["paired_diff"] = {m: ts.sign_consistency(np.array([res["table"][f"C s{sd}"][m] - res["table"][f"A s{sd}"][m]
                                                           for sd in SEEDS]))
                          for m in list(ts.TABLE_KEYS) + ["auroc_seen", "auroc_unseen"]}
    res["c03_minus_a_s0"] = {m: res["table"]["C03 s0"][m] - res["table"]["A s0"][m]
                             for m in list(ts.TABLE_KEYS) + ["auroc_seen", "auroc_unseen"]}
    pdf = res["paired_diff"]
    log.summary(f"C-A per seed: AUROC {pdf['auroc']['diffs']} same sign {pdf['auroc']['same_sign_all']}; ECE "
                f"{pdf['ece']['diffs']}; ECE_T {pdf['ece_T']['diffs']}; Brier {pdf['brier']['diffs']}; AURC "
                f"{pdf['aurc']['diffs']}")

    # # ---------- check: the parallel bootstrap reproduces Task 16 (CheXpert test, C - A seed 0) exactly ----------
    t16 = json.load(open(Path(P["kad_runs"]) / "task16_eval" / "task16_analysis.json", encoding="utf-8"))
    pa_ = ec.load_preds(Path(P["kad_runs"]) / "task15_eval" / "A")["chexpert_test"]
    pc_ = ec.load_preds(Path(P["kad_runs"]) / "task15_eval" / "C")["chexpert_test"]
    chk = bootstrap_p_parallel(pa_["labels"], ec.sigmoid(pa_["d"]), ec.sigmoid(pa_["d"] / T["A"]),
                               ec.sigmoid(pc_["d"]), ec.sigmoid(pc_["d"] / T["C"]), a.n_boot, a.seed, a.procs)
    old = t16["bootstrap_per_seed"]["C-A s0/chexpert_test"]
    dev = max(max(abs(old[k][f] - chk[k][f]) for f in ("point", "mean", "share_below_0")) for k in old)
    dev = max(dev, max(abs(old[k]["ci95"][j] - chk[k]["ci95"][j]) for k in old for j in (0, 1)))
    res["check_parallel_bootstrap_reproduces_task16"] = dev
    log.summary(f"check: parallel bootstrap vs Task 16 JSON (C-A s0, chexpert_test): max abs difference {dev:.2e}")
    if not dev <= 1e-12:
        raise AssertionError("parallel bootstrap does not reproduce Task 16")

    # # ---------- bootstraps ----------
    res["bootstrap"] = {}

    def boot(key, base, arm):
        t0 = time.perf_counter()
        r = bootstrap_p_parallel(labels, *base, *arm, a.n_boot, a.seed, a.procs)
        res["bootstrap"][key] = r
        log.summary(f"bootstrap {key}: {pse.boot_line(r)} ({time.perf_counter() - t0:.0f} s)")

    for sd in SEEDS:
        boot(f"C-A s{sd}/padchest", pp(f"A s{sd}"), pp(f"C s{sd}"))
    boot("C-A ensemble/padchest", ens["A"], ens["C"])
    boot("C03-A s0/padchest", pp("A s0"), pp("C03 s0"))

    # # ---------- Task 17 V1 (EM prior adaptation) on the matched (seen) classes ----------
    res["v1"] = {"matched_classes": {queries[k]: mimic_q[j] for k, j in seen.items()}, "models": {}}
    mimic = {}
    for name in table:
        n, (_, src_dir, lbl) = name, table[name]
        if lbl.startswith(("A ", "C ")):
            pm = ec.load_preds(src_dir)["mimic_test"]
            assert pm["queries"] == mimic_q
            mimic[lbl] = ec.sigmoid(pm["d"])
    for arm in ("A", "C"):
        mimic[f"{arm} ens"] = np.mean([mimic[f"{arm} s{sd}"] for sd in SEEDS], axis=0)
    for lbl in [f"{arm} s{sd}" for arm in ("A", "C") for sd in SEEDS] + ["A ens", "C ens"]:
        if lbl.endswith("ens"):
            p0 = ens[lbl[0]][0]
            z = pse.logit(p0)
        else:
            z = preds[lbl]["d"]
            p0 = ec.sigmoid(z)
        pi_s = mimic[lbl].mean(axis=0)
        p1 = p0.copy()
        em = {}
        for k, j in seen.items():
            pt, it, okc = pse.em_prior(z[:, k], float(pi_s[j]))
            p1[:, k] = ec.sigmoid(z[:, k] + pse.prior_shift_logit(float(pi_s[j]), pt))
            em[queries[k]] = {"pi_s": float(pi_s[j]), "pi_t_em": pt, "true_prev": float(labels[:, k].mean()),
                              "iterations": it, "converged": okc}
        _, m0 = pse.set_point(labels, p0, seen_cols)
        _, m1 = pse.set_point(labels, p1, seen_cols)
        res["v1"]["models"][lbl] = {"V0": m0, "V1": m1, "em": em,
                                    "em_abs_err_mean": float(np.mean([abs(e["pi_t_em"] - e["true_prev"])
                                                                      for e in em.values()])),
                                    "pi_s_abs_err_mean": float(np.mean([abs(e["pi_s"] - e["true_prev"])
                                                                        for e in em.values()])),
                                    "not_converged": int(sum(not e["converged"] for e in em.values()))}
        log.summary(f"V1 {lbl} ({m0['labels']} matched classes): ECE {m0['ece']:.4f} -> {m1['ece']:.4f} | Brier "
                    f"{m0['brier']:.4f} -> {m1['brier']:.4f} | AUROC {m0['auroc']:.4f} -> {m1['auroc']:.4f}")
    out = root / "task18_analysis.json"
    write_json(out, res)
    log.summary(f"written {out.name}; {(time.perf_counter() - t_start) / 60:.1f} min")
    return 0


# ============================== main ==============================

def main():
    ap = argparse.ArgumentParser(description="Task 18 PadChest (aggregates only on the console).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("verify", "build-csv", "cache", "equiv", "predict", "analyze"):
        s = sub.add_parser(name)
        s.add_argument("--plan", default=P["padchest_subset_plan"])
        s.add_argument("--images", default=P["padchest_images_subset"])
        s.add_argument("--log-dir", default=P["physionet_logs"] if name == "analyze" else P["padchest_logs"])
        if name == "build-csv":
            s.add_argument("--overwrite", action="store_true")
        if name == "cache":
            s.add_argument("--workers", type=int, default=6)
            s.add_argument("--limit", type=int, default=0)
        if name in ("equiv", "predict"):
            s.add_argument("--batch-size", type=int, default=64)
            s.add_argument("--num-workers", type=int, default=6)
        if name == "equiv":
            s.add_argument("--n", type=int, default=N_EQUIV)
            s.add_argument("--seed", type=int, default=0)
            s.add_argument("--save-preds", action="store_true")
        if name == "predict":
            s.add_argument("--runs", nargs="+", default=list(run_table()))
            s.add_argument("--source", choices=("cache", "original"), default="cache")
            s.add_argument("--overwrite", action="store_true")
        if name == "analyze":
            s.add_argument("--n-boot", type=int, default=1000)
            s.add_argument("--seed", type=int, default=0)
            s.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    for p in (str(eval_root()), str(derived_dir()), str(cache_dir())):
        if is_inside(p, REPO_ROOT) or is_inside(p, P["physionet"]):
            print("SUMMARY REFUSED: output folders must be outside the repository and the PhysioNet folder")
            return 1
    log = Log(a.log_dir, a.cmd.replace("-", "_"))
    log.summary(f"full log: {log.path}")
    old = sys.stdout, sys.stderr
    sys.stdout = sys.stderr = log.fh                 # # everything else (warnings, tqdm, libraries) to the log only
    try:
        return {"verify": cmd_verify, "build-csv": cmd_build_csv, "cache": cmd_cache, "equiv": cmd_equiv,
                "predict": cmd_predict, "analyze": cmd_analyze}[a.cmd](a, log)
    except BaseException as err:  # noqa: BLE001
        log.info(traceback.format_exc())
        log.summary(f"FAILED {type(err).__name__} (traceback in the log file only)")
        return 1
    finally:
        sys.stdout, sys.stderr = old
        log.fh.close()


if __name__ == "__main__":
    sys.exit(main())
