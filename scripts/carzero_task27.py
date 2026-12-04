# Task 27: CARZero (Lai et al., CVPR 2024) as a second zero-shot model. Inference part; runs in .venv-carzero.
#
# CARZero's public code (<PROJECT_ROOT>\external_code\CARZero, commit fa4e09cd) is imported read-only and never modified.
# Weights: <MODELS_ROOT>\carzero (CARZero_best_model.ckpt from the README's Google Drive link; the text model
# Laihaoran/BioClinicalMPBERT from Hugging Face). They were trained on MIMIC-CXR: never copy or publish them.
#
# Subcommands
#   setup      SHA256 of every downloaded weight file, package versions, GPU -> <runs>\carzero\setup.json
#   check      model load; CARZero's own process_img against our DataLoader pipeline (same tensors); query-set and
#              batch-size independence of the scores (CARZero's fusion module has no self-attention across queries)
#   predict    CARZero scores on our sets (same images, same order as the KAD predictions; CARZero's prompts and
#              preprocessing): NIH test / val5000, CheXpert test / val, PadChest (39,053), ChestX-Det10 test, Open-I
#              (7,470), MIMIC official test (every site's prompts, for pi_s)
#   reproduce  CARZero's protocol: its image lists, labels, prompts and its OWN evaluation functions (inference.py)
#
# Model path (identical to CARZero.load_CARZero + dqn_shot_classification -> get_dqn_similarities):
#   cv2.imread(path, 0) -> _resize_img(256, aspect kept, zero padding) -> RGB -> CenterCrop(224) -> ToTensor ->
#   Normalize(0.4978, 0.2449); text: process_class_prompts; score = (i2t_cls + t2i_cls) / 2 (fp32).
#   Two changes, both outside CARZero's files: (1) the checkpoint and the BERT folder are given as local paths;
#   (2) transformer_backbones.load_weight (the M3AE initialisation file that the ViT constructor reads) is skipped,
#   because every weight is then overwritten by the CARZero checkpoint with load_state_dict(strict=True).
#   Probability for the calibration analysis: p = sigmoid(score). CARZero's zero-shot evaluation uses the raw score
#   (AUROC only); the only per-class probability in its code is torch.sigmoid of this fusion-module output
#   (CARZero.py get_query_similarities). The score is a logit trained with a batch-wise InfoNCE loss.
#
# DATA PROTECTION: console = SUMMARY lines with aggregates only. Full log (stdout + stderr, also CARZero's prints) goes
# to <physionet>\_logs (MIMIC is read). Per-image arrays only under <runs>\carzero. No file name, ID or report text is
# printed or written into the repository.
#
# Usage: .venv-carzero\Scripts\python.exe -I scripts\carzero_task27.py {setup|check|predict|reproduce} [options]
import argparse
import contextlib
import datetime
import hashlib
import io
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(1, str(Path(__file__).resolve().parent))
import kadwrap  # noqa: E402,F401  (first: offline env)
import numpy as np  # noqa: E402

from kadwrap.paths import P, REPO_ROOT, is_inside  # noqa: E402

CZ_REPO = Path(P["project"]) / "external_code" / "CARZero"
CZ_MODELS = Path(P["models"]) / "carzero"
CZ_CKPT = CZ_MODELS / "CARZero_best_model.ckpt"
CZ_BERT = CZ_MODELS / "BioClinicalMPBERT"
CZ_LISTS = Path(P["external"]) / "carzero_dataset"
SOURCES = {"CARZero_best_model.ckpt": "https://drive.google.com/file/d/1kYF-k5otW5DHwz1En5d_ScV3zu2E27Ch (README link)",
           "BioClinicalMPBERT": "https://huggingface.co/Laihaoran/BioClinicalMPBERT",
           "code": "https://github.com/laihaoran/CARZero",
           "Dataset lists": "https://drive.google.com/drive/folders/1Oubkx6ZQqmK5bTwVXhReHDyhz3Ms1vzF (README link)"}
sys.path.insert(0, str(CZ_REPO))          # # CARZero package and its inference.py / utils.py
SETS = ("nih_test", "nih_val5000", "chexpert_test", "chexpert_val", "padchest", "chestxdet10_test", "openi",
        "mimic_test")
PROMPT_FILES = {"nih": "ChestXray14/chestxray14_test_text.json", "chexpert": "Chexpert/chexpert5_test_text.json",
                "det10": "ChestXDet10/chestXDet10_test_text.json", "openi": "OpenI/openi_multi_label_text.json",
                "padchest": "PadChest/padchest_multi_label_text.json"}
NORMAL_PROMPT = "There is Normal"        # # PadChest 'normal' has no CARZero prompt: CARZero's template on the name


def out_root():
    return Path(P["runs"]) / "carzero"


def check_out(path):
    if not is_inside(path, out_root()) or is_inside(path, REPO_ROOT):
        raise ValueError("refusing to write outside <runs>\\carzero")


def write_json(path, obj):
    check_out(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, default=float)


def save_npz(path, **arrays):
    check_out(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, **arrays)


class Log:
    # # all stdout / stderr (CARZero prints, warnings) -> log file; console only SUMMARY lines
    def __init__(self, tag):
        d = Path(P["physionet_logs"])
        os.makedirs(d, exist_ok=True)
        self.path = d / f"task27_{tag}_{datetime.datetime.now():%Y%m%d_%H%M%S}.log"
        self.fh = open(self.path, "a", encoding="utf-8", buffering=1)
        sys.stdout = self.fh
        sys.stderr = self.fh

    def info(self, msg):
        self.fh.write(f"{datetime.datetime.now():%H:%M:%S} {msg}\n")

    def summary(self, msg):
        self.info("SUMMARY " + msg)
        print(f"SUMMARY {msg}", file=sys.__stdout__, flush=True)


# ============================== prompts and lists ==============================

def cz_prompts(site):
    with open(CZ_LISTS / PROMPT_FILES[site], encoding="utf-8") as fh:
        d = json.load(fh)
    return [v[0] for v in d.values()]          # # one prompt per class, json key order (= CARZero's column order)


def padchest_cz_classes():
    # # CARZero's PadChest class order (inference.tripple_padchest_rusult_merge): sorted unique labels of
    # # manual_image.json, 'normal' removed; prompt j of the text json belongs to class j
    with open(CZ_LISTS / "PadChest" / "manual_image.json", encoding="utf-8") as fh:
        data = json.load(fh)
    label = []
    for k in data.keys():
        label += data[k]
    uniq = list(set(label))
    s = sorted(uniq, key=lambda x: (x, label.index(x)))
    s.remove("normal")
    return s


def padchest_prompt_map(q193):
    # # our 193 PadChest classes -> CARZero prompt (by class name); 'normal' -> NORMAL_PROMPT
    cls = padchest_cz_classes()
    pr = cz_prompts("padchest")
    assert len(cls) == len(pr) == 192
    agree = sum(p.lower() == ("there is " + c).lower() for c, p in zip(cls, pr))
    out = []
    for q in q193:
        out.append(NORMAL_PROMPT if q == "normal" else pr[cls.index(q)])
    return out, {"classes_cz": len(cls), "prompt_text_equals_there_is_class": agree,
                 "ours_mapped": sum(q in cls for q in q193), "ours_without_prompt": [q for q in q193 if q not in cls]}


def site_prompts(q193):
    pad, _ = padchest_prompt_map(q193)
    return {"nih": cz_prompts("nih"), "chexpert": cz_prompts("chexpert"), "det10": cz_prompts("det10"),
            "openi": cz_prompts("openi"), "padchest": pad}


def our_sets():
    # # name -> (image paths, labels (N, K) float32, label names); same files / order as the KAD prediction sets
    import types
    import pandas as pd
    if "train_kad" not in sys.modules:
        # # eval_sets imports train_kad only for the 41 MIMIC KAD queries (not used here: CARZero prompts); the real
        # # module needs numpy 2 (kadwrap.checkpoint), which CARZero's numpy 1.26 venv does not have
        stub = types.ModuleType("train_kad")
        stub.QUERIES_41 = []
        sys.modules["train_kad"] = stub
    import eval_calibration as ec
    import openi_task22 as o22
    import padchest_task18 as t18
    import site_calibration_task21 as sc
    out = {}
    mimic_csv = os.path.join(P["kad_build"], "v2_testsplit", "fg_radgraph_metric.csv")
    for s, d in ec.eval_sets(mimic_csv).items():
        df = pd.read_csv(d["csv"])
        sel = df.iloc[:, list(d["label_cols"])] if "label_cols" in d else df.iloc[:, d["label_start"]:]
        out[s] = (df.iloc[:, 0].astype(str).tolist(), sel.to_numpy(dtype=np.float32), list(sel.columns))
    df = pd.read_csv(t18.csv_paths()[0])                       # # PadChest originals (Task 18 / 20 label CSV)
    out["padchest"] = (df.iloc[:, 0].astype(str).tolist(), df.iloc[:, 3:].to_numpy(dtype=np.float32),
                       list(df.columns[3:]))
    df = pd.read_csv(o22.label_csv())
    out["openi"] = (df.iloc[:, 0].astype(str).tolist(), df.iloc[:, 3:].to_numpy(dtype=np.float32),
                    list(df.columns[3:]))
    classes, _ = sc.det10_config()
    with open(P["chestx_det10_test_json"], encoding="utf-8") as fh:
        entries = json.load(fh)
    lab = np.zeros((len(entries), len(classes)), dtype=np.float32)
    for r, e in enumerate(entries):
        for s_ in e.get("syms", []):
            lab[r, classes.index(s_)] = 1.0
    out["chestxdet10_test"] = ([os.path.join(P["chestx_det10_images"], e["file_name"]) for e in entries], lab,
                               list(classes))
    return out


def set_prompts(name, sp):
    if name in ("nih_test",):
        return sp["nih"]
    if name == "nih_val5000":
        return sp["nih"] + sp["det10"]                 # # NIH classes + the ChestX-Det10 pool queries
    if name.startswith("chexpert"):
        return sp["chexpert"]
    if name == "padchest":
        return sp["padchest"]
    if name == "chestxdet10_test":
        return sp["det10"]
    if name == "openi":
        return sp["openi"]
    if name == "mimic_test":
        u = []
        for k in ("nih", "chexpert", "det10", "openi", "padchest"):
            u += [p for p in sp[k] if p not in u]
        return u
    raise KeyError(name)


# ============================== model ==============================

def load_model(device):
    import torch
    import CARZero
    from CARZero.models import transformer_backbones as tb
    tb.load_weight = lambda model, path: model     # # M3AE init skipped: all weights come from the strict load below
    ckpt = torch.load(str(CZ_CKPT), map_location="cpu", weights_only=False)
    cfg = ckpt["hyper_parameters"]
    cfg.model.text.bert_type = str(CZ_BERT)
    model = CARZero.builder.build_CARZero_dqn_wo_self_atten_mlp_gl_model(cfg).to(device)
    mw = model.state_dict()
    fixed = {}
    for k, v in ckpt["state_dict"].items():          # # = CARZero.load_CARZero
        nk = k.split("CARZero.")[-1]
        if nk in mw:
            fixed[nk] = v
    model.load_state_dict(fixed, strict=True)
    model.eval()
    info = {"ckpt_tensors": len(ckpt["state_dict"]), "loaded_tensors": len(fixed), "model_tensors": len(mw),
            "params_M": sum(p.numel() for p in model.parameters()) / 1e6, "epoch": ckpt.get("epoch"),
            "imsize": int(cfg.data.image.imsize), "crop": int(cfg.transforms.random_crop.crop_size),
            "norm": str(cfg.transforms.norm), "word_num": int(cfg.data.text.word_num)}
    del ckpt
    return model, cfg, info


class CZImages:
    # # torch Dataset (duck-typed): CARZero's process_img per image (cv2 grey read, _resize_img, RGB, test transform)
    def __init__(self, paths, cfg, log_dir):
        import CARZero
        self.paths = list(paths)
        self.imsize = int(cfg.data.image.imsize)
        self.transform = CARZero.builder.build_transformation(cfg, split="test")
        self.log_dir = str(log_dir)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        import cv2
        import torch
        from PIL import Image
        from CARZero.models.CARZero_model_dqn_wo_self_atten_gl_mlp import CARZeroDQNWOSAGLMLP
        try:
            x = cv2.imread(str(self.paths[i]), 0)
            if x is None:
                raise IOError("cv2.imread returned None")
            x = CARZeroDQNWOSAGLMLP._resize_img(None, x, self.imsize)
            img = self.transform(Image.fromarray(x).convert("RGB"))
        except Exception as err:  # noqa: BLE001
            try:
                with open(os.path.join(self.log_dir, "task27_load_failures.log"), "a", encoding="utf-8") as fh:
                    fh.write(f"{datetime.datetime.now().isoformat()}\tindex={i}\t{self.paths[i]}\t{err!r}\n")
            except Exception:  # noqa: BLE001
                pass
            raise RuntimeError(f"sample index {i} could not be loaded ({type(err).__name__})") from None
        return {"index": i, "image": torch.as_tensor(img)}


def text_batch(model, prompts, device):
    # # = dqn_shot_classification: process_class_prompts, then the class texts concatenated in order
    import torch
    proc = model.process_class_prompts({str(i): [p] for i, p in enumerate(prompts)}, device)
    ids, am, tt = [], [], []
    for _, t in proc.items():
        ids.append(t["caption_ids"])
        am.append(t["attention_mask"])
        tt.append(t["token_type_ids"])
    return {"caption_ids": torch.cat(ids, 0), "attention_mask": torch.cat(am, 0), "token_type_ids": torch.cat(tt, 0)}


def score_paths(model, cfg, paths, prompts, device, batch_size, num_workers, log=None, tag=""):
    import torch
    import CARZero
    from torch.utils.data import DataLoader
    ds = CZImages(paths, cfg, P["physionet_logs"])
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=num_workers,
                        pin_memory=True, persistent_workers=False)
    tb_ = text_batch(model, prompts, device)
    out, idx = [], []
    t0 = time.perf_counter()
    last = t0
    for b in loader:
        out.append(CARZero.get_dqn_similarities(model, b["image"].to(device, non_blocking=True), tb_))
        idx.append(b["index"].numpy())
        if log is not None and time.perf_counter() - last > 120:
            last = time.perf_counter()
            log.info(f"{tag}: {sum(len(x) for x in idx)} / {len(ds)} images, {time.perf_counter() - t0:.0f} s")
    idx = np.concatenate(idx)
    assert np.array_equal(idx, np.arange(len(ds))), "not every image was scored in order"
    return np.concatenate(out, 0).astype(np.float64), time.perf_counter() - t0


# ============================== subcommands ==============================

def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def cmd_setup(a, log):
    import subprocess
    import torch
    import transformers
    files = {CZ_CKPT.name: CZ_CKPT}
    for f in sorted(CZ_BERT.glob("*")):
        if f.is_file():
            files["BioClinicalMPBERT/" + f.name] = f
    res = {"sources": SOURCES, "files": {}, "versions": {}}
    for n, f in files.items():
        res["files"][n] = {"bytes": f.stat().st_size, "sha256": sha256(f)}
        log.summary(f"setup: {n} {f.stat().st_size} bytes sha256 {res['files'][n]['sha256']}")
    git = subprocess.run(["git", "-C", str(CZ_REPO), "log", "-1", "--format=%H %ad"], capture_output=True, text=True)
    res["code_commit"] = git.stdout.strip()
    import numpy
    import timm
    import open_clip
    import cv2
    res["versions"] = {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda,
                       "transformers": transformers.__version__, "numpy": numpy.__version__,
                       "timm": timm.__version__, "open_clip": __import__("open_clip.version").version.__version__, "opencv": cv2.__version__,
                       "gpu": torch.cuda.get_device_name(0)}
    res["hf_revision"] = "2adba20d38398369a0ed9c746e3a06e8ecf44726"
    write_json(out_root() / "setup.json", res)
    log.summary(f"setup: code commit {res['code_commit']}; versions {json.dumps(res['versions'])}")
    return 0


def cmd_check(a, log):
    import torch
    import CARZero
    device = torch.device("cuda")
    t0 = time.perf_counter()
    model, cfg, info = load_model(device)
    log.summary(f"check: model loaded in {time.perf_counter() - t0:.0f} s: {json.dumps(info)}")
    sets = our_sets()
    paths = sets["nih_val5000"][0][:48] + sets["chexpert_test"][0][:8] + sets["openi"][0][:8]
    # # 1) our DataLoader pipeline = CARZero's own process_img
    ds = CZImages(paths, cfg, P["physionet_logs"])
    mine = torch.stack([ds[i]["image"] for i in range(len(paths))])
    theirs = model.process_img(paths, "cpu")
    d_img = float((mine - theirs).abs().max())
    sp = site_prompts(sets["padchest"][2])
    nih = sp["nih"]
    big = set_prompts("mimic_test", sp)
    imgs = mine.to(device)
    with torch.no_grad():
        s_nih = CARZero.get_dqn_similarities(model, imgs, text_batch(model, nih, device))
        s_big = CARZero.get_dqn_similarities(model, imgs, text_batch(model, big, device))
        s_bs = np.concatenate([CARZero.get_dqn_similarities(model, imgs[i:i + 8], text_batch(model, nih, device))
                               for i in range(0, len(paths), 8)])
        s_rep = CARZero.dqn_shot_classification(model, imgs, model.process_class_prompts(
            {str(i): [p] for i, p in enumerate(nih)}, device)).values
    cols = [big.index(p) for p in nih]
    res = {"model": info, "max_abs_image_tensor_diff_vs_process_img": d_img,
           "max_abs_score_diff_query_set_14_vs_%d" % len(big): float(np.abs(s_nih - s_big[:, cols]).max()),
           "max_abs_score_diff_batch_64_vs_8": float(np.abs(s_nih - s_bs).max()),
           "max_abs_score_diff_vs_dqn_shot_classification": float(np.abs(s_nih - s_rep).max()),
           "score_range_nih_sample": [float(s_nih.min()), float(s_nih.max())],
           "mean_sigmoid_nih_sample": float((1 / (1 + np.exp(-s_nih))).mean()),
           "padchest_prompt_map": padchest_prompt_map(sets["padchest"][2])[1],
           "n_prompts_union": len(big)}
    write_json(out_root() / "check.json", res)
    log.summary("check: " + json.dumps({k: v for k, v in res.items() if k != "model"}))
    return 0


def cmd_predict(a, log):
    import torch
    device = torch.device("cuda")
    sets = our_sets()
    sp = site_prompts(sets["padchest"][2])
    model, cfg, info = load_model(device)
    for name in a.sets:
        f = out_root() / "preds" / f"pred_{name}.npz"
        if f.is_file() and not a.overwrite:
            log.summary(f"predict {name}: exists, skipped")
            continue
        paths, lab, names = sets[name]
        prompts = set_prompts(name, sp)
        d, sec = score_paths(model, cfg, paths, prompts, device, a.batch_size, a.num_workers, log, name)
        save_npz(f, d=d.astype(np.float32), labels=lab.astype(np.float32), queries=np.array(prompts),
                 label_names=np.array(names))
        p = 1 / (1 + np.exp(-d))
        log.summary(f"predict {name}: {len(paths)} images x {len(prompts)} prompts in {sec / 60:.1f} min "
                    f"({len(paths) / sec:.0f} img/s); score mean {d.mean():.3f} [min {d.min():.2f}, max {d.max():.2f}]"
                    f"; mean sigmoid {p.mean():.4f}")
        torch.cuda.empty_cache()
    return 0


def _key(p, n):
    return "/".join(str(p).replace("\\", "/").split("/")[-n:]).lower()


def _openi_norm(name):
    # # CARZero's file drops an inner "_<n>" after "CXR<id>" in 2 names (Task 22); compare without it
    return re.sub(r"^(cxr\d+)_\d+(_im-)", r"\1\2", name.lower())


def cmd_reproduce(a, log):
    import pandas as pd
    import torch
    sets = our_sets()
    q193 = sets["padchest"][2]
    sp = site_prompts(q193)
    rd = out_root() / "reproduce"
    os.makedirs(rd, exist_ok=True)
    check_out(rd / "x")
    lst = {n: pd.read_csv(CZ_LISTS / f)["Path"].astype(str).tolist() for n, f in
           [("nih", "ChestXray14/chestxray14_test_image.csv"), ("chexpert", "Chexpert/chexpert5_test_image.csv"),
            ("padchest", "PadChest/padchest_multi_label_image.csv"),
            ("det10", "ChestXDet10/chestXDet10_test_image.csv"), ("openi", "OpenI/openi_multi_label_image.csv")]}
    info = {}
    scores = {}
    # # NIH: CARZero's 22,433-image list is not our official split -> score it (images by file name)
    f_nih = rd / "scores_nih_carzero_list.npz"
    if f_nih.is_file():
        with np.load(f_nih) as z:
            scores["nih"] = z["d"].astype(np.float64)
    else:
        idx = {fn.lower(): os.path.join(P["nih_images"], fn) for fn in os.listdir(P["nih_images"])}
        paths = [idx.get(_key(x, 1)) for x in lst["nih"]]
        info["nih_found"] = sum(p is not None for p in paths)
        assert all(p is not None for p in paths), "NIH images missing"
        device = torch.device("cuda")
        model, cfg, _ = load_model(device)
        d, sec = score_paths(model, cfg, paths, sp["nih"], device, a.batch_size, a.num_workers, log, "nih list")
        save_npz(f_nih, d=d.astype(np.float32))
        scores["nih"] = d.astype(np.float32).astype(np.float64)
        info["nih_seconds"] = sec
        del model
    # # the other sites: the same images were scored in `predict` with the same prompts -> map rows (and columns)

    def pred(s):
        with np.load(out_root() / "preds" / f"pred_{s}.npz") as z:
            return z["d"].astype(np.float64), [str(q) for q in z["queries"]]

    for site, s, n in (("chexpert", "chexpert_test", 3), ("det10", "chestxdet10_test", 1), ("padchest", "padchest", 1),
                       ("openi", "openi", 1)):
        d, q = pred(s)
        norm = _openi_norm if site == "openi" else (lambda x: x)
        pos = {norm(_key(p, n)): i for i, p in enumerate(sets[s][0])}
        rows = [pos.get(norm(_key(x, n))) for x in lst[site]]
        info[f"{site}_rows_matched"] = sum(r is not None for r in rows)
        assert all(r is not None for r in rows), f"{site}: CARZero images not found in our set"
        cz = cz_prompts(site)
        cols = [q.index(p) for p in cz]
        scores[site] = d[np.array(rows)][:, cols]
    # # CARZero's own evaluation functions (inference.py), output captured into the log
    import inference as czi
    lab_files = {"openi": ("tripple_openi_rusult_merge", CZ_LISTS / "OpenI" / "custom.csv"),
                 "padchest": ("tripple_padchest_rusult_merge", CZ_LISTS / "PadChest" / "manual_image.json"),
                 "nih": ("triple_Chexpert14_result", CZ_LISTS / "ChestXray14" / "test_list.txt"),
                 "chexpert": ("triple_Chexpert5_result", CZ_LISTS / "Chexpert" / "test_labels.csv"),
                 "det10": ("triple_ChestXDet10_result", CZ_LISTS / "ChestXDet10" / "test.json")}
    res = {"info": info, "sites": {}}
    for site, (fn, lf) in lab_files.items():
        csv = rd / f"{site}.csv"
        check_out(csv)
        cz = cz_prompts(site)
        pd.DataFrame(scores[site], columns=[str(i) for i in range(len(cz))]).to_csv(csv, index=False)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            getattr(czi, fn)(str(csv), str(lf))
        txt = buf.getvalue()
        log.info(f"--- CARZero evaluation output, {site} ---\n{txt}")
        r = {"images": int(scores[site].shape[0]), "classes": int(scores[site].shape[1])}
        for lab_, pat in (("total_auc", r"Total AUC: ([0-9.]+)"), ("padchest20_auc", r"Padhcest20 AUROC: ([0-9.]+)"),
                          ("head_auc", r"Head AUC: ([0-9.]+)"), ("tail_auc", r"Tail AUC: ([0-9.]+)")):
            m = re.search(pat, txt)
            if m:
                r[lab_] = float(m.group(1))
        res["sites"][site] = r
        log.summary(f"reproduce {site}: {r}")
    write_json(rd / "reproduce.json", res)
    log.summary(f"reproduce: info {json.dumps(info)}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("setup")
    sub.add_parser("check")
    p = sub.add_parser("predict")
    p.add_argument("--sets", nargs="+", default=list(SETS), choices=SETS)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--overwrite", action="store_true")
    p = sub.add_parser("reproduce")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=6)
    a = ap.parse_args(argv)
    log = Log(a.cmd)
    try:
        rc = {"setup": cmd_setup, "check": cmd_check, "predict": cmd_predict, "reproduce": cmd_reproduce}[a.cmd](a, log)
    except Exception as err:  # noqa: BLE001
        log.info(traceback.format_exc())
        # # code locations only (module file name, line, function): no message text, no data path
        where = " <- ".join(f"{os.path.basename(f.filename)}:{f.lineno}:{f.name}"
                            for f in reversed(traceback.extract_tb(err.__traceback__)[-4:]))
        print(f"SUMMARY FAILED {a.cmd}: {type(err).__name__} at {where}", file=sys.__stdout__, flush=True)
        rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
