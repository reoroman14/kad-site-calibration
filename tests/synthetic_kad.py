# Synthetic (dummy) KAD inputs for tests: images, files A/B/C, a CheXpert-val-layout CSV and an NIH-layout CSV.
# Everything is random or made up here; no real data is involved. Callers create and delete the temporary folder.
import csv
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image

KAD_QUERIES = ['normal', 'pleural effusion', 'opacity', 'pneumothorax', 'edema', 'atelectasis', 'tube',
               'consolidation', 'enlarged cardiomediastinum', 'tip', 'pneumonia', 'line', 'cardiomegaly', 'fracture',
               'calcification', 'device', 'engorgement', 'nodule', 'wire', 'pacemaker', 'pleural thicken', 'marking',
               'scar', 'hyperinflate', 'blunt', 'collapse', 'emphysema', 'aerate', 'mass', 'infiltration', 'obscure',
               'deformity', 'hernia', 'drainage', 'distention', 'shift', 'stent', 'lesion', 'hardware', 'dilation',
               'aspiration']
CHEXPERT_COLS = ["Path", "Sex", "Age", "Frontal/Lateral", "AP/PA", "No Finding", "Enlarged Cardiomediastinum",
                 "Cardiomegaly", "Lung Opacity", "Lung Lesion", "Edema", "Consolidation", "Pneumonia", "Atelectasis",
                 "Pneumothorax", "Pleural Effusion", "Pleural Other", "Fracture", "Support Devices"]
NIH_QUERIES = ["atelectasis", "cardiomegaly", "pleural effusion", "infiltration", "lung mass", "lung nodule",
               "pneumonia", "pneumothorax", "consolidation", "edema", "emphysema", "fibrosis", "pleural thicken",
               "hernia"]
WORDS = ["effusion", "opacity", "lung", "left", "right", "pleural", "base", "atelectasis", "mild", "heart", "tube",
         "edema", "pneumothorax", "normal", "clear", "small", "line", "tip"]
LABELS = ["ANAT-DP", "OBS-DP", "OBS-DA", "OBS-U"]


def _image(path, rng, size, mode):
    w, h = size
    arr = (rng.random((h, w)) * 60 + np.linspace(40, 200, w)[None, :]).astype(np.uint8)
    if mode == "RGB":
        arr = np.stack([arr, np.roll(arr, 3, axis=1), arr // 2 + 40], axis=-1)
    im = Image.fromarray(arr).convert(mode)
    if str(path).endswith(".jpg"):
        im.save(path, quality=92)
    else:
        im.save(path)


def make_mimic(root, n_studies=12, seed=0):
    # # returns dict(file_a, file_b, file_c, n_rows). Covers: entity path with RadGraph matches, multi-word
    # # mentions, a row missing from file C, a gap in entity numbering, an unknown RadGraph label (both -> KAD's
    # # bare-except fallback), caption path, empty caption, two images per study, L and RGB JPGs.
    root = Path(root)
    rng = np.random.default_rng(seed)
    r = random.Random(seed)
    img_dir = root / "images"
    img_dir.mkdir(parents=True)
    rows, b, c = [], [], {}
    for s in range(n_studies):
        n_img = 2 if s % 3 == 0 else 1
        kind = s % 6
        tokens = r.sample(WORDS, 6)
        ents = {str(k + 1): {"tokens": t, "label": r.choice(LABELS), "start_ix": k, "end_ix": k, "relations": []}
                for k, t in enumerate(tokens)}
        if kind == 3:          # # numbering gap -> KeyError in get_entity_list -> fallback
            ents = {"1": ents["1"], "3": ents["3"]}
        if kind == 4:          # # unknown label -> KeyError -> fallback
            ents["2"]["label"] = "OBS-XX"
        if kind in (0, 3, 4, 5):
            groups = [{"entity": [{"Entity": tokens[0]}, {"Entity": tokens[1] + " " + r.choice(WORDS)}]},
                      {"entity": [{"Entity": "unmatched mention"}, {"Entity": tokens[2]}]}]
            elem = {"caption": ["Sentence one.", "Sentence two."], "entities": groups}
        elif kind == 1:
            elem = {"caption": [" ".join(r.choices(WORDS, k=5)) + ".", "Second sentence."], "entities": []}
        else:
            elem = {"caption": [], "entities": []}
        for k in range(n_img):
            p = img_dir / f"s{s}_{k}.jpg"
            size = (512, 512 + 64 * k + 8 * s) if (s + k) % 2 else (512 + 40 * s, 512)
            _image(p, rng, size, "L" if (s + k) % 2 == 0 else "RGB")
            lab = [int(x) for x in rng.choice([-1, 0, 1], size=len(KAD_QUERIES), p=[0.2, 0.5, 0.3])]
            rows.append([str(p)] + lab)
            b.append(elem)
            if not (kind == 5 and k == 0):           # # kind 5: first image missing from file C -> fallback
                c[str(p)] = {"entities": ents}
    file_a, file_b, file_c = root / "fg_radgraph_metric.csv", root / "radgraph_umls.json", root / "radgraph_entity_graphs.json"
    with open(file_a, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image_path"] + KAD_QUERIES)
        w.writerows(rows)
    with open(file_b, "w", encoding="ascii") as fh:
        json.dump(b, fh, ensure_ascii=True)
    with open(file_c, "w", encoding="utf-8") as fh:
        json.dump(c, fh, ensure_ascii=False)
    return {"file_a": file_a, "file_b": file_b, "file_c": file_c, "n_rows": len(rows)}


def make_chexpert_val(root, n=24, seed=1):
    root = Path(root)
    (root / "img").mkdir(parents=True)
    rng = np.random.default_rng(seed)
    out = root / "chexpert_val.csv"
    with open(out, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(CHEXPERT_COLS)
        for i in range(n):
            p = root / "img" / f"v{i}.jpg"
            _image(p, rng, (320, 390), "L")
            labs = [float((i + j) % 2) for j in range(14)]
            w.writerow([str(p), "Female", 50, "Frontal", "AP"] + labs)
    return out


def make_nih_val(root, n=30, seed=2):
    root = Path(root)
    (root / "img").mkdir(parents=True)
    rng = np.random.default_rng(seed)
    out = root / "nih_val.csv"
    with open(out, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image_path", "image_index", "finding_labels"] + NIH_QUERIES)
        for i in range(n):
            p = root / "img" / f"n{i}.png"
            _image(p, rng, (256, 256), "L")
            w.writerow([str(p), f"n{i}.png", "x"] + [int((i + j) % 3 == 0) for j in range(14)])
    return out
