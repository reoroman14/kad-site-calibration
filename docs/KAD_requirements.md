# KAD requirements: what the official code needs

> Task 13 (29 Nov 2026): locations in this file were updated to the <PROJECT_ROOT> layout (old roots replaced: physionet -> <DATA_ROOT>\physionet, datasets -> <DATA_ROOT>\external, models -> <MODELS_ROOT>, runs -> <RUNS_ROOT>, code -> <CODE_ROOT>). All roots are now in configs/paths.yaml. Hashes, counts and dates are unchanged; the original wording is in the untouched C: copy of the repository.

> **Correction (27 Nov 2026, after Task 6):** earlier versions of this file said the text encoder is frozen in stage 2. That was wrong. The paper does not state it, the public code trains it by default, and the released KAD_224 trained it. Corrected lines are marked below; details in `docs/KAD_stage2_findings.md`. The original Task 3 version is kept at `docs/archive/KAD_requirements_v1_task3.md`.

Task 3 output. Written 2026-11-27 from a read-only review of the official KAD code.
No code was run, nothing was installed, and no data file was opened.

Legend:
- **[code]**: read directly in the cloned code (file:line is relative to `external/KAD/`).
- **[web]**: read on a public web page (project page, GitHub, Hugging Face, PhysioNet, arXiv).
- **[est]**: my estimate, not verified.
- **[unknown]**: could not be determined.

The paper text used is arXiv 2302.14042 v3. The Nature page needed a sign-in and could not be read.

---

## 1. Repository

| Item | Value |
|---|---|
| URL | https://github.com/xiaoman-zhang/KAD (linked as "Code [GitHub]" from https://xiaoman-zhang.github.io/KAD) |
| Official? | Yes. The README says "The official codes for Knowledge-enhanced Visual-Language Pre-training on Chest Radiology Images" and cites Nature Communications 14:4542 (2023) **[web+code]** |
| Cloned to | `<CODE_ROOT>\external\KAD` (`external/` is in `.gitignore`) |
| Commit | `591d999e325a783868599b3e53067acd2ecbddc0` (2024-08-29, "Update README.md"); 43 commits in history |
| Code licence | MIT (`LICENSE`). Its copyright line reads "Copyright (c) 2022 Rajpurkar Lab", which looks copied from another project; GitHub shows "MIT license". |
| Vendored third-party code | `A3_CLIP/optim/*` and `A3_CLIP/scheduler/*` come from timm (Ross Wightman, Apache-2.0). `factory/loss.py` and `A2_KEBERT/training/*` are adapted from open_clip (MIT). |

Repository layout. This is the whole repository; nothing else is in it.

```
A1_DATA/README.md                 (empty, 2 bytes)
A1_DATA/UMLS/MRSTY.csv            (TUI,STY - 127 UMLS semantic types)
A2_KEBERT/                        knowledge encoder (Med-KEBERT) training
  data/MRDEF.csv, MRDEF_name.csv, umls_cui.csv, umls_kg.csv   (small UMLS excerpts, 125-528 rows)
A3_CLIP/                          image-text pre-training + zero-shot tests
  configs/Res_train.yaml, Res_train_test.yaml
  ChestX-Det10-Dataset/test.json  (542 entries: file_name, syms, boxes)
  main.py, test_chestxray14.py, test_chexpert.py, test_padchest.py, plot_visualize_512.py
```

**Important:** the MIMIC-CXR preprocessing that the README describes is **not in the repository and never was**. That covers `A1_DATA/MIMIC-CXR/data_preprocess/run_preprocess.sh` and anything producing `caption.csv` or the `json_preprocess/*` files; I checked the full git history of all 43 commits. We must write all report preprocessing ourselves (see sections 2 and 3).

---

## 2. Training data (MIMIC-CXR)

### 2.1 What the code actually reads [code]

`A3_CLIP/main.py:54` builds `MIMIC_Dataset(train_entity_file, train_entity_graph_file, train_fg_query_file, mrsty_file, img_res)` from `configs/Res_train.yaml`:

| Config key | Expected path (relative to `A3_CLIP/`) | Used by |
|---|---|---|
| `train_entity_file` | `../A1_DATA/MIMIC-CXR/json_preprocess/radgraph_umls.json` | `dataset.py:30` |
| `train_entity_graph_file` | `../A1_DATA/MIMIC-CXR/json_preprocess/radgraph_entity_graphs.json` | `dataset.py:31` |
| `train_fg_query_file` | `../A1_DATA/MIMIC-CXR/json_preprocess/fg_radgraph_metric.csv` | `dataset.py:40` |
| `train_query_file` | `../A1_DATA/MIMIC-CXR/json_preprocess/radgraph_metric.csv` | **not used** by any script |
| `mrsty_file` | `../A1_DATA/UMLS/MRSTY.csv` (in repo) | loaded at `dataset.py:43`, but the result is never used |
| *(README only)* | `./A1_DATA/MIMIC-CXR/data_file/caption.csv` | **not read by any code**; its format is [unknown] |

Images: the code opens the image with `PIL.Image.open(<column 0 of the CSV>)` (`dataset.py:120`). Column 0 must therefore be an **absolute JPG path**, so the code needs MIMIC-CXR-JPG, not the DICOM release. The README links MIMIC-CXR 2.0.0 (DICOM). Our MIMIC-CXR-JPG 2.1.0 fits the code.

### 2.2 Formats we must generate (reconstructed from how the code reads them) [code]

**A. `fg_radgraph_metric.csv`** (`dataset.py:40-42`, `train_fg.py:87-106`)
- Header row, then one row per training image.
- Column 0: absolute image path. Its string must be **identical** to the keys of file C.
- Columns 1-40: one integer label per query entity, in this exact order (`train_fg.py:97-99`):
  `normal, pleural effusion, opacity, pneumothorax, edema, atelectasis, tube, consolidation, enlarged cardiomediastinum, tip, pneumonia, line, cardiomegaly, fracture, calcification, device, engorgement, nodule, wire, pacemaker, pleural thicken, marking, scar, hyperinflate, blunt, collapse, emphysema, aerate, mass, infiltration, obscure, deformity, hernia, drainage, distention, shift, stent, lesion, hardware, dilation, aspiration`.
  Note: that list has **41** entries (the paper's Table 3 lists 40; `stent` is the extra one), while `num_classes: 40` in the config is unused. The CSV must have exactly as many label columns as this list has entries, otherwise `label.view(-1)` and the predictions do not match. **Check this when we build the file.**
- Values: `1` present, `0` absent, `-1` uncertain or not mentioned. `-1` is mapped to `0` unless `--ignore_index` is set (`train_fg.py:88-91`).
- A code comment says 348,900 rows (`dataset.py:41`). Our MIMIC-CXR-JPG has 377,110 images, so the authors filtered something (for example dropping reports without findings or impression, or certain views). [unknown] exactly what.
- How the labels are derived from RadGraph or rules is **not in the code**. [unknown] Our own rule will be needed, for example OBS-DP→1, OBS-DA→0, OBS-U→-1, absent→-1/0.

**B. `radgraph_umls.json`** (`dataset.py:30, 83-118`)
- A JSON **list indexed by row number**: element `i` belongs to CSV row `i`. The alignment is positional, which is fragile.
- Each element is `{"caption": [<sentence str>, ...], "entities": [ {"entity": [ {"Entity": <str>, ...}, ... ]}, ... ]}`.
  - `caption`: report sentences (findings plus impression; the paper says only those two sections are kept). These are used as text when `entities` is empty.
  - `entities`: one item per sentence or group, each holding a list of UMLS-linked mentions. Only the key `"Entity"` (the surface string) is read. The paper says the tuples are (entity, concept, CUI, TUI), filtered to TUI T033/T047 **[web]**.
- Contains **report text**, so this file is credentialed data.

**C. `radgraph_entity_graphs.json`** (`dataset.py:31, 70-78, 87`)
- A JSON **dict keyed by image path** (same string as CSV column 0) → `{"entities": {"1": {"tokens": <str>, "label": <"ANAT-DP"|"OBS-DP"|"OBS-DA"|"OBS-U">, ...}, "2": ...}}`. The keys must run `"1".."N"` with no gaps.
- This is the RadGraph output format: `tokens, label, start_ix, end_ix, relations` **[web: PhysioNet RadGraph page]**. RadGraph graphs are per report (study), so we must copy each study's graph to every image path of that study.
- If anything goes wrong, a bare `except:` (`dataset.py:107`) silently falls back to plain entities. Errors would not show, so our wrapper must count fallbacks.

### 2.3 Mapping to our disk layout

| Code expects | We have | We must do |
|---|---|---|
| JPG images, absolute paths | `<DATA_ROOT>\physionet\mimic-cxr-jpg\2.1.0\files\p1x\...\*.jpg` (377,110 verified) | Use as is. Recommended: a pre-resized copy (for example 512 px short side) under `<DATA_ROOT>\physionet\derived\...`, because decoding full-resolution JPGs will bottleneck the data loader [est]. |
| Report text, findings plus impression | `<DATA_ROOT>\physionet\mimic-cxr\2.1.0\mimic-cxr-reports.zip` (still zipped) | Read reports **directly from the zip** in our script, or extract under `<DATA_ROOT>\physionet\`. Split the sections; the MIT-licensed `create_section_files.py` from the MIT-LCP/mimic-cxr GitHub repo is one option. |
| Image↔study↔report mapping | `mimic-cxr-2.0.0-metadata.csv.gz` (dicom_id, study_id, ViewPosition), `cxr-record-list.csv.gz`, `cxr-study-list.csv.gz` | Join `dicom_id → study_id → report`. |
| Train split | `mimic-cxr-2.0.0-split.csv.gz` | [unknown] which split or views KAD used (the code validates only on ChestX-ray14 and CheXpert). Proposal: train split, all views, then document the choice. |
| A: `fg_radgraph_metric.csv` | – | **Generate** (section 3). |
| B: `radgraph_umls.json` | – | **Generate** (scispaCy + UMLS linker). |
| C: `radgraph_entity_graphs.json` | – | **Generate** from RadGraph graphs (PhysioNet RadGraph `MIMIC-CXR_graphs.json`, 220,763 reports, or by running the RadGraph model locally). |
| `A1_DATA/UMLS/MRSTY.csv` | in repo | Nothing to do (unused anyway). |

All generated files contain report-derived text or labels. They **must live under `<DATA_ROOT>\physionet\derived\kad\`**, never in `<CODE_ROOT>`. Our wrapper passes their paths through a config copy outside the cloned repository.

---

## 3. Report processing (entity extraction)

The repository contains **no** report-processing code. The paper describes three extraction methods plus UMLS linking **[web: arXiv v3]**:

| # | Method (paper) | Tool / model | Version | Licence / agreement | Status for us |
|---|---|---|---|---|---|
| 1 | UMLS entity extraction and linking: "named entity recognition and linking tool, ScispaCy ... ground them in the UMLS"; heuristic rules keep TUI T033 (Finding) and T047 (Disease or Syndrome); negation rule: the sentence contains "no", "none" or "normal" → absent | scispaCy (`scispacy==0.5.1` and `spacy==3.4.3` are pinned in `requirements.txt`) + `en_core_sci_*` model + scispaCy UMLS `EntityLinker` (~3M concepts; first use downloads ~1 GB of KB files from AllenAI) | Paper gives no version; the pins suggest scispaCy 0.5.1 | scispaCy: Apache-2.0. The linker KB is derived from the UMLS, so its use falls under the UMLS licence terms (see section 4) [verify] | **Allowed.** Runs locally; only the KB is downloaded, and no report text is sent anywhere. |
| 2 | RadGraph: "off-the-shelf RadGraph ... trained on 500 radiology reports from MIMIC-CXR"; gives entity labels with uncertainty (ANAT-DP, OBS-DP, OBS-U, OBS-DA) | Option (a): **PhysioNet "RadGraph" 1.0.0** (https://physionet.org/content/radgraph/1.0.0/), with the DyGIE++ model checkpoint (`models/model_checkpoint`, `models/inference.py`) **and precomputed `MIMIC-CXR_graphs.json` for 220,763 MIMIC-CXR reports**. Option (b): pip package `radgraph` (J.-B. Delbrouck, MIT, v0.1.18, torch≥2.1, transformers≥4.39) | 1.0.0 | (a) **Credentialed access, separate project agreement**: "PhysioNet Credentialed Health Data License 1.5.0"; you must **sign the RadGraph DUA** on PhysioNet (CITI "Data or Specimens Only Research" training, which you already have for MIMIC). (b) Package code is MIT; where its weights come from (likely Hugging Face) and their licence were **not verified**. | **Allowed** if run locally or using the precomputed file. Recommended: (a), because `MIMIC-CXR_graphs.json` probably makes running DyGIE++ unnecessary. The DyGIE++ environment (old AllenNLP) would be very hard to set up on Windows with Python 3.12. |
| 3 | ChatGPT: "we experiment with ChatGPT ... a large language model"; prompt "For the given report of a chest x-ray, determine if the patient has any of the following findings..." | ChatGPT / OpenAI (model and API not stated) | – | – | **FORBIDDEN.** It sends MIMIC-CXR report text to an online LLM service. Never use it, with any provider or API. |

Notes:
- **FORBIDDEN:** any step that sends report text (or captions, entities or sentences derived from it) to ChatGPT, OpenAI, Azure OpenAI, Anthropic, Hugging Face Inference API or **any** online service or LLM API. None of the cloned code does this, but the paper's ChatGPT variant does. Our preprocessing must stay offline. It must run with `HF_HUB_OFFLINE=1` after the one-time model downloads.
- Which of the three methods produced the released checkpoints is [unknown]. The config file names (`radgraph_umls.json`, `radgraph_entity_graphs.json`, `fg_radgraph_metric.csv`) suggest scispaCy/UMLS entities combined with RadGraph labels.
- The "complete data file" on Google Drive or Baidu (README) **may** contain the authors' MIMIC-derived files. I could not see their contents. MIMIC-derived files redistributed outside PhysioNet are a DUA grey area. **Recommendation: do not download them; generate our own.**

---

## 4. Knowledge base (UMLS) and the knowledge encoder

- **UMLS is needed only to train the knowledge encoder Med-KEBERT (`A2_KEBERT/`)**, plus the scispaCy UMLS linker for report preprocessing (section 3). The KAD image-text training (`A3_CLIP`) and the zero-shot tests do not read UMLS. `MRSTY.csv` is loaded but unused.
- A2_KEBERT inputs **[code: `A2_KEBERT/training/params.py:11-28`, `dataload.py:29-85`]**:
  - `--mrdef-csv-file` (default `./data/MRDEF_name.csv`): columns `CUI, NAME, DEF`, giving concept-definition pairs.
  - `--umls-kg-file` (default `./data/umls_kg.csv`): columns `source, target, edge`, giving concept-relation-concept triples as strings.
  - `--umls-cui-file` (default `./data/umls_cui.csv`): columns `source_cui, target_cui`, **aligned row by row with `umls_kg.csv`**.
  - The files in the repo are **small excerpts** (528 / 256 / 125 rows). `umls_kg.csv` (256 rows) and `umls_cui.csv` (125 rows) do not even have the same length, so `dataload.py:56-60` would fail on them. The full files are "in the complete data file" on Drive or Baidu [web: README]. Rebuilding them needs the **UMLS Metathesaurus** (MRCONSO, MRDEF, MRREL, MRSTY) from NLM under the **UMLS Metathesaurus License** (free UTS account, annual usage report). The build scripts are **not** in the repository. The UMLS release used is [unknown].
- **Can we skip training the knowledge encoder? Yes.**
  - For **zero-shot evaluation**, the KAD checkpoint already contains `text_encoder` weights (`test_*.py:86-87`), so `--bert_pretrained` is not needed. We only need the HF architecture and tokenizer `xmcmic/Med-KEBERT` (section 5).
  - For **retraining KAD**, use the released `Knowledge_Encoder` folder from Google Drive (a `{"state_dict": ...}` checkpoint, loaded at `main.py:121-128`) as `--bert_pretrained` (initialisation). Whether the text encoder is then frozen or trained is a reproduction decision: the released KAD_224 trained it, and the paper does not say (see `docs/KAD_stage2_findings.md`). Then UMLS is not needed for training, only for the scispaCy linker.
  - Caution: without `--bert_pretrained`, the freeze is skipped (`main.py:121-128`), and the projection head `mlp_embed` stays randomly initialised.
- Base model inconsistency: the README uses `GanjinZero/UMLSBert_ENG` (actually CODER, Apache-2.0). The `params.py:130-131` default is `microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext`. The paper says PubMedBERT.

---

## 5. Pretrained weights (nothing downloaded)

| Link (README) | What | Size |
|---|---|---|
| Google Drive `https://drive.google.com/drive/folders/1xWVVJRfnm_wIgUpbn9ftsW4K5XKU0i0-?usp=sharing` ("Model Checkpoints" section) | README: "checkpoints for KAD-512 and KAD-1024" | Listing did not render without login; [unknown] |
| Google Drive `https://drive.google.com/drive/folders/1ArEgk-VNKZnXd5Fjkf6tiNA4YvBDZCCF?usp=sharing` ("complete data file and model training logs/checkpoints") | Folder title "KAD_Models", with sub-folders **KAD_224** (2023-09-18), **KAD_512** (2023-06-08), **Knowledge_Encoder** (2023-06-08) | Sizes not shown; [unknown] |
| Baidu Netdisk (link and access code in the KAD README) | Same content as Drive, according to the README | not checked |
| Hugging Face `xmcmic/Med-KEBERT` | BERT-base tokenizer, config and weights; used as `--bert_model_name` | 439 MB total (`pytorch_model.bin` 438 MB, pickle). Licence tag: openrail. Model card is empty. |
| Hugging Face `GanjinZero/UMLSBert_ENG` (CODER) | Base model for A2_KEBERT (README) | 438 MB (safetensors and bin). Apache-2.0. |
| torchvision ResNet-50 ImageNet weights | Downloaded automatically by `models.resnet50(pretrained=True)` (`clip_tqn.py:89,122,239`) | ~98 MB [est]. Overwritten when a KAD checkpoint is loaded. |

Expected KAD checkpoint structure **[code: `main.py:191-200`, `test_*.py:83-89`]**: a `torch.save` dict with keys `model` (TQN decoder), `image_encoder`, `text_encoder`, `optimizer`, `lr_scheduler`, `config`, `epoch`. The size is roughly 0.7–1.2 GB per file [est]. 224 checkpoints use `ModelRes` (ResNet-50 up to layer3, 14×14 tokens); 512/1024 use `ModelRes512` (full ResNet-50). `img_res` in the config must match the checkpoint.

**Security note:** these are pickle files from Google Drive, and `torch.load` on a pickle can execute code. Load them with `torch.load(..., weights_only=True)` first. If that fails because of the stored `config` object, load once in an isolated process, then re-save only the state dicts (safetensors).

---

## 6. Evaluation data

All test scripts read the CSV path from the config, take **column 0 as the image path**, and take the labels from fixed columns. All test loaders use `drop_last=True` (for example `test_chexpert.py:57`), which **silently drops the last partial batch of test images**. Our wrapper must use `drop_last=False`.

| Dataset | Script | Config key → expected file | Format expected [code] | Official source [web] | Split / labels |
|---|---|---|---|---|---|
| **NIH ChestX-ray14** | `test_chestxray14.py` (+ validation during training, `main.py:68-94`) | `chestxray_test_file: ../A1_DATA/ChestXray14/official_test.csv`; training also uses `official_valid.csv` (`Res_train.yaml`) or `binary_valid.csv` (`Res_train_test.yaml`); `official_train.csv` is unused | col 0 absolute PNG path; cols 1–2 ignored; **cols 3–16 = 14 labels in this order:** atelectasis, cardiomegaly, effusion, infiltration, mass, nodule, pneumonia, pneumothorax, consolidation, edema, emphysema, fibrosis, pleural thickening, hernia | https://nihcc.app.box.com/v/ChestXray-NIHCC: `Data_Entry_2017*.csv`, `train_val_list.txt`, `test_list.txt`, `images_001..012.tar.gz` (~42 GB [est]; the Box listing did not render) | Official patient-wise test list. Validation = images of 10% of train_val patients (paper); the exact list is [unknown]. We must **generate** the CSVs. |
| **CheXpert** | `test_chexpert.py` (+ validation during training, `main.py:96-108`) | `chexpert_test_file: ../A1_DATA/CheXpert/test.csv`, `chexpert_valid_file: ../A1_DATA/CheXpert/valid.csv` | Same 19-column layout as the official CheXpert `valid.csv`; labels at **column indices [13,7,11,10,15]** = Atelectasis, Cardiomegaly, Consolidation, Edema, Pleural Effusion. Col 0 is a **relative** path joined to the hard-coded prefix `/mnt/petrelfs/zhangxiaoman/DATA/Chestxray/CheXpert/small/` (`test_dataset.py:70`, `dataset.py:169`), i.e. the CheXpert-v1.0-small layout. | Images: https://aimi.stanford.edu/chexpert-chest-x-rays (Stanford research use agreement). Test labels: https://github.com/rajpurkarlab/cheXpert-test-set-labels (`groundtruth.csv`, 500 studies, radiologist majority vote). Test images: Stanford AIMI Azure link in that README. | Valid = 200 studies (3 radiologists), used for thresholds. Test = 500 studies. `groundtruth.csv` has a **different column layout**, so we must **convert** it to the valid.csv layout with image paths. `test_chexpert.py:32` imports `CheXpert_Dataset_test`, **which does not exist**; we need our own dataset class. |
| **PadChest** | `test_padchest.py` | `padchest_all_test_file: ../A1_DATA/PadChest/Physician_label193_all.csv` | col 0 absolute image path (16-bit PNG, rescaled by `img/img.max()*255`, `test_dataset.py:100-102`); cols 1–2 ignored; **cols 3–195 = 193 labels** in the order of `text_list` in `test_padchest.py:106` | https://bimcv.cipf.es/bimcv-projects/padchest/: access request via Google Form, "PADCHEST Dataset Research Use Agreement", full dataset **1.02 TB**; label file `PADCHEST_chest_x_ray_images_labels_160K_01.02.19.csv` [name from memory; verify] | Only **physician-labelled** images (paper: 39,053; 174 findings + 19 diagnoses = 193). We must **generate** the CSV. If an image fails, the fallback calls `random.randint(10000)`, which is a TypeError and crashes (`test_dataset.py:110`). |
| **ChestX-Det10** | `plot_visualize_512.py` only (qualitative attention maps; **there is no quantitative grounding or pointing-game code**) | `--test_path ./ChestX-Det10-Dataset/test.json` (in repo, 542 entries) + images at `./ChestX-Det10-Dataset/test_data/<file_name>` (hard-coded relative path, `plot_visualize_512.py:96`) | `test.json`: list of `{file_name, syms, boxes}`, 10 classes | https://github.com/Deepwise-AILab/ChestX-Det10-Dataset; images `http://resource.deepwise.com/xraychallenge/test_data.zip`. No licence stated (subset of NIH ChestX-ray14). | Official test split. Images must **not** go inside `external/`; our wrapper will pass an absolute path. |

---

## 7. Training settings

| Setting | Code / config [code] | Paper (task brief; arXiv) | Differs? |
|---|---|---|---|
| Image size | `img_res: 512` in both yamls; `ModelRes` (224) vs `ModelRes512` chosen by `img_res` (`main.py:110-114`). Note: `Chestxray14_Dataset` in `dataset.py:137` hard-codes `Resize(512)`. | 224×224 (variants KAD-512 and KAD-1024) | **Yes** (default 512) |
| Batch size | 64 (`batch_size`); `test_batch_size` unused | 64 | no |
| Epochs | 100 (`schedular.epochs`) | 50 | **Yes** |
| Optimizer | AdamW, `lr 5e-5`, `weight_decay 0.02` (timm `create_optimizer`) | AdamW, lr 1e-4 | **Yes** (lr) |
| Scheduler | cosine, `warmup_lr 1e-6`, `warmup_epochs 20`, `min_lr 1e-6`. Warmup is actually squeezed into the first 2,000 iterations of epoch 0, and then `step(epoch+20)` jumps ahead (`main.py:158-159`, `train_fg.py:79-80,136-137`). | warmup: first 5 epochs, warmup lr 1e-5 (verified in the Nature Communications Methods, 27 Nov 2026) | **Yes** |
| GPUs | single process, `cuda`; `--gpu`/`--distributed` args unused; no DDP in A3 | 1 × A100 | no |
| Mixed precision | **none** in A3 (fp32). A2_KEBERT uses AMP (`--precision amp`). | not stated | – |
| Data-loader workers | 8 (MIMIC train, ChestX-ray14), 4 (CheXpert) | not stated | – |
| Text | `--max_length 256`, padded to max length; text encoder **trained by default** (frozen only with `--bert_pretrained <path>` plus a truthy `--freeze_bert`); the released KAD_224 trained it | max length 256; frozen/trained **not stated** | **Unclear** |
| Augmentation | RandomResizedCrop(scale 0.2–1, bicubic), HFlip, RandAugment(2,7); ImageNet mean/std | resized crop, flip, rotation ±10°, random grayscale; **training-set** mean/std | **Yes** |
| Loss | CE on 41 queries (image + entity text) + CLIP loss; `loss_ratio 1` | L_contrast + L_dqn | no |
| Model selection | best checkpoint on ChestX-ray14 val AUC and on CheXpert val AUC, every epoch (`main.py:175-216`), so **training needs ChestX-ray14 and CheXpert data** | – | – |
| Seed | 42 | – | – |
| Med-KEBERT (A2) | README: `--batch-size 256 --max_length 128 --pretrained GanjinZero/UMLSBert_ENG`; defaults: 100 epochs, lr 5e-5, wd 0.2, warmup 10,000 steps, AMP, 8 workers | PubMedBERT, 100K steps, 64+64 pairs per batch, max length 256 | **Yes** |

---

## 8. Software

**Pinned by the authors** (`requirements.txt`, `.pyc` files of cpython-39 in history): Python **3.9**, torch from a local conda build (`torch @ file:///...`), **torchvision 0.10.0 → torch 1.9.x**, CUDA [unknown] (probably 11.x), numpy (conda local), pandas 1.3.5, scipy 1.7.3, scikit-learn 1.0.2, scikit-image 0.18.1, spacy 3.4.3, scispacy 0.5.1, opencv-python 4.6.0.66, einops 0.4.1, ruamel.yaml 0.17.21 + `ruamel_yaml` (conda), tensorboardX 2.5.1, huggingface-hub 0.6.0, Pillow 9.0.1, matplotlib 3.5.2, nltk 3.7, SimpleITK, torchmetrics 0.9.3.

**Missing from requirements.txt but imported:** `transformers` (all scripts), `timm` and `pytorch_pretrained_vit` (imported by `models/vit.py` and **by `clip_tqn.py:23` even for ResNet**), `petrel_client` (`clip_tqn.py:28`; internal Shanghai AI Lab storage client, not public). Optional: `wandb`, `horovod`, `apex`.

**Python 3.12 + current PyTorch on Windows: feasible, but only through our own wrapper with shims.** The pinned versions cannot be installed on 3.12: the conda `file://` URLs fail, and torch 1.9, pandas 1.3 and spacy 3.4 have no cp312 wheels. Our venv currently has only pip, requests, tqdm and a few small packages; nothing for KAD is installed yet. Likely incompatibilities:

1. `clip_tqn.py:28-31`: `from petrel_client.client import Client`; `Client('~/petreloss.conf')` runs **at import**. Stub it in `sys.modules`.
2. `clip_tqn.py:23`: `pytorch_pretrained_vit` import. Stub it, or `pip install pytorch-pretrained-vit`.
3. `dataset.py:25`, `test_dataset.py:25`: `Image.opem`, a typo. **Training crashes on the first sample.** Monkeypatch `open_jpg`.
4. `test_chexpert.py:32`: `CheXpert_Dataset_test` does not exist. We need our own class.
5. `main.py:137`: resuming uses `BytesIO` and `client`, both undefined in `main.py`. Resume is broken.
6. `test_dataset.py:110`: `random.randint(10000)` raises TypeError.
7. `test_chexpert.py:4`, `test_chestxray14.py:4`, `plot_visualize_512.py:4`: `import ruamel_yaml` (conda-only name). Also, `yaml.load(..., Loader=...)` was removed in ruamel.yaml ≥0.18. Use PyYAML or pin `ruamel.yaml<0.18` in the wrapper.
8. Hard-coded Linux paths: `/mnt/petrelfs/zhangxiaoman/DATA/Chestxray/CheXpert/small/` (`dataset.py:169`, `test_dataset.py:70`); relative `../A1_DATA/...` paths in the yamls; `./ChestX-Det10-Dataset/test_data` (`plot_visualize_512.py:96`); wrong default `./config/Res_train.yaml` (`plot_visualize_512.py:126`).
9. `plot_visualize_512.py:52`: `ModelRes` is not imported (fails for 224).
10. argparse `type=bool` flags (`--freeze_bert`, `--distributed`, `--ignore_index`): `--freeze_bert` with no value (as in the README commands) is an **argparse error**, and `--freeze_bert False` evaluates to True. The README's `--bert_pretrained`, `--output_dir` and `--aws_output_dir` are also given without values.
11. Linux and cluster leftovers: `srun --partition=medai ...` (`test_chestxray14.py:377`), `sh run_preprocess.sh` (missing), NCCL backend (`params.py:209`; not on Windows, only relevant for multi-GPU, which we do not use), `CUDA_VISIBLE_DEVICES` set from `--gpu` (`plot_visualize_512.py:144`).
12. Deprecated APIs on current versions: `torch.set_default_tensor_type`, `torch.cuda._initialized = True` hack, `torchvision.models.resnet50(pretrained=True)` (use `weights=`), tokenizer `pad_to_max_length=True` (use `padding='max_length', truncation=True`), `torch.cuda.amp.*` (use `torch.amp`), and `torch.load` default `weights_only=True` since torch 2.6 (affects checkpoint loading; see section 5).
13. Windows DataLoader uses *spawn*: every worker pickles a copy of the dataset, including the large JSONs in memory. With 8 workers and ~350k entries this may exceed 32 GB RAM [est]. Use fewer workers and compact or lazy storage.
14. `AutoTokenizer.from_pretrained(..., local_files_only=True)` (`main.py:118`, `test_*.py`): the HF model must be cached **before** the first run. `AutoModel.from_pretrained` (`clip_tqn.py:59-60`) has no such flag and would download it.

Plan: we do **not** modify `external/KAD`. Our wrapper adds `external/KAD/A3_CLIP` to `sys.path`, installs the shims (petrel_client, pytorch_pretrained_vit), monkeypatches `open_jpg`, provides our own dataset classes and configs with absolute paths, and calls the model classes (`CLP_clinical`, `ModelRes`, `ModelRes512`, `TQN_Model`) and metric functions directly.

---

## 9. Data-protection risks in the code

The cloned code contains **no OpenAI or LLM calls, no uploads of data, and no prints of report text**. Risks and how our wrapper handles them:

| File:line | Risk | Wrapper mitigation |
|---|---|---|
| `A3_CLIP/models/clip_tqn.py:28-31` | Creates a `petrel_client` storage client (network object storage) at import time | Stub module whose `Client` raises if used |
| `A3_CLIP/main.py:137` | `client.get(args.checkpoint)` reads a checkpoint from remote storage | Never call `main.py` directly; our own loop loads local files |
| `A3_CLIP/models/clip_tqn.py:59-60`; `A2_KEBERT/model.py:42-43` | `from_pretrained` contacts the Hugging Face Hub (download; sends a user-agent; no data) | Download the public models once, then set `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_HUB_DISABLE_TELEMETRY=1` |
| `A3_CLIP/models/clip_tqn.py:89,122,156,239` | torchvision downloads ImageNet weights (network, no data sent) | Build with `weights=None` when a KAD checkpoint is loaded; otherwise pre-cache once |
| `A3_CLIP/models/vit.py:66,104-111` | HF ViT download; `import requests` demo in `__main__` | Never use the `vit` encoder; never run `vit.py` |
| `A3_CLIP/engine/train_fg.py:22-25`; `A2_KEBERT/main.py:22-24,79,249-250`; `A2_KEBERT/training/train.py:183-185`; `params.py:212-216` | `wandb` imported and used when `--report-to wandb` (A2) is set; wandb uploads metrics to the cloud | Do **not** install wandb; set `WANDB_MODE=disabled`; A2 `--report-to tensorboard` |
| `A3_CLIP/main.py:153`, `train_fg.py:120-125,213,249`; `A2_KEBERT/main.py:215` | TensorBoard event files (local only; scalar losses and AUCs) | Write to an output folder **outside** `<CODE_ROOT>` (e.g. `<DATA_ROOT>\physionet\_runs\kad\`); never use any TensorBoard upload service |
| `A3_CLIP/main.py:283-296`, `test_*.py` (`yaml.dump(config ...)`) | Writes `config.yaml` and `params.txt` with data **folder and file paths** (no per-patient paths) to `output_dir` | `output_dir` outside the repo; configs contain derived-file paths only |
| `A3_CLIP/main.py:191-251` | Checkpoints (`best_valid*.pt`, `checkpoint_state.pt`) trained on MIMIC, including the `config` dict | Save under `<DATA_ROOT>\physionet\_runs\kad\`; do **not** publish MIMIC-trained weights without checking PhysioNet policy; `*.pt` is already in `.gitignore` |
| `A3_CLIP/dataset/dataset.py:81-120` | Builds strings from report entities and captions (`entity_details`) and image paths; not printed, but a crash traceback in a DataLoader worker can print the path of an individual image to the console | Our dataset class catches exceptions in `__getitem__`, logs the path only to `<data root>\_logs\`, and raises a sanitised error with the index only |
| `A3_CLIP/dataset/dataset.py:107` | Bare `except:` hides RadGraph/UMLS alignment errors | Count fallbacks; print only the count |
| `A3_CLIP/dataset/test_dataset.py:47,75,105,118`; `test_*.py:123-126` | Returns `img_path` per batch (evaluation datasets, not MIMIC; not printed) | Drop `img_path` from our batches |
| `A3_CLIP/plot_visualize_512.py:122` | Saves attention-overlay images (copies of image pixels) | Only for ChestX-Det10, saved outside the repo; **never run on MIMIC** |
| `A3_CLIP/test_chestxray14.py:144`, `test_padchest.py:63`, `train_fg.py:181`, `factory/utils.py:149,155`, `A2_KEBERT/dataload.py:47-48` | Prints AUROCs, lengths and loss stats | Aggregates only; OK |
| `A2_KEBERT/main.py:122`, `training/logger.py` | Logs the model structure and args (UMLS only, no MIMIC) | OK |
| *Paper method* | **FORBIDDEN:** ChatGPT entity extraction on MIMIC reports | Not implemented; never implement |
| *Our future preprocessing* | Reads report text from the zip | Print counts only; outputs under `<DATA_ROOT>\physionet\derived\kad\`; offline only |

---

## 10. Feasibility on the laptop (RTX 4060 Laptop, 8 GB VRAM, 32 GB RAM) [est]

These are **estimates** from parameter counts and typical ResNet-50 activation memory. Nothing was measured.

| Scenario | Estimated peak VRAM | Fits 8 GB? |
|---|---|---|
| Train 224×224, batch 64, **AMP**, frozen text encoder (one option; the released run trained it) (`ModelRes` = ResNet-50 to layer3, 196 tokens) | ~4.5–6 GB (activations ~2–2.5 GB, frozen BERT 0.44 GB, trainable ~36M params + AdamW ~0.6 GB, BERT forward on 64×256 tokens ~0.5–1 GB transient, CUDA context ~1 GB) | **Probably yes, without gradient accumulation** |
| Same in fp32 (the original code has no AMP) | ~7–9 GB | Borderline / no |
| Train 512×512, batch 64, AMP (`ModelRes512`, full ResNet-50, ~5× more pixels) | ~12–16 GB | **No**: micro-batch 16–32 + gradient checkpointing or accumulation |
| Train 1024×1024 | far above 8 GB | No |
| Zero-shot inference 224 / 512 (no_grad), batch 64 | ~2–4 GB / ~3–5 GB | Yes (use batch 16–32 for 1024) |

- Gradient accumulation is **not equivalent** for this model: the CLIP contrastive loss uses in-batch negatives, so 4×16 is not 1×64. At 224, prefer AMP plus, if needed, activation checkpointing on the ResNet. At 512, accept smaller contrastive batches or use a feature cache (GradCache-style).
- Throughput [est]: the frozen BERT forward on 64 entity texts padded to 256 tokens costs more FLOPs per batch than the image branch. Full-resolution MIMIC JPG decoding will likely be the bottleneck, so **pre-resize the images**. Rough guess: 30–90 min per epoch at 224 → 50 epochs ≈ 1–3 days.
- RAM: the large JSON files, multiplied by the spawned worker copies, may exceed 32 GB. Use 2–4 workers and compact storage.

---

## 11. Ordered to-do list (smallest first)

### (a) Zero-shot evaluation with the released KAD weights
1. **Decide the environment**: Python 3.12 venv with current torch (CUDA build), transformers, timm, einops, pandas, scikit-learn, opencv-python, Pillow, PyYAML, tensorboard (optional). No wandb. *(Install only after you approve it.)*
2. **Write the wrapper skeleton** (in `<CODE_ROOT>\scripts\`): shims (petrel_client, pytorch_pretrained_vit), offline env vars, safe dataset classes (`drop_last=False`, sanitised errors), absolute-path configs outside `external/`. Test it with synthetic dummy images in a temp folder, then delete them.
3. **Download public models** (~0.5 GB): HF `xmcmic/Med-KEBERT` into the HF cache; ImageNet ResNet-50 is not needed when loading KAD weights.
4. **Download the KAD checkpoints manually** (you, in a browser; sizes unknown, est. ~1 GB each): `KAD_224` and/or `KAD_512` from Google Drive folder `1ArEgk-...` (or `1xWVVJ...`/Baidu). Store them outside the repo, then inspect safely (`weights_only=True`).
5. **CheXpert test** (smallest labelled set): `groundtruth.csv` from rajpurkarlab/cheXpert-test-set-labels (KB) + test images from the Stanford AIMI link (Stanford agreement). Convert to the valid.csv column layout.
6. **CheXpert validation** (200 studies; for MCC thresholds): CheXpert-v1.0-small (~11 GB [est]) or full CheXpert from Stanford AIMI.
7. **ChestX-Det10 test images** (`test_data.zip`, small [est]): only for qualitative attention maps.
8. **NIH ChestX-ray14** (~42 GB [est]): `Data_Entry_2017_v2020.csv`, `test_list.txt`, the 12 image archives. Build `official_test.csv` (14-label layout above).
9. **PadChest** (largest, **1.02 TB**, access request + PADCHEST Research Use Agreement): build `Physician_label193_all.csv` (physician-labelled images, 193 labels). Download only the zips that contain physician-labelled images, if the per-zip mapping allows it. Check free disk space first.
10. Run the zero-shot evaluation per dataset. Report AUC (and MCC/F1 at thresholds from the validation set) with 1,000-sample bootstrap CIs, aggregates only.

### (b) Retrain KAD on our MIMIC-CXR copy
1. Everything in (a) steps 1–3, plus **ChestX-ray14 validation** (`official_valid.csv`) and **CheXpert valid.csv**. `main.py` validates on both every epoch for model selection.
2. **Knowledge encoder**: download the `Knowledge_Encoder` folder from Drive (size unknown) and use it as `--bert_pretrained` (frozen or trained: open decision, see `docs/KAD_stage2_findings.md`). This skips UMLS and A2_KEBERT training. *(Optional and much larger: obtain a UMLS licence and rebuild MRDEF/umls_kg/umls_cui, then train A2_KEBERT.)*
3. **Sign the PhysioNet RadGraph 1.0.0 DUA**; you then run the downloader for RadGraph (credentialed; contains `MIMIC-CXR_graphs.json` for 220,763 reports + model checkpoint). Store under `<DATA_ROOT>\physionet\radgraph\1.0.0\`.
4. Install **scispaCy** + `en_core_sci_*` model + UMLS linker KB (~1 GB download; check the UMLS licence terms for the KB). Everything runs offline after that.
5. **Write our preprocessing** (prints counts only; outputs to `<DATA_ROOT>\physionet\derived\kad\`):
   a. Read reports from `mimic-cxr-reports.zip`; extract findings + impression.
   b. Join `dicom_id → study_id` (metadata/record list); choose the split and views (document it; the paper's 348,900-image subset is unexplained).
   c. scispaCy UMLS linking (TUI T033/T047) → `radgraph_umls.json` (list aligned to CSV rows).
   d. RadGraph graphs per study → per image path → `radgraph_entity_graphs.json`.
   e. Label rule for the 41 query entities (OBS-DP/OBS-DA/OBS-U) → `fg_radgraph_metric.csv` (1/0/-1).
   f. Sanity checks: row alignment, label prevalence per entity (aggregates only).
6. **Pre-resize MIMIC-CXR-JPG images** (e.g. 256 or 512 px short side) into `<DATA_ROOT>\physionet\derived\mimic-cxr-jpg-resized\`.
7. **Training wrapper**: 224×224, batch 64, AMP, AdamW lr 1e-4, 50 epochs, 5-epoch warmup (paper settings), Med-KEBERT frozen or trained (open decision, see `docs/KAD_stage2_findings.md`), 2–4 workers, fixed `open_jpg`, checkpoints and TensorBoard outside the repo. Run a short smoke test first (a few hundred steps) to measure VRAM, throughput and RAM.
8. Full training (est. 1–3 days at 224), then the zero-shot evaluation from (a).
