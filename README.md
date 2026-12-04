# kad-site-calibration

Few-label site calibration and uncertainty-aware soft targets for zero-shot chest X-ray models. Two released
zero-shot models, KAD (Zhang et al., Nature Communications 14:4542, 2023) and CARZero (Lai et al., CVPR 2024), are
evaluated on five external test sites: NIH ChestX-ray14, CheXpert, PadChest, ChestX-Det10 and Open-I. The code
measures discrimination (AUROC) and calibration (ECE, ACE, MCE, KDE-ECE, Brier), tests unsupervised label-shift
estimators (EM, BCTS + EM, BBSE) against an oracle prior, and shows that a prior correction or Platt scaling fitted on
10 to 100 labelled images per site recovers most of the achievable calibration gain where the site shift is a
prevalence shift. It also retrains KAD with uncertainty-aware soft targets for uncertain report labels (arms A, B, C)
and compares the arms before and after calibration.

This repository holds code only. It contains no data, no model weights, no predictions and no results.

## Environments

Three Python virtual environments are used (Windows, CUDA GPU for inference and training):

| Environment | Python | torch | Used for | Requirements |
|---|---|---|---|---|
| main (`.venv`) | 3.12.10 | 2.15.0+cu132 | data preparation, KAD inference and training, all analyses | `requirements-main.txt` |
| nlp (`.venv-nlp`) | 3.12.10 | not installed | file B (scispaCy NER and UMLS entity linking) | `requirements-nlp.txt` |
| carzero (`.venv-carzero`) | 3.12.10 | 2.5.1+cu121 | CARZero inference; drawing the figures (matplotlib) | `requirements-carzero.txt` |

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-main.txt
```

(the same for `.venv-nlp` and `.venv-carzero`; the torch wheels need the matching PyTorch CUDA index URL).

## Paths

Every data, model and output location is read from one file, `configs/paths.yaml`, which is not part of the
repository. Copy `configs/paths.example.yaml` to `configs/paths.yaml` and replace the placeholders `<PROJECT_ROOT>`,
`<CODE_ROOT>`, `<DATA_ROOT>`, `<MODELS_ROOT>`, `<RUNS_ROOT>` and `<PADCHEST_PRIVATE_LINK_FILE>` with folders on your
machine. All other keys are derived from these. The environment variable `KAD_PATHS_FILE` can point to another
paths file (used by the tests).

## Third-party code (fetched by the user, not included here)

- KAD: https://github.com/xiaoman-zhang/KAD, commit 591d999e325a783868599b3e53067acd2ecbddc0. Clone it into
  `external/KAD` inside this folder (the wrappers in `kadwrap/` import its model classes from `external/KAD/A3_CLIP`).
- CARZero: https://github.com/laihaoran/CARZero, commit fa4e09cdfe7801e36e83d96815e3fcf66ffdd13d. Clone it into
  `<PROJECT_ROOT>/external_code/CARZero`; its image lists come from the links in its README.
- CalibPrompt (baseline of `scripts/calibprompt_task26.py` and two tests): https://github.com/iabh1shekbasu/CalibPrompt,
  commit c6ec13ec259319fb282e6375ee844aaaf9deec11, cloned into `<PROJECT_ROOT>/external_code/CalibPrompt`.

Model weights are not redistributed. Download the released KAD checkpoints (KAD_224, Knowledge_Encoder, Med-KEBERT)
and the CARZero checkpoint and text model from the links in the respective READMEs into `<MODELS_ROOT>`. The CARZero
weights were trained on MIMIC-CXR and must not be redistributed.

## Data access

Each dataset must be obtained by the user from its official source, under its own terms:

- MIMIC-CXR-JPG 2.1.0, MIMIC-CXR 2.1.0 (reports) and RadGraph 1.0.0: PhysioNet credentialed access and the PhysioNet Credentialed Health Data Use Agreement (https://physionet.org).
- CheXpert (test and validation sets, CheXlocalize release): Stanford AIMI shared datasets (https://aimi.stanford.edu/shared-datasets).
- PadChest: BIMCV, by request and data use agreement (https://bimcv.cipf.es/bimcv-projects/padchest/).
- NIH ChestX-ray14: NIH Clinical Center (https://nihcc.app.box.com/v/ChestXray-NIHCC).
- ChestX-Det10: Deepwise AI Lab (https://github.com/Deepwise-AILab/ChestX-Det10-Dataset).
- Open-I (Indiana University chest X-ray collection): National Library of Medicine (https://openi.nlm.nih.gov).
- UMLS (for file B, the scispaCy UMLS linker knowledge base): NLM UMLS Metathesaurus licence (https://www.nlm.nih.gov/research/umls/).

No file derived from these datasets may be added to this repository (see `.gitignore`).

## Pipeline

Run order, from data preparation to the paper tables and figures. All scripts take their default paths from
`configs/paths.yaml`; each script's header comment gives its options. Scripts that read credentialed data print
aggregates only and write their full log to the PhysioNet log folder.

| Step | Script(s) | Environment |
|---|---|---|
| 1. Check the MIMIC-CXR inputs (structure only) | `scripts/mimic_schema_probe.py` | main |
| 2. Pre-resize MIMIC-CXR-JPG | `scripts/resize_mimic_jpg.py` | main |
| 3. Verify and extract RadGraph | `scripts/verify_extract_radgraph.py` | main |
| 4. KAD training files A and C (query labels from RadGraph) | `scripts/build_kad_mimic_files.py` (with `scripts/mimic_common.py`, `configs/kad_query_keywords.yaml`) | main |
| 5. scispaCy UMLS linker files (needs the UMLS licence) | `scripts/download_scispacy_umls_kb.py`, then `scripts/umls_linker_check_task23.py` | nlp |
| 6. KAD training file B (entity extraction and UMLS linking) | `scripts/build_kad_umls_file.py` | nlp |
| 7. Compact training cache and its checks | `scripts/build_mimic_cache.py`, `scripts/check_umls_cache_task23.py` | main |
| 8. NIH ChestX-ray14 test CSV and patient-wise 5,000-image validation subset | `scripts/build_nih_kad_csv.py`, `scripts/build_nih_val_subset.py` | main |
| 9. CheXpert test and validation CSVs | `scripts/build_chexpert_kad_csv.py` | main |
| 10. Zero-shot reproduction of the released KAD_224 | `scripts/zeroshot_chestxray14.py`, `scripts/zeroshot_chexpert.py`, `scripts/zeroshot_chestxdet10.py` (configs `kad224_zeroshot_*.yaml`) | main |
| 11. Training arms A, B, C (uncertainty-aware soft targets), three seeds | `scripts/train_kad.py` with `configs/kad224_task15_uncertainty_pilot.yaml`, `kad224_task16_seed1.yaml`, `kad224_task16_seed2.yaml` | main |
| 12. Predictions, calibration metrics, temperature scaling, paired bootstrap | `scripts/eval_calibration.py` | main |
| 13. Seed ensembles and seed robustness | `scripts/task16_seed_analysis.py` | main |
| 14. Prior-shift analysis (EM, oracle prior) | `scripts/prior_shift_eval.py` | main |
| 15. Robust prior estimation (BCTS, BBSE) and few-label calibration | `scripts/robust_prior_eval.py` | main |
| 16. PadChest: subset plan, image download, evaluation CSV, zero-shot evaluation | `scripts/padchest_metadata_inventory.py`, `scripts/padchest_subset_plan.py`, `scripts/padchest_range_download.py`, `scripts/padchest_task18.py`, `scripts/padchest_task20.py` | main |
| 17. Few-label site calibration on all sites | `scripts/site_calibration_task21.py` | main |
| 18. Open-I labels, zero-shot and calibration | `scripts/openi_task22.py` | main |
| 19. CalibPrompt baseline and calibration metrics | `scripts/calibprompt_task26.py` | main |
| 20. CARZero inference and reproduction of its paper values | `scripts/carzero_task27.py` | carzero |
| 21. CARZero calibration analysis | `scripts/carzero_calib_task27.py` | main |
| 22. KAD unsupervised baselines on PadChest, ChestX-Det10, Open-I and the reliability bins (inputs of the paper assets) | `scripts/paper_assets_task28.py kadunsup` | main |
| 23. Every paper table and figure: new bootstrap CIs, provenance, tables, figures, check | `scripts/paper_assets_task30.py compute`, `index`, `tables`, `figures` (carzero, for matplotlib), `check` | main |

`scripts/paper_assets_task30.py` rebuilds every table (T1 to T7, CSV and LaTeX) and figure (F1 to F5, PDF and PNG)
from the aggregate outputs of the steps above and checks every number against its source (`check`).
`paper_assets_task28.py` and `paper_assets_task29.py` are the earlier versions it builds on.

Helper scripts (archive extraction, integrity checks, inventories, checkpoint inspection, loader benchmarks, the
interim captions-only file B, re-pointing a build folder) are documented in their header comments.

## Tests

The tests use synthetic data only and write to temporary folders that they delete. Run each test file as a script,
with a paths file (for example a copy of `configs/paths.example.yaml` with temporary folders):

```
.venv\Scripts\python.exe -I tests\test_eval_calibration.py
.venv-nlp\Scripts\python.exe -I -X utf8 tests\test_build_kad_umls_file.py
```

Notes:

- The two `test_build_kad_umls*` tests need the nlp environment.
- `test_build_kad_umls_idf_fix.py` expects an (empty, git-ignored) `logs/` folder in the repository root.
- The two `test_calib*_task26.py` tests need the CalibPrompt clone (`--calibprompt <folder>`).
- `test_mimic_cache_equivalence.py`, `test_seed_reaches_data.py`, `test_padchest_task18.py` and
  `test_padchest_task20.py` need the KAD clone in `external/KAD`.
- The end-to-end parts of `test_eval_calibration.py` and `test_uncertain_policy.py` (run both with `--no-e2e`) and
  the second part of `test_seed_reaches_data.py` import a training test helper (`test_train_kad_synthetic`) that is
  not part of this release; they also need the released KAD weights and a GPU.

## Citation

Paper in preparation (title to be added). Please cite this repository and the KAD and CARZero papers.

## Licence

MIT, see `LICENSE`. The third-party code and the datasets have their own licences and terms.
