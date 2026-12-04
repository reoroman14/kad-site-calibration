# KAD stage 2 (image-text pre-training): paper vs released checkpoint vs code

> Task 13 (29 Nov 2026): locations in this file were updated to the <PROJECT_ROOT> layout (old roots replaced: physionet -> <DATA_ROOT>\physionet, datasets -> <DATA_ROOT>\external, models -> <MODELS_ROOT>, runs -> <RUNS_ROOT>, code -> <CODE_ROOT>). All roots are now in configs/paths.yaml. Hashes, counts and dates are unchanged; the original wording is in the untouched C: copy of the repository.

Task 6, 2026-11-27.

Sources:
- **KAD source code** (`external/KAD`, commit 591d999e, read only, nothing run). File:line references are relative to `external/KAD/A3_CLIP/` unless they say otherwise.
- **The released checkpoint** `<MODELS_ROOT>\kad\KAD_224\best_valid.pt`, loaded with `weights_only=True`. Only its weights, optimizer metadata and the non-path config values were inspected.
- **The paper**: values as given in the task brief (Nature Communications version).

## 1. Is the text (knowledge) encoder trained in stage 2?

**Code: it is trained unless two conditions both hold.** It is frozen only when `--bert_pretrained` is non-empty **and** `--freeze_bert` is truthy:
- `main.py:121-128`:
  ```python
  if args.bert_pretrained:
      checkpoint = torch.load(args.bert_pretrained, ...)
      text_encoder.load_state_dict(state_dict)
      if args.freeze_bert:
          for param in text_encoder.parameters():
              param.requires_grad = False
  ```
- `main.py:264`: `--freeze_bert` has `default=False, type=bool`, so the **default is "trainable"**.
- The README command (`README.md:79`, repo root) passes `--freeze_bert` with **no value**, which is an argparse error ("expected one argument"). With `type=bool`, any non-empty value, even `False`, becomes True. The command as published therefore cannot show which setting the authors used.
- `models/clip_tqn.py:38,66-69`: `freeze_layers=None` by default, so there is no partial layer freezing.
- `optim/optim_factory.py:25-50` (`add_weight_decay`, called from `main.py:132` via `optim_factory.py:61`): text-encoder parameters are added to the AdamW parameter groups unless `requires_grad` is False (`optim_factory.py:43-44`: `if not param.requires_grad: continue  # frozen weights`). The same check is applied to the TQN (`:29`) and the image encoder (`:36`).
- `engine/train_fg.py:65`: `text_encoder.train()`, so BERT dropout is active.
- `engine/train_fg.py:101-102`: query and entity text features are computed **without** `torch.no_grad()`. Gradients reach BERT and `mlp_embed` through the CE loss (query features are the TQN queries) and the CLIP loss on the entity features (`train_fg.py:115`). No `torch.no_grad` or `requires_grad` call anywhere else touches the text encoder during training; the only `torch.no_grad` blocks are in validation (`train_fg.py:205,241`).

**Released KAD_224 checkpoint: the text encoder was TRAINED (not frozen).** I recomputed the grouping of `add_weight_decay` on the same model classes:

| Configuration | no-decay group | decay group | total |
|---|---:|---:|---:|
| Text encoder trainable | 285 | 161 | 446 |
| Text encoder frozen | 160 | 82 | 242 |
| **Released `optimizer.param_groups`** | **285** | **161** | **446** |

- The released groups match the trainable configuration exactly.
- Mapping the optimizer-state indices to modules: state exists for 76 TQN, 133 image-encoder and **203 text-encoder** tensors (412 in total).
- The only text tensor without state is `logit_scale`, which no loss uses. The 32 image tensors without state are ResNet `layer4`/`fc`, which are unused at 224.
- AdamW creates state only for parameters that received gradients.
- The released Knowledge_Encoder's BERT weights are **identical** to Hugging Face `xmcmic/Med-KEBERT`; the median relative difference over 199 tensors is 0. The KAD_224 text encoder differs from both: the median relative weight change is 0.38 for BERT tensors and 0.84 for `mlp_embed`.

This corrects two earlier statements:
- `logs/task5_report.md` said the paper describes a frozen text encoder. As the brief notes, the paper does not say whether it is frozen or trained.
- `docs/KAD_requirements.md` (Task 3) describes the text encoder as frozen in several places. The quotes are in section 4.

## 2. Settings table

| Setting | Paper | Released checkpoint config | Code default | Evidence (file:line) |
|---|---|---|---|---|
| Text encoder in stage 2 | not stated | **trained** (optimizer groups 285/161; state for 203 text tensors) | **trained**: frozen only with `--bert_pretrained <path> --freeze_bert <non-empty>` | `main.py:121-128`, `main.py:264`, `optim/optim_factory.py:25-50`, `engine/train_fg.py:65,101-102`, `README.md:79` |
| Text-encoder initialisation | Med-KEBERT (stage 1) | consistent with Med-KEBERT (KE = HF Med-KEBERT exactly), then fine-tuned | HF `--bert_model_name`, overwritten by `--bert_pretrained` if given | `models/clip_tqn.py:56-64`, `main.py:118-125` |
| Optimizer | AdamW | `adamW` | `adamW` (`optim.AdamW`) | `configs/Res_train*.yaml:28`, `optim/optim_factory.py:90` |
| Learning rate | 1e-4 | **5e-5** | 5e-5 | `configs/Res_train*.yaml:28-29` |
| Warmup start lr | 1e-5 | **1e-6** | 1e-6 (`warmup_lr`) | `configs/Res_train*.yaml:29` |
| Warmup length | first 5 epochs | `warmup_epochs: 20` | `warmup_t=20` scheduler units, but stepped every 100 iterations in epoch 0, so the **real warmup is 2,000 iterations** (≈0.37 epoch at ~5,450 it/epoch) | `engine/train_fg.py:79-80,136-137`, `main.py:50,158-159`, `scheduler/scheduler_factory.py:26-35` |
| Schedule after warmup | not stated in the brief | cosine; optimizer lr at epoch 20 = **4.532e-5** | timm `CosineLRScheduler`, `t_initial=100`, `lr_min=1e-6`, `warmup_prefix=True` (default), stepped with `epoch+20` → cosine from 5e-5 (epoch 0) to ≈1e-6 (epoch 99) | `scheduler/cosine_lr.py:36,69-96`, `main.py:158-159`. Check: 1e-6 + 0.5·4.9e-5·(1+cos(0.2π)) = 4.532e-5, exactly the released value |
| Epochs | 50 | **100** | 100 | `configs/Res_train*.yaml:29`, `main.py:49,157` |
| Batch size | 64 | 64 | 64 (`drop_last=True`) | `configs/Res_train*.yaml:19`, `main.py:55-63` |
| Weight decay | not stated in the brief | 0.02 (0 for biases and 1-D parameters) | 0.02 | `configs/Res_train*.yaml:28`, `optim/optim_factory.py:25-50` |
| Image resolution | 224 (KAD-224) | `image_res: 224` | `img_res: 512` | `configs/Res_train*.yaml:18`, `main.py:110-114` |
| Mixed precision | not stated | – | none (fp32) | no `autocast`/`GradScaler` in `A3_CLIP` |
| GPUs | 1 × A100 | – | single process, `cuda` | `main.py:37` |
| Text max length | 256 | – | 256 | `main.py:272` |
| Entity branch (`--use_entity_features`) | yes (L_dqn on entities) | – | off by default (`store_true`); on in the README command | `main.py:266`, `README.md:79`, `engine/train_fg.py:108-113` |
| Uncertain labels (-1) | – | – | mapped to 0 unless `--ignore_index` | `engine/train_fg.py:88-91`, `main.py:265` |
| CLIP temperature | – | `temp: 0.07` | fixed 1/0.07, not learned (a new `nn.Parameter` on every call) | `factory/loss.py:90` |
| Loss | L_contrast + L_dqn | – | CE(image) + CE(entity) × `loss_ratio` (1) + CLIP | `engine/train_fg.py:106-116`, `main.py:273` |
| Seed | – | – | 42 | `main.py:275` |
| Checkpoint selection | not stated in the brief | released file is `best_valid.pt`, **epoch 20**; `chestxray_valid_file` = `binary_valid.csv` | see section 3 | `main.py:175-216` |
| Stopping point of released model | 50 epochs | best at epoch 20 of a 100-epoch schedule | – | checkpoint `epoch: 20` |

## 3. How the best checkpoint is chosen (code)

After every epoch the code runs two validations:

1. **ChestX-ray14 validation** (`main.py:175`, `engine/train_fg.py:184-218`):
   - Uses the 14 ChestX-ray14 query texts (`train_fg.py:189`) and the softmax probability of the "present" class.
   - Metric: **mean AUROC over the 14 classes** (`train_fg.py:215-216,256-273`).
   - Data: `config['chestxray_valid_file']` (`main.py:68`), with `drop_last=True` (`main.py:77`). In the released checkpoint's config this file is `binary_valid.csv`, which matches `configs/Res_train_test.yaml:6-7` rather than `official_valid.csv` in `Res_train.yaml`.
   - When this AUROC improves, the code saves **`best_valid.pt`** (`main.py:202-216`) and evaluates the ChestX-ray14 **test** set for logging only (`main.py:218-230`).
   - **The released `KAD_224/best_valid.pt` is therefore the epoch with the best ChestX-ray14 validation mean AUROC (epoch 20).**
2. **CheXpert validation** (`main.py:179`, `engine/train_fg.py:220-254`):
   - Uses 5 classes: atelectasis, cardiomegaly, consolidation, edema, pleural effusion. Metric: mean AUROC.
   - Data: `config['chexpert_valid_file']` (`valid.csv`).
   - Improvement saves `best_valid_chexpert.pt` (`main.py:183-200`). That file was not released.

`checkpoint_state.pt` (the latest epoch) is also saved every epoch (`main.py:240-251`).

Other differences between the released run and the public code:
- The released config uses the key `image_res`, but the public code reads `img_res` (`main.py:54,111`).
- The released config has extra keys (`covid_*`, `rsna_test_file`, `vindrcxr_test_file`, `train_fg_query_file_v1`, `padchest_*`).

So the released model was trained with a slightly different internal code version. The optimizer grouping and the lr schedule do match the public code.

## 4. What `docs/KAD_requirements.md` says (not edited)

It does describe the text encoder as frozen:
- line 129: "For **retraining KAD**, use the released `Knowledge_Encoder` folder ... as `--bert_pretrained`, with the text encoder frozen."
- line 177: "| Text | `--max_length 256`, padded to max length; text encoder frozen (`--freeze_bert`) | max length 256 | no |"
- line 245: "| Train 224×224, batch 64, **AMP**, frozen text encoder ..."
- line 273: "use it as `--bert_pretrained` (frozen)."
- line 284: "**Training wrapper**: 224×224, batch 64, AMP, AdamW lr 1e-4, 50 epochs, 5-epoch warmup (paper settings), frozen Med-KEBERT, ..."

Line 177 reads as if the code always freezes it and the paper agrees. Both are wrong: the code freezes it only on request, and the paper is silent. Line 203 correctly notes the argparse problem with `--freeze_bert`.

## 5. Decisions we must make for the reproduction

1. **Frozen or trainable text encoder.**
   - The released KAD_224 trained it.
   - Trainable does not fit 8 GB at batch 64 or 32 with AMP (Task 5). It would need gradient checkpointing for BERT, a shorter `max_length` (entity texts are short, and 256 is mostly padding), 8-bit AdamW, or a smaller contrastive batch.
   - Frozen fits (4.6 GiB at batch 64) and runs at ~0.53 s per step.
   - Option: frozen as the main run, plus a trainable-text ablation if memory tricks allow.
2. **Epochs: 50 (paper) or 100 (code and released config).** The released best epoch was 20, so 50 epochs with best-on-validation selection probably covers it.
3. **Learning rate and warmup.**
   - Paper: 1e-4, with a 5-epoch warmup from 1e-5.
   - Code and released run: 5e-5, cosine to 1e-6, with a warmup of only 2,000 iterations from 1e-6.
   - To match the released checkpoint, use the code schedule. To follow the paper, use 1e-4 with a real 5-epoch warmup.
4. **Which validation set picks the checkpoint.** The released run used ChestX-ray14 `binary_valid.csv` (an unknown split). We need our own ChestX-ray14 validation split, or we use the CheXpert validation set, which we now have (CheXlocalize `val`, 234 images).
5. **Text initialisation.** Use the released Knowledge_Encoder (= HF Med-KEBERT BERT, plus its trained `mlp_embed`) as `--bert_pretrained`.
6. **Smaller settings to fix explicitly:**
   - `--use_entity_features`: on.
   - Uncertain labels: mapped to 0 (default) or `--ignore_index`.
   - AMP: on (it is our change).
   - `drop_last`: `True` for training is fine; `False` for validation.
   - CLIP temperature: fixed at 0.07, as in the code.
