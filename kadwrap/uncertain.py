# Task 15: uncertainty-aware targets for KAD's label (disease) loss.
#
# KAD's TQN head gives 2 logits (negative, positive) per (image, query); its label loss is
# CrossEntropyLoss(ignore_index=-1) over pred.view(-1, 2) with uncertain labels (-1, RadGraph OBS-U) mapped to 0
# (engine/train_fg.py). This module adds two alternatives. Only the label loss changes; the contrastive (CLIP) loss
# is untouched. The same policy is used for both label-loss terms of train_fg.py (image CE and entity CE).
#
#   zero    -1 -> 0, then cross-entropy with ignore_index=-1 (KAD; the default; identical code path to Task 14)
#   ignore  -1 entries are masked: they add neither to the loss nor to the normaliser (= KAD's ignore_index=-1
#           on the unmapped labels, i.e. the existing train.ignore_index: true)
#   soft    -1 -> target distribution [1 - q, q] (q = uncertain_value); 0 / 1 stay one-hot; soft cross-entropy
#           -sum_k t_k log softmax(logits)_k, averaged over ALL entries (uncertain entries count in the normaliser)
import numpy as np
import torch
import torch.nn.functional as F

POLICIES = ("zero", "ignore", "soft")
DEFAULT_POLICY = "zero"
DEFAULT_UNCERTAIN_VALUE = 0.5


def resolve_policy(train_cfg, cli_policy=None, cli_value=None):
    # # -> (policy, uncertain_value). Priority: CLI, then config (train.uncertain_policy), then the legacy
    # # train.ignore_index flag (true = ignore), then "zero". Writes the CLI choice into train_cfg so that it is
    # # part of the resolved config and of the resume hash.
    legacy_ignore = bool(train_cfg.get("ignore_index", False))
    policy = cli_policy or train_cfg.get("uncertain_policy") or ("ignore" if legacy_ignore else DEFAULT_POLICY)
    if policy not in POLICIES:
        raise ValueError(f"uncertain policy must be one of {POLICIES}")
    if legacy_ignore and policy != "ignore":
        raise ValueError("train.ignore_index: true contradicts the uncertain policy; use --uncertain-policy ignore")
    value = cli_value if cli_value is not None else train_cfg.get("uncertain_value", DEFAULT_UNCERTAIN_VALUE)
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError("--uncertain-value must be in [0, 1]")
    if cli_policy is not None:
        train_cfg["uncertain_policy"] = policy
    if cli_value is not None or (cli_policy == "soft" and "uncertain_value" not in train_cfg):
        train_cfg["uncertain_value"] = value
    return policy, value


def hash_view(train_cfg):
    # # the train section as it enters the config hash: default-equivalent policy keys are dropped, so a config
    # # with policy "zero" hashes exactly like a Task 14 config (old runs stay resumable)
    t = dict(train_cfg)
    pol = t.get("uncertain_policy")
    if pol in (None, DEFAULT_POLICY) or (pol == "ignore" and t.get("ignore_index", False)):
        t.pop("uncertain_policy", None)
    if t.get("uncertain_policy") != "soft":
        t.pop("uncertain_value", None)
    return t


def prepare_labels(label, policy):
    # # in place on the (batch, 41) int64 tensor, exactly as train_kad.py did in Task 14 for "zero"
    if policy == "zero":
        label[label == -1] = 0
    return label


def label_loss(logits, label, policy, uncertain_value=DEFAULT_UNCERTAIN_VALUE, ce_module=None):
    # # logits (..., 2) (cast to float32 here, as Task 14 did), label (...) int64 after prepare_labels
    flat = logits.reshape(-1, 2).float()
    y = label.reshape(-1)
    if policy in ("zero", "ignore"):
        # # Task 14 code path: nn.CrossEntropyLoss(ignore_index=-1) on pred.view(-1, 2).float(), label.view(-1)
        ce = ce_module if ce_module is not None else torch.nn.CrossEntropyLoss(ignore_index=-1)
        return ce(flat, y)
    if policy == "soft":
        q = float(uncertain_value)
        pos = (y == 1).to(flat.dtype)
        unc = (y == -1).to(flat.dtype)
        p1 = pos + unc * q
        target = torch.stack([1.0 - p1, p1], dim=1)
        return -(target * F.log_softmax(flat, dim=1)).sum(dim=1).mean()
    raise ValueError(f"unknown uncertain policy {policy}")


def label_value_counts(labels):
    # # aggregate counts of 1 / 0 / -1 (and anything else) in an integer label array: totals only
    a = np.asarray(labels)
    out = {"1": int((a == 1).sum()), "0": int((a == 0).sum()), "-1": int((a == -1).sum())}
    out["other"] = int(a.size - sum(out.values()))
    out["entries"] = int(a.size)
    return out
