# Config loading for our wrapper. Configs live in <repo>\configs\ and give paths as ${key} references to
# configs/paths.yaml (expanded here), so they hold no machine-specific roots; after expansion every path must
# be absolute. The YAML files inside external/ are never used.
import datetime
from pathlib import Path

import yaml

from .paths import REPO_ROOT, RUNS_ROOT, expand, is_inside

# # config keys whose values are file-system paths
PATH_KEYS = {"checkpoint", "bert_model_dir", "knowledge_encoder", "test_json", "image_dir", "log_dir", "runs_root",
             "csv", "kad_checkpoint", "imagenet_resnet50", "cache", "file_a", "file_b", "file_c"}


def _walk(d, prefix=""):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from _walk(v, f"{prefix}{k}.")
        else:
            yield f"{prefix}{k}", k, v


def _expand_all(obj):
    # # ${key} -> value from paths.yaml, in every string of the config
    if isinstance(obj, dict):
        return {k: _expand_all(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand_all(v) for v in obj]
    if isinstance(obj, str):
        return expand(obj)
    return obj


def load_config(path):
    with open(path, "r", encoding="utf-8") as fh:
        cfg = _expand_all(yaml.safe_load(fh))
    for full, key, val in _walk(cfg):
        if key in PATH_KEYS:
            p = Path(val)
            if not p.is_absolute():
                raise ValueError(f"config key {full} must be an absolute path")
            if is_inside(p, REPO_ROOT / "external"):
                raise ValueError(f"config key {full} must not point inside external/")
    runs_root = Path(cfg.get("output", {}).get("runs_root", RUNS_ROOT))
    if is_inside(runs_root, REPO_ROOT):
        raise ValueError("output.runs_root must be outside the repository")
    return cfg


def make_run_dir(cfg, name):
    # # <kad_runs>\<name>_<timestamp>\ (outside the repository)
    root = Path(cfg.get("output", {}).get("runs_root", RUNS_ROOT))
    run_dir = root / f"{name}_{datetime.datetime.now():%Y%m%d_%H%M%S}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir
