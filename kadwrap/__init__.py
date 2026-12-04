# kadwrap: our own wrapper around the official KAD code in external/KAD (which is never modified).
#
# Importing this package FIRST (before transformers / huggingface_hub / torch hub users):
#   1. sets the offline / no-telemetry environment variables,
#   2. installs stub modules for petrel_client and pytorch_pretrained_vit,
#   3. exposes helpers to import the KAD model code from external/KAD/A3_CLIP at runtime only.
import os
import sys

# # environment variables that must be set before transformers / huggingface_hub are imported
OFFLINE_ENV = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "HF_DATASETS_OFFLINE": "1",
    "WANDB_MODE": "disabled",
    "WANDB_DISABLED": "true",
    "TOKENIZERS_PARALLELISM": "false",
}

_already = [m for m in ("transformers", "huggingface_hub", "wandb") if m in sys.modules]
if _already:
    # # huggingface_hub reads HF_HUB_OFFLINE once at import time; importing it earlier would silently stay online
    raise RuntimeError(f"kadwrap must be imported before {_already}; offline settings could not be enforced")

for _k, _v in OFFLINE_ENV.items():
    os.environ[_k] = _v

from . import stubs as _stubs  # noqa: E402

_stubs.install_stubs()

from .paths import KAD_A3_DIR, REPO_ROOT, RUNS_ROOT  # noqa: E402,F401
