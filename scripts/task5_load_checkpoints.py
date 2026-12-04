# Task 5 step 3: load the KAD checkpoints with weights_only=True and print their structure.
# Prints only key names, counts and sizes. Usage: python -I scripts/task5_load_checkpoints.py
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kadwrap  # noqa: E402,F401  (must come first: offline env + stubs)
from kadwrap.checkpoint import describe, safe_load  # noqa: E402
from kadwrap.paths import P  # noqa: E402

CKPTS = [str(Path(P["kad_224"]) / "best_valid.pt"), str(Path(P["knowledge_encoder"]) / "epoch_latest.pt")]

for p in CKPTS:
    ckpt, allowed = safe_load(p)
    d = describe(ckpt)
    print(f"== {p}")
    print(f"   weights_only=True: OK; extra safe globals allowed: {allowed if allowed else 'none'}")
    print(f"   top-level keys: {list(ckpt.keys())}")
    for k, v in d.items():
        if k == "config" and isinstance(ckpt[k], dict):
            # # config holds the authors' (Linux) file paths; show only its key names
            print(f"   {k}: dict with keys {sorted(ckpt[k].keys())}")
        elif k == "optimizer" and isinstance(ckpt[k], dict):
            st = ckpt[k].get("state", {})
            pg = ckpt[k].get("param_groups", [])
            print(f"   {k}: optimizer state for {len(st)} tensors, {len(pg)} param group(s)")
        else:
            print(f"   {k}: {json.dumps(v)}")
    del ckpt
