# Safe checkpoint loading: torch.load(weights_only=True) only, never weights_only=False.
#
# If weights_only=True refuses a checkpoint, only globals from the explicit allow-list below may be
# added with torch.serialization.add_safe_globals; anything else raises. The globals that were
# allowed are returned so they can be recorded.
import pickle
import re

import numpy as np
import torch

# # explicit allow-list: checkpoint global name -> object. These only rebuild plain numbers/dtypes.
# # (the Knowledge_Encoder checkpoint stores a numpy scalar, which needs these three)
_KNOWN_HARMLESS = {
    "numpy.core.multiarray.scalar": np._core.multiarray.scalar,
    "numpy._core.multiarray.scalar": np._core.multiarray.scalar,
    "numpy.dtype": np.dtype,
}
# # numpy 2 rebuilds dtypes through their concrete classes, e.g. numpy.dtypes.Float64DType.
# # Only plain numeric/bool dtype classes are allowed (no Object, Void/structured, Str or Bytes dtypes).
_NUMERIC_DTYPE_PREFIXES = ("Bool", "Int", "UInt", "Float", "Complex", "Short", "UShort", "Long", "ULong",
                           "LongLong", "ULongLong", "Byte", "UByte", "Double", "CLongDouble", "LongDouble")
for _name in dir(np.dtypes):
    if _name.endswith("DType") and _name.startswith(_NUMERIC_DTYPE_PREFIXES) and not _name.startswith("Bytes"):
        _KNOWN_HARMLESS[f"numpy.dtypes.{_name}"] = getattr(np.dtypes, _name)


_GOT_CLASS = re.compile(r"but got <class '([\w.]+)'>")


def _allow(names, allowed):
    unknown = [g for g in names if g not in _KNOWN_HARMLESS]
    if unknown:
        raise RuntimeError(f"checkpoint needs non-allow-listed globals {unknown}; refusing to load")
    new = [g for g in names if g not in allowed]
    torch.serialization.add_safe_globals([(_KNOWN_HARMLESS[g], g) for g in new])
    allowed.extend(new)


def safe_load(path, map_location="cpu", max_rounds=5):
    # # returns (checkpoint, list_of_allowed_global_names). Always weights_only=True.
    allowed = []
    for _round in range(max_rounds):
        try:
            return torch.load(path, map_location=map_location, weights_only=True), allowed
        except pickle.UnpicklingError as err:
            # # 1) globals referenced directly by GLOBAL opcodes
            needed = [g for g in torch.serialization.get_unsafe_globals_in_checkpoint(path) if g not in allowed]
            # # 2) classes only created while rebuilding (e.g. numpy dtype classes), named in the error
            m = _GOT_CLASS.search(str(err))
            if m and m.group(1) not in allowed:
                needed.append(m.group(1))
            if not needed:
                raise RuntimeError("weights_only load failed for a reason other than globals") from None
            _allow(needed, allowed)
    raise RuntimeError(f"weights_only load still failing after allowing {allowed}")


def describe(obj):
    # # summary of a loaded checkpoint: top-level keys; tensors and parameter counts per state dict
    out = {}
    if not isinstance(obj, dict):
        return {"<root>": type(obj).__name__}
    for k, v in obj.items():
        if isinstance(v, dict) and v and all(isinstance(t, torch.Tensor) for t in v.values()):
            out[k] = {"type": "state_dict", "tensors": len(v), "elements": int(sum(t.numel() for t in v.values()))}
        elif isinstance(v, dict):
            out[k] = {"type": "dict", "keys": len(v)}
        elif isinstance(v, torch.Tensor):
            out[k] = {"type": "tensor", "shape": list(v.shape)}
        else:
            out[k] = {"type": type(v).__name__, "value": v if isinstance(v, (int, float, str, bool)) else None}
    return out
