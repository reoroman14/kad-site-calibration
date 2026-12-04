# Project locations, read from ONE file: configs/paths.yaml (Task 13). Data, weights and run outputs all live
# OUTSIDE the repository; this module only knows where they are.
#
# Standard library only (no PyYAML, no torch), so every venv and every script can use it:
#   from kadwrap.paths import P          # P["kad_224"] -> r"<MODELS_ROOT>\kad\KAD_224"
#   from kadwrap.paths import expand     # expand("${kad_224}/best_valid.pt")
# Scripts that must not import the kadwrap package (its __init__ sets offline env vars and installs stubs) can
# load this file directly: scripts/mimic_common.py does that.
import os
import re
from pathlib import Path

# # <CODE_ROOT> (this repository: code only)
REPO_ROOT = Path(__file__).resolve().parents[1]
# # the paths file; KAD_PATHS_FILE may point to another one (tests)
PATHS_FILE = Path(os.environ.get("KAD_PATHS_FILE") or (REPO_ROOT / "configs" / "paths.yaml"))
# # cloned official code (read-only for us)
KAD_A3_DIR = REPO_ROOT / "external" / "KAD" / "A3_CLIP"

_REF = re.compile(r"\$\{([A-Za-z0-9_]+)\}")


def _strip_comment(line):
    # # "#" starts a comment at the line start or after whitespace (a "#" inside a path is kept)
    m = re.search(r"(^|\s)#", line)
    return line[:m.start()] if m else line


def expand(text, table=None):
    # # replace every ${key} in a string by its value from paths.yaml
    table = P if table is None else table

    def sub(m):
        k = m.group(1)
        if k not in table:
            raise KeyError(f"unknown paths.yaml key ${{{k}}}")
        return table[k]

    return _REF.sub(sub, text)


def load_paths(path=None):
    path = Path(path or PATHS_FILE)
    table = {}
    with open(path, "r", encoding="utf-8") as fh:
        for no, raw in enumerate(fh, 1):
            line = _strip_comment(raw.rstrip("\n")).strip()
            if not line:
                continue
            key, sep, val = line.partition(":")
            key, val = key.strip(), val.strip()
            # # a Windows drive letter ("X:\...") is part of the value, never the separator
            if not sep or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key) or not val:
                raise ValueError(f"{path.name} line {no}: expected 'key: value'")
            if len(val) >= 2 and val[0] == val[-1] and val[0] in "'\"":
                val = val[1:-1]
            if key in table:
                raise ValueError(f"{path.name} line {no}: duplicate key {key}")
            table[key] = os.path.normpath(expand(val, table))
    return table


P = load_paths()

# # frequently used roots
PROJECT_ROOT = Path(P["project"])
RUNS_ROOT = Path(P["kad_runs"])


def get(key):
    # # str value of one key, with a clear error for typos
    try:
        return P[key]
    except KeyError:
        raise KeyError(f"'{key}' is not defined in {PATHS_FILE}") from None


def is_inside(path, root):
    # # True if 'path' is 'root' or lies below it (case-insensitive on Windows)
    p = Path(path).resolve()
    r = Path(root).resolve()
    return p == r or r in p.parents
