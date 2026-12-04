# List every global (module.name) referenced by the pickles inside torch checkpoints,
# WITHOUT unpickling anything (pickletools only walks the opcode stream).
#
# Usage: python -I scripts/inspect_pickle_globals.py <out_txt> <checkpoint> [<checkpoint> ...]
#
# Handles torch zip checkpoints (every *.pkl member is scanned) and legacy raw pickles.
# Exit code 0 = only allow-listed globals were found; 2 = something unexpected (STOP).
import collections
import io
import pickletools
import sys
import zipfile

# # globals that a plain torch state-dict checkpoint is expected to contain
SAFE_MODULE_PREFIXES = ("torch", "collections", "numpy", "builtins", "_codecs", "copyreg")
DANGEROUS_NAMES = {"eval", "exec", "compile", "open", "system", "popen", "__import__", "getattr",
                   "setattr", "apply", "spawn", "run", "call", "check_output", "Popen", "input"}
DANGEROUS_MODULES = {"os", "posix", "nt", "subprocess", "sys", "shutil", "socket", "requests",
                     "urllib", "http", "importlib", "runpy", "pty", "webbrowser", "pickle", "marshal",
                     "ctypes", "multiprocessing", "code", "codeop", "pdb", "timeit", "platform"}

STRING_OPS = {"SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE", "SHORT_BINSTRING",
              "BINSTRING", "STRING", "SHORT_BINBYTES", "BINBYTES"}
GET_OPS = {"GET", "BINGET", "LONG_BINGET"}
PUT_OPS = {"PUT", "BINPUT", "LONG_BINPUT"}


def scan_pickle(data):
    # # returns (Counter of 'module.name', Counter of opcode names, protocol)
    found = collections.Counter()
    ops = collections.Counter()
    memo = {}
    stack_tail = []  # # last pushed values (str or None), enough to resolve STACK_GLOBAL
    proto = None
    for op, arg, _pos in pickletools.genops(io.BytesIO(data)):
        name = op.name
        ops[name] += 1
        if name == "PROTO":
            proto = arg
        if name in ("GLOBAL", "INST"):
            mod, _, attr = arg.partition(" ")
            found[f"{mod}.{attr}"] += 1
            stack_tail.append(None)
        elif name == "STACK_GLOBAL":
            if len(stack_tail) >= 2 and isinstance(stack_tail[-2], str) and isinstance(stack_tail[-1], str):
                found[f"{stack_tail[-2]}.{stack_tail[-1]}"] += 1
            else:
                found["<UNRESOLVED STACK_GLOBAL>"] += 1
            stack_tail = stack_tail[:-2] + [None]
        elif name in STRING_OPS:
            stack_tail.append(arg if isinstance(arg, str) else None)
        elif name in GET_OPS:
            stack_tail.append(memo.get(arg))
        elif name in PUT_OPS:
            memo[arg] = stack_tail[-1] if stack_tail else None
        elif name == "MEMOIZE":
            memo[len(memo)] = stack_tail[-1] if stack_tail else None
        elif op.stack_after:
            # # any other pushing opcode: push a non-string placeholder
            stack_tail.append(None)
        stack_tail = stack_tail[-8:]
    return found, ops, proto


def classify(g):
    mod, _, attr = g.rpartition(".")
    top = mod.split(".")[0]
    if g.startswith("<UNRESOLVED"):
        return "UNKNOWN"
    if top in DANGEROUS_MODULES or attr in DANGEROUS_NAMES:
        return "DANGEROUS"
    if mod.startswith(SAFE_MODULE_PREFIXES):
        return "ok"
    return "UNKNOWN"


def main():
    out_txt, paths = sys.argv[1], sys.argv[2:]
    lines = ["# Pickle globals referenced by checkpoints (pickletools opcode scan; nothing was unpickled)", ""]
    bad_total = 0
    for p in paths:
        lines.append(f"## {p}")
        if zipfile.is_zipfile(p):
            with zipfile.ZipFile(p) as z:
                members = z.namelist()
                pkls = [m for m in members if m.endswith(".pkl")]
                other_kinds = collections.Counter(
                    "data/<n>" if "/data/" in m and m.rsplit("/", 1)[-1].isdigit() else m.split("/", 1)[-1]
                    for m in members if not m.endswith(".pkl"))
                lines.append(f"format: torch zip; members: {len(members)}; pickle members: {pkls}")
                lines.append(f"non-pickle members: {dict(other_kinds)}")
                blobs = [(m, z.read(m)) for m in pkls]
        else:
            with open(p, "rb") as fh:
                blobs = [("<raw pickle>", fh.read())]
            lines.append("format: legacy raw pickle (first pickle only scanned)")
        for m, data in blobs:
            found, ops, proto = scan_pickle(data)
            lines.append(f"pickle member {m}: protocol {proto}, {len(data):,} bytes, "
                         f"REDUCE={ops.get('REDUCE', 0)}, BUILD={ops.get('BUILD', 0)}, "
                         f"BINPERSID={ops.get('BINPERSID', 0)}, NEWOBJ={ops.get('NEWOBJ', 0) + ops.get('NEWOBJ_EX', 0)}, "
                         f"INST/OBJ={ops.get('INST', 0) + ops.get('OBJ', 0)}")
            lines.append(f"{'count':>8}  {'verdict':<9}  global")
            for g, c in sorted(found.items()):
                v = classify(g)
                if v != "ok":
                    bad_total += 1
                lines.append(f"{c:>8}  {v:<9}  {g}")
        lines.append("")
    verdict = "ALL GLOBALS ALLOW-LISTED (torch/collections/numpy/builtins-type)" if bad_total == 0 \
        else f"STOP: {bad_total} non-allow-listed global(s) found"
    lines.append(f"Result: {verdict}")
    with open(out_txt, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0 if bad_total == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
