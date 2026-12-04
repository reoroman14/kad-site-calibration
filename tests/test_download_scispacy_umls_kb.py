# Task 11: synthetic test for scripts/download_scispacy_umls_kb.py. Serves FAKE files from a local HTTP server
# on 127.0.0.1 (no internet, nothing UMLS-derived), in %TEMP%\kad_umls_synth (deleted at the end).
#   .\.venv-nlp\Scripts\python.exe -I .\tests\test_download_scispacy_umls_kb.py
import functools
import hashlib
import http.server
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "download_scispacy_umls_kb.py"
sys.path.insert(0, str(REPO / "scripts"))
import download_scispacy_umls_kb as D  # noqa: E402

ROOT = Path(tempfile.gettempdir()) / "kad_umls_synth"
checks = 0


def check(cond, msg):
    global checks
    checks += 1
    if not cond:
        raise SystemExit(f"FAIL: {msg}")
    print(f"PASS: {msg}")


def run(*args):
    r = subprocess.run([sys.executable, "-I", str(SCRIPT)] + [str(x) for x in args], capture_output=True, text=True,
                       timeout=300)
    return r.returncode, r.stdout + r.stderr


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


srv = None
try:
    shutil.rmtree(ROOT, ignore_errors=True)
    served = ROOT / "server"
    for rel, _, _ in D.FILES:
        p = served / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(os.urandom(4096 + len(rel)))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(served)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    dest = ROOT / "models" / "scispacy_umls_2022AB"

    code, o = run("--dest", dest, "--base-url", base)
    check(code == 2 and "licence" in o and not dest.exists(), "without --licence-approved: exit 2, nothing downloaded")
    code, o = run("--licence-approved", "--dest", REPO / "outputs" / "kb", "--base-url", base)
    check(code != 0 and "inside the code repository" in o, "refuses a destination inside the code repository")
    code, o = run("--licence-approved", "--dest", ROOT / "physionet" / "kb", "--base-url", base)
    check(code != 0 and "PhysioNet" in o, "refuses a destination inside a PhysioNet folder")
    code, o = run("--licence-approved", "--dest", dest, "--base-url", base, "--min-free-gb", 1e9)
    check(code == 3 and "not enough disk" in o, "stops when free space is too low (exit 3)")

    # # a stale partial file must be replaced (this server ignores Range -> restart from zero)
    dest.mkdir(parents=True)
    (dest / "nmslib_index.bin.part").write_bytes(b"junk")
    code, o = run("--licence-approved", "--dest", dest, "--base-url", base)
    check(code == 0, f"download exits 0 (exit {code})")
    ok = all(hashlib.sha256((dest / n).read_bytes()).digest() == hashlib.sha256((served / r).read_bytes()).digest()
             for r, n, _ in D.FILES)
    check(ok, "all 6 files arrive byte-identical under their local names")
    check(not list(dest.glob("*.part")), "no .part file left")
    man = (dest / "kb_sha256.txt").read_text(encoding="utf-8").splitlines()
    check(len(man) == 6 and all(len(x.split()[0]) == 64 for x in man), "SHA256 list written next to the files")
    code, o = run("--licence-approved", "--dest", dest, "--base-url", base)
    check(code == 0 and o.count("skipped") == 6, "second run skips the 6 present files")
    (dest / "concept_aliases.json").unlink()
    srv.shutdown()
    srv = None
    code, o = run("--licence-approved", "--dest", dest, "--base-url", base)
    check(code == 4 and "resume" in o and not (dest / "concept_aliases.json").exists(),
          "server unreachable: exit 4, no broken final file")
    check(set(D.FILES[i][1] for i in range(6)) == set(
        ["umls_2022_ab_cat0129.jsonl", "umls_semantic_type_tree.tsv", "nmslib_index.bin", "tfidf_vectorizer.joblib",
         "tfidf_vectors_sparse.npz", "concept_aliases.json"]), "local names match what the builder expects")
finally:
    if srv:
        srv.shutdown()
    shutil.rmtree(ROOT, ignore_errors=True)
check(not ROOT.exists(), "temporary folder deleted")
print(f"ALL {checks} CHECKS PASSED")
