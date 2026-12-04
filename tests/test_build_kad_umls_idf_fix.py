# Task 24: synthetic tests for the TF-IDF vectoriser fix in scripts/build_kad_umls_file.py (IDF restored from the
# pre-1.5 private _idf_diag, self-check against stored alias vectors, exit code 5, summary copy).
# Uses ONLY invented strings and a tiny mock linker, in %TEMP%\kad_umls_idf_synth (deleted at the end).
#   .\.venv-nlp\Scripts\python.exe -I -X utf8 .\tests\test_build_kad_umls_idf_fix.py
import csv
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "build_kad_umls_file.py"
sys.path.insert(0, str(REPO / "scripts"))
import build_kad_umls_file as B  # noqa: E402

PY = sys.executable
ROOT = Path(tempfile.gettempdir()) / "kad_umls_idf_synth"
checks = 0


def check(cond, msg):
    global checks
    checks += 1
    if not cond:
        raise SystemExit(f"FAIL: {msg}")
    print(f"PASS: {msg}")


def run(*args):
    cmd = [PY, "-I", "-X", "utf8", str(SCRIPT)] + [str(x) for x in args]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    return r.returncode, r.stdout, r.stderr


def synthetic_strings(n, seed):
    rng = np.random.default_rng(seed)
    syll = ["pleu", "ral", "car", "dio", "meg", "aly", "pneu", "mo", "nia", "ede", "ma", "lung", "nod", "ule", "fib",
            "ro", "sis", "her", "nia", "ate", "lec", "ta", "zor", "quix", "vel"]
    return [" ".join("".join(rng.choice(syll, rng.integers(2, 5))) for _ in range(rng.integers(1, 4)))
            for _ in range(n)]


def fitted_vectorizer(texts):
    # # scispaCy's settings (char_wb 3-grams, l2, smooth idf, min_df 1 here because the corpus is tiny)
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 3), norm="l2", use_idf=True, smooth_idf=True,
                           dtype=np.float32).fit(texts)


def old_style(vec, keep_idf_diag=True):
    # # what a scikit-learn 1.1.2 pickle looks like after loading with a newer version: no idf_, only _idf_diag
    t = vec._tfidf
    idf = np.asarray(t.idf_, dtype=np.float64)
    t.__dict__.pop("idf_", None)
    if keep_idf_diag:
        t.__dict__["_idf_diag"] = sp.diags(idf, offsets=0, shape=(len(idf), len(idf)), format="csr")
    return vec


def save_float16_npz(path, X):
    X = sp.csr_matrix(X)
    np.savez(path, data=X.data.astype(np.float16), indices=X.indices, indptr=X.indptr, format=np.array(b"csr"),
             shape=np.array(X.shape))


shutil.rmtree(ROOT, ignore_errors=True)
ROOT.mkdir(parents=True)
try:
    aliases = synthetic_strings(3000, 0)
    vec = fitted_vectorizer(aliases)
    ref = vec.transform(aliases).astype(np.float64)

    # ---------------------------------------------------------------- restore_idf on a pickled old-style object
    old = old_style(vec)
    joblib.dump(old, ROOT / "vec_old.joblib")
    loaded = joblib.load(ROOT / "vec_old.joblib")
    check(not hasattr(loaded._tfidf, "idf_") and "_idf_diag" in loaded._tfidf.__dict__,
          "pickled old-style vectoriser: no idf_, only _idf_diag after loading")
    no_idf = loaded.transform(aliases).astype(np.float64)
    gap = abs(no_idf - ref).max()
    check(gap > 1e-3, f"without the fix the installed scikit-learn transforms without IDF (max |diff| {gap:.3f})")
    check(B.restore_idf(loaded) is True, "restore_idf returns True for an object with only _idf_diag")
    check(loaded._tfidf.idf_.dtype == np.float64 and loaded._tfidf.idf_.shape == (len(loaded.vocabulary_),),
          "restored idf_ is a float64 vector of vocabulary length")
    fixed = loaded.transform(aliases).astype(np.float64)
    check(abs(fixed - ref).max() < 1e-6, "after restore_idf the vectoriser reproduces the IDF-weighted vectors")
    check(B.restore_idf(loaded) is False, "restore_idf is a no-op when idf_ exists (second call)")
    modern = fitted_vectorizer(aliases)
    before = modern._tfidf.idf_.copy()
    check(B.restore_idf(modern) is False and np.array_equal(modern._tfidf.idf_, before),
          "restore_idf leaves a modern vectoriser unchanged")

    # ---------------------------------------------------------------- stored vectors (float16 npz) and self-check
    save_float16_npz(ROOT / "tfidf_vectors_sparse.npz", ref)
    stored = B.load_alias_vectors(ROOT / "tfidf_vectors_sparse.npz")
    check(stored.shape == ref.shape and stored.dtype == np.float32 and abs(stored - ref).max() < 1e-3,
          "load_alias_vectors reads the float16 npz as float32 CSR")
    good = B.vectorizer_self_check(fixed_vec := loaded, aliases, stored, n=1000, seed=0)
    check(good["passed"] and good["min_cosine"] >= 0.999 and good["n"] == 1000,
          f"self-check passes for the restored vectoriser (min cosine {good['min_cosine']:.6f})")
    bad_vec = old_style(fitted_vectorizer(aliases), keep_idf_diag=False)
    bad = B.vectorizer_self_check(bad_vec, aliases, stored, n=1000, seed=0)
    check(not bad["passed"] and bad["min_cosine"] < 0.999,
          f"self-check rejects a vectoriser without IDF (min cosine {bad['min_cosine']:.4f})")
    again = B.vectorizer_self_check(fixed_vec, aliases, stored, n=1000, seed=0)
    check(again == good, "self-check is deterministic (fixed seed)")
    try:
        B.vectorizer_self_check(fixed_vec, aliases[:-1], stored)
        raised = False
    except B.VectorizerCheckError:
        raised = True
    check(raised, "self-check refuses an alias list whose length differs from the stored vectors")

    # ---------------------------------------------------------------- end to end: exit code 5, nothing written
    build = ROOT / "build"
    build.mkdir()
    for n in ("study_captions.jsonl", "row_index.csv", "fg_radgraph_metric.csv"):
        (build / n).write_text("", encoding="utf-8")
    kb = ROOT / "kb"
    kb.mkdir()
    for n in B.KB_FILES:
        (kb / n).write_bytes(b"")                      # # placeholders: the vectoriser is checked before they load
    joblib.dump(old_style(fitted_vectorizer(aliases), keep_idf_diag=False), kb / "tfidf_vectorizer.joblib")
    (kb / "concept_aliases.json").write_text(json.dumps(aliases), encoding="utf-8")
    save_float16_npz(kb / "tfidf_vectors_sparse.npz", ref)
    out = ROOT / "derived" / "v_umls_idf"
    code, so, se = run("--build-dir", build, "--out", out, "--linker-ready", "--kb-dir", kb)
    msg = [ln for ln in se.strip().splitlines() if "STOPPED" in ln]
    check(code == B.EXIT_VECTORIZER_CHECK == 5, f"vectoriser without IDF: exit code 5 (got {code})")
    check(len(msg) == 1 and "self-check failed" in msg[0] and "min cosine" in msg[0],
          "one-line STOPPED message with the cosine only")
    check(not any(a in so + se for a in aliases[:200]), "no alias string in the console output")
    check(not out.exists() and not Path(str(out) + ".incomplete").exists(), "nothing written on exit 5")
    # # a restorable old-style vectoriser passes the check and continues to the KB load (the placeholder KB then fails)
    joblib.dump(old_style(fitted_vectorizer(aliases)), kb / "tfidf_vectorizer.joblib")
    code, so, se = run("--build-dir", build, "--out", out, "--linker-ready", "--kb-dir", kb)
    check(code not in (0, 5) and "self-check failed" not in se, "old-style vectoriser with _idf_diag passes the self-check")

    # ---------------------------------------------------------------- mock build: settings and summary copy
    mb = ROOT / "mockbuild"
    mb.mkdir()
    caps = ["Small left pleural effusion. No pneumothorax.", "Mild pulmonary edema.", "The lungs are clear."]
    with open(mb / "row_index.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["row", "subject_id", "study_id", "dicom_id", "split", "ViewPosition"])
        for i in range(3):
            w.writerow([i, 10000000 + i, 50000000 + i, f"d{i:04d}", "train", "PA"])
    with open(mb / "fg_radgraph_metric.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image_path", "normal"])
        for i in range(3):
            w.writerow([str(ROOT / "img" / f"p{10000000 + i}" / f"s{50000000 + i}" / f"d{i:04d}.jpg"), 0])
    with open(mb / "study_captions.jsonl", "w", encoding="utf-8") as fh:
        for i, c in enumerate(caps):
            fh.write(json.dumps({"study_id": 50000000 + i, "mode": "findings+impression", "caption": c}) + "\n")
    mock = ROOT / "mock.json"
    mock.write_text(json.dumps({"concepts": {"CX00001": {"name": "concept 1", "types": ["T047"], "definition": True}},
                                "aliases": {"pleural effusion": [["CX00001", 0.99]]}}), encoding="utf-8")
    logs = ROOT / "logs"
    logs.mkdir()
    (logs / "umls_build_summary.json").write_text('{"first": "build"}', encoding="utf-8")
    repo_logs_before = set(p.name for p in (REPO / "logs").iterdir())
    o1 = ROOT / "derived" / "mock_a_umls"
    code, so, se = run("--build-dir", mb, "--out", o1, "--linker-ready", "--mock-linker", mock, "--workers", 1)
    check(code == 0, f"mock build exits 0 (exit {code})")
    st = json.loads((o1 / "umls_run_settings.json").read_text(encoding="utf-8"))
    check("vectorizer" in st and st["vectorizer"] is None, "settings record the vectoriser block (None for the mock)")
    check(set(p.name for p in (REPO / "logs").iterdir()) == repo_logs_before,
          "mock build without --summary-copy-dir writes nothing into the code folder's logs")
    o2 = ROOT / "derived" / "mock_b_umls"
    code, so, se = run("--build-dir", mb, "--out", o2, "--linker-ready", "--mock-linker", mock, "--workers", 1,
                       "--summary-copy-dir", logs)
    dest = logs / "umls_build_summary_mock_b_umls.json"
    check(code == 0 and dest.is_file(), "summary copied to logs\\umls_build_summary_<out folder>.json")
    check(json.loads(dest.read_text(encoding="utf-8")) == json.loads((o2 / "umls_build_summary.json").read_text(
        encoding="utf-8")), "the copy equals the build's umls_build_summary.json")
    check(json.loads((logs / "umls_build_summary.json").read_text(encoding="utf-8")) == {"first": "build"},
          "logs\\umls_build_summary.json of the first build is not overwritten")
    first = dest.read_bytes()
    p2 = B.copy_summary(o2 / "umls_build_summary.json", logs, "mock_b_umls")
    check(p2 != dest and dest.read_bytes() == first and p2.name.startswith("umls_build_summary_mock_b_umls_"),
          "an existing summary copy is never overwritten (a timestamped name is used)")
    check("umls_build_summary_mock_b_umls" in so and "aggregate summary copied" in so,
          "console names the copy (file name only)")
finally:
    shutil.rmtree(ROOT, ignore_errors=True)
check(not ROOT.exists(), "temporary folder deleted")
print(f"ALL {checks} CHECKS PASSED")
