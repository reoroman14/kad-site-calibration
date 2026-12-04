# Task 11: build KAD's MIMIC-CXR training file B, radgraph_umls.json (scispaCy NER + UMLS entity linking).
# Roman runs it; Claude Code never does. Format and rules: docs/KAD_file_B_spec.md.
#
#   B  radgraph_umls.json   JSON list, element i <-> data row i of fg_radgraph_metric.csv (file A):
#                           {"study_id", "caption": [sentences], "entities": [{"sentence", "negated",
#                            "entity": [{"Entity", "Concept", "CUI", "TUI", "Score"}, ...]}, ...]}
#
# Reads (never modifies) from --build-dir (Task 10 output; default kad_build_current in configs/paths.yaml, = v2):
#   study_captions.jsonl, row_index.csv, fg_radgraph_metric.csv
# Writes ONLY into a NEW folder (default kad_build_umls, = v2_umls): built in <out>.incomplete, renamed
# after the checks pass. <out>.incomplete\umls_study_cache.jsonl makes the run resumable (same command again).
#
# UMLS LICENCE GUARD: the UMLS-linked knowledge base may be used only after Roman's UMLS licence is approved.
# The script stops unless --linker-ready is given explicitly.
#
# DATA PROTECTION:
# - Prints aggregates only (counts, quantiles, TUI counts, times). Never prints report text, a sentence,
#   an entity string, a CUI list of a report, an ID or a path of an individual data file.
# - Fully offline: the linker is loaded from local files (--kb-dir), and outgoing network connections are
#   blocked inside this process and its workers.
#
# TF-IDF VECTORISER (Task 24): the KB's vectoriser was pickled with scikit-learn 1.1.2; newer versions drop its IDF
# silently. The loader restores idf_ from _idf_diag and, before anything is written, checks that 1,000 aliases
# (seed 0) reproduce their stored vectors (min cosine >= 0.999). Failure: exit code 5, one line, nothing written.
# idf_restored, the self-check cosines and the scikit-learn version go to umls_run_settings.json / the summary.
# After success an aggregate copy of umls_build_summary.json is written to <code>\logs\umls_build_summary_<out>.json.
#
# Exit codes: 0 OK; 1 refused; 2 --linker-ready missing; 4 verification failed; 5 vectoriser self-check failed.
#
# Run with the NLP venv and UTF-8 mode (scispaCy opens its KB files without an encoding):
#   .\.venv-nlp\Scripts\python.exe -I -X utf8 .\scripts\build_kad_umls_file.py --linker-ready   (see RUN_UMLS_FILE_B.md)
import argparse
import csv
import datetime
import gc
import json
import multiprocessing as mp
import os
import re
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mimic_common as mc  # noqa: E402

# # Task 24: the scispaCy vectoriser was pickled with scikit-learn 1.1.2, which keeps the IDF in the private attribute
# # _tfidf._idf_diag; scikit-learn >= 1.5 reads _tfidf.idf_ and, if it is missing, silently transforms WITHOUT IDF
# # (Task 23). restore_idf() sets idf_ from _idf_diag, and the self-check below refuses any vectoriser that does not
# # reproduce the stored alias vectors (tfidf_vectors_sparse.npz, built with IDF).
VECTORIZER_CHECK_N = 1000
VECTORIZER_CHECK_SEED = 0
VECTORIZER_MIN_COSINE = 0.999
EXIT_VECTORIZER_CHECK = 5
SUMMARY_COPY_PREFIX = "umls_build_summary_"
CACHE_NAME = "umls_study_cache.jsonl"
SETTINGS_NAME = "umls_run_settings.json"
OUT_NAME = "radgraph_umls.json"
SUMMARY_NAME = "umls_build_summary.json"
KB_FILES = {  # file name in --kb-dir -> role (as published by scispaCy 0.6.2, 2023-04-23 build, UMLS 2022AB)
    "umls_2022_ab_cat0129.jsonl": "knowledge base (concepts, aliases, types, definitions)",
    "umls_semantic_type_tree.tsv": "semantic type tree",
    "nmslib_index.bin": "ANN index",
    "tfidf_vectorizer.joblib": "TF-IDF vectoriser",
    "tfidf_vectors_sparse.npz": "TF-IDF vectors",
    "concept_aliases.json": "concept aliases",
}
NEG_WORDS = re.compile(r"\b(no|none|normal)\b", re.IGNORECASE)  # paper, Section 3.4 (sentence-level rule)
WS = re.compile(r"\s+")

LICENCE_MSG = (
    "STOPPED: --linker-ready was not given.\n"
    "The scispaCy UMLS linker knowledge base is derived from the UMLS Metathesaurus. It may be downloaded and\n"
    "used only after the UMLS licence (UTS account) is APPROVED. When it is approved: run the one-time\n"
    "download (RUN_UMLS_FILE_B.md, step 1), then repeat this command with --linker-ready.")


# ============================== offline guard ==============================

def block_network():
    # # no outgoing connection can be opened from this process (report text can never leave the machine)
    import socket

    def _blocked(*_a, **_k):
        raise RuntimeError("network access is disabled in build_kad_umls_file.py")

    socket.socket.connect = _blocked
    socket.socket.connect_ex = _blocked
    socket.create_connection = _blocked


# ============================== worker side: tokenise, sentences, NER, abbreviations ==============================

_NLP = None


def _init_worker(model, abbreviations):
    global _NLP
    block_network()
    import spacy
    _NLP = spacy.load(model, exclude=["lemmatizer"])
    if abbreviations:
        import scispacy.abbreviation  # noqa: F401  (registers the factory)
        _NLP.add_pipe("abbreviation_detector")


def _parse_batch(args):
    # # items: [(study_id, text)] -> [(study_id, [sentence strings], [(sentence_idx, surface, link_string)])]
    items, nlp_batch = args
    out = []
    texts = [t for _, t in items]
    for (sid, _), doc in zip(items, _NLP.pipe(texts, batch_size=nlp_batch)):
        sents, start_to_idx = [], {}
        for s in doc.sents:
            t = s.text.strip()
            if t:
                start_to_idx[s.start] = len(sents)
                sents.append(t)
        has_abbr = doc.has_extension("abbreviations")
        ments = []
        for ent in doc.ents:
            surface = ent.text.strip()
            idx = start_to_idx.get(ent.sent.start)
            if not surface or idx is None:
                continue
            link = surface
            if has_abbr:  # # same rule as scispacy/linking.py EntityLinker.__call__ (0.6.2)
                lf = ent._.long_form
                if lf is not None and not isinstance(lf, str):
                    link = lf.text
                elif isinstance(lf, str):
                    link = lf
            ments.append((idx, surface, link))
        out.append((sid, sents, ments))
    return out


# ============================== main side: TF-IDF vectoriser fix (Task 24) ==============================

class VectorizerCheckError(RuntimeError):
    pass


def restore_idf(vectorizer):
    # # -> True if idf_ was restored from the pre-1.5 private _idf_diag (float64 diagonal), False if nothing to do
    import numpy as np
    t = getattr(vectorizer, "_tfidf", None)
    if t is None or hasattr(t, "idf_") or "_idf_diag" not in t.__dict__:
        return False
    t.idf_ = np.asarray(t.__dict__["_idf_diag"].diagonal(), dtype=np.float64).ravel()
    return True


def load_alias_vectors(path):
    # # tfidf_vectors_sparse.npz is stored as float16, which scipy.sparse cannot handle: rebuild it as float32 CSR
    import numpy as np
    import scipy.sparse as sp
    with np.load(path) as z:
        fmt = z["format"].item()
        fmt = fmt.decode() if isinstance(fmt, bytes) else str(fmt)
        cls = {"csr": sp.csr_matrix, "csc": sp.csc_matrix}[fmt]
        return cls((z["data"].astype(np.float32), z["indices"], z["indptr"]), shape=tuple(z["shape"])).tocsr()


def vectorizer_self_check(vectorizer, aliases, stored, n=VECTORIZER_CHECK_N, seed=VECTORIZER_CHECK_SEED,
                          min_cosine=VECTORIZER_MIN_COSINE):
    # # transform n aliases (default_rng(seed)) and compare with their stored vectors row by row (cosine)
    import numpy as np
    if stored.shape[0] != len(aliases):
        raise VectorizerCheckError("the alias list and the stored alias vectors differ in length")
    idx = np.sort(np.random.default_rng(seed).choice(len(aliases), min(n, len(aliases)), replace=False))
    new = vectorizer.transform([aliases[i] for i in idx]).tocsr().astype(np.float64)
    old = stored[idx].astype(np.float64)
    num = np.asarray(new.multiply(old).sum(axis=1)).ravel()
    den = (np.sqrt(np.asarray(new.multiply(new).sum(axis=1)).ravel())
           * np.sqrt(np.asarray(old.multiply(old).sum(axis=1)).ravel()))
    cos = np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)
    return {"n": int(len(idx)), "seed": int(seed), "min_cosine": float(cos.min()),
            "median_cosine": float(np.median(cos)), "required_min_cosine": float(min_cosine),
            "passed": bool(cos.min() >= min_cosine)}


def copy_summary(summary_path, dest_dir, out_name):
    # # aggregates-only copy of umls_build_summary.json to logs\umls_build_summary_<out folder>.json; never overwrites
    import shutil
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{SUMMARY_COPY_PREFIX}{out_name}.json"
    if dest.exists():
        dest = dest_dir / f"{SUMMARY_COPY_PREFIX}{out_name}_{datetime.datetime.now():%Y%m%d_%H%M%S}.json"
    shutil.copyfile(summary_path, dest)
    return dest


# ============================== main side: linkers ==============================

class _LinkRules:
    # # scispacy/linking.py EntityLinker.__call__ (0.6.2), applied to raw (cui, score) candidates
    def __init__(self, threshold, no_definition_threshold, filter_for_definitions, max_entities_per_mention):
        self.threshold = threshold
        self.no_def = no_definition_threshold
        self.filter_defs = filter_for_definitions
        self.max_ents = max_entities_per_mention

    def apply(self, cands):
        # # cands: [(cui, score, has_definition)] -> sorted [(cui, score)]
        pred = []
        for cui, score, has_def in cands:
            if self.filter_defs and not has_def and score < self.no_def:
                continue
            if score > self.threshold:
                pred.append((cui, score))
        return sorted(pred, reverse=True, key=lambda x: x[1])[: self.max_ents]


class ScispacyUmlsLinker:
    name = "scispacy-umls"

    def __init__(self, kb_dir, rules, k, ef_search):
        import joblib
        import sklearn
        from scispacy.candidate_generation import (CandidateGenerator, LinkerPaths,
                                                   load_approximate_nearest_neighbours_index)
        from scispacy.linking_utils import UmlsKnowledgeBase
        d = Path(kb_dir)
        paths = LinkerPaths(ann_index=str(d / "nmslib_index.bin"), tfidf_vectorizer=str(d / "tfidf_vectorizer.joblib"),
                            tfidf_vectors=str(d / "tfidf_vectors_sparse.npz"),
                            concept_aliases_list=str(d / "concept_aliases.json"))
        # # vectoriser first (Task 24): restore the IDF and self-check it before the large KB and ANN index load
        vectorizer = joblib.load(paths.tfidf_vectorizer)
        idf_restored = restore_idf(vectorizer)
        with open(paths.concept_aliases_list, encoding="utf-8") as fh:
            aliases = json.load(fh)
        stored = load_alias_vectors(paths.tfidf_vectors)
        chk = vectorizer_self_check(vectorizer, aliases, stored)
        del stored
        gc.collect()
        self.vectorizer_info = {"idf_restored": idf_restored, "self_check_n": chk["n"], "self_check_seed": chk["seed"],
                                "self_check_min_cosine": round(chk["min_cosine"], 6),
                                "self_check_median_cosine": round(chk["median_cosine"], 6),
                                "self_check_required_min_cosine": chk["required_min_cosine"],
                                "scikit_learn": sklearn.__version__}
        if not chk["passed"]:
            raise VectorizerCheckError(f"min cosine {chk['min_cosine']:.4f} < {chk['required_min_cosine']} on "
                                       f"{chk['n']} aliases (idf restored: {idf_restored})")
        kb = UmlsKnowledgeBase(file_path=str(d / "umls_2022_ab_cat0129.jsonl"),
                               types_file_path=str(d / "umls_semantic_type_tree.tsv"))
        self.cg = CandidateGenerator(ann_index=load_approximate_nearest_neighbours_index(paths, ef_search=ef_search),
                                     tfidf_vectorizer=vectorizer, ann_concept_aliases_list=aliases, kb=kb)
        self.kb, self.rules, self.k = kb, rules, k
        self.n_concepts = len(kb.cui_to_entity)

    def link(self, strings):
        if not strings:
            return []
        out = []
        for cands in self.cg(strings, self.k):
            raw = [(c.concept_id, float(max(c.similarities)),
                    self.kb.cui_to_entity[c.concept_id].definition is not None) for c in cands]
            out.append(self.rules.apply(raw))
        return out

    def concept(self, cui):
        e = self.kb.cui_to_entity[cui]
        return e.canonical_name, list(e.types)


class MockLinker:
    # # TESTS ONLY: a tiny fake linker read from a JSON file
    # # {"concepts": {cui: {"name", "types", "definition": bool}}, "aliases": {lower-case string: [[cui, score]]}}
    name = "MOCK"

    def __init__(self, path, rules):
        with open(path, encoding="utf-8") as fh:
            m = json.load(fh)
        self.concepts, self.aliases, self.rules = m["concepts"], m["aliases"], rules
        self.n_concepts = len(self.concepts)

    def link(self, strings):
        return [self.rules.apply([(c, float(s), bool(self.concepts[c].get("definition", True)))
                                  for c, s in self.aliases.get(x.lower(), [])]) for x in strings]

    def concept(self, cui):
        c = self.concepts[cui]
        return c["name"], list(c["types"])


# ============================== helpers ==============================

def study_result(sid, sents, ments, linked, linker, tuis):
    # # one study -> (result dict, counters)
    groups = {}
    n_linked = 0
    for (idx, surface, _), cands in zip(ments, linked):
        if not cands:
            continue
        n_linked += 1
        cui, score = cands[0]
        name, types = linker.concept(cui)
        if not tuis.intersection(types):
            continue
        groups.setdefault(idx, []).append({"Entity": surface, "Concept": name or None, "CUI": cui, "TUI": types,
                                           "Score": round(score, 4)})
    ents = [{"sentence": i, "negated": bool(NEG_WORDS.search(sents[i])), "entity": groups[i]} for i in sorted(groups)]
    return ({"study_id": int(sid), "caption": sents, "entities": ents},
            {"mentions": len(ments), "linked": n_linked})


def quantiles(xs):
    if not xs:
        return {}
    xs = sorted(xs)
    q = lambda p: round(xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))], 4)  # noqa: E731
    return {"min": q(0), "p05": q(0.05), "p25": q(0.25), "median": q(0.5), "p75": q(0.75), "p95": q(0.95), "max": q(1)}


def read_cache(path):
    # # -> {study_id: (result_json_string, counters)}; a torn last line (crash during a write) is cut off
    done = {}
    if not path.is_file():
        return done
    good_end = 0
    with open(path, "rb") as fh:
        for line in fh:
            try:
                rec = json.loads(line)
                done[int(rec["study_id"])] = (json.dumps(rec["result"], ensure_ascii=True), rec["n"])
                good_end += len(line)
            except (ValueError, KeyError):
                break
    if good_end < path.stat().st_size:
        with open(path, "r+b") as fh:
            fh.truncate(good_end)
    return done


def check_no_empty(obj):
    # # True if no dict key is '' and no string value is empty, anywhere; required list fields are lists
    if isinstance(obj, dict):
        return all(k != "" and check_no_empty(v) for k, v in obj.items())
    if isinstance(obj, list):
        return all(check_no_empty(v) for v in obj)
    if isinstance(obj, str):
        return obj.strip() != ""
    return True


def element_ok(e):
    if not (isinstance(e, dict) and isinstance(e.get("caption"), list) and isinstance(e.get("entities"), list)):
        return False
    for g in e["entities"]:
        if not (isinstance(g, dict) and isinstance(g.get("entity"), list) and g["entity"]):
            return False
        if not all(isinstance(s, dict) and isinstance(s.get("Entity"), str) and s["Entity"].strip() for s in g["entity"]):
            return False
    return check_no_empty(e)


# ============================== main ==============================

def main():
    ap = argparse.ArgumentParser(description="Build KAD file B (radgraph_umls.json). See RUN_UMLS_FILE_B.md.")
    ap.add_argument("--build-dir", default=mc.P["kad_build_current"], help="# Task 10 output (read only)")
    ap.add_argument("--out", default=mc.P["kad_build_umls"], help="# NEW output folder")
    ap.add_argument("--linker-ready", action="store_true",
                    help="# REQUIRED: confirms the UMLS licence is approved and the KB was downloaded")
    ap.add_argument("--kb-dir", default=mc.P["scispacy_umls_kb"], help="# local scispaCy UMLS linker files")
    ap.add_argument("--model", default="en_core_sci_sm")
    ap.add_argument("--tuis", nargs="+", default=["T033", "T047"], help="# semantic types to keep (top concept)")
    ap.add_argument("--threshold", type=float, default=0.7)
    ap.add_argument("--no-definition-threshold", type=float, default=0.95)
    ap.add_argument("--no-filter-for-definitions", action="store_true")
    ap.add_argument("--max-entities-per-mention", type=int, default=5)
    ap.add_argument("--k", type=int, default=30)
    ap.add_argument("--ef-search", type=int, default=200)
    ap.add_argument("--no-abbreviations", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 2)))
    ap.add_argument("--studies-per-task", type=int, default=200)
    ap.add_argument("--nlp-batch-size", type=int, default=64)
    ap.add_argument("--keep-cache", action="store_true", help="# keep the per-study cache after success")
    ap.add_argument("--summary-copy-dir", default=None,
                    help="# where the aggregate summary copy goes after success (default: <code>\\logs for the real "
                         "linker; no copy with the mock linker unless given)")
    ap.add_argument("--mock-linker", default=None, help=argparse.SUPPRESS)  # # synthetic tests only
    a = ap.parse_args()

    # # ---- 1) licence guard (before anything else)
    if not a.linker_ready:
        print(LICENCE_MSG, file=sys.stderr)
        return 2
    block_network()
    t0 = time.perf_counter()

    # # ---- 2) path rules
    build, out = Path(a.build_dir), Path(a.out)
    tmp = Path(str(out) + ".incomplete")
    mc.refuse_inside_repo(out, tmp)
    if mc.is_inside(out, build) or mc.is_inside(build, out):
        raise SystemExit("REFUSED: the output folder must be a NEW folder next to the build folder, not inside or over it")
    if out.exists():
        raise SystemExit("REFUSED: the output folder already exists; choose a new version folder")
    if a.mock_linker and any("physionet" in str(p).lower() for p in (build.resolve(), out.resolve())):
        raise SystemExit("REFUSED: the mock linker is for synthetic tests only")
    inputs = {n: build / n for n in ("study_captions.jsonl", "row_index.csv", "fg_radgraph_metric.csv")}
    for p in inputs.values():
        if not p.is_file():
            raise SystemExit("REFUSED: an input file is missing in --build-dir (study_captions.jsonl, row_index.csv, "
                             "fg_radgraph_metric.csv)")
    if not a.mock_linker:
        if not sys.flags.utf8_mode:
            raise SystemExit("REFUSED: run Python in UTF-8 mode (python -I -X utf8 ...); scispaCy reads its KB "
                             "files without an explicit encoding")
        missing = [f for f in KB_FILES if not (Path(a.kb_dir) / f).is_file()]
        if missing:
            raise SystemExit(f"STOPPED: {len(missing)} of {len(KB_FILES)} linker files are missing in --kb-dir. Run the "
                             "one-time KB download first (RUN_UMLS_FILE_B.md, step 1; only after licence approval).")

    # # ---- linker (main process only; the KB needs ~10+ GB RAM, so it is never copied into the workers). Loaded
    # # before anything is written: the TF-IDF vectoriser self-check (Task 24) must pass before any linking.
    rules = _LinkRules(a.threshold, a.no_definition_threshold, not a.no_filter_for_definitions,
                       a.max_entities_per_mention)
    tl = time.perf_counter()
    if a.mock_linker:
        print("MOCK LINKER (synthetic test only)")
        linker = MockLinker(a.mock_linker, rules)
    else:
        print("loading the UMLS linker from local files (a few minutes) ...")
        try:
            linker = ScispacyUmlsLinker(a.kb_dir, rules, a.k, a.ef_search)
        except VectorizerCheckError as err:
            print(f"STOPPED (exit {EXIT_VECTORIZER_CHECK}): TF-IDF vectoriser self-check failed: {err}; nothing was "
                  "written (see RUN_UMLS_FILE_B.md)", file=sys.stderr)
            return EXIT_VECTORIZER_CHECK
    vinfo = getattr(linker, "vectorizer_info", None)
    print(f"linker {linker.name}: {linker.n_concepts} concepts, loaded in {time.perf_counter() - tl:.0f} s")
    if vinfo:
        print(f"TF-IDF vectoriser: idf restored {vinfo['idf_restored']}; self-check on {vinfo['self_check_n']} aliases: "
              f"min cosine {vinfo['self_check_min_cosine']:.6f}, median {vinfo['self_check_median_cosine']:.6f} "
              f"(required >= {vinfo['self_check_required_min_cosine']}); scikit-learn {vinfo['scikit_learn']}")

    settings = {"model": a.model, "tuis": sorted(a.tuis), "threshold": a.threshold,
                "no_definition_threshold": a.no_definition_threshold,
                "filter_for_definitions": not a.no_filter_for_definitions,
                "max_entities_per_mention": a.max_entities_per_mention, "k": a.k, "ef_search": a.ef_search,
                "abbreviations": not a.no_abbreviations, "linker": "mock" if a.mock_linker else "scispacy-umls",
                "vectorizer": vinfo}
    resumed = tmp.exists()
    if resumed:
        sp = tmp / SETTINGS_NAME
        old = json.loads(sp.read_text(encoding="utf-8")) if sp.is_file() else None
        if old != settings:
            raise SystemExit("REFUSED: an .incomplete folder from a run with different settings exists; "
                             "use the same settings or a new --out")
    else:
        tmp.mkdir(parents=True)
        (tmp / SETTINGS_NAME).write_text(json.dumps(settings, indent=2), encoding="utf-8")

    # # ---- 3) inputs: row order (row_index.csv) and one caption per study
    row_study, row_dicom = [], []
    with open(inputs["row_index.csv"], encoding="utf-8", newline="") as fh:
        r = csv.DictReader(fh)
        for i, rec in enumerate(r):
            if int(rec["row"]) != i:
                raise SystemExit("FAILED: row_index.csv rows are not numbered 0..N-1 in order")
            row_study.append(int(rec["study_id"]))
            row_dicom.append(rec["dicom_id"])
    needed = set(row_study)
    captions, cap_modes = {}, {}
    with open(inputs["study_captions.jsonl"], encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            sid = int(rec["study_id"])
            if sid in needed:
                captions[sid] = WS.sub(" ", rec.get("caption") or "").strip()
                cap_modes[rec.get("mode", "?")] = cap_modes.get(rec.get("mode", "?"), 0) + 1
    no_caption = len(needed - set(captions))
    print(f"rows {len(row_study)}; studies {len(needed)}; studies without a caption record {no_caption}; "
          f"empty captions {sum(1 for s in needed if not captions.get(s))}")

    # # ---- 4) cache (resume)
    cache_path = tmp / CACHE_NAME
    done = read_cache(cache_path)
    done = {s: v for s, v in done.items() if s in needed}
    pending = sorted(s for s in needed if s not in done)
    print(f"{'resuming' if resumed else 'new run'}: {len(done)} studies cached, {len(pending)} to process")

    # # ---- 5) the linker was loaded and self-checked above
    tuis = set(a.tuis)

    # # ---- 6) process pending studies: workers parse, the main process links and appends to the cache
    tp = time.perf_counter()
    n_new = 0
    if pending:
        tasks = [([(s, captions.get(s, "")) for s in pending[i:i + a.studies_per_task]], a.nlp_batch_size)
                 for i in range(0, len(pending), a.studies_per_task)]
        workers = max(1, min(a.workers, len(tasks)))
        print(f"parsing with {workers} worker processes ({a.model}), {len(tasks)} tasks")
        ctx = mp.get_context("spawn")
        next_report = time.perf_counter() + 60
        with ctx.Pool(workers, initializer=_init_worker, initargs=(a.model, not a.no_abbreviations)) as pool, \
                open(cache_path, "a", encoding="utf-8") as cf:
            for batch in pool.imap_unordered(_parse_batch, tasks):
                strings = [m[2] for _, _, ments in batch for m in ments]
                linked = linker.link(strings)
                pos = 0
                for sid, sents, ments in batch:
                    res, n = study_result(sid, sents, ments, linked[pos:pos + len(ments)], linker, tuis)
                    pos += len(ments)
                    cf.write(json.dumps({"study_id": int(sid), "n": n, "result": res}, ensure_ascii=True) + "\n")
                    done[int(sid)] = (json.dumps(res, ensure_ascii=True), n)
                cf.flush()
                n_new += len(batch)
                if time.perf_counter() >= next_report or n_new == len(pending):
                    el = time.perf_counter() - tp
                    rate = n_new / max(el, 1e-9)
                    print(f"  studies {n_new}/{len(pending)} ({100 * n_new / len(pending):.1f}%), {rate:.1f} studies/s, "
                          f"ETA {(len(pending) - n_new) / max(rate, 1e-9) / 60:.1f} min", flush=True)
                    next_report = time.perf_counter() + 60
    t_process = time.perf_counter() - tp
    del linker
    gc.collect()

    # # ---- 7) aggregates over ALL studies (cached + new)
    per_study, scores, tui_counts, zero = [], [], {}, 0
    neg_groups = groups_total = mentions = linked_n = 0
    for sid in needed:
        res = json.loads(done[sid][0])
        n = done[sid][1]
        mentions += n["mentions"]
        linked_n += n["linked"]
        k = sum(len(g["entity"]) for g in res["entities"])
        per_study.append(k)
        zero += k == 0
        for g in res["entities"]:
            groups_total += 1
            neg_groups += bool(g["negated"])
            for e in g["entity"]:
                scores.append(e["Score"])
                for t in e["TUI"]:
                    if t in tuis:
                        tui_counts[t] = tui_counts.get(t, 0) + 1

    # # ---- 8) write file B in file A row order, copying each study's result to all its images
    fb = tmp / OUT_NAME
    with open(fb, "w", encoding="ascii") as fh:
        fh.write("[")
        for i, sid in enumerate(row_study):
            fh.write(("," if i else "") + done[sid][0])
        fh.write("]")
    del done
    gc.collect()

    # # ---- 9) verification
    with open(inputs["fg_radgraph_metric.csv"], encoding="utf-8", newline="") as fh:
        rd = csv.reader(fh)
        next(rd)
        a_paths = [row[0] for row in rd]
    with open(fb, encoding="ascii") as fh:
        b = json.load(fh)
    checks = {
        "rows_file_b": len(b), "rows_file_a": len(a_paths), "rows_row_index": len(row_study),
        "file_b_study_order_mismatches": sum(1 for e, s in zip(b, row_study) if e.get("study_id") != s),
        "file_a_path_vs_row_index_mismatches": sum(
            1 for p, s, d in zip(a_paths, row_study, row_dicom)
            if not p.replace("\\", "/").endswith(f"/s{s}/{d}.jpg")),
        "elements_with_empty_or_bad_keys": sum(1 for e in b if not element_ok(e)),
    }
    del b, a_paths
    ok = (checks["rows_file_b"] == checks["rows_file_a"] == checks["rows_row_index"]
          and checks["file_b_study_order_mismatches"] == 0 and checks["file_a_path_vs_row_index_mismatches"] == 0
          and checks["elements_with_empty_or_bad_keys"] == 0)

    summary = {
        "created": datetime.datetime.now().isoformat(timespec="seconds"), "settings": settings,
        "rows": len(row_study), "studies": len(needed), "studies_processed_this_run": n_new,
        "studies_from_cache": len(needed) - n_new, "resumed": resumed,
        "studies_without_caption_record": no_caption, "caption_modes": cap_modes,
        "mentions": mentions, "mentions_linked": linked_n, "entities_kept": sum(per_study),
        "entities_per_study": {"min": min(per_study), "median": statistics.median(per_study), "max": max(per_study),
                               "mean": round(statistics.mean(per_study), 3)} if per_study else {},
        "share_studies_zero_kept_entities": round(zero / max(len(per_study), 1), 4),
        "tui_counts_kept": tui_counts, "kept_entity_linker_score_quantiles": quantiles(scores),
        "sentence_groups": groups_total, "sentence_groups_negated_by_paper_rule": neg_groups,
        "checks": checks, "checks_passed": ok,
        "seconds": {"linking_and_parsing": round(t_process, 1), "total": round(time.perf_counter() - t0, 1)},
    }
    with open(tmp / SUMMARY_NAME, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    # # ---- console: aggregates only
    print(f"studies processed this run {n_new}, from cache {len(needed) - n_new}, total {len(needed)}")
    print(f"mentions {mentions}; linked {linked_n} ({100 * linked_n / max(mentions, 1):.1f}%); "
          f"kept (TUI {sorted(tuis)}) {sum(per_study)}")
    print(f"kept entities per study: {summary['entities_per_study']}; "
          f"studies with zero kept entities {zero} ({100 * summary['share_studies_zero_kept_entities']:.1f}%)")
    print(f"TUI counts (kept entities): {tui_counts}")
    print(f"linker score quantiles (kept entities): {summary['kept_entity_linker_score_quantiles']}")
    print(f"sentence groups {groups_total}, negated by the paper's no/none/normal rule {neg_groups}")
    print(f"checks: {checks}")
    if not ok:
        print("VERIFICATION FAILED: the .incomplete folder was kept for inspection; nothing was renamed", file=sys.stderr)
        return 4
    if not a.keep_cache:
        cache_path.unlink()
    os.rename(tmp, out)
    print(f"elapsed {time.perf_counter() - t0:.0f} s (parsing + linking {t_process:.0f} s); "
          f"written to the new folder {out.name} under {out.parent}")
    copy_dir = a.summary_copy_dir or (None if a.mock_linker else mc.REPO_ROOT / "logs")
    if copy_dir:
        dest = copy_summary(out / SUMMARY_NAME, copy_dir, out.name)
        print(f"aggregate summary copied to {dest.name} in {dest.parent.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
