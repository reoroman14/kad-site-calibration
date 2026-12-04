# Task 23 step 1: sanity check of the scispaCy UMLS linker as used for file B (offline, aggregates only).
#
# The linker is built exactly as in build_kad_umls_file.py (ScispacyUmlsLinker: k 30, threshold 0.7, ef_search 200,
# definition filter 0.95, at most 5 entities per mention), with the TF-IDF vectorizer that was pickled with
# scikit-learn 1.1.2 and is loaded here with the installed version.
#   1. self-retrieval: 2,000 aliases sampled (default_rng(0)) from the ANN alias table, plus 1,000 aliases of concepts
#      with TUI T033 or T047 (default_rng(1)); top-1 / top-5 = the alias's own concept (any CUI the alias belongs to)
#      is the first / among the first 5 linked entities (after the linker rules), and the same for the raw candidates.
#   2. 30 hand-written radiology phrases (ours): pass = top-1 linked concept's canonical name equals the phrase
#      (case-insensitive) or the phrase is one of the concept's aliases (case-insensitive).
#   3. version check without scikit-learn 1.1.x: the KB ships the alias TF-IDF vectors computed at build time
#      (sklearn 1.1.2, stored as float16); the loaded vectorizer must reproduce them for the sampled aliases. Plus
#      ANN top-1 vs exact (brute-force cosine over all stored alias vectors) top-1 agreement.
#
# DATA PROTECTION (UMLS licence): no concept name, alias, CUI or definition is printed or written; only rates and
# counts, and our own phrases with a failure type. Network connections are blocked.
#
# Usage: .venv-nlp\Scripts\python.exe -I -X utf8 scripts\umls_linker_check_task23.py
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_kad_umls_file as bk  # noqa: E402
import mimic_common as mc  # noqa: E402

PHRASES = ["pleural effusion", "pneumothorax", "cardiomegaly", "atelectasis", "consolidation", "pulmonary edema",
           "pneumonia", "emphysema", "pulmonary nodule", "lung mass", "rib fracture", "hiatal hernia",
           "pleural thickening", "interstitial lung disease", "pulmonary fibrosis", "bronchiectasis", "tuberculosis",
           "lung abscess", "pericardial effusion", "mediastinal widening", "aortic aneurysm", "scoliosis", "kyphosis",
           "subcutaneous emphysema", "pneumomediastinum", "hydropneumothorax", "empyema", "granuloma",
           "calcified granuloma", "lobar collapse"]
TUIS = {"T033", "T047"}
N_ALL, N_TUI = 2000, 1000


def summary(msg):
    print(f"SUMMARY {msg}", flush=True)


def ranks(own, linked):
    # # position (0-based) of the first linked CUI that belongs to `own`, or None
    for i, (cui, _) in enumerate(linked):
        if cui in own:
            return i
    return None


def raw_ranked(cands):
    # # raw candidates ranked like the linker (max similarity, descending; stable on the CUI-sorted list)
    return sorted([(c.concept_id, float(max(c.similarities))) for c in cands], key=lambda x: -x[1])


def self_retrieval(lk, aliases, batch=500):
    import numpy as np
    pos_rules, pos_raw, n_amb, top1_cuis = [], [], 0, []
    own_scores, own_has_def = [], []
    why = {"own_concept_not_in_candidates": 0, "dropped_by_definition_filter": 0, "dropped_by_threshold": 0,
           "cut_by_max_entities": 0}
    nolink = 0
    for s in range(0, len(aliases), batch):
        chunk = aliases[s:s + batch]
        cands = lk.cg(chunk, lk.k)
        for a, c in zip(chunk, cands):
            own = lk.kb.alias_to_cuis[a]
            n_amb += len(own) > 1
            raw = [(x.concept_id, float(max(x.similarities)),
                    lk.kb.cui_to_entity[x.concept_id].definition is not None) for x in c]
            linked = lk.rules.apply(raw)
            nolink += not linked
            pr = ranks(own, linked)
            pos_rules.append(pr)
            pos_raw.append(ranks(own, raw_ranked(c)))
            top1_cuis.append(linked[0][0] if linked else None)
            mine = [r for r in raw if r[0] in own]
            if mine:
                best = max(mine, key=lambda r: r[1])
                own_scores.append(best[1])
                own_has_def.append(any(r[2] for r in mine))
            if pr is None:
                if not mine:
                    why["own_concept_not_in_candidates"] += 1
                elif all(r[1] <= lk.rules.threshold for r in mine):
                    why["dropped_by_threshold"] += 1
                elif all((not r[2] and r[1] < lk.rules.no_def) or r[1] <= lk.rules.threshold for r in mine):
                    why["dropped_by_definition_filter"] += 1
                else:
                    why["cut_by_max_entities"] += 1
    n = len(aliases)
    f = lambda pos, t: float(np.mean([p is not None and p < t for p in pos]))  # noqa: E731
    sc = np.array(own_scores)
    return {"n": n, "top1_linked": f(pos_rules, 1), "top5_linked": f(pos_rules, 5),
            "top1_raw_candidates": f(pos_raw, 1), "top5_raw_candidates": f(pos_raw, 5),
            "own_concept_not_linked": float(np.mean([p is None for p in pos_rules])),
            "no_linked_entity_at_all": int(nolink), "own_not_linked_reasons": why,
            "own_concept_in_candidates": int(len(sc)),
            "own_score_quantiles_min_p05_p50": [float(sc.min()), float(np.percentile(sc, 5)), float(np.median(sc))],
            "own_score_ge_0.95": float(np.mean(sc >= 0.95)),
            "own_concept_has_definition": float(np.mean(own_has_def)),
            "aliases_shared_by_several_concepts": int(n_amb)}, top1_cuis


def phrase_check(lk):
    res, fails = [], []
    cands = lk.cg(PHRASES, lk.k)
    for ph, c in zip(PHRASES, cands):
        raw = [(x.concept_id, float(max(x.similarities)),
                lk.kb.cui_to_entity[x.concept_id].definition is not None) for x in c]
        linked = lk.rules.apply(raw)
        if not c:
            kind = "no candidate"
        elif not linked:
            kind = "below threshold"
        else:
            e = lk.kb.cui_to_entity[linked[0][0]]
            ok = (e.canonical_name or "").lower() == ph.lower() or ph.lower() in {x.lower() for x in e.aliases}
            kind = None if ok else "other concept"
        tui_ok = bool(linked) and bool(TUIS.intersection(lk.kb.cui_to_entity[linked[0][0]].types))
        res.append({"phrase": ph, "pass": kind is None, "failure": kind, "top1_score": linked[0][1] if linked else None,
                    "top1_in_T033_T047": tui_ok})
        if kind:
            fails.append((ph, kind))
    return res, fails, [r for r in cands]


def vector_check(lk, idx, aliases_all, tfidf_path):
    # # stored alias vectors (sklearn 1.1.2, float16) vs the loaded vectorizer's transform
    import numpy as np
    import scipy.sparse as sp
    # # scipy sparse does not support float16: read the npz arrays and cast the data to float32
    with np.load(tfidf_path) as z:
        fmt = str(z["format"].item() if z["format"].shape == () else z["format"])
        fmt = fmt.decode() if isinstance(fmt, bytes) else fmt
        mk = {"csr": sp.csr_matrix, "csc": sp.csc_matrix}[fmt.strip("b'")]
        stored = mk((z["data"].astype(np.float32), z["indices"], z["indptr"]), shape=tuple(z["shape"])).tocsr()
    assert stored.shape[0] == len(aliases_all)
    new = lk.cg.vectorizer.transform([aliases_all[i] for i in idx]).tocsr().astype(np.float64)
    old = stored[idx].astype(np.float64)
    same_pattern = int(sum((new[i].indices.size == old[i].indices.size and
                            np.array_equal(np.sort(new[i].indices), np.sort(old[i].indices))) for i in range(len(idx))))
    diff = abs(new - old)
    cos = np.asarray((new.multiply(old)).sum(axis=1)).ravel() / (
        np.sqrt(np.asarray(new.multiply(new).sum(axis=1)).ravel()) *
        np.sqrt(np.asarray(old.multiply(old).sum(axis=1)).ravel()))
    return stored, {"n": len(idx), "vocabulary_size": int(len(lk.cg.vectorizer.vocabulary_)),
                    "stored_vectors_shape": list(stored.shape), "same_nonzero_pattern": same_pattern,
                    "max_abs_diff": float(diff.max()) if diff.nnz else 0.0,
                    "min_cosine": float(cos.min()), "float16_half_ulp_at_1": 2.0 ** -11}


def exact_top1(lk, stored, texts, batch=20):
    # # brute-force cosine of each text against every stored alias vector -> set of CUIs of the best alias
    import numpy as np
    norms = np.sqrt(np.asarray(stored.multiply(stored).sum(axis=1)).ravel()).astype(np.float64)
    norms[norms == 0] = 1.0
    stT = stored.T.tocsr().astype(np.float32)
    out = []
    for s in range(0, len(texts), batch):
        q = lk.cg.vectorizer.transform(texts[s:s + batch]).astype(np.float32)
        sim = (q @ stT).toarray() / norms[None, :]
        best = sim.argmax(axis=1)
        for r, b in enumerate(best):
            if sim[r, b] <= 0:
                out.append((set(), 0.0))
                continue
            top = np.where(sim[r] >= sim[r, b] - 1e-6)[0]
            cuis = set()
            for t in top:
                cuis |= lk.kb.alias_to_cuis[lk.cg.ann_concept_aliases_list[t]]
            out.append((cuis, float(sim[r, b])))
    return out


def run_checks(lk, a, idx_all, idx_tui, aliases_all, tag):
    import numpy as np
    res = {}
    summary(f"---- {tag} ----")
    res["self_retrieval_all"], top1_all = self_retrieval(lk, [aliases_all[i] for i in idx_all])
    res["self_retrieval_T033_T047"], top1_tui = self_retrieval(lk, [aliases_all[i] for i in idx_tui])
    for k in ("self_retrieval_all", "self_retrieval_T033_T047"):
        r = res[k]
        summary(f"{k}: n {r['n']}; top-1 {r['top1_linked']:.4f}, top-5 {r['top5_linked']:.4f} (linked, after the "
                f"build's rules); raw candidates top-1 {r['top1_raw_candidates']:.4f}, top-5 "
                f"{r['top5_raw_candidates']:.4f}; own concept not linked {r['own_concept_not_linked']:.4f} "
                f"(reasons {r['own_not_linked_reasons']}; no linked entity at all {r['no_linked_entity_at_all']}); own "
                f"score min/p05/median {[round(x, 4) for x in r['own_score_quantiles_min_p05_p50']]}, share >= 0.95 "
                f"{r['own_score_ge_0.95']:.4f}; own concept has a definition {r['own_concept_has_definition']:.4f}; "
                f"aliases shared by several concepts {r['aliases_shared_by_several_concepts']}")
    ph, fails, ph_cands = phrase_check(lk)
    res["phrases"] = ph
    res["phrases_pass"], res["phrases_fail"] = sum(r["pass"] for r in ph), len(fails)
    summary(f"phrases: {res['phrases_pass']} pass, {res['phrases_fail']} fail; top-1 linked concept in T033/T047 for "
            f"{sum(r['top1_in_T033_T047'] for r in ph)} of {len(ph)}")
    for p, kind in fails:
        summary(f"phrase fail: '{p}' -> {kind}")
    # # version check substitute
    stored, res["vector_reproduction"] = vector_check(lk, np.concatenate([idx_all, idx_tui]), aliases_all,
                                                      os.path.join(a.kb_dir, "tfidf_vectors_sparse.npz"))
    v = res["vector_reproduction"]
    summary(f"TF-IDF reproduction (loaded vectorizer vs stored build-time alias vectors, {v['n']} aliases): same "
            f"non-zero pattern {v['same_nonzero_pattern']}/{v['n']}; max |diff| {v['max_abs_diff']:.2e} (float16 storage); "
            f"min cosine {v['min_cosine']:.6f}; vocabulary {v['vocabulary_size']}")
    texts = [aliases_all[i] for i in idx_all] + PHRASES
    ann_top1 = top1_all + [(r[0][0] if r else None) for r in
                           [lk.rules.apply([(x.concept_id, float(max(x.similarities)),
                                             lk.kb.cui_to_entity[x.concept_id].definition is not None) for x in c])
                            for c in ph_cands]]
    ex = exact_top1(lk, stored, texts)
    agree = [(t is not None and t in e[0]) for t, e in zip(ann_top1, ex)]
    linked_n = sum(t is not None for t in ann_top1)
    res["ann_vs_exact_top1"] = {"n": len(texts), "n_with_linked_top1": linked_n,
                                "agreement_among_linked": float(sum(agree) / max(1, linked_n)),
                                "agreement_aliases": float(np.mean(agree[:N_ALL])),
                                "agreement_phrases": float(np.mean(agree[N_ALL:]))}
    e = res["ann_vs_exact_top1"]
    summary(f"ANN top-1 linked concept vs exact brute-force best alias: agreement {e['agreement_among_linked']:.4f} of "
            f"{e['n_with_linked_top1']} linked (aliases {e['agreement_aliases']:.4f}, phrases "
            f"{e['agreement_phrases']:.4f})")
    res["pass_criterion"] = {"self_retrieval_top1_ge_0.95": res["self_retrieval_all"]["top1_linked"] >= 0.95,
                             "phrases_ge_27": res["phrases_pass"] >= 27}
    res["passed"] = all(res["pass_criterion"].values())
    summary(f"{tag}: step 1 criterion {'PASSED' if res['passed'] else 'FAILED'}: {res['pass_criterion']}")
    return res, top1_all + top1_tui, ann_top1[N_ALL:]


def main():
    import numpy as np
    import sklearn
    ap = argparse.ArgumentParser()
    ap.add_argument("--kb-dir", default=mc.P["scispacy_umls_kb"])
    ap.add_argument("--out", default=os.path.join(mc.P["kad_runs"], "task23_linker_check", "linker_check.json"))
    ap.add_argument("--k", type=int, default=30)
    ap.add_argument("--ef-search", type=int, default=200)
    ap.add_argument("--threshold", type=float, default=0.7)
    ap.add_argument("--as-built-only", action="store_true",
                    help="# Task 24: check the loader as built (no second, in-memory IDF-restored phase)")
    a = ap.parse_args()
    if sys.flags.utf8_mode != 1:
        raise SystemExit("run with -X utf8 (scispaCy opens its KB files without an encoding)")
    if mc.is_inside(Path(a.out), mc.REPO_ROOT):
        raise SystemExit("REFUSED: output inside the code folder")
    bk.block_network()
    t0 = time.perf_counter()
    import warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        rules = bk._LinkRules(a.threshold, 0.95, True, 5)
        lk = bk.ScispacyUmlsLinker(a.kb_dir, rules, a.k, a.ef_search)
    warn_types = sorted({type(x.message).__name__ if not isinstance(x.message, str) else "str" for x in w}
                        | {x.category.__name__ for x in w})
    summary(f"linker loaded in {time.perf_counter() - t0:.0f} s: {lk.n_concepts} concepts, "
            f"{len(lk.cg.ann_concept_aliases_list)} ANN aliases; scikit-learn {sklearn.__version__}; warning "
            f"categories while loading: {warn_types}")
    aliases_all = lk.cg.ann_concept_aliases_list
    rng = np.random.default_rng(0)
    idx_all = np.sort(rng.choice(len(aliases_all), N_ALL, replace=False))
    tui_pool = [i for i, al in enumerate(aliases_all)
                if any(TUIS.intersection(lk.kb.cui_to_entity[c].types) for c in lk.kb.alias_to_cuis[al])]
    idx_tui = np.sort(np.random.default_rng(1).choice(len(tui_pool), N_TUI, replace=False))
    idx_tui = np.array([tui_pool[i] for i in idx_tui])
    res = {"settings": {"k": a.k, "ef_search": a.ef_search, "threshold": a.threshold, "no_definition_threshold": 0.95,
                        "filter_for_definitions": True, "max_entities_per_mention": 5,
                        "sampling": "all: default_rng(0).choice(n_aliases, 2000, replace=False); T033/T047: "
                                    "default_rng(1).choice over aliases with >= 1 concept of TUI T033 or T047"},
           "versions": {"scikit_learn": sklearn.__version__, "numpy": np.__version__},
           "load_warning_categories": warn_types, "n_concepts": lk.n_concepts, "n_ann_aliases": len(aliases_all),
           "n_aliases_T033_T047": len(tui_pool)}
    t1 = time.perf_counter()
    r0, t_alias0, t_ph0 = run_checks(lk, a, idx_all, idx_tui, aliases_all, "as loaded (scikit-learn " + sklearn.__version__ + ")")
    res["as_loaded"] = r0
    res["loader_vectorizer_info"] = getattr(lk, "vectorizer_info", None)
    if a.as_built_only:
        res["passed"] = r0["passed"]
        res["seconds"] = time.perf_counter() - t0
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=1)
        summary(f"loader vectoriser info: {res['loader_vectorizer_info']}")
        summary(f"step 1 (as built, fixed loader) {'PASSED' if res['passed'] else 'FAILED'}; checks "
                f"{time.perf_counter() - t1:.0f} s")
        return 0
    # # the 2023 pickle keeps the IDF in the pre-1.5 private attribute _idf_diag; recent scikit-learn reads idf_,
    # # which is missing, and then transforms without IDF. Restore it in memory only (KB files and venv unchanged).
    tf = lk.cg.vectorizer._tfidf
    res["vectorizer"] = {"has_idf_": hasattr(tf, "idf_"), "has__idf_diag": "_idf_diag" in tf.__dict__}
    tf.idf_ = np.asarray(tf.__dict__["_idf_diag"].diagonal(), dtype=np.float64)
    r1, t_alias1, t_ph1 = run_checks(lk, a, idx_all, idx_tui, aliases_all, "IDF restored from _idf_diag")
    res["idf_restored"] = r1
    ag = lambda x, y: float(np.mean([u == v for u, v in zip(x, y)]))  # noqa: E731
    res["top1_agreement_as_loaded_vs_idf_restored"] = {
        "aliases_all_2000": ag(t_alias0[:N_ALL], t_alias1[:N_ALL]), "aliases_T033_T047_1000": ag(t_alias0[N_ALL:], t_alias1[N_ALL:]),
        "phrases_30": ag(t_ph0, t_ph1)}
    summary(f"top-1 linked concept agreement, as loaded vs IDF restored: {res['top1_agreement_as_loaded_vs_idf_restored']}")
    res["passed"] = r0["passed"]
    res["seconds"] = time.perf_counter() - t0
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    summary(f"step 1 (as built) {'PASSED' if res['passed'] else 'FAILED'}; checks "
            f"{time.perf_counter() - t1:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
