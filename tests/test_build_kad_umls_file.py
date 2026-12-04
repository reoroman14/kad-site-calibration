# Task 11, step 4: synthetic tests for scripts/build_kad_umls_file.py (file B builder).
# Uses ONLY invented captions, fake IDs and a tiny MOCK linker, in %TEMP%\kad_umls_synth (deleted at the end).
# Needs the NLP venv (scispaCy + en_core_sci_sm):
#   .\.venv-nlp\Scripts\python.exe -I -X utf8 .\tests\test_build_kad_umls_file.py
import csv
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "build_kad_umls_file.py"
sys.path.insert(0, str(REPO / "scripts"))
import build_kad_umls_file as B  # noqa: E402

PY = sys.executable
ROOT = Path(tempfile.gettempdir()) / "kad_umls_synth"
rng = random.Random(7)
checks = 0


def check(cond, msg):
    global checks
    checks += 1
    if not cond:
        raise SystemExit(f"FAIL: {msg}")
    print(f"PASS: {msg}")


def run(*args, utf8=True):
    cmd = [PY, "-I"] + (["-X", "utf8"] if utf8 else []) + [str(SCRIPT)] + [str(x) for x in args]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    return r.returncode, r.stdout + r.stderr


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------------------------------------------------------------- synthetic captions (invented text)
CAPTIONS = [
    "Small left pleural effusion with adjacent atelectasis. No pneumothorax. Heart size is normal.",
    "Findings are consistent with chronic obstructive pulmonary disease (COPD). COPD changes are stable.\n\n"
    "IMPRESSION: Mild pulmonary edema.",
    "",  # # empty caption -> caption [] and entities []
    "The lungs are clear. There is no focal consolidation, pleural effusion or pneumothorax.",
    "Right lower lobe pneumonia. Endotracheal tube terminates 4 cm above the carina.",
    "Cardiomegaly with mild interstitial edema. Possible small bilateral effusions.",
    "Stable appearance of the chest.",
]


def make_build(folder, n_extra=40):
    folder.mkdir(parents=True)
    studies = []
    caps = list(CAPTIONS) + [" ".join(rng.sample(CAPTIONS[:2] + CAPTIONS[3:], 2)) for _ in range(n_extra)]
    for i, cap in enumerate(caps):
        studies.append((10_000_000 + i // 3, 50_000_000 + i * 7, cap))
    rows = []
    for subj, st, _ in studies:
        for _ in range(rng.choice([1, 2, 3])):
            rows.append((subj, st, "-".join(f"{rng.getrandbits(32):08x}" for _ in range(5))))
    rows.sort()
    with open(folder / "row_index.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["row", "subject_id", "study_id", "dicom_id", "split", "ViewPosition"])
        for i, (s, st, d) in enumerate(rows):
            w.writerow([i, s, st, d, "train", "PA"])
    with open(folder / "fg_radgraph_metric.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image_path", "normal", "pleural effusion"])
        for s, st, d in rows:
            w.writerow([str(ROOT / "img" / "files" / f"p{str(s)[:2]}" / f"p{s}" / f"s{st}" / f"{d}.jpg"), 0, 1])
    with open(folder / "study_captions.jsonl", "w", encoding="utf-8") as fh:
        for _, st, cap in studies:
            fh.write(json.dumps({"study_id": st, "mode": "findings+impression" if cap else "empty", "caption": cap}) + "\n")
    return studies, rows


def mock_for(mentions):
    # # deterministic fake concepts for the link strings the real NER produces
    concepts, aliases = {}, {}
    for m in sorted(mentions):
        low = m.lower()
        if any(w in low for w in ("effusion", "pneumothorax", "edema", "pneumonia", "copd", "obstructive", "cardiomegaly")):
            types, score, d = ["T047"], 0.93, True
        elif any(w in low for w in ("atelectasis", "consolidation", "clear", "stable")):
            types, score, d = ["T033"], 0.88, True
        elif "heart" in low or "lung" in low:
            types, score, d = ["T023"], 0.97, True      # # body part -> filtered out by TUI
        elif "tube" in low:
            types, score, d = ["T074", "T033"], 0.9, False  # # no definition, 0.9 < 0.95 -> dropped
        elif "carina" in low:
            types, score, d = ["T033"], 0.65, True       # # below threshold 0.7 -> not linked
        else:
            continue                                     # # no candidate at all
        cui = f"CX{len(concepts):05d}"
        concepts[cui] = {"name": f"concept {len(concepts)}", "types": types, "definition": d}
        # # a runner-up candidate only for kept kinds (for dropped kinds it would legitimately become the top
        # # concept once scispaCy's definition filter removes the first one)
        aliases[low] = [[cui, score]] + ([["CY99999", score - 0.05]] if set(types) & {"T033", "T047"} and d else [])
    concepts["CY99999"] = {"name": "runner-up", "types": ["T047"], "definition": True}
    return {"concepts": concepts, "aliases": aliases}


def expected_results(parsed, mock):
    rules = B._LinkRules(0.7, 0.95, True, 5)
    lk = B.MockLinker.__new__(B.MockLinker)
    lk.concepts, lk.aliases, lk.rules = mock["concepts"], mock["aliases"], rules
    out = {}
    for sid, sents, ments in parsed:
        res, _ = B.study_result(sid, sents, ments, lk.link([m[2] for m in ments]), lk, {"T033", "T047"})
        out[sid] = res
    return out


def kad_text(e):
    # # external/KAD/A3_CLIP/dataset/dataset.py:85-118 without the RadGraph lookup (its except-branch)
    if len(e["entities"]) != 0:
        t = ""
        for g in e["entities"]:
            t += "".join(" [ENT] " + s["Entity"] for s in g["entity"]) + " [SEP] "
        return t
    return "".join(c + " [SEP] " for c in e["caption"])


try:
    shutil.rmtree(ROOT, ignore_errors=True)
    build = ROOT / "derived" / "kad" / "v1"
    studies, rows = make_build(build)
    in_hash = {p.name: sha(p) for p in build.iterdir()}
    out = ROOT / "derived" / "kad" / "v1_umls"

    # # parse in-process with the same worker code to know the real NER mentions, then build the mock from them
    B._init_worker("en_core_sci_sm", True)
    caps = {st: B.WS.sub(" ", cap).strip() for _, st, cap in studies}
    parsed = B._parse_batch(([(st, caps[st]) for st in sorted(caps)], 32))
    all_links = {m[2] for _, _, ments in parsed for m in ments}
    mock = mock_for(all_links)
    mock_path = ROOT / "mock_linker.json"
    mock_path.write_text(json.dumps(mock), encoding="utf-8")
    expected = expected_results(parsed, mock)
    check(any(m[1] != m[2] for _, _, ments in parsed for m in ments),
          "abbreviation detector resolves at least one short form (COPD) to its long form for linking")

    # ---------------------------------------------------------------- guard and refusals
    code, o = run("--build-dir", build, "--out", out, "--mock-linker", mock_path)
    check(code == 2 and "UMLS licence" in o and "--linker-ready" in o, "without --linker-ready: stops (exit 2) with the licence message")
    check(not out.exists() and not Path(str(out) + ".incomplete").exists(), "without --linker-ready: nothing is created")
    code, o = run("--build-dir", build, "--out", REPO / "outputs" / "v1_umls", "--linker-ready", "--mock-linker", mock_path)
    check(code != 0 and "inside the code repository" in o and not (REPO / "outputs" / "v1_umls.incomplete").exists(),
          "refuses an output inside the code repository")
    code, o = run("--build-dir", build, "--out", build / "umls", "--linker-ready", "--mock-linker", mock_path)
    check(code != 0 and "NEW folder" in o, "refuses an output inside the input build folder")
    code, o = run("--build-dir", build, "--out", build, "--linker-ready", "--mock-linker", mock_path)
    check(code != 0 and "REFUSED" in o, "refuses writing over the input build folder (v1)")
    fake_phys = ROOT / "physionet_sim" / "v1"
    shutil.copytree(build, fake_phys)
    code, o = run("--build-dir", fake_phys, "--out", ROOT / "physionet_sim" / "v1_umls", "--linker-ready",
                  "--mock-linker", mock_path)
    check(code != 0 and "synthetic tests only" in o, "refuses the mock linker on a PhysioNet path")
    shutil.rmtree(ROOT / "physionet_sim")
    code, o = run("--build-dir", build, "--out", ROOT / "x_umls", "--linker-ready", "--kb-dir", ROOT / "nokb", utf8=False)
    check(code != 0 and "UTF-8 mode" in o, "real linker refuses to run without Python UTF-8 mode")
    code, o = run("--build-dir", build, "--out", ROOT / "x_umls", "--linker-ready", "--kb-dir", ROOT / "nokb")
    check(code != 0 and "6 of 6 linker files are missing" in o and not (ROOT / "x_umls.incomplete").exists(),
          "real linker with no KB files: stops before creating anything and points to the download step")

    # ---------------------------------------------------------------- full run with the mock linker
    code, o = run("--build-dir", build, "--out", out, "--linker-ready", "--mock-linker", mock_path,
                  "--workers", 2, "--studies-per-task", 5, "--keep-cache")
    check(code == 0, f"mock build exits 0 (exit {code})")
    check(out.is_dir() and not Path(str(out) + ".incomplete").exists(), "output renamed from .incomplete; no .incomplete left")
    fb = out / "radgraph_umls.json"
    raw = fb.read_bytes()
    check(all(b < 128 for b in raw), "file B is pure ASCII (loads with KAD's encoding-less open() on Windows)")
    b = json.loads(raw)
    check(isinstance(b, list) and len(b) == len(rows), f"file B is a list with one element per file A row ({len(rows)})")
    check([e["study_id"] for e in b] == [st for _, st, _ in rows], "element order equals row_index.csv")
    check(all(b[i] == b[j] for i in range(len(rows)) for j in range(i + 1, min(i + 4, len(rows)))
              if rows[i][1] == rows[j][1]), "all images of a study carry the identical study result")
    by_study = {e["study_id"]: e for e in b}
    check(all(by_study[s] == expected[s] for s in expected), "every study result equals the independently computed expectation")
    check(all(set(e) == {"study_id", "caption", "entities"} for e in b), "elements have exactly study_id, caption, entities")
    ents = [s for e in b for g in e["entities"] for s in g["entity"]]
    check(ents and all(set(s) == {"Entity", "Concept", "CUI", "TUI", "Score"} for s in ents), "sub-entity fields")
    check(all(set(s["TUI"]) & {"T033", "T047"} for s in ents), "only top concepts with TUI T033/T047 are kept")
    top = {a: mock["concepts"][c[0][0]] | {"score": c[0][1]} for a, c in mock["aliases"].items()}
    dropped_kinds = {a for a, t in top.items() if t["types"] == ["T023"] or t["score"] < 0.7
                     or (not t["definition"] and t["score"] < 0.95)}
    link_of = {(sid, m[1]): m[2].lower() for sid, _, ments in parsed for m in ments}
    check(dropped_kinds and not any(link_of.get((e["study_id"], s["Entity"])) in dropped_kinds
                                    for e in b for g in e["entities"] for s in g["entity"]),
          f"body-part TUI, below-threshold and no-definition candidates are dropped ({len(dropped_kinds)} such mentions)")
    check(all(g["entity"] for e in b for g in e["entities"]), "no empty sentence group (no bare [SEP])")
    check(all(0 <= g["sentence"] < len(e["caption"]) for e in b for g in e["entities"]), "group sentence index valid")
    empty_sid = studies[2][1]
    check(by_study[empty_sid] == {"study_id": empty_sid, "caption": [], "entities": []}, "empty caption -> caption [] and entities []")
    s0 = by_study[studies[0][1]]
    check(len(s0["caption"]) == 3 and [g["negated"] for g in s0["entities"]] == [
        bool(B.NEG_WORDS.search(s0["caption"][g["sentence"]])) for g in s0["entities"]],
        "sentence split (3 sentences) and paper negation flag per group")
    texts = [kad_text(e) for e in b]
    check(all(" [SEP]  [SEP] " not in t for t in texts), "KAD text assembly has no empty [SEP] segments")
    zero = [e for e in b if not e["entities"] and e["caption"]]
    check(all(kad_text(e) == "".join(c + " [SEP] " for c in e["caption"]) for e in zero),
          "studies with zero kept entities fall back to caption sentences in KAD")
    summ = json.loads((out / "umls_build_summary.json").read_text(encoding="utf-8"))
    check(summ["checks_passed"] and summ["checks"]["file_b_study_order_mismatches"] == 0 and
          summ["checks"]["file_a_path_vs_row_index_mismatches"] == 0 and summ["checks"]["elements_with_empty_or_bad_keys"] == 0,
          "built-in verification passed (rows, order, file A paths, no empty keys)")
    for key in ("kept entities per study", "zero kept entities", "TUI counts", "linker score quantiles", "elapsed"):
        check(key in o, f"console prints aggregate: {key}")
    leaked = [x for _, st, cap in studies for x in [str(st)] + [s.strip() for s in cap.split(".") if len(s.strip()) > 12] if x in o]
    leaked += [d for _, _, d in rows if d in o or d.split("-")[0] in o]
    src = SCRIPT.read_text(encoding="utf-8").lower()
    leaked += [m for _, _, ments in parsed for _, m, _ in ments if len(m) > 3 and m.lower() in o.lower() and m.lower() not in src]
    check(not leaked, "no study id, dicom id, sentence or entity string in the console output")
    check({p.name: sha(p) for p in build.iterdir()} == in_hash, "input files unchanged (SHA256)")
    check((out / "umls_study_cache.jsonl").is_file(), "--keep-cache keeps the per-study cache")

    # ---------------------------------------------------------------- existing output, resume, settings mismatch
    code, o = run("--build-dir", build, "--out", out, "--linker-ready", "--mock-linker", mock_path)
    check(code != 0 and "already exists" in o, "refuses an existing output folder")
    out2 = ROOT / "derived" / "kad" / "v1_umls_resume"
    inc = Path(str(out2) + ".incomplete")
    inc.mkdir(parents=True)
    shutil.copy(out / "umls_study_cache.jsonl", inc / "umls_study_cache.jsonl")
    lines = (inc / "umls_study_cache.jsonl").read_bytes().splitlines(keepends=True)
    half = len(lines) // 2
    (inc / "umls_study_cache.jsonl").write_bytes(b"".join(lines[:half]) + lines[half][: len(lines[half]) // 2])
    settings = json.loads(json.dumps({"model": "en_core_sci_sm", "tuis": ["T033", "T047"], "threshold": 0.7,
                                      "no_definition_threshold": 0.95, "filter_for_definitions": True,
                                      "max_entities_per_mention": 5, "k": 30, "ef_search": 200, "abbreviations": True,
                                      "linker": "mock", "vectorizer": None}))  # # Task 24: vectoriser block
    pre24 = {k: v for k, v in settings.items() if k != "vectorizer"}
    (inc / "umls_run_settings.json").write_text(json.dumps(pre24), encoding="utf-8")
    code, o = run("--build-dir", build, "--out", out2, "--linker-ready", "--mock-linker", mock_path)
    check(code != 0 and "different settings" in o, "resume refused for an .incomplete folder from before Task 24")
    (inc / "umls_run_settings.json").write_text(json.dumps(dict(settings, threshold=0.5)), encoding="utf-8")
    code, o = run("--build-dir", build, "--out", out2, "--linker-ready", "--mock-linker", mock_path)
    check(code != 0 and "different settings" in o, "resume refused when the settings differ")
    (inc / "umls_run_settings.json").write_text(json.dumps(settings), encoding="utf-8")
    code, o = run("--build-dir", build, "--out", out2, "--linker-ready", "--mock-linker", mock_path, "--workers", 2)
    check(code == 0 and f"resuming: {half} studies cached" in o, f"resume after a crash with a torn cache line ({half} cached)")
    check((out2 / "radgraph_umls.json").read_bytes() == raw, "resumed build is byte-identical to the uninterrupted build")
    check(not (out2 / "umls_study_cache.jsonl").exists(), "cache removed after success by default")

    # ---------------------------------------------------------------- verification failure keeps .incomplete
    bad = ROOT / "derived" / "kad" / "v1_bad"
    shutil.copytree(build, bad)
    lines_a = (bad / "fg_radgraph_metric.csv").read_text(encoding="utf-8").splitlines()
    (bad / "fg_radgraph_metric.csv").write_text("\n".join(lines_a[:-1]) + "\n", encoding="utf-8")
    code, o = run("--build-dir", bad, "--out", ROOT / "derived" / "kad" / "v1_bad_umls", "--linker-ready",
                  "--mock-linker", mock_path)
    check(code == 4 and (ROOT / "derived" / "kad" / "v1_bad_umls.incomplete").is_dir()
          and not (ROOT / "derived" / "kad" / "v1_bad_umls").exists(),
          "row count mismatch with file A: exit 4, nothing renamed")

    # ---------------------------------------------------------------- offline guard
    import socket
    B.block_network()
    try:
        socket.create_connection(("127.0.0.1", 9), timeout=1)
        blocked = False
    except RuntimeError:
        blocked = True
    check(blocked, "block_network() stops outgoing connections")
finally:
    shutil.rmtree(ROOT, ignore_errors=True)
check(not ROOT.exists(), "temporary folder deleted")
print(f"ALL {checks} CHECKS PASSED")
