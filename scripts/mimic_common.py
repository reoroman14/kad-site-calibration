# Shared helpers for the MIMIC-CXR preprocessing scripts (mimic_schema_probe.py, build_kad_mimic_files.py).
#
# DATA PROTECTION: nothing in this module prints data. Callers print aggregates only; IDs, paths, report text
# and entity tokens never go to the console or into the repository.
#
# ---------------------------------------------------------------------------------------------------------
# The functions section_text() and normalize_section_names() below are ported from section_parser.py of the
# MIT-LCP/mimic-cxr repository (https://github.com/MIT-LCP/mimic-cxr, txt/section_parser.py), and
# choose_conclusion_like() follows txt/create_section_files.py of the same repository. Their licence:
#
# MIT License
#
# Copyright (c) 2019 MIT Laboratory for Computational Physiology
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# Changes: docstrings turned into comments; the upstream custom_mimic_cxr_rules() is NOT copied, because it
# contains MIMIC-CXR study identifiers, which must not be stored in this public repository. It can instead
# be read at run time from a local copy of the upstream section_parser.py kept OUTSIDE the repository
# (load_upstream_custom_rules: parsed with ast, never executed).
# ---------------------------------------------------------------------------------------------------------
import ast
import importlib.util
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_kad_paths():
    # # configs/paths.yaml via kadwrap/paths.py, loaded as a plain file so that the kadwrap package __init__
    # # (offline env vars, stubs) is not triggered by these preprocessing scripts
    spec = importlib.util.spec_from_file_location("_kad_paths", REPO_ROOT / "kadwrap" / "paths.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.P


# # every default location (configs/paths.yaml)
P = _load_kad_paths()


# ============================== generic helpers ==============================

def is_inside(path, root):
    p, r = Path(path).resolve(), Path(root).resolve()
    return p == r or r in p.parents


def refuse_inside_repo(*paths):
    for p in paths:
        if p is not None and is_inside(p, REPO_ROOT):
            raise SystemExit("REFUSED: an output / log path is inside the code repository")


def mask_digits(s):
    # # key formats with every digit replaced by '#'
    return re.sub(r"\d", "#", str(s))


STUDY_RE = re.compile(r"(?:^|[/\\])s(\d+)(?:\.txt)?$")
SUBJECT_RE = re.compile(r"(?:^|[/\\])p(\d{3,})(?=[/\\])")


def study_id_from_path(p):
    # # ".../p##/p########/s########.txt" -> the study number after 's' (int), or None
    m = STUDY_RE.search(str(p).strip())
    return int(m.group(1)) if m else None


def subject_id_from_path(p):
    m = SUBJECT_RE.search(str(p).strip())
    return int(m.group(1)) if m else None


def jpg_relpath(subject_id, study_id, dicom_id):
    # # MIMIC-CXR-JPG layout: files/p<first 2 digits>/p<subject>/s<study>/<dicom>.jpg
    s = str(int(subject_id))
    return f"files/p{s[:2]}/p{s}/s{int(study_id)}/{dicom_id}.jpg"


# ============================== section parsing (port of MIT-LCP code) ==============================

def section_text(text):
    # # Splits text into sections. Assumes text is in a radiology report format, e.g.
    # #     COMPARISON:  Chest radiograph dated XYZ.
    # #     IMPRESSION:  ABC...
    # # The section type is determined by the all caps header. Returns (sections, section_names, section_idx).
    p_section = re.compile(r'\n ([A-Z ()/,-]+):\s', re.DOTALL)
    sections = list()
    section_names = list()
    section_idx = list()
    idx = 0
    s = p_section.search(text, idx)
    if s:
        sections.append(text[0:s.start(1)])
        section_names.append('preamble')
        section_idx.append(0)
        while s:
            current_section = s.group(1).lower()
            # # get the start of the text for this section
            idx_start = s.end()
            # # skip past the first newline to avoid some bad parses
            idx_skip = text[idx_start:].find('\n')
            if idx_skip == -1:
                idx_skip = 0
            s = p_section.search(text, idx_start + idx_skip)
            if s is None:
                idx_end = len(text)
            else:
                idx_end = s.start()
            sections.append(text[idx_start:idx_end])
            section_names.append(current_section)
            section_idx.append(idx_start)
    else:
        sections.append(text)
        section_names.append('full report')
        section_idx.append(0)

    section_names = normalize_section_names(section_names)

    # # remove empty impression / findings sections (e.g. a report title that looks like a section)
    for i in reversed(range(len(section_names))):
        if section_names[i] in ('impression', 'findings'):
            if sections[i].strip() == '':
                sections.pop(i)
                section_names.pop(i)
                section_idx.pop(i)

    if ('impression' not in section_names) & ('findings' not in section_names):
        # # create a new section for the final paragraph
        if '\n \n' in sections[-1]:
            sections.append('\n \n'.join(sections[-1].split('\n \n')[1:]))
            sections[-2] = sections[-2].split('\n \n')[0]
            section_names.append('last_paragraph')
            section_idx.append(section_idx[-1] + len(sections[-2]))

    return sections, section_names, section_idx


FREQUENT_SECTIONS = {
    "preamble": "preamble", "impression": "impression", "comparison": "comparison",
    "indication": "indication", "findings": "findings", "examination": "examination",
    "technique": "technique", "history": "history", "comparisons": "comparison",
    "clinical history": "history", "reason for examination": "indication", "notification": "notification",
    "reason for exam": "indication", "clinical information": "history", "exam": "examination",
    "clinical indication": "indication", "conclusion": "impression", "chest, two views": "findings",
    "recommendation(s)": "recommendations", "type of examination": "examination",
    "reference exam": "comparison", "patient history": "history", "addendum": "addendum",
    "comparison exam": "comparison", "date": "date", "comment": "comment",
    "findings and impression": "impression", "wet read": "wet read", "comparison film": "comparison",
    "recommendations": "recommendations", "findings/impression": "impression", "pfi": "history",
    'recommendation': 'recommendations', 'wetread': 'wet read', 'ndication': 'impression',
    'impresson': 'impression', 'imprression': 'impression', 'imoression': 'impression',
    'impressoin': 'impression', 'imprssion': 'impression', 'impresion': 'impression',
    'imperssion': 'impression', 'mpression': 'impression', 'impession': 'impression',
    'findings/ impression': 'impression', 'finding': 'findings', 'findins': 'findings',
    'findindgs': 'findings', 'findgings': 'findings', 'findngs': 'findings', 'findnings': 'findings',
    'finidngs': 'findings', 'idication': 'indication', 'reference findings': 'findings',
    'comparision': 'comparison', 'comparsion': 'comparison', 'comparrison': 'comparison',
    'comparisions': 'comparison',
}
_P_FINDINGS = re.compile('({})'.format('|'.join([
    'chest', 'portable', 'pa and lateral', 'lateral and pa', 'ap and lateral', 'lateral and ap',
    'frontal and', 'two views', 'frontal view', 'pa view', 'ap view', 'one view', 'lateral view',
    'bone window', 'frontal upright', 'frontal semi-upright', 'ribs', 'pa and lat'])))
_MAIN_SECTIONS = ['impression', 'findings', 'history', 'comparison', 'addendum']


def normalize_section_names(section_names):
    # # lower case, map frequent spellings, then main-section substrings, then findings-like headers
    section_names = [s.lower().strip() for s in section_names]
    for i, s in enumerate(section_names):
        if s in FREQUENT_SECTIONS:
            section_names[i] = FREQUENT_SECTIONS[s]
            continue
        main_flag = False
        for m in _MAIN_SECTIONS:
            if m in s:
                section_names[i] = m
                main_flag = True
                break
        if main_flag:
            continue
        if _P_FINDINGS.search(s) is not None:
            section_names[i] = 'findings'
    return section_names


def list_rindex(lst, s):
    # # *last* matching element in a list (create_section_files.py)
    return len(lst) - lst[-1::-1].index(s) - 1


def load_upstream_custom_rules(path):
    # # reads custom_section_names / custom_indices from a LOCAL copy of upstream section_parser.py kept
    # # outside the repository; parsed with ast and literal_eval (the file is never executed)
    if path is None:
        return {}, {}
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    names, idx = {}, {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "custom_mimic_cxr_rules":
            for st in node.body:
                if isinstance(st, ast.Assign) and isinstance(st.targets[0], ast.Name):
                    if st.targets[0].id == "custom_section_names":
                        names = ast.literal_eval(st.value)
                    elif st.targets[0].id == "custom_indices":
                        idx = ast.literal_eval(st.value)
    assert isinstance(names, dict) and isinstance(idx, dict), "upstream custom rules could not be parsed"
    return names, idx


def findings_impression(text, s_stem, custom_names=None, custom_idx=None):
    # # returns (caption, mode). caption = FINDINGS + IMPRESSION (the paper keeps only these two sections).
    # # Fallbacks follow create_section_files.py: last_paragraph, then comparison; then the full text; else ''.
    custom_names = custom_names or {}
    custom_idx = custom_idx or {}
    if s_stem in custom_idx:
        a, b = custom_idx[s_stem]
        cap = text[a:b].strip()
        return cap, ("custom_indices" if cap else "empty")
    sections, names, _ = section_text(text)
    if s_stem in custom_names and custom_names[s_stem] in names:
        cap = sections[list_rindex(names, custom_names[s_stem])].strip()
        return cap, ("custom_section" if cap else "empty")
    parts = []
    for sn in ("findings", "impression"):
        if sn in names:
            t = sections[list_rindex(names, sn)].strip()
            if t:
                parts.append(t)
    has_f = "findings" in names
    has_i = "impression" in names
    if parts:
        mode = "findings+impression" if (has_f and has_i) else ("findings_only" if has_f else "impression_only")
        return "\n".join(parts), mode
    for sn in ("last_paragraph", "comparison"):
        if sn in names:
            t = sections[list_rindex(names, sn)].strip()
            if t:
                return t, f"fallback_{sn}"
    full = text.strip()
    return (full, "fallback_full_text") if full else ("", "empty")


def report_section_flags(text):
    # # (has_findings, has_impression) using the ported section logic
    _, names, _ = section_text(text)
    return "findings" in names, "impression" in names


# ============================== RadGraph helpers ==============================

RADGRAPH_LABELS = ("ANAT-DP", "OBS-DP", "OBS-DA", "OBS-U")
_HEADER_TOKEN = re.compile(r"^[A-Z][A-Z()/,&-]*$")


def entity_label(e):
    # # the PhysioNet page says "labels", the actual files use "label"
    return e.get("label", e.get("labels"))


def graph_entities(value):
    # # entities of one report; inference files have "entities", test.json has "labeler_1"/"labeler_2"
    if "entities" in value:
        return value["entities"]
    if "labeler_1" in value:
        return value["labeler_1"].get("entities", {})
    return {}


def graph_sections(text):
    # # token index ranges of normalised sections inside RadGraph's space-tokenised text.
    # # A header = run of all-caps tokens directly followed by the token ':'. Returns [(name, start, end)].
    toks = text.split(" ") if text else []
    headers = []
    i = 0
    while i < len(toks):
        if toks[i] == ":" and i > 0 and _HEADER_TOKEN.match(toks[i - 1]):
            j = i - 1
            while j - 1 >= 0 and _HEADER_TOKEN.match(toks[j - 1]):
                j -= 1
            run = toks[j:i]
            name = None
            # # longest suffix of the run that normalises to a known section name
            for k in range(len(run)):
                cand = normalize_section_names([" ".join(run[k:])])[0]
                if cand in set(FREQUENT_SECTIONS.values()):
                    name, j = cand, j + k
                    break
            if name is not None:
                headers.append((name, j, i + 1))
        i += 1
    out = []
    for n, (name, hstart, cstart) in enumerate(headers):
        end = headers[n + 1][1] if n + 1 < len(headers) else len(toks)
        out.append((name, cstart, end))
    return out


def scope_entity_ids(value, scope):
    # # which entity ids to keep: 'all', or 'findings_impression' (entities whose start_ix lies in a FINDINGS or
    # # IMPRESSION section of the graph text). Returns (ids, mode) with mode in
    # # {all, sections, no_headers_all, no_fi_sections_all}
    ents = graph_entities(value)
    if scope == "all":
        return list(ents.keys()), "all"
    secs = graph_sections(value.get("text", ""))
    if not secs:
        return list(ents.keys()), "no_headers_all"
    fi = [(a, b) for name, a, b in secs if name in ("findings", "impression")]
    if not fi:
        return list(ents.keys()), "no_fi_sections_all"
    keep = [k for k, e in ents.items() if any(a <= int(e.get("start_ix", -1)) < b for a, b in fi)]
    return keep, "sections"


def renumber_graph(value, keep_ids):
    # # copy of the kept entities with ids renumbered "1".."N" (in order of the original numeric id); only
    # # tokens / label / start_ix / end_ix / relations are kept; relations are re-indexed, relations to dropped
    # # entities are removed. Returns (entities, n_dropped_relations, n_bad_label_dropped)
    ents = graph_entities(value)
    good = [k for k in keep_ids if entity_label(ents[k]) in RADGRAPH_LABELS]
    bad_label = len(keep_ids) - len(good)
    order = sorted(good, key=lambda k: (int(k) if str(k).isdigit() else 10 ** 9, str(k)))
    new_id = {old: str(i + 1) for i, old in enumerate(order)}
    out = {}
    dropped_rel = 0
    for old in order:
        e = ents[old]
        rels = []
        for rel in e.get("relations", []) or []:
            rtype, obj = rel[0], str(rel[1])
            if obj in new_id:
                rels.append([rtype, new_id[obj]])
            else:
                dropped_rel += 1
        out[new_id[old]] = {"tokens": e.get("tokens", ""), "label": entity_label(e),
                            "start_ix": e.get("start_ix"), "end_ix": e.get("end_ix"), "relations": rels}
    return out, dropped_rel, bad_label


# ============================== query labelling ==============================

_SPLIT = re.compile(r"[\s\-/]+")
_STRIP = re.compile(r"^[^a-z0-9]+|[^a-z0-9]+$")


def lemma(w):
    # # simple lemmatisation: lower case, strip punctuation, plural endings
    w = _STRIP.sub("", w.lower())
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith("sses"):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is", "sis")):
        return w[:-1]
    return w


def lemmas(text):
    return [x for x in (lemma(t) for t in _SPLIT.split(str(text))) if x]


def _contains(seq, term, seq_set=None):
    # # term (list of lemmas) occurs as a contiguous subsequence of seq (set lookup for one-word terms)
    n = len(term)
    if n == 1:
        return term[0] in (seq_set if seq_set is not None else seq)
    return any(seq[i:i + n] == term for i in range(len(seq) - n + 1))


class QueryLabeler:
    # # labels the 41 KAD query entities of one report from its RadGraph entities, using the keyword table in
    # # configs/kad_query_keywords.yaml (see that file for the rule and its sources)
    def __init__(self, cfg):
        self.queries = [q["query"] for q in cfg["queries"]]
        assert len(self.queries) == 41, "the keyword table must define exactly 41 queries"
        self.rules = {}
        for q in cfg["queries"]:
            rules = []
            for r in q.get("rules", []):
                rules.append({
                    "terms": [lemmas(t) for t in r["terms"]],
                    "require": [lemmas(t) for t in r.get("require", [])],
                    "exclude": [lemmas(t) for t in r.get("exclude", [])],
                })
            self.rules[q["query"]] = rules
        lab = cfg["labels"]
        self.not_mentioned = int(lab["not_mentioned"])
        self.normal_rule = lab["normal_rule"]
        self.normal_terms = [lemmas(t) for t in cfg.get("normal_terms", [])]
        assert self.normal_rule in ("paper", "task_fallback"), "labels.normal_rule must be paper or task_fallback"
        assert self.not_mentioned in (0, -1), "labels.not_mentioned must be 0 or -1"
        assert "normal" in self.queries and not self.rules["normal"], "'normal' must have no keyword rules"

    def _contexts(self, ents):
        # # per OBS entity: (obs lemmas incl. incoming OBS modifiers, linked anatomy lemmas)
        incoming_mod = {}
        for k, e in ents.items():
            for rtype, obj in (e.get("relations") or []):
                if rtype == "modify":
                    incoming_mod.setdefault(str(obj), []).append(k)
        out = []
        for k, e in ents.items():
            lab = entity_label(e)
            if not lab or not lab.startswith("OBS"):
                continue
            obs = lemmas(e.get("tokens", ""))
            for m in incoming_mod.get(k, []):
                if entity_label(ents[m]) and entity_label(ents[m]).startswith("OBS"):
                    obs += lemmas(ents[m].get("tokens", ""))
            anat = []
            for rtype, obj in (e.get("relations") or []):
                obj = str(obj)
                if rtype == "located_at" and obj in ents and entity_label(ents[obj]) == "ANAT-DP":
                    anat += lemmas(ents[obj].get("tokens", ""))
                    # # one hop of anatomy modifiers in both directions
                    for m in incoming_mod.get(obj, []):
                        if entity_label(ents[m]) == "ANAT-DP":
                            anat += lemmas(ents[m].get("tokens", ""))
                    for r2, o2 in (ents[obj].get("relations") or []):
                        o2 = str(o2)
                        if r2 == "modify" and o2 in ents and entity_label(ents[o2]) == "ANAT-DP":
                            anat += lemmas(ents[o2].get("tokens", ""))
            out.append((lab, obs, anat))
        return out

    def label(self, ents):
        # # returns {query: 1 / 0 / -1} for one report
        ctx = self._contexts(ents)
        found = {q: set() for q in self.queries}
        for lab, obs, anat in ctx:
            both = obs + anat
            obs_set, both_set = set(obs), set(both)
            for q, rules in self.rules.items():
                for r in rules:
                    if not any(_contains(obs, t, obs_set) for t in r["terms"]):
                        continue
                    if r["require"] and not any(_contains(both, t, both_set) for t in r["require"]):
                        continue
                    if r["exclude"] and any(_contains(both, t, both_set) for t in r["exclude"]):
                        continue
                    found[q].add(lab)
                    break
        out = {}
        for q in self.queries:
            if q == "normal":
                continue
            s = found[q]
            out[q] = 1 if "OBS-DP" in s else (-1 if "OBS-U" in s else (0 if "OBS-DA" in s else self.not_mentioned))
        others = [v for q, v in out.items()]
        if self.normal_rule == "paper":
            # # KAD paper (Methods): "If all entities are absent, we set the label of 'normal' to present."
            out["normal"] = 1 if all(v == 0 for v in others) else 0
        else:
            any_da = any(lab == "OBS-DA" for lab, _, _ in ctx)
            normal_tok = any(_contains(obs, t) for _, obs, _ in ctx for t in self.normal_terms)
            out["normal"] = 1 if (not any(v == 1 for v in others) and (any_da or normal_tok)) else 0
        return [out[q] for q in self.queries]
