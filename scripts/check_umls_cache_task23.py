# Task 23 step 2: checks of the MIMIC training cache rebuilt with the real (UMLS) file B against the interim
# captions-only cache (aggregates only).
#
# Checks: rows; row order vs row_index.csv (every path ends in s<study>/<dicom>.jpg of that row, as the builders check)
# and identical paths to the interim cache; labels identical; images bit-identical (torch.equal of the transformed
# image, same per-sample seed) for a fixed random sample of 1,000 rows (default_rng(0)); captions of real file B vs
# interim file B (exact sentence lists, and the text with whitespace collapsed); rows / studies with non-empty entities
# and on KAD's entity path; the share of entity texts among the rows the 300-step smoke run draws (sampler seed 42).
#
# DATA PROTECTION: reads PhysioNet-derived files; console = SUMMARY lines with counts and rates only; the full log
# goes to <physionet>\_logs. Writes one aggregate JSON under <kad_runs>\task23_cache_check.
#
# Usage: python -I scripts/check_umls_cache_task23.py --new <kad_cache_v2>\umls
import argparse
import csv
import datetime
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kadwrap  # noqa: E402,F401
import numpy as np  # noqa: E402

from kadwrap.mimic_cache import KadMimicCacheDataset  # noqa: E402
from kadwrap.paths import P, REPO_ROOT, is_inside  # noqa: E402

N_EXPECTED = 358407
SHARE_STUDIES_WITH_ENTITY = 1 - 0.0453     # # umls_build_summary.json


def summary(msg):
    print(f"SUMMARY {msg}", file=sys.__stdout__, flush=True)


def ws(s):
    return re.sub(r"\s+", " ", s).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", default=str(Path(P["kad_cache_v2"]) / "umls"))
    ap.add_argument("--interim", default=P["kad_cache_v2_captions_only"])
    ap.add_argument("--file-b", default=str(Path(P["kad_build_umls"]) / "radgraph_umls.json"))
    ap.add_argument("--file-b-interim", default=str(Path(P["kad_build_captions_only"]) / "radgraph_umls.json"))
    ap.add_argument("--build-dir", default=P["kad_build_v2"])
    ap.add_argument("--n-images", type=int, default=1000)
    ap.add_argument("--smoke-steps", type=int, default=300)
    ap.add_argument("--smoke-batch", type=int, default=64)
    ap.add_argument("--smoke-seed", type=int, default=42)
    ap.add_argument("--bert", default=P["med_kebert"])
    ap.add_argument("--out", default=str(Path(P["kad_runs"]) / "task23_cache_check" / "cache_check.json"))
    ap.add_argument("--log-dir", default=P["physionet_logs"])
    a = ap.parse_args()
    for p in (a.out, a.log_dir):
        if is_inside(p, REPO_ROOT):
            raise SystemExit("REFUSED: output inside the code folder")
    os.makedirs(a.log_dir, exist_ok=True)
    logf = open(Path(a.log_dir) / f"task23_cache_check_{datetime.datetime.now():%Y%m%d_%H%M%S}.log", "w",
                encoding="utf-8")
    sys.stdout = sys.stderr = logf
    try:
        return run(a)
    except BaseException as err:  # noqa: BLE001
        import traceback
        logf.write(traceback.format_exc())
        summary(f"FAILED {type(err).__name__} (traceback in the log only)")
        return 1
    finally:
        logf.close()


def run(a):
    t0 = time.perf_counter()
    res = {}
    new = KadMimicCacheDataset(a.new, log_dir=a.log_dir, sample_seed=a.smoke_seed)
    old = KadMimicCacheDataset(a.interim, log_dir=a.log_dir, sample_seed=a.smoke_seed)
    n = new.n
    res["rows"] = {"new": n, "interim": old.n, "expected": N_EXPECTED}
    res["variants"] = {"new": new.file_b_variant, "interim": old.file_b_variant}
    res["manifest_counters"] = {"new": new.manifest["counters"], "interim": old.manifest["counters"]}
    res["manifest_verification_new"] = new.manifest.get("verification")
    res["text_chars"] = {"new": new.manifest["text_chars"], "interim": old.manifest["text_chars"]}
    # # ---- order: row_index.csv and identical paths
    with open(Path(a.build_dir) / "row_index.csv", encoding="utf-8", newline="") as fh:
        ri = list(csv.DictReader(fh))
    order_mm = path_mm = 0
    texts_new, texts_old = [], []
    for i in range(n):
        pn, tn = new.record(i)
        po, to = old.record(i)
        r = ri[i]
        order_mm += not pn.replace("\\", "/").endswith(f"s{r['study_id']}/{r['dicom_id']}.jpg")
        path_mm += pn != po
        texts_new.append(tn)
        texts_old.append(to)
    new._open()
    old._open()
    label_mm = int((np.asarray(new._labels) != np.asarray(old._labels)).any(axis=1).sum())
    res["order"] = {"row_index_rows": len(ri), "row_index_order_mismatches": int(order_mm),
                    "path_mismatches_vs_interim": int(path_mm), "label_row_mismatches_vs_interim": label_mm}
    summary(f"rows new {n} / interim {old.n} / row_index {len(ri)} (expected {N_EXPECTED}); variant new "
            f"{new.file_b_variant}; row_index order mismatches {order_mm}; path mismatches vs interim {path_mm}; label "
            f"row mismatches {label_mm}")
    # # ---- images: fixed random sample, same per-sample seed -> identical tensors
    import torch
    idx = np.sort(np.random.default_rng(0).choice(n, a.n_images, replace=False))
    img_eq = 0
    for i in idx:
        img_eq += bool(torch.equal(new[int(i)]["image"], old[int(i)]["image"]))
    res["images"] = {"sample": int(len(idx)), "bit_identical": int(img_eq), "rule": "default_rng(0).choice(n, 1000)"}
    summary(f"images bit-identical (transformed, same per-sample seed): {img_eq}/{len(idx)}")
    # # ---- captions: real file B vs interim file B
    with open(a.file_b, encoding="utf-8") as fh:
        b_new = json.load(fh)
    with open(a.file_b_interim, encoding="utf-8") as fh:
        b_old = json.load(fh)
    cap_exact = cap_text = sid_eq = 0
    ent_rows = 0
    studies, studies_ent = set(), set()
    for en, eo in zip(b_new, b_old):
        sid_eq += en["study_id"] == eo["study_id"]
        cap_exact += en["caption"] == eo["caption"]
        cap_text += ws(" ".join(en["caption"])) == ws(" ".join(eo["caption"]))
        has = len(en["entities"]) != 0
        ent_rows += has
        studies.add(en["study_id"])
        if has:
            studies_ent.add(en["study_id"])
    nsent_new = [len(e["caption"]) for e in b_new]
    nsent_old = [len(e["caption"]) for e in b_old]
    del b_new, b_old
    is_ent = np.array(["[ENT]" in t for t in texts_new])
    cap_rows = ~is_ent
    cap_path_same = int(sum(texts_new[i] == texts_old[i] for i in np.where(cap_rows)[0]))
    cap_path_same_ws = int(sum(ws(texts_new[i].replace("[SEP]", " ")) == ws(texts_old[i].replace("[SEP]", " "))
                               for i in np.where(cap_rows)[0]))
    res["captions"] = {"rows_same_study_id": int(sid_eq), "rows_identical_sentence_lists": int(cap_exact),
                       "rows_identical_caption_text_whitespace_collapsed": int(cap_text),
                       "sentences_per_row_new": [int(np.min(nsent_new)), float(np.median(nsent_new)),
                                                 int(np.max(nsent_new))],
                       "sentences_per_row_interim": [int(np.min(nsent_old)), float(np.median(nsent_old)),
                                                     int(np.max(nsent_old))],
                       "caption_path_rows": int(cap_rows.sum()), "caption_path_texts_identical": cap_path_same,
                       "caption_path_texts_identical_ignoring_SEP_positions": cap_path_same_ws}
    c = res["captions"]
    summary(f"captions: same study id {sid_eq}/{n}; identical sentence lists {cap_exact}/{n}; identical caption text "
            f"(whitespace collapsed) {cap_text}/{n}; sentences per row new {c['sentences_per_row_new']} interim "
            f"{c['sentences_per_row_interim']}")
    summary(f"caption-path rows {int(cap_rows.sum())}: texts identical to interim {cap_path_same}, identical ignoring "
            f"[SEP] positions {cap_path_same_ws}")
    res["entities"] = {"rows_with_entities": int(ent_rows), "share_rows": ent_rows / n,
                       "studies": len(studies), "studies_with_entities": len(studies_ent),
                       "share_studies": len(studies_ent) / len(studies),
                       "expected_share_studies": SHARE_STUDIES_WITH_ENTITY,
                       "rows_entity_text_in_cache": int(is_ent.sum()), "share_rows_entity_text": float(is_ent.mean())}
    e = res["entities"]
    summary(f"entities: rows with non-empty entities {ent_rows} ({e['share_rows']:.4f}); studies {e['studies_with_entities']}"
            f"/{e['studies']} ({e['share_studies']:.4f}, expected {SHARE_STUDIES_WITH_ENTITY:.4f}); cache texts with "
            f"[ENT] {int(is_ent.sum())} ({e['share_rows_entity_text']:.4f}); interim texts with [ENT] "
            f"{sum('[ENT]' in t for t in texts_old)}")
    # # ---- rows of the 300-step smoke run (epoch 0 of ResumableRandomSampler(seed 42), drop_last)
    perm = np.random.default_rng(a.smoke_seed).permutation(n)[: a.smoke_steps * a.smoke_batch]
    sm = is_ent[perm]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.bert, local_files_only=True)
    lens_new = [len(x) for x in tok([texts_new[i] for i in perm], add_special_tokens=True)["input_ids"]]
    lens_old = [len(x) for x in tok([texts_old[i] for i in perm], add_special_tokens=True)["input_ids"]]
    q = lambda v: [int(np.min(v)), float(np.median(v)), float(np.percentile(v, 95)), int(np.max(v))]  # noqa: E731
    res["smoke_rows"] = {"rows": int(len(perm)), "entity_texts": int(sm.sum()), "share_entity_texts": float(sm.mean()),
                         "batches_without_entity_text": int((sm.reshape(a.smoke_steps, a.smoke_batch).sum(axis=1)
                                                             == 0).sum()),
                         "tokens_new_min_median_p95_max": q(lens_new), "tokens_interim_min_median_p95_max": q(lens_old),
                         "share_over_256_tokens_new": float(np.mean(np.array(lens_new) > 256)),
                         "share_over_256_tokens_interim": float(np.mean(np.array(lens_old) > 256))}
    s = res["smoke_rows"]
    summary(f"smoke rows ({s['rows']}): entity texts {s['entity_texts']} ({s['share_entity_texts']:.4f}); tokens new "
            f"{s['tokens_new_min_median_p95_max']} interim {s['tokens_interim_min_median_p95_max']}; > 256 tokens new "
            f"{s['share_over_256_tokens_new']:.4f} interim {s['share_over_256_tokens_interim']:.4f}")
    ok = (n == N_EXPECTED == old.n == len(ri) and order_mm == 0 and path_mm == 0 and label_mm == 0
          and img_eq == len(idx))
    res["passed_structural"] = bool(ok)
    res["seconds"] = time.perf_counter() - t0
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    summary(f"structural checks {'PASSED' if ok else 'FAILED'}; {res['seconds']:.0f} s")
    return 0 if ok else 4


if __name__ == "__main__":
    sys.exit(main())
