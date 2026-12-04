# Synthetic test of scripts/build_interim_file_b.py (Task 14). Dummy data in a temporary folder, deleted afterwards.
# Usage: python -I tests/test_build_interim_file_b.py
import csv
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "build_interim_file_b.py"
sys.path.insert(0, str(REPO / "scripts"))
from build_interim_file_b import split_sentences  # noqa: E402

N_OK = 0


def check(name, cond):
    global N_OK
    if not cond:
        raise AssertionError(name)
    N_OK += 1
    print(f"PASS {name}")


def make_build(d):
    d.mkdir(parents=True)
    rows = [(1, 10, 100, "a"), (1, 10, 100, "b"), (2, 20, 200, "c"), (3, 30, 300, "d")]  # subject, -, study, dicom
    caps = {100: "FINDINGS: Lungs are clear.  No effusion.\n IMPRESSION: 1. Normal chest. 2. No change!",
            200: "", }  # 300 has no record
    with open(d / "row_index.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["row", "subject_id", "study_id", "dicom_id", "split", "ViewPosition"])
        for i, (sub, _, st, dc) in enumerate(rows):
            w.writerow([i, sub, st, dc, "train", "PA"])
    with open(d / "fg_radgraph_metric.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image_path", "normal"])
        for sub, _, st, dc in rows:
            w.writerow([f"X:\\img\\p{sub}\\s{st}\\{dc}.jpg", 0])
    with open(d / "study_captions.jsonl", "w", encoding="utf-8") as fh:
        for sid, c in caps.items():
            fh.write(json.dumps({"study_id": sid, "mode": "x", "caption": c}) + "\n")


def run(*args):
    return subprocess.run([sys.executable, "-I", str(SCRIPT), *args], capture_output=True, text=True)


def main():
    check("split basic", split_sentences("A b.  C d? E!") == ["A b.", "C d?", "E!"])
    check("split list marker", split_sentences("1. Foo bar. 2. Baz.") == ["1. Foo bar.", "2. Baz."])
    check("split empty", split_sentences("   ") == [] and split_sentences(None) == [])
    tmp = Path(tempfile.mkdtemp(prefix="kad_interim_b_"))
    try:
        build, out = tmp / "kad" / "v2", tmp / "kad" / "v2_captions_only"
        make_build(build)
        r = run("--build-dir", str(build), "--out", str(out))
        check("exit 0", r.returncode == 0)
        lines = r.stdout.strip().splitlines()
        check("only SUMMARY lines printed", lines and all(l.startswith("SUMMARY ") for l in lines) and not r.stderr.strip())
        print("  (synthetic output)", lines)
        check("summary values", lines ==["SUMMARY rows 4", "SUMMARY rows_with_zero_sentences 2",
                                          "SUMMARY sentences_per_row min 0 median 2.0 max 4"])
        check("split: marker at the end of a fragment", split_sentences("IMPRESSION: 1. Normal. 2. Same.") ==
              ["IMPRESSION: 1. Normal.", "2. Same."])
        b = json.load(open(out / "radgraph_umls.json", encoding="ascii"))
        check("rows = file A rows", len(b) == 4)
        check("element format", all(e["entities"] == [] and e["interim_captions_only"] is True for e in b))
        check("caption copied to every image of a study", b[0] == b[1] and b[0]["caption"] ==
              ["FINDINGS: Lungs are clear.", "No effusion.", "IMPRESSION: 1. Normal chest.", "2. No change!"])
        check("empty caption / no record -> []", b[2]["caption"] == [] and b[3]["caption"] == [] and b[3]["study_id"] == 300)
        check("README + summary written", (out / "README_INTERIM_CAPTIONS_ONLY.txt").is_file()
              and json.load(open(out / "build_summary_interim.json"))["checks_passed"] is True)
        check("no .incomplete left", not Path(str(out) + ".incomplete").exists())
        r2 = run("--build-dir", str(build), "--out", str(out))
        check("refuses existing output", r2.returncode != 0 and "REFUSED" in (r2.stdout + r2.stderr))
        r3 = run("--build-dir", str(build), "--out", str(tmp / "kad" / "v2_umls"))
        check("refuses a *umls* folder", r3.returncode != 0 and not (tmp / "kad" / "v2_umls").exists())
        r4 = run("--build-dir", str(build), "--out", str(REPO / "tmp_interim_should_not_exist"))
        check("refuses output inside the repo", r4.returncode != 0 and not (REPO / "tmp_interim_should_not_exist").exists())
        # # misaligned file A -> verification fails, nothing renamed
        build2, out2 = tmp / "k2" / "v2", tmp / "k2" / "v2_captions_only"
        make_build(build2)
        txt = (build2 / "fg_radgraph_metric.csv").read_text(encoding="utf-8").replace("\\d.jpg", "\\z.jpg")
        (build2 / "fg_radgraph_metric.csv").write_text(txt, encoding="utf-8")
        r5 = run("--build-dir", str(build2), "--out", str(out2))
        check("misalignment detected (exit 4, not renamed)", r5.returncode == 4 and not out2.exists()
              and Path(str(out2) + ".incomplete").exists())
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    check("temporary folder deleted", not tmp.exists())
    print(f"ALL {N_OK} CHECKS PASSED")


if __name__ == "__main__":
    main()
