# Summarise an AzCopy job log with COUNTS ONLY. No log line is ever printed: AzCopy log lines contain
# local paths and the signed (SAS) download URL.
#
# Usage: python -I scripts/azcopy_log_summary.py --log <azcopy .log file>
#
# Prints: number of lines per log level, ERROR / WARNING line counts, MD5 / hash failure line counts,
# lines mentioning MD5 at all, the --check-md5 mode if the log records it (option value only),
# the AzCopy version, summary counters (numbers only) and the final job status word.
import argparse
import collections
import re
import sys

LEVEL = re.compile(r"^\d{4}/\d{2}/\d{2} \d{2}:\d{2}:\d{2}(?:\.\d+)? (?:\[[^\]]*\] )?([A-Z]+):")
MD5_FAIL = re.compile(r"(?i)(md5|hash).{0,80}(mismatch|fail|differ|not match|does not match|doesn't match|corrupt)"
                      r"|(mismatch|fail|differ).{0,80}(md5|hash)")
MD5_TOKEN = re.compile(r"(?i)\b[A-Za-z-]{0,20}md5[A-Za-z-]{0,20}\b")
CHECK_MD5 = re.compile(r"(?i)check-?md5[\"'=:\s]+([A-Za-z]+)")
FINAL = re.compile(r"(?i)final job status:\s*([A-Za-z]+)")
VERSION = re.compile(r"(?i)azcopy\s*version\s*:?\s*([\d.]+)")
COUNTERS = re.compile(r"(?i)^\s*(?:\S+ )?\S+ (?:INFO: )?(Number of (?:File |Folder )?Transfers? (?:Completed|Failed|Skipped)"
                      r"|Total Number of Bytes Transferred|TotalBytesTransferred)\s*:\s*(\d+)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    a = ap.parse_args()

    levels = collections.Counter()
    md5_tokens = collections.Counter()
    n_lines = md5_fail = md5_any = 0
    check_modes = collections.Counter()
    finals = []
    versions = set()
    counters = {}
    with open(a.log, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            n_lines += 1
            m = LEVEL.match(line)
            if m:
                levels[m.group(1)] += 1
            if "md5" in line.lower():
                md5_any += 1
                # # keyword tokens only (e.g. 'Content-MD5', 'MD5'), never the surrounding text
                for tok in MD5_TOKEN.findall(line):
                    md5_tokens[tok] += 1
            if MD5_FAIL.search(line):
                md5_fail += 1
            for mode in CHECK_MD5.findall(line):
                check_modes[mode] += 1
            f = FINAL.search(line)
            if f:
                finals.append(f.group(1))
            v = VERSION.search(line)
            if v:
                versions.add(v.group(1))
            c = COUNTERS.match(line)
            if c:
                counters[c.group(1)] = int(c.group(2))

    n_error = sum(n for lvl, n in levels.items() if lvl in ("ERROR", "ERR"))
    n_warn = sum(n for lvl, n in levels.items() if lvl in ("WARNING", "WARN"))
    print(f"log lines: {n_lines}")
    print(f"lines per level: {dict(levels.most_common())}")
    print(f"ERROR-level lines: {n_error}")
    print(f"WARNING-level lines: {n_warn}")
    print(f"MD5 / hash mismatch or failure lines: {md5_fail}")
    print(f"lines mentioning MD5 at all: {md5_any}")
    print(f"MD5 keyword tokens: {dict(md5_tokens.most_common())}")
    print(f"--check-md5 mode recorded in log: {dict(check_modes) if check_modes else 'not recorded'}")
    print(f"AzCopy version(s) in log: {sorted(versions) if versions else 'not recorded'}")
    print(f"summary counters in log: {counters if counters else 'none found'}")
    if finals:
        print(f"final job status in log: {finals[-1]}  (Completed: {finals[-1].lower() == 'completed'})")
    else:
        print("final job status in log: not found")
    return 0


if __name__ == "__main__":
    sys.exit(main())
