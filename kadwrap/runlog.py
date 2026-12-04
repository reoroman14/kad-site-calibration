# Run logging for scripts that touch PhysioNet data (CLAUDE.md aggregate-only rule):
# - everything (prints, warnings, tracebacks, third-party output) goes to ONE log file under <physionet>\_logs\;
# - only lines written with RunLog.summary() reach the real console, prefixed "SUMMARY ";
# - DataLoader workers redirect their sys.stdout / sys.stderr to the same log file (worker_init).
# The caller should still run the script with stdout+stderr teed to a log and filtered for "SUMMARY" (native
# libraries can write to the OS-level stderr directly).
import datetime
import functools
import sys

from .paths import REPO_ROOT, is_inside


class _Stream:
    def __init__(self, fh):
        self._fh = fh
        self.encoding = "utf-8"

    def write(self, s):
        self._fh.write(s)
        return len(s)

    def flush(self):
        self._fh.flush()

    def isatty(self):
        return False

    def fileno(self):
        return self._fh.fileno()


class RunLog:
    def __init__(self, path):
        if is_inside(path, REPO_ROOT):
            raise ValueError("the run log must be outside the repository")
        self.path = str(path)
        self._fh = open(self.path, "a", encoding="utf-8", buffering=1)
        self._console = sys.__stdout__
        self._old = (sys.stdout, sys.stderr)
        sys.stdout = sys.stderr = _Stream(self._fh)

    def info(self, msg):
        self._fh.write(f"{datetime.datetime.now().isoformat(timespec='seconds')} {msg}\n")

    def summary(self, msg):
        line = f"SUMMARY {msg}"
        self.info(line)
        self._console.write(line + "\n")
        self._console.flush()

    def close(self):
        sys.stdout, sys.stderr = self._old
        self._fh.close()


def _worker_init(log_path, worker_id):
    fh = open(log_path, "a", encoding="utf-8", buffering=1)
    sys.stdout = sys.stderr = _Stream(fh)


def worker_init_fn(log_path):
    return functools.partial(_worker_init, str(log_path))
