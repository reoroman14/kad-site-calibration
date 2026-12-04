# Task 26B: tests of calibprompt_task26.NpyStreamWriter (sequential .npy writer of the feature cache) on SYNTHETIC
# arrays in a temporary folder that is deleted afterwards.
# Usage: python -I tests/test_calibprompt_task26_writer.py
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
import kadwrap  # noqa: E402,F401
import numpy as np  # noqa: E402

import calibprompt_task26 as ct  # noqa: E402

N_OK = 0


def check(name, cond):
    global N_OK
    if not cond:
        raise AssertionError(name)
    N_OK += 1
    print(f"PASS {name}", flush=True)


def main():
    tmp = Path(tempfile.mkdtemp(prefix="t26w_"))
    try:
        rng = np.random.default_rng(0)
        x = rng.normal(size=(203, 196, 768)).astype(np.float16)
        p = tmp / "f.npy"
        w = ct.NpyStreamWriter(p, x.shape, np.float16, sync_bytes=10 * 2 ** 20)
        for i in range(0, len(x), 64):
            w.write(x[i:i + 64])
        check("file appears only after close (written as .part)", not p.is_file() and Path(str(p) + ".part").is_file())
        w.close()
        y = np.load(p, mmap_mode="r")
        check("np.load(mmap_mode='r') reads the same shape, dtype and values; rows readable by fancy index",
              y.shape == x.shape and y.dtype == np.float16 and np.array_equal(np.asarray(y), x)
              and np.array_equal(y[[5, 200, 0]], x[[5, 200, 0]]))
        check("file size = npy header + data", p.stat().st_size - x.nbytes in range(64, 4097))
        del y
        w2 = ct.NpyStreamWriter(tmp / "g.npy", (10, 196, 768), np.float16)
        w2.write(x[:4])
        try:
            w2.close()
            ok = False
        except ValueError:
            ok = True
        check("closing with fewer rows than declared is refused (no final file)", ok and not (tmp / "g.npy").is_file())
        w3 = ct.NpyStreamWriter(tmp / "h.npy", (3, 196, 768), np.float16)
        try:
            w3.write(x[:4])
            ok = False
        except ValueError:
            ok = True
        w3.fh.close()
        check("writing more rows than declared is refused", ok)
        # # ---------- Task 26C: clean stop (pause) and resume ----------
        q = tmp / "r.npy"
        w = ct.NpyStreamWriter(q, x.shape, np.float16)
        w.write(x[:64])
        w.write(x[64:100])
        w.pause()
        check("pause keeps the .part and no final file; rows_in_part = 100",
              not q.is_file() and ct.NpyStreamWriter.rows_in_part(q, x.shape, np.float16) == 100)
        with open(str(q) + ".part", "ab") as fh:
            fh.write(b"\x01" * 1000)                         # # a torn partial row after an abrupt stop
        check("a partial trailing row is not counted",
              ct.NpyStreamWriter.rows_in_part(q, x.shape, np.float16) == 100)
        check("a .part with another declared shape counts as 0 rows",
              ct.NpyStreamWriter.rows_in_part(q, (204, 196, 768), np.float16) == 0
              and ct.NpyStreamWriter.rows_in_part(tmp / "none.npy", x.shape, np.float16) == 0)
        try:
            ct.NpyStreamWriter(q, x.shape, np.float16, start_row=150)
            ok = False
        except ValueError:
            ok = True
        check("resuming beyond the stored rows is refused", ok)
        w = ct.NpyStreamWriter(q, x.shape, np.float16, start_row=100)
        for i in range(100, len(x), 64):
            w.write(x[i:i + 64])
        w.close()
        y = np.load(q, mmap_mode="r")
        check("stop + resume gives a file identical to an uninterrupted write",
              np.array_equal(np.asarray(y), x) and q.stat().st_size == p.stat().st_size)
        del y
        # # ---------- Budget ----------
        b = ct.Budget(0, 0)
        check("Budget without limits never stops", not any(b.stop() for _ in range(3)) and b.reason is None)
        b = ct.Budget(0, 1e6)
        check("Budget stops when available memory is below the threshold",
              b.stop() and "memory" in b.reason and len(b.samples) == 1)
        b = ct.Budget(1e-6, 0)
        import time
        time.sleep(0.01)
        check("Budget stops at the time limit", b.stop() and "time" in b.reason)
        # # ---------- resumable bootstrap = Task 21 grouped_bootstrap ----------
        root = tmp / "eval"
        root.mkdir()
        ct.out_root = lambda: root
        ct.sc.out_root = ct.out_root
        n, K = 300, 5
        lab = (rng.random((n, K)) < np.array([0.1, 0.3, 0.5, 0.05, 0.2])).astype(np.float64)
        probs = [np.clip(lab * 0.3 + rng.random((n, K)) * 0.7, 0, 1) for _ in range(3)]
        groups = [[0, 1, 2, 3, 4], [0, 2]]
        keys = [list(ct.sc.BKEYS)] * 3
        ref_b, ref_p = ct.sc.grouped_bootstrap(lab, probs, keys, groups, 60, 0, 2, root / "_bt_ref")

        class StopAfter:
            def __init__(self, n_ok):
                self.calls, self.n_ok, self.reason = 0, n_ok, None

            def stop(self):
                self.calls += 1
                return self.calls > self.n_ok
        r1 = ct.resumable_bootstrap(lab, probs, keys, groups, 60, 0, 1, root / "_bt", root / "chunks", StopAfter(2))
        n_chunks = len(list((root / "chunks").glob("chunk_*.npy")))
        check("a stopped bootstrap returns None and keeps its finished chunks", r1 is None and 1 <= n_chunks < 3)
        b2, p2 = ct.resumable_bootstrap(lab, probs, keys, groups, 60, 0, 2, root / "_bt", root / "chunks", None)
        check("resumed bootstrap equals sc.grouped_bootstrap exactly (resamples and point)",
              np.array_equal(b2, ref_b, equal_nan=True) and np.array_equal(p2, ref_p, equal_nan=True))
        b3, _ = ct.resumable_bootstrap(lab, probs, keys, groups, 60, 0, 1, root / "_bt2", root / "chunks2", None)
        check("single-process bootstrap equals it too", np.array_equal(b3, ref_b, equal_nan=True))
        print(f"ALL {N_OK} CHECKS PASSED")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    check("temporary folder deleted", not tmp.exists())
    return 0


if __name__ == "__main__":
    sys.exit(main())
