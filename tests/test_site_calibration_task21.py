# Task 21: tests for scripts/site_calibration_task21.py on SYNTHETIC data only (random arrays, random PNGs in a temporary
# folder that is deleted afterwards). No GPU, no real data.
# Usage: python -I tests/test_site_calibration_task21.py
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
import kadwrap  # noqa: E402,F401
import numpy as np  # noqa: E402

import eval_calibration as ec  # noqa: E402
import robust_prior_eval as rpe  # noqa: E402
import site_calibration_task21 as sc  # noqa: E402
import task16_seed_analysis as ts  # noqa: E402
from kadwrap.paths import P  # noqa: E402

N_OK = 0


def check(name, cond):
    global N_OK
    if not cond:
        raise AssertionError(name)
    N_OK += 1
    print(f"PASS {name}", flush=True)


def prior_tests():
    rng = np.random.default_rng(0)
    ok_m0, ok_k0 = True, True
    for _ in range(200):
        k = int(rng.integers(1, 300))
        y = (rng.random(k) < rng.random()).astype(float)
        pi0 = float(rng.uniform(0.001, 0.999))
        ok_m0 &= sc.v9_prior(y, 0, pi0) == y.sum() / k                       # # V7 without smoothing
        ok_m0 &= abs(sc.v9_prior(y, 2, 0.5) - rpe.laplace_prior(y)) < 1e-15    # # Laplace = Beta(1, 1) shrinkage
        m = float(rng.choice(sc.M_GRID[1:]))
        ok_k0 &= abs(sc.shrink_prior(0, 0, m, pi0) - pi0) <= 1e-15
        ok_k0 &= abs(sc.v9_prior(np.array([]), m, pi0) - pi0) <= 1e-15
    check("V9 with m = 0 equals V7 without smoothing (n1 / k); m = 2, pi_0 = 0.5 equals V7's Laplace (200 cases)",
          ok_m0)
    check("V9 with k = 0 gives pi_0 (200 cases)", ok_k0)
    try:
        sc.shrink_prior(0, 0, 0, 0.3)
        raised = False
    except ValueError:
        raised = True
    check("V9 with k = 0 and m = 0 is refused (undefined)", raised)
    y = np.array([1, 0, -1, np.nan, 0, 1, 0])
    check("V9 counts binary entries only", sc.binary_counts(y) == (2, 5) and sc.v9_prior(y, 0, 0.1) == 0.4)
    check("prior clip only touches 0 and 1", sc.clip_prior(0.0) == sc.PI_CLIP and sc.clip_prior(1.0) == 1 - sc.PI_CLIP
          and sc.clip_prior(0.3) == 0.3)
    check("gain share: 1 at the oracle, 0 at V0, None when the oracle gain is not positive",
          sc.gain_share(0.05, 0.02, 0.02) == 1.0 and sc.gain_share(0.05, 0.02, 0.05) == 0.0
          and sc.gain_share(0.05, 0.06, 0.04) is None)


class Spy(dict):
    # # raises if the target site's values are ever read
    def __init__(self, data, forbidden):
        super().__init__(data)
        self.forbidden = forbidden

    def __getitem__(self, key):
        if key == self.forbidden:
            raise AssertionError("target site read")
        return super().__getitem__(key)

    def get(self, key, default=None):
        if key == self.forbidden:
            raise AssertionError("target site read")
        return super().get(key, default)

    def values(self):
        raise AssertionError("values() would read the target site")

    def items(self):
        raise AssertionError("items() would read the target site")


def loso_tests():
    rng = np.random.default_rng(1)
    G = len(sc.M_GRID)
    all_ok, never_read, stable = True, True, True
    for _ in range(100):
        crit = {s: rng.random(G).tolist() for s in sc.SITES}
        for t in sc.SITES:
            m, scores = sc.select_m(crit, t)
            exp = np.mean([crit[s] for s in sc.SITES if s != t], axis=0)
            all_ok &= m == sc.M_GRID[int(np.argmin(exp))] and np.allclose(scores, exp, rtol=0, atol=1e-15)
            try:
                sc.select_m(Spy(crit, t), t)
            except AssertionError:
                never_read = False
            crit2 = dict(crit)
            crit2[t] = (rng.random(G) * 100 - 50).tolist()                       # # anything for the target
            stable &= sc.select_m(crit2, t)[0] == m
    check("leave-one-site-out m = argmin of the mean over the other sites (100 x 4 cases)", all_ok)
    check("leave-one-site-out never reads the target site's values (spy dict raises on access)", never_read)
    check("changing the target site's values never changes its m", stable)
    crit = {"a": [1.0, 0.5, 0.5], "b": [1.0, 0.5, 0.5], "t": [0.0, 9.0, 9.0]}
    check("ties -> the smallest m", sc.select_m(crit, "t", grid=(0, 1, 2))[0] == 1)
    try:
        sc.select_m({"t": [1.0] * G}, "t")
        raised = False
    except ValueError:
        raised = True
    check("selection with only the target site is refused", raised)


def synthetic_site(seed, n=900, n_pool=600, K=5, J=5):
    rng = np.random.default_rng(seed)
    prev_t = np.array([0.04, 0.15, 0.3, 0.08, 0.5])[:K]
    prev_s = np.array([0.1, 0.1, 0.2, 0.2, 0.4])[:K]
    lab = (rng.random((n, K)) < prev_t).astype(float)
    labv = (rng.random((n_pool, K)) < prev_t * 1.2).astype(float)
    z = rng.normal(-1.5, 1.3, (n, K)) + 2.2 * lab
    zv = rng.normal(-1.5, 1.3, (n_pool, K)) + 2.2 * labv
    ys = (rng.random((800, J)) < prev_s).astype(float)
    zs = rng.normal(-1.0, 1.3, (800, J)) + 2.0 * ys
    return lab, labv, z, zv, ys, zs


def task19_equivalence_tests():
    import prior_shift_eval as pse
    lab, labv, z, zv, ys, zs = synthetic_site(3)
    p, ps = ec.sigmoid(z), ec.sigmoid(zs)
    K = z.shape[1]
    pairs = [(0, 0), (1, 1), (2, 2), (3, None), (4, 4)]
    n_draws = 4
    draws19 = {str(k): rpe.draw_indices(labv.shape[0], k, n_draws) for k in rpe.KS}
    job19 = {"name": "x", "src": {"z": zs, "p": ps, "labels": ys},
             "sets": {"nih_test": {"z": z, "p": p, "labels": lab, "zv": zv, "labels_v": labv, "pairs": pairs,
                                   "draws": draws19}}}
    r19 = rpe.model_job(job19)["sets"]["nih_test"]
    cols = [c for c, j in pairs if j is not None]
    pi_s = np.full(K, np.nan)
    for c, j in pairs:
        if j is not None:
            pi_s[c] = ps.mean(axis=0)[j]
    job = {"site": "nih", "model": "x", "z": z, "p": p, "lab": lab, "zv": zv, "labv": labv, "pi_s": pi_s,
           "pi0": p.mean(axis=0), "true": {c: pse.prevalence(lab, c)[0] for c in cols}, "cols": cols,
           "groups": {"all": cols, "two": [1, 4]}, "n_draws": n_draws, "mode": "full",
           "m_sel": {"V9t": 5, "V9s": 20}}
    r = sc.site_job(job)
    dev = max(abs(r["V0"][0, j] - r19["V0"][m]) for j, m in enumerate(sc.BKEYS))
    for k in (25, 50, 100, 200):
        for j, m in enumerate(sc.VKEYS):
            dev = max(dev, float(np.max(np.abs(r[f"V7@{k}"]["macros"][:, 0, j] - np.array(r19["V7"][str(k)][m])))))
            dev = max(dev, float(np.max(np.abs(np.array(r[f"V7@{k}"]["prior_err"]) -
                                               np.array(r19["V7"][str(k)]["prior_err"])))))
    for k in (100, 200):
        for j, m in enumerate(sc.VKEYS):
            dev = max(dev, float(np.max(np.abs(r[f"V8@{k}"]["macros"][:, 0, j] - np.array(r19["V8"][str(k)][m])))))
    check(f"site worker V0, V7 (k 25-200) and V8 (k 100, 200) == Task 19 model_job exactly (max dev {dev})",
          dev == 0.0)
    _, m3 = pse.set_point(lab, ec.sigmoid(z + np.array([pse.prior_shift_logit(pi_s[c], job["true"][c])
                                                       if c in cols else 0.0 for c in range(K)])), cols)
    check("site worker V3 == Task 17 set_point of the oracle-prior probabilities",
          all(abs(r["V3"][0, j] - m3[m]) < 1e-15 for j, m in enumerate(sc.BKEYS)))
    check("subgroup macro = mean of the per-class values",
          abs(r["V0"][1, 1] - np.mean([ec.ece(lab[:, c], p[:, c]) for c in (1, 4)])) < 1e-15)
    check(f"AUROC invariance in the worker ({r['invariance']['checked']} checks, max diff "
          f"{r['invariance']['max_abs_auroc_diff']})", r["invariance"]["max_abs_auroc_diff"] == 0.0)
    check("k = 500 evaluated with a 600-image pool; zero-positive counts recorded",
          "V7@500" in r and "V8@500" in r and r["zero_pos@10"]["of"] == n_draws * len(cols))
    # # V9 directly: recompute one draw by hand
    idx = rpe.draw_indices(labv.shape[0], 25, n_draws)[1]
    e = []
    for c in cols:
        n1, nb = sc.binary_counts(labv[idx, c])
        pit = (n1 + 5 * job["pi0"][c]) / (nb + 5)
        e.append(ec.ece(lab[:, c], ec.sigmoid(z[:, c] + pse.prior_shift_logit(pi_s[c], pit))))
    check("V9t@25 draw 1 recomputed by hand", abs(r["V9t@25"]["macros"][1, 0, 0] - np.mean(e)) < 1e-15)
    check("V9t@0 uses pi_t = pi_0 (prior error = mean |pi_0 - prevalence|)",
          abs(r["V9t@0"]["prior_err"] - np.mean([abs(job["pi0"][c] - job["true"][c]) for c in cols])) < 1e-15)
    jg = dict(job, mode="grid")
    g = sc.site_job(jg)["grid"]
    ok = True
    for v, src in sc.PI0_VARIANTS.items():
        e0 = []
        for idx in rpe.draw_indices(labv.shape[0], sc.SEL_K, n_draws):
            e = []
            for c in cols:
                n1, nb = sc.binary_counts(labv[idx, c])
                e.append(ec.ece(lab[:, c], ec.sigmoid(z[:, c] + pse.prior_shift_logit(pi_s[c],
                                                                                       sc.clip_prior(n1 / nb)))))
            e0.append(np.mean(e))
        ok &= abs(g[v]["ece_mean"][0] - np.mean(e0)) < 1e-15
    check("grid m = 0 equals the unsmoothed prior n1 / k (both pi_0 variants)", ok)
    jl = dict(job, pi0=pi_s.copy(), m_sel={"V9t": 1e12, "V9s": 1e12})
    rl = sc.site_job(jl)
    check("V9 with huge m and pi_0 = pi_s reproduces V0 (no shift)",
          abs(rl["V9s@25"]["macros"][0, 0, 0] - r["V0"][0, 1]) < 1e-9)


def bootstrap_tests(tmp):
    rng = np.random.default_rng(5)
    n, K = 300, 6
    labels = (rng.random((n, K)) < np.array([0.01, 0.05, 0.1, 0.3, 0.5, 0.02])).astype(float)
    labels[0, :] = 1
    pa = ec.sigmoid(rng.normal(-1, 1.5, (n, K)) + 1.5 * labels)
    pc = ec.sigmoid(rng.normal(-1, 1.5, (n, K)) + 1.7 * labels)
    groups = [list(range(K)), [1, 3, 5]]
    for procs in (1, 2):
        probs = [pa, pc, pa, pc]
        keys = [("auroc",), ("auroc",), sc.VKEYS, sc.VKEYS]
        boot, point = sc.grouped_bootstrap(labels, probs, keys, groups, 60, 0, procs, sc.out_root() / f"_t21test{procs}")
        shutil.rmtree(sc.out_root() / f"_t21test{procs}", ignore_errors=True)
        dev = 0.0
        for gi, g in enumerate(groups):
            old = ts.bootstrap_p(labels[:, g], pa[:, g], pa[:, g], pc[:, g], pc[:, g], 60, 0)
            for j, m in enumerate(sc.BKEYS):
                ea, ec_ = (0, 1) if m == "auroc" else (2, 3)
                new = sc.diff_summary(boot[:, ec_, gi, j] - boot[:, ea, gi, j], point[ec_, gi, j] - point[ea, gi, j])
                for f in ("point", "mean", "share_below_0"):
                    dev = max(dev, abs(old[m][f] - new[f]))
                dev = max(dev, abs(old[m]["ci95"][0] - new["ci95"][0]), abs(old[m]["ci95"][1] - new["ci95"][1]))
        check(f"grouped bootstrap == task16 bootstrap_p for AUROC/ECE/Brier/AURC, all classes and a subgroup "
              f"(procs {procs}, max dev {dev})", dev == 0.0)
    check("entries compute only their keys (V0 entries: AUROC only)", np.isnan(boot[:, 0, :, 1:]).all()
          and np.isnan(boot[:, 2, :, 0]).all())
    check("bootstrap temporary folders removed", not any((sc.out_root() / f"_t21test{p}").exists() for p in (1, 2)))


def split_tests():
    rng = np.random.default_rng(7)
    pids = [f"p{int(x)}" for x in rng.integers(0, 500, 3000)]
    cal = sc.patient_split(pids)
    cal2 = sc.patient_split(list(pids))
    pc = {p for p, m in zip(pids, cal) if m}
    pt = {p for p, m in zip(pids, cal) if not m}
    n = len(set(pids))
    check("patient split: deterministic, patient-disjoint, round(20 %) of patients in the pool",
          np.array_equal(cal, cal2) and not (pc & pt) and len(pc) == round(0.2 * n))
    check("patient split does not depend on the image order",
          set(p for p, m in zip(pids[::-1], sc.patient_split(pids[::-1])) if m) == pc)


def match_tests(tmp):
    from PIL import Image, ImageFilter
    rng = np.random.default_rng(9)
    ref, qry, want = [], [], []
    for i in range(40):
        base = rng.normal(0, 1, (16, 16))
        img = np.kron(base, np.ones((64, 64)))
        img = (img - img.min()) / (img.max() - img.min()) * 255
        p = tmp / f"r{i}.png"
        Image.fromarray(img.astype(np.uint8)).filter(ImageFilter.GaussianBlur(20)).save(p)
        ref.append(str(p))
    for i in range(5):                              # # exact copies (re-saved PNG: same pixels)
        p = tmp / f"q_exact{i}.png"
        with Image.open(ref[i]) as im:
            im.save(p)
        qry.append(str(p))
        want.append((i, "exact"))
    for i in range(5, 8):                           # # slightly altered copies
        p = tmp / f"q_near{i}.png"
        with Image.open(ref[i]) as im:
            a = np.asarray(im).astype(int) + rng.integers(-2, 3, (1024, 1024))
        Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(p)
        qry.append(str(p))
        want.append((i, "near"))
    for i in range(2):                              # # unrelated
        p = tmp / f"q_none{i}.png"
        Image.fromarray(rng.integers(0, 256, (1024, 1024), dtype=np.uint8)).save(p)
        qry.append(str(p))
        want.append((-1, "none"))
    bad = tmp / "broken.png"
    bad.write_bytes(b"no png")
    qry.append(str(bad))
    want.append((-1, "failed"))
    Hq, Tq, eq = sc.fingerprints(qry, 1)
    Hr, Tr, er = sc.fingerprints(ref, 2)
    idx, kind, d1, d2, multi = sc.match_images(Hq, Tq, Hr, Tr, chunk=7)
    check("image matching: exact / near / none / failed and the right reference index",
          [(int(i), str(k)) for i, k in zip(idx, kind)] == want and eq == {"UnidentifiedImageError": 1} and not er)


def guard_tests():
    for bad in (Path(P["kad_runs"]) / "task19_eval" / "x.json", Path(P["kad_runs"]) / "task20_eval" / "x.json",
                REPO / "logs" / "x.json", Path(P["padchest"]) / "derived" / "x.json"):
        try:
            sc.write_json(bad, {})
            ok = False
        except ValueError:
            ok = True
        check(f"write refused outside task21_eval ({bad.parent.name})", ok and not bad.exists())


def main():
    tmp = Path(tempfile.mkdtemp(prefix="t21_test_"))
    try:
        prior_tests()
        loso_tests()
        task19_equivalence_tests()
        bootstrap_tests(tmp)
        split_tests()
        match_tests(tmp)
        guard_tests()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    check("temporary folder deleted", not tmp.exists())
    print(f"ALL {N_OK} CHECKS PASSED")


if __name__ == "__main__":
    main()
