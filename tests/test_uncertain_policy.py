# Task 15 step 1: tests for the uncertain-label policies of the KAD label loss (kadwrap/uncertain.py) and their use
# in scripts/train_kad.py. SYNTHETIC data only (random tensors; dummy images and texts in a temporary folder, deleted
# afterwards). The end-to-end part uses the real model weights from <MODELS_ROOT> (no data) and needs the GPU.
#
# Checks:
#   (a) zero policy = the Task 14 code (-1 -> 0, CrossEntropyLoss(ignore_index=-1)): identical loss and gradients
#       on fixed synthetic batches (fp32 and fp16 logits), and end to end: scripts/archive/train_kad_task14.py vs the
#       new train_kad.py (default and explicit --uncertain-policy zero) give bit-identical step losses, batches and
#       final weights under the same seed (deterministic mode);
#   (b) ignore: masked (-1) entries get exactly zero gradient and are not in the normaliser;
#   (c) soft: q = 0 equals zero, q = 1 equals hard positive targets; q = 0.5 pulls uncertain entries to p = 0.5;
#   plus option resolution, the resume hash, and short ignore / soft runs of train_kad.py.
# Usage: python -I tests/test_uncertain_policy.py [--no-e2e]
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(REPO / "scripts"))
import kadwrap  # noqa: E402,F401
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from torch import nn  # noqa: E402

from kadwrap.uncertain import hash_view, label_loss, label_value_counts, prepare_labels, resolve_policy  # noqa: E402

N_OK = 0
OLD_TRAIN = REPO / "scripts" / "archive" / "train_kad_task14.py"
NEW_TRAIN = REPO / "scripts" / "train_kad.py"


def check(name, cond):
    global N_OK
    if not cond:
        raise AssertionError(name)
    N_OK += 1
    print(f"PASS {name}", flush=True)


def batch(seed=0, b=16, k=41, device="cpu", dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    logits = (torch.randn(b, k, 2, generator=g) * 2).to(device=device, dtype=dtype)
    label = torch.multinomial(torch.tensor([0.2, 0.5, 0.3]), b * k, replacement=True, generator=g).view(b, k) - 1
    return logits, label.to(device).long()


def old_task14_loss(logits, label):
    # # literal Task 14 / KAD code: label[label == -1] = 0; CrossEntropyLoss(ignore_index=-1)(pred.view(-1, 2).float(), ...)
    label = label.clone()
    label[label == -1] = 0
    return nn.CrossEntropyLoss(ignore_index=-1)(logits.view(-1, 2).float(), label.view(-1))


def loss_and_grad(fn, logits):
    x = logits.detach().clone().requires_grad_(True)
    loss = fn(x)
    loss.backward()
    return loss.detach(), x.grad.detach()


def unit_tests():
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    # # ---- (a) zero == Task 14 code
    for dev in devices:
        for dtype in (torch.float32, torch.float16):
            if dev == "cpu" and dtype == torch.float16:
                continue
            logits, label = batch(1, device=dev, dtype=dtype)
            l_old, g_old = loss_and_grad(lambda x: old_task14_loss(x, label), logits)
            l_new, g_new = loss_and_grad(
                lambda x: label_loss(x, prepare_labels(label.clone(), "zero"), "zero", 0.5,
                                     nn.CrossEntropyLoss(ignore_index=-1)), logits)
            check(f"(a) zero == Task 14 code: identical loss and gradients ({dev}, {dtype})",
                  torch.equal(l_old, l_new) and torch.equal(g_old, g_new))
    logits, label = batch(2)
    lab = prepare_labels(label.clone(), "zero")
    check("(a) zero maps every -1 to 0 and nothing else", int((lab == -1).sum()) == 0
          and torch.equal(lab[label != -1], label[label != -1]) and bool((lab[label == -1] == 0).all()))

    # # ---- (b) ignore: masked entries -> zero gradient, not in the normaliser
    logits, label = batch(3)
    lab = prepare_labels(label.clone(), "ignore")
    check("(b) ignore keeps the -1 labels", torch.equal(lab, label))
    l_ign, g_ign = loss_and_grad(lambda x: label_loss(x, lab, "ignore"), logits)
    masked = (label == -1)
    check("(b) ignore: some entries are masked in the synthetic batch", 0 < int(masked.sum()) < masked.numel())
    check("(b) ignore: masked entries get exactly zero gradient", bool((g_ign[masked] == 0).all()))
    check("(b) ignore: unmasked entries get non-zero gradient", bool((g_ign[~masked].abs().sum(-1) > 0).all()))
    ce_each = nn.functional.cross_entropy(logits.view(-1, 2), label.view(-1).clamp(min=0), reduction="none")
    keep = (label.view(-1) != -1)
    check("(b) ignore: loss = mean over the unmasked entries only (normaliser excludes masked)",
          torch.allclose(l_ign, ce_each[keep].mean(), atol=1e-6, rtol=0))
    l2 = logits.clone()
    l2[masked] = torch.randn_like(l2[masked]) * 50
    check("(b) ignore: changing masked logits does not change the loss",
          torch.equal(label_loss(l2, lab, "ignore"), label_loss(logits, lab, "ignore")))

    # # ---- (c) soft
    for dev in devices:
        logits, label = batch(4, device=dev)
        l0, g0 = loss_and_grad(lambda x: label_loss(x, prepare_labels(label.clone(), "soft"), "soft", 0.0), logits)
        lz, gz = loss_and_grad(lambda x: label_loss(x, prepare_labels(label.clone(), "zero"), "zero"), logits)
        check(f"(c) soft q=0 equals zero ({dev}; |dloss| {abs(float(l0 - lz)):.1e}, max |dgrad| "
              f"{float((g0 - gz).abs().max()):.1e})",
              torch.allclose(l0, lz, atol=1e-6, rtol=1e-6) and torch.allclose(g0, gz, atol=1e-7, rtol=1e-5))
        hard_pos = label.clone()
        hard_pos[hard_pos == -1] = 1
        l1, g1 = loss_and_grad(lambda x: label_loss(x, prepare_labels(label.clone(), "soft"), "soft", 1.0), logits)
        lh, gh = loss_and_grad(lambda x: nn.CrossEntropyLoss()(x.view(-1, 2).float(), hard_pos.view(-1)), logits)
        check(f"(c) soft q=1 equals hard positive targets ({dev}; |dloss| {abs(float(l1 - lh)):.1e})",
              torch.allclose(l1, lh, atol=1e-6, rtol=1e-6) and torch.allclose(g1, gh, atol=1e-7, rtol=1e-5))
    logits, label = batch(5)
    lab = prepare_labels(label.clone(), "soft")
    check("(c) soft keeps the -1 labels", torch.equal(lab, label))
    x = logits.clone()
    x[label == -1] = 0.0                       # # p = 0.5 exactly at uncertain entries
    _, g = loss_and_grad(lambda t: label_loss(t, lab, "soft", 0.5), x)
    check("(c) soft q=0.5: zero gradient at uncertain entries with p = 0.5", bool((g[label == -1] == 0).all()))
    x[label == -1] = torch.tensor([0.0, 3.0])  # # p > 0.5 -> gradient pushes the positive logit down
    _, g = loss_and_grad(lambda t: label_loss(t, lab, "soft", 0.5), x)
    check("(c) soft q=0.5: p > 0.5 at an uncertain entry is pushed down", bool((g[label == -1][:, 1] > 0).all()))
    n_all = label.numel()
    per = -(torch.stack([1 - ((label == 1) + 0.3 * (label == -1)).float().view(-1),
                         ((label == 1) + 0.3 * (label == -1)).float().view(-1)], 1)
            * torch.log_softmax(logits.view(-1, 2), 1)).sum(1)
    check("(c) soft: normaliser = all entries", torch.allclose(label_loss(logits, lab, "soft", 0.3), per.sum() / n_all,
                                                            atol=1e-6, rtol=0))

    # # ---- option resolution and the resume hash
    t = {}
    check("default policy = zero (q 0.5), config unchanged", resolve_policy(t) == ("zero", 0.5) and t == {})
    t = {}
    check("CLI soft writes policy + q into the config", resolve_policy(t, "soft", None) == ("soft", 0.5)
          and t == {"uncertain_policy": "soft", "uncertain_value": 0.5})
    t = {}
    check("CLI soft q=0.3", resolve_policy(t, "soft", 0.3) == ("soft", 0.3) and t["uncertain_value"] == 0.3)
    check("legacy train.ignore_index: true = ignore", resolve_policy({"ignore_index": True}) == ("ignore", 0.5))
    for bad in ((({"ignore_index": True}), "soft", None), ({}, "soft", 1.5), ({"uncertain_policy": "maybe"}, None, None)):
        try:
            resolve_policy(dict(bad[0]), bad[1], bad[2])
            ok = False
        except ValueError:
            ok = True
        check(f"refused: {bad}", ok)
    from train_kad import config_hash
    base = {"run_name": "x", "seed": 0, "train": {"batch_size": 4, "ignore_index": False, "max_steps": 3}}
    z = json.loads(json.dumps(base))
    resolve_policy(z["train"], "zero", None)
    zq = json.loads(json.dumps(base))
    resolve_policy(zq["train"], "zero", 0.7)
    s1 = json.loads(json.dumps(base))
    resolve_policy(s1["train"], "soft", 0.5)
    s2 = json.loads(json.dumps(base))
    resolve_policy(s2["train"], "soft", 0.3)
    i1 = json.loads(json.dumps(base))
    resolve_policy(i1["train"], "ignore", None)
    hs = [config_hash(c) for c in (base, z, zq, s1, s2, i1)]
    check("hash: policy zero (with or without q) hashes like the Task 14 config", hs[0] == hs[1] == hs[2])
    check("hash: soft 0.5, soft 0.3 and ignore all differ from zero and from each other", len(set(hs[2:])) == 4)
    check("hash_view does not modify its input", "uncertain_policy" in z["train"] and hash_view(z["train"]) is not z["train"])
    c = label_value_counts(np.array([[1, 0, -1], [0, 0, 1]], dtype=np.int8))
    check("label_value_counts", c == {"1": 2, "0": 3, "-1": 1, "other": 0, "entries": 6})


# ============================== end to end (synthetic data, GPU) ==============================

def run_train(script, cfg_path, tmp, *extra):
    if script == OLD_TRAIN:
        # # the archived Task 14 copy lives one folder deeper; give it the repository on sys.path
        code = ("import sys, runpy; sys.path.insert(0, r'%s'); sys.argv = [r'%s'] + sys.argv[1:]; "
                "runpy.run_path(r'%s', run_name='__main__')" % (REPO, script, script))
        cmd = [sys.executable, "-I", "-c", code]
    else:
        cmd = [sys.executable, "-I", str(script)]
    r = subprocess.run(cmd + ["--config", str(cfg_path), "--log-dir", str(tmp / "logs"), *extra],
                       capture_output=True, text=True, timeout=1800)
    return r.returncode, [l for l in r.stdout.splitlines() if l.strip()], r.stderr


def steps_of(tmp, run):
    with open(tmp / "runs" / run / "metrics.jsonl", encoding="utf-8") as fh:
        return [x for x in (json.loads(l) for l in fh) if x["type"] == "step"]


def weights(tmp, run):
    ck = torch.load(tmp / "runs" / run / "last.pt", map_location="cpu", weights_only=True)
    return {k: ck[k] for k in ("model", "image_encoder", "text_encoder")}


def same_weights(a, b):
    return all(a[k].keys() == b[k].keys() and all(torch.equal(a[k][n], b[k][n]) for n in a[k]) for k in a)


def e2e_tests():
    import synthetic_kad as syn
    from test_train_kad_synthetic import base_cfg, write_cfg
    tmp = Path(tempfile.mkdtemp(prefix="kad_uncertain_synth_"))
    try:
        mimic = syn.make_mimic(tmp / "build", n_studies=24)
        chex = syn.make_chexpert_val(tmp / "chex", n=16)
        nih = syn.make_nih_val(tmp / "nih", n=16)
        cache = tmp / "cache_synth"
        r = subprocess.run([sys.executable, "-I", str(REPO / "scripts" / "build_mimic_cache.py"), "--build-dir",
                            str(tmp / "build"), "--file-b", str(mimic["file_b"]), "--out", str(cache)],
                           capture_output=True, text=True)
        check("e2e: synthetic cache built", r.returncode == 0)
        labels = np.load(cache / "labels.npy")
        check("e2e: synthetic labels contain -1", int((labels == -1).sum()) > 0)
        over = {"deterministic": True, "validation.at_start": False, "validation.every_steps": 0,
                "train.batch_size": 4, "train.max_steps": 4, "seed": 0}
        runs = {}
        for name, script, extra in (("old", OLD_TRAIN, ()), ("new_default", NEW_TRAIN, ()),
                                    ("new_zero", NEW_TRAIN, ("--uncertain-policy", "zero")),
                                    ("new_ignore", NEW_TRAIN, ("--uncertain-policy", "ignore")),
                                    ("new_soft", NEW_TRAIN, ("--uncertain-policy", "soft", "--uncertain-value", "0.5"))):
            cfg = base_cfg(tmp, cache, mimic, chex, nih, run_name=name, **over)
            code, lines, err = run_train(script, write_cfg(tmp, name, cfg), tmp, *extra)
            if code != 0:
                print("    " + "\n    ".join(lines[-3:]))
            check(f"e2e {name}: exit 0, console = SUMMARY lines only", code == 0 and lines
                  and all(l.startswith("SUMMARY ") for l in lines) and not err.strip())
            runs[name] = {"steps": steps_of(tmp, name), "lines": lines}
        o = runs["old"]["steps"]
        for name in ("new_default", "new_zero"):
            n = runs[name]["steps"]
            check(f"e2e {name} vs Task 14 script: identical batches",
                  [x["batch_sha256"] for x in o] == [x["batch_sha256"] for x in n])
            check(f"e2e {name} vs Task 14 script: bit-identical step losses (loss, ce_image, ce_text, clip)",
                  all(a[k] == b[k] for a, b in zip(o, n) for k in ("loss", "ce_image", "ce_text", "clip"))
                  and len(o) == len(n) == 4)
            check(f"e2e {name} vs Task 14 script: bit-identical final weights",
                  same_weights(weights(tmp, "old"), weights(tmp, name)))
        hz = json.load(open(tmp / "runs" / "new_zero" / "config_resolved.json", encoding="utf-8"))["config_hash"]
        ho = json.load(open(tmp / "runs" / "old" / "config_resolved.json", encoding="utf-8"))["config_hash"]
        check("e2e: zero policy run has the Task 14 config hash (old runs stay resumable)", hz == ho)
        for name, pol in (("new_ignore", "uncertain-label policy ignore"), ("new_soft", "uncertain-label policy soft (q = 0.5)")):
            check(f"e2e {name}: policy line printed", any(pol in l for l in runs[name]["lines"]))
            s = runs[name]["steps"]
            check(f"e2e {name}: same batches as zero, finite losses, different label loss at step 1",
                  [x["batch_sha256"] for x in s] == [x["batch_sha256"] for x in o]
                  and all(np.isfinite(x["loss"]) for x in s) and s[0]["ce_image"] != o[0]["ce_image"]
                  and s[0]["clip"] == o[0]["clip"])
        check("e2e: label counts line printed (aggregates)", any("label values over all 41 labels" in l
                                                                for l in runs["new_default"]["lines"]))
        cfg = base_cfg(tmp, cache, mimic, chex, nih, run_name="new_soft", **over)
        code, lines, _ = run_train(NEW_TRAIN, write_cfg(tmp, "soft_resume_wrong", cfg), tmp, "--resume", "--max-steps", "5")
        check("e2e: resuming the soft run WITHOUT --uncertain-policy soft is refused", code == 1)
        code, lines, _ = run_train(NEW_TRAIN, write_cfg(tmp, "soft_resume", cfg), tmp, "--resume", "--max-steps", "5",
                                   "--uncertain-policy", "soft", "--uncertain-value", "0.5")
        check("e2e: resuming the soft run with the same policy works", code == 0 and any("resumed True" in l for l in lines))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    check("temporary folder deleted", not tmp.exists())


def main():
    unit_tests()
    if "--no-e2e" not in sys.argv:
        e2e_tests()
    print(f"ALL {N_OK} CHECKS PASSED")


if __name__ == "__main__":
    main()
