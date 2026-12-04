# Task 14 step 2: memory-safe MIMIC-CXR training data for KAD on Windows.
#
# Problem: KAD's MIMIC_Dataset (external/KAD/A3_CLIP/dataset/dataset.py:28-126) json.loads file B and file C
# (~1.3 GB of JSON) in __init__. Windows DataLoader workers are SPAWNED, so every worker unpickles its own copy:
# RAM ~ (1 + num_workers) x the in-memory size of B + C.
#
# Solution: scripts/build_mimic_cache.py runs KAD's OWN __getitem__ text logic once over every row and writes a
# compact cache folder (under <physionet>\derived\kad\v2_cache\<variant>\, never in the repository):
#   records.bin    per row: UTF-8 JSON [image_path, text]   (text = KAD's "entity" string for that row)
#   offsets.npy    int64 (rows + 1) byte offsets into records.bin
#   labels.npy     int8 (rows, n_labels): file A columns 1.. (KAD: np.asarray(data_info.iloc[:, 1:]))
#   manifest.json  format, counts, label names, input file sizes / mtimes / SHA256, fallback counters
# KadMimicCacheDataset reads ONE row per __getitem__ (seek + read; labels via a read-only memmap) and returns exactly
# what KAD's MIMIC_Dataset returns: {"image", "label" (np.int64), "entity" (str)}, plus "index" (row number).
# Images go through the same transform as KAD (RandomResizedCrop(scale 0.2-1, bicubic), HFlip, KAD's own
# RandomAugment(2, 7, ...) class imported from external/KAD, ToTensor, ImageNet normalisation).
# Equivalence with KAD's class is tested in tests/test_mimic_cache_equivalence.py (synthetic data).
#
# Data protection: batches never contain paths; a failing sample raises an error naming the index only, and the
# path goes to <log_dir>\kadwrap_load_failures.log (outside the repository).
import datetime
import json
import os
import sys
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset, Sampler

from .paths import KAD_A3_DIR, REPO_ROOT, is_inside

CACHE_FORMAT = "kad-mimic-cache-v1"
RECORDS, OFFSETS, LABELS, MANIFEST = "records.bin", "offsets.npy", "labels.npy", "manifest.json"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
# # KAD's augmentation list (dataset.py:50-51)
KAD_AUGS = ['Identity', 'AutoContrast', 'Equalize', 'Brightness', 'Sharpness', 'ShearX', 'ShearY', 'TranslateX',
            'TranslateY', 'Rotate']


class StaleCacheError(RuntimeError):
    pass


def kad_random_augment_class():
    # # KAD's own RandomAugment (dataset/randaugment.py), imported from the cloned repo without writing __pycache__
    if str(KAD_A3_DIR) not in sys.path:
        sys.path.insert(0, str(KAD_A3_DIR))
    sys.dont_write_bytecode = True
    from dataset.randaugment import RandomAugment  # noqa: E402  (KAD code)
    return RandomAugment


def kad_mimic_train_transform(img_res):
    # # identical to MIMIC_Dataset.transform (dataset.py:46-54); Image.BICUBIC == InterpolationMode.BICUBIC
    from torchvision import transforms
    RandomAugment = kad_random_augment_class()
    return transforms.Compose([
        transforms.RandomResizedCrop(img_res, scale=(0.2, 1.0), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(),
        RandomAugment(2, 7, isPIL=True, augs=list(KAD_AUGS)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def file_fingerprint(path, sha256=None):
    st = os.stat(path)
    out = {"name": os.path.basename(path), "bytes": st.st_size, "mtime_ns": st.st_mtime_ns}
    if sha256 is not None:
        out["sha256"] = sha256
    return out


class KadMimicCacheDataset(Dataset):
    def __init__(self, cache_dir, img_res=224, log_dir=None, inputs=None, transform=None, sample_seed=None):
        # # inputs: optional {"A": path, "B": path, "C": path}; if given, their size + mtime must match the manifest
        # # sample_seed: None = KAD behaviour (augmentation draws from the worker's global RNG streams).
        # #   An int = before each sample, random / numpy / torch are seeded from (sample_seed, epoch, row), so the
        # #   augmentation of a sample does not depend on worker count or on resuming. The index passed in may then
        # #   be epoch * len(self) + row (ResumableRandomSampler(encode_epoch=True)). Same transform, same
        # #   distribution as KAD; only the random stream differs.
        self.cache_dir = str(cache_dir)
        if is_inside(self.cache_dir, REPO_ROOT):
            raise ValueError("the cache must be outside the repository")
        with open(os.path.join(self.cache_dir, MANIFEST), encoding="utf-8") as fh:
            m = json.load(fh)
        if m.get("format") != CACHE_FORMAT:
            raise StaleCacheError("unknown cache format")
        if inputs:
            for k, p in inputs.items():
                rec = m["inputs"][k]
                st = os.stat(p)
                if st.st_size != rec["bytes"] or st.st_mtime_ns != rec["mtime_ns"]:
                    raise StaleCacheError(f"input file {k} changed since the cache was built; rebuild the cache")
        self.manifest = m
        self.n = int(m["rows"])
        self.label_names = list(m["label_names"])
        self.file_b_variant = m.get("file_b_variant")
        self.img_res = img_res
        self.log_dir = str(log_dir) if log_dir else os.path.join(self.cache_dir, "_logs")
        if is_inside(self.log_dir, REPO_ROOT):
            raise ValueError("log_dir must be outside the repository")
        self._transform = transform
        self.sample_seed = sample_seed
        self._fh = self._offsets = self._labels = None

    # # file handles / memmaps are opened lazily in each process and never pickled
    def __getstate__(self):
        d = dict(self.__dict__)
        d["_fh"] = d["_offsets"] = d["_labels"] = None
        if d.get("_transform_is_default"):
            d["_transform"] = None          # # rebuilt lazily in the worker
        return d

    def _open(self):
        if self._fh is None:
            self._offsets = np.load(os.path.join(self.cache_dir, OFFSETS), mmap_mode="r")
            self._labels = np.load(os.path.join(self.cache_dir, LABELS), mmap_mode="r")
            self._fh = open(os.path.join(self.cache_dir, RECORDS), "rb", buffering=0)
            if len(self._offsets) != self.n + 1 or self._labels.shape[0] != self.n:
                raise StaleCacheError("cache files do not match the manifest")

    def close(self):
        if self._fh is not None:
            self._fh.close()
        self._fh = self._offsets = self._labels = None

    @property
    def transform(self):
        if self._transform is None:
            self._transform = kad_mimic_train_transform(self.img_res)
            self._transform_is_default = True
        return self._transform

    def __len__(self):
        return self.n

    def record(self, index):
        # # -> (image_path, text). Internal use only: never print or return the path in a batch.
        self._open()
        a, b = int(self._offsets[index]), int(self._offsets[index + 1])
        self._fh.seek(a)
        path, text = json.loads(self._fh.read(b - a).decode("utf-8"))
        return path, text

    def text(self, index):
        return self.record(index)[1]

    def label(self, index):
        self._open()
        # # KAD: np.asarray(data_info.iloc[:,1:])[index] -> int64 row (collated to a torch.int64 tensor)
        return np.asarray(self._labels[index], dtype=np.int64)

    def _log_failure(self, index, path, err):
        try:
            os.makedirs(self.log_dir, exist_ok=True)
            with open(os.path.join(self.log_dir, "kadwrap_load_failures.log"), "a", encoding="utf-8") as fh:
                fh.write(f"{datetime.datetime.now().isoformat()}\tKadMimicCacheDataset\tindex={index}\t{path}\t"
                         f"{type(err).__name__}: {err}\n")
        except Exception:  # noqa: BLE001
            pass

    def _seed_sample(self, epoch, index):
        import random
        import torch
        s = int(np.random.SeedSequence([int(self.sample_seed), int(epoch), int(index)]).generate_state(1)[0])
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)

    def __getitem__(self, index):
        from PIL import Image
        index = int(index)
        epoch, index = divmod(index, self.n)
        path, text = self.record(index)
        label = self.label(index)
        try:
            img = Image.open(path).convert("RGB")      # # KAD: open_jpg(img_path).convert('RGB') (typo fixed)
            if self.sample_seed is not None:
                self._seed_sample(epoch, index)
            image = self.transform(img)
        except Exception as err:  # noqa: BLE001
            self._log_failure(index, path, err)
            raise RuntimeError(f"sample index {index} could not be loaded ({type(err).__name__}); "
                               f"details in the data-root _logs folder") from None
        return {"image": image, "label": label, "entity": text, "index": index}


class ResumableRandomSampler(Sampler):
    # # Deterministic shuffling: epoch e uses permutation(seed + e). start lets a resumed run skip the samples the
    # # interrupted run already consumed in that epoch, so the data order is the same as without the interruption.
    # # encode_epoch=True yields epoch * n + row (for KadMimicCacheDataset(sample_seed=...)).
    def __init__(self, n, seed, epoch=0, start=0, encode_epoch=False):
        self.n, self.seed, self.epoch, self.start = int(n), int(seed), int(epoch), int(start)
        self.encode_epoch = bool(encode_epoch)

    def set_epoch(self, epoch, start=0):
        self.epoch, self.start = int(epoch), int(start)

    def __iter__(self):
        perm = np.random.default_rng(self.seed + self.epoch).permutation(self.n)[self.start:]
        if self.encode_epoch:
            perm = perm + self.epoch * self.n
        return iter(perm.tolist())

    def __len__(self):
        return self.n - self.start
