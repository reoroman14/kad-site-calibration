# Our own evaluation datasets.
#
# Rules (data protection):
# - batches contain only {"index", "image", "label"}; never image paths;
# - a sample that fails to load raises an error that names the INDEX only; the path and the original
#   error go to a log file in the data root's _logs folder (outside the repository);
# - loaders never drop the last partial batch (drop_last=False).
import datetime
import json
import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .paths import REPO_ROOT, is_inside

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def eval_transform(img_res):
    # # identical to the KAD test transforms (test_dataset.py / plot_visualize_512.py)
    return transforms.Compose([
        transforms.Resize([img_res, img_res], interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def kad_cxr14_test_transform(img_res):
    # # KAD's ChestX-ray14 TEST transform (dataset/test_dataset.py:34-39): Resize(img_res) with an int,
    # # i.e. the SHORTER side to img_res (aspect kept), bicubic; no crop. NIH images are 1024x1024 -> img_res^2.
    return transforms.Compose([
        transforms.Resize(img_res, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class SafeEvalDataset(Dataset):
    # # subclasses implement _image_path(i) and _label(i)
    def __init__(self, img_res, log_dir, transform=None):
        if is_inside(log_dir, REPO_ROOT):
            raise ValueError("log_dir must be outside the repository")
        self.log_dir = str(log_dir)
        self.transform = transform if transform is not None else eval_transform(img_res)

    def _image_path(self, index):
        raise NotImplementedError

    def _label(self, index):
        raise NotImplementedError

    def _log_failure(self, index, err):
        # # the only place where an individual file path is written: the data root's _logs folder
        try:
            os.makedirs(self.log_dir, exist_ok=True)
            with open(os.path.join(self.log_dir, "kadwrap_load_failures.log"), "a", encoding="utf-8") as fh:
                fh.write(f"{datetime.datetime.now().isoformat()}\t{type(self).__name__}\tindex={index}\t"
                         f"{self._image_path(index)}\t{type(err).__name__}: {err}\n")
        except Exception:  # noqa: BLE001
            pass

    def __getitem__(self, index):
        try:
            with Image.open(self._image_path(index)) as im:
                img = im.convert("RGB")
            image = self.transform(img)
            label = torch.as_tensor(self._label(index), dtype=torch.float32)
        except Exception as err:  # noqa: BLE001
            self._log_failure(index, err)
            # # 'from None' keeps the original message (which may contain the path) out of the traceback
            raise RuntimeError(f"sample index {index} could not be loaded "
                               f"({type(err).__name__}); details in the data-root _logs folder") from None
        return {"index": index, "image": image, "label": label}


class ChestXDet10Dataset(SafeEvalDataset):
    # # ChestX-Det10 test set: image-level label = class appears in the image's "syms" in test.json
    def __init__(self, test_json, image_dir, classes, img_res, log_dir):
        super().__init__(img_res, log_dir)
        with open(test_json, "r", encoding="utf-8") as fh:
            entries = json.load(fh)
        self.image_dir = str(image_dir)
        self.classes = list(classes)
        cls_index = {c: i for i, c in enumerate(self.classes)}
        self._files = []
        labels = np.zeros((len(entries), len(self.classes)), dtype=np.float32)
        unknown = 0
        for row, e in enumerate(entries):
            self._files.append(e["file_name"])
            for s in e.get("syms", []):
                if s in cls_index:
                    labels[row, cls_index[s]] = 1.0
                else:
                    unknown += 1
        if unknown:
            raise ValueError(f"{unknown} finding labels in test.json are not in the configured class list")
        self.labels = labels

    def _image_path(self, index):
        return os.path.join(self.image_dir, self._files[index])

    def _label(self, index):
        return self.labels[index]

    def __len__(self):
        return len(self._files)


class KadCsvDataset(SafeEvalDataset):
    # # CSV in KAD's test layout: column 0 = absolute image path, labels from column `label_start` on
    # # (KAD: test_dataset.py:30-32 uses iloc[:,0] and iloc[:,3:])
    def __init__(self, csv_path, img_res, log_dir, label_start=3, transform=None, label_cols=None):
        # # label_cols: explicit column indices (KAD CheXpert: [13, 7, 11, 10, 15]); otherwise label_start:
        import pandas as pd
        super().__init__(img_res, log_dir, transform)
        df = pd.read_csv(csv_path)
        self._paths = df.iloc[:, 0].astype(str).tolist()
        sel = df.iloc[:, list(label_cols)] if label_cols is not None else df.iloc[:, label_start:]
        self.label_names = list(sel.columns)
        self.labels = sel.to_numpy(dtype=np.float32)

    def _image_path(self, index):
        return self._paths[index]

    def _label(self, index):
        return self.labels[index]

    def __len__(self):
        return len(self._paths)


def make_eval_loader(dataset, batch_size, num_workers):
    # # evaluation loader: fixed order, every sample kept (drop_last=False)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False,
                      num_workers=num_workers, pin_memory=True, persistent_workers=False)
