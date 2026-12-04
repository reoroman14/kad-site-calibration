# Build the official KAD model classes (from external/KAD/A3_CLIP, imported at runtime only)
# without any network access, and load released weights safely.
import sys
import types

import torch
import torchvision

from .checkpoint import safe_load
from .paths import KAD_A3_DIR

_KAD_IMPORTED = None


def _resnet_without_download(name):
    # # replacement for torchvision.models.resnet50(pretrained=True): random init, no ImageNet download.
    # # The weights are replaced by the KAD checkpoint anyway.
    def build(*args, **kwargs):
        return getattr(torchvision.models, name)(weights=None)
    return build


def import_kad():
    # # adds external/KAD/A3_CLIP to sys.path (runtime only) and imports the model module, patched
    global _KAD_IMPORTED
    if _KAD_IMPORTED is not None:
        return _KAD_IMPORTED
    if not KAD_A3_DIR.is_dir():
        raise FileNotFoundError("external/KAD/A3_CLIP not found; clone the official KAD repo first")
    if str(KAD_A3_DIR) not in sys.path:
        sys.path.insert(0, str(KAD_A3_DIR))
    # # never write __pycache__ files into external/ (the cloned repo stays untouched)
    sys.dont_write_bytecode = True
    from models import clip_tqn  # noqa: E402  (KAD code)

    # # the ResNet classes call models.resnet50(pretrained=True) inside __init__: route that to weights=None
    clip_tqn.models = types.SimpleNamespace(
        resnet50=_resnet_without_download("resnet50"),
        densenet121=_resnet_without_download("densenet121"),
    )
    _KAD_IMPORTED = clip_tqn
    return clip_tqn


def _open_jpg_fixed(url):
    # # KAD's open_jpg calls Image.opem (typo) and crashes on the first sample
    from PIL import Image
    return Image.open(url)


def patch_kad_datasets():
    # # fixes the open_jpg typo in KAD's own dataset modules (only needed if those classes are used)
    import_kad()
    from dataset import dataset as kad_dataset, test_dataset as kad_test_dataset  # noqa: E402
    kad_dataset.open_jpg = _open_jpg_fixed
    kad_test_dataset.open_jpg = _open_jpg_fixed


def _bert_from_local_config(bert_model_dir):
    # # replacement for CLP_clinical._get_bert_basemodel: architecture from the local Med-KEBERT
    # # config only. Its pytorch_model.bin is NOT loaded, because the KAD / Knowledge_Encoder
    # # checkpoints overwrite every text-encoder weight.
    from transformers import AutoModel, BertConfig

    def _get_bert_basemodel(self, bert_model_name, freeze_layers=None):
        config = BertConfig.from_pretrained(bert_model_dir, output_hidden_states=True, local_files_only=True)
        model = AutoModel.from_config(config)
        if freeze_layers is not None:
            for layer_idx in freeze_layers:
                for p in model.encoder.layer[layer_idx].parameters():
                    p.requires_grad = False
        return model
    return _get_bert_basemodel


def load_tokenizer(bert_model_dir):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(bert_model_dir, do_lower_case=True, local_files_only=True)


def tokenize(tokenizer, texts, max_length, device):
    # # same as KAD get_text_features, with the current transformers API (pad_to_max_length was removed)
    return tokenizer(list(texts), add_special_tokens=True, max_length=max_length, padding="max_length",
                     truncation=True, return_tensors="pt").to(device)


# # buffers that older transformers versions saved but current BertModel no longer keeps
_LEGACY_BUFFERS = ("bert_model.embeddings.position_ids",)


def _load_state(module, state, what):
    # # strict loading, except for known legacy buffers; returns the names that were ignored
    res = module.load_state_dict(state, strict=False)
    unexpected = [k for k in res.unexpected_keys if k not in _LEGACY_BUFFERS]
    if res.missing_keys or unexpected:
        raise RuntimeError(f"{what}: {len(res.missing_keys)} missing keys {res.missing_keys[:5]}, "
                           f"{len(unexpected)} unexpected keys {unexpected[:5]}")
    return [k for k in res.unexpected_keys if k in _LEGACY_BUFFERS]


def build_kad(img_res, bert_model_dir, device):
    # # returns (image_encoder, text_encoder, tqn) with random weights, built offline
    clip_tqn = import_kad()
    clip_tqn.CLP_clinical._get_bert_basemodel = _bert_from_local_config(bert_model_dir)
    if img_res == 224:
        image_encoder = clip_tqn.ModelRes(res_base_model="resnet50")
    else:
        image_encoder = clip_tqn.ModelRes512(res_base_model="resnet50")
    text_encoder = clip_tqn.CLP_clinical(bert_model_name=bert_model_dir)
    tqn = clip_tqn.TQN_Model()
    return image_encoder.to(device), text_encoder.to(device), tqn.to(device)


def load_kad_checkpoint(image_encoder, text_encoder, tqn, checkpoint_path):
    # # loads a released KAD checkpoint (weights_only=True); returns a small info dict (no paths)
    ckpt, allowed = safe_load(checkpoint_path)
    ignored = []
    ignored += _load_state(image_encoder, ckpt["image_encoder"], "image_encoder")
    ignored += _load_state(text_encoder, ckpt["text_encoder"], "text_encoder")
    ignored += _load_state(tqn, ckpt["model"], "model")
    info = {"epoch": ckpt.get("epoch"), "extra_safe_globals": allowed, "ignored_legacy_keys": ignored}
    del ckpt
    return info


def load_knowledge_encoder(text_encoder, checkpoint_path, freeze=True):
    # # loads the released Med-KEBERT knowledge-encoder checkpoint ({"state_dict": ...}) into CLP_clinical
    ckpt, allowed = safe_load(checkpoint_path)
    ignored = _load_state(text_encoder, ckpt["state_dict"], "knowledge encoder")
    if freeze:
        for p in text_encoder.parameters():
            p.requires_grad = False
    info = {"epoch": ckpt.get("epoch"), "extra_safe_globals": allowed, "ignored_legacy_keys": ignored}
    del ckpt
    return info


def count_params(module):
    return sum(p.numel() for p in module.parameters())
