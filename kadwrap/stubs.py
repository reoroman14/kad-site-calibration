# Stub modules for imports in the KAD code that we must not (or cannot) use.
#
# - petrel_client: internal Shanghai AI Lab object-storage client. clip_tqn.py creates a Client at
#   import time, so construction must succeed, but ANY use (get/put/...) raises.
# - pytorch_pretrained_vit: imported by clip_tqn.py even for the ResNet encoders; we never use ViT.
import sys
import types


class _DisabledPetrelClient:
    # # constructed at import time by models/clip_tqn.py; harmless as long as nothing is called
    def __init__(self, *args, **kwargs):
        pass

    def __getattr__(self, name):
        raise RuntimeError(f"petrel_client is stubbed by kadwrap: remote storage call '{name}' is disabled")


class _DisabledViT:
    def __init__(self, *args, **kwargs):
        raise RuntimeError("pytorch_pretrained_vit is stubbed by kadwrap: the ViT encoder is not supported")


def install_stubs():
    if "petrel_client" not in sys.modules:
        pkg = types.ModuleType("petrel_client")
        sub = types.ModuleType("petrel_client.client")
        sub.Client = _DisabledPetrelClient
        pkg.client = sub
        pkg.__kadwrap_stub__ = True
        sys.modules["petrel_client"] = pkg
        sys.modules["petrel_client.client"] = sub
    if "pytorch_pretrained_vit" not in sys.modules:
        vit = types.ModuleType("pytorch_pretrained_vit")
        vit.ViT = _DisabledViT
        vit.__kadwrap_stub__ = True
        sys.modules["pytorch_pretrained_vit"] = vit
