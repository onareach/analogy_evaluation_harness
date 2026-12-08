"""Stand-in for safetensors.safe_open, for tests only: reads the JSON the fake model writes."""
import json

import torch


class safe_open:
    def __init__(self, path, framework=None, device=None):
        with open(path, encoding="utf-8") as fh:
            self._tensors = json.load(fh)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def keys(self):
        return list(self._tensors)

    def get_tensor(self, key):
        return torch.Tensor(self._tensors[key])
