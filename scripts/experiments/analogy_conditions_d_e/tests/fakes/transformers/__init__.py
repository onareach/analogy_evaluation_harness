"""A tiny stand-in for transformers, for tests only (see tests/fakes/torch/__init__.py)."""
import json
import math
import os
import zlib
from pathlib import Path
from types import SimpleNamespace

import torch

__version__ = "0.0-fake"
_NAN_AT = int(os.environ.get("FAKE_NAN_AT_FORWARD", "0"))
_forward_calls = {"training": 0}


class BatchEncoding(dict):
    def to(self, device):
        return self


class AutoTokenizer:
    """Whitespace tokenizer: one id per word, end-of-sequence id 1, padding id 0."""
    pad_token_id = 0
    vocabulary = {}

    @classmethod
    def from_pretrained(cls, source, revision=None):
        return cls()

    def save_pretrained(self, folder):
        (Path(folder) / "tokenizer_config.json").write_text("{}\n", encoding="utf-8")

    def _encode(self, text):
        ids = []
        for word in text.split():
            i = 2 + zlib.crc32(word.encode("utf-8")) % 50000
            self.vocabulary[i] = word
            ids.append(i)
        return ids + [1]

    def __call__(self, text=None, text_target=None, max_length=None, truncation=False, padding=False,
                 return_tensors=None, add_special_tokens=True):
        texts = text if text is not None else text_target
        single = isinstance(texts, str)
        seqs = [self._encode(t) for t in ([texts] if single else texts)]
        if truncation and max_length:
            seqs = [s[:max_length - 1] + [1] if len(s) > max_length else s for s in seqs]
        masks = [[1] * len(s) for s in seqs]
        if padding:
            longest = max(len(s) for s in seqs)
            masks = [m + [0] * (longest - len(m)) for m in masks]
            seqs = [s + [0] * (longest - len(s)) for s in seqs]
        if return_tensors == "pt":
            return BatchEncoding(input_ids=torch.Tensor(seqs), attention_mask=torch.Tensor(masks))
        return BatchEncoding(input_ids=seqs[0] if single else seqs, attention_mask=masks[0] if single else masks)

    def batch_decode(self, sequences, skip_special_tokens=True):
        rows = sequences.data if isinstance(sequences, torch.Tensor) else sequences
        return [" ".join(self.vocabulary.get(i, "?") for i in row if i > 1) for row in rows]


class AutoModelForSeq2SeqLM:
    """One parameter vector.  The loss of a batch is 1 + (w0 - x)^2, x a number
    made from the batch's tokens; in training mode a little noise from the
    global torch random state is added (as dropout would)."""

    def __init__(self, values=(0.5, 0.0, 0.0)):
        self.w = torch.Parameter(values)
        self.training = False

    @classmethod
    def from_pretrained(cls, source, revision=None, **kwargs):
        weights = Path(str(source)) / "model.safetensors"
        if weights.is_file():
            return cls(json.loads(weights.read_text(encoding="utf-8"))["w"])
        return cls()

    def save_pretrained(self, folder):
        (Path(folder) / "model.safetensors").write_text(json.dumps({"w": self.w.data}), encoding="utf-8")
        (Path(folder) / "config.json").write_text("{}\n", encoding="utf-8")

    def to(self, device):
        return self

    def train(self, mode=True):
        self.training = mode
        return self

    def eval(self):
        return self.train(False)

    def parameters(self):
        return [self.w]

    def state_dict(self):
        return {"w": torch.Tensor(list(self.w.data))}

    def __call__(self, input_ids=None, attention_mask=None, labels=None):
        tokens = input_ids._flat() + [t for t in labels._flat() if t != -100]
        x = (sum(tokens) % 97) / 97.0
        w0 = self.w.data[0]
        value = 1.0 + (w0 - x) ** 2
        if self.training:
            value += 0.01 * torch._rng.random()
            _forward_calls["training"] += 1
            if _forward_calls["training"] == _NAN_AT:
                value = math.nan
        return SimpleNamespace(loss=torch.Loss(value, self.w, [2 * (w0 - x), 0.0, 0.0]))

    def generate(self, input_ids=None, attention_mask=None, max_new_tokens=None, num_beams=1, do_sample=False):
        """'Answers' with the last word of each input."""
        out = []
        for row in input_ids.data:
            words = [t for t in row if t > 1]
            out.append(words[-1:] + [1])
        return out
