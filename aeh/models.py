"""Load a model by its short name in config.yaml or by a folder path, with provenance.

    model, tokenizer, info = load_model("large")                 # pinned revision from config.yaml
    model, tokenizer, info = load_model("~/aeh/models/B_slog")   # a fine-tuned copy

`info` is a small dict (name, repo_id or path, revision, parameters) that run.py
writes into every result line, so any number can be traced back to the exact
weights that produced it.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import yaml
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from . import CONFIG_PATH


def read_config(path: Path = CONFIG_PATH) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def resolve(name_or_path: str, config: dict | None = None) -> dict:
    """Turn 'large' into {repo_id, revision, ...} from config.yaml, or a folder
    path into {path, revision: <from the folder's aeh_provenance.json if any>}."""
    config = config or read_config()
    models = config.get("models", {})
    if name_or_path in models:
        spec = dict(models[name_or_path])
        spec["name"] = name_or_path
        spec["source"] = spec["repo_id"]
        return spec
    path = Path(name_or_path).expanduser()
    if path.is_dir():
        prov_file = path / "aeh_provenance.json"      # written by the training scripts (Phase 4)
        prov = json.loads(prov_file.read_text()) if prov_file.is_file() else {}
        return {"name": path.name, "source": str(path), "path": str(path),
                "revision": prov.get("revision", "local"), "provenance": prov}
    raise ValueError(f"{name_or_path!r} is neither a model name in config.yaml nor a folder")


def load_model(name_or_path: str, device: str | torch.device | None = None,
               config: dict | None = None):
    """Returns (model in eval mode on device, tokenizer, info dict)."""
    spec = resolve(name_or_path, config)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    t0 = time.time()
    if "path" in spec:
        tokenizer = AutoTokenizer.from_pretrained(spec["path"])
        model = AutoModelForSeq2SeqLM.from_pretrained(spec["path"])
    else:
        tokenizer = AutoTokenizer.from_pretrained(spec["repo_id"], revision=spec["revision"])
        model = AutoModelForSeq2SeqLM.from_pretrained(spec["repo_id"], revision=spec["revision"])
    model.to(device).eval()
    info = {
        "model_name": spec["name"],
        "model_source": spec["source"],
        "model_revision": spec["revision"],
        "parameters": sum(p.numel() for p in model.parameters()),
        "device": str(device),
        "load_seconds": round(time.time() - t0, 1),
    }
    return model, tokenizer, info
