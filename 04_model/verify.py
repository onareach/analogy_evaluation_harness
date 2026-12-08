#!/usr/bin/env python3
"""Step 04, verification: is the pinned FLAN-T5 revision in the Hugging Face cache, complete?

    python 04_model/verify.py [large|base|small]

Checks, for the model named in config.yaml (models:):
  1. the cache holds a snapshot of exactly the pinned revision;
  2. the files a model load needs are there;
  3. the weights hold the number of parameters recorded in config.yaml
     (read from the safetensors header; the weights are not loaded);
  4. for `large`, tokenizer.json has the checksum the analogy-corpus builder recorded
     (09_analogy_corpus/config/training_corpus_v1.toml), and model.safetensors has the
     checksum the study recorded for Condition A (provenance/experiments/
     pretrained_baseline/2026-12-02_slog_zero_shot/manifest.json).
For `base` and `small` the study recorded no checksums; the SHA-256 of the weights is
printed for your records.

Standard library and PyYAML only. Exit code 0 means every check passed.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
REQUIRED = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"]
OPTIONAL = ["generation_config.json", "special_tokens_map.json", "spiece.model"]   # not published for every size
# Recorded in 09_analogy_corpus/config/training_corpus_v1.toml, [tokenizer], and checked by the corpus builder.
TOKENIZER_SHA256 = {"large": "fe2ebbbbde2985be723e0ce18217853e4020c5e9d35bd07be2c27ab9d3ead57a"}
WEIGHTS_SHA256 = {"large": "a9dd06ce490f139af36e9eb77dd3758b4fd07a08a73d5a1abe5ff2591e2d388e"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def parameter_count(weights: Path) -> int:
    with weights.open("rb") as fh:
        (n,) = struct.unpack("<Q", fh.read(8))
        header = json.loads(fh.read(n))
    total = 0
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        size = 1
        for d in entry["shape"]:
            size *= d
        total += size
    return total


def main() -> int:
    name = sys.argv[1] if len(sys.argv) > 1 else "large"
    spec = yaml.safe_load((REPO / "config.yaml").read_text())["models"][name]
    aeh_root = Path(os.environ.get("AEH_ROOT", "~/aeh")).expanduser()
    hf_home = Path(os.environ.get("HF_HOME", aeh_root / "data" / "hf_cache")).expanduser()
    snap = hf_home / "hub" / ("models--" + spec["repo_id"].replace("/", "--")) / "snapshots" / spec["revision"]
    print(f"{spec['repo_id']} @ {spec['revision']}\n  expected at {snap}")
    if not snap.is_dir():
        print("FAILED: no snapshot of that revision in the cache. Run ./04_model/download.sh")
        return 1
    failed = False
    for f in REQUIRED + OPTIONAL:
        p = snap / f
        if p.is_file():
            print(f"  ok       {f}  ({p.stat().st_size:,} bytes)")
        elif f in OPTIONAL:
            print(f"  absent   {f}  (not required)")
        else:
            print(f"  MISSING  {f}")
            failed = True
    if failed:
        return 1
    n = parameter_count(snap / "model.safetensors")
    ok = n == spec["parameters"]
    print(f"  parameters {n:,}  (config.yaml: {spec['parameters']:,})  {'ok' if ok else 'DIFFERENT'}")
    failed |= not ok
    want = TOKENIZER_SHA256.get(name)
    if want:
        got = sha256(snap / "tokenizer.json")
        print(f"  tokenizer.json sha256 {got}  {'ok' if got == want else 'DIFFERENT from ' + want}")
        failed |= got != want
    got = sha256(snap / "model.safetensors")
    want = WEIGHTS_SHA256.get(name)
    if want:
        print(f"  model.safetensors sha256 {got}  {'ok' if got == want else 'DIFFERENT from ' + want}")
        failed |= got != want
    else:
        print(f"  model.safetensors sha256 {got}  (for your records)")
    print("FAILED" if failed else "ok")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
