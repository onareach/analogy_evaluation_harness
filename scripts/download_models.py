"""Pre-download the FLAN-T5 checkpoints and pin their versions in config.yaml.

Run from the code folder with the project environment active:
    python scripts/download_models.py

Files go into the Hugging Face cache ($HF_HOME, which setup puts under
$AEH_ROOT/data/hf_cache). For each model the script asks the Hub for the commit
hash currently at the head of the model repository, downloads exactly that
revision, and records the hash under the "models:" key of config.yaml (next to
this scripts/ folder's parent). Every later load passes that hash as revision=,
so evaluation and fine-tuning always start from byte-identical weights even if
Google later pushes a new commit.

The script never loads a model into memory; it only copies files. The first
real load happens in gpu_smoke.py.
"""

# Store type hints as strings instead of evaluating them, so that newer hint
# syntax such as "str | None" (Python 3.10+) does not break on older Pythons.
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import yaml
from huggingface_hub import HfApi, snapshot_download

# --------------------------------------------------------------------------- #
# 1. What to download                                                          #
# --------------------------------------------------------------------------- #

# Short name -> Hugging Face model repository. "small" is for fast smoke tests
# and development; "base" is the study model named in the research proposal;
# "large" (783M) is being probed as a candidate primary model (2026-11-12).
MODELS = {
    "small": "google/flan-t5-small",
    "base": "google/flan-t5-base",
    "large": "google/flan-t5-large",
}

# Only the files a model load needs. This skips alternative weight formats
# (TensorFlow, Flax, older .bin files) that would triple the download.
ALLOW_PATTERNS = [
    "config.json",
    "generation_config.json",
    "*.safetensors",
    "*.safetensors.index.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "spiece.model",          # the SentencePiece vocabulary T5 tokenizers use
    "README.md",
]

AEH_ROOT = Path(os.environ.get("AEH_ROOT", "~/aeh")).expanduser()
CODE_DIR = Path(__file__).resolve().parent.parent      # scripts/ -> code folder
DEFAULT_CONFIG = CODE_DIR / "config.yaml"


# --------------------------------------------------------------------------- #
# 2. Helpers                                                                   #
# --------------------------------------------------------------------------- #

def parameter_count(local_dir: Path) -> int | None:
    """Total parameters, read from the safetensors header without loading weights.

    A .safetensors file begins with an 8-byte little-endian length N, then N
    bytes of JSON describing every tensor's dtype and shape. Multiplying out
    the shapes gives the parameter count for free.
    """
    total = 0
    found = False
    for path in local_dir.glob("*.safetensors"):
        found = True
        with path.open("rb") as handle:
            header_len = int.from_bytes(handle.read(8), "little")
            header = json.loads(handle.read(header_len))
        for name, info in header.items():
            if name == "__metadata__":
                continue
            count = 1
            for dim in info["shape"]:
                count *= dim
            total += count
    return total if found else None


def load_config(path: Path) -> dict:
    if path.is_file():
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {}


def save_config(path: Path, config: dict) -> None:
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


# --------------------------------------------------------------------------- #
# 3. Main                                                                      #
# --------------------------------------------------------------------------- #

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help=f"config file to update (default: {DEFAULT_CONFIG})")
    parser.add_argument("--only", default="", help="comma-separated short names, e.g. small")
    parser.add_argument("--repin", action="store_true",
                        help="ignore hashes already in config.yaml and re-pin to the current head")
    args = parser.parse_args()

    hf_home = os.environ.get("HF_HOME")
    if not hf_home:
        print("WARNING: HF_HOME is not set; files will go to ~/.cache/huggingface, "
              "outside the AEH folder. Run setup_env.sh or export HF_HOME first.")
    else:
        print(f"HF_HOME = {hf_home}")

    config = load_config(args.config)
    models_section = config.setdefault("models", {})
    wanted = [s.strip() for s in args.only.split(",") if s.strip()] or list(MODELS)
    api = HfApi()

    for short in wanted:
        repo_id = MODELS[short]
        pinned = None if args.repin else models_section.get(short, {}).get("revision")
        revision = pinned or api.model_info(repo_id).sha
        print(f"[{short}] {repo_id} @ {revision[:12]}"
              + (" (pinned from config)" if pinned else " (current head, now pinned)"))
        local_dir = Path(snapshot_download(repo_id=repo_id, repo_type="model",
                                           revision=revision, allow_patterns=ALLOW_PATTERNS))
        params = parameter_count(local_dir)
        size_mb = sum(p.stat().st_size for p in local_dir.rglob("*") if p.is_file()) / 2**20
        print(f"        {params/1e6:.1f}M parameters, {size_mb:.0f} MB on disk" if params
              else f"        {size_mb:.0f} MB on disk")
        models_section[short] = {
            "repo_id": repo_id,
            "revision": revision,
            "parameters": params,
            "downloaded": datetime.now().astimezone().isoformat(timespec="seconds"),
        }

    save_config(args.config, config)
    print(f"\nconfig.yaml updated: {args.config}")
    return 0


if __name__ == "__main__":
    sys.exit(main())