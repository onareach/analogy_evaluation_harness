"""aeh: the Analogy Evaluation Harness (ENG 617A).

Modules, in the order data flows through them:

    datasets.py   raw benchmark files  ->  uniform Item records
    prompts.py    Item + template      ->  prompt text and verbalized options
    models.py     config.yaml name or folder  ->  loaded model + tokenizer + provenance
    scoring.py    model + prompts      ->  per-option scores and a prediction
    run.py        command line that ties the above together and writes JSON Lines
    report.py     JSON Lines           ->  accuracy tables, confidence intervals, paired tests

Every path is derived from one environment variable, AEH_ROOT (default ~/aeh),
so the same code runs on the EC2 instance, on Colab, or anywhere else.
"""

from __future__ import annotations

import os
from pathlib import Path

__version__ = "0.1.0"

AEH_ROOT = Path(os.environ.get("AEH_ROOT", "~/aeh")).expanduser()
RAW_DIR = AEH_ROOT / "data" / "raw"
MODELS_DIR = AEH_ROOT / "models"
RESULTS_DIR = AEH_ROOT / "results"

CODE_DIR = Path(__file__).resolve().parent.parent      # the repository folder
CONFIG_PATH = CODE_DIR / "config.yaml"
MANIFEST_PATH = RAW_DIR / "MANIFEST.json"
DEV_SLICES_PATH = CODE_DIR / "data" / "dev_slices.json"   # ids held out of story test sets for prompt selection
