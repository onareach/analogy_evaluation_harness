"""Hold out a seeded dev slice of the story benchmarks for prompt selection.

    python scripts/make_dev_slices.py            # writes data/dev_slices.json (refuses to overwrite)
    python scripts/make_dev_slices.py --force    # regenerate (same seed -> same ids)

ARN and AnaloBench ship without a validation split.  Choosing a prompt on their
test items and then reporting accuracy on the same items would be selection on
the test set, so this script draws a fixed, stratified sample of ids once and
records it in the repository.  aeh.datasets serves those ids as split "dev"
and removes them from split "test".

Sizes: ARN 30 per (analogy_level, distractor_similarity) cell = 120 of 1,095;
AnaloBench 60 of 340.  Stratification keeps the ARN cells balanced.  Seed 0.
The file is committed so every replication sees the identical split.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aeh import DEV_SLICES_PATH            # noqa: E402
from aeh.datasets import BENCHMARKS        # noqa: E402

PLAN = {"arn": 30, "analobench": 60}       # arn: per category cell; analobench: total
SEED = 0


def stratified(items, per_cell: int, rng: random.Random) -> list[str]:
    by_cat = defaultdict(list)
    for it in items:
        by_cat[it.category].append(it.id)
    chosen = []
    for cat in sorted(by_cat):
        ids = sorted(by_cat[cat])
        chosen += rng.sample(ids, per_cell)
    return sorted(chosen)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if DEV_SLICES_PATH.is_file() and not args.force:
        print(f"{DEV_SLICES_PATH} exists; use --force to regenerate")
        return 1

    # Load the raw loaders directly (not aeh.datasets.load) so an existing
    # slice file does not affect what is sampled from.
    rng = random.Random(SEED)
    slices = {}
    arn_items = BENCHMARKS["arn"]["load"]("test")
    slices["arn"] = stratified(arn_items, PLAN["arn"], rng)
    ab_items = BENCHMARKS["analobench"]["load"]("test")
    slices["analobench"] = sorted(rng.sample(sorted(it.id for it in ab_items), PLAN["analobench"]))

    out = {
        "purpose": "ids held out of the test split and served as split 'dev' for prompt selection",
        "seed": SEED, "plan": PLAN,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sizes": {k: len(v) for k, v in slices.items()},
        "slices": slices,
    }
    DEV_SLICES_PATH.parent.mkdir(parents=True, exist_ok=True)
    DEV_SLICES_PATH.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {DEV_SLICES_PATH}: " + ", ".join(f"{k} {len(v)}" for k, v in slices.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
