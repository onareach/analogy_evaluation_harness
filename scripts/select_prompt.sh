#!/usr/bin/env bash
# Phase 3, step 14: score every prompt configuration on the held-out selection
# data, so that the template, shot count, and primary scoring method can be
# frozen in config.yaml before any test item is scored.
#
#   bash scripts/select_prompt.sh            # model large (default)
#   MODEL=base bash scripts/select_prompt.sh
#
# Selection data (never reported as results):
#   word  analogies: relbert validation splits  sat u2 u4 google bats   (358 items)
#   story analogies: dev slices of arn and analobench (data/dev_slices.json, 180 items)
# Grid:
#   word : templates bare explicit assertion  x  shots 0 1 2
#   story: templates bare explicit            x  shots 0 1      (one story demo exists)
# Each run computes likelihood, calibrated, and letter.  Shot runs average 3
# demonstration draws.  Output: $AEH_ROOT/results/select/<model>_<kind>_<template>_<shots>shot.jsonl
# Summarize with:  python scripts/summarize_selection.py
set -euo pipefail

AEH_ROOT="${AEH_ROOT:-$HOME/aeh}"
MODEL="${MODEL:-large}"
CODE_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$CODE_DIR"
if [[ -f "$AEH_ROOT/env/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "$AEH_ROOT/env/bin/activate"
fi
export HF_HOME="${HF_HOME:-$AEH_ROOT/data/hf_cache}"
export PYTHONUNBUFFERED=1          # progress lines reach the log as they happen
OUT="$AEH_ROOT/results/select"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/select_${MODEL}.log") 2>&1
echo "== select_prompt.sh $(date -u +%FT%TZ) model=$MODEL"

for t in bare explicit assertion; do
    for s in 0 1 2; do
        echo "-- word $t ${s}-shot"
        python -m aeh.run --model "$MODEL" --benchmarks sat u2 u4 google bats --split valid \
            --template "$t" --shots "$s" --demo-draws 3 \
            --out "$OUT/${MODEL}_word_${t}_${s}shot.jsonl"
    done
done

for t in bare explicit; do
    for s in 0 1; do
        echo "-- story $t ${s}-shot"
        python -m aeh.run --model "$MODEL" --benchmarks arn analobench --split dev \
            --template "$t" --shots "$s" --demo-draws 1 \
            --out "$OUT/${MODEL}_story_${t}_${s}shot.jsonl"
    done
done

echo "== done $(date -u +%FT%TZ)"
python scripts/summarize_selection.py --model "$MODEL"
