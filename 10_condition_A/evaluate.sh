#!/usr/bin/env bash
# Condition A: evaluate the pretrained FLAN-T5-large. There is no training.
#
#   ./10_condition_A/evaluate.sh
#
# Four commands, as the study ran them:
#   1. the seven benchmarks of the first group and the two controls   -> $AEH_ROOT/results/A/large.jsonl
#   2. SCAN                                                           -> $AEH_ROOT/results/A/scan_large.jsonl
#   3. SLOG, in-distribution test and generalization set              -> $AEH_ROOT/results/A/slog/
#   4. relation-level metrics of the SLOG outputs (no GPU, under a minute)
#                                                                     -> $AEH_ROOT/results/A/lf_relational_metrics/
# About 3.3 hours for 1 and 2 together on a Tesla T4. The time of 3 was not recorded; the
# pretrained model produces long outputs there, so allow several hours.
# An interrupted run of 1 or 2 continues where it stopped when the script is started again.
source "$(dirname "${BASH_SOURCE[0]}")/../03_shared_components/common.sh"

need "./05_analogy_benchmarks/download.sh, ./06_piqa_copa/download.sh, ./07_slog/download.sh" \
  "$RAW/relbert" "$RAW/analobench" "$RAW/arn" "$RAW/piqa" "$RAW/copa" "$RAW/slog"

MODEL=large
LIMIT=()
if is_smoke; then MODEL="$SMOKE_MODEL"; LIMIT=(--limit "$SMOKE_LIMIT"); fi
OUT="$RESULTS/A"

run "$PY" -m aeh.run --model "$MODEL" --benchmarks tier1 control --split test \
  --out "$OUT/large.jsonl" ${LIMIT[@]+"${LIMIT[@]}"}
run "$PY" -m aeh.run --model "$MODEL" --benchmarks scan --split test \
  --out "$OUT/scan_large.jsonl" ${LIMIT[@]+"${LIMIT[@]}"}
run "$PY" scripts/eval_slog.py --model "$MODEL" --splits test gen --batch-size 8 \
  --out "$OUT/slog" ${LIMIT[@]+"${LIMIT[@]}"}

run "$PY" scripts/analysis/evaluate_lf_relations.py \
  --pred "pretrained_baseline/flan_t5_large_zero_shot/slog_test=$OUT/slog/test.predictions.jsonl" \
  --pred "pretrained_baseline/flan_t5_large_zero_shot/slog_gen=$OUT/slog/gen.predictions.jsonl" \
  --registry "$REGISTRY" --out-root "$OUT/lf_relational_metrics" --analysis-run-id pretrained_slog_zero_shot

echo "Results: $OUT"
echo "Accuracy by benchmark:  $PY -m aeh.report $OUT/large.jsonl --by benchmark"
