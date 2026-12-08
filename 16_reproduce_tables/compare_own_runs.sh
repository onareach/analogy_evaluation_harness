#!/usr/bin/env bash
# Step 16, after your own training and evaluation: compare the five conditions on the same
# questions, as the principal results do.
#
#   ./16_reproduce_tables/compare_own_runs.sh [name of the comparison, default my_runs]
#
# Runs the study's comparison program, scripts/analysis/compare_analogy_models.py, on the
# result files the entry points of steps 10 to 14 wrote under $AEH_ROOT/results: accuracy under
# every scoring rule, paired bootstrap intervals, exact McNemar tests with Holm correction,
# and a table with one row per question. No GPU; about five minutes.
# Output: $AEH_ROOT/results/comparison/<name>/
#
# The five models are labelled A, B, C, D and E. Condition C is the final checkpoint of its
# training (10,000 SLOG updates). The tables written to <name>/tables/ can be laid beside the
# study's in 15_results/principal/: accuracy_by_model.csv beside accuracy_by_condition.csv, and
# per_question.csv beside per_question.csv, in the same layout. The program's two pairwise
# tables do not name the pair in each row (their columns y and x hold the two accuracies); the
# pairs are in summary.json and report.md, and in the study's files of 15_results/principal/.
source "$(dirname "${BASH_SOURCE[0]}")/../03_shared_components/common.sh"

NAME="${1:-my_runs}"
A1="$RESULTS/A/large.jsonl"; A2="$RESULTS/A/scan_large.jsonl"
B="$RESULTS/B/$RUN_B/analogy/analogy.jsonl"
C="$RESULTS/C/$RUN_C_CONT/S10000/analogy/analogy.jsonl"
D="$RESULTS/D/$RUN_D/final/analogy/analogy.jsonl"
E="$RESULTS/E/$RUN_E/final/analogy/analogy.jsonl"
need "the evaluate.sh of steps 10 to 14" "$A1" "$A2" "$B" "$C" "$D" "$E"

run "$PY" scripts/analysis/compare_analogy_models.py \
  --model "A=$A1,$A2" \
  --model "B=$B" \
  --model "C=$C" \
  --model "D=$D" \
  --model "E=$E" \
  --reference A --registry "$REGISTRY" \
  --out-root "$RESULTS/comparison" --analysis-run-id "$NAME"

echo "The comparison is in $RESULTS/comparison/$NAME"
