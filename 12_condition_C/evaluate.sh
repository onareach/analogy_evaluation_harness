#!/usr/bin/env bash
# Condition C: evaluate the final checkpoint of its training, at 10,000 SLOG updates.
#
#   ./12_condition_C/evaluate.sh
#
# The checkpoint evaluator of the study (2026-12-02): first the eight analogy benchmarks and
# the two controls, then SLOG test and generalization. About 8 hours on a Tesla T4.
# Results: $AEH_ROOT/results/C/interleaved_continuation_lr1e-4_seed42/S10000/
source "$(dirname "${BASH_SOURCE[0]}")/../03_shared_components/common.sh"

if (( $# > 0 )); then sed -n '2,8p' "${BASH_SOURCE[0]}" >&2; exit 2; fi

need "./12_condition_C/continue.sh" "$MODELS/C/$RUN_C_CONT/run_summary.json"
evaluate_checkpoint "$RUN_C_CONT" "$RESULTS/C" --run-dir "$MODELS/C/$RUN_C_CONT" --which final
echo "Results: $RESULTS/C/$RUN_C_CONT/ (the folder named after the final checkpoint; S10000 in a full run)"
