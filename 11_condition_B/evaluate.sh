#!/usr/bin/env bash
# Condition B: evaluate the selected checkpoint on SLOG, the held-out FIM items, the eight
# analogy benchmarks and the two controls.
#
#   ./11_condition_B/evaluate.sh
#
# The evaluation driver the study ran on 2026-11-22. Allow about 8 hours on a Tesla T4
# (the time was not recorded; see the README).
# Writes $AEH_ROOT/results/B/slog_no_fim_early_stopping/{slog,instruction,analogy}/.
# Steps already finished are not repeated when the script is started again.
source "$(dirname "${BASH_SOURCE[0]}")/../03_shared_components/common.sh"

evaluate_selected "$MODELS/B/$RUN_B/selected" "$RUN_B" "$RESULTS/B"
echo "Results: $RESULTS/B/$RUN_B"
