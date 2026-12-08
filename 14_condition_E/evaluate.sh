#!/usr/bin/env bash
# Condition E: evaluate the final checkpoint on the eight analogy benchmarks and the two
# controls, then on SLOG.
#
#   ./14_condition_E/evaluate.sh
#
# Jobs 07_e1_analogy_final and 08_e1_slog_final of
# scripts/experiments/analogy_conditions_d_e/configs/queue.json. About 3.3 hours and
# 4.7 hours on a Tesla T4.
# Results: $AEH_ROOT/results/E/condition_e1_lr1e-4_seed42/final/{analogy,slog}/
# ("e1" is the study's internal name for Condition E.)
source "$(dirname "${BASH_SOURCE[0]}")/../03_shared_components/common.sh"

LAST=ckpt_C01250
if is_smoke; then LAST=ckpt_C00006; fi
need "./14_condition_E/train.sh" "$CKPTS/E/$RUN_E/$LAST"

evaluate_checkpoint "$RUN_E" "$RESULTS/E" --model-dir "$CKPTS/E/$RUN_E/$LAST" --label final
echo "Results: $RESULTS/E/$RUN_E"
