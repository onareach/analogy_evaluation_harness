#!/usr/bin/env bash
# Condition D: evaluate the final checkpoint on the eight analogy benchmarks and the two
# controls, then on SLOG.
#
#   ./13_condition_D/evaluate.sh
#
# Jobs 03_d_analogy_final and 10_d_slog_final of
# scripts/experiments/analogy_conditions_d_e/configs/queue.json. About 3.3 hours and
# 0.6 hours on a Tesla T4.
# Results: $AEH_ROOT/results/D/condition_d_lr1e-4_seed42/final/{analogy,slog}/
source "$(dirname "${BASH_SOURCE[0]}")/../03_shared_components/common.sh"

LAST=ckpt_C01250
if is_smoke; then LAST=ckpt_C00006; fi
need "./13_condition_D/train.sh" "$CKPTS/D/$RUN_D/$LAST"

evaluate_checkpoint "$RUN_D" "$RESULTS/D" --model-dir "$CKPTS/D/$RUN_D/$LAST" --label final
echo "Results: $RESULTS/D/$RUN_D"
