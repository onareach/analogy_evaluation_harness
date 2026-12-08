#!/usr/bin/env bash
# Condition B: fine-tune the pretrained model on SLOG only.
#
#   ./11_condition_B/train.sh
#
# The command the study ran on 2026-11-22 (recorded in
# scripts/experiments/SLOG_FIM_convergence_v1/run_orchestrator.sh), without that script's
# queueing, archiving and pruning. About 5 hours on a Tesla T4.
# Writes $AEH_ROOT/models/B/slog_no_fim_early_stopping/. The checkpoint evaluated as B is its
# folder selected/ (lowest SLOG development loss). This trainer does not continue an
# interrupted run: delete the run folder and start again.
source "$(dirname "${BASH_SOURCE[0]}")/../03_shared_components/common.sh"

need "./07_slog/download.sh" "$SLOG_TRAIN" "$SLOG_DEV"

OUT="$MODELS/B/$RUN_B"
VAL_EVERY=200; MAX_UPDATES=5000; MAX_HOURS=36; SMOKE_ARGS=()
if is_smoke; then
  VAL_EVERY=4; MAX_UPDATES=8; MAX_HOURS=1; SMOKE_ARGS=(--log-every 1 --model "$SMOKE_MODEL")
fi

run "$PY" "$V1/train_with_early_stopping.py" \
  --schedule S_only --run-id "$RUN_B" --out "$OUT" \
  --semantic-train "$SLOG_TRAIN" --semantic-dev "$SLOG_DEV" --seed 42 \
  --batch-size 2 --grad-accum 8 --val-every "$VAL_EVERY" --patience 5 --min-rel-improve 0.001 \
  --max-semantic-updates "$MAX_UPDATES" --val-batch-size 4 --max-hours "$MAX_HOURS" \
  ${SMOKE_ARGS[@]+"${SMOKE_ARGS[@]}"}

echo "Next: ./11_condition_B/evaluate.sh"
