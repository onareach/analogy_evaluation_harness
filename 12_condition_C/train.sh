#!/usr/bin/env bash
# Condition C, stage 1 of 2: fine-tune the pretrained model on SLOG with one FIM update after
# every four SLOG updates (S,S,S,S,I), to 5,000 SLOG updates. Stage 2, continue.sh, restores
# the state this leaves and continues the same training to 10,000 SLOG updates; Condition C
# is the checkpoint at the end of stage 2.
#
#   ./12_condition_C/train.sh
#
# The command the study ran on 2026-11-23 (recorded in
# scripts/experiments/SLOG_FIM_convergence_v1/run_orchestrator.sh), without that script's
# queueing, archiving and pruning. About 7 hours on a Tesla T4.
# Writes $AEH_ROOT/models/C/slog_interleaved_fim_early_stopping/:
#   resume/     the state after the last update (5,000): weights, optimizer, schedule,
#               random-number states and positions in both data streams. Stage 2 starts from it.
#   selected/   the checkpoint with the lowest SLOG development loss. Not used by stage 2,
#               and not the checkpoint of Condition C.
# This trainer does not continue an interrupted run: delete the run folder and start again.
source "$(dirname "${BASH_SOURCE[0]}")/../03_shared_components/common.sh"

need "./07_slog/download.sh" "$SLOG_TRAIN" "$SLOG_DEV"
need "./08_fim/build.sh" "$FIM_TRAIN"

OUT="$MODELS/C/$RUN_C"
VAL_EVERY=200; MAX_UPDATES=5000; MAX_HOURS=36; SMOKE_ARGS=()
if is_smoke; then
  VAL_EVERY=4; MAX_UPDATES=8; MAX_HOURS=1; SMOKE_ARGS=(--log-every 1 --model "$SMOKE_MODEL")
fi

run "$PY" "$V1/train_with_early_stopping.py" \
  --schedule interleaved --run-id "$RUN_C" --out "$OUT" \
  --semantic-train "$SLOG_TRAIN" --semantic-dev "$SLOG_DEV" --seed 42 \
  --batch-size 2 --grad-accum 8 --val-every "$VAL_EVERY" --patience 5 --min-rel-improve 0.001 \
  --max-semantic-updates "$MAX_UPDATES" --val-batch-size 4 --max-hours "$MAX_HOURS" \
  --fim "$FIM_TRAIN" \
  ${SMOKE_ARGS[@]+"${SMOKE_ARGS[@]}"}

echo "Next: ./12_condition_C/continue.sh   (stage 2, to 10,000 SLOG updates)"
