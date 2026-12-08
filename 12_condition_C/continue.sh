#!/usr/bin/env bash
# Condition C, stage 2 of 2: restore the state stage 1 left at 5,000 SLOG updates and continue
# the same training to 10,000, keeping checkpoints at 6,000, 7,000, 7,500, 8,000, 9,000 and
# 10,000. The last one, at 10,000 SLOG updates, is Condition C.
#
#   ./12_condition_C/continue.sh
#
# The command of job 01_continuation_train in
# scripts/experiments/SLOG_FIM_convergence_v2/configs/queue.json (the restart of 2026-12-02),
# without S3 archiving. About 8 hours on a Tesla T4; the six checkpoints take 19 GB.
# An interrupted run continues from its last saved state when the script is started again.
#
# Restoration. The trainer restores the weights, the optimizer, the schedule, the random-number
# states and the positions in both data streams from stage 1's folder resume/, and refuses to
# train unless (a) the two files of that folder have the checksums it is given and (b) it
# reproduces the development loss stage 1 recorded. The study's own stage-1 state is not
# distributed, so this script takes the checksums from YOUR stage 1. To require the study's
# state instead, set
#   RESUME_WEIGHTS_SHA256=c718978b1d78739c7d2913d4a753fbfadf5000abc9f3d3141cf5a0d6e53c49db
#   RESUME_STATE_SHA256=b060c4e7e0b8980be6404a26d2567a98ea019894d0050342026496dc5a0bda4e
# (a retrained stage 1 will not match them: training on a GPU is not bit-reproducible).
source "$(dirname "${BASH_SOURCE[0]}")/../03_shared_components/common.sh"

PARENT="${PARENT_RESUME:-$MODELS/C/$RUN_C/resume}"
need "./12_condition_C/train.sh" "$PARENT/model.safetensors" "$PARENT/training_state.pt"
need "./07_slog/download.sh" "$SLOG_TRAIN" "$SLOG_DEV"
need "./08_fim/build.sh" "$FIM_TRAIN" "$FIM_HELDOUT"

OUT="$MODELS/C/$RUN_C_CONT"
CKPT="$CKPTS/C/$RUN_C_CONT"
W="${RESUME_WEIGHTS_SHA256:-$(sha256_of "$PARENT/model.safetensors")}"
S="${RESUME_STATE_SHA256:-$(sha256_of "$PARENT/training_state.pt")}"

VAL_EVERY=200; MAX_UPDATES=10000; MAX_HOURS=36; HELDOUT="$FIM_HELDOUT"
SAVE_AT=(6000 7000 7500 8000 9000 10000); EXTRA_VAL_AT=(5000 6000 7000 7500 8000 9000 10000)
PARENT_RUN="SLOG_FIM_convergence_v1/slog_interleaved_fim_early_stopping"
SMOKE_ARGS=()
if is_smoke; then
  # Stage 1 of a smoke test stops at 8 SLOG updates; continue to 16 and keep 12 and 16.
  # The whole development set is used, because the loss stage 1 recorded must be reproduced.
  VAL_EVERY=4; MAX_UPDATES=16; MAX_HOURS=1; HELDOUT="$(smoke_fim_heldout)"
  SAVE_AT=(12 16); EXTRA_VAL_AT=(8 12 16); PARENT_RUN="smoke/$RUN_C"
  SMOKE_ARGS=(--smoke --extra-val-limit 8 --log-every 1 --model "$SMOKE_MODEL")
fi

run "$PY" "$V2/train_v2.py" --schedule interleaved --run-id "$RUN_C_CONT" --out "$OUT" --ckpt-dir "$CKPT" \
  --semantic-train "$SLOG_TRAIN" --semantic-dev "$SLOG_DEV" --fim "$FIM_TRAIN" \
  --batch-size 2 --grad-accum 8 --val-every "$VAL_EVERY" --patience 5 --min-rel-improve 0.001 \
  --val-batch-size 4 --dev-subset-ids "$SUBSET" --fim-heldout "$HELDOUT" \
  --auto-resume --seed 42 --lr 1e-4 --max-semantic-updates "$MAX_UPDATES" --max-hours "$MAX_HOURS" \
  --resume-from "$PARENT" --resume-weights-sha256 "$W" --resume-state-sha256 "$S" \
  --parent-run "$PARENT_RUN" \
  --save-at "${SAVE_AT[@]}" --extra-val-at "${EXTRA_VAL_AT[@]}" \
  --no-early-stop \
  --policy-note "2026-12-02: plateau-based early stopping is no longer enforced for the continuation. The research objective is whether further interleaved SLOG/FIM training recovers analogy accuracy, so the run continues to 10,000 SLOG updates. Validation loss and the best-validation checkpoint are still recorded." \
  ${SMOKE_ARGS[@]+"${SMOKE_ARGS[@]}"}

echo "Checkpoints: $CKPT"
echo "Next: ./12_condition_C/evaluate.sh   (the final checkpoint)"
