#!/usr/bin/env bash
# Condition E: fine-tune the pretrained model on SLOG, the analogy corpus and FIM, in the
# pattern S,S,A,S,S,A,I for 1,250 cycles (5,000 SLOG, 2,500 analogy and 1,250 FIM updates).
#
#   ./14_condition_E/train.sh
#
# Condition E is the experiment the study's records call E1; the run identifier, the
# configuration file and the checkpoint names keep that name.
#
# Jobs 00_overlap_check and 05_e1_train of
# scripts/experiments/analogy_conditions_d_e/configs/queue.json (the training command is also
# the `cmd` of configs/condition_e1.json), without S3 archiving. About 8.7 hours on a Tesla T4.
# The trainer refuses to start without a passing overlap report for exactly its two corpus
# files, so the report is made first. The checkpoint evaluated as E is the last one,
# ckpt_C01250. An interrupted run continues from its last saved state when the script is
# started again.
source "$(dirname "${BASH_SOURCE[0]}")/../03_shared_components/common.sh"

need "./09_analogy_corpus/build.sh" "$CORPUS_DIR/train.jsonl" "$CORPUS_DIR/validation.jsonl"
need "./05_analogy_benchmarks/verify.sh" "$EVAL_ITEMS"
need "./07_slog/download.sh" "$SLOG_TRAIN" "$SLOG_DEV"
need "./08_fim/build.sh" "$FIM_TRAIN" "$FIM_HELDOUT"

OUT="$MODELS/E/$RUN_E"
CKPT="$CKPTS/E/$RUN_E"
REPORT="$MODELS/E/overlap_report.json"

CYCLES=1250; WARMUP=17; VAL_EVERY=125; SLOG_VAL_EVERY=250; SAVE_AT=(250 500 750 1000 1250)
RESUME_EVERY=25; MAX_HOURS=24; HELDOUT="$FIM_HELDOUT"; SMOKE_SLOG=(); SMOKE_ARGS=()
if is_smoke; then   # the settings of the study's own smoke test (scripts/.../analogy_conditions_d_e/smoke/smoke_test.sh)
  CYCLES=6; WARMUP=3; VAL_EVERY=2; SLOG_VAL_EVERY=3; SAVE_AT=(4); RESUME_EVERY=2; MAX_HOURS=1
  HELDOUT="$(smoke_fim_heldout)"
  SMOKE_SLOG=(--dev-limit 40 --extra-val-limit 8)
  SMOKE_ARGS=(--analogy-val-limit 24 --log-every 1 --model "$SMOKE_MODEL" --smoke)
fi

if ! is_dry; then mkdir -p "$(dirname "$REPORT")"; fi
run "$PY" "$DE/check_corpus_overlap.py" --train "$CORPUS_DIR/train.jsonl" --validation "$CORPUS_DIR/validation.jsonl" \
  --manifest "$EVAL_ITEMS" --manifest-sha256 "$EVAL_ITEMS_SHA256" --out "$REPORT"

run "$PY" "$DE/train_interleaved.py" --run-id "$RUN_E" --out "$OUT" --ckpt-dir "$CKPT" \
  --pattern S,S,A,S,S,A,I --cycles "$CYCLES" \
  --analogy-train "$CORPUS_DIR/train.jsonl" --analogy-val "$CORPUS_DIR/validation.jsonl" \
  --max-source-len-a 512 --max-target-len-a 128 --seed-a 42 \
  --semantic-train "$SLOG_TRAIN" --semantic-dev "$SLOG_DEV" --dev-subset-ids "$SUBSET" \
  ${SMOKE_SLOG[@]+"${SMOKE_SLOG[@]}"} \
  --fim "$FIM_TRAIN" --fim-heldout "$HELDOUT" \
  --batch-size 2 --grad-accum 8 --lr 1e-4 --warmup-cycles "$WARMUP" --seed 42 \
  --val-every-cycles "$VAL_EVERY" --slog-val-every-cycles "$SLOG_VAL_EVERY" --val-batch-size 4 \
  --save-at-cycles "${SAVE_AT[@]}" \
  --resume-every-cycles "$RESUME_EVERY" --overlap-report "$REPORT" --auto-resume --max-hours "$MAX_HOURS" \
  ${SMOKE_ARGS[@]+"${SMOKE_ARGS[@]}"}

echo "Checkpoints: $CKPT"
echo "Next: ./14_condition_E/evaluate.sh"
