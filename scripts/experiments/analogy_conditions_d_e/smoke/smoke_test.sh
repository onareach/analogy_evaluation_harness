#!/usr/bin/env bash
# Engineering smoke test of train_interleaved.py and its tools.  For the training machine (needs the GPU).
# Tiny disposable runs; every run id begins with smoke_, so nothing is archived to S3 and nothing
# can be mistaken for a study run.  Nothing outside $OUT is written.
#
#   bash smoke/smoke_test.sh [output folder]
#
# All paths are set here (each can also be given in the environment).
set -u
export AEH_ROOT="${AEH_ROOT:-$HOME/aeh}" HF_HOME="${HF_HOME:-$HOME/aeh/data/hf_cache}"
PY=${PY:-$HOME/aeh/env/bin/python}
CODE=${CODE:-$HOME/aeh/code}
D=${D:-$HOME/aeh/data}
OUT=${1:-${OUT:-/opt/dlami/nvme/aeh/analogy_conditions_d_e/_smoke}}   # needs about 30 GB with MODEL=large
ANALOGY_TRAIN=${ANALOGY_TRAIN:-$D/analogy_corpus/v1/train.jsonl}
ANALOGY_VAL=${ANALOGY_VAL:-$D/analogy_corpus/v1/validation.jsonl}
OVERLAP_REPORT=${OVERLAP_REPORT:-}                                     # optional: a real report; then the gate is run too
SLOG_TRAIN=${SLOG_TRAIN:-$D/raw/slog/data/cogs_LF/train.tsv}
SLOG_DEV=${SLOG_DEV:-$D/raw/slog/data/cogs_LF/dev.tsv}
FIM_TRAIN=${FIM_TRAIN:-$D/fim/v1/fim_v1_train_pilot_exheld.jsonl}
FIM_HELDOUT=${FIM_HELDOUT:-$D/fim/v1/pilot_eval/instr_heldout.jsonl}
MODEL=${MODEL:-large}                                                  # "small" gives a quicker, lighter pass
DE=$CODE/scripts/experiments/analogy_conditions_d_e
SUBSET=$CODE/scripts/experiments/SLOG_FIM_convergence_v2/configs/slog_dev_subset_ids.json
RUN=$OUT/$(date -u +%Y%m%dT%H%M%SZ)

for f in "$PY" "$DE/train_interleaved.py" "$ANALOGY_TRAIN" "$ANALOGY_VAL" "$SLOG_TRAIN" "$SLOG_DEV" \
         "$FIM_TRAIN" "$FIM_HELDOUT" "$SUBSET"; do
  [ -e "$f" ] || { echo "missing: $f (set the variables at the top of $0)"; exit 2; }
done
mkdir -p "$RUN/runs" "$RUN/ckpt" || exit 2
head -8 "$FIM_HELDOUT" > "$RUN/fim_heldout_8.jsonl"
cd "$CODE" || exit 2
echo "smoke test folder: $RUN"

FAILED=0
expect() {  # expect <exit code> <label> <command...>
  local want=$1 label=$2; shift 2
  "$@"
  local got=$?
  if [ "$got" -eq "$want" ]; then echo "PASS [$label] exit $got"
  else echo "FAIL [$label] exit $got, expected $want"; FAILED=$((FAILED + 1)); fi
}

GATE=()
[ -n "$OVERLAP_REPORT" ] && GATE=(--overlap-report "$OVERLAP_REPORT")
A=(--analogy-train "$ANALOGY_TRAIN" --analogy-val "$ANALOGY_VAL" --analogy-val-limit 24)
I=(--fim "$FIM_TRAIN" --fim-heldout "$RUN/fim_heldout_8.jsonl")
S=(--semantic-train "$SLOG_TRAIN" --semantic-dev "$SLOG_DEV" --dev-subset-ids "$SUBSET" --dev-limit 40 --extra-val-limit 8)
# 6 cycles; warm-up over 3 of them; validation every 2; a kept checkpoint at 4 and the final one at 6.
SCHED=(--cycles 6 --warmup-cycles 3 --val-every-cycles 2 --slog-val-every-cycles 3 --save-at-cycles 4
       --resume-every-cycles 2 --batch-size 2 --grad-accum 8 --lr 1e-4 --seed 42 --seed-a 42
       --log-every 1 --max-hours 1 --model "$MODEL" --smoke)

train() {  # train <run-id> <pattern> [extra args...]
  local id=$1 pattern=$2; shift 2
  "$PY" "$DE/train_interleaved.py" --run-id "$id" --out "$RUN/runs/$id" --ckpt-dir "$RUN/ckpt/$id" \
    --pattern "$pattern" "${SCHED[@]}" "$@"
}

echo "=== 1: pattern A,A,I, uninterrupted: validation, kept checkpoint at cycle 4, final checkpoint ==="
expect 0 "1 D uninterrupted" train smoke_d_full A,A,I "${A[@]}" "${I[@]}" ${GATE[@]+"${GATE[@]}"} --auto-resume

echo "=== 2: the same run stopped after cycle 5 (last saved state: cycle 4), then resumed ==="
expect 9 "2a D stopped after cycle 5" train smoke_d_resumed A,A,I "${A[@]}" "${I[@]}" ${GATE[@]+"${GATE[@]}"} \
  --auto-resume --debug-stop-after-cycle 5
expect 7 "2b saved state without --auto-resume is refused" train smoke_d_resumed A,A,I "${A[@]}" "${I[@]}" \
  ${GATE[@]+"${GATE[@]}"}
expect 7 "2c saved state with another analogy seed is refused" train smoke_d_resumed A,A,I "${A[@]}" "${I[@]}" \
  ${GATE[@]+"${GATE[@]}"} --auto-resume --seed-a 43
expect 0 "2d D resumed to the end" train smoke_d_resumed A,A,I "${A[@]}" "${I[@]}" ${GATE[@]+"${GATE[@]}"} --auto-resume
# A second uninterrupted run measures how much two identical runs differ on this GPU; the resumed
# run may differ from the first by about as much, and its first update after resuming by almost nothing.
expect 0 "2e D uninterrupted, repeated" train smoke_d_repeat A,A,I "${A[@]}" "${I[@]}" ${GATE[@]+"${GATE[@]}"} --auto-resume
expect 0 "2f resumed run equals uninterrupted run" "$PY" "$DE/smoke/compare_updates.py" \
  "$RUN/runs/smoke_d_full" "$RUN/runs/smoke_d_resumed" --repeat "$RUN/runs/smoke_d_repeat"

echo "=== 3: pattern S,S,A,S,S,A,I for the same number of cycles ==="
expect 0 "3 E1" train smoke_e1_full S,S,A,S,S,A,I "${A[@]}" "${I[@]}" "${S[@]}" ${GATE[@]+"${GATE[@]}"} --auto-resume

echo "=== 4: D and E1 received the same analogy and FIM batches, token counts and learning rates ==="
expect 0 "4a exposure of A and I identical in D and E1" "$PY" "$DE/compare_exposure.py" \
  "$RUN/runs/smoke_d_full/updates.jsonl" "$RUN/runs/smoke_e1_full/updates.jsonl" --streams A I
expect 0 "4b walk of the D schedule" "$PY" "$DE/verify_stream_order.py" --pattern A,A,I --cycles 6 \
  --analogy-train "$ANALOGY_TRAIN" --fim "$FIM_TRAIN" --out "$RUN/order_d.json"
expect 0 "4c walk of the E1 schedule" "$PY" "$DE/verify_stream_order.py" --pattern S,S,A,S,S,A,I --cycles 6 \
  --analogy-train "$ANALOGY_TRAIN" --fim "$FIM_TRAIN" --semantic-train "$SLOG_TRAIN" --out "$RUN/order_e1.json"
expect 0 "4d walks agree on A and I" "$PY" "$DE/verify_stream_order.py" \
  --compare "$RUN/order_d.json" "$RUN/order_e1.json" --streams A I
walk_equals_log() {  # the walk predicts exactly the batches the trainer logged
  "$PY" - "$1" "$2" <<'EOF'
import json, sys
walk = json.load(open(sys.argv[1], encoding="utf-8"))["streams"]
rows = [json.loads(line) for line in open(sys.argv[2], encoding="utf-8") if line.strip()]
ok = all([r["batch_digest"] for r in rows if r["stream"] == s] == e["digests"] for s, e in walk.items())
print("walk equals training log:", ok)
sys.exit(0 if ok else 1)
EOF
}
expect 0 "4e D walk equals D training log" walk_equals_log "$RUN/order_d.json" "$RUN/runs/smoke_d_full/updates.jsonl"
expect 0 "4f E1 walk equals E1 training log" walk_equals_log "$RUN/order_e1.json" "$RUN/runs/smoke_e1_full/updates.jsonl"

echo "=== 5: refusals (no training is performed in any of these) ==="
printf '{"status":"pass","prohibited_matches":0,"corpus_files":{"train":{"sha256":"%064d"},"validation":{"sha256":"%064d"}}}\n' 0 0 \
  > "$RUN/overlap_report_not_matching.json"
expect 6 "5a overlap report for other files is refused" train smoke_refused_overlap A,A,I "${A[@]}" "${I[@]}" \
  --overlap-report "$RUN/overlap_report_not_matching.json"
expect 8 "5b --smoke with a run id not beginning smoke_ is refused" train not_a_smoke_name A,A,I "${A[@]}" "${I[@]}"
expect 8 "5c smoke_ run id without --smoke is refused" "$PY" "$DE/train_interleaved.py" --run-id smoke_without_flag \
  --out "$RUN/runs/smoke_without_flag" --pattern A,A,I --cycles 6 --analogy-train "$ANALOGY_TRAIN" \
  --analogy-val "$ANALOGY_VAL" --fim "$FIM_TRAIN" --fim-heldout "$RUN/fim_heldout_8.jsonl"
[ -e "$RUN/ckpt/smoke_refused_overlap/resume" ] && { echo "FAIL: the refused run wrote a state"; FAILED=$((FAILED + 1)); }

echo "=== result ==="
echo "seconds per update by stream (D, then E1):"
"$PY" -c "import json,sys
for p in sys.argv[1:]:
    print(' ', json.load(open(p))['timing'], json.load(open(p))['peak_gpu_memory_mb'])" \
  "$RUN/runs/smoke_d_full/run_summary.json" "$RUN/runs/smoke_e1_full/run_summary.json"
if [ "$FAILED" -eq 0 ]; then echo "SMOKE PASSED $(date -u +%FT%TZ)   (disposable: $RUN)"; exit 0; fi
echo "SMOKE FAILED: $FAILED check(s)   (kept for inspection: $RUN)"
exit 1
