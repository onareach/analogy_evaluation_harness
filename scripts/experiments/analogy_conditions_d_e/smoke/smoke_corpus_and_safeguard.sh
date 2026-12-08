#!/usr/bin/env bash
# Second engineering smoke test, for the training machine: the real corpus, the overlap safeguard,
# and the longest examples. Run after (or before) smoke_test.sh; it is independent of it.
# Tiny disposable runs; every run id begins with smoke_. Nothing outside $OUT is written.
#
#   CODE=... ANALOGY_TRAIN=... ANALOGY_VAL=... MANIFEST=... MANIFEST_SHA256=... bash smoke/smoke_corpus_and_safeguard.sh [output folder]
#
# Steps:
#   1  the trainer's tokenizer counts every example as the corpus builder did; nothing is over 512 / 128 tokens
#   2  the overlap check passes on the released corpus
#   3  the overlap check fails on a corpus with one planted evaluation question
#   4  the trainer refuses that corpus, with the failing report and with the passing report of the real corpus
#   5  a short run of A,A,I on the longest examples of every analogy form, gated by its own passing report:
#      finite losses, memory, seconds per update, validation, checkpoint
set -u
export AEH_ROOT="${AEH_ROOT:-$HOME/aeh}" HF_HOME="${HF_HOME:-$HOME/aeh/data/hf_cache}"
PY=${PY:-$HOME/aeh/env/bin/python}
CODE=${CODE:-$HOME/aeh/code}
D=${D:-$HOME/aeh/data}
OUT=${1:-${OUT:-/opt/dlami/nvme/aeh/analogy_conditions_d_e/_smoke}}
ANALOGY_TRAIN=${ANALOGY_TRAIN:-$D/analogy_corpus/v1/train.jsonl}
ANALOGY_VAL=${ANALOGY_VAL:-$D/analogy_corpus/v1/validation.jsonl}
MANIFEST=${MANIFEST:-$D/analogy_corpus/v1/aeh_eval_items.jsonl}
MANIFEST_SHA256=${MANIFEST_SHA256:?set MANIFEST_SHA256 to the expected SHA-256 of the evaluation-item manifest}
FIM_TRAIN=${FIM_TRAIN:-$D/fim/v1/fim_v1_train_pilot_exheld.jsonl}
FIM_HELDOUT=${FIM_HELDOUT:-$D/fim/v1/pilot_eval/instr_heldout.jsonl}
DE=$CODE/scripts/experiments/analogy_conditions_d_e
RUN=$OUT/corpus_$(date -u +%Y%m%dT%H%M%SZ)

for f in "$PY" "$DE/train_interleaved.py" "$DE/check_corpus_overlap.py" "$ANALOGY_TRAIN" "$ANALOGY_VAL" "$MANIFEST" \
         "$FIM_TRAIN" "$FIM_HELDOUT"; do
  [ -e "$f" ] || { echo "missing: $f"; exit 2; }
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
check() {  # check <train> <validation> <report>
  "$PY" "$DE/check_corpus_overlap.py" --train "$1" --validation "$2" --manifest "$MANIFEST" \
    --manifest-sha256 "$MANIFEST_SHA256" --out "$3"
}
train() {  # train <run-id> <analogy train> <analogy validation> <overlap report> [extra args...]
  local id=$1 tr=$2 va=$3 rep=$4; shift 4
  "$PY" "$DE/train_interleaved.py" --run-id "$id" --out "$RUN/runs/$id" --ckpt-dir "$RUN/ckpt/$id" \
    --pattern A,A,I --analogy-train "$tr" --analogy-val "$va" --fim "$FIM_TRAIN" --fim-heldout "$RUN/fim_heldout_8.jsonl" \
    --overlap-report "$rep" --batch-size 2 --grad-accum 8 --lr 1e-4 --seed 42 --seed-a 42 --log-every 1 --max-hours 1 --smoke "$@"
}

echo "=== 1: token counts of the whole corpus with the trainer's tokenizer ==="
expect 0 "1 token counts agree; nothing over the limits" "$PY" "$DE/smoke/check_token_counts.py" --code "$CODE" \
  --train "$ANALOGY_TRAIN" --validation "$ANALOGY_VAL"

echo "=== 2: overlap check on the released corpus ==="
expect 0 "2 released corpus passes" check "$ANALOGY_TRAIN" "$ANALOGY_VAL" "$RUN/overlap_report_released.json"

echo "=== 3: overlap check on a corpus with one planted evaluation question ==="
expect 0 "3a test corpora written" "$PY" "$DE/smoke/make_test_corpora.py" --train "$ANALOGY_TRAIN" \
  --validation "$ANALOGY_VAL" --manifest "$MANIFEST" --out "$RUN/corpora"
BAD=$RUN/corpora/contaminated
expect 1 "3b contaminated corpus fails" check "$BAD/train.jsonl" "$BAD/validation.jsonl" "$RUN/overlap_report_contaminated.json"

echo "=== 4: the trainer refuses the contaminated corpus (no training is performed) ==="
expect 6 "4a refused with its own failing report" train smoke_refused_contaminated "$BAD/train.jsonl" "$BAD/validation.jsonl" \
  "$RUN/overlap_report_contaminated.json" --cycles 2
expect 6 "4b refused with the passing report of the released corpus" train smoke_refused_borrowed_report "$BAD/train.jsonl" \
  "$BAD/validation.jsonl" "$RUN/overlap_report_released.json" --cycles 2
for id in smoke_refused_contaminated smoke_refused_borrowed_report; do
  [ -e "$RUN/ckpt/$id" ] && [ -n "$(ls -A "$RUN/ckpt/$id" 2>/dev/null)" ] && { echo "FAIL: refused run $id wrote weights"; FAILED=$((FAILED + 1)); }
done

echo "=== 5: the longest examples of every analogy form ==="
LONG=$RUN/corpora/longest
expect 0 "5a longest-example corpus passes the overlap check" check "$LONG/train.jsonl" "$LONG/validation.jsonl" \
  "$RUN/overlap_report_longest.json"
expect 0 "5b A,A,I on the longest examples" train smoke_d_longest "$LONG/train.jsonl" "$LONG/validation.jsonl" \
  "$RUN/overlap_report_longest.json" --cycles 8 --warmup-cycles 3 --val-every-cycles 4 --save-at-cycles 8 --resume-every-cycles 4

echo "=== result ==="
"$PY" - "$RUN/runs/smoke_d_longest" <<'EOF'
import json, sys
from pathlib import Path
run = Path(sys.argv[1])
if (run / "run_summary.json").exists():
    summary = json.loads((run / "run_summary.json").read_text())
    print("longest examples: timing", summary.get("timing"), "peak GPU MB", summary.get("peak_gpu_memory_mb"))
    rows = [json.loads(l) for l in (run / "updates.jsonl").open() if l.strip()]
    for s in ("A", "I"):
        mine = [r for r in rows if r["stream"] == s]
        if mine:
            secs = sorted(r["seconds"] for r in mine)
            print(f"  stream {s}: {len(mine)} updates; seconds median {secs[len(secs)//2]:.2f}, max {secs[-1]:.2f}; "
                  f"truncated inputs {sum(r['truncated_sources'] for r in mine)}, outputs {sum(r['truncated_targets'] for r in mine)}; "
                  f"losses finite: {all(r['loss_mean'] == r['loss_mean'] and abs(r['loss_mean']) < 1e9 for r in mine)}")
EOF
if [ "$FAILED" -eq 0 ]; then echo "CORPUS SMOKE PASSED $(date -u +%FT%TZ)   (disposable: $RUN)"; exit 0; fi
echo "CORPUS SMOKE FAILED: $FAILED check(s)   (kept for inspection: $RUN)"
exit 1
