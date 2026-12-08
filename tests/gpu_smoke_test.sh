#!/usr/bin/env bash
# Engineering smoke test of the training and evaluation entry points, for a machine with a GPU.
#
#   ./tests/gpu_smoke_test.sh                 every part, in order
#   ./tests/gpu_smoke_test.sh A D             only the named parts: A B C D E study
#   AEH_SMOKE_MODEL=small ./tests/gpu_smoke_test.sh     the same with FLAN-T5-small (quick, little disk;
#                                                       fetch it first: ./04_model/download.sh small)
#   AEH_DRY_RUN=1 ./tests/gpu_smoke_test.sh   print the commands and run nothing
#
# Before it: steps 02 and 04 to 09. It runs every entry point of steps 10 to 14 with AEH_SMOKE=1:
# a few optimizer updates, a few evaluation items, checkpoints saved and restored. Then, in the
# part named `study`, it runs the study's own smoke test of the D and E trainer and compares the
# runs made through the entry points with the runs made by that script.
#
# Everything is written under $AEH_ROOT/smoke. Run identifiers begin with smoke_. Nothing here
# is a study run, and no number it produces means anything. A pass shows that the software
# works on this machine; it does not show that a full run reproduces the reported results.
#
# Exit code 0 only if every check passed. The log is $AEH_ROOT/smoke/smoke_test.log.
# With FLAN-T5-large on a Tesla T4: an estimated 2 to 3 hours and up to 90 GB under $AEH_ROOT/smoke.
export AEH_SMOKE=1
source "$(dirname "${BASH_SOURCE[0]}")/../03_shared_components/common.sh"
set +e                      # a failed check is counted, not fatal

PARTS=("$@")
if (( ${#PARTS[@]} == 0 )); then PARTS=(A B C D E study); fi
for part in "${PARTS[@]}"; do
  case "$part" in A|B|C|D|E|study) ;; *) echo "usage: $0 [A] [B] [C] [D] [E] [study]" >&2; exit 2 ;; esac
done
SMOKE="$AEH_ROOT/smoke"
if ! is_dry; then mkdir -p "$SMOKE"; exec > >(tee -a "$SMOKE/smoke_test.log") 2>&1; fi
echo "== gpu_smoke_test.sh $(date -u +%FT%TZ)  parts: ${PARTS[*]}  model: $SMOKE_MODEL  folder: $SMOKE"

FAILED=0; PASSED=0
expect() {  # expect <exit code> <label> <command...>
  local want="$1" label="$2" got
  shift 2
  echo "--- $label"
  if is_dry && [[ "$1" != ./* ]]; then echo "+ $*"; return 0; fi   # entry points print their own commands
  "$@"
  got=$?
  if is_dry; then return 0; fi
  if [[ "$got" -eq "$want" ]]; then echo "PASS [$label] exit $got"; PASSED=$((PASSED + 1))
  else echo "FAIL [$label] exit $got, expected $want"; FAILED=$((FAILED + 1)); fi
}
have() {  # have <label> <file>...: each exists and is not empty
  local label="$1" f ok=0
  shift
  if is_dry; then echo "+ check that these exist: $*"; return 0; fi
  for f in "$@"; do [[ -s "$f" ]] || { echo "missing or empty: $f"; ok=1; }; done
  if (( ok == 0 )); then echo "PASS [$label]"; PASSED=$((PASSED + 1)); else echo "FAIL [$label]"; FAILED=$((FAILED + 1)); fi
}
json_true() {  # json_true <label> <file> <key>: the file's top-level key is true
  if is_dry; then echo "+ check that $3 is true in $2"; return 0; fi
  expect 0 "$1" "$PY" -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))[sys.argv[2]] is True else 1)' "$2" "$3"
}
records() {  # records <label> <number> <folder>: that many evaluations of each kind were recorded below the folder
  local label="$1" n="$2" folder="$3" kind got ok=0
  if is_dry; then echo "+ check for $n evaluation records of each kind below $folder"; return 0; fi
  for kind in analogy slog; do
    got="$(find "$folder" -name "eval_record.$kind.json" 2>/dev/null | wc -l | tr -d ' ')"
    [[ "$got" -eq "$n" ]] || { echo "eval_record.$kind.json: $got below $folder, expected $n"; ok=1; }
  done
  if (( ok == 0 )); then echo "PASS [$label]"; PASSED=$((PASSED + 1)); else echo "FAIL [$label]"; FAILED=$((FAILED + 1)); fi
}
wanted() { local p; for p in "${PARTS[@]}"; do [[ "$p" == "$1" ]] && return 0; done; return 1; }

if wanted A; then
  echo "=== A: the pretrained model, a few items of every benchmark and of SLOG"
  expect 0 "A evaluate" ./10_condition_A/evaluate.sh
  have "A outputs" "$RESULTS/A/large.jsonl" "$RESULTS/A/scan_large.jsonl" \
    "$RESULTS/A/slog/test.summary.json" "$RESULTS/A/slog/gen.summary.json"
fi

if wanted B; then
  echo "=== B: 8 SLOG updates, validation every 4; then evaluation of the selected checkpoint"
  expect 0 "B train" ./11_condition_B/train.sh
  have "B checkpoints" "$MODELS/B/$RUN_B/best/model.safetensors" "$MODELS/B/$RUN_B/selected/model.safetensors" \
    "$MODELS/B/$RUN_B/resume/model.safetensors" "$MODELS/B/$RUN_B/resume/training_state.pt"
  json_true "B training complete" "$MODELS/B/$RUN_B/aeh_provenance.json" training_complete
  expect 0 "B train again: already complete, nothing retrained" ./11_condition_B/train.sh
  expect 0 "B evaluate" ./11_condition_B/evaluate.sh
  have "B results" "$RESULTS/B/$RUN_B/analogy/analogy.jsonl" "$RESULTS/B/$RUN_B/slog/test.summary.json"
fi

if wanted C; then
  echo "=== C, stage 1: 8 SLOG updates with FIM interleaved (S,S,S,S,I)"
  expect 0 "C train" ./12_condition_C/train.sh
  have "C stage-1 state" "$MODELS/C/$RUN_C/selected/model.safetensors" \
    "$MODELS/C/$RUN_C/resume/model.safetensors" "$MODELS/C/$RUN_C/resume/training_state.pt"
  echo "=== C, stage 2: a wrong checksum of the stage-1 state must stop it before any training (exit 4)"
  expect 4 "C continuation refuses a state with another checksum" \
    env RESUME_WEIGHTS_SHA256="$(printf '%064d' 0)" ./12_condition_C/continue.sh
  if ! is_dry && [[ -e "$CKPTS/C/$RUN_C_CONT/ckpt_S00012" ]]; then
    echo "FAIL [the refused continuation wrote a checkpoint]"; FAILED=$((FAILED + 1))
  fi
  echo "=== C, stage 2: restore the state at 8 SLOG updates, verify it, continue to 16"
  expect 0 "C continue" ./12_condition_C/continue.sh
  json_true "C restoration verified (checksums, optimizer, schedule, stream positions, development loss)" \
    "$MODELS/C/$RUN_C_CONT/restore_report.json" passed
  have "C stage-2 checkpoints" "$CKPTS/C/$RUN_C_CONT/ckpt_S00012/model.safetensors" \
    "$CKPTS/C/$RUN_C_CONT/ckpt_S00016/model.safetensors" "$MODELS/C/$RUN_C_CONT/run_summary.json"
  expect 0 "C continue again: already complete, nothing retrained" ./12_condition_C/continue.sh
  echo "=== C: evaluation of the final checkpoint (16 updates here; 10,000 in a full run)"
  expect 0 "C evaluate" ./12_condition_C/evaluate.sh
  records "C results, final checkpoint" 1 "$RESULTS/C/$RUN_C_CONT"
fi

if wanted D; then
  echo "=== D: overlap check, then 6 cycles of A,A,I; checkpoints at cycles 4 and 6"
  expect 0 "D train" ./13_condition_D/train.sh
  have "D checkpoints" "$CKPTS/D/$RUN_D/ckpt_C00004/model.safetensors" "$CKPTS/D/$RUN_D/ckpt_C00006/model.safetensors" \
    "$MODELS/D/$RUN_D/updates.jsonl"
  json_true "D training complete" "$MODELS/D/$RUN_D/run_summary.json" training_complete
  expect 0 "D evaluate" ./13_condition_D/evaluate.sh
  records "D results" 1 "$RESULTS/D/$RUN_D"
fi

if wanted E; then
  echo "=== E: overlap check, then 6 cycles of S,S,A,S,S,A,I; checkpoints at cycles 4 and 6"
  expect 0 "E train" ./14_condition_E/train.sh
  have "E checkpoints" "$CKPTS/E/$RUN_E/ckpt_C00004/model.safetensors" "$CKPTS/E/$RUN_E/ckpt_C00006/model.safetensors" \
    "$MODELS/E/$RUN_E/updates.jsonl"
  json_true "E training complete" "$MODELS/E/$RUN_E/run_summary.json" training_complete
  expect 0 "E evaluate" ./14_condition_E/evaluate.sh
  records "E results" 1 "$RESULTS/E/$RUN_E"
  if wanted D; then
    expect 0 "D and E were given the same analogy and FIM batches, token counts and learning rates" \
      "$PY" "$DE/compare_exposure.py" "$MODELS/D/$RUN_D/updates.jsonl" "$MODELS/E/$RUN_E/updates.jsonl" --streams A I
  fi
fi

if wanted study; then
  echo "=== The study's own smoke test of the D and E trainer (interruption and resumption, refusals,"
  echo "    identical exposure), run unchanged with its locations given in the environment"
  STUDY="$SMOKE/study_smoke_test"
  GATE=""
  [[ -f "$MODELS/D/overlap_report.json" ]] && GATE="$MODELS/D/overlap_report.json"
  expect 0 "the study's smoke test" env PY="$(command -v "$PY" || echo "$PY")" CODE="$REPO" D="$AEH_ROOT/data" OUT="$STUDY" \
    MODEL="$SMOKE_MODEL" ANALOGY_TRAIN="$CORPUS_DIR/train.jsonl" ANALOGY_VAL="$CORPUS_DIR/validation.jsonl" \
    OVERLAP_REPORT="$GATE" SLOG_TRAIN="$SLOG_TRAIN" SLOG_DEV="$SLOG_DEV" FIM_TRAIN="$FIM_TRAIN" \
    FIM_HELDOUT="$FIM_HELDOUT" bash "$DE/smoke/smoke_test.sh"
  if ! is_dry; then
    LAST="$(ls -d "$STUDY"/*/ 2>/dev/null | tail -1)"
    echo "=== The entry points beside the study's script: same settings, same batches"
    for pair in "D:$RUN_D:smoke_d_full:A I" "E:$RUN_E:smoke_e1_full:S A I"; do
      IFS=: read -r name run theirs streams <<< "$pair"
      [[ -f "$MODELS/$name/$run/updates.jsonl" && -f "${LAST}runs/$theirs/updates.jsonl" ]] || {
        echo "skipped [$name]: run part $name first"; continue; }
      # shellcheck disable=SC2086
      expect 0 "$name: entry point and study script gave the trainer the same batches" \
        "$PY" "$DE/compare_exposure.py" "${LAST}runs/$theirs/updates.jsonl" "$MODELS/$name/$run/updates.jsonl" --streams $streams
      expect 0 "$name: entry point and study script define the same settings (checksum)" "$PY" -c '
import json, sys
a, b = (json.load(open(p))["settings_sha256"] for p in sys.argv[1:3])
print(a, b); sys.exit(0 if a == b else 1)' "${LAST}runs/$theirs/run_summary.json" "$MODELS/$name/$run/run_summary.json"
    done
  fi
fi

if is_dry; then echo "(dry run: nothing was run)"; exit 0; fi
echo "=== result: $PASSED passed, $FAILED failed   $(date -u +%FT%TZ)"
echo "Outputs (disposable): $SMOKE"
if (( FAILED == 0 )); then echo "SMOKE TEST PASSED"; exit 0; fi
echo "SMOKE TEST FAILED"
exit 1
