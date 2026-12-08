# Shared settings and helpers for the entry points of the numbered folders.
# It is sourced by them, not run:   source "<repository>/03_shared_components/common.sh"
#
# Every entry point can be started from any working directory. All of them read:
#
#   AEH_ROOT      working folder for data, models, checkpoints and results (default ~/aeh).
#                 It is not the repository; nothing large is written into the repository.
#   PYTHON        interpreter to use (default: `python` of the active environment, else `python3`)
#   AEH_SCRATCH   where the 3.1 GB checkpoints of C (continuation), D and E go
#                 (default $AEH_ROOT/checkpoints)
#   AEH_CORPUS_DIR  folder holding the analogy corpus, if it was built elsewhere and copied
#                 (default: where 09_analogy_corpus/build.sh writes it)
#   AEH_DRY_RUN   1 = print each command and run nothing (used by tests/test_entry_points.py)
#   AEH_SMOKE     1 = engineering test: tiny budgets, a few items, everything under
#                 $AEH_ROOT/smoke. Never a study run; its numbers mean nothing.
#   AEH_SMOKE_MODEL   model for a smoke test: large (default) or small (quicker)
#   AEH_SMOKE_LIMIT   items of each benchmark in a smoke evaluation (default 4)
#
# The entry points are thin. Each one calls a program of scripts/ or aeh/ with the arguments
# the study recorded; each condition's README names the program and its configuration.
# Bash 3.2 or later.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export AEH_ROOT="${AEH_ROOT:-$HOME/aeh}"

# The environment made by 02_environment/setup.sh, unless another one is already active.
if [[ -z "${VIRTUAL_ENV:-}" && -z "${CONDA_PREFIX:-}" && -f "$AEH_ROOT/env/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$AEH_ROOT/env/bin/activate"
fi
if [[ -n "${PYTHON:-}" ]]; then
  PY="$PYTHON"
elif command -v python >/dev/null 2>&1; then
  PY=python
else
  PY=python3
fi
export HF_HOME="${HF_HOME:-$AEH_ROOT/data/hf_cache}"
export PYTHONUNBUFFERED=1

is_dry()   { [[ "${AEH_DRY_RUN:-0}" == 1 ]]; }
is_smoke() { [[ "${AEH_SMOKE:-0}" == 1 ]]; }

# ---- where things are ---------------------------------------------------------------------
RAW="$AEH_ROOT/data/raw"                                   # steps 05, 06, 07
SLOG_TRAIN="$RAW/slog/data/cogs_LF/train.tsv"
SLOG_DEV="$RAW/slog/data/cogs_LF/dev.tsv"
FIM_DIR="$AEH_ROOT/data/fim/v1"                            # step 08
FIM_TRAIN="$FIM_DIR/fim_v1_train_pilot_exheld.jsonl"
FIM_HELDOUT="$FIM_DIR/pilot_eval/instr_heldout.jsonl"
# The analogy corpus (step 09). Its builder writes inside the repository, in an ignored folder.
CORPUS_DIR="${AEH_CORPUS_DIR:-$REPO/09_analogy_corpus/data/exports/training_corpus/v2}"
# The list of every evaluation item (step 05). The corpus configuration names this path.
EVAL_ITEMS="$REPO/results/analysis/eval_item_manifest/aeh_eval_items.jsonl"
EVAL_ITEMS_SHA256="24c321e08360d0db8d7a05e25d53ca3d5ed01e71f30250a54eeec7e13249a76f"

# The programs, as the study ran them.
V1="$REPO/scripts/experiments/SLOG_FIM_convergence_v1"      # trainer and evaluation driver of B and C
V2="$REPO/scripts/experiments/SLOG_FIM_convergence_v2"      # trainer of C's continuation; checkpoint evaluator
DE="$REPO/scripts/experiments/analogy_conditions_d_e"       # trainer of D and E
SUBSET="$V2/configs/slog_dev_subset_ids.json"
REGISTRY="$REPO/provenance/experiments/registry.json"

if is_smoke; then
  MODELS="$AEH_ROOT/smoke/models"; RESULTS="$AEH_ROOT/smoke/results"; CKPTS="$AEH_ROOT/smoke/checkpoints"
  SMOKE_MODEL="${AEH_SMOKE_MODEL:-large}"; SMOKE_LIMIT="${AEH_SMOKE_LIMIT:-4}"
  echo "SMOKE TEST: tiny budgets, model $SMOKE_MODEL, outputs under $AEH_ROOT/smoke. Not a study run." >&2
else
  MODELS="$AEH_ROOT/models"; RESULTS="$AEH_ROOT/results"; CKPTS="${AEH_SCRATCH:-$AEH_ROOT/checkpoints}"
fi

# Run identifiers. They are the study's own, kept so that records can be compared;
# "e1" in the last one is the study's internal name for Condition E.
RUN_B=slog_no_fim_early_stopping
RUN_C=slog_interleaved_fim_early_stopping
RUN_C_CONT=interleaved_continuation_lr1e-4_seed42
RUN_D=condition_d_lr1e-4_seed42
RUN_E=condition_e1_lr1e-4_seed42
if is_smoke; then
  RUN_B=smoke_b; RUN_C=smoke_c; RUN_C_CONT=smoke_c_continuation; RUN_D=smoke_d; RUN_E=smoke_e
fi

# ---- helpers ------------------------------------------------------------------------------
run() {   # print the command, then run it (not in a dry run)
  local arg
  printf '+'
  for arg in "$@"; do
    if [[ "$arg" =~ ^[A-Za-z0-9_@%+=:,./-]+$ ]]; then printf ' %s' "$arg"; else printf ' %q' "$arg"; fi
  done
  printf '\n'
  if ! is_dry; then "$@"; fi
}

need() {  # need "<step that makes them>" <file or folder>...
  local step="$1" f missing=0
  shift
  for f in "$@"; do
    if [[ ! -e "$f" ]]; then echo "missing: $f" >&2; missing=1; fi
  done
  if (( missing )); then
    if is_dry; then echo "(dry run: continuing; made by: $step)" >&2
    else echo "Made by: $step. Run that first." >&2; exit 2; fi
  fi
}

sha256_of() {  # sha256_of <file>; in a dry run a missing file gives a placeholder
  if [[ ! -f "$1" ]]; then
    if is_dry; then echo "<sha256 of $1>"; return 0; fi
    echo "missing: $1" >&2; return 2
  fi
  "$PY" - "$1" <<'EOF'
import hashlib, sys
h = hashlib.sha256()
with open(sys.argv[1], "rb") as f:
    for block in iter(lambda: f.read(1 << 20), b""):
        h.update(block)
print(h.hexdigest())
EOF
}

# Fetch benchmark or SLOG sources with the study's downloader and verify them.
#   download_sources <comma-separated source names of scripts/download_data.py>
# The downloader pins every Hugging Face source to the revision named in an existing
# $AEH_ROOT/data/raw/MANIFEST.json. On a fresh machine there is none, and it would take the
# newest revision; so the study's manifest (data/MANIFEST.json) is put there first. GitHub
# sources are pinned in the downloader itself. PIQA and ARN are plain downloads with no
# revision; their row counts are checked.
download_sources() {
  if ! is_dry; then
    mkdir -p "$RAW"
    if [[ ! -f "$RAW/MANIFEST.json" ]]; then
      cp "$REPO/data/MANIFEST.json" "$RAW/MANIFEST.json"
      echo "pinned to the study's revisions: data/MANIFEST.json copied to $RAW/MANIFEST.json"
    fi
  fi
  run "$PY" scripts/download_data.py --only "$1"
}

smoke_fim_heldout() {  # the first 8 held-out FIM items, as the study's smoke tests used
  local out="$AEH_ROOT/smoke/data/fim_heldout_8.jsonl"
  if ! is_dry; then mkdir -p "$(dirname "$out")"; head -8 "$FIM_HELDOUT" > "$out"; fi
  echo "$out"
}

# Evaluation of a checkpoint chosen by early stopping (B): the driver that ran on
# 2026-11-22. It runs SLOG test and generalization, the held-out FIM items,
# and the eight analogy benchmarks with the two controls.
#   evaluate_selected <checkpoint folder> <run id> <results folder>
evaluate_selected() {
  local model="$1" run_id="$2" out_root="$3"
  need "the train.sh of this folder" "$model"
  if is_smoke; then
    # The driver has no small-sample option. A smoke test runs its two main commands with --limit.
    run "$PY" -m aeh.run --model "$model" --benchmarks tier1 scan control \
      --out "$out_root/$run_id/analogy/analogy.jsonl" --limit "$SMOKE_LIMIT"
    run "$PY" scripts/eval_slog.py --model "$model" --splits test gen --batch-size 8 \
      --limit "$SMOKE_LIMIT" --out "$out_root/$run_id/slog"
  else
    run "$PY" "$V1/run_final_eval.py" --model "$model" --run-id "$run_id" \
      --out-root "$out_root" --batch-size 8
  fi
}

# Evaluation of the final checkpoint of a run (C, D, E): the evaluator of 2026-12-02,
# first the analogy benchmarks and controls, then SLOG.
#   evaluate_checkpoint <run id> <results folder> <checkpoint arguments...>
# where the checkpoint arguments are  --run-dir <run folder> --which final
evaluate_checkpoint() {
  local run_id="$1" out_root="$2" task
  shift 2
  local extra=()
  if is_smoke; then extra=(--smoke-limit "$SMOKE_LIMIT"); fi
  for task in analogy slog; do
    run "$PY" "$V2/eval_checkpoint.py" --task "$task" "$@" --run-id "$run_id" \
      --results-root "$out_root" ${extra[@]+"${extra[@]}"}
  done
}

cd "$REPO"
