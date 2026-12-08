#!/usr/bin/env bash
# SLOG_FIM_convergence_v1 — sequential early-stopping trains + full evals.
set -euo pipefail

EXP_ID="SLOG_FIM_convergence_v1"
ROOT="${AEH_ROOT:-$HOME/aeh}"
CODE="${ROOT}/code"
cd "$CODE"
# shellcheck disable=SC1090
source "${ROOT}/env/bin/activate"

SLOG_TRAIN="${ROOT}/data/raw/slog/data/cogs_LF/train.tsv"
SLOG_DEV="${ROOT}/data/raw/slog/data/cogs_LF/dev.tsv"
FIM_TRAIN="${ROOT}/data/fim/v1/fim_v1_train_pilot_exheld.jsonl"
MODELS="${ROOT}/models/${EXP_ID}"
RESULTS="${ROOT}/results/${EXP_ID}"
LOGDIR="${ROOT}/logs/${EXP_ID}"
S3_PREFIX="${AEH_S3_BUCKET:-s3://your-bucket}/experiments/${EXP_ID}"
PROGRESS="${LOGDIR}/progress.jsonl"
ORCH_LOG="${LOGDIR}/orchestrator.log"
STATE="${LOGDIR}/orchestrator_state.json"

EXPECT_TRAIN_SHA="4cd17fc70cad89bd93304bb46bf5feae10c429680783b35c0bf57bd4d4d50c04"
EXPECT_DEV_SHA="177128c3f64be56732a102db119139bbec33a771c485a525ea0f9f4e45926a5c"
EXPECT_FIM_SHA="31cfedacc1dc4acd7d5bfc34c820f7b7e2141a094508b7f4b419afb33937d80b"
MIN_FREE_GB=6

PHYS_BATCH=2
GRAD_ACCUM=8
SEED=42
VAL_EVERY=200
PATIENCE=5
MIN_REL=0.001
MAX_S=5000
VAL_BATCH=4

mkdir -p "$MODELS" "$RESULTS" "$LOGDIR"

ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
log() { echo "[$(ts)] $*" | tee -a "$ORCH_LOG"; }
record() { echo "{\"time\":\"$(ts)\",$*}" >> "$PROGRESS"; }
free_gb() { df -BG --output=avail "$ROOT" | tail -1 | tr -dc '0-9'; }
sha_of() { sha256sum "$1" | awk '{print $1}'; }
count_lines() { wc -l < "$1" | tr -d ' '; }

require() {
  local f="$1" sha="$2" n="$3" label="$4"
  [[ -f "$f" ]] || { log "FATAL missing $label $f"; exit 2; }
  local got_n got_sha
  got_n="$(count_lines "$f")"; got_sha="$(sha_of "$f")"
  log "VERIFY $label n=$got_n sha=$got_sha"
  [[ "$got_n" == "$n" ]] || { log "FATAL $label n"; exit 2; }
  [[ "$got_sha" == "$sha" ]] || { log "FATAL $label sha"; exit 2; }
}

preflight() {
  log "PREFLIGHT start"
  if pgrep -af 'train_with_early_stopping|train_streams|train_slog|eval_slog|aeh.run|run_final_eval' \
      | grep -v run_orchestrator | grep -v grep >/tmp/${EXP_ID}_jobs.txt 2>/dev/null; then
    if [[ -s /tmp/${EXP_ID}_jobs.txt ]]; then
      log "FATAL competing GPU jobs:"; cat /tmp/${EXP_ID}_jobs.txt | tee -a "$ORCH_LOG"; exit 3
    fi
  fi
  require "$SLOG_TRAIN" "$EXPECT_TRAIN_SHA" "32755" "slog_train"
  require "$SLOG_DEV" "$EXPECT_DEV_SHA" "4046" "slog_dev"
  require "$FIM_TRAIN" "$EXPECT_FIM_SHA" "8522" "fim_train"
  local avail; avail="$(free_gb)"
  log "Disk free ${avail}G"
  (( avail >= MIN_FREE_GB )) || { log "FATAL disk"; exit 4; }
  aws sts get-caller-identity >/dev/null
  nvidia-smi >/dev/null
  # split disjointness quick check
  python3 - <<PY
tr=set(tuple(l.rstrip().split("\t")[:2]) for l in open("$SLOG_TRAIN"))
dv=set(tuple(l.rstrip().split("\t")[:2]) for l in open("$SLOG_DEV"))
te=set(tuple(l.rstrip().split("\t")[:2]) for l in open("${ROOT}/data/raw/slog/data/cogs_LF/test.tsv"))
assert not (tr & dv) and not (tr & te) and not (dv & te)
print("split_disjoint_ok", len(tr), len(dv), len(te))
PY
  log "PREFLIGHT ok"
  record "\"event\":\"preflight_ok\",\"free_gb\":${avail}"
  echo "{\"stage\":\"preflight\",\"updated_utc\":\"$(ts)\"}" > "$STATE"
}

train_one() {
  local schedule="$1" run_id="$2"; shift 2
  local out="${MODELS}/${run_id}"
  mkdir -p "${LOGDIR}/${run_id}"
  if [[ -f "${out}/aeh_provenance.json" ]]; then
    local ok
    ok="$(python3 -c "import json;p=json.load(open('${out}/aeh_provenance.json'));print(int(bool(p.get('training_complete'))))")"
    if [[ "$ok" == "1" ]]; then
      log "TRAIN skip complete $run_id"; return 0
    fi
    log "FATAL incomplete training state for $run_id; refusing blind restart"
    exit 5
  fi
  local avail; avail="$(free_gb)"
  (( avail >= MIN_FREE_GB )) || { log "FATAL disk before train"; exit 4; }
  log "TRAIN start $run_id schedule=$schedule"
  record "\"event\":\"train_start\",\"run_id\":\"$run_id\",\"schedule\":\"$schedule\""
  echo "{\"stage\":\"train\",\"run_id\":\"$run_id\",\"updated_utc\":\"$(ts)\"}" > "$STATE"
  local fim_args=()
  if [[ "$schedule" == "interleaved" ]]; then
    fim_args=(--fim "$FIM_TRAIN")
  fi
  python scripts/experiments/${EXP_ID}/train_with_early_stopping.py \
    --schedule "$schedule" \
    --run-id "$run_id" \
    --out "$out" \
    --semantic-train "$SLOG_TRAIN" \
    --semantic-dev "$SLOG_DEV" \
    --seed "$SEED" \
    --batch-size "$PHYS_BATCH" \
    --grad-accum "$GRAD_ACCUM" \
    --val-every "$VAL_EVERY" \
    --patience "$PATIENCE" \
    --min-rel-improve "$MIN_REL" \
    --max-semantic-updates "$MAX_S" \
    --val-batch-size "$VAL_BATCH" \
    --max-hours 36 \
    "${fim_args[@]}" \
    2>&1 | tee -a "${LOGDIR}/${run_id}/train.stdout.log"
  [[ -f "${out}/aeh_provenance.json" ]] || { log "FATAL no provenance"; exit 5; }
  [[ -d "${out}/selected" ]] || { log "FATAL no selected ckpt"; exit 5; }
  record "\"event\":\"train_done\",\"run_id\":\"$run_id\""
  log "TRAIN done $run_id"
}

eval_one() {
  local run_id="$1"
  local model="${MODELS}/${run_id}/selected"
  if [[ -f "${RESULTS}/${run_id}/final_eval_bundle.json" ]]; then
    log "EVAL skip complete $run_id"; return 0
  fi
  [[ -f "${model}/model.safetensors" ]] || { log "FATAL missing selected weights $run_id"; exit 5; }
  log "EVAL start $run_id"
  record "\"event\":\"eval_start\",\"run_id\":\"$run_id\""
  echo "{\"stage\":\"eval\",\"run_id\":\"$run_id\",\"updated_utc\":\"$(ts)\"}" > "$STATE"
  python scripts/experiments/${EXP_ID}/run_final_eval.py \
    --model "$model" \
    --run-id "$run_id" \
    --out-root "$RESULTS" \
    --batch-size 8 \
    2>&1 | tee -a "${LOGDIR}/${run_id}/eval.stdout.log"
  [[ -f "${RESULTS}/${run_id}/final_eval_bundle.json" ]] || { log "FATAL eval incomplete"; exit 5; }
  record "\"event\":\"eval_done\",\"run_id\":\"$run_id\""
  log "EVAL done $run_id"
}

archive_and_prune() {
  local run_id="$1"
  local dir="${MODELS}/${run_id}"
  log "ARCHIVE start $run_id"
  record "\"event\":\"archive_start\",\"run_id\":\"$run_id\""
  echo "{\"stage\":\"archive\",\"run_id\":\"$run_id\",\"updated_utc\":\"$(ts)\"}" > "$STATE"
  aws s3 sync "$dir" "${S3_PREFIX}/models/${run_id}/" --only-show-errors
  aws s3 sync "${RESULTS}/${run_id}" "${S3_PREFIX}/results/${run_id}/" --only-show-errors
  aws s3 sync "${LOGDIR}/${run_id}" "${S3_PREFIX}/logs/${run_id}/" --only-show-errors || true
  # verify selected weights on S3
  aws s3 ls "${S3_PREFIX}/models/${run_id}/selected/model.safetensors" >/dev/null
  local remote local
  remote="$(aws s3api head-object --bucket "$(basename "${AEH_S3_BUCKET:-s3://your-bucket}")" \
    --key "experiments/${EXP_ID}/models/${run_id}/selected/model.safetensors" --query ContentLength --output text)"
  local="$(stat -c%s "${dir}/selected/model.safetensors")"
  [[ "$remote" == "$local" ]] || { log "FATAL size mismatch $remote vs $local"; exit 6; }
  log "ARCHIVE verified; pruning local safetensors under $run_id"
  find "$dir" -type f -name 'model.safetensors' -delete
  record "\"event\":\"archive_done\",\"run_id\":\"$run_id\",\"bytes\":${local}"
  df -h "$ROOT" | tee -a "$ORCH_LOG"
}

# ---- main ----
log "ORCHESTRATOR start ${EXP_ID}"
record "\"event\":\"orchestrator_start\",\"experiment_id\":\"${EXP_ID}\""
preflight

# Benchmark validation loop once before full trains
log "BENCH full-dev validation"
python - <<PY
import time, torch
from pathlib import Path
import sys
sys.path.insert(0, "${CODE}")
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from aeh.models import read_config
from aeh.slog import SlogCollator, load_split
import importlib.util
spec=importlib.util.spec_from_file_location("train_slog","${CODE}/scripts/train_slog.py")
m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
cfg=read_config(); specm=cfg["models"]["large"]
tok=AutoTokenizer.from_pretrained(specm["repo_id"], revision=specm["revision"])
model=AutoModelForSeq2SeqLM.from_pretrained(specm["repo_id"], revision=specm["revision"]).cuda().eval()
coll=SlogCollator(tok, cfg.get("slog",{}).get("prefix","Translate this sentence into a logical form: "), 64, 512)
dev=load_split("dev", Path("${SLOG_DEV}"))
assert len(dev)==4046
t0=time.time(); loss=m.dev_loss(model, coll, dev, 4, torch.device("cuda")); dt=time.time()-t0
peak=torch.cuda.max_memory_allocated()/2**20
open("${LOGDIR}/val_bench.json","w").write(__import__("json").dumps({
  "n":4046,"dev_loss":loss,"seconds":dt,"peak_gpu_mb":peak,"batch_size":4
}, indent=2)+"\n")
print(f"BENCH loss={loss:.6f} seconds={dt:.1f} peak_mb={peak:.0f}")
PY
record "\"event\":\"val_bench_done\""

# Order: no-FIM first, then interleaved
train_one S_only "slog_no_fim_early_stopping"
eval_one "slog_no_fim_early_stopping"
archive_and_prune "slog_no_fim_early_stopping"

train_one interleaved "slog_interleaved_fim_early_stopping"
eval_one "slog_interleaved_fim_early_stopping"
archive_and_prune "slog_interleaved_fim_early_stopping"

aws s3 sync "$LOGDIR" "${S3_PREFIX}/logs/" --only-show-errors || true
echo "{\"stage\":\"complete\",\"updated_utc\":\"$(ts)\"}" > "$STATE"
record "\"event\":\"orchestrator_complete\",\"experiment_id\":\"${EXP_ID}\""
log "ORCHESTRATOR complete EXIT:0"
exit 0
