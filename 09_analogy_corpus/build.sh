#!/usr/bin/env bash
# Step 09: build the analogy training corpus (version v2) from its published sources.
# Needed for Conditions D and E.
#
#   ./09_analogy_corpus/build.sh
#
# Six steps; the script stops at the first failure.
#   1. Fetch the source files and the tokenizer file at pinned revisions; check every checksum.
#   2. Check the list of the evaluation items (step 05 writes it; it is exported if missing).
#   3. Build the base stage (the files named v1; no reported run trained on them).
#   4. Build the final corpus from the recorded judgments. No judge is called.
#   5. Compare the built files with the recorded checksums.
#   6. Run the independent check of overlap with the benchmarks.
#
# Needs Python 3.11 or later with the package `tokenizers` (installed with `transformers`),
# network access for step 1, and the benchmark files of step 05. No GPU.
# The corpus is written to 09_analogy_corpus/data/exports/training_corpus/v2/, which Git ignores.
source "$(dirname "${BASH_SOURCE[0]}")/../03_shared_components/common.sh"

HERE="$REPO/09_analogy_corpus"
MANIFEST="$EVAL_ITEMS"
MANIFEST_SHA="$EVAL_ITEMS_SHA256"
OUT="$HERE/data/exports/training_corpus/v2"
RECORD="$HERE/docs/training_corpus/v2/manifest.json"
EXPECTED="$DE/configs/expected_inputs.json"

if is_dry; then
  echo "+ $PY 09_analogy_corpus/fetch_sources.py"
  echo "+ (cd 09_analogy_corpus && $PY scripts/build_training_corpus.py config/training_corpus_v1.toml)"
  echo "+ (cd 09_analogy_corpus && $PY scripts/build_training_corpus_v2.py config/training_corpus_v2.toml release)"
  echo "+ $PY scripts/experiments/analogy_conditions_d_e/check_corpus_overlap.py --train $OUT/train.jsonl --validation $OUT/validation.jsonl --manifest $MANIFEST --manifest-sha256 $MANIFEST_SHA --out $OUT/overlap_report.json"
  exit 0
fi

sha() { sha256_of "$1"; }
step() { printf '\n== %s\n' "$*"; }

step "1/6 Source files and tokenizer"
"$PY" "$HERE/fetch_sources.py"

step "2/6 List of evaluation items"
if [[ ! -f "$MANIFEST" ]]; then
  echo "not found; exporting it from the downloaded benchmarks"
  need "./05_analogy_benchmarks/download.sh" "$RAW/relbert" "$RAW/analobench" "$RAW/arn" "$RAW/ekar"
  mkdir -p "$(dirname "$MANIFEST")"
  (cd "$REPO" && "$PY" scripts/analysis/eval_item_manifest/export_eval_item_manifest.py --out "$MANIFEST")
fi
got="$(sha "$MANIFEST")"
if [[ "$got" != "$MANIFEST_SHA" ]]; then
  echo "FAILED: $MANIFEST has sha256 $got; the corpus was built against $MANIFEST_SHA." >&2
  echo "The benchmark files differ from those of the study (see 05_analogy_benchmarks/README.md)." >&2
  exit 1
fi
echo "ok  $MANIFEST_SHA"

cd "$HERE"

step "3/6 Base stage"
"$PY" scripts/build_training_corpus.py config/training_corpus_v1.toml

step "4/6 Final corpus, from the recorded judgments"
"$PY" scripts/build_training_corpus_v2.py config/training_corpus_v2.toml release

step "5/6 Recorded checksums"
"$PY" - "$OUT" "$RECORD" "$EXPECTED" <<'PYEOF'
import hashlib, json, sys
from pathlib import Path
out, record, expected = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
recorded = json.loads(record.read_text(encoding="utf-8"))["files"]
pinned = json.loads(expected.read_text(encoding="utf-8"))["files"]
bad = 0
for name, key in (("train.jsonl", "ANALOGY_TRAIN"), ("validation.jsonl", "ANALOGY_VAL")):
    got = sha(out / name)
    ok = got == recorded[name]["sha256"] == pinned[key]["sha256"]
    bad += not ok
    print(("ok      " if ok else "DIFFERS ") + f"{name}  {got}")
same = (out / "manifest.json").read_bytes() == record.read_bytes()
bad += not same
print(("ok      " if same else "DIFFERS ") + f"manifest.json  {sha(out / 'manifest.json')}  (compared byte for byte with the recorded manifest)")
for name, entry in sorted(recorded.items()):
    if name in ("train.jsonl", "validation.jsonl") or not (out / name).exists():
        continue
    ok = sha(out / name) == entry["sha256"]
    bad += not ok
    print(("ok      " if ok else "DIFFERS ") + name)
sys.exit(1 if bad else 0)
PYEOF

step "6/6 Independent overlap check"
cd "$REPO"
"$PY" scripts/experiments/analogy_conditions_d_e/check_corpus_overlap.py \
  --train "$OUT/train.jsonl" --validation "$OUT/validation.jsonl" \
  --manifest "$MANIFEST" --manifest-sha256 "$MANIFEST_SHA" \
  --out "$OUT/overlap_report.json"

printf '\nThe corpus is in %s\n' "$OUT"
