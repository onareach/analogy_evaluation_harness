#!/usr/bin/env bash
# Step 05, verification: load every analogy item as the harness scores it, write the list of
# them, and compare its checksum with the study's.
#
#   ./05_analogy_benchmarks/verify.sh
#
# The list (9,723 lines; 6,167 of them are the questions of the principal evaluation) holds
# each item's stem, options and answer and the checksum of the file it came from, so an equal
# checksum shows that the benchmarks on this machine are the study's, item for item.
# The analogy-corpus builder (step 09) and the trainer of D and E read the list to keep
# evaluation items out of training. It holds benchmark text: it is written to the ignored
# folder results/ of this repository and is not distributed.
source "$(dirname "${BASH_SOURCE[0]}")/../03_shared_components/common.sh"

need "./05_analogy_benchmarks/download.sh" "$RAW/relbert" "$RAW/analobench" "$RAW/arn" "$RAW/ekar"
if ! is_dry; then mkdir -p "$(dirname "$EVAL_ITEMS")"; fi
run "$PY" scripts/analysis/eval_item_manifest/export_eval_item_manifest.py --out "$EVAL_ITEMS"
if is_dry; then exit 0; fi
got="$(sha256_of "$EVAL_ITEMS")"
if [[ "$got" != "$EVAL_ITEMS_SHA256" ]]; then
  echo "FAILED: the list has sha256 $got; the study's is $EVAL_ITEMS_SHA256" >&2
  echo "A benchmark file on this machine differs from the study's. See 05_analogy_benchmarks/README.md." >&2
  exit 1
fi
echo "ok: $(wc -l < "$EVAL_ITEMS" | tr -d ' ') items, sha256 $got"
echo "    $EVAL_ITEMS"
