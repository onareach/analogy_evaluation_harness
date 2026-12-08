#!/usr/bin/env bash
# Step 04: fetch FLAN-T5-large at the revision the study used, then verify it.
#
#   ./04_model/download.sh             google/flan-t5-large (3.1 GB)
#   ./04_model/download.sh small       also accepts small or base (for quick engineering tests)
#
# The files go into the Hugging Face cache, $HF_HOME (default $AEH_ROOT/data/hf_cache).
# The revision is read from config.yaml (models:). The study's downloader also rewrites
# config.yaml with the time of the download; here it is given a temporary copy to write to,
# so the tracked config.yaml stays byte-identical to the study's.
source "$(dirname "${BASH_SOURCE[0]}")/../03_shared_components/common.sh"

NAME="${1:-large}"
case "$NAME" in large|base|small) ;; *) echo "usage: download.sh [large|base|small]" >&2; exit 2 ;; esac

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
cp config.yaml "$TMP/config.yaml"
run "$PY" scripts/download_models.py --only "$NAME" --config "$TMP/config.yaml"
run "$PY" 04_model/verify.py "$NAME"
