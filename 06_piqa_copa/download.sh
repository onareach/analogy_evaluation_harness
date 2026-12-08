#!/usr/bin/env bash
# Step 06: fetch the two control sets, PIQA and COPA, and verify them.
#
#   ./06_piqa_copa/download.sh
#
# Written under $AEH_ROOT/data/raw/piqa and .../copa. The downloader checks the row counts
# (PIQA 1,838 questions and 1,838 labels; COPA 100). COPA is pinned to the study's revision.
# PIQA is a plain download from its publisher's storage and has no revision to pin.
source "$(dirname "${BASH_SOURCE[0]}")/../03_shared_components/common.sh"

download_sources piqa,copa
