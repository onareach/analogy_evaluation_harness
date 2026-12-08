#!/usr/bin/env bash
# Step 07: fetch SLOG at the commit the study used and verify it.
#
#   ./07_slog/download.sh
#
# Written under $AEH_ROOT/data/raw/slog/. The downloader takes five files from
# github.com/bingzhilee/SLOG at commit 1c55df85 and checks the row counts (train 32,755;
# dev 4,046; test 4,046; generalization 17,000) and the SHA-256 of the four data files.
source "$(dirname "${BASH_SOURCE[0]}")/../03_shared_components/common.sh"

download_sources slog
