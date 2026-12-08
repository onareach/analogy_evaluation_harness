#!/usr/bin/env bash
# Step 05: fetch the analogy benchmarks from their publishers and verify them.
#
#   ./05_analogy_benchmarks/download.sh
#
# Sources (names of scripts/download_data.py), written under $AEH_ROOT/data/raw/:
#   relbert        SAT, U2, U4, Google, BATS and the SCAN questions
#   analobench     AnaloBench
#   arn            ARN
#   scan_original, scan_mappings   the two files SCAN's categories are read from
#   ekar           E-KAR. Not evaluated in the study; the list of evaluation items (verify.sh)
#                  covers it, so that the analogy corpus can exclude it.
# Every file is checked against the row counts in the downloader, and the Hugging Face
# sources are pinned to the study's revisions (see download_sources in common.sh).
source "$(dirname "${BASH_SOURCE[0]}")/../03_shared_components/common.sh"

download_sources relbert,analobench,arn,scan_original,scan_mappings,ekar
echo "Next: ./05_analogy_benchmarks/verify.sh"
