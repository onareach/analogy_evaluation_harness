#!/usr/bin/env bash
# Step 16: regenerate the results of Conditions A to E from the published records and compare
# them with the results as reported. No GPU, no download, no Python package: Python 3.11 or
# later and its standard library. About eight minutes.
#
#   ./16_reproduce_tables/run.sh             regenerate in memory and compare
#   ./16_reproduce_tables/run.sh <folder>    also write the regenerated files to <folder>
#
# 16_reproduce_tables/principal_results.py recomputes every table, interval and test from the
# text-free records in 15_results/records/ with the study's analysis programs
# (scripts/analysis/), and compares the outcome, byte for byte, with 15_results/tables.md,
# 15_results/paired_comparisons.md and the data files of 15_results/principal/.
# Nothing is written into the repository.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-python3}"
cd "$REPO"
export PYTHONDONTWRITEBYTECODE=1

if (( $# > 1 )); then sed -n '2,7p' "${BASH_SOURCE[0]}" >&2; exit 2; fi
if (( $# == 1 )); then
  mkdir -p "$1"
  "$PY" 16_reproduce_tables/principal_results.py --out "$1"
  echo "The regenerated files are in $1"
else
  "$PY" 16_reproduce_tables/principal_results.py
fi
echo "All checks passed."
