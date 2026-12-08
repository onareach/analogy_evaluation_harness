#!/usr/bin/env bash
# Step 08: build the FLAN instruction mixture (FIM) and the three files the runs used.
# Needed for Conditions C, D and E.
#
#   ./08_fim/build.sh              build, select by length, audit
#   ./08_fim/build.sh select       only select from an fim_v1.jsonl already in $AEH_ROOT/data/fim/v1
#
# CAUTION. The builder streams five public datasets that the study did not pin to a revision;
# it was last run on 2026-11-21. If a publisher has changed a dataset since, the built file
# differs from the study's and the selection stops and says so (08_fim/README.md).
source "$(dirname "${BASH_SOURCE[0]}")/../03_shared_components/common.sh"

mode="${1:-all}"
case "$mode" in all|select) ;; *) echo "usage: $0 [select]" >&2; exit 2 ;; esac

if ! is_dry; then mkdir -p "$FIM_DIR"; fi
if [[ "$mode" == all ]]; then
  run "$PY" scripts/fim/build_fim_v1.py --out "$FIM_DIR" --n 12000
fi
need "./08_fim/build.sh" "$FIM_DIR/fim_v1.jsonl"
run "$PY" 08_fim/filter_by_length.py --fim-dir "$FIM_DIR"
if [[ "$mode" == all ]]; then
  need "./05_analogy_benchmarks/download.sh" "$RAW/relbert"
  run "$PY" scripts/fim/audit_fim_overlap.py --fim "$FIM_DIR/fim_v1.jsonl" --raw-root "$RAW"
fi
