#!/usr/bin/env python3
"""Audit FIM v1 for textual overlap with AEH evaluation material.

Checks:
  1. Exact and normalized string overlap of FIM inputs/targets with evaluation
     question stems and options from results/A/large.jsonl (or a supplied JSONL),
     plus PIQA/COPA validation items if the raw files are present.
  2. Task-name blocklist confirmation (no piqa/copa/analogy tasks remaining).

Writes a JSON report next to the FIM dataset.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

NORM = re.compile(r"[^a-z0-9]+")


def norm(text: str) -> str:
    return NORM.sub(" ", (text or "").lower()).strip()


def load_jsonl(path: Path):
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def eval_strings(results_jsonl: Path | None, raw_root: Path | None) -> dict[str, set[str]]:
    """Collect evaluation strings keyed by source label."""
    bags: dict[str, set[str]] = {}

    def add(label: str, text: str):
        n = norm(text)
        if len(n) >= 12:  # ignore tiny fragments
            bags.setdefault(label, set()).add(n)

    if results_jsonl and results_jsonl.is_file():
        for row in load_jsonl(results_jsonl):
            label = f"results:{row.get('benchmark')}"
            # stems and options vary by kind; cover common fields
            for key in ("stem", "a", "b", "c", "d", "question"):
                if key in row and isinstance(row[key], str):
                    add(label, row[key])
            for opt in row.get("options") or []:
                if isinstance(opt, str):
                    add(label, opt)
                elif isinstance(opt, (list, tuple)):
                    add(label, " ".join(map(str, opt)))
            # demos are training-like but still evaluation-time content
            for demo in row.get("demos") or []:
                add(label + ":demo", str(demo))

    # Raw PIQA / COPA if present (validation splits used by AEH).
    if raw_root:
        piqa = raw_root / "piqa"
        for name in ("valid.jsonl", "valid-labels.lst"):
            p = piqa / name
            if p.suffix == ".jsonl" and p.is_file():
                for row in load_jsonl(p):
                    for k in ("goal", "sol1", "sol2"):
                        if k in row:
                            add("raw:piqa", str(row[k]))
        for p in raw_root.glob("**/copa*"):
            if p.suffix in (".jsonl", ".json") and p.is_file():
                try:
                    for row in load_jsonl(p) if p.suffix == ".jsonl" else []:
                        for k, v in row.items():
                            if isinstance(v, str):
                                add("raw:copa", v)
                except Exception:
                    pass
    return bags


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fim", type=Path, required=True, help="fim_v1.jsonl")
    ap.add_argument("--results", type=Path, help="e.g. results/A/large.jsonl")
    ap.add_argument("--raw-root", type=Path, help="e.g. ~/aeh/data/raw")
    ap.add_argument("--out", type=Path, help="report path (default: beside FIM)")
    args = ap.parse_args()

    fim = list(load_jsonl(args.fim))
    bags = eval_strings(args.results, args.raw_root.expanduser() if args.raw_root else None)
    eval_all = set().union(*bags.values()) if bags else set()

    blocked_left = [ex for ex in fim if re.search(r"piqa|copa|analog", ex["task_name"], re.I)]
    hits = []
    for ex in fim:
        for field in ("inputs", "targets"):
            n = norm(ex[field])
            if n in eval_all:
                # find which bag
                src = [lab for lab, s in bags.items() if n in s]
                hits.append({"fim_id": ex["id"], "field": field, "task_name": ex["task_name"],
                             "eval_sources": src, "text_sha256": hashlib.sha256(ex[field].encode()).hexdigest()})

    report = {
        "fim_examples": len(fim),
        "eval_strings": sum(len(v) for v in bags.values()),
        "eval_sources": {k: len(v) for k, v in bags.items()},
        "blocked_task_names_remaining": [ex["task_name"] for ex in blocked_left],
        "exact_normalized_overlaps": len(hits),
        "overlaps": hits[:200],
        "status": "FAIL" if blocked_left or hits else "PASS",
    }
    out = args.out or args.fim.with_name("fim_v1.overlap_audit.json")
    out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("fim_examples", "eval_strings", "exact_normalized_overlaps",
                                              "blocked_task_names_remaining", "status")}, indent=1))
    print("wrote", out)
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
