#!/usr/bin/env python3
"""Add F1-offline metadata to semantic prediction JSONL without changing scores."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def enrich(path: Path, *, run_id: str, dataset: str, split: str) -> int:
    if not path.is_file():
        return 0
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    out = []
    for r in rows:
        r.setdefault("run_id", run_id)
        r.setdefault("model", run_id)
        r.setdefault("source_dataset", dataset)
        r.setdefault("split", split)
        if "generalization_category" not in r and "record_type" in r:
            r["generalization_category"] = r["record_type"]
        out.append(json.dumps(r, ensure_ascii=False))
    path.write_text("\n".join(out) + ("\n" if out else ""), encoding="utf-8")
    return len(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args()
    root = args.results_dir.expanduser()
    n = {}
    n["test"] = enrich(root / "slog" / "test.predictions.jsonl",
                       run_id=args.run_id, dataset="slog_cogs_LF", split="test")
    n["gen"] = enrich(root / "slog" / "gen.predictions.jsonl",
                      run_id=args.run_id, dataset="slog_gen_cogsLF", split="gen")
    n["cogs_gen"] = enrich(root / "cogs" / "gen.predictions.jsonl",
                           run_id=args.run_id, dataset="cogs_gen", split="gen")
    print(json.dumps(n))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
