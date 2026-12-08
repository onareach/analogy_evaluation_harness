#!/usr/bin/env python3
"""Compare what two real runs were given, stream by stream, from their updates.jsonl.

    compare_exposure.py <run D>/updates.jsonl <run E1>/updates.jsonl --streams A I

For each named stream the sequence of
    (stream_update, batch_digest, examples, src_tokens, tgt_tokens, lr_applied)
must be identical in both files: the k-th update of the stream had the same
examples in the same order, the same number of tokens and the same learning
rate.  The first difference is printed, then the totals.  Exit code 0 only if
every named stream is identical.

--allow-unequal-length compares the updates both files have (for a run that is
still in progress) and fails only on a difference among those.
Needs nothing but Python.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

FIELDS = ("stream_update", "batch_digest", "examples", "src_tokens", "tgt_tokens", "lr_applied")
EXIT_DIFFERENT = 1


def load(path: Path, stream: str) -> list:
    """The rows of one stream, in file order, reduced to the compared fields."""
    rows = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["stream"] == stream:
                rows.append(tuple(row[f] for f in FIELDS))
    return rows


def totals(rows: list) -> dict:
    return {"updates": len(rows), "examples": sum(r[2] for r in rows),
            "src_tokens": sum(r[3] for r in rows), "tgt_tokens": sum(r[4] for r in rows)}


def compare_stream(x: list, y: list, allow_unequal_length: bool = False) -> tuple:
    """(identical, message)."""
    for k, (a, b) in enumerate(zip(x, y)):
        if a != b:
            fields = [f"{name}: {va!r} vs {vb!r}" for name, va, vb in zip(FIELDS, a, b) if va != vb]
            return False, f"first difference at position {k + 1} of the stream: " + "; ".join(fields)
    if len(x) != len(y):
        message = f"{len(x)} and {len(y)} updates; the first {min(len(x), len(y))} are identical"
        return allow_unequal_length, message
    return True, f"{len(x)} updates identical"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("x", type=Path, help="updates.jsonl of the first run")
    ap.add_argument("y", type=Path, help="updates.jsonl of the second run")
    ap.add_argument("--streams", nargs="+", required=True, choices=["S", "A", "I"])
    ap.add_argument("--allow-unequal-length", action="store_true")
    args = ap.parse_args()
    all_identical = True
    for s in args.streams:
        x, y = load(args.x, s), load(args.y, s)
        if not x or not y:
            print(f"{s}: DIFFERENT: no updates of this stream in {args.x if not x else args.y}")
            all_identical = False
            continue
        identical, message = compare_stream(x, y, args.allow_unequal_length)
        all_identical &= identical
        print(f"{s}: {'identical' if identical else 'DIFFERENT'}: {message}")
        print(f"   totals {args.x}: {totals(x)}")
        print(f"   totals {args.y}: {totals(y)}")
    print("EXPOSURE", "IDENTICAL" if all_identical else "DIFFERENT", f"for streams {' '.join(args.streams)}")
    return 0 if all_identical else EXIT_DIFFERENT


if __name__ == "__main__":
    raise SystemExit(main())
