#!/usr/bin/env python3
"""Show, without a GPU or a model, which batches each stream will receive.

Walk mode: given the data arguments of train_interleaved.py plus --pattern and
--cycles, follow the schedule with the SAME generator functions the trainer
uses (streams.make_stream_iterators / draw_update / update_digest and the
frozen scripts/train_streams.py::make_batches) and write, for each stream, the
digest of every one of its updates in order, and its counts.

    verify_stream_order.py --pattern A,A,I --cycles 1250 --analogy-train T.jsonl --fim F.jsonl --out d.json
    verify_stream_order.py --pattern S,S,A,S,S,A,I --cycles 1250 --analogy-train T.jsonl --fim F.jsonl \
        --semantic-train train.tsv --out e1.json

Compare mode: exit code 0 only if the listed streams have identical digest
sequences in both files; the first difference is printed.

    verify_stream_order.py --compare d.json e1.json --streams A I

Walk mode imports scripts/train_streams.py, which needs torch, so it is run on
the training machine.  Compare mode needs nothing but Python.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE_DIR = Path(__file__).resolve().parents[3]
V2_DIR = CODE_DIR / "scripts" / "experiments" / "SLOG_FIM_convergence_v2"
sys.path.insert(0, str(HERE))

import streams  # noqa: E402

EXIT_DIFFERENT = 1


def walk(args) -> int:
    pattern = streams.parse_pattern(args.pattern)
    needed = {"A": ("--analogy-train", args.analogy_train), "S": ("--semantic-train", args.semantic_train),
              "I": ("--fim", args.fim)}
    for s, (flag, value) in needed.items():
        if s in pattern and value is None:
            raise SystemExit(f"{flag} is required because {s} is in the pattern")
    if args.out is None:
        raise SystemExit("--out is required")
    # The frozen loaders and make_batches, imported exactly as the trainer imports them.
    for folder in (CODE_DIR, V2_DIR):
        sys.path.insert(0, str(folder))
    import train_v2 as v2

    records, files = {}, {}
    if "S" in pattern:
        records["S"] = v2.load_semantic_tsv(args.semantic_train.expanduser())
        files["S"] = args.semantic_train.expanduser()
    if "I" in pattern:
        records["I"] = v2.load_fim(args.fim.expanduser())
        files["I"] = args.fim.expanduser()
    if "A" in pattern:
        records["A"] = streams.load_analogy(args.analogy_train.expanduser(), "train")
        files["A"] = args.analogy_train.expanduser()
    iterators = streams.make_stream_iterators(pattern, records, args.batch_size, args.seed, args.seed_a,
                                              v2.make_batches)
    walked = streams.walk_schedule(pattern, args.cycles, iterators, args.grad_accum)
    result = {
        "tool": "verify_stream_order.py", "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "pattern": ",".join(pattern), "cycles": args.cycles, "budget": streams.budget(pattern, args.cycles),
        "batch_size": args.batch_size, "grad_accum": args.grad_accum, "seed": args.seed, "seed_a": args.seed_a,
        "streams": {},
    }
    for s, entry in walked.items():
        result["streams"][s] = {
            "file": str(files[s]), "sha256": streams.file_sha256(files[s]), "records": len(records[s]),
            "updates": entry["updates"], "micro_batches": entry["micro_batches"], "examples": entry["examples"],
            **streams.epochs_completed(entry["micro_batches"], len(records[s]), args.batch_size),
            "sequence_digest": streams.batch_digest(entry["digests"]),
            "digests": entry["digests"],
        }
        print(f"{s}: {entry['updates']} updates, {entry['examples']} examples, "
              f"sequence digest {result['streams'][s]['sequence_digest']}")
    out = args.out.expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(f"written: {out}")
    return 0


def compare_files(path_x: Path, path_y: Path, names: list) -> int:
    x = json.loads(Path(path_x).read_text(encoding="utf-8"))
    y = json.loads(Path(path_y).read_text(encoding="utf-8"))
    identical = True
    for s in names:
        in_x, in_y = x["streams"].get(s), y["streams"].get(s)
        if in_x is None or in_y is None:
            print(f"{s}: DIFFERENT: stream is absent from "
                  f"{path_x if in_x is None else path_y} (patterns {x['pattern']} and {y['pattern']})")
            identical = False
            continue
        dx, dy = in_x["digests"], in_y["digests"]
        first = next((k for k, (a, b) in enumerate(zip(dx, dy)) if a != b), None)
        if first is not None:
            print(f"{s}: DIFFERENT: first difference at update {first + 1} of the stream: "
                  f"{dx[first]} in {path_x}, {dy[first]} in {path_y}")
            identical = False
        elif len(dx) != len(dy):
            print(f"{s}: DIFFERENT: {len(dx)} updates in {path_x}, {len(dy)} in {path_y}; "
                  f"the first {min(len(dx), len(dy))} are identical")
            identical = False
        elif in_x["sha256"] != in_y["sha256"]:
            print(f"{s}: DIFFERENT: the data files differ (sha256 {in_x['sha256']} and {in_y['sha256']})")
            identical = False
        else:
            print(f"{s}: identical: {len(dx)} updates, {in_x['examples']} examples, "
                  f"sequence digest {in_x['sequence_digest']}")
    print("STREAM ORDER", "IDENTICAL" if identical else "DIFFERENT", f"for streams {' '.join(names)}")
    return 0 if identical else EXIT_DIFFERENT


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--compare", nargs=2, type=Path, metavar=("X.json", "Y.json"))
    ap.add_argument("--streams", nargs="+", choices=list(streams.STREAMS), help="streams to compare")
    ap.add_argument("--pattern")
    ap.add_argument("--cycles", type=int)
    ap.add_argument("--analogy-train", type=Path)
    ap.add_argument("--semantic-train", type=Path)
    ap.add_argument("--fim", type=Path)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seed-a", type=int, default=42)
    ap.add_argument("--out", type=Path, help="JSON file to write (walk mode)")
    args = ap.parse_args()
    if args.compare:
        if not args.streams:
            ap.error("--compare needs --streams")
        return compare_files(args.compare[0], args.compare[1], args.streams)
    if not args.pattern or not args.cycles:
        ap.error("give --pattern and --cycles (walk mode) or --compare X.json Y.json --streams ...")
    try:
        return walk(args)
    except ValueError as err:
        raise SystemExit(f"refused: {err}") from None


if __name__ == "__main__":
    raise SystemExit(main())
