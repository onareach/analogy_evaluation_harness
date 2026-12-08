#!/usr/bin/env python3
"""Make the three FIM training files of the study from a built fim_v1.jsonl.

    python 08_fim/filter_by_length.py --fim-dir $AEH_ROOT/data/fim/v1

Reads   <fim-dir>/fim_v1.jsonl                         12,000 examples (scripts/fim/build_fim_v1.py)
        08_fim/ids/fim_v1_train_pilot.tsv              the recorded selection (identifiers and counts)
Writes  <fim-dir>/fim_v1_train_pilot.jsonl             8,722 examples: source <= 512 and target <= 256 tokens
        <fim-dir>/fim_v1_train_pilot_exheld.jsonl      8,522: the same less the 200 held out (what the runs trained on)
        <fim-dir>/pilot_eval/instr_heldout.jsonl       the 200 held out (validation during training)

The rule.  An example is kept if its input has at most 512 tokens and its target at most 256,
counted with the tokenizer of google/flan-t5-large (revision 0613663d...), special tokens
included.  Kept examples are written in order of identifier, each with its two counts added.

Why a recorded list.  The program that applied the rule on 2026-11-21 was not kept.  This script
is written afterwards (2026-12-07).  It does not count tokens: it takes the identifiers and the
counts from the recorded list, which was read off the files the runs trained on.  Run against
the study's own fim_v1.jsonl it gives those three files byte for byte; that was tested.  An
identifier is the first 24 hexadecimal digits of the SHA-256 of the example's content, so the
list holds no text.

If your fim_v1.jsonl differs from the study's (its five source datasets are not pinned to a
revision; see 08_fim/README.md), some listed identifiers will be absent.  The script then stops,
or with --allow-missing writes the examples it finds and says how many are absent.

--recount   count tokens instead of using the recorded counts, apply the rule, and report how
            the result differs from the recorded list.  Needs `transformers`.  This option has
            not been tested: the machine the release was assembled on has no `transformers`.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

LIST = Path(__file__).resolve().parent / "ids" / "fim_v1_train_pilot.tsv"

MAX_SOURCE, MAX_TARGET = 512, 256
EXPECTED = {
    "fim_v1.jsonl": "2d2849bb4bc6776d9ed5153c405165eb698cae654726e4cd614b0644eb158060",
    "fim_v1_train_pilot.jsonl": "e9c327500457bdc057eb247f769bd6996821db3b79fe77bd2ba1a2e2493a1f38",
    "fim_v1_train_pilot_exheld.jsonl": "31cfedacc1dc4acd7d5bfc34c820f7b7e2141a094508b7f4b419afb33937d80b",
    "pilot_eval/instr_heldout.jsonl": "1c44bf779f2374f0633ee71a041522c3c10868147c59288ebc15cca274f53023",
}
TOKENIZER = ("google/flan-t5-large", "0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a")


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fim-dir", type=Path, required=True, help="folder that holds fim_v1.jsonl")
    ap.add_argument("--allow-missing", action="store_true",
                    help="write the listed examples that are present even if some are absent")
    ap.add_argument("--recount", action="store_true", help="count tokens and apply the rule (untested; see above)")
    args = ap.parse_args()

    fim = args.fim_dir / "fim_v1.jsonl"
    same_source = sha256_of(fim) == EXPECTED["fim_v1.jsonl"]
    print(f"fim_v1.jsonl: {'the file of the study' if same_source else 'NOT the file of the study (checksum differs)'}")

    by_id = {}
    for line in fim.read_text(encoding="utf-8").split("\n"):
        if line:
            ex = json.loads(line)
            by_id[ex["id"]] = ex

    with LIST.open(encoding="utf-8", newline="") as fh:
        listed = list(csv.DictReader(fh, delimiter="\t"))
    if any(int(r["source_tokens"]) > MAX_SOURCE or int(r["target_tokens"]) > MAX_TARGET for r in listed):
        raise SystemExit("the recorded list breaks its own rule; it has been altered")

    if args.recount:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
        rows = []
        for ident in sorted(by_id):
            ex = by_id[ident]
            s = len(tok(ex["inputs"], add_special_tokens=True)["input_ids"])
            t = len(tok(ex["targets"], add_special_tokens=True)["input_ids"])
            if s <= MAX_SOURCE and t <= MAX_TARGET:
                rows.append({"id": ident, "source_tokens": s, "target_tokens": t, "held_out": "0"})
        recorded = {r["id"]: r for r in listed}
        kept = {r["id"] for r in rows}
        print(f"recount: kept {len(rows)}; recorded {len(listed)}; "
              f"kept and not recorded {len(kept - set(recorded))}; recorded and not kept {len(set(recorded) - kept)}; "
              f"counts that differ {sum(1 for r in rows if r['id'] in recorded and (str(r['source_tokens']), str(r['target_tokens'])) != (recorded[r['id']]['source_tokens'], recorded[r['id']]['target_tokens']))}")
        for r in rows:
            r["held_out"] = recorded.get(r["id"], {}).get("held_out", "0")
        listed = rows

    missing = [r["id"] for r in listed if r["id"] not in by_id]
    if missing:
        print(f"{len(missing)} of {len(listed)} listed examples are absent from this fim_v1.jsonl")
        if not args.allow_missing:
            print("Stopped. Use --allow-missing to write the ones that are present.")
            return 1

    pilot, exheld, held = [], [], []
    for r in listed:
        ex = by_id.get(r["id"])
        if ex is None:
            continue
        ex = dict(ex, source_tokens=int(r["source_tokens"]), target_tokens=int(r["target_tokens"]))
        line = json.dumps(ex, ensure_ascii=False) + "\n"
        pilot.append(line)
        (held if r["held_out"] == "1" else exheld).append(line)

    (args.fim_dir / "pilot_eval").mkdir(exist_ok=True)
    outputs = {"fim_v1_train_pilot.jsonl": pilot, "fim_v1_train_pilot_exheld.jsonl": exheld,
               "pilot_eval/instr_heldout.jsonl": held}
    all_equal = True
    for name, lines in outputs.items():
        path = args.fim_dir / name
        path.write_text("".join(lines), encoding="utf-8")
        equal = sha256_of(path) == EXPECTED[name]
        all_equal &= equal
        print(f"{'ok      ' if equal else 'DIFFERS '}{name}  {len(lines)} examples  {sha256_of(path)}")
    if all_equal:
        print("All three files equal the files the reported runs used.")
        return 0
    print("The files differ from those the reported runs used. Training on them is a new experiment, "
          "not a reproduction; the trainers' recorded checksums will not match.")
    return 0 if args.allow_missing or args.recount else 1


if __name__ == "__main__":
    sys.exit(main())
