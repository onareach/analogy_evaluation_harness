"""Write a manifest of the analogy items that AEH evaluates, one JSON line per item.

    AEH_ROOT=<folder holding data/raw> python scripts/analysis/eval_item_manifest/export_eval_item_manifest.py \
        --out results/analysis/eval_item_manifest/aeh_eval_items.jsonl \
        [--check-results <an aeh.run output .jsonl> ...]

Purpose.  The manifest says, for every analogy item the harness can load, which
raw file and which record of that file it comes from, what the harness makes of
that record (stem, options, answer), and what the loader changed on the way.
It is an ordinary file.  Another project (analogy_gold) can match it against
its own copy of the same source records without importing any AEH code, and
AEH needs nothing from that project.

What is exported.  Every analogy benchmark registered in aeh.datasets.BENCHMARKS,
in every split the harness can serve.  PIQA and COPA are not analogy sets and
are left out.  Each line says how the item is used:

    in_principal_evaluation   true for the items scored by
                              `aeh.run --benchmarks tier1 scan control --split test`
                              (the command of the SLOG/FIM convergence evaluations):
                              the test split of sat, u2, u4, google, bats, arn,
                              analobench (subset) and scan, after the dev slices of
                              arn and analobench are held out.
    use                       "principal evaluation" |
                              "prompt selection" (the validation splits of sat, u2,
                              u4, google, bats and the dev slices of arn and
                              analobench; config.yaml, eval:) |
                              "loadable, not in the principal evaluation"

The record position is found here independently of the loaders, by reading the
raw file again, so that a loader which skipped or reordered a record would be
noticed.  The script reads only; it changes nothing and loads no model.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from aeh import RAW_DIR  # noqa: E402
from aeh.datasets import BENCHMARKS, CONTROL, TIER1, _OPTION_LINE, _read_jsonl, load  # noqa: E402

PRINCIPAL = tuple(TIER1) + ("scan",)                    # with --split test
SELECTION_VALID = ("sat", "u2", "u4", "google", "bats")  # validation splits used on 2026-11-12
SELECTION_DEV = ("arn", "analobench")                    # dev slices used on 2026-11-12


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def use_of(name: str, split: str) -> tuple[bool, str]:
    if split == "test" and name in PRINCIPAL:
        return True, "principal evaluation"
    if (split == "valid" and name in SELECTION_VALID) or (split == "dev" and name in SELECTION_DEV):
        return False, "prompt selection"
    return False, "loadable, not in the principal evaluation"


def raw_file(name: str, split: str) -> Path:
    source, files = BENCHMARKS[name]["manifest"]
    return RAW_DIR / source / files[split]


# --------------------------------------------------------------------------- #
# Reading each raw file again: record position, source identifier, raw content #
# --------------------------------------------------------------------------- #

def raw_records(name: str, path: Path) -> list[dict]:
    """The records of a raw file in file order.  Each: {"key": what the item id
    ends with, "record_id": the source's identifier or None, "stem": raw,
    "options": raw list, "answer_no": 1-based position of the answer among the
    raw options}.  Position in the returned list + 1 is the record number."""
    out = []
    if path.suffix in (".jsonl", ".json"):
        for i, row in enumerate(_read_jsonl(path)):
            if name == "ekar":
                labels = row["choices"]["label"]
                out.append({"key": str(i), "record_id": row["id"], "stem": row["question"],
                            "options": list(row["choices"]["text"]),
                            "answer_no": labels.index(row["answerKey"]) + 1})
            else:
                out.append({"key": str(i), "record_id": None, "stem": list(row["stem"]),
                            "options": [list(c) for c in row["choice"]], "answer_no": int(row["answer"]) + 1})
        return out
    with path.open(encoding="utf-8", newline="") as fh:
        if name == "arn":
            reader = csv.reader(fh)
            header = [h.strip() for h in next(reader)]
            for raw in reader:
                row = dict(zip(header, raw))
                out.append({"key": row.get("id", ""), "record_id": row.get("id"), "blank": not any(raw),
                            "stem": row.get("query_narrative"),
                            "options": [row.get("first_choice"), row.get("second_choice")],
                            "answer_no": int(row["correct_answer"]) if any(raw) else None})
        else:                                   # analobench, analobench-full
            for row in csv.DictReader(fh):
                pieces = _OPTION_LINE.split(row["Options"].strip())
                out.append({"key": row["Index"], "record_id": row["Index"], "stem": row["Sentence"],
                            "options_cell": row["Options"], "options": pieces[2::2],
                            "answer_no": pieces[1::2].index(row["Label"].strip()) + 1})
    return out


def transformations(name: str, item, rec: dict) -> list[str]:
    """What the loader changed between the raw record and the Item, found by comparison."""
    notes = []
    if item.kind == "word" and name != "ekar":
        raw_terms = list(rec["stem"]) + [t for o in rec["options"] for t in o]
        got_terms = list(item.stem) + [t for o in item.options for t in o]
        changed = sum(1 for r, g in zip(raw_terms, got_terms) if r != g)
        if changed:
            notes.append(f"surrounding whitespace stripped from {changed} term(s)")
        if len(raw_terms) != len(got_terms):
            notes.append("number of terms differs from the raw record")
    elif name == "ekar":
        notes.append("question and choices split into terms at ':'")
        raw_parts = [p for text in [rec["stem"]] + rec["options"] for p in text.split(":")]
        if any(p != p.strip() for p in raw_parts):
            notes.append("surrounding whitespace stripped from term(s)")
        dropped = len(rec["options"]) - len(item.options)
        if dropped:
            notes.append(f"{dropped} blank choice(s) dropped; answer position re-counted")
    else:
        texts_raw = [rec["stem"]] + list(rec["options"])
        texts_got = [item.stem] + list(item.options)
        changed = sum(1 for r, g in zip(texts_raw, texts_got) if r != g)
        if name.startswith("analobench"):
            notes.append("choices separated out of the one 'Options' cell; the letters 'A.'-'D.' removed")
            if rec["stem"] != item.stem:
                notes.append("surrounding whitespace stripped from the sentence")
        elif changed:
            notes.append(f"surrounding whitespace stripped from {changed} text(s)")
    if len(rec["options"]) == len(item.options) and rec["answer_no"] != item.answer + 1:
        notes.append("ANSWER POSITION DIFFERS FROM THE RAW RECORD")
    return notes


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="manifest to write (JSON Lines)")
    ap.add_argument("--check-results", type=Path, nargs="*", default=[],
                    help="aeh.run output files: their analogy item ids are compared with the principal evaluation")
    args = ap.parse_args()

    lines, problems = [], []
    file_hash: dict[Path, str] = {}
    for name, spec in BENCHMARKS.items():
        if name in CONTROL:
            continue
        for split in spec["splits"]:
            path = raw_file(name, split)
            if path not in file_hash:
                file_hash[path] = sha256_of(path)
            records = raw_records(name, path)
            position = {}
            for n, rec in enumerate(records, start=1):
                if rec["key"] in position:
                    problems.append(f"{path.name}: key {rec['key']!r} occurs at records {position[rec['key']]} and {n}")
                position[rec["key"]] = n
            in_principal, use = use_of(name, split)
            for item in load(name, split):
                key = item.id.rsplit("/", 1)[1]
                n = position.get(key)
                if n is None:
                    problems.append(f"{item.id}: no record with key {key!r} in {path.name}")
                    continue
                rec = records[n - 1]
                lines.append({
                    "aeh_item_id": item.id, "benchmark": item.benchmark, "subset": item.subset,
                    "split": item.split, "kind": item.kind, "category": item.category,
                    "in_principal_evaluation": in_principal, "use": use,
                    "source_file": str(path.relative_to(RAW_DIR)), "source_file_sha256": file_hash[path],
                    "source_record_no": n, "source_record_id": rec["record_id"],
                    "source_option_count": len(rec["options"]), "source_answer_no": rec["answer_no"],
                    "stem": list(item.stem) if isinstance(item.stem, tuple) else item.stem,
                    "options": [list(o) if isinstance(o, tuple) else o for o in item.options],
                    "answer_no": item.answer + 1,
                    "transformations": transformations(name, item, rec),
                })

    ids = [l["aeh_item_id"] for l in lines]
    if len(ids) != len(set(ids)):
        problems.append("item ids are not unique across the manifest")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for l in lines:
            fh.write(json.dumps(l, ensure_ascii=False) + "\n")

    principal = [l for l in lines if l["in_principal_evaluation"]]
    print(f"raw data: {RAW_DIR}")
    print(f"{len(lines)} analogy items written to {args.out}  (sha256 {sha256_of(args.out)})")
    print(f"principal evaluation: {len(principal)} items in {len({l['benchmark'] for l in principal})} benchmarks")
    counts = Counter((l["benchmark"] if l["subset"] in (l["benchmark"], "subset") else f"{l['benchmark']}-{l['subset']}",
                      l["split"], l["use"]) for l in lines)
    for (bench, split, use), c in sorted(counts.items()):
        print(f"  {bench:16} {split:11} {c:>5}  {use}")
    changed = Counter(t for l in lines for t in l["transformations"])
    print("transformations made by the loaders (items affected):")
    for t, c in sorted(changed.items()):
        print(f"  {c:>5}  {t}")

    principal_ids = {l["aeh_item_id"] for l in principal}
    for results in args.check_results:
        seen = Counter()
        with results.expanduser().open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    row = json.loads(line)
                    if row["benchmark"] not in CONTROL:
                        seen[row["id"]] += 1
        missing, extra = principal_ids - set(seen), set(seen) - principal_ids
        repeated = sum(1 for c in seen.values() if c > 1)
        verdict = "identical to the principal evaluation" if not (missing or extra or repeated) else "DIFFERS"
        print(f"{results}: {len(seen)} analogy item ids; {verdict}"
              f" (missing {len(missing)}, extra {len(extra)}, repeated {repeated})")
        if missing or extra or repeated:
            problems.append(f"{results}: item ids differ from the principal evaluation")

    for p in problems:
        print("PROBLEM:", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
