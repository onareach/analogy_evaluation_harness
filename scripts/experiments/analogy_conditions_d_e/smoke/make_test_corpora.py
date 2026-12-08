"""Make two small test corpora from the released analogy corpus, for the smoke tests only.

    python smoke/make_test_corpora.py --train T.jsonl --validation V.jsonl --manifest aeh_eval_items.jsonl --out DIR

DIR/longest/       train.jsonl: for each analogy form (proportional, multi-term, narrative, scientific
                   process), the 16 training examples with the most tokens; validation.jsonl: the 8
                   longest validation examples of each form. Used to measure memory and time on the
                   longest material the model will really be given.
DIR/contaminated/  train.jsonl: the whole training file plus ONE example written from an evaluation
                   question (the first SAT item of the manifest); validation.jsonl: unchanged. Used to
                   show that the overlap check fails on it and that the trainer then refuses to start.

Neither folder is ever a training corpus for a study run: the overlap check refuses the second, and
both live under the disposable smoke-test folder.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path


def read(path: Path) -> list:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def write(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def longest(rows: list, per_form: int) -> list:
    by_form = defaultdict(list)
    for row in rows:
        by_form[row["analogy_form"]].append(row)
    chosen = []
    for form in sorted(by_form):
        ranked = sorted(by_form[form], key=lambda r: (-(r["input_tokens"] + r["output_tokens"]), r["example_id"]))
        chosen.extend(ranked[:per_form])
    return chosen


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--validation", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    train, validation = read(args.train), read(args.validation)

    write(args.out / "longest" / "train.jsonl", longest(train, 16))
    write(args.out / "longest" / "validation.jsonl", longest(validation, 8))
    for name in ("train", "validation"):
        rows = read(args.out / "longest" / f"{name}.jsonl")
        forms = defaultdict(list)
        for r in rows:
            forms[r["analogy_form"]].append((r["input_tokens"], r["output_tokens"]))
        print(f"longest/{name}.jsonl: {len(rows)} examples;",
              {f: {"max input": max(i for i, _ in v), "max output": max(o for _, o in v)} for f, v in sorted(forms.items())})

    item = next(i for i in read(args.manifest) if i["benchmark"] == "sat" and i["kind"] == "word")
    stem, answer = item["stem"], item["options"][item["answer_no"] - 1]
    planted = {"example_id": "contaminated-0001", "partition": "train", "source": "TEST CONTAMINATION", "analogy_form": "proportional",
               "task": "completion", "answer_kind": "unique",
               "input": f"Complete the analogy: {stem[0]} is to {stem[1]} as {answer[0]} is to", "output": answer[1],
               "source_items": [{"role": "planted for a test", "dataset": "AEH evaluation manifest", "original_record_id": item["aeh_item_id"]}]}
    write(args.out / "contaminated" / "train.jsonl", train + [planted])
    write(args.out / "contaminated" / "validation.jsonl", validation)
    print(f"contaminated/train.jsonl: {len(train) + 1} examples, one written from {item['aeh_item_id']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
