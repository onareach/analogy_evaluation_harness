"""Does the trainer's tokenizer count the corpus as the corpus builder did? Will anything be cut short?

    python smoke/check_token_counts.py --code CODE_ROOT --train T.jsonl --validation V.jsonl [--max-input 512 --max-output 128]

Tokenizes the input and output of every example with the tokenizer the trainer loads (config.yaml,
model "large") and compares the lengths with the input_tokens and output_tokens recorded in the
corpus. Exit code 0 only if every count agrees and no example is over a limit.
"""
import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", type=Path, required=True, help="code root holding config.yaml")
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--validation", type=Path, required=True)
    ap.add_argument("--max-input", type=int, default=512)
    ap.add_argument("--max-output", type=int, default=128)
    args = ap.parse_args()

    import yaml
    from transformers import AutoTokenizer
    spec = yaml.safe_load((args.code / "config.yaml").read_text(encoding="utf-8"))["models"]["large"]
    tokenizer = AutoTokenizer.from_pretrained(spec["repo_id"], revision=spec["revision"])

    result = {"tokenizer": spec, "tokenizer_class": type(tokenizer).__name__, "files": {}}
    bad = 0
    for name, path in (("train", args.train), ("validation", args.validation)):
        rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
        n_in = [len(ids) for ids in tokenizer([r["input"] for r in rows], truncation=False)["input_ids"]]
        n_out = [len(ids) for ids in tokenizer(text_target=[r["output"] for r in rows], truncation=False)["input_ids"]]
        differ = sum(1 for r, a, b in zip(rows, n_in, n_out) if a != r["input_tokens"] or b != r["output_tokens"])
        over = sum(1 for a, b in zip(n_in, n_out) if a > args.max_input or b > args.max_output)
        bad += differ + over
        result["files"][name] = {"examples": len(rows), "longest_input": max(n_in), "longest_output": max(n_out),
                                 "total_input_tokens": sum(n_in), "total_output_tokens": sum(n_out),
                                 "counts_differing_from_the_corpus": differ,
                                 f"over_{args.max_input}_input_or_{args.max_output}_output": over}
    result["status"] = "pass" if bad == 0 else "fail"
    print(json.dumps(result, indent=1))
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
