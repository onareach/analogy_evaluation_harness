#!/usr/bin/env python3
"""Exact-match evaluation of a model on SLOG logical forms (dev / test / gen).

    python scripts/eval_slog.py --model ~/aeh/models/B_slog --splits test gen      # condition B
    python scripts/eval_slog.py --model large --splits test --limit 500             # untrained baseline
    python scripts/eval_slog.py --model /tmp/slog_smoke --splits dev --limit 8 --dev-file sample.tsv

For every record the model is given PREFIX + sentence (the prefix is read from
the model folder's aeh_provenance.json so that it is identical to training; for
an untrained model it comes from config.yaml slog.prefix) and decodes greedily.
The prediction counts as correct when it equals the gold logical form after
aeh.slog.normalize_lf (strip; collapse whitespace runs); nothing else is changed.

Outputs under --out (default $AEH_ROOT/results/slog/<model-name>/):
    <split>.predictions.jsonl    one line per record: id, record_type, sentence, gold, prediction, match
    <split>.summary.json         accuracy overall and per record type / generalization case, settings
    <split>.summary.md           the same as a table
Runs are resumable: records already in the predictions file are skipped.

Decoding: greedy (num_beams=1). Records are batched by gold-LF length and each
batch is generated with max_new_tokens = longest gold target in the batch (in
model tokens) + 32. This only bounds the decoding budget: a prediction longer
than its gold + 32 tokens cannot be an exact match anyway, so the cap does not
change any exact-match result; it stops a model that repeats itself from
decoding ~1,000 tokens for every batch (gen golds reach 972 tokens).
Sources are not truncated: gen sentences reach 98 tokens, the default limit is 128.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

CODE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_DIR))

from aeh import RESULTS_DIR                                             # noqa: E402
from aeh.models import load_model, read_config, resolve                 # noqa: E402
from aeh.slog import exact_match, load_split, normalize_lf              # noqa: E402


def prefix_for(model_arg: str, cfg: dict) -> str:
    spec = resolve(model_arg, cfg)
    prov = spec.get("provenance") or {}
    return prov.get("prefix") or cfg["slog"]["prefix"]


@torch.no_grad()
def generate(model, tokenizer, prefix: str, sentences: list[str], max_new_tokens: int,
             max_source_len: int, device) -> list[str]:
    enc = tokenizer([prefix + s for s in sentences], max_length=max_source_len, truncation=True,
                    padding=True, return_tensors="pt").to(device)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, num_beams=1, do_sample=False)
    return tokenizer.batch_decode(out, skip_special_tokens=True)


def summarize(rows: list[dict]) -> dict:
    by = defaultdict(lambda: [0, 0])
    for r in rows:
        by[r["record_type"]][0] += int(r["match"])
        by[r["record_type"]][1] += 1
    total = sum(v[1] for v in by.values())
    correct = sum(v[0] for v in by.values())
    return {"n": total, "correct": correct, "exact_match": round(correct / total, 4) if total else None,
            "by_record_type": {k: {"n": v[1], "correct": v[0], "exact_match": round(v[0] / v[1], 4)}
                               for k, v in sorted(by.items())}}


def to_markdown(split: str, model_name: str, s: dict) -> str:
    lines = [f"# SLOG {split}: exact match for `{model_name}`", "",
             f"Overall: {s['correct']} / {s['n']} = **{s['exact_match']:.3f}**" if s["n"] else "no rows", "",
             "| Record type / generalization case | n | correct | exact match |", "| --- | --- | --- | --- |"]
    for k, v in s["by_record_type"].items():
        lines.append(f"| {k} | {v['n']} | {v['correct']} | {v['exact_match']:.3f} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    cfg = read_config()
    sc = cfg.get("slog", {})
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="short name in config.yaml (large) or a model folder")
    ap.add_argument("--splits", nargs="+", default=["test"], choices=["dev", "test", "gen"])
    ap.add_argument("--limit", type=int, help="first N records of each split")
    ap.add_argument("--per-type-limit", type=int, help="first N records of each record type (gen: per case)")
    ap.add_argument("--dev-file", type=Path, help="override file for the dev split (engineering tests)")
    ap.add_argument("--data-file", type=Path,
                    help="override the data file for every requested split (e.g. COGS gen.tsv); "
                         "skips published row-count checks, same as other path overrides")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-source-len", type=int, default=128,
                    help="gen sentences reach 98 tokens; 128 truncates nothing (training used %s)"
                         % sc.get("max_source_len", 64))
    ap.add_argument("--max-new-tokens", type=int, help="fixed cap (default: longest gold in the batch + 32)")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    model, tokenizer, info = load_model(args.model, args.device, cfg)
    device = next(model.parameters()).device
    prefix = prefix_for(args.model, cfg)
    name = info["model_name"]
    out = (args.out or RESULTS_DIR / "slog" / name).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    print(f"model {name} ({info['model_source']} @ {info['model_revision'][:12]}) on {device}; prefix {prefix!r}")

    for split in args.splits:
        override = args.data_file
        if override is None and split == "dev":
            override = args.dev_file
        records = load_split(split, override)
        if args.per_type_limit:
            seen = defaultdict(int)
            kept = []
            for r in records:
                if seen[r.record_type] < args.per_type_limit:
                    kept.append(r)
                    seen[r.record_type] += 1
            records = kept
        if args.limit:
            records = records[:args.limit]
        gold_lens = {r.id: len(ids) for r, ids in
                     zip(records, tokenizer(text_target=[r.logical_form for r in records])["input_ids"])}
        src_lens = [len(ids) for ids in tokenizer([prefix + r.sentence for r in records])["input_ids"]]
        if max(src_lens) > args.max_source_len:
            print(f"WARNING: {sum(l > args.max_source_len for l in src_lens)} sources exceed "
                  f"--max-source-len {args.max_source_len} and will be truncated")

        pred_path = out / f"{split}.predictions.jsonl"
        done = {}
        if pred_path.is_file():
            for line in pred_path.open(encoding="utf-8"):
                if line.strip():
                    d = json.loads(line)
                    done[d["id"]] = d
        todo = [r for r in records if r.id not in done]
        print(f"{split}: {len(records)} records, {len(done)} already done, "
              f"gold target tokens max {max(gold_lens.values())}, source tokens max {max(src_lens)}")

        # Sort by gold length so that each batch has a tight decoding budget and
        # similar lengths; the output file keeps the original order via ids.
        todo.sort(key=lambda r: (gold_lens[r.id], len(r.sentence)))
        t0 = time.time()
        with pred_path.open("a", encoding="utf-8") as fh:
            for lo in range(0, len(todo), args.batch_size):
                batch = todo[lo:lo + args.batch_size]
                max_new = args.max_new_tokens or (max(gold_lens[r.id] for r in batch) + 32)
                preds = generate(model, tokenizer, prefix, [r.sentence for r in batch], max_new,
                                 args.max_source_len, device)
                for r, p in zip(batch, preds):
                    row = {"id": r.id, "record_type": r.record_type, "sentence": r.sentence,
                           "gold": r.logical_form, "prediction": p, "match": exact_match(p, r.logical_form),
                           "model": name, "prefix": prefix}
                    done[r.id] = row
                    fh.write(json.dumps(row) + "\n")
                fh.flush()
                n = lo + len(batch)
                if (lo // args.batch_size) % 10 == 0 or n == len(todo):
                    acc = sum(d["match"] for d in done.values()) / max(len(done), 1)
                    el = time.time() - t0
                    print(f"  {split}: {n}/{len(todo)} generated | running exact match {acc:.3f} | "
                          f"{el / 60:.1f} min elapsed, ETA {(len(todo) - n) * el / max(n, 1) / 60:.1f} min", flush=True)

        rows = [done[r.id] for r in records]
        summary = summarize(rows)
        summary.update({"split": split, "model": name, "model_source": info["model_source"],
                        "model_revision": info["model_revision"], "prefix": prefix,
                        "decoding": {"greedy": True, "batch_size": args.batch_size,
                                     "max_new_tokens": args.max_new_tokens or "longest gold in batch + 32",
                                     "max_source_len": args.max_source_len},
                        "comparison": "aeh.slog.normalize_lf (strip, collapse whitespace), else literal",
                        "limit": args.limit, "per_type_limit": args.per_type_limit,
                        "gold_target_tokens_max": max(gold_lens.values()),
                        "source_tokens_max": max(src_lens)})
        (out / f"{split}.summary.json").write_text(json.dumps(summary, indent=1))
        (out / f"{split}.summary.md").write_text(to_markdown(split, name, summary))
        print(f"{split}: exact match {summary['exact_match']} on {summary['n']} records -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
