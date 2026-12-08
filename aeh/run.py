"""Evaluate one model on one or more benchmarks; write one JSON line per question.

    python -m aeh.run --model small --benchmarks sat u2 --limit 20 --out ~/aeh/results/dev/small_sat_u2.jsonl
    python -m aeh.run --model large --benchmarks tier1 --split test --out ~/aeh/results/A/large.jsonl
    python -m aeh.run --model ~/aeh/models/B_slog --benchmarks tier1 --out ~/aeh/results/B/large.jsonl

Defaults for template, demonstrations, scoring methods, batch size, and seed
come from the `eval:` section of config.yaml and can be overridden on the
command line.  Every output line carries the model's name, source, and
revision, the template, the number of demonstrations, and the seed, so a result
file is self-describing.

Resumable: if --out already exists, items whose ids are present are skipped and
new lines are appended.  A run killed halfway (or a stopped instance) loses
nothing; rerun the same command.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from tqdm import tqdm

from . import RESULTS_DIR, __version__
from .datasets import ANALOGY_KINDS, BENCHMARKS, CONTROL, TIER1, TIER2, load, validate
from .models import load_model, read_config
from .prompts import (STORY_DEMO_POOL, WORD_DEMO_POOL, demos_for_item, draw_demos,
                      get_template)
from .scoring import Scorer

DEFAULT_EVAL = {
    "template": "bare", "shots": 0, "demo_draws": 1,
    "methods": ["likelihood", "calibrated", "letter"],
    "rotations": 0, "batch_size": 16, "seed": 0,
    "max_prompt_tokens": 1024, "max_option_tokens": 256,
}


def expand_benchmarks(names: list[str]) -> list[str]:
    out: list[str] = []
    for n in names:
        if n == "tier1":
            out += TIER1
        elif n == "tier2":
            out += TIER2
        elif n == "control":
            out += CONTROL
        elif n == "all":
            out += list(BENCHMARKS)
        elif n in BENCHMARKS:
            out.append(n)
        else:
            raise SystemExit(f"unknown benchmark {n!r}; choose from {sorted(BENCHMARKS)} or tier1/tier2/control/all")
    return list(dict.fromkeys(out))      # de-duplicate, keep order


def done_ids(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    ids = set()
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                ids.add(json.loads(line)["id"])
    return ids


def main() -> int:
    cfg = read_config()
    ev = {**DEFAULT_EVAL, **cfg.get("eval", {})}

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="short name in config.yaml (small|base|large) or a folder")
    ap.add_argument("--benchmarks", nargs="+", required=True, help="names, or tier1 / tier2 / control / all")
    ap.add_argument("--split", default="test", help="test (default) or valid / validation where available")
    ap.add_argument("--out", type=Path, required=True, help="JSONL output path (appended to if it exists)")
    ap.add_argument("--limit", type=int, help="first N items of each benchmark (smoke tests)")
    ap.add_argument("--ids", type=Path, help="file with one item id per line: score only these (pilots)")
    ap.add_argument("--template", default=ev["template"],
                    help="template family: one name for every kind, or per kind as word=assertion,story=explicit")
    ap.add_argument("--shots", type=int, default=ev["shots"], help="demonstrations per prompt")
    ap.add_argument("--demo-draws", type=int, default=ev["demo_draws"], help="independent demonstration draws averaged (if shots>0)")
    ap.add_argument("--methods", nargs="+", default=ev["methods"], choices=["likelihood", "calibrated", "letter"])
    ap.add_argument("--rotations", type=int, default=ev["rotations"], help="letter-method orderings (0 = all)")
    ap.add_argument("--batch-size", type=int, default=ev["batch_size"])
    ap.add_argument("--seed", type=int, default=ev["seed"])
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    names = expand_benchmarks(args.benchmarks)
    args.out = args.out.expanduser()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    already = done_ids(args.out)
    only_ids = None
    if args.ids:
        only_ids = {l.strip() for l in args.ids.expanduser().read_text(encoding="utf-8").splitlines() if l.strip()}

    model, tok, info = load_model(args.model, args.device)
    print(f"model {info['model_name']} ({info['model_source']} @ {str(info['model_revision'])[:12]}), "
          f"{info['parameters'] / 1e6:.0f}M params, {info['device']}, loaded in {info['load_seconds']}s")
    scorer = Scorer(model, tok, torch.device(info["device"]), args.batch_size,
                    ev["max_prompt_tokens"], ev["max_option_tokens"])
    methods = set(args.methods)
    if "likelihood" not in methods:
        methods.add("likelihood")        # always computed; the others build on it

    run_meta = {
        **info, "aeh_version": __version__, "template": args.template, "shots": args.shots,
        "demo_draws": args.demo_draws if args.shots else 1, "methods": sorted(methods),
        "rotations": args.rotations, "seed": args.seed, "split": args.split,
    }

    total_written = 0
    with args.out.open("a", encoding="utf-8") as out:
        for name in names:
            splits = BENCHMARKS[name]["splits"]
            split = args.split
            if split not in splits:
                if len(splits) == 1:          # piqa/copa: only the labelled validation split exists
                    split = splits[0]
                    print(f"{name}: no split {args.split!r}; using {split!r}")
                else:
                    print(f"skip {name}: no split {args.split!r}")
                    continue
            items = load(name, split, args.limit)
            validate(items)
            if only_ids is not None:
                items = [it for it in items if it.id in only_ids]
            todo = [it for it in items if it.id not in already]
            if not todo:
                print(f"{name}: all {len(items)} items already in {args.out.name}")
                continue
            kind = items[0].kind
            # Methods a benchmark cannot support (SCAN: letter) are dropped for
            # that benchmark only; the other benchmarks of the run are unaffected.
            unsupported = set(BENCHMARKS[name].get("unsupported_methods", ())) & methods
            bench_methods = methods - unsupported
            if unsupported:
                print(f"{name}: method(s) {sorted(unsupported)} unsupported for this benchmark; "
                      f"scoring with {sorted(bench_methods)}")
            shots = args.shots if kind in ANALOGY_KINDS else 0      # control sets: fixed frame, no demos
            if args.shots and not shots:
                print(f"{name}: control set, demonstrations not used")

            pool: list = []
            if shots:
                pool = WORD_DEMO_POOL if kind == "word" else STORY_DEMO_POOL
                short = [it.id for it in todo if len(demos_for_item(pool, it)) < shots]
                if short:
                    # Not fatal: those items get as many overlap-free demonstrations as
                    # exist (possibly none); shots_used is recorded on every line.
                    print(f"{name}: {len(short)} item(s) have fewer than {shots} overlap-free "
                          f"demonstrations (first: {short[0]}); they get fewer shots")

            t0, correct = time.time(), {m: 0 for m in bench_methods}
            excluded_total = 0
            for it in tqdm(todo, desc=f"{name}/{split}", unit="q", disable=not sys.stderr.isatty()):
                template = get_template(it.kind, args.template)   # per item: copa mixes cause/effect
                k = 0
                if shots:
                    item_pool = demos_for_item(pool, it)          # per-item vocabulary-overlap control
                    excluded_total += len(pool) - len(item_pool)
                    k = min(shots, len(item_pool))
                    draws = [draw_demos(item_pool, k, it.id, args.seed, d) for d in range(args.demo_draws)]
                else:
                    draws = [[]]
                sc = scorer.score_item(it, template, draws, bench_methods, args.rotations)
                for m, p in sc.pred.items():
                    correct[m] += int(p == it.answer)
                line = {
                    "id": it.id, "benchmark": it.benchmark, "subset": it.subset, "split": it.split,
                    "category": it.category, "kind": it.kind, "n_options": it.n_options,
                    "answer": it.answer, "pred": sc.pred,
                    "scores": {"likelihood": sc.likelihood, "calibrated": sc.calibrated, "letter": sc.letter},
                    "option_tokens": sc.option_tokens,
                    "shots_used": k,
                    "demos": [[list(s) if isinstance(s, tuple) else s, list(a) if isinstance(a, tuple) else a]
                              for s, a in draws[0]] if k else [],
                    "run": run_meta, "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                }
                out.write(json.dumps(line, ensure_ascii=False) + "\n")
                total_written += 1
            out.flush()
            n = len(todo)
            acc = "  ".join(f"{m} {correct[m] / n:.3f}" for m in sorted(correct) if m in sc.pred)
            excl = f" | demos excluded for overlap: {excluded_total / n:.2f} per item" if shots else ""
            cands = sum(it.n_options for it in todo)
            print(f"{name}: {n} items ({cands} candidates) in {time.time() - t0:.0f}s | accuracy {acc}{excl}")

    if torch.cuda.is_available():
        print(f"peak GPU memory allocated {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB, "
              f"reserved {torch.cuda.max_memory_reserved() / 2**20:.0f} MiB")
    print(f"wrote {total_written} lines to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
