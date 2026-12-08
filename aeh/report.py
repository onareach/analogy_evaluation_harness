"""Accuracy tables, confidence intervals, and paired comparisons from result files.

    python -m aeh.report results/A/large.jsonl                       # one run: accuracy by benchmark and category
    python -m aeh.report results/A/large.jsonl results/B/large.jsonl # two runs: plus paired McNemar tests
    python -m aeh.report results/A/large.jsonl --by category --out docs/results_A.md

Statistics, in plain terms:
  accuracy      fraction of items whose predicted option equals the answer.
  chance        what guessing would score: the mean of 1/n_options over the
                items (benchmarks differ in option counts, so it is not 25%).
  95% CI        bootstrap: resample the items with replacement 2,000 times,
                recompute accuracy, take the 2.5th and 97.5th percentiles.
                Says how much the number could move with a different sample of
                questions of the same kind.
  McNemar       for TWO runs on the SAME items: counts items one run got right
                and the other wrong (b) and the reverse (c), ignores items both
                got right or both wrong, and asks whether b and c differ more
                than chance (exact two-sided binomial test).  This is the right
                test for "did fine-tuning change accuracy" because it uses the
                pairing: the same question under two models.
  copy rate     for runs with demonstrations: how often the CHOSEN option shares
                a content word with a demonstration, versus how often ANY option
                does.  A chosen rate well above the base rate means the model is
                copying demonstration words rather than following the relation.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

from .prompts import content_words

METHODS = ("likelihood", "calibrated", "letter")


# --------------------------------------------------------------------------- #
# Loading                                                                      #
# --------------------------------------------------------------------------- #

def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with Path(path).expanduser().open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def run_label(rows: list[dict]) -> str:
    r = rows[0]["run"]
    shots = f", {r['shots']}-shot" if r.get("shots") else ""
    return f"{r['model_name']} ({r['model_source']} @ {str(r['model_revision'])[:8]}), template {r['template']}{shots}"


# --------------------------------------------------------------------------- #
# Statistics                                                                   #
# --------------------------------------------------------------------------- #

def correct_flags(rows: list[dict], method: str) -> list[int] | None:
    if any(r["pred"].get(method) is None for r in rows):
        return None
    return [int(r["pred"][method] == r["answer"]) for r in rows]


def bootstrap_ci(flags: list[int], n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(flags)
    accs = sorted(sum(rng.choices(flags, k=n)) / n for _ in range(n_boot))
    return accs[int(0.025 * n_boot)], accs[int(0.975 * n_boot) - 1]


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def chance_level(rows: list[dict]) -> float:
    return sum(1 / r["n_options"] for r in rows) / len(rows)


# --------------------------------------------------------------------------- #
# Tables                                                                       #
# --------------------------------------------------------------------------- #

def group_rows(rows: list[dict], by: str) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        key = r["benchmark"] if by == "benchmark" else f"{r['benchmark']} / {r[by]}"
        groups[key].append(r)
    return dict(groups)


def accuracy_table(rows: list[dict], by: str, methods: tuple[str, ...]) -> str:
    groups = group_rows(rows, by)
    present = [m for m in methods if correct_flags(rows, m) is not None or
               any(correct_flags(g, m) is not None for g in groups.values())]
    head = f"| {by} | n | chance | " + " | ".join(f"{m} (95% CI)" for m in present) + " |"
    sep = "|---|---:|---:|" + "---:|" * len(present)
    lines = [head, sep]
    for key in sorted(groups):
        g = groups[key]
        cells = []
        for m in present:
            flags = correct_flags(g, m)
            if flags is None:
                cells.append("-")
            else:
                acc = sum(flags) / len(flags)
                lo, hi = bootstrap_ci(flags)
                cells.append(f"{acc:.3f} ({lo:.3f}-{hi:.3f})")
        lines.append(f"| {key} | {len(g)} | {chance_level(g):.3f} | " + " | ".join(cells) + " |")
    # overall line
    cells = []
    for m in present:
        flags = correct_flags(rows, m)
        if flags is None:
            cells.append("-")
        else:
            lo, hi = bootstrap_ci(flags)
            cells.append(f"{sum(flags) / len(flags):.3f} ({lo:.3f}-{hi:.3f})")
    lines.append(f"| **all** | {len(rows)} | {chance_level(rows):.3f} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def paired_table(a: list[dict], b: list[dict], methods: tuple[str, ...]) -> str:
    ida, idb = {r["id"]: r for r in a}, {r["id"]: r for r in b}
    shared = sorted(set(ida) & set(idb))
    if not shared:
        return "_no shared item ids between the two runs_"
    lines = [f"Paired comparison on {len(shared)} shared items (run 1 vs run 2).", "",
             "| benchmark | method | acc 1 | acc 2 | diff | 1 right, 2 wrong | 1 wrong, 2 right | McNemar p |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    by_bench: dict[str, list[str]] = defaultdict(list)
    for i in shared:
        by_bench[ida[i]["benchmark"]].append(i)
    by_bench["all"] = shared
    for bench, ids in by_bench.items():
        for m in methods:
            pa = [ida[i]["pred"].get(m) for i in ids]
            pb = [idb[i]["pred"].get(m) for i in ids]
            if any(p is None for p in pa + pb):
                continue
            ra = [int(ida[i]["pred"][m] == ida[i]["answer"]) for i in ids]
            rb = [int(idb[i]["pred"][m] == idb[i]["answer"]) for i in ids]
            bcount = sum(1 for x, y in zip(ra, rb) if x and not y)
            ccount = sum(1 for x, y in zip(ra, rb) if y and not x)
            acc_a, acc_b = sum(ra) / len(ra), sum(rb) / len(rb)
            lines.append(f"| {bench} | {m} | {acc_a:.3f} | {acc_b:.3f} | {acc_b - acc_a:+.3f} | "
                         f"{bcount} | {ccount} | {mcnemar_exact(bcount, ccount):.4f} |")
    return "\n".join(lines)


def copy_rate_table(rows: list[dict], methods: tuple[str, ...]) -> str | None:
    """Only for runs with demonstrations; needs the option texts, which the
    result file does not store, so it reloads the items from the benchmark."""
    if not rows[0]["run"].get("shots"):
        return None
    from .datasets import load
    cache: dict[tuple[str, str], dict] = {}
    chosen = {m: [0, 0] for m in methods}
    any_opt = [0, 0]
    for r in rows:
        key = (r["benchmark"] if r["subset"] in (r["benchmark"], "subset") else f"{r['benchmark']}-{r['subset']}", r["split"])
        if key not in cache:
            cache[key] = {it.id: it for it in load(*key)}
        it = cache[key].get(r["id"])
        if it is None:
            continue
        demo_vocab: set[str] = set()
        for stem, ans in r["demos"]:
            for part in (list(stem) if isinstance(stem, list) else [stem]) + (list(ans) if isinstance(ans, list) else [ans]):
                demo_vocab |= content_words(part)
        opt_hits = [bool(content_words(" ".join(o) if isinstance(o, tuple) else o) & demo_vocab) for o in it.options]
        any_opt[0] += sum(opt_hits)
        any_opt[1] += len(opt_hits)
        for m in methods:
            p = r["pred"].get(m)
            if p is not None:
                chosen[m][0] += int(opt_hits[p])
                chosen[m][1] += 1
    base = any_opt[0] / any_opt[1] if any_opt[1] else 0.0
    lines = [f"Copy-rate diagnostic: base rate of options sharing a content word with a demonstration = {base:.3f}", "",
             "| method | chosen options sharing a demo word |", "|---|---:|"]
    for m in methods:
        if chosen[m][1]:
            lines.append(f"| {m} | {chosen[m][0] / chosen[m][1]:.3f} |")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Command line                                                                 #
# --------------------------------------------------------------------------- #

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path, help="one or two result JSONL files")
    ap.add_argument("--by", default="benchmark", choices=["benchmark", "subset", "category", "split"])
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    ap.add_argument("--out", type=Path, help="also write the report as Markdown here")
    args = ap.parse_args()
    if len(args.files) > 2:
        raise SystemExit("give one or two result files")

    methods = tuple(args.methods)
    runs = [read_jsonl(f) for f in args.files]
    parts = []
    for f, rows in zip(args.files, runs):
        parts.append(f"## {f}\n\n{run_label(rows)}, {len(rows)} items\n\n{accuracy_table(rows, args.by, methods)}")
        cr = copy_rate_table(rows, methods)
        if cr:
            parts.append(cr)
    if len(runs) == 2:
        parts.append("## Paired comparison\n\n" + paired_table(runs[0], runs[1], methods))
    report = "\n\n".join(parts) + "\n"
    print(report)
    if args.out:
        args.out.expanduser().parent.mkdir(parents=True, exist_ok=True)
        args.out.expanduser().write_text(report, encoding="utf-8")
        print(f"written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
