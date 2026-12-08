"""Summarize the prompt-selection grid written by scripts/select_prompt.sh.

    python scripts/summarize_selection.py --model large
    python scripts/summarize_selection.py --model large --out docs/selection_large.md

For each configuration file in $AEH_ROOT/results/select/ it prints, per kind
(word, story), one row per (template, shots) with the macro-average accuracy
over benchmarks for each scoring method, the micro-average, and the per-
benchmark accuracies, so the choice that goes into config.yaml `eval:` can be
read off and justified.  Macro average (mean of per-benchmark accuracies) is
the selection criterion so that BATS (199 validation items) does not drown SAT
(37).
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aeh import RESULTS_DIR                                   # noqa: E402
from aeh.report import correct_flags, read_jsonl, bootstrap_ci  # noqa: E402

METHODS = ("likelihood", "calibrated", "letter")
NAME_RE = re.compile(r"^(?P<model>.+?)_(?P<kind>word|story)_(?P<template>[a-z]+)_(?P<shots>\d)shot\.jsonl$")


def summarize(path: Path) -> dict:
    rows = read_jsonl(path)
    by_bench = defaultdict(list)
    for r in rows:
        by_bench[r["benchmark"]].append(r)
    out = {"n": len(rows), "benchmarks": sorted(by_bench), "per": {}, "macro": {}, "micro": {}, "ci": {}}
    for m in METHODS:
        flags = correct_flags(rows, m)
        if flags is None:
            continue
        per = {b: sum(correct_flags(g, m)) / len(g) for b, g in by_bench.items()}
        out["per"][m] = per
        out["macro"][m] = sum(per.values()) / len(per)
        out["micro"][m] = sum(flags) / len(flags)
        out["ci"][m] = bootstrap_ci(flags)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="large")
    ap.add_argument("--dir", type=Path, default=RESULTS_DIR / "select")
    ap.add_argument("--out", type=Path, help="also write the Markdown here")
    args = ap.parse_args()

    files = []
    for p in sorted(args.dir.glob(f"{args.model}_*shot.jsonl")):
        m = NAME_RE.match(p.name)
        if m:
            files.append((m.group("kind"), m.group("template"), int(m.group("shots")), p))
    if not files:
        print(f"no selection files for model {args.model!r} in {args.dir}")
        return 1

    lines = [f"# Prompt selection: {args.model}", ""]
    best = {}
    for kind in ("word", "story"):
        rows = [(t, s, p) for k, t, s, p in files if k == kind]
        if not rows:
            continue
        summaries = {(t, s): summarize(p) for t, s, p in rows}
        benches = summaries[next(iter(summaries))]["benchmarks"]
        lines += [f"## {kind} analogies (selection data: {', '.join(benches)}; "
                  f"n = {summaries[next(iter(summaries))]['n']})", ""]
        lines.append("| template | shots | " + " | ".join(f"{m} macro (micro, 95% CI)" for m in METHODS) + " |")
        lines.append("|---|---:|" + "---:|" * len(METHODS))
        for (t, s), sm in sorted(summaries.items(), key=lambda kv: (kv[0][1], kv[0][0])):
            cells = []
            for m in METHODS:
                if m in sm["macro"]:
                    lo, hi = sm["ci"][m]
                    cells.append(f"{sm['macro'][m]:.3f} ({sm['micro'][m]:.3f}, {lo:.2f}-{hi:.2f})")
                    best.setdefault(kind, []).append((sm["macro"][m], t, s, m))
                else:
                    cells.append("-")
            lines.append(f"| {t} | {s} | " + " | ".join(cells) + " |")
        lines.append("")
        lines.append("Per benchmark (macro components):")
        lines.append("")
        lines.append("| template | shots | method | " + " | ".join(benches) + " |")
        lines.append("|---|---:|---|" + "---:|" * len(benches))
        for (t, s), sm in sorted(summaries.items(), key=lambda kv: (kv[0][1], kv[0][0])):
            for m in METHODS:
                if m in sm["per"]:
                    lines.append(f"| {t} | {s} | {m} | " + " | ".join(f"{sm['per'][m][b]:.3f}" for b in benches) + " |")
        lines.append("")
        top = sorted(best[kind], reverse=True)[:5]
        lines.append("Top five by macro accuracy: " + "; ".join(f"{t}/{s}-shot/{m} {a:.3f}" for a, t, s, m in top))
        lines.append("")

    text = "\n".join(lines)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
        print(f"\nwritten to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
