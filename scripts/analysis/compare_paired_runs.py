#!/usr/bin/env python3
"""Paired comparison of two runs of one experiment on shared evaluation items (offline, CPU only).

Compares run A with run B on
  1. semantic parsing  - per-example rows written by scripts/analysis/evaluate_lf_relations.py
                         (official exact match, structural equivalence, relational F1);
  2. analogy benchmarks - aeh.run result files (every benchmark, every scoring rule);
  3. instruction retention - held-out instruction predictions (exact match).

Nothing is rescored: correctness flags and F1 values are read from the existing
files.  No model is loaded and nothing is contacted.  An existing result folder
is never overwritten.

Statistics (all paired, on items present in both runs):
  * binary outcomes: accuracy difference B - A, 95% paired-bootstrap interval,
    discordant counts and the exact two-sided McNemar p-value;
  * F1: difference of macro F1 (mean per-example F1) with a sign-flip
    permutation p-value, and difference of micro F1; both with 95%
    paired-bootstrap intervals;
  * Holm correction inside each declared family of tests.

What the tests do and do not show: they treat the evaluation items as the
sample.  Each condition is ONE training run, so a small p-value says the two
checkpoints differ on this benchmark beyond item-sampling noise; it does not
separate the training condition from run-to-run (seed) variation.

    python3 scripts/analysis/compare_paired_runs.py \\
        --experiment slog_fim_convergence_v1 \\
        --run-a slog_no_fim_early_stopping --run-b slog_interleaved_fim_early_stopping \\
        --lf-analysis-run 2026-11-24_convergence_v1 --analysis-run-id 2026-11-24_convergence_v1

Output: results/analysis/paired_run_comparison/<analysis_run_id>/
    config.json  summary.json  report.md  tables/*.csv  checksums.sha256
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import platform
import random
import shutil
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from itertools import compress
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REGISTRY = ROOT / "docs" / "experiments" / "registry.json"
DEFAULT_OUT_ROOT = ROOT / "results" / "analysis" / "paired_run_comparison"
LF_ROOT = ROOT / "results" / "analysis" / "lf_relational_metrics"
CODE_FILES = ["scripts/analysis/compare_paired_runs.py"]

# Headline scoring rule per item kind (config.yaml eval.primary_method), as in scripts/compare_conditions.py.
PRIMARY = {"word": "likelihood", "story": "calibrated"}
METHODS = ("likelihood", "calibrated", "letter")
CONTROL = ("piqa", "copa")
BENCH_ORDER = ["sat", "u2", "u4", "google", "bats", "scan", "arn", "analobench", "piqa", "copa"]
SEMANTIC_ROLES = ["slog_test", "slog_gen", "cogs_gen", "semantic_ordinary", "semantic_gen"]
ALPHA = 0.05


# --------------------------------------------------------------------------- #
# Statistics                                                                    #
# --------------------------------------------------------------------------- #

def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts (same formula as aeh.report)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def holm(pvalues: list) -> list:
    """Holm step-down adjusted p-values, returned in the input order."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvalues[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def percentile_interval(values: list) -> tuple:
    values = sorted(values)
    n = len(values)
    return values[int(0.025 * n)], values[int(0.975 * n) - 1]


def resample_indices(n: int, n_boot: int, seed: int):
    rng = random.Random(seed)
    population = range(n)
    for _ in range(n_boot):
        yield rng.choices(population, k=n)


def paired_binary(a: list, b: list, n_boot: int, seed: int) -> dict:
    """a, b: 0/1 flags of the same items in the same order."""
    n = len(a)
    diff = [y - x for x, y in zip(a, b)]
    boots = [sum(map(diff.__getitem__, idx)) / n for idx in resample_indices(n, n_boot, seed)]
    lo, hi = percentile_interval(boots)
    only_a = sum(1 for x, y in zip(a, b) if x and not y)
    only_b = sum(1 for x, y in zip(a, b) if y and not x)
    return {"n": n, "a_correct": sum(a), "b_correct": sum(b), "a": sum(a) / n, "b": sum(b) / n,
            "diff": (sum(b) - sum(a)) / n, "ci95": [lo, hi], "only_a": only_a, "only_b": only_b,
            "both": sum(1 for x, y in zip(a, b) if x and y), "p": mcnemar_exact(only_a, only_b)}


def sign_flip_p(diffs: list, n_perm: int, seed: int) -> float:
    """Two-sided paired permutation test of mean(diffs) = 0 by random sign flips.
    Zero differences are unaffected by a flip and are left out of the resampling."""
    nz = [d for d in diffs if d != 0.0]
    if not nz:
        return 1.0
    observed = abs(sum(nz))
    total = sum(nz)
    rng = random.Random(seed)
    m = len(nz)
    table = bytes.maketrans(b"01", b"\x00\x01")
    hits = 0
    for _ in range(n_perm):
        mask = format(rng.getrandbits(m), f"0{m}b").encode().translate(table)
        flipped = sum(compress(nz, mask))                 # sum of the values whose sign is flipped
        if abs(total - 2.0 * flipped) >= observed - 1e-12:
            hits += 1
    return (hits + 1) / (n_perm + 1)


def f1_of(matched: float, pred: float, gold: float) -> float:
    if pred == 0 and gold == 0:
        return 1.0
    return 2.0 * matched / (pred + gold) if (pred + gold) else 0.0


def paired_f1(rows_a: list, rows_b: list, key_f1: str, key_matched: str, n_boot: int, n_perm: int, seed: int) -> dict:
    """Macro F1 (mean per-example F1) and micro F1 (pooled atoms) of two runs on the same examples."""
    n = len(rows_a)
    fa, fb = [r[key_f1] for r in rows_a], [r[key_f1] for r in rows_b]
    d = [y - x for x, y in zip(fa, fb)]
    ma, mb = [r[key_matched] for r in rows_a], [r[key_matched] for r in rows_b]
    pa, pb = [r["n_pred"] for r in rows_a], [r["n_pred"] for r in rows_b]
    g = [r["n_gold"] for r in rows_a]
    macro_boot, micro_boot = [], []
    for idx in resample_indices(n, n_boot, seed):
        macro_boot.append(sum(map(d.__getitem__, idx)) / n)
        gs = sum(map(g.__getitem__, idx))
        micro_boot.append(f1_of(sum(map(mb.__getitem__, idx)), sum(map(pb.__getitem__, idx)), gs)
                          - f1_of(sum(map(ma.__getitem__, idx)), sum(map(pa.__getitem__, idx)), gs))
    micro_a, micro_b = f1_of(sum(ma), sum(pa), sum(g)), f1_of(sum(mb), sum(pb), sum(g))
    return {"n": n,
            "macro": {"a": sum(fa) / n, "b": sum(fb) / n, "diff": sum(d) / n,
                      "ci95": list(percentile_interval(macro_boot)),
                      "p_sign_flip": sign_flip_p(d, n_perm, seed) if n_perm else None,
                      "examples_with_different_f1": sum(1 for x in d if x != 0.0)},
            "micro": {"a": micro_a, "b": micro_b, "diff": micro_b - micro_a,
                      "ci95": list(percentile_interval(micro_boot))}}


def verdict(p_adjusted, ci) -> str:
    """Label for a difference: 'supported' needs the family-adjusted p below ALPHA."""
    if p_adjusted is not None:
        return "supported" if p_adjusted < ALPHA else "not supported"
    return "interval excludes 0" if (ci[0] > 0 or ci[1] < 0) else "interval includes 0"


# --------------------------------------------------------------------------- #
# Inputs                                                                        #
# --------------------------------------------------------------------------- #

def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def read_jsonl(path: Path) -> list:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def registry_artifact(reg: dict, experiment: str, run: str, role: str):
    for exp in reg["experiments"]:
        if exp["id"] != experiment:
            continue
        for art in exp.get("artifacts", []):
            if (art.get("run_id") == run and art.get("role") == role and art.get("type") == "predictions"
                    and art.get("location") == "mac" and art.get("authoritative") is True):
                return art
    return None


def shared_in_order(rows_a: list, rows_b: list, what: str) -> tuple:
    """Rows of both runs restricted to shared ids, in the order of run A."""
    ia, ib = {r["id"]: r for r in rows_a}, {r["id"]: r for r in rows_b}
    if len(ia) != len(rows_a) or len(ib) != len(rows_b):
        raise SystemExit(f"{what}: duplicate ids")
    ids = [r["id"] for r in rows_a if r["id"] in ib]
    return [ia[i] for i in ids], [ib[i] for i in ids], {"shared": len(ids), "only_in_a": len(ia) - len(ids),
                                                        "only_in_b": len(ib) - len(ids)}


# --------------------------------------------------------------------------- #
# Sections                                                                      #
# --------------------------------------------------------------------------- #

def semantic_section(lf_run: Path, experiment: str, run_a: str, run_b: str, args) -> tuple:
    cfg = json.loads((lf_run / "config.json").read_text())
    by_label = {i["label"]: i for i in cfg["inputs"]}
    inputs, splits = [], {}
    for role in SEMANTIC_ROLES:
        la, lb = f"{experiment}/{run_a}/{role}", f"{experiment}/{run_b}/{role}"
        if la not in by_label or lb not in by_label:
            continue
        files = [lf_run / "per_example" / (lab.replace("/", "__") + ".jsonl.gz") for lab in (la, lb)]
        rows_a, rows_b, counts = shared_in_order(read_jsonl(files[0]), read_jsonl(files[1]), role)
        for run, f, lab in ((run_a, files[0], la), (run_b, files[1], lb)):
            inputs.append({"section": "semantic_parsing", "role": role, "run_id": run, "path": rel(f),
                           "sha256": sha256_of(f), "prediction_file": by_label[lab]["path"],
                           "prediction_sha256": by_label[lab]["sha256"]})
        if any(not r["scorable"] for r in rows_a + rows_b):
            raise SystemExit(f"{role}: unscorable examples present; handle them explicitly before comparing")
        if any(x["n_gold"] != y["n_gold"] or x["record_type"] != y["record_type"] for x, y in zip(rows_a, rows_b)):
            raise SystemExit(f"{role}: the two runs disagree on gold size or record type of a shared id")

        def block(ra, rb, with_perm):
            em = paired_binary([int(r["official_exact_match"]) for r in ra], [int(r["official_exact_match"]) for r in rb],
                               args.n_boot, args.seed)
            eq = paired_binary([int(r["structurally_equivalent"] is True) for r in ra],
                               [int(r["structurally_equivalent"] is True) for r in rb], args.n_boot, args.seed)
            inv = paired_f1(ra, rb, "f1", "matched", args.n_boot, args.n_perm if with_perm else 0, args.seed)
            sens = paired_f1(ra, rb, "index_sensitive_f1", "index_sensitive_matched", args.n_boot,
                             args.n_perm if with_perm else 0, args.seed)
            mal = paired_binary([int(r["pred_status"] == "malformed") for r in ra],
                                [int(r["pred_status"] == "malformed") for r in rb], args.n_boot, args.seed)
            return {"n": len(ra), "exact_match": em, "structural_equivalence": eq,
                    "index_invariant_f1": inv, "index_sensitive_f1": sens, "malformed_prediction_rate": mal}

        overall = block(rows_a, rows_b, True)
        cats = defaultdict(lambda: ([], []))
        for x, y in zip(rows_a, rows_b):
            cats[x["record_type"]][0].append(x)
            cats[x["record_type"]][1].append(y)
        per_cat = {c: block(ra, rb, False) for c, (ra, rb) in sorted(cats.items())}
        for metric in ("exact_match", "structural_equivalence"):
            names = list(per_cat)
            for name, adj in zip(names, holm([per_cat[c][metric]["p"] for c in names])):
                per_cat[name][metric]["p_holm"] = adj
        splits[role] = {"ids": counts, "overall": overall, "by_record_type": per_cat}
    # families across splits
    names = list(splits)
    for metric in ("exact_match", "structural_equivalence"):
        for name, adj in zip(names, holm([splits[s]["overall"][metric]["p"] for s in names])):
            splits[name]["overall"][metric]["p_holm"] = adj
    for metric in ("index_invariant_f1", "index_sensitive_f1"):
        for name, adj in zip(names, holm([splits[s]["overall"][metric]["macro"]["p_sign_flip"] for s in names])):
            splits[name]["overall"][metric]["macro"]["p_holm"] = adj
    return splits, inputs


def flags_for(rows: list, method: str):
    if any(r["pred"].get(method) is None for r in rows):
        return None
    return [int(r["pred"][method] == r["answer"]) for r in rows]


def analogy_section(path_a: Path, path_b: Path, refs: list, args) -> dict:
    rows_a, rows_b, counts = shared_in_order(read_jsonl(path_a), read_jsonl(path_b), "analogy")
    for x, y in zip(rows_a, rows_b):
        if x["answer"] != y["answer"] or x["n_options"] != y["n_options"] or x["benchmark"] != y["benchmark"]:
            raise SystemExit(f"analogy: item {x['id']} differs between the runs (answer, options or benchmark)")
    ra, rb = rows_a[0]["run"], rows_b[0]["run"]
    keys = ("template", "shots", "demo_draws", "seed", "rotations", "methods", "split", "aeh_version")
    settings = {k: [ra.get(k), rb.get(k)] for k in keys}
    ref_rows = {}
    for label, p in refs:
        for r in read_jsonl(p):
            ref_rows[r["id"]] = (label, r)
    by_bench = defaultdict(lambda: ([], []))
    for x, y in zip(rows_a, rows_b):
        by_bench[x["benchmark"]][0].append(x)
        by_bench[x["benchmark"]][1].append(y)
    benches = [b for b in BENCH_ORDER if b in by_bench] + sorted(set(by_bench) - set(BENCH_ORDER))

    def reference(rows: list, method: str):
        got = [ref_rows.get(r["id"]) for r in rows]
        if any(g is None for g in got):
            return None
        same = all(g[1]["answer"] == r["answer"] and g[1].get("demos") == r.get("demos") for g, r in zip(got, rows))
        fl = flags_for([g[1] for g in got], method)
        if fl is None:
            return None
        return {"source": got[0][0], "accuracy": sum(fl) / len(fl), "correct": sum(fl), "n": len(fl),
                "same_answers_and_demonstrations": same}

    cells, headline = [], []
    pooled_a, pooled_b = [], []
    for bench in benches:
        xa, xb = by_bench[bench]
        kind = xa[0]["kind"]
        chance = sum(1 / r["n_options"] for r in xa) / len(xa)
        for m in METHODS:
            fa, fb = flags_for(xa, m), flags_for(xb, m)
            if fa is None or fb is None:
                continue
            cell = {"benchmark": bench, "kind": kind, "method": m, "chance": chance,
                    "is_headline_rule": PRIMARY.get(kind) == m, "is_control": bench in CONTROL,
                    **paired_binary(fa, fb, args.n_boot, args.seed), "reference": reference(xa, m)}
            cells.append(cell)
            if cell["is_headline_rule"] and not cell["is_control"]:
                headline.append(cell)
                pooled_a += fa
                pooled_b += fb
    for cell, adj in zip(headline, holm([c["p"] for c in headline])):
        cell["p_holm_headline_family"] = adj
    for cell, adj in zip(cells, holm([c["p"] for c in cells])):
        cell["p_holm_all_cells"] = adj
    pooled = paired_binary(pooled_a, pooled_b, args.n_boot, args.seed)
    k = len(headline)
    macro = {"benchmarks": k, "a": sum(c["a"] for c in headline) / k, "b": sum(c["b"] for c in headline) / k}
    macro["diff"] = macro["b"] - macro["a"]
    # gold-option margin under the likelihood rule (descriptive)
    margins = []
    for bench in benches:
        xa, xb = by_bench[bench]
        ga = gb = wa = wb = 0.0
        n = 0
        for x, y in zip(xa, xb):
            sa, sb = x["scores"].get("likelihood"), y["scores"].get("likelihood")
            if not sa or not sb:
                continue
            ans = x["answer"]
            ga += sa[ans]
            gb += sb[ans]
            wa += max(s for j, s in enumerate(sa) if j != ans)
            wb += max(s for j, s in enumerate(sb) if j != ans)
            n += 1
        if n:
            margins.append({"benchmark": bench, "n": n, "a_gold": ga / n, "b_gold": gb / n,
                            "a_margin": (ga - wa) / n, "b_margin": (gb - wb) / n})
    # each run against the reference run (headline rule; one Holm family per run)
    versus_reference = {}
    if ref_rows:
        for side, by_side in (("a", 0), ("b", 1)):
            rows_out, pool_ref, pool_run = [], [], []
            for bench in benches:
                xs = by_bench[bench][by_side]
                m = PRIMARY.get(xs[0]["kind"])
                got = [ref_rows.get(r["id"]) for r in xs]
                if bench in CONTROL or m is None or any(g is None for g in got):
                    continue
                f_ref, f_run = flags_for([g[1] for g in got], m), flags_for(xs, m)
                if f_ref is None or f_run is None:
                    continue
                same = all(g[1]["answer"] == r["answer"] and g[1].get("demos") == r.get("demos") for g, r in zip(got, xs))
                rows_out.append({"benchmark": bench, "method": m, "reference": got[0][0],
                                 "same_answers_and_demonstrations": same,
                                 **paired_binary(f_ref, f_run, args.n_boot, args.seed)})
                pool_ref += f_ref
                pool_run += f_run
            for row, adj in zip(rows_out, holm([r["p"] for r in rows_out])):
                row["p_holm"] = adj
            if rows_out:
                versus_reference[side] = {"benchmarks": rows_out,
                                          "pooled": paired_binary(pool_ref, pool_run, args.n_boot, args.seed)}
    return {"ids": counts, "settings_a_b": settings, "settings_identical": all(v[0] == v[1] for v in settings.values()),
            "items_with_identical_demonstrations": sum(x.get("demos") == y.get("demos") for x, y in zip(rows_a, rows_b)),
            "cells": cells, "pooled_headline_items": pooled, "macro_average_headline": macro,
            "likelihood_margins": margins, "versus_reference": versus_reference}


def instruction_section(path_a: Path, path_b: Path, args) -> dict:
    rows_a, rows_b, counts = shared_in_order(read_jsonl(path_a), read_jsonl(path_b), "instruction")
    if any(x["gold"] != y["gold"] for x, y in zip(rows_a, rows_b)):
        raise SystemExit("instruction: gold answers differ between the runs")
    overall = paired_binary([int(bool(r["match"])) for r in rows_a], [int(bool(r["match"])) for r in rows_b],
                            args.n_boot, args.seed)
    groups = defaultdict(lambda: ([], []))
    for x, y in zip(rows_a, rows_b):
        groups[x.get("submix", "all")][0].append(int(bool(x["match"])))
        groups[x.get("submix", "all")][1].append(int(bool(y["match"])))
    per = {g: paired_binary(a, b, args.n_boot, args.seed) for g, (a, b) in sorted(groups.items())}
    for name, adj in zip(list(per), holm([per[g]["p"] for g in per])):
        per[name]["p_holm"] = adj
    return {"ids": counts, "overall": overall, "by_submix": per}


# --------------------------------------------------------------------------- #
# Report                                                                        #
# --------------------------------------------------------------------------- #

def pct(x: float) -> str:
    return f"{100 * x:.2f}"


def pp(x: float) -> str:
    return f"{100 * x:+.2f}"


def fmt_p(p) -> str:
    if p is None:
        return ""
    return "<0.0001" if p < 0.0001 else f"{p:.4f}"


def binary_row(label: str, s: dict, p_adj) -> str:
    return (f"| {label} | {s['n']} | {s['a_correct']} ({pct(s['a'])}) | {s['b_correct']} ({pct(s['b'])}) | "
            f"{pp(s['diff'])} ({pp(s['ci95'][0])}, {pp(s['ci95'][1])}) | {s['only_a']} / {s['only_b']} | "
            f"{fmt_p(s['p'])} | {fmt_p(p_adj)} | {verdict(p_adj, s['ci95'])} |")


BIN_HEAD = ("| {} | n | A correct (%) | B correct (%) | B - A, pp (95% CI) | A only / B only | McNemar p | Holm p | "
            "difference |\n|---|---:|---:|---:|---:|---:|---:|---:|---|")


def write_report(path: Path, summary: dict) -> None:
    a, b = summary["run_a"], summary["run_b"]
    out = [f"# Paired comparison: `{a}` (A) vs `{b}` (B)", "",
           f"Experiment `{summary['experiment']}`; analysis run `{summary['analysis_run_id']}`. "
           "Generated by `scripts/analysis/compare_paired_runs.py`; nothing was rescored.", "",
           "**Reading the tables.** Differences are B - A in percentage points. Intervals are 95% paired-bootstrap "
           f"intervals over items ({summary['n_boot']} resamples). \"supported\" means the Holm-adjusted p-value of the "
           f"family named above the table is below {ALPHA}; everything else is a descriptive difference. "
           "Each condition is a single training run, so these tests compare two checkpoints on a fixed item sample; "
           "they do not estimate run-to-run variation and cannot by themselves attribute a difference to the "
           "training condition.", ""]
    sem = summary.get("semantic_parsing") or {}
    if sem:
        out += ["## 1. Semantic parsing", "",
                "Official exact match is the benchmark metric. Structural equivalence and index-invariant F1 abstract "
                "from word-position indices and are **not** claims of semantic correctness "
                "(`docs/analysis/lf_relational_metrics/methodology.md`, Section 7).", "",
                "### 1.1 Official exact match (family: the splits below)", "", BIN_HEAD.format("split")]
        for s, v in sem.items():
            out.append(binary_row(s, v["overall"]["exact_match"], v["overall"]["exact_match"]["p_holm"]))
        out += ["", "### 1.2 Structural equivalence (family: the splits below)", "", BIN_HEAD.format("split")]
        for s, v in sem.items():
            out.append(binary_row(s, v["overall"]["structural_equivalence"], v["overall"]["structural_equivalence"]["p_holm"]))
        out += ["", "### 1.3 Relational F1", "",
                "| split | metric | A | B | B - A, points (95% CI) | sign-flip p | Holm p | difference |",
                "|---|---|---:|---:|---:|---:|---:|---|"]
        for s, v in sem.items():
            for key, name in (("index_sensitive_f1", "index-sensitive"), ("index_invariant_f1", "index-invariant")):
                f = v["overall"][key]
                mi, ma = f["micro"], f["macro"]
                out.append(f"| {s} | {name} micro F1 | {pct(mi['a'])} | {pct(mi['b'])} | {pp(mi['diff'])} "
                           f"({pp(mi['ci95'][0])}, {pp(mi['ci95'][1])}) | | | {verdict(None, mi['ci95'])} |")
                out.append(f"| {s} | {name} macro F1 | {pct(ma['a'])} | {pct(ma['b'])} | {pp(ma['diff'])} "
                           f"({pp(ma['ci95'][0])}, {pp(ma['ci95'][1])}) | {fmt_p(ma['p_sign_flip'])} | "
                           f"{fmt_p(ma.get('p_holm'))} | {verdict(ma.get('p_holm'), ma['ci95'])} |")
        out += ["", "### 1.4 Malformed predictions (descriptive)", "",
                "| split | n | A malformed (%) | B malformed (%) | B - A, pp (95% CI) | A only / B only | McNemar p |",
                "|---|---:|---:|---:|---:|---:|---:|"]
        for s, v in sem.items():
            m = v["overall"]["malformed_prediction_rate"]
            out.append(f"| {s} | {m['n']} | {m['a_correct']} ({pct(m['a'])}) | {m['b_correct']} ({pct(m['b'])}) | "
                       f"{pp(m['diff'])} ({pp(m['ci95'][0])}, {pp(m['ci95'][1])}) | {m['only_a']} / {m['only_b']} | {fmt_p(m['p'])} |")
        for s, v in sem.items():
            out += ["", f"### 1.5 By construction: `{s}`", "",
                    "Holm correction is applied within this split, separately for exact match and structural equivalence.", "",
                    "| record type | n | EM A | EM B | EM B - A, pp | EM Holm p | equiv A | equiv B | equiv B - A, pp | "
                    "equiv Holm p | inv. macro F1 A | B | B - A (95% CI) | idx-sens. micro F1 A | B |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
            for c, w in v["by_record_type"].items():
                em, eq = w["exact_match"], w["structural_equivalence"]
                inv, sens = w["index_invariant_f1"]["macro"], w["index_sensitive_f1"]["micro"]
                star_em = "**" if em["p_holm"] < ALPHA else ""
                star_eq = "**" if eq["p_holm"] < ALPHA else ""
                out.append(f"| {c} | {w['n']} | {pct(em['a'])} | {pct(em['b'])} | {star_em}{pp(em['diff'])}{star_em} | "
                           f"{fmt_p(em['p_holm'])} | {pct(eq['a'])} | {pct(eq['b'])} | {star_eq}{pp(eq['diff'])}{star_eq} | "
                           f"{fmt_p(eq['p_holm'])} | {pct(inv['a'])} | {pct(inv['b'])} | {pp(inv['diff'])} "
                           f"({pp(inv['ci95'][0])}, {pp(inv['ci95'][1])}) | {pct(sens['a'])} | {pct(sens['b'])} |")
        out.append("")
    an = summary.get("analogy")
    if an:
        out += ["## 2. Analogy benchmarks", "",
                f"Shared items: {an['ids']['shared']}; settings identical: {an['settings_identical']}; items with "
                f"identical demonstrations: {an['items_with_identical_demonstrations']}.", "",
                "### 2.1 Headline rule per benchmark (family: the analogy benchmarks below; controls excluded)", "",
                BIN_HEAD.format("benchmark (rule)").replace("| difference |", "| difference | reference |").replace(
                    "---:|---|", "---:|---|---:|")]
        for c in an["cells"]:
            if c["is_headline_rule"] and not c["is_control"]:
                ref = c["reference"]
                out.append(binary_row(f"{c['benchmark']} ({c['method']}; chance {pct(c['chance'])})", c,
                                      c["p_holm_headline_family"]) + (f" {pct(ref['accuracy'])} |" if ref else "  |"))
        po, ma = an["pooled_headline_items"], an["macro_average_headline"]
        out += ["", f"Pooled over these items (each under its headline rule): A {pct(po['a'])}, B {pct(po['b'])}, "
                    f"difference {pp(po['diff'])} pp ({pp(po['ci95'][0])}, {pp(po['ci95'][1])}); discordant "
                    f"{po['only_a']} / {po['only_b']}; McNemar p {fmt_p(po['p'])}. Macro-average over "
                    f"{ma['benchmarks']} benchmarks: A {pct(ma['a'])}, B {pct(ma['b'])}, difference {pp(ma['diff'])} pp.",
                "", "The reference column is a descriptive accuracy of another run on the same items, when one was given "
                    "with `--reference`; it is not part of any test in this table (paired tests against the "
                    "reference are in Section 2.4).", "",
                "### 2.2 Every benchmark under every scoring rule (Holm over all cells of this table)", "",
                BIN_HEAD.format("benchmark / rule").replace("| difference |", "| difference | reference |").replace(
                    "---:|---|", "---:|---|---:|")]
        for c in an["cells"]:
            ref = c["reference"]
            tag = " (control)" if c["is_control"] else ""
            out.append(binary_row(f"{c['benchmark']} / {c['method']}{tag}", c, c["p_holm_all_cells"])
                       + (f" {pct(ref['accuracy'])} |" if ref else "  |"))
        out += ["", "### 2.3 Mean log-probability per token of the gold option, likelihood rule (descriptive)", "",
                "| benchmark | n | A gold | B gold | A margin over best wrong option | B margin |", "|---|---:|---:|---:|---:|---:|"]
        for m in an["likelihood_margins"]:
            out.append(f"| {m['benchmark']} | {m['n']} | {m['a_gold']:.3f} | {m['b_gold']:.3f} | {m['a_margin']:+.3f} | {m['b_margin']:+.3f} |")
        out.append("")
        for side, name in (("a", a), ("b", b)):
            vr = (an.get("versus_reference") or {}).get(side)
            if not vr:
                continue
            label = vr["benchmarks"][0]["reference"]
            out += [f"### 2.4{side} `{name}` against the reference `{label}` (headline rule; Holm over the benchmarks below)", "",
                    "| benchmark (rule) | n | reference correct (%) | run correct (%) | run - reference, pp (95% CI) | "
                    "reference only / run only | McNemar p | Holm p | difference |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
            for r in vr["benchmarks"]:
                out.append(binary_row(f"{r['benchmark']} ({r['method']})", r, r["p_holm"]))
            po = vr["pooled"]
            out += ["", f"Pooled over these items: reference {pct(po['a'])}, run {pct(po['b'])}, difference "
                        f"{pp(po['diff'])} pp ({pp(po['ci95'][0])}, {pp(po['ci95'][1])}); discordant "
                        f"{po['only_a']} / {po['only_b']}; McNemar p {fmt_p(po['p'])}.", ""]
    ins = summary.get("instruction")
    if ins:
        out += ["## 3. Instruction retention (held-out instruction examples, exact match)", "",
                BIN_HEAD.format("set")]
        out.append(binary_row("all (one test, uncorrected)", ins["overall"], ins["overall"]["p"]))
        for g, v in ins["by_submix"].items():
            out.append(binary_row(f"submix {g}", v, v["p_holm"]))
        out += ["", "Submix rows are corrected with Holm within the submixes; several submixes are very small.", ""]
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def flat_binary(prefix: dict, s: dict, extra: dict = None) -> dict:
    row = dict(prefix)
    row.update({"n": s["n"], "a_correct": s["a_correct"], "b_correct": s["b_correct"], "a": round(s["a"], 6),
                "b": round(s["b"], 6), "diff": round(s["diff"], 6), "ci95_lo": round(s["ci95"][0], 6),
                "ci95_hi": round(s["ci95"][1], 6), "only_a": s["only_a"], "only_b": s["only_b"], "mcnemar_p": s["p"]})
    row.update(extra or {})
    return row


# --------------------------------------------------------------------------- #
# Main                                                                          #
# --------------------------------------------------------------------------- #

def git_state() -> dict:
    def run(*a):
        try:
            return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, timeout=20).stdout.strip()
        except Exception:
            return None
    return {"head": run("rev-parse", "HEAD"),
            "uncommitted_code_files": (run("status", "--porcelain", "--", *CODE_FILES) or "").splitlines()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--run-a", required=True)
    ap.add_argument("--run-b", required=True)
    ap.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    ap.add_argument("--lf-analysis-run", default=None,
                    help="run id under results/analysis/lf_relational_metrics/ holding per-example rows of both runs")
    ap.add_argument("--reference", action="append", default=[], metavar="LABEL=PATH",
                    help="aeh.run result file of another model on the same items; shown as a descriptive column")
    ap.add_argument("--analysis-run-id", default=None)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    reg = json.loads(args.registry.read_text())
    run_id = args.analysis_run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    final = args.out_root / run_id
    if final.exists():
        raise SystemExit(f"refusing to overwrite an existing analysis run: {final}")
    out = args.out_root / (run_id + ".incomplete")
    if out.exists():
        shutil.rmtree(out)
    (out / "tables").mkdir(parents=True)
    started = datetime.now(timezone.utc)

    inputs = []
    summary = {"analysis_id": "paired_run_comparison", "analysis_run_id": run_id, "experiment": args.experiment,
               "run_a": args.run_a, "run_b": args.run_b, "n_boot": args.n_boot, "n_perm": args.n_perm,
               "seed": args.seed, "alpha": ALPHA,
               "interpretation_limits": [
                   "One training run per condition: the tests condition on these two checkpoints and on the item "
                   "sample; they do not estimate seed-to-seed variation.",
                   "Structural equivalence and index-invariant F1 abstract from word-position indices; they are not "
                   "full semantic correctness.",
                   "Holm correction is applied within each declared family only."]}

    if args.lf_analysis_run:
        sem, sem_inputs = semantic_section(LF_ROOT / args.lf_analysis_run, args.experiment, args.run_a, args.run_b, args)
        summary["semantic_parsing"] = sem
        summary["lf_analysis_run"] = args.lf_analysis_run
        inputs += sem_inputs
        print(f"semantic parsing: {', '.join(sem)}", flush=True)

    def pair(role):
        arts = [registry_artifact(reg, args.experiment, r, role) for r in (args.run_a, args.run_b)]
        if any(a is None for a in arts):
            return None
        paths = [ROOT / a["path"] for a in arts]
        for run, a, p in zip((args.run_a, args.run_b), arts, paths):
            digest = sha256_of(p)
            if a.get("sha256") and a["sha256"] != digest:
                raise SystemExit(f"{p}: SHA-256 differs from the registry")
            inputs.append({"section": role, "role": role, "run_id": run, "path": rel(p), "sha256": digest,
                           "registry_sha256": a.get("sha256")})
        return paths

    refs = []
    for spec in args.reference:
        label, p = spec.split("=", 1)
        p = Path(p).expanduser()
        p = p if p.is_absolute() else ROOT / p
        refs.append((label, p))
        inputs.append({"section": "analogy_reference", "role": label, "run_id": None, "path": rel(p), "sha256": sha256_of(p)})
    paths = pair("analogy")
    if paths:
        summary["analogy"] = analogy_section(paths[0], paths[1], refs, args)
        print("analogy: done", flush=True)
    paths = pair("instruction")
    if paths:
        summary["instruction"] = instruction_section(paths[0], paths[1], args)
        print("instruction: done", flush=True)
    if not any(k in summary for k in ("semantic_parsing", "analogy", "instruction")):
        raise SystemExit("nothing to compare: no shared inputs were found for the two runs")

    # tables
    rows = []
    for s, v in (summary.get("semantic_parsing") or {}).items():
        for metric in ("exact_match", "structural_equivalence", "malformed_prediction_rate"):
            rows.append(flat_binary({"split": s, "record_type": "ALL", "metric": metric}, v["overall"][metric],
                                    {"p_holm": v["overall"][metric].get("p_holm")}))
        for c, w in v["by_record_type"].items():
            for metric in ("exact_match", "structural_equivalence", "malformed_prediction_rate"):
                rows.append(flat_binary({"split": s, "record_type": c, "metric": metric}, w[metric],
                                        {"p_holm": w[metric].get("p_holm")}))
    write_csv(out / "tables" / "semantic_binary.csv", rows)
    rows = []
    for s, v in (summary.get("semantic_parsing") or {}).items():
        for c, w in [("ALL", v["overall"])] + list(v["by_record_type"].items()):
            for key in ("index_invariant_f1", "index_sensitive_f1"):
                for agg in ("micro", "macro"):
                    f = w[key][agg]
                    rows.append({"split": s, "record_type": c, "metric": key, "aggregate": agg, "n": w["n"],
                                 "a": round(f["a"], 6), "b": round(f["b"], 6), "diff": round(f["diff"], 6),
                                 "ci95_lo": round(f["ci95"][0], 6), "ci95_hi": round(f["ci95"][1], 6),
                                 "sign_flip_p": f.get("p_sign_flip"), "p_holm": f.get("p_holm")})
    write_csv(out / "tables" / "semantic_f1.csv", rows)
    if "analogy" in summary:
        write_csv(out / "tables" / "analogy_cells.csv", [
            flat_binary({"benchmark": c["benchmark"], "kind": c["kind"], "method": c["method"],
                         "headline_rule": c["is_headline_rule"], "control": c["is_control"], "chance": round(c["chance"], 6)},
                        c, {"p_holm_headline_family": c.get("p_holm_headline_family"), "p_holm_all_cells": c["p_holm_all_cells"],
                            "reference_accuracy": c["reference"]["accuracy"] if c["reference"] else None})
            for c in summary["analogy"]["cells"]])
    if "instruction" in summary:
        ins = summary["instruction"]
        write_csv(out / "tables" / "instruction.csv",
                  [flat_binary({"set": "all"}, ins["overall"], {"p_holm": None})]
                  + [flat_binary({"set": g}, v, {"p_holm": v["p_holm"]}) for g, v in ins["by_submix"].items()])

    finished = datetime.now(timezone.utc)
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    write_report(out / "report.md", summary)
    config = {"analysis_id": "paired_run_comparison", "analysis_run_id": run_id,
              "started_utc": started.strftime("%Y-%m-%dT%H:%M:%SZ"), "finished_utc": finished.strftime("%Y-%m-%dT%H:%M:%SZ"),
              "command": [Path(sys.argv[0]).name] + (list(argv) if argv is not None else sys.argv[1:]),
              "python": platform.python_version(), "platform": platform.platform(), "device": "cpu",
              "code_sha256": {f: sha256_of(ROOT / f) for f in CODE_FILES}, "git": git_state(), "inputs": inputs}
    (out / "config.json").write_text(json.dumps(config, indent=1) + "\n", encoding="utf-8")
    files = sorted(p for p in out.rglob("*") if p.is_file())
    (out / "checksums.sha256").write_text(
        "".join(f"{sha256_of(p)}  {p.relative_to(out).as_posix()}\n" for p in files), encoding="utf-8")
    out.rename(final)
    print(f"wrote {rel(final)}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
