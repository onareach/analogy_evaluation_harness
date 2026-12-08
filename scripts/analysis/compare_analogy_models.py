#!/usr/bin/env python3
"""Paired comparison of several models on the analogy benchmarks and on the control sets, kept apart
(offline, CPU only).

Reads aeh.run result files (one JSON record per question) of two or more models, checks that the
models were scored on the same questions under the same settings, and reports

  * accuracy of every model on three scopes: analogy benchmarks only, control sets only
    (PIQA, COPA), and all questions combined, with numerators and denominators;
  * for every requested pair of models, on the questions both answered: the accuracy difference,
    a 95% paired-bootstrap interval, a 95% large-sample matched-pairs interval as a cross-check,
    the discordant counts and the exact two-sided McNemar test;
  * the same per benchmark, with Holm correction inside stated families;
  * what each fine-tuned model kept and gained relative to a reference model.

Nothing is rescored: the predicted option and the gold answer are read from the files.  No model
is loaded and nothing is contacted.  An existing result folder is never overwritten.  The
statistics are those of scripts/analysis/compare_paired_runs.py, imported from that file.

Scoring rule per question.  Analogy questions use the frozen headline rule of config.yaml
(eval.primary_method): `likelihood` for word analogies, `calibrated` for story analogies.  The
configuration names no headline rule for the control sets; this tool uses `--control-rule`
(default `likelihood`) for them and also reports the controls under every rule.

Question ids.  A question enters a paired analysis only if every model has exactly one usable
record for it and the records agree on the fields in ITEM_FIELDS.  Missing ids, repeated ids and
disagreeing records are counted and listed, never silently dropped or merged.

    python3 scripts/analysis/compare_analogy_models.py \\
        --model pretrained=results/A/large.jsonl,results/A/scan_large.jsonl \\
        --model slog_only=registry:slog_fim_convergence_v1/slog_no_fim_early_stopping \\
        --model slog_fim=registry:slog_fim_convergence_v1/slog_interleaved_fim_early_stopping \\
        --compare slog_fim:slog_only --compare slog_fim:pretrained --compare slog_only:pretrained \\
        --reference pretrained --analysis-run-id <new_id>

Output: results/analysis/slog_fim_convergence_analogy_comparison/<analysis_run_id>/
    config.json  summary.json  report.md  tables/*.csv  checksums.sha256
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import random
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_paired_runs as cpr  # noqa: E402  (statistics and file helpers; one implementation only)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REGISTRY = ROOT / "docs" / "experiments" / "registry.json"
DEFAULT_OUT_ROOT = ROOT / "results" / "analysis" / "slog_fim_convergence_analogy_comparison"
CODE_FILES = ["scripts/analysis/compare_analogy_models.py", "scripts/analysis/compare_paired_runs.py"]

PRIMARY = cpr.PRIMARY                      # {"word": "likelihood", "story": "calibrated"}
METHODS = cpr.METHODS
CONTROL = cpr.CONTROL                      # ("piqa", "copa")
BENCH_ORDER = cpr.BENCH_ORDER
ALPHA = cpr.ALPHA
Z95 = 1.959963984540054
# A question is the same question in two files only if all of these agree.
ITEM_FIELDS = ("benchmark", "subset", "split", "category", "kind", "n_options", "answer",
               "option_tokens", "shots_used", "demos")
# Evaluation settings recorded by aeh.run in every record.
RUN_FIELDS = ("aeh_version", "template", "shots", "demo_draws", "methods", "rotations", "seed", "split")
MODEL_FIELDS = ("model_name", "model_source", "model_revision", "parameters")


# --------------------------------------------------------------------------- #
# Statistics added here (everything else comes from compare_paired_runs)        #
# --------------------------------------------------------------------------- #

def matched_pairs_wald(only_x: int, only_y: int, n: int) -> list:
    """Large-sample 95% interval for p_y - p_x from paired binary outcomes:
    d +/- z * sqrt(b + c - (c - b)^2 / n) / n, with b, c the two discordant counts.
    It uses the pairing (concordant pairs add no variance); it is not the interval for two
    independent samples.  Reported beside the bootstrap interval as a cross-check."""
    if n == 0:
        return [0.0, 0.0]
    d = (only_y - only_x) / n
    se = math.sqrt(max(0.0, only_x + only_y - (only_y - only_x) ** 2 / n)) / n
    return [d - Z95 * se, d + Z95 * se]


def compare(fx: list, fy: list, n_boot: int, seed: int) -> dict:
    """Paired comparison y - x of two 0/1 lists over the same questions in the same order."""
    n = len(fx)
    if n == 0:
        return {"n": 0}
    s = cpr.paired_binary(fx, fy, n_boot, seed)
    return {"n": n, "x_correct": s["a_correct"], "y_correct": s["b_correct"], "x": s["a"], "y": s["b"],
            "diff": s["diff"], "ci95_bootstrap": list(s["ci95"]),
            "ci95_wald": matched_pairs_wald(s["only_a"], s["only_b"], n),
            "only_x": s["only_a"], "only_y": s["only_b"], "both": s["both"],
            "neither": n - s["both"] - s["only_a"] - s["only_b"], "mcnemar_p": s["p"]}


def macro_paired(strata: list, n_boot: int, seed: int) -> dict:
    """Unweighted mean over strata (benchmarks) of the accuracy difference y - x, with a 95%
    stratified paired-bootstrap interval: questions are resampled with replacement inside each
    benchmark, both models' outcomes of a question staying together."""
    diffs = [[y - x for x, y in zip(fx, fy)] for fx, fy in strata]
    k = len(diffs)
    point_x = sum(sum(fx) / len(fx) for fx, _ in strata) / k
    point_y = sum(sum(fy) / len(fy) for _, fy in strata) / k
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        total = 0.0
        for d in diffs:
            total += sum(rng.choices(d, k=len(d))) / len(d)
        boots.append(total / k)
    lo, hi = cpr.percentile_interval(boots)
    return {"strata": k, "x": point_x, "y": point_y, "diff": point_y - point_x, "ci95_bootstrap": [lo, hi]}


# --------------------------------------------------------------------------- #
# Inputs                                                                        #
# --------------------------------------------------------------------------- #

def group_of(benchmark: str) -> str:
    return "control" if benchmark in CONTROL else "analogy"


def rule_for(row: dict, control_rule: str) -> str:
    if row["benchmark"] in CONTROL:
        return control_rule
    if row["kind"] not in PRIMARY:
        raise SystemExit(f"{row['id']}: no headline rule is defined for kind {row['kind']!r}")
    return PRIMARY[row["kind"]]


def correct(row: dict, rule: str):
    """1 / 0, or None when this record carries no prediction under the rule."""
    p = row["pred"].get(rule)
    return None if p is None else int(p == row["answer"])


def dedupe(rows: list) -> tuple:
    """One record per id.  Repeated ids whose records agree on the answer and on every prediction
    are collapsed to the first record; repeated ids that disagree are removed altogether."""
    by_id = defaultdict(list)
    for r in rows:
        by_id[r["id"]].append(r)
    kept, identical, conflicting = {}, [], []
    for i, rs in by_id.items():
        if len(rs) == 1:
            kept[i] = rs[0]
        elif all(r["answer"] == rs[0]["answer"] and r["pred"] == rs[0]["pred"] for r in rs[1:]):
            kept[i] = rs[0]
            identical.append(i)
        else:
            conflicting.append(i)
    return kept, sorted(identical), sorted(conflicting)


def align_models(models: dict) -> tuple:
    """models: label -> {id: record}.  Returns (ordered common ids, report)."""
    labels = list(models)
    first = models[labels[0]]
    union = set().union(*(set(m) for m in models.values()))
    in_all = set(first).intersection(*(set(models[lab]) for lab in labels[1:]))
    mismatched = {}
    for i in in_all:
        bad = [f for f in ITEM_FIELDS if any(models[lab][i].get(f) != first[i].get(f) for lab in labels[1:])]
        if bad:
            mismatched[i] = bad
    usable = in_all - set(mismatched)
    rank = {b: k for k, b in enumerate(BENCH_ORDER)}
    position = {i: k for k, i in enumerate(first)}
    ids = sorted(usable, key=lambda i: (rank.get(first[i]["benchmark"], len(rank)), first[i]["benchmark"], position[i]))
    report = {"ids_in_any_model": len(union), "ids_in_every_model": len(in_all),
              "ids_with_disagreeing_item_fields": len(mismatched),
              "disagreeing_examples": {i: mismatched[i] for i in sorted(mismatched)[:20]},
              "usable_common_ids": len(ids),
              "missing_per_model": {lab: len(union - set(models[lab])) for lab in labels},
              "missing_examples": {lab: sorted(union - set(models[lab]))[:10] for lab in labels},
              "missing_by_benchmark": {lab: dict(Counter(i.split("/")[0] for i in union - set(models[lab])))
                                       for lab in labels}}
    return ids, report


def settings_of(rows: dict) -> dict:
    """Distinct values of the recorded run settings and model identity in one model's records."""
    out = {}
    for f in RUN_FIELDS + MODEL_FIELDS:
        vals = {json.dumps(r["run"].get(f), sort_keys=True) for r in rows.values()}
        out[f] = [json.loads(v) for v in sorted(vals)]
    times = sorted(r["time"] for r in rows.values() if r.get("time"))
    out["first_record_time"], out["last_record_time"] = (times[0], times[-1]) if times else (None, None)
    return out


# --------------------------------------------------------------------------- #
# Analysis                                                                      #
# --------------------------------------------------------------------------- #

def analyse(models: dict, ids: list, pairs: list, reference, control_rule: str, n_boot: int, seed: int) -> dict:
    labels = list(models)
    first = models[labels[0]]
    rules = {i: rule_for(first[i], control_rule) for i in ids}
    unscored = [i for i in ids if any(correct(models[lab][i], rules[i]) is None for lab in labels)]
    if unscored:
        ids = [i for i in ids if i not in set(unscored)]
    flags = {lab: {i: correct(models[lab][i], rules[i]) for i in ids} for lab in labels}
    bench_of = {i: first[i]["benchmark"] for i in ids}
    benches = [b for b in BENCH_ORDER if b in set(bench_of.values())] + sorted(set(bench_of.values()) - set(BENCH_ORDER))
    scope_ids = {"analogy": [i for i in ids if group_of(bench_of[i]) == "analogy"],
                 "control": [i for i in ids if group_of(bench_of[i]) == "control"], "combined": list(ids)}
    by_bench = {b: [i for i in ids if bench_of[i] == b] for b in benches}

    def acc(lab, which):
        k = sum(flags[lab][i] for i in which)
        return {"correct": k, "n": len(which), "accuracy": k / len(which) if which else None}

    accuracy = {"by_scope": {s: {lab: acc(lab, w) for lab in labels} for s, w in scope_ids.items()},
                "by_benchmark": {b: {"group": group_of(b), "rule": rules[w[0]], "kind": first[w[0]]["kind"],
                                     "chance": sum(1 / first[i]["n_options"] for i in w) / len(w),
                                     **{lab: acc(lab, w) for lab in labels}} for b, w in by_bench.items()},
                "macro_average_analogy_benchmarks": {
                    lab: sum(acc(lab, by_bench[b])["accuracy"] for b in benches if group_of(b) == "analogy")
                    / max(1, sum(1 for b in benches if group_of(b) == "analogy")) for lab in labels}}

    def cmp(y, x, which):
        return compare([flags[x][i] for i in which], [flags[y][i] for i in which], n_boot, seed)

    comparisons = []
    for y, x in pairs:
        entry = {"y": y, "x": x, "by_scope": {s: cmp(y, x, w) for s, w in scope_ids.items()},
                 "by_benchmark": {b: {"group": group_of(b), **cmp(y, x, w)} for b, w in by_bench.items()}}
        for g in ("analogy", "control"):
            names = [b for b in benches if group_of(b) == g]
            for b, adj in zip(names, cpr.holm([entry["by_benchmark"][b]["mcnemar_p"] for b in names])):
                entry["by_benchmark"][b]["p_holm_within_comparison"] = adj
        an = [b for b in benches if group_of(b) == "analogy"]
        if an:
            entry["macro_average_analogy_benchmarks"] = macro_paired(
                [([flags[x][i] for i in by_bench[b]], [flags[y][i] for i in by_bench[b]]) for b in an], n_boot, seed)
        comparisons.append(entry)
    # Families across the model comparisons.
    for s in ("analogy", "control"):
        ps = [c["by_scope"][s]["mcnemar_p"] for c in comparisons if c["by_scope"][s]["n"]]
        for c, adj in zip([c for c in comparisons if c["by_scope"][s]["n"]], cpr.holm(ps)):
            c["by_scope"][s]["p_holm_across_comparisons"] = adj
    cells = [(c, b) for c in comparisons for b in benches if group_of(b) == "analogy"]
    for (c, b), adj in zip(cells, cpr.holm([c["by_benchmark"][b]["mcnemar_p"] for c, b in cells])):
        c["by_benchmark"][b]["p_holm_all_comparisons_and_benchmarks"] = adj
    # How much of the combined difference each scope contributes (exact identity of weighted means).
    n_all = len(scope_ids["combined"])
    for c in comparisons:
        parts = {}
        for s in ("analogy", "control"):
            w = len(scope_ids[s]) / n_all if n_all else 0.0
            d = c["by_scope"][s].get("diff", 0.0) if c["by_scope"][s]["n"] else 0.0
            parts[s] = {"share_of_questions": w, "diff_within_scope": d, "contribution_to_combined_diff": w * d}
        c["combined_decomposition"] = parts

    # Controls under every rule (the control rule is this tool's choice, so show the others).
    control_all_rules = {}
    for b in [b for b in benches if group_of(b) == "control"] + ["control_pooled"]:
        which = scope_ids["control"] if b == "control_pooled" else by_bench[b]
        for m in METHODS:
            fl = {lab: [correct(models[lab][i], m) for i in which] for lab in labels}
            if not which or any(v is None for lab in labels for v in fl[lab]):
                continue
            control_all_rules[f"{b}/{m}"] = {
                "n": len(which), "accuracy": {lab: sum(fl[lab]) / len(which) for lab in labels},
                "correct": {lab: sum(fl[lab]) for lab in labels},
                "comparisons": [{"y": y, "x": x, **compare(fl[x], fl[y], n_boot, seed)} for y, x in pairs]}
    # Analogy benchmarks under every rule (descriptive; the headline rule is the frozen one).
    analogy_all_rules = {}
    for b in [b for b in benches if group_of(b) == "analogy"]:
        for m in METHODS:
            fl = {lab: [correct(models[lab][i], m) for i in by_bench[b]] for lab in labels}
            if any(v is None for lab in labels for v in fl[lab]):
                continue
            analogy_all_rules[f"{b}/{m}"] = {"n": len(by_bench[b]), "is_headline_rule": rules[by_bench[b][0]] == m,
                                             "correct": {lab: sum(fl[lab]) for lab in labels},
                                             "accuracy": {lab: sum(fl[lab]) / len(by_bench[b]) for lab in labels}}

    retention = None
    if reference:
        others = [lab for lab in labels if lab != reference]
        retention = {"reference": reference, "scopes": {}}
        for s in ("analogy", "control"):
            ref_right = [i for i in scope_ids[s] if flags[reference][i] == 1]
            ref_wrong = [i for i in scope_ids[s] if flags[reference][i] == 0]
            block = {"reference_correct": len(ref_right), "reference_wrong": len(ref_wrong), "models": {}, "between_models": []}
            for lab in others:
                kept = sum(flags[lab][i] for i in ref_right)
                gained = sum(flags[lab][i] for i in ref_wrong)
                same = sum(models[lab][i]["pred"][rules[i]] == models[reference][i]["pred"][rules[i]] for i in scope_ids[s])
                block["models"][lab] = {"same_choice_as_reference": same,
                                        "same_choice_rate": same / len(scope_ids[s]) if scope_ids[s] else None,
                                        "kept": kept, "lost": len(ref_right) - kept,
                                        "kept_rate": kept / len(ref_right) if ref_right else None,
                                        "gained": gained, "gained_rate": gained / len(ref_wrong) if ref_wrong else None,
                                        "net_change_in_correct": gained - (len(ref_right) - kept)}
            for y, x in pairs:
                if reference in (y, x):
                    continue
                block["between_models"].append({"y": y, "x": x,
                                                "on_reference_correct": cmp(y, x, ref_right),
                                                "on_reference_wrong": cmp(y, x, ref_wrong)})
            retention["scopes"][s] = block

    return {"ids_used": ids, "rules": rules, "flags": flags, "questions_without_a_prediction_under_the_rule": unscored,
            "counts": {"by_scope": {s: len(w) for s, w in scope_ids.items()},
                       "by_benchmark": {b: len(w) for b, w in by_bench.items()}},
            "accuracy": accuracy, "comparisons": comparisons, "controls_under_every_rule": control_all_rules,
            "analogy_under_every_rule": analogy_all_rules, "retention": retention}


# --------------------------------------------------------------------------- #
# Report                                                                        #
# --------------------------------------------------------------------------- #

pct, pp, fmt_p = cpr.pct, cpr.pp, cpr.fmt_p


def supported(p_adj) -> str:
    return "supported" if p_adj is not None and p_adj < ALPHA else "not supported"


def cmp_row(label: str, s: dict, p_adj, extra: str = "") -> str:
    if not s.get("n"):
        return f"| {label} | 0 | | | | | | | | |{extra}"
    return (f"| {label} | {s['n']} | {s['x_correct']} ({pct(s['x'])}) | {s['y_correct']} ({pct(s['y'])}) | "
            f"{pp(s['diff'])} ({pp(s['ci95_bootstrap'][0])}, {pp(s['ci95_bootstrap'][1])}) | "
            f"({pp(s['ci95_wald'][0])}, {pp(s['ci95_wald'][1])}) | {s['only_x']} / {s['only_y']} | "
            f"{fmt_p(s['mcnemar_p'])} | {fmt_p(p_adj)} | {supported(p_adj)} |{extra}")


CMP_HEAD = ("| {} | n | X correct (%) | Y correct (%) | Y - X, pp (95% paired bootstrap) | 95% matched-pairs Wald | "
            "X only / Y only | McNemar p | Holm p | difference |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")


def write_report(path: Path, summary: dict) -> None:
    a = summary["analysis"]
    labels = summary["models"]
    acc = a["accuracy"]
    al = summary["alignment"]
    out = [f"# Analogy-only and control-only comparison of {len(labels)} models", "",
           f"Analysis run `{summary['analysis_run_id']}`, generated by `scripts/analysis/compare_analogy_models.py`. "
           "Nothing was rescored; predictions and gold answers are read from the result files.", "",
           "**Reading the tables.** Differences are Y - X in percentage points on the questions both models answered. "
           f"The first interval is a 95% paired-bootstrap percentile interval ({summary['n_boot']} resamples of "
           f"questions, seed {summary['seed']}); the second is the large-sample matched-pairs interval, shown as a "
           "cross-check. Both use the pairing; neither treats the two accuracies as independent samples. "
           f"\"supported\" means the Holm-adjusted exact McNemar p-value of the family named above the table is below {ALPHA}. "
           "Every fine-tuned model is ONE training run: the tests compare particular checkpoints on a fixed set of "
           "questions and do not measure run-to-run (seed) variation.", "",
           "## 1. Inputs and compatibility", "",
           "| model | files | records | repeated ids (identical / conflicting) | first record | last record |",
           "|---|---|---:|---:|---|---|"]
    for lab in labels:
        m = summary["inputs"][lab]
        out.append(f"| `{lab}` | {'<br>'.join('`' + f['path'] + '`' for f in m['files'])} | {m['records']} | "
                   f"{m['repeated_ids_identical']} / {m['repeated_ids_conflicting']} | "
                   f"{summary['settings'][lab]['first_record_time']} | {summary['settings'][lab]['last_record_time']} |")
    out += ["", f"Question ids: {al['ids_in_any_model']} in any model, {al['ids_in_every_model']} in every model, "
                f"{al['ids_with_disagreeing_item_fields']} with disagreeing item fields, "
                f"**{al['usable_common_ids']} usable in paired analyses**; missing per model: "
                + ", ".join(f"`{k}` {v}" for k, v in al["missing_per_model"].items()) + ". "
                f"Questions without a prediction under their rule: {len(a['questions_without_a_prediction_under_the_rule'])}.", "",
            "Item fields that must agree for a question to count as the same question: "
            + ", ".join(f"`{f}`" for f in ITEM_FIELDS) + ".", "",
            "| recorded setting | " + " | ".join(f"`{lab}`" for lab in labels) + " | identical |", "|---|" + "---|" * (len(labels) + 1)]
    for f in RUN_FIELDS + MODEL_FIELDS:
        vals = [summary["settings"][lab][f] for lab in labels]
        same = all(v == vals[0] for v in vals)
        out.append(f"| `{f}` | " + " | ".join("; ".join(json.dumps(x) for x in v) for v in vals) + f" | {'yes' if same else 'no'} |")
    out += ["", "## 2. Question counts", "", "| scope / benchmark | group | rule | questions | chance |", "|---|---|---|---:|---:|"]
    for s in ("analogy", "control", "combined"):
        out.append(f"| **{s}** | | | **{a['counts']['by_scope'][s]}** | |")
    for b, v in acc["by_benchmark"].items():
        out.append(f"| {b} | {v['group']} | {v['rule']} | {a['counts']['by_benchmark'][b]} | {pct(v['chance'])} |")
    out += ["", "## 3. Accuracy of each model", "",
            "| scope / benchmark | " + " | ".join(f"`{lab}` correct / n (%)" for lab in labels) + " |",
            "|---|" + "---:|" * len(labels)]

    def acc_cell(v):
        return f"{v['correct']} / {v['n']} ({pct(v['accuracy'])})" if v["n"] else ""
    for s in ("analogy", "control", "combined"):
        out.append(f"| **{s}** | " + " | ".join(f"**{acc_cell(acc['by_scope'][s][lab])}**" for lab in labels) + " |")
    for b, v in acc["by_benchmark"].items():
        out.append(f"| {b} ({v['group']}; {v['rule']}) | " + " | ".join(acc_cell(v[lab]) for lab in labels) + " |")
    out.append("| macro-average, analogy benchmarks | "
               + " | ".join(pct(acc["macro_average_analogy_benchmarks"][lab]) for lab in labels) + " |")
    out += ["", "## 4. Paired comparisons by scope", "",
            "Family for the Holm column: the model comparisons below within one scope (analogy and control each form "
            "their own family). The combined scope is a mixture of the two and is descriptive only.", ""]
    for s in ("analogy", "control", "combined"):
        out += [f"### 4.{('analogy', 'control', 'combined').index(s) + 1} {s}", "", CMP_HEAD.format("Y vs X")]
        for c in a["comparisons"]:
            v = c["by_scope"][s]
            p_adj = v.get("p_holm_across_comparisons") if s != "combined" else None
            row = cmp_row(f"`{c['y']}` vs `{c['x']}`", v, p_adj)
            if s == "combined":
                row = row.replace("| not supported |", "| descriptive |")
            out.append(row)
        out.append("")
    out += ["### 4.4 Macro-average over the analogy benchmarks (unweighted mean of benchmark accuracies)", "",
            "| Y vs X | benchmarks | X | Y | Y - X, pp (95% stratified paired bootstrap) |", "|---|---:|---:|---:|---:|"]
    for c in a["comparisons"]:
        m = c.get("macro_average_analogy_benchmarks")
        if m:
            out.append(f"| `{c['y']}` vs `{c['x']}` | {m['strata']} | {pct(m['x'])} | {pct(m['y'])} | "
                       f"{pp(m['diff'])} ({pp(m['ci95_bootstrap'][0])}, {pp(m['ci95_bootstrap'][1])}) |")
    out += ["", "### 4.5 Where the combined difference comes from", "",
            "combined difference = share of analogy questions x analogy difference + share of control questions x control difference.", "",
            "| Y vs X | analogy share | analogy diff, pp | analogy contribution, pp | control share | control diff, pp | "
            "control contribution, pp | combined diff, pp |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for c in a["comparisons"]:
        d = c["combined_decomposition"]
        out.append(f"| `{c['y']}` vs `{c['x']}` | {pct(d['analogy']['share_of_questions'])}% | {pp(d['analogy']['diff_within_scope'])} | "
                   f"{pp(d['analogy']['contribution_to_combined_diff'])} | {pct(d['control']['share_of_questions'])}% | "
                   f"{pp(d['control']['diff_within_scope'])} | {pp(d['control']['contribution_to_combined_diff'])} | "
                   f"{pp(c['by_scope']['combined']['diff'])} |")
    out += ["", "## 5. Per benchmark", "",
            "Holm p: corrected within one model comparison over the analogy benchmarks (controls: over the control sets). "
            "The last column corrects over all model comparisons and analogy benchmarks together, a stricter family.", ""]
    for k, c in enumerate(a["comparisons"], 1):
        head, sep = CMP_HEAD.format("benchmark").split("\n")
        out += [f"### 5.{k} `{c['y']}` (Y) vs `{c['x']}` (X)", "",
                head + " Holm p, all comparisons x benchmarks |", sep + "---:|"]
        for b, v in c["by_benchmark"].items():
            wide = v.get("p_holm_all_comparisons_and_benchmarks")
            tag = " (control)" if v["group"] == "control" else ""
            out.append(cmp_row(b + tag, v, v.get("p_holm_within_comparison"), f" {fmt_p(wide)} |"))
        out.append("")
    r = a["retention"]
    if r:
        out += [f"## 6. Kept and gained relative to `{r['reference']}`", "",
                "\"Kept\": questions the reference model answered correctly that the model still answers correctly. "
                "\"Gained\": questions the reference model answered wrongly that the model answers correctly. "
                "A model compared with the reference on questions selected by the reference's own outcome shows "
                "losses and gains even without any real change (regression to the mean), so the kept and gained "
                "rates of one model are descriptive. The comparison between two fine-tuned models on the same "
                "subset is not affected by that selection.", "",
                "| scope | model | reference correct | kept (%) | lost | reference wrong | gained (%) | net change in correct | "
                "same option chosen as the reference (%) |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for s, blk in r["scopes"].items():
            for lab, v in blk["models"].items():
                out.append(f"| {s} | `{lab}` | {blk['reference_correct']} | {v['kept']} ({pct(v['kept_rate'])}) | {v['lost']} | "
                           f"{blk['reference_wrong']} | {v['gained']} ({pct(v['gained_rate'])}) | {v['net_change_in_correct']:+d} | "
                           f"{v['same_choice_as_reference']} ({pct(v['same_choice_rate'])}) |")
        out += ["", "| scope, subset, Y vs X | n | X correct (%) | Y correct (%) | Y - X, pp (95% paired bootstrap) | "
                    "95% matched-pairs Wald | X only / Y only | McNemar p (uncorrected) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for s, blk in r["scopes"].items():
            for bm in blk["between_models"]:
                for key, name in (("on_reference_correct", "reference correct"), ("on_reference_wrong", "reference wrong")):
                    v = bm[key]
                    if not v.get("n"):
                        continue
                    out.append(f"| {s}, {name}, `{bm['y']}` vs `{bm['x']}` | {v['n']} | {v['x_correct']} ({pct(v['x'])}) | "
                               f"{v['y_correct']} ({pct(v['y'])}) | {pp(v['diff'])} ({pp(v['ci95_bootstrap'][0])}, "
                               f"{pp(v['ci95_bootstrap'][1])}) | ({pp(v['ci95_wald'][0])}, {pp(v['ci95_wald'][1])}) | "
                               f"{v['only_x']} / {v['only_y']} | {fmt_p(v['mcnemar_p'])} |")
        out.append("")
    out += ["## 7. Control sets under every scoring rule", "",
            f"The configuration names no headline rule for the controls. Sections 3 to 5 use `{summary['control_rule']}`.", "",
            "| set / rule | n | " + " | ".join(f"`{lab}` (%)" for lab in labels) + " | "
            + " | ".join(f"`{y}` - `{x}`, pp (95% CI); McNemar p" for y, x in summary["pairs"]) + " |",
            "|---|---:|" + "---:|" * (len(labels) + len(summary["pairs"]))]
    for key, v in a["controls_under_every_rule"].items():
        out.append(f"| {key} | {v['n']} | " + " | ".join(f"{v['correct'][lab]} ({pct(v['accuracy'][lab])})" for lab in labels) + " | "
                   + " | ".join(f"{pp(c['diff'])} ({pp(c['ci95_bootstrap'][0])}, {pp(c['ci95_bootstrap'][1])}); {fmt_p(c['mcnemar_p'])}"
                                for c in v["comparisons"]) + " |")
    out += ["", "## 8. Analogy benchmarks under every scoring rule (descriptive)", "",
            "| benchmark / rule | n | headline rule | " + " | ".join(f"`{lab}` (%)" for lab in labels) + " |",
            "|---|---:|---|" + "---:|" * len(labels)]
    for key, v in a["analogy_under_every_rule"].items():
        out.append(f"| {key} | {v['n']} | {'yes' if v['is_headline_rule'] else ''} | "
                   + " | ".join(f"{v['correct'][lab]} ({pct(v['accuracy'][lab])})" for lab in labels) + " |")
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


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


def resolve_model(spec: str, reg: dict) -> tuple:
    """LABEL=PATH[,PATH...] or LABEL=registry:<experiment>/<run> (the run's authoritative analogy predictions)."""
    label, _, src = spec.partition("=")
    if not label or not src:
        raise SystemExit(f"--model needs LABEL=PATH[,PATH...] or LABEL=registry:EXPERIMENT/RUN, got {spec!r}")
    registered = {a["path"]: a for e in reg["experiments"] for a in e.get("artifacts", [])
                  if a.get("location") == "mac" and a.get("path")}
    files = []
    if src.startswith("registry:"):
        exp, _, run = src[len("registry:"):].partition("/")
        art = cpr.registry_artifact(reg, exp, run, "analogy")
        if art is None:
            raise SystemExit(f"{spec}: the registry lists no authoritative analogy predictions for that run")
        paths = [ROOT / art["path"]]
    else:
        paths = [p if p.is_absolute() else ROOT / p for p in (Path(x).expanduser() for x in src.split(","))]
    for p in paths:
        digest = cpr.sha256_of(p)
        art = registered.get(cpr.rel(p))
        if art and art.get("sha256") and art["sha256"] != digest:
            raise SystemExit(f"{p}: SHA-256 differs from the registry")
        files.append({"path": cpr.rel(p), "sha256": digest, "registry_sha256": art.get("sha256") if art else None,
                      "in_registry": art is not None})
    return label, paths, files


def write_csv(path: Path, rows: list) -> None:
    cpr.write_csv(path, rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", action="append", required=True, metavar="LABEL=SOURCE")
    ap.add_argument("--compare", action="append", default=[], metavar="Y:X", help="report Y - X; default: every pair")
    ap.add_argument("--reference", default=None, help="label of the model the others are fine-tuned from")
    ap.add_argument("--control-rule", default="likelihood", choices=METHODS)
    ap.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    ap.add_argument("--analysis-run-id", default=None)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument("--n-boot", type=int, default=2000)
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

    models, inputs = {}, {}
    for spec in args.model:
        label, paths, files = resolve_model(spec, reg)
        if label in models:
            raise SystemExit(f"model label {label!r} given twice")
        rows = [r for p in paths for r in cpr.read_jsonl(p)]
        kept, identical, conflicting = dedupe(rows)
        models[label] = kept
        inputs[label] = {"files": files, "records": len(rows), "distinct_ids": len(kept) + len(conflicting),
                         "repeated_ids_identical": len(identical), "repeated_ids_conflicting": len(conflicting),
                         "repeated_examples": (identical + conflicting)[:20],
                         "records_by_benchmark": dict(Counter(r["benchmark"] for r in kept.values()))}
    labels = list(models)
    if args.reference and args.reference not in models:
        raise SystemExit(f"--reference {args.reference!r} is not a model label")
    pairs = [tuple(c.split(":", 1)) for c in args.compare] or [(labels[j], labels[i]) for i in range(len(labels))
                                                               for j in range(i + 1, len(labels))]
    for y, x in pairs:
        if y not in models or x not in models:
            raise SystemExit(f"--compare {y}:{x}: unknown model label")

    ids, alignment = align_models(models)
    settings = {lab: settings_of(models[lab]) for lab in labels}
    settings_identical = {f: all(settings[lab][f] == settings[labels[0]][f] for lab in labels) for f in RUN_FIELDS}
    analysis = analyse(models, ids, pairs, args.reference, args.control_rule, args.n_boot, args.seed)
    ids_used, rules, flags = analysis.pop("ids_used"), analysis.pop("rules"), analysis.pop("flags")
    print(f"questions used: {len(ids_used)} "
          + ", ".join(f"{s} {n}" for s, n in analysis["counts"]["by_scope"].items()), flush=True)

    summary = {"analysis_id": "slog_fim_convergence_analogy_comparison", "analysis_run_id": run_id, "models": labels,
               "pairs": [list(p) for p in pairs], "reference": args.reference, "control_rule": args.control_rule,
               "headline_rule_by_kind": PRIMARY, "control_benchmarks": list(CONTROL), "n_boot": args.n_boot,
               "seed": args.seed, "alpha": ALPHA, "inputs": inputs, "alignment": alignment, "settings": settings,
               "run_settings_identical": settings_identical, "analysis": analysis,
               "interpretation_limits": [
                   "Each fine-tuned model is one training run; the tests compare checkpoints on a fixed set of "
                   "questions and do not estimate seed-to-seed variation.",
                   "Holm correction is applied within each stated family only.",
                   "The control rule is this tool's choice; the configuration names none."]}

    first = models[labels[0]]
    per_q = []
    for i in ids_used:
        r = first[i]
        row = {"id": i, "benchmark": r["benchmark"], "group": group_of(r["benchmark"]), "kind": r["kind"],
               "category": r.get("category"), "n_options": r["n_options"], "answer": r["answer"], "rule": rules[i]}
        for lab in labels:
            row[f"{lab}_pred"] = models[lab][i]["pred"].get(rules[i])
            row[f"{lab}_correct"] = flags[lab][i]
        for lab in labels:
            for m in METHODS:
                row[f"{lab}_correct_{m}"] = correct(models[lab][i], m)
        per_q.append(row)
    write_csv(out / "tables" / "per_question.csv", per_q)
    acc = analysis["accuracy"]
    rows = []
    for s in ("analogy", "control", "combined"):
        for lab in labels:
            rows.append({"scope": s, "benchmark": "ALL", "group": s, "rule": "per question", "model": lab, **acc["by_scope"][s][lab]})
    for b, v in acc["by_benchmark"].items():
        for lab in labels:
            rows.append({"scope": "benchmark", "benchmark": b, "group": v["group"], "rule": v["rule"], "model": lab, **v[lab]})
    write_csv(out / "tables" / "accuracy_by_model.csv", rows)

    def flat(prefix: dict, s: dict, extra: dict = None) -> dict:
        row = dict(prefix)
        if s.get("n"):
            row.update({"n": s["n"], "x_correct": s["x_correct"], "y_correct": s["y_correct"], "x": round(s["x"], 6),
                        "y": round(s["y"], 6), "diff": round(s["diff"], 6),
                        "ci95_bootstrap_lo": round(s["ci95_bootstrap"][0], 6), "ci95_bootstrap_hi": round(s["ci95_bootstrap"][1], 6),
                        "ci95_wald_lo": round(s["ci95_wald"][0], 6), "ci95_wald_hi": round(s["ci95_wald"][1], 6),
                        "only_x": s["only_x"], "only_y": s["only_y"], "both": s["both"], "neither": s["neither"],
                        "mcnemar_p": s["mcnemar_p"]})
        row.update(extra or {})
        return row
    write_csv(out / "tables" / "pairwise_by_scope.csv", [
        flat({"y": c["y"], "x": c["x"], "scope": s}, c["by_scope"][s],
             {"p_holm_across_comparisons": c["by_scope"][s].get("p_holm_across_comparisons")})
        for c in analysis["comparisons"] for s in ("analogy", "control", "combined")])
    write_csv(out / "tables" / "pairwise_by_benchmark.csv", [
        flat({"y": c["y"], "x": c["x"], "benchmark": b, "group": v["group"]}, v,
             {"p_holm_within_comparison": v.get("p_holm_within_comparison"),
              "p_holm_all_comparisons_and_benchmarks": v.get("p_holm_all_comparisons_and_benchmarks")})
        for c in analysis["comparisons"] for b, v in c["by_benchmark"].items()])

    finished = datetime.now(timezone.utc)
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    write_report(out / "report.md", summary)
    config = {"analysis_id": summary["analysis_id"], "analysis_run_id": run_id,
              "started_utc": started.strftime("%Y-%m-%dT%H:%M:%SZ"), "finished_utc": finished.strftime("%Y-%m-%dT%H:%M:%SZ"),
              "command": [Path(sys.argv[0]).name] + (list(argv) if argv is not None else sys.argv[1:]),
              "python": platform.python_version(), "platform": platform.platform(), "device": "cpu",
              "code_sha256": {f: cpr.sha256_of(ROOT / f) for f in CODE_FILES}, "git": git_state(),
              "inputs": [{"model": lab, **f} for lab in labels for f in inputs[lab]["files"]]}
    (out / "config.json").write_text(json.dumps(config, indent=1) + "\n", encoding="utf-8")
    files = sorted(p for p in out.rglob("*") if p.is_file())
    (out / "checksums.sha256").write_text(
        "".join(f"{cpr.sha256_of(p)}  {p.relative_to(out).as_posix()}\n" for p in files), encoding="utf-8")
    out.rename(final)
    print(f"wrote {cpr.rel(final)}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
