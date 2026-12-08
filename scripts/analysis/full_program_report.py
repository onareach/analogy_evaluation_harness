#!/usr/bin/env python3
"""Tables for the consolidated report on the whole experimental program (conditions A to E1).

Nothing is rescored and no model is run.  The script reads

  * the per-question table written by compare_analogy_models.py for the six FLAN-T5-large
    conditions (headline rule per benchmark, frozen: word benchmarks and controls by likelihood,
    ARN and AnaloBench calibrated);
  * the headline counts of the 7,500-update checkpoint of the C continuation (descriptive);
  * the predictions of the external reference model (descriptive; a different answering method);
  * the SLOG test and generalization predictions of every condition that has them;
  * the training records of Conditions D and E1.

and writes, under --out-root/<analysis-run-id>/ (never overwriting):

  summary.json   every number
  tables.md      the tables
  checksums.sha256

Aggregates of the analogy benchmarks:
  conventional word-pair   SAT, U2, U4, Google, BATS
  narrative                ARN, AnaloBench
  SCAN                     SCAN
  tier 1 excluding SCAN    the seven above
  all eight                all analogy benchmarks
and the two control sets (PIQA, COPA) apart.

Paired comparisons use the statistics of compare_paired_runs.py / compare_analogy_models.py:
paired bootstrap interval, matched-pairs Wald interval, exact McNemar test, Holm correction over
the model pairs within one aggregate.  The SLOG comparisons (up to 17,000 items) use the
matched-pairs Wald interval and the exact McNemar test.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_analogy_models as cam  # noqa: E402
import compare_paired_runs as cpr  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "experiments"
V1 = RES / "slog_fim_convergence_v1"
V2 = RES / "slog_fim_convergence_v2" / "evaluations" / "interleaved_continuation_lr1e-4_seed42"
DE = RES / "analogy_conditions_d_e"
ZS = RES / "pretrained_baseline" / "flan_t5_large" / "2026-12-02_slog_zero_shot" / "evaluations" / "semantic_parsing" / "slog"
SOL = RES / "external_reference_gpt_6_1_sol" / "predictions.main.jsonl"

ANALOGY = ["sat", "u2", "u4", "google", "bats", "scan", "arn", "analobench"]
CONTROLS = ["piqa", "copa"]
AGGREGATES = {
    "conventional word-pair (SAT, U2, U4, Google, BATS)": ["sat", "u2", "u4", "google", "bats"],
    "narrative (ARN, AnaloBench)": ["arn", "analobench"],
    "SCAN": ["scan"],
    "tier 1, excluding SCAN": ["sat", "u2", "u4", "google", "bats", "arn", "analobench"],
    "all eight analogy benchmarks": ANALOGY,
    "controls (PIQA, COPA)": CONTROLS,
}

# label -> (column prefix in the per-question table, description, updates S / A / I, how the checkpoint was fixed)
CONDITIONS = {
    "A": ("A_pretrained", "pretrained FLAN-T5-large", (0, 0, 0), "none (released weights)"),
    "B": ("B_slog", "SLOG only", (5000, 0, 0), "early stopping on SLOG dev loss (v1)"),
    "C": ("C_slog_fim", "SLOG + FIM, 4:1", (4800, 0, 1199), "early stopping on SLOG dev loss (v1)"),
    "C@10000": ("C_slog_fim_10000", "SLOG + FIM, 4:1, continued", (10000, 0, 2499), "fixed milestone (v2)"),
    "D": ("D_analogy_fim", "analogy + FIM, 2:1", (0, 2500, 1250), "fixed budget, final checkpoint"),
    "E1": ("E1_slog_analogy_fim", "SLOG + analogy + FIM, 4:2:1", (5000, 2500, 1250), "fixed budget, final checkpoint"),
}
SLOG_DIRS = {
    "A": ZS,
    "B": V1 / "slog_no_fim_early_stopping" / "evaluations" / "semantic_parsing" / "slog",
    "C": V1 / "slog_interleaved_fim_early_stopping" / "evaluations" / "semantic_parsing" / "slog",
    "C@7500": V2 / "S07500" / "slog",
    "C@10000": V2 / "S10000" / "slog",
    "D": DE / "evaluations" / "condition_d_lr1e-4_seed42" / "final" / "slog",
    "E1": DE / "evaluations" / "condition_e1_lr1e-4_seed42" / "final" / "slog",
}
SLOG_PAIRS = [("C", "B"), ("C@10000", "B"), ("C@10000", "C"), ("E1", "B"), ("E1", "C"), ("E1", "C@10000")]
TRAIN = {"D": DE / "training" / "condition_d_lr1e-4_seed42", "E1": DE / "training" / "condition_e1_lr1e-4_seed42"}
EVAL = {"D": DE / "evaluations" / "condition_d_lr1e-4_seed42" / "final",
        "E1": DE / "evaluations" / "condition_e1_lr1e-4_seed42" / "final"}


def rel(p: Path) -> str:
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def pct(x) -> str:
    return "" if x is None else f"{100 * x:.2f}"


def pp(x) -> str:
    return f"{100 * x:+.2f}"


def cell(c, n) -> str:
    return f"{c} / {n} ({100 * c / n:.2f})"


def agg_of(correct: dict, n: dict, benches: list) -> dict:
    c, t = sum(correct[b] for b in benches), sum(n[b] for b in benches)
    return {"correct": c, "n": t, "micro": c / t, "macro": sum(correct[b] / n[b] for b in benches) / len(benches)}


# --------------------------------------------------------------------------- #
# Analogy benchmarks                                                            #
# --------------------------------------------------------------------------- #

def analogy_part(per_question: Path, n_boot: int, seed: int) -> dict:
    rows = list(csv.DictReader(per_question.open()))
    by_bench = defaultdict(list)
    for r in rows:
        by_bench[r["benchmark"]].append(r)
    n = {b: len(v) for b, v in by_bench.items()}
    flags = {lab: {b: [int(r[f"{col}_correct"]) for r in by_bench[b]] for b in by_bench}
             for lab, (col, *_rest) in CONDITIONS.items()}
    counts = {lab: {b: sum(f) for b, f in flags[lab].items()} for lab in flags}

    # descriptive: the 7,500-update checkpoint and the external reference model
    head = json.loads((V2 / "S07500" / "analogy" / "analogy.headline.json").read_text())
    counts["C@7500"] = {b: v["correct"] for b, v in head["per_benchmark"].items()}
    assert {b: v["n"] for b, v in head["per_benchmark"].items()} == n
    sol = defaultdict(int)
    sol_n = defaultdict(int)
    sol_flags = {}
    for line in SOL.open():
        r = json.loads(line)
        sol[r["benchmark"]] += int(bool(r["correct"]))
        sol_n[r["benchmark"]] += 1
        sol_flags[r["id"]] = int(bool(r["correct"]))
    assert dict(sol_n) == n, "the external reference model answered a different set of questions"
    counts["Sol"] = dict(sol)

    aggregates = {lab: {name: agg_of(c, n, b) for name, b in AGGREGATES.items()} for lab, c in counts.items()}

    paired = {}
    for name, benches in AGGREGATES.items():
        fam = []
        for x, y in combinations(CONDITIONS, 2):
            fx = [f for b in benches for f in flags[x][b]]
            fy = [f for b in benches for f in flags[y][b]]
            s = cam.compare(fx, fy, n_boot, seed)
            s.update({"x_label": x, "y_label": y})
            fam.append(s)
        for s, p in zip(fam, cpr.holm([s["mcnemar_p"] for s in fam])):
            s["holm_p"] = p
        paired[name] = fam

    # the external reference against each condition, per aggregate: overlap of correct answers (descriptive)
    ids = {b: [r["id"] for r in by_bench[b]] for b in by_bench}
    sol_overlap = {}
    for lab in CONDITIONS:
        sol_overlap[lab] = {}
        for name, benches in AGGREGATES.items():
            both = only_sol = only_m = 0
            for b in benches:
                for i, f in zip(ids[b], flags[lab][b]):
                    s = sol_flags[i]
                    both += s and f
                    only_sol += s and not f
                    only_m += f and not s
            sol_overlap[lab][name] = {"both": both, "only_sol": only_sol, "only_model": only_m}
    return {"n": n, "counts": counts, "aggregates": aggregates, "paired": paired, "sol_overlap": sol_overlap,
            "per_question": rel(per_question), "per_question_sha256": cpr.sha256_of(per_question)}


# --------------------------------------------------------------------------- #
# SLOG                                                                          #
# --------------------------------------------------------------------------- #

def slog_part() -> dict:
    out = {"conditions": {}, "paired": {}}
    preds = {}
    for lab, d in SLOG_DIRS.items():
        entry = {"source": rel(d)}
        for split in ("test", "gen"):
            s = json.loads((d / f"{split}.summary.json").read_text())
            entry[split] = {"n": s["n"], "correct": s["correct"], "exact_match": s["correct"] / s["n"],
                            "by_record_type": {k: {"n": v["n"], "correct": v["correct"]}
                                               for k, v in s["by_record_type"].items()}}
            lf = d / f"{split}.lf_metrics.json"
            if lf.exists():
                m = json.loads(lf.read_text())
                entry[split]["lf"] = {k: m[k] for k in ("micro_f1", "micro_precision", "micro_recall",
                                                        "structural_equivalence", "n_scorable", "n_unscorable")}
            preds[lab, split] = {}
            for line in (d / f"{split}.predictions.jsonl").open():
                r = json.loads(line)
                preds[lab, split][r["id"]] = int(bool(r["match"]))
            assert sum(preds[lab, split].values()) == s["correct"] and len(preds[lab, split]) == s["n"], (lab, split)
        out["conditions"][lab] = entry
    for split in ("test", "gen"):
        fam = []
        for y, x in SLOG_PAIRS:
            px, py = preds[x, split], preds[y, split]
            assert px.keys() == py.keys(), (x, y, split)
            only_x = sum(1 for i in px if px[i] and not py[i])
            only_y = sum(1 for i in px if py[i] and not px[i])
            n = len(px)
            fam.append({"x_label": x, "y_label": y, "n": n, "x_correct": sum(px.values()), "y_correct": sum(py.values()),
                        "diff": (only_y - only_x) / n, "ci95_wald": cam.matched_pairs_wald(only_x, only_y, n),
                        "only_x": only_x, "only_y": only_y, "mcnemar_p": cpr.mcnemar_exact(only_x, only_y)})
        for s, p in zip(fam, cpr.holm([s["mcnemar_p"] for s in fam])):
            s["holm_p"] = p
        out["paired"][split] = fam
    return out


# --------------------------------------------------------------------------- #
# Training records of D and E1                                                  #
# --------------------------------------------------------------------------- #

def training_part() -> dict:
    out = {}
    for lab, d in TRAIN.items():
        rs = json.loads((d / "run_summary.json").read_text())
        h = json.loads((d / "history.json").read_text())
        streams = {}
        for k, s in rs["streams"].items():
            if not s.get("in_pattern"):
                continue
            streams[k] = {f: s.get(f) for f in ("updates", "examples", "records", "epochs_exact", "src_tokens", "tgt_tokens",
                                                "truncated_sources", "truncated_targets", "seconds", "gpu_peak_mb")}
        curves = defaultdict(dict)
        for key, name, field in (("validation_analogy", "analogy_val_loss", "loss"),
                                 ("validation_fim_heldout", "fim_heldout_loss", "loss"),
                                 ("validation_slog_dev", "slog_dev_loss", "loss"),
                                 ("generation_analogy", "analogy_val_em", "exact_match"),
                                 ("generation_fim_heldout", "fim_heldout_em", "exact_match"),
                                 ("generation_slog_dev_subset", "slog_dev_subset_em", "exact_match")):
            for e in h.get(key, []):
                curves[e["cycles_done"]][name] = e[field]
        for e in h.get("generation_slog_dev_subset", []):
            curves[e["cycles_done"]]["slog_dev_subset_f1"] = e.get("micro_f1")
        last_val = h["validation_analogy"][-1]
        last_gen = h["generation_analogy"][-1]
        first_val = h["validation_analogy"][0]
        groups = {g: {"examples": v["examples"], "loss_start": first_val["per_group"][g]["loss"], "loss_final": v["loss"],
                      "unique": last_gen["per_group"][g]["unique"], "correct": last_gen["per_group"][g]["correct"]}
                  for g, v in last_val["per_group"].items()}
        fim_gen = h["generation_fim_heldout"][-1]
        ev = json.loads((EVAL[lab] / "eval_record.analogy.json").read_text())
        man = json.loads((d / "checkpoint_manifest.json").read_text())
        out[lab] = {
            "run_id": rs["run_id"], "pattern": rs["pattern"], "cycles_done": rs["cycles_done"],
            "cycles_planned": rs["cycles_planned"], "stop_reason": rs["stop_reason"],
            "training_complete": rs["training_complete"], "seed": rs["seed"], "learning_rate": rs["learning_rate"],
            "total_updates": rs["total_updates"], "streams": streams, "resume_events": rs["resume_events"],
            "wall_clock_hours": rs["wall_clock_hours_cumulative"], "finished": rs["finished"],
            "final_checkpoint": rs["final_checkpoint"],
            "final_weights_sha256": rs["checkpoints"][rs["final_checkpoint"]]["weights_sha256"],
            "evaluated_weights_sha256": ev["weights_sha256"],
            "overlap_gate": {k: rs["overlap_gate"].get(k) for k in ("status", "prohibited_matches", "checked_utc")},
            "data_sha256": rs["data_sha256"], "peak_gpu_memory_mb": rs["peak_gpu_memory_mb"],
            "curves": {str(c): curves[c] for c in sorted(curves)},
            "analogy_val_groups": groups,
            "analogy_val_final": {"n_unique": last_gen["n_unique"], "correct": last_gen["correct"],
                                  "reference_loss_only": last_gen["n_reference_loss_only"]},
            "fim_heldout_final": {"n": fim_gen["n"], "correct": fim_gen["exact_match_correct"],
                                  "per_submix": fim_gen.get("per_submix")},
            "checkpoints_verified_on_s3": {k: v["verified"] for k, v in man["checkpoints"].items()},
            "checkpoint_problems": h.get("checkpoint_problems"),
        }
    q = json.loads((DE / "logs" / "queue_status.json").read_text())
    out["queue"] = {"jobs": {k: {f: v.get(f) for f in ("status", "started_utc", "finished_utc", "exit_code", "attempts", "hours")}
                             for k, v in q["jobs"].items()},
                    **{k: v for k, v in q.items() if k not in ("jobs",) and not isinstance(v, (dict, list))}}
    return out


# --------------------------------------------------------------------------- #
# Tables                                                                        #
# --------------------------------------------------------------------------- #

def write_tables(path: Path, S: dict) -> None:
    a, sl, tr = S["analogy"], S["slog"], S["training"]
    n = a["n"]
    order = ["A", "B", "C", "C@7500", "C@10000", "D", "E1", "Sol"]
    L = ["# Tables: the whole experimental program", "",
         f"Analysis run `{S['analysis_run_id']}`, written by `scripts/analysis/full_program_report.py`. "
         "Nothing was rescored; correctness is read from the result files.", "",
         "## 1. Conditions", "",
         "| label | training | SLOG updates | analogy updates | FIM updates | checkpoint evaluated |", "|---|---|---:|---:|---:|---|"]
    for lab, (_c, desc, (s_, a_, i_), how) in CONDITIONS.items():
        L.append(f"| {lab} | {desc} | {s_:,} | {a_:,} | {i_:,} | {how} |")
        if lab == "C":
            L.append("| C@7500 | SLOG + FIM, 4:1, continued | 7,500 | 0 | 1,874 | fixed milestone (v2) |")
    L += ["| Sol | GPT-6.1-Sol, external reference; names an option in text, one question to a request | | | | not a FLAN-T5 condition |", "",
          "Every update is 16 examples. All fine-tuned conditions start from the pretrained model, seed 42, "
          "Adafactor at 1e-4, and each is ONE training run.", "",
          "## 2. Accuracy by benchmark (headline rule; correct / n (%))", "",
          "| benchmark | n | " + " | ".join(order) + " |", "|---|---:|" + "---:|" * len(order)]
    for b in ANALOGY + CONTROLS:
        L.append(f"| {b} | {n[b]} | " + " | ".join(f"{a['counts'][lab][b]} ({100 * a['counts'][lab][b] / n[b]:.2f})" for lab in order) + " |")
    L += ["", "## 3. Aggregates", "", "Micro: questions pooled. Macro: unweighted mean of the benchmark accuracies.", ""]
    for kind in ("micro", "macro"):
        L += [f"### 3.{1 if kind == 'micro' else 2} {kind.capitalize()}-average (%)", "",
              "| aggregate | n | " + " | ".join(order) + " |", "|---|---:|" + "---:|" * len(order)]
        for name in AGGREGATES:
            g = {lab: a["aggregates"][lab][name] for lab in order}
            if kind == "micro":
                L.append(f"| {name} | {g['A']['n']} | " + " | ".join(f"{g[lab]['correct']} ({pct(g[lab]['micro'])})" for lab in order) + " |")
            else:
                L.append(f"| {name} | {g['A']['n']} | " + " | ".join(pct(g[lab]["macro"]) for lab in order) + " |")
        L.append("")
    L += ["## 4. Paired comparisons on the aggregates", "",
          "Y - X in percentage points on the same questions; 95% paired-bootstrap interval "
          f"({S['n_boot']} resamples, seed {S['seed']}); matched-pairs Wald interval as a cross-check; exact McNemar test; "
          "Holm correction over the 15 pairs of conditions within one aggregate. C@7500 and Sol are not part of these tests.", ""]
    for name, fam in a["paired"].items():
        L += [f"### {name}", "",
              "| Y vs X | n | X correct (%) | Y correct (%) | Y - X, pp (95% bootstrap) | 95% Wald | X only / Y only | McNemar p | Holm p | |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
        for s in fam:
            L.append(f"| {s['y_label']} vs {s['x_label']} | {s['n']} | {s['x_correct']} ({pct(s['x'])}) | {s['y_correct']} ({pct(s['y'])}) | "
                     f"{pp(s['diff'])} ({pp(s['ci95_bootstrap'][0])}, {pp(s['ci95_bootstrap'][1])}) | "
                     f"({pp(s['ci95_wald'][0])}, {pp(s['ci95_wald'][1])}) | {s['only_x']} / {s['only_y']} | "
                     f"{cpr.fmt_p(s['mcnemar_p'])} | {cpr.fmt_p(s['holm_p'])} | {'supported' if s['holm_p'] < 0.05 else 'not supported'} |")
        L.append("")
    L += ["## 5. The external reference model and each condition (descriptive)", "",
          "Questions both answer correctly, only Sol, only the condition. Different answering methods; no test.", "",
          "| aggregate | " + " | ".join(f"{lab}: both / Sol only / {lab} only" for lab in CONDITIONS) + " |",
          "|---|" + "---:|" * len(CONDITIONS)]
    for name in AGGREGATES:
        L.append(f"| {name} | " + " | ".join("{both} / {only_sol} / {only_model}".format(**a["sol_overlap"][lab][name]) for lab in CONDITIONS) + " |")

    so = list(SLOG_DIRS)
    L += ["", "## 6. SLOG (exact match of the generated logical form)", "",
          "| split | n | " + " | ".join(so) + " |", "|---|---:|" + "---:|" * len(so)]
    c = sl["conditions"]
    L.append("| test (all; the split SLOG calls in-distribution) | 4046 | " + " | ".join(f"{c[l]['test']['correct']} ({pct(c[l]['test']['exact_match'])})" for l in so) + " |")
    for t in sorted(c["B"]["test"]["by_record_type"]):
        tn = c["B"]["test"]["by_record_type"][t]["n"]
        L.append(f"| test: {t} | {tn} | " + " | ".join(str(c[l]["test"]["by_record_type"][t]["correct"]) for l in so) + " |")
    L.append("| gen (generalization split, all) | 17000 | " + " | ".join(f"{c[l]['gen']['correct']} ({pct(c[l]['gen']['exact_match'])})" for l in so) + " |")
    for t in sorted(c["B"]["gen"]["by_record_type"]):
        L.append(f"| gen: {t} | 1000 | " + " | ".join(str(c[l]["gen"]["by_record_type"][t]["correct"]) for l in so) + " |")
    lf_labs = [l for l in so if "lf" in c[l]["gen"]]
    if lf_labs:
        L += ["", "Logical-form metrics on the generalization split, where the evaluation wrote them beside the predictions:", "",
              "| metric | " + " | ".join(lf_labs) + " |", "|---|" + "---:|" * len(lf_labs)]
        for m in ("micro_f1", "micro_precision", "micro_recall", "structural_equivalence"):
            L.append(f"| {m} | " + " | ".join(pct(c[l]["gen"]["lf"][m]) for l in lf_labs) + " |")
    L += ["", "### Paired comparisons on SLOG", "",
          "Matched-pairs Wald interval; exact McNemar; Holm over the six pairs within one split.", "",
          "| split | Y vs X | n | X correct | Y correct | Y - X, pp (95% Wald) | X only / Y only | McNemar p | Holm p |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for split, fam in sl["paired"].items():
        for s in fam:
            L.append(f"| {split} | {s['y_label']} vs {s['x_label']} | {s['n']} | {s['x_correct']} | {s['y_correct']} | "
                     f"{pp(s['diff'])} ({pp(s['ci95_wald'][0])}, {pp(s['ci95_wald'][1])}) | {s['only_x']} / {s['only_y']} | "
                     f"{cpr.fmt_p(s['mcnemar_p'])} | {cpr.fmt_p(s['holm_p'])} |")

    L += ["", "## 7. Conditions D and E1: what the training runs were given", "",
          "| run | stream | updates | examples | records in the file | passes over the file | source tokens | target tokens | truncated inputs / targets | hours | peak GPU MB |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    names = {"S": "SLOG", "A": "analogy (corpus v2)", "I": "FIM"}
    for lab in ("D", "E1"):
        for k, s in tr[lab]["streams"].items():
            L.append(f"| {lab} | {names[k]} | {s['updates']:,} | {s['examples']:,} | {s['records']:,} | {s['epochs_exact']:.4f} | "
                     f"{s['src_tokens']:,} | {s['tgt_tokens']:,} | {s['truncated_sources']} / {s['truncated_targets']} | "
                     f"{s['seconds'] / 3600:.2f} | {s['gpu_peak_mb']:,} |")
    L += ["", "| run | pattern | cycles done / planned | total updates | stopped because | interruptions | wall-clock hours | final checkpoint | evaluated weights are the final weights | overlap check |",
          "|---|---|---:|---:|---|---:|---:|---|---|---|"]
    for lab in ("D", "E1"):
        t = tr[lab]
        L.append(f"| {lab} | `{t['pattern']}` | {t['cycles_done']} / {t['cycles_planned']} | {t['total_updates']:,} | {t['stop_reason']} | "
                 f"{t['resume_events']} | {t['wall_clock_hours']:.2f} | `{t['final_checkpoint']}` | "
                 f"{'yes' if t['final_weights_sha256'] == t['evaluated_weights_sha256'] else 'NO'} | "
                 f"{t['overlap_gate']['status']}, {t['overlap_gate']['prohibited_matches']} prohibited |")
    L += ["", "## 8. Conditions D and E1: validation during training (recorded, never used to choose anything)", ""]
    cols = [("analogy_val_loss", "analogy validation loss", "{:.4f}"), ("analogy_val_em", "analogy validation exact match", "{:.3f}"),
            ("fim_heldout_loss", "held-out FIM loss", "{:.4f}"), ("fim_heldout_em", "held-out FIM exact match", "{:.3f}"),
            ("slog_dev_loss", "SLOG dev loss", "{:.4f}"), ("slog_dev_subset_em", "SLOG dev subset exact match", "{:.3f}")]
    for lab in ("D", "E1"):
        L += [f"### {lab}", "", "| cycles | " + " | ".join(c_[1] for c_ in cols) + " |", "|---:|" + "---:|" * len(cols)]
        for cyc, v in tr[lab]["curves"].items():
            L.append(f"| {cyc} | " + " | ".join(f.format(v[k]) if v.get(k) is not None else "" for k, _n, f in cols) + " |")
        L.append("")
    L += ["### Analogy validation by source and task, final checkpoint", "",
          "Loss: teacher-forced cross-entropy per target token (before training -> final). Exact match only where the answer is unique.", "",
          "| group | examples | D loss | D exact match | E1 loss | E1 exact match |", "|---|---:|---:|---:|---:|---:|"]
    for g in tr["D"]["analogy_val_groups"]:
        row = [g, str(tr["D"]["analogy_val_groups"][g]["examples"])]
        for lab in ("D", "E1"):
            v = tr[lab]["analogy_val_groups"][g]
            row += [f"{v['loss_start']:.3f} -> {v['loss_final']:.3f}", f"{v['correct']} / {v['unique']}" if v["unique"] else ""]
        L.append("| " + " | ".join(row) + " |")
    L += ["", "## 9. The queue", "", "| job | status | started (UTC) | finished (UTC) | hours | attempts | exit code |", "|---|---|---|---|---:|---:|---:|"]
    for k, v in tr["queue"]["jobs"].items():
        L.append(f"| {k} | {v['status']} | {v['started_utc']} | {v['finished_utc']} | {v['hours']} | {v['attempts']} | {v['exit_code']} |")
    L += ["", "## 10. Inputs", "", "| file | sha256 |", "|---|---|"]
    for f, h in S["inputs"].items():
        L.append(f"| `{f}` | `{h}` |")
    path.write_text("\n".join(L) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-question", type=Path, required=True, help="tables/per_question.csv of the six-condition comparison")
    ap.add_argument("--analysis-run-id", required=True)
    ap.add_argument("--out-root", type=Path, default=ROOT / "results" / "analysis" / "full_program_report")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    out = args.out_root / args.analysis_run_id
    if out.exists():
        raise SystemExit(f"{out} exists; choose another --analysis-run-id (nothing is overwritten)")
    S = {"analysis_run_id": args.analysis_run_id, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
         "n_boot": args.n_boot, "seed": args.seed, "git": cam.git_state(),
         "analogy": analogy_part(args.per_question.resolve(), args.n_boot, args.seed), "slog": slog_part(),
         "training": training_part()}
    inputs = [args.per_question.resolve(), SOL, V2 / "S07500" / "analogy" / "analogy.headline.json"]
    inputs += [d / f"{s}.{k}" for d in SLOG_DIRS.values() for s in ("test", "gen") for k in ("summary.json", "predictions.jsonl")]
    inputs += [d / f for d in TRAIN.values() for f in ("run_summary.json", "history.json", "checkpoint_manifest.json")]
    inputs += [DE / "logs" / "queue_status.json"] + [d / "eval_record.analogy.json" for d in EVAL.values()]
    S["inputs"] = {rel(p): cpr.sha256_of(p) for p in inputs}
    out.mkdir(parents=True)
    (out / "summary.json").write_text(json.dumps(S, indent=1) + "\n")
    write_tables(out / "tables.md", S)
    sums = [f"{hashlib.sha256((out / f).read_bytes()).hexdigest()}  {f}" for f in ("summary.json", "tables.md")]
    (out / "checksums.sha256").write_text("\n".join(sums) + "\n")
    print(f"wrote {rel(out)}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
