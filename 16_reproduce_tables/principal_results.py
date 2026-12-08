#!/usr/bin/env python3
"""The principal results of the study: Conditions A, B, C, D and E.

    python3 16_reproduce_tables/principal_results.py                 check (default): regenerate everything in
                                                                     memory and compare it with the files of the repository
    python3 16_reproduce_tables/principal_results.py --out FOLDER    write the regenerated files to FOLDER instead
    python3 16_reproduce_tables/principal_results.py --write         rewrite the files of the repository (maintainer)

Nothing is rescored and no model is run.  The only inputs are the published text-free records in
15_results/records/, which are not changed:

  * the per-question table of the study's comparison (one row per question, and for each
    evaluated checkpoint the option chosen and its correctness under every scoring rule);
  * the SLOG outcomes (identifier and exact match) of each condition;
  * the outcomes of the external reference model;
  * the training and evaluation records of Conditions C, D and E.

The five conditions are columns of that table (COLUMNS below).  Condition C is the final checkpoint
of its training, at 10,000 SLOG updates: the column C_slog_fim_10000.  Condition E is the column
the records call E1.

Every statistic is computed by the study's own analysis programs, which are imported from
scripts/analysis/ and not modified:

  compare_paired_runs.py       paired bootstrap (2,000 resamples, seed 0), exact McNemar test, Holm
  compare_analogy_models.py    analyse(): scopes, benchmarks, macro-average, every scoring rule;
                               write_report(): the paired-comparison document
  full_program_report.py       analogy_part(), slog_part(), training_part(): aggregates, their
                               paired comparisons, SLOG, the training records of D and E

Those programs were written to read raw result files and fixed folders.  Here full_program_report
is pointed at the published records and at the five conditions by setting its module constants,
and compare_analogy_models.analyse() is given the per-question outcomes read back from the table.

Holm correction follows the rule of the study's analysis: over all pairs of the conditions compared,
within one aggregate or scope.  With five conditions that is 10 pairs, and for SLOG the three pairs
of the conditions trained on SLOG.

Written for the public release.  Standard library only; Python 3.11 or later.  About seven minutes.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True          # importing the study's programs must not write into the repository
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "analysis"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_analogy_models as cam    # noqa: E402
import compare_paired_runs as cpr       # noqa: E402
import full_program_report as fpr       # noqa: E402

REC = REPO / "15_results" / "records"
EXP = REC / "experiments"
SIX = REC / "analysis" / "full_program_analogy_comparison" / "2026-12-06_six_conditions"
PER_QUESTION = SIX / "tables" / "per_question.csv"
V1 = EXP / "slog_fim_convergence_v1"
V2 = EXP / "slog_fim_convergence_v2" / "evaluations" / "interleaved_continuation_lr1e-4_seed42"
DE = EXP / "analogy_conditions_d_e"
C_RECORD = EXP / "slog_fim_convergence_v2" / "summary_report" / "continuation_record.json"
C_EVAL = V2 / "S10000"
RUN_ID = "principal_A_to_E"

# Public label -> column prefix in the per-question table.
COLUMNS = {"A": "A_pretrained", "B": "B_slog", "C": "C_slog_fim_10000", "D": "D_analogy_fim", "E": "E1_slog_analogy_fim"}
# Public label -> (column prefix, training, updates SLOG / analogy / FIM, checkpoint evaluated).
CONDITIONS = {
    "A": (COLUMNS["A"], "none: pretrained FLAN-T5-large", (0, 0, 0), "the released weights"),
    "B": (COLUMNS["B"], "SLOG", (5000, 0, 0), "chosen by early stopping on SLOG development loss"),
    "C": (COLUMNS["C"], "SLOG + FIM, 4:1", (10000, 0, 2499), "final checkpoint of a fixed length (10,000 SLOG updates)"),
    "D": (COLUMNS["D"], "analogy + FIM, 2:1", (0, 2500, 1250), "final checkpoint of a fixed budget"),
    "E": (COLUMNS["E"], "SLOG + analogy + FIM, 4:2:1", (5000, 2500, 1250), "final checkpoint of a fixed budget"),
}
SLOG_DIRS = {
    "A": EXP / "pretrained_baseline" / "flan_t5_large" / "2026-12-02_slog_zero_shot" / "evaluations" / "semantic_parsing" / "slog",
    "B": V1 / "slog_no_fim_early_stopping" / "evaluations" / "semantic_parsing" / "slog",
    "C": C_EVAL / "slog",
    "D": DE / "evaluations" / "condition_d_lr1e-4_seed42" / "final" / "slog",
    "E": DE / "evaluations" / "condition_e1_lr1e-4_seed42" / "final" / "slog",
}
# Y, X: every pair of the conditions that were trained on SLOG.
SLOG_PAIRS = [("C", "B"), ("E", "B"), ("E", "C")]
TRAIN = {"D": DE / "training" / "condition_d_lr1e-4_seed42", "E": DE / "training" / "condition_e1_lr1e-4_seed42"}
EVAL = {"D": DE / "evaluations" / "condition_d_lr1e-4_seed42" / "final",
        "E": DE / "evaluations" / "condition_e1_lr1e-4_seed42" / "final"}

# Where the generated files go, relative to the repository.
DOCS = {"tables": "15_results/tables.md", "paired": "15_results/paired_comparisons.md"}
DATA = "15_results/principal"

pct, pp, fmt_p = cpr.pct, cpr.pp, cpr.fmt_p
ALPHA = cpr.ALPHA


def rel(p: Path) -> str:
    return p.relative_to(REPO).as_posix()


def supported(p) -> str:
    return "supported" if p < ALPHA else "not supported"


# --------------------------------------------------------------------------- #
# The study's programs, pointed at the published records and the five conditions
# --------------------------------------------------------------------------- #

def configure() -> None:
    """Set the module constants of full_program_report.py.  Its functions read them when called."""
    fpr.ROOT, fpr.RES, fpr.V1, fpr.V2, fpr.DE = REPO, EXP, V1, V2, DE
    fpr.ZS, fpr.SOL = SLOG_DIRS["A"], EXP / "external_reference_gpt_6_1_sol" / "predictions.main.jsonl"
    fpr.CONDITIONS, fpr.SLOG_DIRS, fpr.SLOG_PAIRS, fpr.TRAIN, fpr.EVAL = CONDITIONS, SLOG_DIRS, SLOG_PAIRS, TRAIN, EVAL


def read_table() -> list:
    with PER_QUESTION.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def models_from_table(rows: list, columns: dict) -> tuple:
    """label -> {question id: record}, in the form compare_analogy_models.analyse() reads.

    The table gives, for each checkpoint, the option chosen under the question's headline rule and
    the correctness under every rule.  analyse() uses the chosen option only under the headline rule
    (to count agreement with the reference model); under the other rules it uses correctness alone.
    So a record is rebuilt with the true chosen option under the headline rule and, under the other
    rules, the gold option when the answer was correct and another option when it was not."""
    models = {lab: {} for lab in columns}
    for r in rows:
        answer, k = int(r["answer"]), int(r["n_options"])
        for lab, col in columns.items():
            pred = {}
            for m in cpr.METHODS:
                v = r[f"{col}_correct_{m}"]
                if v != "":
                    pred[m] = answer if v == "1" else (answer + 1) % k
            pred[r["rule"]] = int(r[f"{col}_pred"])
            if int(pred[r["rule"]] == answer) != int(r[f"{col}_correct"]) or r[f"{col}_correct_{r['rule']}"] != r[f"{col}_correct"]:
                raise SystemExit(f"{r['id']}, {col}: the table is inconsistent")
            models[lab][r["id"]] = {"id": r["id"], "benchmark": r["benchmark"], "kind": r["kind"],
                                    "category": r["category"] or None, "n_options": k, "answer": answer, "pred": pred}
    return models, [r["id"] for r in rows]


def comparison(rows: list, columns: dict, reference: str, run_id: str, frozen: dict) -> tuple:
    """Run compare_analogy_models.analyse() on the chosen columns.  Returns (summary, tables): the
    summary has the layout of the program's summary.json, the tables the rows of its four CSV files.
    What the program reads from the raw files and the table does not hold (file names and checksums,
    recorded settings, the alignment of question ids) is taken from the summary of 2026-12-06."""
    labels = list(columns)
    al = frozen["alignment"]
    if not (al["ids_in_any_model"] == al["ids_in_every_model"] == al["usable_common_ids"] == len(rows)
            and al["ids_with_disagreeing_item_fields"] == 0 and not any(al["missing_per_model"].values())):
        raise SystemExit("the comparison of 2026-12-06 did not use the same questions for every checkpoint")
    models, ids = models_from_table(rows, columns)
    pairs = [(labels[j], labels[i]) for i in range(len(labels)) for j in range(i + 1, len(labels))]
    analysis = cam.analyse(models, ids, pairs, reference, frozen["control_rule"], frozen["n_boot"], frozen["seed"])
    ids_used, rules, flags = analysis.pop("ids_used"), analysis.pop("rules"), analysis.pop("flags")
    if ids_used != ids or any(rules[r["id"]] != r["rule"] for r in rows):
        raise SystemExit("the questions or rules used differ from those of the table")
    settings = {lab: frozen["settings"][col] for lab, col in columns.items()}
    summary = {"analysis_id": frozen["analysis_id"], "analysis_run_id": run_id, "models": labels,
               "pairs": [list(p) for p in pairs], "reference": reference, "control_rule": frozen["control_rule"],
               "headline_rule_by_kind": cam.PRIMARY, "control_benchmarks": list(cam.CONTROL), "n_boot": frozen["n_boot"],
               "seed": frozen["seed"], "alpha": cam.ALPHA,
               "inputs": {lab: frozen["inputs"][col] for lab, col in columns.items()},
               "alignment": {**al, **{k: {lab: al[k][col] for lab, col in columns.items()}
                                      for k in ("missing_per_model", "missing_examples", "missing_by_benchmark")}},
               "settings": settings,
               "run_settings_identical": {f: all(settings[lab][f] == settings[labels[0]][f] for lab in labels)
                                          for f in cam.RUN_FIELDS},
               "analysis": analysis, "interpretation_limits": frozen["interpretation_limits"]}

    # The four tables, row for row as compare_analogy_models.main() writes them.
    first = models[labels[0]]
    per_q = []
    for i in ids_used:
        r = first[i]
        row = {"id": i, "benchmark": r["benchmark"], "group": cam.group_of(r["benchmark"]), "kind": r["kind"],
               "category": r.get("category"), "n_options": r["n_options"], "answer": r["answer"], "rule": rules[i]}
        for lab in labels:
            row[f"{lab}_pred"] = models[lab][i]["pred"].get(rules[i])
            row[f"{lab}_correct"] = flags[lab][i]
        for lab in labels:
            for m in cam.METHODS:
                row[f"{lab}_correct_{m}"] = cam.correct(models[lab][i], m)
        per_q.append(row)
    acc = analysis["accuracy"]
    accuracy = []
    for s in ("analogy", "control", "combined"):
        for lab in labels:
            accuracy.append({"scope": s, "benchmark": "ALL", "group": s, "rule": "per question", "model": lab, **acc["by_scope"][s][lab]})
    for b, v in acc["by_benchmark"].items():
        for lab in labels:
            accuracy.append({"scope": "benchmark", "benchmark": b, "group": v["group"], "rule": v["rule"], "model": lab, **v[lab]})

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
    by_scope = [flat({"y": c["y"], "x": c["x"], "scope": s}, c["by_scope"][s],
                     {"p_holm_across_comparisons": c["by_scope"][s].get("p_holm_across_comparisons")})
                for c in analysis["comparisons"] for s in ("analogy", "control", "combined")]
    by_bench = [flat({"y": c["y"], "x": c["x"], "benchmark": b, "group": v["group"]}, v,
                     {"p_holm_within_comparison": v.get("p_holm_within_comparison"),
                      "p_holm_all_comparisons_and_benchmarks": v.get("p_holm_all_comparisons_and_benchmarks")})
                for c in analysis["comparisons"] for b, v in c["by_benchmark"].items()]
    return summary, {"per_question": per_q, "accuracy_by_model": accuracy, "pairwise_by_scope": by_scope,
                     "pairwise_by_benchmark": by_bench}


def csv_text(rows: list) -> str:
    """The bytes compare_paired_runs.write_csv() writes."""
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def report_text(summary: dict) -> str:
    """The document compare_analogy_models.write_report() writes."""
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "report.md"
        cam.write_report(p, summary)
        return p.read_text(encoding="utf-8")


def condition_c_record() -> dict:
    """What the records say about the training of Condition C and about the checkpoint evaluated."""
    rec = json.loads(C_RECORD.read_text(encoding="utf-8"))
    cont, man = rec["continuation"], rec["checkpoint_manifest"]
    run = cont["run_summary"]
    final = run["checkpoints"][run["final_checkpoint"]]
    best = run["checkpoints"]["best"]
    ev = {t: json.loads((C_EVAL / f"eval_record.{t}.json").read_text(encoding="utf-8")) for t in ("analogy", "slog")}
    out = {
        "run_id": run["run_id"], "parent_run": cont["resume_events"][0]["parent_run"],
        "seed": run["seed"], "learning_rate": run["learning_rate"], "stop_reason": run["stop_reason"],
        "semantic_updates": run["semantic_updates"], "fim_updates": run["fim_updates"], "total_updates": run["total_updates"],
        "finished": run["finished"], "final_checkpoint": run["final_checkpoint"], "final_checkpoint_kind": final["kind"],
        "final_weights_sha256": final["weights_sha256"], "final_dev_loss": final["dev_loss"],
        "final_checkpoint_created": final["created_utc"],
        "state_after_last_update_weights_sha256": run["checkpoints"]["resume"]["weights_sha256"],
        "archive_copy_verified": man["checkpoints"][run["final_checkpoint"]]["verified"],
        "evaluations": {t: {"label": e["label"], "weights_sha256": e["weights_sha256"], "started": e["started_utc"],
                            "finished": e["finished_utc"], "exit_code": e["exit_code"], "item_limit": e["smoke_limit"],
                            "semantic_updates": e["checkpoint_meta"]["semantic_updates"]} for t, e in ev.items()},
        "lowest_dev_loss": {"semantic_updates": best["semantic_updates"], "dev_loss": best["dev_loss"],
                            "weights_sha256": best["weights_sha256"]},
        "early_stopping_enforced_at_the_end": run["early_stopping_enforced"],
        "early_stopping_rule_first_met_at": run["early_stopping_rule_first_met_at"],
        "policy_changes": [{k: p[k] for k in ("utc", "at_semantic_updates", "early_stopping_enforced", "max_semantic_updates")}
                           for p in cont["policy_changes"]],
        "restorations": [{k: e[k] for k in ("utc", "kind", "semantic_updates", "total_updates", "dev_loss_recomputed",
                                            "dev_loss_recorded", "weights_sha256")} for e in cont["resume_events"]],
        "validation": [{"semantic_updates": e["semantic_updates"], "fim_updates": e["fim_updates"], "slog_dev_loss": e["dev_loss"],
                        "slog_dev_subset_correct": e["slog_dev_subset"]["exact_match_correct"],
                        "slog_dev_subset_n": e["slog_dev_subset"]["n"], "fim_heldout_loss": e["fim_heldout"]["loss"],
                        "fim_heldout_correct": e["fim_heldout"]["exact_match_correct"], "fim_heldout_n": e["fim_heldout"]["n"]}
                       for e in cont["extra_validation"]],
        # SLOG development loss at every check of the whole run, from the first update of stage 1
        "slog_dev_loss_history": [[e["semantic_updates"], e.get("dev_loss_exact", e["dev_loss"])] for e in cont["validation"]],
    }
    last = cont["extra_validation"][-1]
    out["fim_heldout_final"] = {"n": last["fim_heldout"]["n"], "correct": last["fim_heldout"]["exact_match_correct"],
                                "loss": last["fim_heldout"]["loss"], "per_submix": last["fim_heldout"]["per_submix"]}
    # The checks the principal comparison rests on.
    s_, a_, i_ = CONDITIONS["C"][2]
    assert (out["semantic_updates"], 0, out["fim_updates"]) == (s_, a_, i_) == (last["semantic_updates"], 0, last["fim_updates"])
    assert out["final_checkpoint_kind"] == "milestone" and final["semantic_updates"] == s_
    for t, e in out["evaluations"].items():
        assert e["weights_sha256"] == out["final_weights_sha256"] and e["semantic_updates"] == s_, t
        assert e["exit_code"] == 0 and e["item_limit"] is None, t
    assert out["state_after_last_update_weights_sha256"] == out["final_weights_sha256"]
    assert out["lowest_dev_loss"]["weights_sha256"] != out["final_weights_sha256"]
    return out


def compute() -> dict:
    """Every number of the principal results, as one JSON-serializable object."""
    configure()
    rows = read_table()
    frozen = json.loads((SIX / "summary.json").read_text(encoding="utf-8"))
    n_boot, seed = frozen["n_boot"], frozen["seed"]
    print(f"aggregates and their paired comparisons ({len(rows)} questions, {n_boot} resamples, seed {seed}) ...", flush=True)
    analogy = fpr.analogy_part(PER_QUESTION, n_boot, seed)
    for part in ("counts", "aggregates"):       # the study's function also reads an intermediate checkpoint; not used here
        analogy[part].pop("C@7500")
    print("SLOG ...", flush=True)
    slog = fpr.slog_part()
    training = fpr.training_part()
    training.pop("queue")
    print("scopes, benchmarks and scoring rules, every pair of conditions ...", flush=True)
    summary, tables = comparison(rows, COLUMNS, "A", RUN_ID, frozen)
    # the two programs must agree where they compute the same thing
    by_pair = {(c["y"], c["x"]): c for c in summary["analysis"]["comparisons"]}
    for name, scope in (("all eight analogy benchmarks", "analogy"), ("controls (PIQA, COPA)", "control")):
        for s in analogy["paired"][name]:
            t = by_pair[s["y_label"], s["x_label"]]["by_scope"][scope]
            assert all(s[k] == t[k] for k in ("n", "diff", "ci95_bootstrap", "ci95_wald", "mcnemar_p")), (name, s["y_label"], s["x_label"])
            assert s["holm_p"] == t["p_holm_across_comparisons"]
    inputs = [PER_QUESTION, SIX / "summary.json", fpr.SOL]
    inputs += [d / f"{s}.{k}" for d in SLOG_DIRS.values() for s in ("test", "gen") for k in ("summary.json", "predictions.jsonl")]
    inputs += [C_RECORD] + [C_EVAL / f"eval_record.{t}.json" for t in ("analogy", "slog")]
    inputs += [d / f for d in TRAIN.values() for f in ("run_summary.json", "history.json", "checkpoint_manifest.json")]
    inputs += [d / "eval_record.analogy.json" for d in EVAL.values()]
    code = [REPO / "scripts" / "analysis" / f for f in ("compare_paired_runs.py", "compare_analogy_models.py", "full_program_report.py")]
    S = {"what": "Principal results, Conditions A to E. Written by 16_reproduce_tables/principal_results.py from 15_results/records/.",
         "n_boot": n_boot, "seed": seed, "alpha": ALPHA, "analysis_programs_sha256": {rel(p): cpr.sha256_of(p) for p in code},
         "conditions": {lab: {"column_in_per_question_table": col, "training": desc, "slog_updates": u[0], "analogy_updates": u[1],
                              "fim_updates": u[2], "checkpoint_evaluated": how} for lab, (col, desc, u, how) in CONDITIONS.items()},
         "analogy": analogy, "slog": slog, "condition_c": condition_c_record(), "training": training,
         "comparison": summary, "inputs": {rel(p): cpr.sha256_of(p) for p in inputs}}
    S = json.loads(json.dumps(S))               # the documents are rendered from the JSON form
    return {"summary": S, "tables": tables}


# --------------------------------------------------------------------------- #
# Documents                                                                     #
# --------------------------------------------------------------------------- #

ANALOGY, CONTROLS, AGGREGATES = fpr.ANALOGY, fpr.CONTROLS, fpr.AGGREGATES
ORDER = list(CONDITIONS) + ["Sol"]


def render_tables(S: dict) -> str:
    a, sl, tr, c_ = S["analogy"], S["slog"], S["training"], S["condition_c"]
    n = a["n"]
    labs = list(CONDITIONS)
    n_pairs = len(a["paired"]["SCAN"])
    L = ["# Tables: Conditions A to E", "",
         "Written by `16_reproduce_tables/principal_results.py` from the published records in `15_results/records/`, with the "
         "study's analysis programs (`scripts/analysis/`). Nothing was rescored; correctness is read from the result files. "
         "`./16_reproduce_tables/run.sh` regenerates this file and compares.", "",
         "## 1. Conditions", "",
         "| Condition | Training | SLOG updates | Analogy updates | FIM updates | Checkpoint evaluated |", "|---|---|---:|---:|---:|---|"]
    for lab, v in S["conditions"].items():
        L.append(f"| {lab} | {v['training']} | {v['slog_updates']:,} | {v['analogy_updates']:,} | {v['fim_updates']:,} | {v['checkpoint_evaluated']} |")
    L += ["| Sol | GPT-6.1-Sol, external reference; names an option in text, one question to a request | | | | not a FLAN-T5 condition |", "",
          "Every update is 16 examples. All fine-tuned conditions start from the pretrained model, seed 42, "
          "Adafactor at 1e-4, and each is one training run. Condition C was trained in two stages (section 7.1).", "",
          "## 2. Accuracy by benchmark (headline rule; correct (%))", "",
          "| Benchmark | n | " + " | ".join(ORDER) + " |", "|---|---:|" + "---:|" * len(ORDER)]
    for b in ANALOGY + CONTROLS:
        L.append(f"| {b} | {n[b]} | " + " | ".join(f"{a['counts'][lab][b]} ({100 * a['counts'][lab][b] / n[b]:.2f})" for lab in ORDER) + " |")
    L += ["", "## 3. Aggregates", "", "Micro: questions pooled. Macro: unweighted mean of the benchmark accuracies.", ""]
    for kind in ("micro", "macro"):
        L += [f"### 3.{1 if kind == 'micro' else 2} {kind.capitalize()}-average (%)", "",
              "| Aggregate | n | " + " | ".join(ORDER) + " |", "|---|---:|" + "---:|" * len(ORDER)]
        for name in AGGREGATES:
            g = {lab: a["aggregates"][lab][name] for lab in ORDER}
            if kind == "micro":
                L.append(f"| {name} | {g['A']['n']} | " + " | ".join(f"{g[lab]['correct']} ({pct(g[lab]['micro'])})" for lab in ORDER) + " |")
            else:
                L.append(f"| {name} | {g['A']['n']} | " + " | ".join(pct(g[lab]["macro"]) for lab in ORDER) + " |")
        L.append("")
    L += ["## 4. Paired comparisons on the aggregates", "",
          "Y - X in percentage points on the same questions; 95% paired-bootstrap interval "
          f"({S['n_boot']} resamples, seed {S['seed']}); matched-pairs Wald interval as a cross-check; exact McNemar test; "
          f"Holm correction over the {n_pairs} pairs of conditions within one aggregate. Sol is not part of these tests.", ""]
    for name, fam in a["paired"].items():
        L += [f"### {name}", "",
              "| Y vs X | n | X correct (%) | Y correct (%) | Y - X, pp (95% bootstrap) | 95% Wald | X only / Y only | McNemar p | Holm p | |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
        for s in fam:
            L.append(f"| {s['y_label']} vs {s['x_label']} | {s['n']} | {s['x_correct']} ({pct(s['x'])}) | {s['y_correct']} ({pct(s['y'])}) | "
                     f"{pp(s['diff'])} ({pp(s['ci95_bootstrap'][0])}, {pp(s['ci95_bootstrap'][1])}) | "
                     f"({pp(s['ci95_wald'][0])}, {pp(s['ci95_wald'][1])}) | {s['only_x']} / {s['only_y']} | "
                     f"{fmt_p(s['mcnemar_p'])} | {fmt_p(s['holm_p'])} | {supported(s['holm_p'])} |")
        L.append("")
    L += ["## 5. The external reference model and each condition (descriptive)", "",
          "Questions both answer correctly, only Sol, only the condition. Different answering methods; no test.", "",
          "| Aggregate | " + " | ".join(f"{lab}: both / Sol only / {lab} only" for lab in labs) + " |",
          "|---|" + "---:|" * len(labs)]
    for name in AGGREGATES:
        L.append(f"| {name} | " + " | ".join("{both} / {only_sol} / {only_model}".format(**a["sol_overlap"][lab][name]) for lab in labs) + " |")

    c = sl["conditions"]
    so = list(c)
    L += ["", "## 6. SLOG (exact match of the generated logical form)", "",
          "| Split | n | " + " | ".join(so) + " |", "|---|---:|" + "---:|" * len(so)]
    L.append(f"| test (all; the split SLOG calls in-distribution) | {c['B']['test']['n']} | " + " | ".join(f"{c[l]['test']['correct']} ({pct(c[l]['test']['exact_match'])})" for l in so) + " |")
    for t in sorted(c["B"]["test"]["by_record_type"]):
        tn = c["B"]["test"]["by_record_type"][t]["n"]
        L.append(f"| test: {t} | {tn} | " + " | ".join(str(c[l]["test"]["by_record_type"][t]["correct"]) for l in so) + " |")
    L.append(f"| gen (generalization split, all) | {c['B']['gen']['n']} | " + " | ".join(f"{c[l]['gen']['correct']} ({pct(c[l]['gen']['exact_match'])})" for l in so) + " |")
    for t in sorted(c["B"]["gen"]["by_record_type"]):
        tn = c["B"]["gen"]["by_record_type"][t]["n"]
        L.append(f"| gen: {t} | {tn} | " + " | ".join(str(c[l]["gen"]["by_record_type"][t]["correct"]) for l in so) + " |")
    lf_labs = [l for l in so if "lf" in c[l]["gen"]]
    if lf_labs:
        L += ["", "Logical-form metrics on the generalization split, where the evaluation wrote them beside the predictions:", "",
              "| Metric | " + " | ".join(lf_labs) + " |", "|---|" + "---:|" * len(lf_labs)]
        for m in ("micro_f1", "micro_precision", "micro_recall", "structural_equivalence"):
            L.append(f"| {m} | " + " | ".join(pct(c[l]["gen"]["lf"][m]) for l in lf_labs) + " |")
    L += ["", "### Paired comparisons on SLOG", "",
          f"The conditions trained on SLOG. Matched-pairs Wald interval; exact McNemar; Holm over the {len(sl['paired']['test'])} pairs within one split.", "",
          "| Split | Y vs X | n | X correct | Y correct | Y - X, pp (95% Wald) | X only / Y only | McNemar p | Holm p | |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for split, fam in sl["paired"].items():
        for s in fam:
            L.append(f"| {split} | {s['y_label']} vs {s['x_label']} | {s['n']} | {s['x_correct']} | {s['y_correct']} | "
                     f"{pp(s['diff'])} ({pp(s['ci95_wald'][0])}, {pp(s['ci95_wald'][1])}) | {s['only_x']} / {s['only_y']} | "
                     f"{fmt_p(s['mcnemar_p'])} | {fmt_p(s['holm_p'])} | {supported(s['holm_p'])} |")

    ev = c_["evaluations"]
    L += ["", "## 7. Training records", "", "### 7.1 Condition C", "",
          "One training run in two stages. Stage 2 restored the saved state of stage 1 and continued it.", "",
          "| Item | Record |", "|---|---|",
          f"| Stage 1 | run `{c_['parent_run']}`: from the pretrained model to 5,000 SLOG updates |",
          f"| Stage 2 | run `{c_['run_id']}`: from the state of stage 1 at 5,000 SLOG updates to {c_['semantic_updates']:,} |"]
    for k, e in enumerate(c_["restorations"], 1):
        src = "the saved state of stage 1" if e["kind"] == "parent" else "the saved state of stage 2 itself"
        recorded = f"{e['dev_loss_recorded']:.9f}".rstrip("0")
        L.append(f"| Restoration {k} | {e['utc']}, at {e['semantic_updates']:,} SLOG updates ({e['total_updates']:,} updates in all), from {src}. "
                 f"SLOG development loss recomputed before the first update: {e['dev_loss_recomputed']:.9f}; recorded when the state was saved: "
                 f"{recorded}. Weights `{e['weights_sha256']}` |")
    for p in c_["policy_changes"]:
        L.append(f"| Stopping rule | Early stopping on SLOG development loss was enforced up to {p['at_semantic_updates']:,} SLOG updates and did not "
                 f"trigger. From {p['at_semantic_updates']:,} on ({p['utc']}) it was computed and recorded and not enforced, and the length was fixed "
                 f"at {p['max_semantic_updates']['after']:,} SLOG updates. The rule was first met at {c_['early_stopping_rule_first_met_at']:,} |")
    L += [f"| End of training | {c_['semantic_updates']:,} SLOG and {c_['fim_updates']:,} FIM updates, {c_['total_updates']:,} in all; "
          f"stop reason `{c_['stop_reason']}`; finished {c_['finished']} |",
          f"| Final checkpoint | `{c_['final_checkpoint']}`, saved {c_['final_checkpoint_created']}; weights `{c_['final_weights_sha256']}`; "
          f"SLOG development loss {c_['final_dev_loss']:.6f}; copy in the study's archive verified by checksum: {'yes' if c_['archive_copy_verified'] else 'no'} |",
          "| Evaluated weights are the final weights | "
          + "; ".join(f"{name}: {'yes' if ev[t]['weights_sha256'] == c_['final_weights_sha256'] else 'NO'} ({ev[t]['started']} to {ev[t]['finished']})"
                      for t, name in (("analogy", "analogy benchmarks and controls"), ("slog", "SLOG"))) + " |",
          f"| Lowest SLOG development loss of the run | {c_['lowest_dev_loss']['dev_loss']:.6f} at {c_['lowest_dev_loss']['semantic_updates']:,} SLOG updates "
          f"(weights `{c_['lowest_dev_loss']['weights_sha256'][:12]}…`). That checkpoint is not the one evaluated |"]
    L += ["", "### 7.2 Conditions D and E: what the training runs were given", "",
          "| Run | Stream | Updates | Examples | Records in the file | Passes over the file | Source tokens | Target tokens | Truncated inputs / targets | Hours | Peak GPU MB |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    names = {"S": "SLOG", "A": "analogy (corpus v2)", "I": "FIM"}
    for lab in TRAIN:
        for k, s in tr[lab]["streams"].items():
            L.append(f"| {lab} | {names[k]} | {s['updates']:,} | {s['examples']:,} | {s['records']:,} | {s['epochs_exact']:.4f} | "
                     f"{s['src_tokens']:,} | {s['tgt_tokens']:,} | {s['truncated_sources']} / {s['truncated_targets']} | "
                     f"{s['seconds'] / 3600:.2f} | {s['gpu_peak_mb']:,} |")
    L += ["", "| Run | Pattern | Cycles done / planned | Total updates | Stopped because | Interruptions | Wall-clock hours | Final checkpoint | Evaluated weights are the final weights | Overlap check |",
          "|---|---|---:|---:|---|---:|---:|---|---|---|"]
    for lab in TRAIN:
        t = tr[lab]
        L.append(f"| {lab} | `{t['pattern']}` | {t['cycles_done']} / {t['cycles_planned']} | {t['total_updates']:,} | {t['stop_reason']} | "
                 f"{t['resume_events']} | {t['wall_clock_hours']:.2f} | `{t['final_checkpoint']}` | "
                 f"{'yes' if t['final_weights_sha256'] == t['evaluated_weights_sha256'] else 'NO'} | "
                 f"{t['overlap_gate']['status']}, {t['overlap_gate']['prohibited_matches']} prohibited |")
    L += ["", "## 8. Validation during training (recorded, never used to choose anything)", "",
          "### C, from the end of stage 1", "",
          "| SLOG updates | FIM updates | SLOG dev loss | SLOG dev subset exact match | Held-out FIM loss | Held-out FIM exact match |",
          "|---:|---:|---:|---:|---:|---:|"]
    for v in c_["validation"]:
        L.append(f"| {v['semantic_updates']:,} | {v['fim_updates']:,} | {v['slog_dev_loss']:.6f} | "
                 f"{v['slog_dev_subset_correct'] / v['slog_dev_subset_n']:.3f} | {v['fim_heldout_loss']:.4f} | "
                 f"{v['fim_heldout_correct'] / v['fim_heldout_n']:.3f} |")
    L.append("")
    cols = [("analogy_val_loss", "Analogy validation loss", "{:.4f}"), ("analogy_val_em", "Analogy validation exact match", "{:.3f}"),
            ("fim_heldout_loss", "Held-out FIM loss", "{:.4f}"), ("fim_heldout_em", "Held-out FIM exact match", "{:.3f}"),
            ("slog_dev_loss", "SLOG dev loss", "{:.4f}"), ("slog_dev_subset_em", "SLOG dev subset exact match", "{:.3f}")]
    for lab in TRAIN:
        L += [f"### {lab}", "", "| Cycles | " + " | ".join(x[1] for x in cols) + " |", "|---:|" + "---:|" * len(cols)]
        for cyc, v in tr[lab]["curves"].items():
            L.append(f"| {cyc} | " + " | ".join(f.format(v[k]) if v.get(k) is not None else "" for k, _n, f in cols) + " |")
        L.append("")
    fim = {"C": c_["fim_heldout_final"], **{lab: tr[lab]["fim_heldout_final"] for lab in TRAIN}}
    L += ["### Held-out FIM at the evaluated checkpoints", "",
          "The same 200 held-out instruction examples in the three conditions trained with FIM; exact match.", "",
          "| Condition | Correct / n | " + " | ".join(sorted(fim["C"]["per_submix"])) + " |", "|---|---:|" + "---:|" * len(fim["C"]["per_submix"])]
    for lab, v in fim.items():
        L.append(f"| {lab} | {v['correct']} / {v['n']} | " + " | ".join(f"{v['per_submix'][k]['correct']} / {v['per_submix'][k]['n']}" for k in sorted(v["per_submix"])) + " |")
    L += ["", "### Analogy validation by source and task, final checkpoints of D and E", "",
          "Loss: teacher-forced cross-entropy per target token (before training -> final). Exact match only where the answer is unique.", "",
          "| Group | Examples | D loss | D exact match | E loss | E exact match |", "|---|---:|---:|---:|---:|---:|"]
    for g in tr["D"]["analogy_val_groups"]:
        row = [g, str(tr["D"]["analogy_val_groups"][g]["examples"])]
        for lab in TRAIN:
            v = tr[lab]["analogy_val_groups"][g]
            row += [f"{v['loss_start']:.3f} -> {v['loss_final']:.3f}", f"{v['correct']} / {v['unique']}" if v["unique"] else ""]
        L.append("| " + " | ".join(row) + " |")
    L += ["", "## 9. Inputs", "",
          "The published records this file was computed from. The SLOG and reference-model files are reduced copies without "
          "benchmark text.", "", "| File | SHA-256 |", "|---|---|"]
    for f, h in S["inputs"].items():
        L.append(f"| `{f}` | `{h}` |")
    return "\n".join(L) + "\n"


def render_paired(S: dict) -> str:
    text = report_text(S["comparison"])
    title, _blank, first, rest = text.split("\n", 3)
    assert title.startswith("# Analogy-only and control-only comparison of 5 models") and first.startswith("Analysis run `"), title
    col = ", ".join(f"{lab} is `{c}`" for lab, c in COLUMNS.items())
    head = ["# Paired comparisons of Conditions A to E, by scope, by benchmark and by scoring rule", "",
            "Written by `16_reproduce_tables/principal_results.py` with the functions `analyse` and `write_report` of the study's "
            "comparison program, `scripts/analysis/compare_analogy_models.py`, from the per-question table of the study's "
            "analysis run `2026-12-06_six_conditions` (`15_results/records/`). Nothing was rescored. "
            f"Columns of that table: {col}. Condition C is the final checkpoint of its training, at 10,000 SLOG updates. "
            "The files named in section 1 are the study's raw result files, which hold the text of the questions and are not "
            "distributed; the paths are those of the study's working folder."]
    return "\n".join(head) + "\n" + rest


# --------------------------------------------------------------------------- #
# Machine-readable tables                                                       #
# --------------------------------------------------------------------------- #

def name_pairs(study_rows: list, comparisons: list, rows_of) -> list:
    """The rows of one of the study's two pairwise tables, with the pair named.

    compare_analogy_models.py writes these tables with the two accuracies in the columns called y
    and x, where the labels of the pair were meant to be, so that no row says which conditions it
    compares.  Here y and x are the labels and the
    accuracies are in columns of their own; every other column is the study's, value for value."""
    it = iter(study_rows)
    out = []
    for c in comparisons:
        for _ in range(rows_of(c)):
            r = next(it)
            if "n" not in r:
                raise SystemExit("a pairwise row without data")
            row = {"y": c["y"], "x": c["x"]}
            for k, v in r.items():
                if k in ("y", "x"):
                    continue
                row[k] = v
                if k == "y_correct":
                    row["x_accuracy"], row["y_accuracy"] = r["x"], r["y"]
            out.append(row)
    if next(it, None) is not None:
        raise SystemExit("pairwise rows left over")
    return out


def data_files(S: dict, tables: dict) -> dict:
    a, sl = S["analogy"], S["slog"]
    comparisons = S["comparison"]["analysis"]["comparisons"]
    out = {"summary.json": json.dumps(S, indent=1) + "\n",
           "per_question.csv": csv_text(tables["per_question"]),
           "accuracy_by_condition.csv": csv_text(tables["accuracy_by_model"]),
           "pairwise_by_scope.csv": csv_text(name_pairs(tables["pairwise_by_scope"], comparisons, lambda c: 3)),
           "pairwise_by_benchmark.csv": csv_text(name_pairs(tables["pairwise_by_benchmark"], comparisons,
                                                            lambda c: len(c["by_benchmark"])))}
    rows = []
    for lab in ORDER:
        for name, g in a["aggregates"][lab].items():
            rows.append({"condition": lab, "aggregate": name, "n": g["n"], "correct": g["correct"],
                         "micro": round(g["micro"], 6), "macro": round(g["macro"], 6)})
    out["aggregates.csv"] = csv_text(rows)
    rows = []
    for name, fam in a["paired"].items():
        for s in fam:
            rows.append({"aggregate": name, "y": s["y_label"], "x": s["x_label"], "n": s["n"], "x_correct": s["x_correct"],
                         "y_correct": s["y_correct"], "diff": round(s["diff"], 6),
                         "ci95_bootstrap_lo": round(s["ci95_bootstrap"][0], 6), "ci95_bootstrap_hi": round(s["ci95_bootstrap"][1], 6),
                         "ci95_wald_lo": round(s["ci95_wald"][0], 6), "ci95_wald_hi": round(s["ci95_wald"][1], 6),
                         "only_x": s["only_x"], "only_y": s["only_y"], "mcnemar_p": s["mcnemar_p"], "holm_p": s["holm_p"],
                         "supported": int(s["holm_p"] < ALPHA)})
    out["pairwise_by_aggregate.csv"] = csv_text(rows)
    rows = []
    for c in S["comparison"]["analysis"]["comparisons"]:
        m = c["macro_average_analogy_benchmarks"]
        rows.append({"y": c["y"], "x": c["x"], "benchmarks": m["strata"], "x_macro": round(m["x"], 6), "y_macro": round(m["y"], 6),
                     "diff": round(m["diff"], 6), "ci95_bootstrap_lo": round(m["ci95_bootstrap"][0], 6),
                     "ci95_bootstrap_hi": round(m["ci95_bootstrap"][1], 6)})
    out["pairwise_macro_average.csv"] = csv_text(rows)
    rows = []
    for lab, e in sl["conditions"].items():
        for split in ("test", "gen"):
            rows.append({"condition": lab, "split": split, "record_type": "ALL", "n": e[split]["n"], "correct": e[split]["correct"]})
            for t, v in sorted(e[split]["by_record_type"].items()):
                rows.append({"condition": lab, "split": split, "record_type": t, "n": v["n"], "correct": v["correct"]})
    out["slog.csv"] = csv_text(rows)
    rows = []
    for split, fam in sl["paired"].items():
        for s in fam:
            rows.append({"split": split, "y": s["y_label"], "x": s["x_label"], "n": s["n"], "x_correct": s["x_correct"],
                         "y_correct": s["y_correct"], "diff": round(s["diff"], 6), "ci95_wald_lo": round(s["ci95_wald"][0], 6),
                         "ci95_wald_hi": round(s["ci95_wald"][1], 6), "only_x": s["only_x"], "only_y": s["only_y"],
                         "mcnemar_p": s["mcnemar_p"], "holm_p": s["holm_p"], "supported": int(s["holm_p"] < ALPHA)})
    out["slog_pairwise.csv"] = csv_text(rows)
    return out


def generate() -> dict:
    """Relative path -> text of every generated file."""
    r = compute()
    S = r["summary"]
    files = {DOCS["tables"]: render_tables(S), DOCS["paired"]: render_paired(S)}
    files.update({f"{DATA}/{name}": text for name, text in data_files(S, r["tables"]).items()})
    return files


def write_files(root: Path, files: dict) -> None:
    for name, text in files.items():
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8", newline="") as fh:     # newline="": CSV rows keep their own line ends
            fh.write(text)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--out", type=Path, help="write the regenerated files under this folder")
    g.add_argument("--write", action="store_true", help="rewrite the files of the repository")
    args = ap.parse_args(argv)
    files = generate()
    if args.write:
        write_files(REPO, files)
        print(f"wrote {len(files)} files")
        return 0
    if args.out:
        write_files(args.out, files)
        print(f"wrote {len(files)} files under {args.out}")
    bad = 0
    for name, text in files.items():
        p = REPO / name
        same = p.is_file() and p.read_bytes() == text.encode("utf-8")
        bad += not same
        print(f"{'ok       ' if same else 'DIFFERENT' if p.is_file() else 'MISSING  '}  {name}")
    print("The principal results in the repository are what the published records give." if not bad
          else f"{bad} file(s) differ from what the published records give.")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
