#!/usr/bin/env python3
"""Relation-level evaluation of archived COGS / SLOG predictions (offline, CPU only).

Reads prediction files (JSON lines with ``id``, ``gold``, ``prediction``), scores
every row with ``aeh.lf_relational_metrics`` and writes a new, never-overwritten
result folder.  No model is loaded and nothing is contacted.  The official
exact-match score is recomputed with ``aeh.slog.exact_match`` and reported
beside the relational scores; it is not replaced.

All scoring logic lives in the library; this script only finds inputs, checks
them, aggregates and writes reports.

    # every authoritative semantic-parsing prediction file listed in the registry
    python3 scripts/analysis/evaluate_lf_relations.py --from-registry --analysis-run-id my_run

    # one experiment or run from the registry
    python3 scripts/analysis/evaluate_lf_relations.py --from-registry \\
        --experiment semantic_corpus_fim_runoff_v1 --run slog_only_no_fim

    # explicit files
    python3 scripts/analysis/evaluate_lf_relations.py --pred mylabel=path/to/gen.predictions.jsonl

Output: results/analysis/lf_relational_metrics/<analysis_run_id>/   (written as
"<analysis_run_id>.incomplete" and renamed only when the run has finished)
    config.json                       inputs with SHA-256, code SHA-256, budget
    summary.json                      aggregates and input checks per file
    tables/aggregate_by_input.csv     one row per file
    tables/by_construction.csv        one row per file and record type
    per_example/<label>.jsonl.gz      one row per prediction
    diagnostics/parser.json           statuses, malformed reasons, examples
    diagnostics/alignment.json        exact / unresolved counts, runtime profile
    diagnostics/em_vs_equivalence.json
    heuristic_audit/                  only with the earlier error-analysis table
    checksums.sha256                  SHA-256 of every file written
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from aeh.lf_relational_metrics import DEFAULT_NODE_BUDGET, aggregate, compare_lfs, parse_lf  # noqa: E402
from aeh.slog import exact_match  # noqa: E402

DEFAULT_REGISTRY = ROOT / "docs" / "experiments" / "registry.json"
DEFAULT_OUT_ROOT = ROOT / "results" / "analysis" / "lf_relational_metrics"
DEFAULT_HEURISTIC = (ROOT / "results" / "analysis" / "cogs_slog_generalization_errors" / "tables"
                     / "incorrect_predictions_diagnostics.jsonl")
SEMANTIC_ROLES = {"slog_gen", "slog_test", "cogs_gen", "semantic_gen", "semantic_ordinary"}
CODE_FILES = ["aeh/lf_relational_metrics.py", "scripts/analysis/evaluate_lf_relations.py", "aeh/slog.py"]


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


# --------------------------------------------------------------------------- #
# Input discovery                                                               #
# --------------------------------------------------------------------------- #

def inputs_from_registry(registry: Path, experiments: list, runs: list) -> list:
    """Authoritative semantic-parsing prediction files that are on this machine."""
    reg = json.loads(registry.read_text())
    found = []
    for exp in reg["experiments"]:
        if experiments and exp["id"] not in experiments:
            continue
        for art in exp.get("artifacts", []):
            if (art.get("type") != "predictions" or art.get("location") != "mac"
                    or art.get("authoritative") is not True or art.get("role") not in SEMANTIC_ROLES
                    or not str(art.get("path", "")).endswith(".predictions.jsonl")):
                continue
            if runs and art.get("run_id") not in runs:
                continue
            found.append({"label": f"{exp['id']}/{art.get('run_id')}/{art['role']}",
                          "path": ROOT / art["path"], "experiment_id": exp["id"],
                          "run_id": art.get("run_id"), "role": art["role"],
                          "registry_sha256": art.get("sha256"), "source": "registry"})
    return found


def inputs_from_args(specs: list) -> list:
    out = []
    for spec in specs:
        if "=" not in spec:
            raise SystemExit(f"--pred expects LABEL=PATH, got: {spec}")
        label, path = spec.split("=", 1)
        out.append({"label": label, "path": Path(path).expanduser().resolve(), "experiment_id": None,
                    "run_id": None, "role": None, "registry_sha256": None, "source": "explicit_path"})
    return out


def load_rows(path: Path) -> list:
    """Read and validate one prediction file.  Any invalid record stops the run:
    a row is never skipped silently."""
    rows, problems, seen = [], [], set()
    with path.open(encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError as e:
                problems.append(f"line {n}: not JSON ({e})")
                continue
            for k in ("id", "gold", "prediction"):
                if k not in r:
                    problems.append(f"line {n}: missing field '{k}'")
            if not isinstance(r.get("gold"), str) or not isinstance(r.get("prediction"), str):
                problems.append(f"line {n}: gold and prediction must be strings")
            if r.get("id") in seen:
                problems.append(f"line {n}: duplicate id {r.get('id')!r}")
            seen.add(r.get("id"))
            rows.append(r)
    if problems:
        raise SystemExit(f"{path}: {len(problems)} invalid record(s), e.g. " + "; ".join(problems[:5]))
    if not rows:
        raise SystemExit(f"{path}: no records")
    return rows


def recorded_summary(pred_path: Path):
    """The scorer's own summary beside the prediction file, if any."""
    p = pred_path.with_name(pred_path.name.replace(".predictions.jsonl", ".summary.json"))
    if p == pred_path or not p.is_file():
        return None, None
    s = json.loads(p.read_text())
    return p, {"n": s.get("n"), "correct": s.get("correct"),
               "by_type": s.get("by_record_type") or s.get("per_type") or {}}


# --------------------------------------------------------------------------- #
# Scoring one file                                                              #
# --------------------------------------------------------------------------- #

def category_of(r: dict) -> str:
    return str(r.get("record_type") or r.get("generalization_category") or "all")


def size_class(n_gold: int) -> str:
    return "short_1-5" if n_gold <= 5 else ("medium_6-15" if n_gold <= 15 else "long_16+")


def score_file(inp: dict, node_budget: int) -> dict:
    rows = load_rows(inp["path"])
    t0 = time.perf_counter()
    scored = []
    for r in rows:
        c = compare_lfs(r["gold"], r["prediction"], node_budget=node_budget).to_dict()
        scored.append({"id": r["id"], "record_type": category_of(r),
                       "official_exact_match": exact_match(r["prediction"], r["gold"]),
                       "stored_match": r.get("match"), **c})
    seconds = time.perf_counter() - t0

    em = sum(s["official_exact_match"] for s in scored)
    stored = [s for s in scored if s["stored_match"] is not None]
    flag_disagree = sum(1 for s in stored if bool(s["stored_match"]) != s["official_exact_match"])
    summary_path, rec = recorded_summary(inp["path"])
    by_cat = defaultdict(list)
    for s in scored:
        by_cat[s["record_type"]].append(s)
    type_mismatch = []
    if rec:
        for cat, v in rec["by_type"].items():
            got = by_cat.get(cat, [])
            got_em = sum(s["official_exact_match"] for s in got)
            if len(got) != v.get("n") or got_em != v.get("correct"):
                type_mismatch.append({"record_type": cat, "recorded": {"n": v.get("n"), "correct": v.get("correct")},
                                      "recomputed": {"n": len(got), "correct": got_em}})
        for cat in by_cat:
            if rec["by_type"] and cat not in rec["by_type"]:
                type_mismatch.append({"record_type": cat, "recorded": None,
                                      "recomputed": {"n": len(by_cat[cat])}})
    checks = {
        "n_records": len(rows),
        "exact_match_recomputed": em,
        "stored_match_flags": {"present": len(stored), "true": sum(1 for s in stored if s["stored_match"]),
                               "disagree_with_recomputed": flag_disagree},
        "recorded_summary": rel(summary_path) if summary_path else None,
        "recorded_n": rec["n"] if rec else None,
        "recorded_correct": rec["correct"] if rec else None,
        "count_matches_recorded": (rec["n"] == len(rows)) if rec else None,
        "exact_match_matches_recorded": (rec["correct"] == em) if rec else None,
        "per_record_type_mismatches": type_mismatch,
        "sha256_matches_registry": (inp["registry_sha256"] == inp["sha256"]) if inp["registry_sha256"] else None,
    }
    checks["exact_match_reproduced"] = bool(
        flag_disagree == 0 and not type_mismatch
        and checks["count_matches_recorded"] is not False and checks["exact_match_matches_recorded"] is not False)
    return {"input": inp, "rows": rows, "scored": scored, "by_cat": by_cat, "checks": checks, "seconds": seconds}


# --------------------------------------------------------------------------- #
# Reports                                                                       #
# --------------------------------------------------------------------------- #

TABLE_COLUMNS = ["input", "record_type", "n", "n_scorable", "em_correct", "em_accuracy", "equivalent",
                 "equivalence_accuracy", "micro_precision", "micro_recall", "micro_f1", "macro_f1",
                 "index_sensitive_micro_f1", "predicate_label_micro_f1", "gold_atoms", "pred_units",
                 "matched_atoms", "pred_malformed_examples", "unresolved_alignments"]


def table_row(label: str, cat: str, a: dict) -> dict:
    m = a["relational_micro"]

    def f(x):
        return "" if x is None else f"{x:.6f}"
    return {"input": label, "record_type": cat, "n": a["n_examples"], "n_scorable": a["n_scorable"],
            "em_correct": a["official_exact_match"]["correct"], "em_accuracy": f(a["official_exact_match"]["accuracy"]),
            "equivalent": a["structural_equivalence"]["equivalent"],
            "equivalence_accuracy": f(a["structural_equivalence"]["accuracy"]),
            "micro_precision": f(m["precision"]), "micro_recall": f(m["recall"]), "micro_f1": f(m["f1"]),
            "macro_f1": f(a["relational_macro_f1"]),
            "index_sensitive_micro_f1": f(a["diagnostic_index_sensitive_micro_f1"]),
            "predicate_label_micro_f1": f(a["diagnostic_predicate_label_micro_f1"]),
            "gold_atoms": m["gold_atoms"], "pred_units": m["pred_units"], "matched_atoms": m["matched"],
            "pred_malformed_examples": a["pred_malformed_examples"],
            "unresolved_alignments": a["alignment"]["unresolved"]}


def write_csv(path: Path, columns: list, rows: list) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1, sort_keys=False) + "\n", encoding="utf-8")


def relation_to_gold(s: dict) -> str:
    """Mutually exclusive description of one scored prediction."""
    if not s["scorable"]:
        return "unevaluable"
    if s["official_exact_match"]:
        return "exact_match"
    if s["structurally_equivalent"] is True:
        return "equivalent_reordered_only" if s["index_preserving_alignment"] else "equivalent_after_renaming"
    if s["structurally_equivalent"] is None:
        return "unresolved"
    return "partial_overlap" if s["matched"] > 0 else "no_overlap"


def parser_report(results: list) -> dict:
    out = {}
    for res in results:
        gold_status, pred_status, reasons, warns = Counter(), Counter(), Counter(), Counter()
        gold_warn, unscorable, examples = Counter(), Counter(), defaultdict(list)
        off_inventory = Counter()
        for r, s in zip(res["rows"], res["scored"]):
            gold_status[s["gold_status"]] += 1
            pred_status[s["pred_status"]] += 1
            warns.update(s["pred_warnings"])
            gold_warn.update(s["gold_warnings"])
            if not s["scorable"]:
                unscorable[s["unscorable_reason"]] += 1
            if s["pred_malformed_reasons"]:
                p = parse_lf(r["prediction"])
                for m in p.malformed:
                    reasons[m.reason] += 1
                    if len(examples[m.reason]) < 5:
                        examples[m.reason].append({"id": r["id"], "segment": m.text[:160]})
            if s["pred_status"] in ("ok", "malformed"):
                for a in parse_lf(r["prediction"]).atoms:
                    if a.atom_class == "off_inventory":
                        off_inventory[" . ".join(a.predicate[1:]) + f" /{len(a.args)} args"
                                      if len(a.predicate) > 1 else f"(single-segment predicate) /{len(a.args)} args"] += 1
        out[res["input"]["label"]] = {
            "gold_status": dict(gold_status), "gold_warnings": dict(gold_warn),
            "prediction_status": dict(pred_status), "prediction_warnings": dict(warns),
            "unscorable": dict(unscorable),
            "malformed_segments_by_reason": dict(reasons.most_common()),
            "malformed_examples": dict(examples),
            "well_formed_atoms_outside_gold_inventory": dict(off_inventory.most_common(25)),
        }
    return out


def alignment_report(results: list, node_budget: int) -> dict:
    per_input, unresolved = {}, []
    profile = defaultdict(lambda: {"n": 0, "seconds": 0.0, "max_seconds": 0.0, "max_nodes": 0, "searched": 0,
                                   "unresolved": 0, "max_candidates": 0, "max_component": 0})
    for res in results:
        methods, nodes = Counter(), []
        for s in res["scored"]:
            if not s["scorable"]:
                continue
            methods[s["alignment_method"]] += 1
            nodes.append(s["alignment_nodes"])
            for key in (size_class(s["n_gold"]),
                        "category:" + s["record_type"] if any(t in s["record_type"].lower() for t in
                                                              ("recursion", "5-12", "center", "cp_", "pp_")) else None):
                if key is None:
                    continue
                p = profile[key]
                p["n"] += 1
                p["seconds"] += s["alignment_seconds"]
                p["max_seconds"] = max(p["max_seconds"], s["alignment_seconds"])
                p["max_nodes"] = max(p["max_nodes"], s["alignment_nodes"])
                p["searched"] += s["alignment_nodes"] > 0
                p["unresolved"] += not s["alignment_proven_optimal"]
                p["max_candidates"] = max(p["max_candidates"], s["alignment_candidates"])
                p["max_component"] = max(p["max_component"], s["alignment_largest_component"])
            if not s["alignment_proven_optimal"]:
                unresolved.append({"input": res["input"]["label"], "id": s["id"], "matched_lower_bound": s["matched"],
                                   "matched_upper_bound": s["matched_upper_bound"], "f1": s["f1"],
                                   "f1_upper_bound": s["f1_upper_bound"], "stopped_by": s["alignment_stopped_by"]})
        nodes.sort()
        per_input[res["input"]["label"]] = {
            "scored": len(nodes), "methods": dict(methods),
            "proven_optimal": sum(methods.values()) - sum(1 for u in unresolved if u["input"] == res["input"]["label"]),
            "max_nodes": nodes[-1] if nodes else 0,
            "p99_nodes": nodes[int(0.99 * (len(nodes) - 1))] if nodes else 0,
            "total_nodes": sum(nodes), "wall_seconds_scoring": round(res["seconds"], 2),
        }
    for p in profile.values():
        p["mean_seconds"] = round(p["seconds"] / p["n"], 6) if p["n"] else None
        p["seconds"] = round(p["seconds"], 3)
        p["max_seconds"] = round(p["max_seconds"], 6)
    return {"node_budget_per_example": node_budget, "time_budget": None, "per_input": per_input,
            "unresolved_examples": unresolved,
            "runtime_profile": {k: profile[k] for k in sorted(profile)}}


def em_vs_equivalence_report(results: list) -> dict:
    out = {}
    for res in results:
        kinds = Counter(relation_to_gold(s) for s in res["scored"])
        bad = [s["id"] for s in res["scored"]
               if s["official_exact_match"] and s["scorable"] and s["structurally_equivalent"] is not True]
        examples = defaultdict(list)
        for r, s in zip(res["rows"], res["scored"]):
            k = relation_to_gold(s)
            if k.startswith("equivalent") and len(examples[k]) < 3:
                examples[k].append({"id": r["id"], "record_type": s["record_type"], "gold": r["gold"],
                                    "prediction": r["prediction"], "mapping": s["mapping"]})
        out[res["input"]["label"]] = {
            "n": len(res["scored"]), "relation_to_gold": {k: kinds[k] for k in sorted(kinds)},
            "exact_match_but_not_equivalent": bad,
            "equivalent_but_not_exact_match": kinds["equivalent_reordered_only"] + kinds["equivalent_after_renaming"],
            "examples": dict(examples),
        }
    return out


def heuristic_audit(results: list, heuristic_path: Path, out_dir: Path) -> dict:
    """Compare the earlier token-level error buckets with the structural result.
    Applies to the cogs_slog_primitive_exposure inputs, which that analysis covered."""
    old = {}
    with heuristic_path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                old[(r["model"], r["split"], r["id"])] = r
    cross = defaultdict(Counter)                 # (model, split, bucket) -> relation counts
    nm_f1 = defaultdict(list)
    missed = defaultdict(Counter)                # equivalents the heuristic put in another bucket
    not_joined = Counter()
    examples = defaultdict(list)
    covered = []
    for res in results:
        inp = res["input"]
        if inp["experiment_id"] != "cogs_slog_primitive_exposure" or not inp["run_id"]:
            continue
        model, split = inp["run_id"].replace("primitives_", ""), inp["role"]
        covered.append(inp["label"])
        for r, s in zip(res["rows"], res["scored"]):
            if s["official_exact_match"]:
                continue
            o = old.get((model, split, r["id"]))
            if o is None:
                not_joined[(model, split)] += 1
                continue
            bucket, kind = o["primary_bucket"], relation_to_gold(s)
            cross[(model, split, bucket)][kind] += 1
            if bucket == "variable_renaming_near_miss":
                nm_f1[(model, split)].append(s["f1"])
                if len(examples[kind]) < 4:
                    examples[kind].append({"model": model, "split": split, "id": r["id"],
                                           "record_type": s["record_type"], "f1": round(s["f1"], 4),
                                           "matched": s["matched"], "n_gold": s["n_gold"], "n_pred": s["n_pred"],
                                           "gold": r["gold"], "prediction": r["prediction"]})
            elif kind.startswith("equivalent"):
                missed[(model, split)][bucket] += 1
    kinds = ["equivalent_reordered_only", "equivalent_after_renaming", "partial_overlap", "no_overlap",
             "unevaluable", "unresolved"]
    table = []
    for (model, split, bucket) in sorted(cross):
        c = cross[(model, split, bucket)]
        table.append({"model": model, "split": split, "heuristic_bucket": bucket, "n": sum(c.values()),
                      **{k: c[k] for k in kinds}})
    write_csv(out_dir / "heuristic_bucket_by_structural_result.csv",
              ["model", "split", "heuristic_bucket", "n"] + kinds, table)
    near = {}
    for (model, split), f1s in sorted(nm_f1.items()):
        c = cross[(model, split, "variable_renaming_near_miss")]
        n = len(f1s)
        near[f"{model}/{split}"] = {
            "flagged_near_miss": n,
            "genuinely_equivalent": c["equivalent_reordered_only"] + c["equivalent_after_renaming"],
            "of_which_reordered_only": c["equivalent_reordered_only"],
            "partial_overlap": c["partial_overlap"], "no_overlap": c["no_overlap"],
            "unevaluable": c["unevaluable"], "unresolved": c["unresolved"],
            "mean_f1": sum(f1s) / n if n else None, "min_f1": min(f1s) if n else None,
            "f1_below_0.9": sum(1 for x in f1s if x < 0.9), "f1_below_0.5": sum(1 for x in f1s if x < 0.5),
            "equivalent_predictions_in_other_buckets": dict(missed[(model, split)]),
        }
    report = {"heuristic_table": rel(heuristic_path), "heuristic_table_sha256": sha256_of(heuristic_path),
              "inputs_covered": covered, "errors_without_heuristic_row": {f"{m}/{s}": n for (m, s), n in not_joined.items()},
              "near_miss_bucket": near, "near_miss_examples": dict(examples)}
    write_json(out_dir / "heuristic_audit.json", report)
    return report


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
    ap.add_argument("--pred", action="append", default=[], metavar="LABEL=PATH", help="explicit prediction file")
    ap.add_argument("--from-registry", action="store_true", help="take inputs from the experiment registry")
    ap.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    ap.add_argument("--experiment", action="append", default=[], help="registry experiment id (repeatable)")
    ap.add_argument("--run", action="append", default=[], help="registry run id (repeatable)")
    ap.add_argument("--analysis-run-id", default=None)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument("--node-budget", type=int, default=DEFAULT_NODE_BUDGET,
                    help="branch-and-bound nodes allowed per example before bounds are reported instead")
    ap.add_argument("--heuristic-diagnostics", type=Path, default=DEFAULT_HEURISTIC,
                    help="earlier error-analysis table to audit (skipped if absent)")
    args = ap.parse_args(argv)

    inputs = inputs_from_args(args.pred)
    if args.from_registry:
        inputs += inputs_from_registry(args.registry, args.experiment, args.run)
    if not inputs:
        ap.error("no inputs: give --pred LABEL=PATH and/or --from-registry")
    labels = [i["label"] for i in inputs]
    if len(set(labels)) != len(labels):
        raise SystemExit("duplicate input labels: " + ", ".join(sorted(set(x for x in labels if labels.count(x) > 1))))
    for i in inputs:
        if not i["path"].is_file():
            raise SystemExit(f"missing prediction file for {i['label']}: {i['path']}")

    run_id = args.analysis_run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    final = args.out_root / run_id
    if final.exists():
        raise SystemExit(f"refusing to overwrite an existing analysis run: {final}")
    # Work in "<run_id>.incomplete" and rename on success, so an interrupted run
    # never looks like a result.  A leftover work folder of an earlier interrupted
    # attempt holds nothing final and is replaced.
    out = args.out_root / (run_id + ".incomplete")
    if out.exists():
        shutil.rmtree(out)
    for sub in ("tables", "per_example", "diagnostics"):
        (out / sub).mkdir(parents=True)

    started = datetime.now(timezone.utc)
    results = []
    for i in inputs:
        i["sha256"] = sha256_of(i["path"])
        i["bytes"] = i["path"].stat().st_size
        res = score_file(i, args.node_budget)
        results.append(res)
        a = aggregate(res["scored"])
        res["aggregate"] = a
        print(f"{res['seconds']:6.1f}s  n={a['n_examples']:6d}  EM={a['official_exact_match']['accuracy']:.4f}"
              f"  equiv={a['structural_equivalence']['accuracy']:.4f}  microF1={a['relational_micro']['f1']:.4f}"
              f"  macroF1={a['relational_macro_f1']:.4f}  unresolved={a['alignment']['unresolved']}"
              f"  EM-reproduced={res['checks']['exact_match_reproduced']}  {i['label']}", flush=True)

    # per-example rows
    for res in results:
        name = res["input"]["label"].replace("/", "__") + ".jsonl.gz"
        res["per_example_file"] = f"per_example/{name}"
        with gzip.open(out / "per_example" / name, "wt", encoding="utf-8") as fh:
            for s in res["scored"]:
                fh.write(json.dumps(s, sort_keys=True) + "\n")

    # tables
    write_csv(out / "tables" / "aggregate_by_input.csv", TABLE_COLUMNS,
              [table_row(r["input"]["label"], "ALL", r["aggregate"]) for r in results])
    write_csv(out / "tables" / "by_construction.csv", TABLE_COLUMNS,
              [table_row(r["input"]["label"], cat, aggregate(r["by_cat"][cat]))
               for r in results for cat in sorted(r["by_cat"])])

    # diagnostics
    write_json(out / "diagnostics" / "parser.json", parser_report(results))
    align_rep = alignment_report(results, args.node_budget)
    write_json(out / "diagnostics" / "alignment.json", align_rep)
    write_json(out / "diagnostics" / "em_vs_equivalence.json", em_vs_equivalence_report(results))
    audit = None
    if args.heuristic_diagnostics and args.heuristic_diagnostics.is_file() and any(
            r["input"]["experiment_id"] == "cogs_slog_primitive_exposure" for r in results):
        (out / "heuristic_audit").mkdir()
        audit = heuristic_audit(results, args.heuristic_diagnostics, out / "heuristic_audit")

    finished = datetime.now(timezone.utc)
    config = {
        "analysis_id": "lf_relational_metrics", "analysis_run_id": run_id,
        "started_utc": started.strftime("%Y-%m-%dT%H:%M:%SZ"), "finished_utc": finished.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "command": [Path(sys.argv[0]).name] + (list(argv) if argv is not None else sys.argv[1:]),
        "node_budget_per_example": args.node_budget, "time_budget": None,
        "python": platform.python_version(), "platform": platform.platform(), "device": "cpu",
        "code_sha256": {f: sha256_of(ROOT / f) for f in CODE_FILES}, "git": git_state(),
        "inputs": [{"label": i["label"], "path": rel(i["path"]), "source": i["source"],
                    "experiment_id": i["experiment_id"], "run_id": i["run_id"], "role": i["role"],
                    "sha256": i["sha256"], "bytes": i["bytes"], "registry_sha256": i["registry_sha256"]}
                   for i in inputs],
        "heuristic_diagnostics": rel(args.heuristic_diagnostics) if audit else None,
    }
    write_json(out / "config.json", config)
    summary = {
        "analysis_run_id": run_id,
        "totals": {"inputs": len(results), "examples": sum(len(r["scored"]) for r in results),
                   "unscorable": sum(r["aggregate"]["n_unscorable"] for r in results),
                   "unresolved_alignments": sum(r["aggregate"]["alignment"]["unresolved"] for r in results),
                   "inputs_with_exact_match_reproduced": sum(r["checks"]["exact_match_reproduced"] for r in results),
                   "scoring_seconds": round(sum(r["seconds"] for r in results), 1)},
        "inputs": {r["input"]["label"]: {"path": rel(r["input"]["path"]), "sha256": r["input"]["sha256"],
                                         "checks": r["checks"], "aggregate": r["aggregate"],
                                         "per_example_file": r["per_example_file"]} for r in results},
    }
    write_json(out / "summary.json", summary)

    files = sorted(p for p in out.rglob("*") if p.is_file())
    (out / "checksums.sha256").write_text(
        "".join(f"{sha256_of(p)}  {p.relative_to(out).as_posix()}\n" for p in files), encoding="utf-8")

    out.rename(final)
    t = summary["totals"]
    print(f"\nwrote {rel(final)}/  ({t['examples']} examples from {t['inputs']} files; "
          f"exact match reproduced for {t['inputs_with_exact_match_reproduced']}/{t['inputs']}; "
          f"{t['unresolved_alignments']} unresolved alignments; {t['unscorable']} unscorable; "
          f"{t['scoring_seconds']} s scoring)")
    ok = t["inputs_with_exact_match_reproduced"] == t["inputs"]
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
