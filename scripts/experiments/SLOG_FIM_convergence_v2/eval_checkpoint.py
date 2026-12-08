#!/usr/bin/env python3
"""Evaluate one checkpoint of SLOG_FIM_convergence_v2 with the tools used before.

    --task analogy   the frozen Analogy Evaluation Harness, with the command line
                     of the v1 final evaluation (python -m aeh.run, benchmarks
                     tier1 + scan + control, settings read from config.yaml eval)
    --task slog      scripts/eval_slog.py on SLOG test (in-distribution) and gen
                     (out-of-distribution), batch 8 as in v1, then exact match and
                     index-invariant micro-F1 from the saved predictions
    --task devfim    the monitoring metrics of training (development subset,
                     FIM held-out items) for a checkpoint that has none

The checkpoint is named by run folder and --which (final | best | S07500), or
given directly with --model-dir and --label.  Its weights are checked against
the SHA-256 in checkpoint_meta.json before anything is run.  Exit code 3 means
the requested checkpoint does not exist (for example, training stopped early).

Analogy results are never used to choose a checkpoint or a learning rate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE_DIR = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, str(HERE))

from aeh.models import read_config  # noqa: E402

EXIT_NO_CHECKPOINT = 3
EXIT_NOT_COMPARABLE = 6
# Item counts of the frozen battery (docs/analysis/slog_fim_convergence_analogy_comparison/report.md).
EXPECTED_ITEMS = {"sat": 337, "u2": 228, "u4": 432, "google": 500, "bats": 1799, "scan": 1616,
                  "arn": 975, "analobench": 280, "piqa": 1838, "copa": 100}
ANALOGY = ["sat", "u2", "u4", "google", "bats", "scan", "arn", "analobench"]
CONTROLS = ["piqa", "copa"]
STORY = {"arn", "analobench"}          # headline rule: calibrated; all others: likelihood


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run(cmd: list) -> None:
    print(" ".join(str(c) for c in cmd), flush=True)
    subprocess.check_call([str(c) for c in cmd], cwd=str(CODE_DIR))


def resolve_checkpoint(args) -> tuple[Path, str, dict] | None:
    if args.model_dir:
        folder = args.model_dir.expanduser()
        meta_file = folder / "checkpoint_meta.json"
        meta = json.loads(meta_file.read_text()) if meta_file.is_file() else {}
        return folder, args.label, meta
    run_dir = args.run_dir.expanduser()
    summary_file = run_dir / "run_summary.json"
    if not summary_file.is_file():
        print(f"No run_summary.json in {run_dir}: training has not finished")
        return None
    summary = json.loads(summary_file.read_text())
    cks = summary["checkpoints"]
    if args.which == "final":
        name = summary.get("final_checkpoint")
    elif args.which == "best":
        name = summary["best"].get("checkpoint")
    else:
        name = f"ckpt_{args.which}"
    if not name or name not in cks:
        print(f"Checkpoint {args.which!r} is not available for {run_dir.name} "
              f"(stop reason {summary['stop_reason']}, {summary['semantic_updates']} semantic updates; "
              f"available: {sorted(cks)})")
        return None
    folder = Path(cks[name]["dir"])
    meta = json.loads((folder / "checkpoint_meta.json").read_text())
    return folder, f"S{meta['semantic_updates']:05d}", meta


def analogy_summaries(jsonl: Path, limit: int | None) -> tuple[dict, dict, list]:
    rows = [json.loads(l) for l in jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    # v1-format summary: likelihood on every item (kept for continuity with v1 files)
    by = defaultdict(lambda: {"n": 0, "correct": 0})
    for r in rows:
        by[r["benchmark"]]["n"] += 1
        by[r["benchmark"]]["correct"] += int(r["pred"]["likelihood"] == r["answer"])
    n = len(rows)
    correct = sum(v["correct"] for v in by.values())
    v1_summary = {"method": "likelihood", "n": n, "correct": correct, "accuracy": correct / n if n else None,
                  "per_benchmark": {k: {**v, "accuracy": v["correct"] / v["n"] if v["n"] else None}
                                    for k, v in sorted(by.items())}}
    # headline rules of the frozen protocol, and every method per benchmark
    per = {}
    for name in sorted({r["benchmark"] for r in rows}):
        items = [r for r in rows if r["benchmark"] == name]
        rule = "calibrated" if name in STORY else "likelihood"
        methods = {}
        for m in ("likelihood", "calibrated", "letter"):
            scored = [r for r in items if m in r["pred"]]
            if scored:
                c = sum(int(r["pred"][m] == r["answer"]) for r in scored)
                methods[m] = {"n": len(scored), "correct": c, "accuracy": c / len(scored)}
        per[name] = {"group": "control" if name in CONTROLS else "analogy", "headline_rule": rule,
                     "n": len(items), "correct": methods[rule]["correct"], "accuracy": methods[rule]["accuracy"],
                     "methods": methods}

    def pool(names):
        got = [per[k] for k in names if k in per]
        nn, cc = sum(g["n"] for g in got), sum(g["correct"] for g in got)
        return {"benchmarks": [k for k in names if k in per], "n": nn, "correct": cc,
                "accuracy": cc / nn if nn else None,
                "macro_accuracy": sum(g["accuracy"] for g in got) / len(got) if got else None}

    headline = {"rules": "word benchmarks and controls: likelihood; arn and analobench: calibrated",
                "analogy_pooled": pool(ANALOGY), "controls_pooled": pool(CONTROLS), "per_benchmark": per}
    problems = []
    if limit is None:
        counts = {k: v["n"] for k, v in per.items()}
        if counts != EXPECTED_ITEMS:
            problems.append(f"item counts differ from the frozen battery: {counts} vs {EXPECTED_ITEMS}")
        ids = [r["id"] for r in rows]
        if len(ids) != len(set(ids)):
            problems.append("duplicate item ids")
    return v1_summary, headline, problems


def task_analogy(model: Path, out: Path, limit: int | None) -> int:
    out.mkdir(parents=True, exist_ok=True)
    jsonl = out / "analogy.jsonl"
    ev = read_config().get("eval", {})
    # Same command as run_final_eval.py of SLOG_FIM_convergence_v1.
    cmd = [sys.executable, "-m", "aeh.run",
           "--model", model,
           "--benchmarks", "tier1", "scan", "control",
           "--out", jsonl,
           "--template", str(ev.get("template", "bare")),
           "--shots", str(ev.get("shots", 1)),
           "--methods", "likelihood", "calibrated", "letter",
           "--batch-size", str(ev.get("batch_size", 8)),
           "--seed", str(ev.get("seed", 0))]
    if limit:
        cmd += ["--limit", str(limit)]
    run(cmd)
    v1_summary, headline, problems = analogy_summaries(jsonl, limit)
    (out / "analogy.summary.json").write_text(json.dumps(v1_summary, indent=2) + "\n")
    headline["jsonl_sha256"] = sha256_file(jsonl)
    headline["command"] = [str(c) for c in cmd]
    headline["problems"] = problems
    (out / "analogy.headline.json").write_text(json.dumps(headline, indent=2) + "\n")
    a, c = headline["analogy_pooled"], headline["controls_pooled"]
    print(f"analogy (8 benchmarks, headline rules): {a['correct']}/{a['n']} = {a['accuracy']:.4f}; "
          f"controls (PIQA+COPA, likelihood): {c['correct']}/{c['n']} = {c['accuracy']:.4f}")
    for k, v in headline["per_benchmark"].items():
        print(f"  {k:11s} {v['headline_rule']:10s} {v['correct']:5d}/{v['n']:5d} = {v['accuracy']:.4f}")
    if problems:
        print("NOT COMPARABLE with earlier analogy results: " + "; ".join(problems))
        return EXIT_NOT_COMPARABLE
    return 0


def task_slog(model: Path, out: Path, run_label: str, limit: int | None) -> int:
    import v2_metrics
    slog_out = out / "slog"
    slog_out.mkdir(parents=True, exist_ok=True)
    if not (slog_out / "test.summary.json").is_file() or not (slog_out / "gen.summary.json").is_file():
        cmd = [sys.executable, "scripts/eval_slog.py", "--model", model, "--splits", "test", "gen",
               "--batch-size", "8", "--out", slog_out]
        if limit:
            cmd += ["--limit", str(limit)]
        run(cmd)
    run([sys.executable, "scripts/experiments/SLOG_FIM_convergence_v1/enrich_predictions_for_f1.py",
         "--results-dir", out, "--run-id", run_label])
    for split in ("test", "gen"):
        rows = [json.loads(l) for l in (slog_out / f"{split}.predictions.jsonl").read_text().splitlines() if l.strip()]
        by_type = defaultdict(list)
        for r in rows:
            by_type[r["record_type"]].append(r)
        metrics = v2_metrics.score_rows(rows)
        metrics["by_record_type"] = {k: v2_metrics.score_rows(v) for k, v in sorted(by_type.items())}
        metrics["exact_match_recorded_by_eval_slog"] = json.loads(
            (slog_out / f"{split}.summary.json").read_text())["correct"]
        (slog_out / f"{split}.lf_metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")
        print(f"SLOG {split}: exact match {metrics['exact_match_correct']}/{metrics['n']} = "
              f"{metrics['exact_match']:.4f}; index-invariant micro-F1 {metrics['micro_f1']:.4f}")
    return 0


def task_devfim(model: Path, out: Path, args) -> int:
    import torch
    import v2_metrics
    from aeh.models import load_model
    from aeh.slog import load_split
    cfg = read_config()
    mdl, tokenizer, info = load_model(str(model))
    dev = load_split("dev", args.semantic_dev.expanduser())
    subset = v2_metrics.load_dev_subset(dev, args.dev_subset_ids.expanduser())
    if args.smoke_limit:
        subset = subset[:args.smoke_limit]
    res = v2_metrics.extra_validation(
        mdl, tokenizer, torch.device(info["device"]), prefix=cfg["slog"]["prefix"], dev_subset=subset,
        fim_heldout=args.fim_heldout.expanduser() if args.fim_heldout else None, out_dir=out / "devfim")
    d = res["slog_dev_subset"]
    print(f"dev subset: exact match {d['exact_match_correct']}/{d['n']}, micro-F1 {d['micro_f1']:.4f}")
    if "fim_heldout" in res:
        f = res["fim_heldout"]
        print(f"FIM held-out: loss {f['loss']:.4f}, exact match {f['exact_match_correct']}/{f['n']}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, choices=["analogy", "slog", "devfim"])
    ap.add_argument("--run-dir", type=Path, help="run folder holding run_summary.json")
    ap.add_argument("--which", default="final", help="final | best | S07500 (name of a saved checkpoint)")
    ap.add_argument("--model-dir", type=Path, help="evaluate this folder instead of a run's checkpoint")
    ap.add_argument("--label", help="results label with --model-dir")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--results-root", type=Path, required=True)
    ap.add_argument("--semantic-dev", type=Path)
    ap.add_argument("--dev-subset-ids", type=Path)
    ap.add_argument("--fim-heldout", type=Path)
    ap.add_argument("--smoke-limit", type=int, help="engineering test: first N items; results go to a _smoke folder")
    args = ap.parse_args()
    if bool(args.model_dir) == bool(args.run_dir):
        ap.error("give exactly one of --run-dir and --model-dir")
    if args.model_dir and not args.label:
        ap.error("--model-dir needs --label")

    resolved = resolve_checkpoint(args)
    if resolved is None:
        return EXIT_NO_CHECKPOINT
    model, label, meta = resolved
    weights = model / "model.safetensors"
    if not weights.is_file():
        print(f"No weights at {weights}")
        return EXIT_NO_CHECKPOINT
    actual = sha256_file(weights)
    if meta.get("weights_sha256") and meta["weights_sha256"] != actual:
        print(f"Checkpoint integrity problem: {weights} sha256 {actual}, metadata says {meta['weights_sha256']}")
        return EXIT_NOT_COMPARABLE
    if args.smoke_limit:
        label += "_smoke"
    out = args.results_root.expanduser() / args.run_id / label
    out.mkdir(parents=True, exist_ok=True)
    record = {"task": args.task, "run_id": args.run_id, "label": label, "model_dir": str(model),
              "weights_sha256": actual, "checkpoint_meta": meta, "started_utc": utc_now(),
              "smoke_limit": args.smoke_limit}
    print(f"== {args.task} for {args.run_id} {label}: {model} (weights sha256 {actual})", flush=True)
    if args.task == "analogy":
        code = task_analogy(model, out / "analogy", args.smoke_limit)
    elif args.task == "slog":
        code = task_slog(model, out, f"{args.run_id}__{label}", args.smoke_limit)
    else:
        code = task_devfim(model, out, args)
    record.update({"finished_utc": utc_now(), "exit_code": code})
    (out / f"eval_record.{args.task}.json").write_text(json.dumps(record, indent=2) + "\n")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
