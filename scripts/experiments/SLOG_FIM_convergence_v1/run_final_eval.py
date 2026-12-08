#!/usr/bin/env python3
"""Full evaluation of a selected SLOG_FIM_convergence_v1 checkpoint.

Runs: SLOG test, SLOG gen, COGS gen (optional via --skip-cogs), full analogy,
instruction holdout, PIQA/COPA controls.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(CODE_DIR))

from aeh import AEH_ROOT  # noqa: E402
from aeh.models import read_config  # noqa: E402


def run(cmd: list[str]) -> None:
    print(" ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=str(CODE_DIR))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True, help="selected checkpoint dir")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--skip-cogs", action="store_true")
    ap.add_argument("--skip-analogy", action="store_true")
    ap.add_argument("--skip-controls", action="store_true")
    ap.add_argument("--skip-instruction", action="store_true")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    model = args.model.expanduser()
    out = args.out_root.expanduser() / args.run_id
    out.mkdir(parents=True, exist_ok=True)
    cfg = read_config()
    bundle = {
        "run_id": args.run_id,
        "model": str(model),
        "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    # SLOG test + gen
    slog_out = out / "slog"
    slog_out.mkdir(exist_ok=True)
    if not (slog_out / "test.summary.json").is_file() or not (slog_out / "gen.summary.json").is_file():
        run([
            sys.executable, "scripts/eval_slog.py",
            "--model", str(model),
            "--splits", "test", "gen",
            "--batch-size", str(args.batch_size),
            "--out", str(slog_out),
        ])
    bundle["slog_test"] = json.loads((slog_out / "test.summary.json").read_text())
    bundle["slog_gen"] = json.loads((slog_out / "gen.summary.json").read_text())

    # COGS gen (supplementary)
    if not args.skip_cogs:
        candidates = [
            Path(AEH_ROOT) / "data/raw/cogs/data/gen.tsv",
            Path("/home/ubuntu/COGS/COGS_repo/data/gen.tsv"),
        ]
        cogs_gen = next((p for p in candidates if p.is_file()), candidates[0])
        cogs_out = out / "cogs"
        cogs_out.mkdir(exist_ok=True)
        if cogs_gen.is_file() and not (cogs_out / "gen.summary.json").is_file():
            run([
                sys.executable, "scripts/eval_slog.py",
                "--model", str(model),
                "--splits", "gen",
                "--data-file", str(cogs_gen),
                "--batch-size", str(args.batch_size),
                "--out", str(cogs_out),
            ])
        if (cogs_out / "gen.summary.json").is_file():
            bundle["cogs_gen"] = json.loads((cogs_out / "gen.summary.json").read_text())
            bundle["cogs_gen_source"] = str(cogs_gen)
        else:
            bundle["cogs_gen"] = {"skipped": True, "reason": f"missing {cogs_gen}"}

    # Instruction holdout (pilot held-out examples; not unseen task families)
    if not args.skip_instruction:
        instr_dir = out / "instruction"
        if not (instr_dir / "instruction.summary.json").is_file():
            run([
                sys.executable, "scripts/fim/run_pilot_eval.py",
                "--model", str(model),
                "--run-id", f"{args.run_id}__instr",
                "--out-root", str(out / "_pilot_aux_root"),
                "--skip-semantic",
                "--skip-analogy",
            ])
            aux = out / "_pilot_aux_root" / f"{args.run_id}__instr"
            instr_dir.mkdir(exist_ok=True)
            for name in ("instruction.predictions.jsonl", "instruction.summary.json"):
                src = aux / name
                if src.is_file():
                    (instr_dir / name).write_bytes(src.read_bytes())
        if (instr_dir / "instruction.summary.json").is_file():
            bundle["instruction"] = json.loads((instr_dir / "instruction.summary.json").read_text())

    # Full analogy battery (all configured benchmarks / splits from config)
    if not args.skip_analogy:
        analogy_out = out / "analogy"
        analogy_out.mkdir(exist_ok=True)
        analogy_jsonl = analogy_out / "analogy.jsonl"
        if not (analogy_out / "analogy.summary.json").is_file():
            ev = cfg.get("eval", {})
            # Full frozen AEH battery: tier1 + SCAN + controls (PIQA/COPA).
            run([
                sys.executable, "-m", "aeh.run",
                "--model", str(model),
                "--benchmarks", "tier1", "scan", "control",
                "--out", str(analogy_jsonl),
                "--template", str(ev.get("template", "bare")),
                "--shots", str(ev.get("shots", 1)),
                "--methods", "likelihood", "calibrated", "letter",
                "--batch-size", str(ev.get("batch_size", 8)),
                "--seed", str(ev.get("seed", 0)),
            ])
            # summarize likelihood
            from collections import defaultdict
            rows = [json.loads(l) for l in analogy_jsonl.read_text().splitlines() if l.strip()]
            method = "likelihood"
            by = defaultdict(lambda: {"n": 0, "correct": 0})
            for r in rows:
                by[r["benchmark"]]["n"] += 1
                by[r["benchmark"]]["correct"] += int(r["pred"][method] == r["answer"])
            n = len(rows)
            correct = sum(int(r["pred"][method] == r["answer"]) for r in rows)
            summary = {
                "method": method,
                "n": n,
                "correct": correct,
                "accuracy": correct / n if n else None,
                "per_benchmark": {
                    k: {**v, "accuracy": v["correct"] / v["n"] if v["n"] else None}
                    for k, v in sorted(by.items())
                },
            }
            (analogy_out / "analogy.summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        bundle["analogy"] = json.loads((analogy_out / "analogy.summary.json").read_text())

    # PIQA / COPA controls (if not already in full analogy run — they often are)
    if not args.skip_controls:
        controls_out = out / "controls"
        controls_out.mkdir(exist_ok=True)
        # Full aeh.run above usually includes piqa/copa when configured; record note
        bundle["controls_note"] = (
            "PIQA/COPA included when present in config.yaml eval benchmarks of the full aeh.run pass; "
            "see analogy.summary.json per_benchmark."
        )

    # Enrich predictions for future F1
    run([
        sys.executable,
        "scripts/experiments/SLOG_FIM_convergence_v1/enrich_predictions_for_f1.py",
        "--results-dir", str(out),
        "--run-id", args.run_id,
    ])

    bundle["finished"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    (out / "final_eval_bundle.json").write_text(json.dumps(bundle, indent=2) + "\n")
    print(json.dumps({k: bundle[k] for k in bundle if k in (
        "run_id", "slog_test", "slog_gen", "cogs_gen", "analogy", "instruction")}, indent=2)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
