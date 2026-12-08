#!/usr/bin/env python3
"""Sequential job queue for analogy_conditions_d_e (run it inside tmux on EC2; see ops/launch_queue.sh).

    ~/aeh/env/bin/python run_queue.py                 # run configs/queue.json
    python3 run_queue.py --status                     # show progress and exit

This is the queue runner of SLOG_FIM_convergence_v2 (imported, not changed) with this experiment's
folders, files and preflight. So it behaves the same way: jobs run one at a time in the order of
the queue file; a finished job is not run again; an interrupted training job continues from its
own saved state; a failed job is recorded, the queue moves on, and jobs that require it are
skipped. It needs no one watching it. It never stops or shuts down the instance and never deletes
a checkpoint.

Progress, all under ~/aeh/logs/analogy_conditions_d_e/:
    queue_status.json   one entry per job
    progress.jsonl      one line per event
    jobs/<id>.log       output of each job

Preflight, before the first job (the queue does not start if any check fails):
    - the frozen evaluation harness and the SLOG and FIM files are those of the earlier
      experiments (the v2 preflight, unchanged);
    - the analogy corpus files and the evaluation-item manifest have the checksums written in
      configs/expected_inputs.json;
    - the files of this folder are listed with their checksums in the log folder.
The overlap check itself is the first job of the queue, and both training jobs require it.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

EXPERIMENT_ID = "analogy_conditions_d_e"
HERE = Path(__file__).resolve().parent
V2_DIR = HERE.parent / "SLOG_FIM_convergence_v2"
# The v2 runner has the same file name as this one, so it is loaded by its path under another name.
_spec = importlib.util.spec_from_file_location("v2_run_queue", V2_DIR / "run_queue.py")
v2q = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = v2q
_spec.loader.exec_module(v2q)               # importing it runs nothing

ROOT, SCRATCH = v2q.ROOT, v2q.SCRATCH
INPUTS = json.loads((HERE / "configs" / "expected_inputs.json").read_text(encoding="utf-8"))
CORPUS = ROOT / "data" / "analogy_corpus" / INPUTS["corpus_version"]


def variables() -> dict:
    v = dict(v2q.VARS)                       # PY, ROOT, CODE, V2, SLOG_*, FIM_*, SUBSET are the same
    v.pop("REPORT", None)
    v.pop("S3_V1", None)
    logs = ROOT / "logs" / EXPERIMENT_ID
    v.update({
        "DE": str(HERE),
        "MODELS": str(ROOT / "models" / EXPERIMENT_ID),
        "CKPT": str(SCRATCH / EXPERIMENT_ID),
        "RESULTS": str(ROOT / "results" / "experiments" / EXPERIMENT_ID),
        "LOGS": str(logs),
        "S3": f"{v2q.S3_BUCKET}/experiments/{EXPERIMENT_ID}",
        "ANALOGY_TRAIN": str(CORPUS / "train.jsonl"),
        "ANALOGY_VAL": str(CORPUS / "validation.jsonl"),
        "EVAL_MANIFEST": str(CORPUS / "aeh_eval_items.jsonl"),
        "EVAL_MANIFEST_SHA256": INPUTS["files"]["EVAL_MANIFEST"]["sha256"],
        "OVERLAP_REPORT": str(logs / "overlap_report.json"),
    })
    return v


def input_problems(variables_: dict) -> list:
    """The analogy corpus and the evaluation-item manifest must be the files that were reviewed."""
    problems = []
    for key, spec in INPUTS["files"].items():
        f = Path(variables_[key])
        if not f.is_file():
            problems.append(f"missing file {f}")
            continue
        got = v2q.sha256_file(f)
        lines = sum(1 for _ in f.open("rb"))
        if got != spec["sha256"] or lines != spec["lines"]:
            problems.append(f"file differs from configs/expected_inputs.json: {f} sha256 {got[:12]} lines {lines}")
    return problems


def preflight(queue_file: Path) -> None:
    problems = input_problems(v2q.VARS)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    manifest = {"recorded_utc": v2q.utc_now(), "experiment_id": EXPERIMENT_ID, "queue_file": str(queue_file),
                "queue_file_sha256": v2q.sha256_file(queue_file),
                "experiment_scripts": {p.relative_to(v2q.CODE).as_posix(): v2q.sha256_file(p)
                                       for p in sorted(HERE.rglob("*"))
                                       if p.is_file() and "__pycache__" not in p.parts and ".pytest_cache" not in p.parts},
                "inputs": {key: v2q.VARS[key] for key in INPUTS["files"]}}
    (v2q.LOGS / f"code_manifest_analogy_conditions_d_e.{stamp}.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if problems:
        for p in problems:
            v2q.say(f"PREFLIGHT FAILED: {p}")
        v2q.record("preflight_failed", problems=problems)
        raise SystemExit(2)
    v2q.say("PREFLIGHT analogy corpus and evaluation-item manifest are the reviewed files")
    _v2_preflight(queue_file)                # harness code, SLOG and FIM files, disk, AWS, GPU


# Point the v2 runner at this experiment. Its functions read these names when they are called.
v2q.EXPERIMENT_ID = EXPERIMENT_ID
v2q.VARS = variables()
v2q.LOGS = Path(v2q.VARS["LOGS"])
v2q.STATUS = v2q.LOGS / "queue_status.json"
v2q.PROGRESS = v2q.LOGS / "progress.jsonl"
_v2_preflight = v2q.preflight
v2q.preflight = preflight


def main() -> int:
    # Never fall back to the v2 queue file: this runner always names its own.
    if "--queue" not in sys.argv:
        sys.argv += ["--queue", str(HERE / "configs" / "queue.json")]
    os.environ.setdefault("AEH_ROOT", str(ROOT))
    return v2q.main()


if __name__ == "__main__":
    raise SystemExit(main())
