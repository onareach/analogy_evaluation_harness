#!/usr/bin/env python3
"""Read-only progress report of the analogy_conditions_d_e queue. Standard library only.

    python3 queue_status.py            # the report
    python3 queue_status.py --json     # the same figures as JSON

On the training machine it is reached through ~/aeh/logs/analogy_conditions_d_e/status.sh
(written by ops/launch_queue.sh). From the Mac:

    ssh t4 '~/aeh/logs/analogy_conditions_d_e/status.sh'

It reads the queue's own records and the trainer's logs and writes nothing:

    ~/aeh/logs/analogy_conditions_d_e/queue_status.json, progress.jsonl
    ~/aeh/models/analogy_conditions_d_e/<run id>/updates.jsonl, history.json, checkpoints.json,
        checkpoint_manifest.json, run_summary.json
    ~/aeh/results/experiments/analogy_conditions_d_e/<run id>/<label>/

It selects nothing and compares nothing: the benchmark figures it prints are those the frozen
harness wrote for the fixed-budget final checkpoints.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

EXPERIMENT_ID = "analogy_conditions_d_e"
HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("AEH_ROOT", Path.home() / "aeh"))
SCRATCH = Path(os.environ.get("AEH_SCRATCH", "/opt/dlami/nvme/aeh"))
LOGS = ROOT / "logs" / EXPERIMENT_ID
MODELS = ROOT / "models" / EXPERIMENT_ID
RESULTS = ROOT / "results" / "experiments" / EXPERIMENT_ID
QUEUE = HERE.parent / "configs" / "queue.json"
INPUTS = HERE.parent / "configs" / "expected_inputs.json"
RUNS = {"condition_d_lr1e-4_seed42": "D", "condition_e1_lr1e-4_seed42": "E1"}
EXAMPLES_PER_UPDATE = 16          # batch 2 x 8 accumulated
RECENT = 60                       # updates of a stream over which a recent loss and rate are taken


def load(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def lines(path: Path) -> list:
    out = []
    try:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    try:
                        out.append(json.loads(line))
                    except ValueError:
                        pass                      # a line being written
    except OSError:
        pass
    return out


def utc(text: str | None) -> float | None:
    if not text:
        return None
    return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()


def hours(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    return f"{seconds / 3600:.1f} h"


def clock(seconds_from_now: float) -> str:
    return datetime.fromtimestamp(time.time() + seconds_from_now, timezone.utc).strftime("%b %d %H:%M UTC")


def budget_of(job: dict) -> dict:
    cmd = job["cmd"]
    pattern = cmd[cmd.index("--pattern") + 1].split(",")
    cycles = int(cmd[cmd.index("--cycles") + 1])
    return {s: pattern.count(s) * cycles for s in "SAI"} | {"total": len(pattern) * cycles, "cycles": cycles}


def run_report(run_id: str, budget: dict, train_lines: int) -> dict:
    out = MODELS / run_id
    updates = lines(out / "updates.jsonl")
    history = load(out / "history.json", {})
    report: dict = {"run_id": run_id, "started": bool(updates), "budget": budget}
    if not updates:
        return report
    last = updates[-1]
    done = {s: last.get(s, 0) for s in "SAI"} | {"total": last["total"], "cycles": last["cycle"]}
    report["updates"] = done
    report["analogy_passes_over_training_file"] = round(done["A"] * EXAMPLES_PER_UPDATE / train_lines, 2) if train_lines else None
    recent = {}
    for s in "SAI":
        mine = [u for u in updates if u["stream"] == s][-RECENT:]
        if mine:
            recent[s] = {"updates": len(mine), "loss": round(sum(u["loss_mean"] for u in mine) / len(mine), 4),
                         "seconds_per_update": round(sum(u["seconds"] for u in mine) / len(mine), 2),
                         "gpu_peak_mb": max(u.get("gpu_peak_mb") or 0 for u in mine)}
    report["recent_training"] = recent
    report["truncated"] = sum(u.get("truncated_sources", 0) + u.get("truncated_targets", 0) for u in updates)
    # Remaining time of the job from the wall-clock rate of the last updates, which includes
    # validation, generation passes and checkpoints that fell among them.
    window = updates[-min(len(updates), 400):]
    left = budget["total"] - done["total"]
    if len(window) > 20 and left > 0:
        rate = (window[-1]["t"] - window[0]["t"]) / (len(window) - 1)
        report["seconds_left"] = left * rate
    elif left <= 0:
        report["seconds_left"] = 0.0
    report["last_update_age_seconds"] = round(time.time() - last["t"])
    report["elapsed_seconds"] = last["t"] - updates[0]["t"]
    validation = {}
    for key in ("validation_analogy", "validation_fim_heldout", "validation_slog_dev"):
        rows = history.get(key) or []
        if rows:
            validation[key] = [{"cycle": r["cycles_done"], "loss": round(r["loss"], 4)} for r in rows]
    report["validation"] = validation
    generation = {}
    for key in ("generation_analogy", "generation_fim_heldout", "generation_slog_dev_subset"):
        rows = history.get(key) or []
        if rows:
            generation[key] = [{"cycle": r["cycles_done"], "exact_match": round(r["exact_match"], 4)} for r in rows]
    report["generation"] = generation
    report["resume_events"] = len(history.get("resume_events") or [])
    report["checkpoint_problems"] = history.get("checkpoint_problems") or []
    kept = load(out / "checkpoints.json", {})
    archived = (load(out / "checkpoint_manifest.json", {}) or {}).get("checkpoints", {})
    report["checkpoints"] = {
        "kept_on_disk": sorted(n for n, e in kept.items() if e.get("kind") == "kept"),
        "saved_state_at_cycle": (kept.get("resume") or {}).get("cycles_done"),
        "verified_on_s3": sorted(n for n, e in archived.items() if e.get("verified")),
    }
    summary = load(out / "run_summary.json")
    if summary:
        report["finished"] = {"stop_reason": summary.get("stop_reason"), "training_complete": summary.get("training_complete")}
    return report


def results_report() -> list:
    out = []
    if not RESULTS.is_dir():
        return out
    for record in sorted(RESULTS.glob("*/*/eval_record.*.json")):
        e = load(record, {})
        entry = {"run_id": e.get("run_id"), "label": e.get("label"), "task": e.get("task"),
                 "finished_utc": e.get("finished_utc"), "exit_code": e.get("exit_code")}
        folder = record.parent
        if e.get("task") == "analogy":
            h = load(folder / "analogy" / "analogy.headline.json")
            if h:
                entry["analogy_pooled"] = {k: h["analogy_pooled"][k] for k in ("n", "correct", "accuracy", "macro_accuracy")}
                entry["controls_pooled"] = {k: h["controls_pooled"][k] for k in ("n", "correct", "accuracy")}
                entry["per_benchmark"] = {b: round(v["accuracy"], 4) for b, v in h["per_benchmark"].items()}
        elif e.get("task") == "slog":
            for split in ("test", "gen"):
                s = load(folder / "slog" / f"{split}.summary.json")
                if s:
                    entry[f"slog_{split}"] = {k: s[k] for k in ("n", "correct", "exact_match")}
        out.append(entry)
    return out


def gather() -> dict:
    status = load(LOGS / "queue_status.json", {"jobs": {}})
    queue = load(QUEUE, {"jobs": []})
    inputs = load(INPUTS, {})
    train_lines = (inputs.get("files", {}).get("ANALOGY_TRAIN") or {}).get("lines", 0)
    jobs, budgets = [], {}
    for job in queue["jobs"]:
        e = status["jobs"].get(job["id"], {})
        jobs.append({"id": job["id"], "status": e.get("status", "pending"), "started_utc": e.get("started_utc"),
                     "finished_utc": e.get("finished_utc"), "hours": e.get("hours"), "exit_code": e.get("exit_code"),
                     "attempts": e.get("attempts"), "note": e.get("note"), "est_hours": job.get("est_hours", 0)})
        if "--run-id" in job["cmd"] and "--pattern" in job["cmd"]:
            budgets[job["cmd"][job["cmd"].index("--run-id") + 1]] = (job["id"], budget_of(job))
    runs = {run_id: run_report(run_id, budget, train_lines) for run_id, (_, budget) in budgets.items()}
    # Time left: the running job from its own rate (training) or its estimate less the time spent; pending jobs
    # from their estimates. Skipped and failed jobs count nothing.
    left = 0.0
    for j in jobs:
        if j["status"] == "running":
            run = next((runs[r] for r, (jid, _) in budgets.items() if jid == j["id"]), None)
            spent = time.time() - (utc(j["started_utc"]) or time.time())
            if run and run.get("seconds_left") is not None:
                left += run["seconds_left"]
            else:
                left += max(0.0, j["est_hours"] * 3600 - spent)
        elif j["status"] == "pending":
            left += j["est_hours"] * 3600
    events = lines(LOGS / "progress.jsonl")
    trouble = [e for e in events if e.get("event") in ("preflight_failed", "job_retry", "job_skipped") or
               (e.get("event") == "job_end" and e.get("result") not in ("done", None))]
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip() if shutil.which("nvidia-smi") else "-"
    disk = {}
    for name, path in (("root", ROOT), ("checkpoint disk", SCRATCH)):
        if path.exists():
            disk[name] = round(shutil.disk_usage(path).free / 1e9, 1)
    session = subprocess.run(["tmux", "has-session", "-t", EXPERIMENT_ID], capture_output=True).returncode == 0 \
        if shutil.which("tmux") else None
    return {"now_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "state": status.get("state", "not started"), "queue_started_utc": status.get("queue_started_utc"),
            "queue_finished_utc": status.get("queue_finished_utc"), "current_job": status.get("current_job"),
            "tmux_session_alive": session, "corpus": {"version": inputs.get("corpus_version"), "files": inputs.get("files")},
            "jobs": jobs, "seconds_left_estimate": left, "runs": runs, "evaluation_results": results_report(),
            "trouble": trouble[-10:], "gpu": gpu, "free_gb": disk}


def show(r: dict) -> None:
    print(f"{EXPERIMENT_ID}   state: {r['state']}   now {r['now_utc']}   tmux session alive: {r['tmux_session_alive']}")
    files = r["corpus"]["files"] or {}
    print(f"corpus {r['corpus']['version']}: train {files.get('ANALOGY_TRAIN', {}).get('sha256', '-')[:12]} "
          f"({files.get('ANALOGY_TRAIN', {}).get('lines')} lines), validation "
          f"{files.get('ANALOGY_VAL', {}).get('sha256', '-')[:12]} ({files.get('ANALOGY_VAL', {}).get('lines')} lines)")
    if r["queue_started_utc"]:
        since = time.time() - utc(r["queue_started_utc"])
        print(f"queue started {r['queue_started_utc']} ({hours(since)} ago)"
              + (f"; finished {r['queue_finished_utc']}" if r["queue_finished_utc"] else
                 f"; estimated time left {hours(r['seconds_left_estimate'])}, done about {clock(r['seconds_left_estimate'])}"))
    print("\nQUEUE")
    for j in r["jobs"]:
        when = ""
        if j["started_utc"]:
            when = f"{j['started_utc']} -> {j['finished_utc'] or '...'}"
            if j["hours"] is not None:
                when += f" ({j['hours']:.2f} h)"
        else:
            when = f"(estimate {j['est_hours']} h)"
        extra = "".join(f"  {k} {j[k]}" for k in ("exit_code", "attempts", "note") if j.get(k) not in (None, 0, 1))
        mark = ">>" if j["status"] == "running" else "  "
        print(f"{mark} {j['status']:18s} {j['id']:26s} {when}{extra}")
    for run_id, run in r["runs"].items():
        b = run["budget"]
        print(f"\nCONDITION {RUNS.get(run_id, run_id)}   {run_id}")
        if not run["started"]:
            print(f"  not started. Budget: S {b['S']}, A {b['A']}, I {b['I']}, total {b['total']} updates in {b['cycles']} cycles")
            continue
        u = run["updates"]
        print(f"  updates   total {u['total']} of {b['total']}   cycle {u['cycles']} of {b['cycles']}   "
              + "   ".join(f"{name} {u[s]} of {b[s]}" for s, name in (("S", "SLOG"), ("A", "analogy"), ("I", "FIM")) if b[s]))
        print(f"  analogy passes over the training file so far: {run['analogy_passes_over_training_file']}"
              f"   truncated inputs or outputs: {run['truncated']}")
        for s, name in (("S", "SLOG"), ("A", "analogy"), ("I", "FIM")):
            t = run["recent_training"].get(s)
            if t:
                print(f"  training loss, last {t['updates']} {name} updates: {t['loss']:.4f}   "
                      f"{t['seconds_per_update']} s an update   peak GPU memory {t['gpu_peak_mb']} MB")
        for key, name in (("validation_analogy", "analogy validation loss"), ("validation_fim_heldout", "FIM held-out loss"),
                          ("validation_slog_dev", "SLOG development loss")):
            rows = run["validation"].get(key)
            if rows:
                print(f"  {name} by cycle: " + "  ".join(f"C{x['cycle']} {x['loss']:.4f}" for x in rows))
        for key, name in (("generation_analogy", "analogy validation exact match (unique answers)"),
                          ("generation_fim_heldout", "FIM held-out exact match"),
                          ("generation_slog_dev_subset", "SLOG development-subset exact match")):
            rows = run["generation"].get(key)
            if rows:
                print(f"  {name} by cycle: " + "  ".join(f"C{x['cycle']} {x['exact_match']:.3f}" for x in rows))
        c = run["checkpoints"]
        print(f"  kept checkpoints on disk: {', '.join(c['kept_on_disk']) or 'none yet'}   "
              f"verified on S3: {', '.join(c['verified_on_s3']) or 'none yet'}   saved state at cycle {c['saved_state_at_cycle']}")
        if run.get("finished"):
            print(f"  finished: {run['finished']['stop_reason']}, training complete: {run['finished']['training_complete']}"
                  f"   training time {hours(run['elapsed_seconds'])}")
        else:
            print(f"  elapsed {hours(run['elapsed_seconds'])}   estimated time left for this job {hours(run.get('seconds_left'))}"
                  f"   last update {run['last_update_age_seconds']} s ago")
        if run["resume_events"] or run["checkpoint_problems"]:
            print(f"  resumed {run['resume_events']} time(s); checkpoint problems: {run['checkpoint_problems'] or 'none'}")
    print("\nEVALUATION RESULTS (fixed-budget final checkpoints; nothing is selected from them)")
    if not r["evaluation_results"]:
        print("  none yet")
    for e in r["evaluation_results"]:
        head = f"  {RUNS.get(e['run_id'], e['run_id'])} {e['label']} {e['task']}"
        if e.get("finished_utc") is None:
            print(f"{head}: running or interrupted")
        elif e["task"] == "analogy" and "analogy_pooled" in e:
            a, c = e["analogy_pooled"], e["controls_pooled"]
            print(f"{head}: 8 analogy benchmarks {a['correct']}/{a['n']} = {a['accuracy']:.4f} (macro {a['macro_accuracy']:.4f}); "
                  f"PIQA and COPA {c['correct']}/{c['n']} = {c['accuracy']:.4f}")
            print("      " + "  ".join(f"{b} {v:.3f}" for b, v in sorted(e["per_benchmark"].items())))
        elif e["task"] == "slog":
            print(f"{head}: " + "; ".join(
                f"{name} {e[k]['correct']}/{e[k]['n']} = {e[k]['exact_match']:.4f}"
                for k, name in (("slog_test", "test (IID)"), ("slog_gen", "gen (OOD)")) if k in e) + f"   exit {e['exit_code']}")
        else:
            print(f"{head}: exit {e['exit_code']}")
    print("\nINTERRUPTIONS AND ERRORS")
    if not r["trouble"]:
        print("  none recorded")
    for e in r["trouble"]:
        print("  " + json.dumps(e)[:220])
    print(f"\nGPU (utilization, memory used, total): {r['gpu']}   free disk GB: {r['free_gb']}")
    print(f"logs: {LOGS}/jobs/<job>.log   console: {LOGS}/queue.console.log")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    report = gather()
    if args.json:
        print(json.dumps(report, indent=1))
    else:
        show(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
