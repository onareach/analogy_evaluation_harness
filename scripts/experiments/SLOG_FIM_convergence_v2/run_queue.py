#!/usr/bin/env python3
"""Sequential job queue for SLOG_FIM_convergence_v2 (run it inside tmux on EC2).

    ~/aeh/env/bin/python run_queue.py --queue configs/queue.json      # run the queue
    python3 run_queue.py --queue configs/queue.json --status          # show progress and exit

Jobs run one at a time, in the order of the queue file.  The file is read again
before every job, so jobs can be appended while the queue is running.  A job
that fails is recorded and the queue moves on; jobs that require it are skipped.
Finished jobs are not run again when the queue is restarted; an interrupted job
is (training jobs continue from their own resume state).

The queue never stops or shuts down the instance and never deletes a checkpoint.

Progress, all under ~/aeh/logs/SLOG_FIM_convergence_v2/:
    queue_status.json   one entry per job: pending / running / done / failed / skipped
    progress.jsonl      one line per event
    jobs/<id>.log       output of each job
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

EXPERIMENT_ID = "SLOG_FIM_convergence_v2"
HERE = Path(__file__).resolve().parent
CODE = HERE.parents[2]
ROOT = Path(os.environ.get("AEH_ROOT", "~/aeh")).expanduser()
SCRATCH = Path(os.environ.get("AEH_SCRATCH", "/opt/dlami/nvme/aeh"))
S3_BUCKET = os.environ.get("AEH_S3_BUCKET", "s3://your-bucket")

VARS = {
    "PY": sys.executable,
    "ROOT": str(ROOT),
    "CODE": str(CODE),
    "V2": str(HERE),
    "MODELS": str(ROOT / "models" / EXPERIMENT_ID),
    "CKPT": str(SCRATCH / EXPERIMENT_ID),
    "RESULTS": str(ROOT / "results" / "experiments" / "slog_fim_convergence_v2"),
    "LOGS": str(ROOT / "logs" / EXPERIMENT_ID),
    "S3": f"{S3_BUCKET}/experiments/{EXPERIMENT_ID}",
    "S3_V1": f"{S3_BUCKET}/experiments/SLOG_FIM_convergence_v1",
    "SLOG_TRAIN": str(ROOT / "data/raw/slog/data/cogs_LF/train.tsv"),
    "SLOG_DEV": str(ROOT / "data/raw/slog/data/cogs_LF/dev.tsv"),
    "FIM_TRAIN": str(ROOT / "data/fim/v1/fim_v1_train_pilot_exheld.jsonl"),
    "FIM_HELDOUT": str(ROOT / "data/fim/v1/pilot_eval/instr_heldout.jsonl"),
    "SUBSET": str(HERE / "configs" / "slog_dev_subset_ids.json"),
    # The summary-report tool is installed separately (its own read-only folder), after the queue starts.
    "REPORT": str(ROOT / "exec_snapshots" / EXPERIMENT_ID / "report_tool"),
}
LOGS = Path(VARS["LOGS"])
STATUS = LOGS / "queue_status.json"
PROGRESS = LOGS / "progress.jsonl"

MIN_ROOT_FREE_GB = 4
MIN_SCRATCH_FREE_GB = 60


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def say(msg: str) -> None:
    line = f"[{utc_now()}] {msg}"
    print(line, flush=True)
    with (LOGS / "queue.log").open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def record(event: str, **fields) -> None:
    with PROGRESS.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"time": utc_now(), "event": event, **fields}) + "\n")


def load_status() -> dict:
    if STATUS.is_file():
        return json.loads(STATUS.read_text(encoding="utf-8"))
    return {"experiment_id": EXPERIMENT_ID, "jobs": {}, "order": []}


def save_status(status: dict) -> None:
    status["updated_utc"] = utc_now()
    tmp = STATUS.with_name(STATUS.name + ".tmp")
    tmp.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    tmp.replace(STATUS)


def load_queue(path: Path) -> list:
    jobs = json.loads(path.read_text(encoding="utf-8"))["jobs"]
    ids = [j["id"] for j in jobs]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate job ids in the queue file")
    return jobs


def fill(cmd: list) -> list:
    return [str(c).format(**VARS) for c in cmd]


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 2**30


def gpu_processes() -> list:
    p = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                        "--format=csv,noheader"], capture_output=True, text=True)
    return [l.strip() for l in p.stdout.splitlines() if l.strip()]


def preflight(queue_file: Path) -> None:
    say("PREFLIGHT start")
    cfg = json.loads((HERE / "configs" / "expected_hashes.json").read_text(encoding="utf-8"))
    problems = []
    # 1. The frozen evaluation harness and the v1 helper code must be the files that ran before.
    for rel, expected in cfg["frozen_code"].items():
        f = CODE / rel
        got = sha256_file(f) if f.is_file() else "missing"
        if got != expected:
            problems.append(f"code differs from the executed v1 version: {rel} ({got[:12]} vs {expected[:12]})")
    # 2. Data files.
    for key, spec in cfg["data"].items():
        f = Path(VARS[key])
        if not f.is_file():
            problems.append(f"missing data file {f}")
            continue
        got = sha256_file(f)
        lines = sum(1 for _ in f.open("rb"))
        if got != spec["sha256"] or lines != spec["lines"]:
            problems.append(f"data file differs: {f} sha256 {got[:12]} lines {lines}")
    if not problems:
        held = {json.loads(l)["id"] for l in open(VARS["FIM_HELDOUT"], encoding="utf-8") if l.strip()}
        train = {json.loads(l)["id"] for l in open(VARS["FIM_TRAIN"], encoding="utf-8") if l.strip()}
        if held & train:
            problems.append(f"{len(held & train)} held-out FIM items are in the FIM training file")
        split = lambda p: {tuple(l.rstrip("\n").split("\t")[:2]) for l in open(p, encoding="utf-8")}  # noqa: E731
        tr, dv = split(VARS["SLOG_TRAIN"]), split(VARS["SLOG_DEV"])
        te = split(str(Path(VARS["SLOG_DEV"]).with_name("test.tsv")))
        if (tr & dv) or (tr & te) or (dv & te):
            problems.append("SLOG train / dev / test are not disjoint")
    # 3. Disk.
    scratch = Path(VARS["CKPT"])
    try:
        scratch.mkdir(parents=True, exist_ok=True)
        (scratch / ".write_test").write_text("ok")
        (scratch / ".write_test").unlink()
    except OSError as err:
        problems.append(f"checkpoint folder not writable: {scratch} ({err})")
    else:
        if free_gb(scratch) < MIN_SCRATCH_FREE_GB:
            problems.append(f"checkpoint disk has {free_gb(scratch):.0f} GB free, need {MIN_SCRATCH_FREE_GB}")
    if free_gb(ROOT) < MIN_ROOT_FREE_GB:
        problems.append(f"root disk has {free_gb(ROOT):.1f} GB free, need {MIN_ROOT_FREE_GB}")
    # 4. S3 access and GPU.
    if subprocess.run(["aws", "sts", "get-caller-identity"], capture_output=True).returncode != 0:
        problems.append("no AWS credentials (aws sts get-caller-identity failed)")
    if subprocess.run(["nvidia-smi"], capture_output=True).returncode != 0:
        problems.append("nvidia-smi failed")
    others = gpu_processes()
    if others:
        problems.append(f"other processes are using the GPU: {others}")
    # 5. Record exactly which code is about to run.
    manifest = {"recorded_utc": utc_now(), "code_dir": str(CODE), "queue_file": str(queue_file),
                "queue_file_sha256": sha256_file(queue_file),
                "experiment_scripts": {p.relative_to(CODE).as_posix(): sha256_file(p)
                                       for p in sorted(HERE.rglob("*")) if p.is_file() and "__pycache__" not in p.parts},
                "frozen_code": {rel: sha256_file(CODE / rel) for rel in cfg["frozen_code"] if (CODE / rel).is_file()},
                "added_module": {"aeh/lf_relational_metrics.py": sha256_file(CODE / "aeh/lf_relational_metrics.py")},
                "python": sys.executable}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (LOGS / f"code_manifest.{stamp}.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True)
    (LOGS / f"pip_freeze.{stamp}.txt").write_text(freeze.stdout, encoding="utf-8")
    if manifest["added_module"]["aeh/lf_relational_metrics.py"] != cfg["added_module"]["aeh/lf_relational_metrics.py"]:
        problems.append("aeh/lf_relational_metrics.py differs from the version used for earlier micro-F1 results")
    if problems:
        for p in problems:
            say(f"PREFLIGHT FAILED: {p}")
        record("preflight_failed", problems=problems)
        raise SystemExit(2)
    say(f"PREFLIGHT ok (root {free_gb(ROOT):.1f} GB free, checkpoint disk {free_gb(scratch):.0f} GB free)")
    record("preflight_ok", root_free_gb=round(free_gb(ROOT), 1), scratch_free_gb=round(free_gb(scratch)))


def run_job(job: dict, status: dict) -> str:
    """Run one job.  A job with "retries": N is started again up to N times after a failure (training
    jobs continue from their own last saved state); exit codes in "no_retry_exit_codes" are final."""
    result = run_job_once(job, status)
    tries = 0
    while result == "failed" and tries < int(job.get("retries", 0)) \
            and status["jobs"][job["id"]].get("exit_code") not in job.get("no_retry_exit_codes", [4]):
        tries += 1
        say(f"JOB retry {job['id']} ({tries} of {job['retries']}) in 60 s")
        record("job_retry", job=job["id"], attempt=tries)
        time.sleep(60)
        result = run_job_once(job, status)
    return result


def run_job_once(job: dict, status: dict) -> str:
    jid = job["id"]
    log_path = LOGS / "jobs" / f"{jid}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = fill(job["cmd"])
    entry = status["jobs"].setdefault(jid, {})
    entry.update({"status": "running", "started_utc": utc_now(), "finished_utc": None, "exit_code": None,
                  "log": str(log_path), "description": job.get("description", ""),
                  "attempts": entry.get("attempts", 0) + 1})
    status["current_job"] = jid
    save_status(status)
    say(f"JOB start {jid}: {job.get('description', '')}")
    record("job_start", job=jid, cmd=cmd)
    others = gpu_processes()
    if others:
        say(f"WARNING other GPU processes present before {jid}: {others}")
    t0 = time.time()
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(f"\n===== {utc_now()} attempt {entry['attempts']}: {' '.join(cmd)}\n")
        fh.flush()
        proc = subprocess.Popen(cmd, cwd=str(CODE), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, errors="replace")
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            fh.write(line)
            fh.flush()
        code = proc.wait()
    hours = (time.time() - t0) / 3600
    if code in job.get("ok_exit_codes", [0]):
        result = "done"
    elif code in job.get("skip_exit_codes", [3]):
        result = "skipped"
    else:
        result = "failed"
    entry.update({"status": result, "finished_utc": utc_now(), "exit_code": code, "hours": round(hours, 3)})
    status["current_job"] = None
    save_status(status)
    say(f"JOB {result} {jid} (exit {code}, {hours:.2f} h)")
    record("job_end", job=jid, result=result, exit_code=code, hours=round(hours, 3))
    # Keep a copy of the logs on S3 after every job (small files; failure here is not fatal).
    subprocess.run(["aws", "s3", "sync", str(LOGS), f"{VARS['S3']}/logs/", "--only-show-errors"], check=False)
    return result


def show_status(queue_file: Path) -> int:
    status = load_status()
    jobs = load_queue(queue_file) if queue_file.is_file() else []
    print(f"{EXPERIMENT_ID} queue   state: {status.get('state', 'not started')}   "
          f"updated {status.get('updated_utc', '-')}   now {utc_now()}")
    for job in jobs:
        e = status["jobs"].get(job["id"], {})
        when = ""
        if e.get("started_utc"):
            when = f"{e['started_utc']} -> {e.get('finished_utc') or '...'}"
            if e.get("hours") is not None:
                when += f" ({e['hours']:.2f} h)"
        print(f"  {e.get('status', 'pending'):18s} {job['id']:38s} {when}")
    current = status.get("current_job")
    if current:
        log_path = Path(status["jobs"][current]["log"])
        print(f"\ncurrent job: {current}   log: {log_path}")
        if log_path.is_file():
            tail = [l for l in log_path.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
            vals = [l for l in tail if "val@" in l or "extra-val@" in l or "milestone" in l or "RESTORE" in l
                    or "archive " in l]
            for l in vals[-6:]:
                print("  " + l[-200:])
            print("  ...")
            for l in tail[-3:]:
                print("  " + l[-200:])
    models = Path(VARS["MODELS"])
    if models.is_dir():
        print("\ncheckpoints verified on S3:")
        for mf in sorted(models.glob("*/checkpoint_manifest.json")):
            entries = json.loads(mf.read_text(encoding="utf-8")).get("checkpoints", {})
            names = [f"{n} (S{e.get('semantic_updates')})" for n, e in sorted(entries.items()) if e.get("verified")]
            print(f"  {mf.parent.name}: {', '.join(names) if names else 'none yet'}")
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"],
                         capture_output=True, text=True)
    print(f"\nGPU: {gpu.stdout.strip()}   root free {free_gb(ROOT):.1f} GB"
          + (f"   checkpoint disk free {free_gb(SCRATCH):.0f} GB" if SCRATCH.exists() else ""))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queue", type=Path, default=HERE / "configs" / "queue.json")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--retry-failed", action="store_true", help="run failed and skipped jobs again")
    ap.add_argument("--skip-preflight", action="store_true")
    args = ap.parse_args()
    queue_file = args.queue.expanduser().resolve()
    if args.status:
        return show_status(queue_file)

    LOGS.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("AEH_ROOT", str(ROOT))
    os.environ.setdefault("HF_HOME", str(ROOT / "data" / "hf_cache"))
    lock = LOGS / "queue.pid"
    if lock.is_file():
        old = lock.read_text().strip()
        if old.isdigit() and Path(f"/proc/{old}").exists():
            raise SystemExit(f"the queue is already running (pid {old})")
    lock.write_text(str(os.getpid()))

    status = load_status()
    for jid, e in status["jobs"].items():
        if e.get("status") == "running":              # interrupted earlier
            e["status"] = "pending"
            e["note"] = "interrupted; will run again"
        elif args.retry_failed and e.get("status") in ("failed", "skipped", "skipped_dependency"):
            e["status"] = "pending"
    status.update({"state": "running", "runner_pid": os.getpid(), "queue_file": str(queue_file),
                   "queue_started_utc": utc_now(), "current_job": None})
    save_status(status)
    say(f"QUEUE start {EXPERIMENT_ID} ({queue_file}) pid {os.getpid()}")
    record("queue_start", queue_file=str(queue_file))
    if not args.skip_preflight:
        preflight(queue_file)

    while True:
        jobs = load_queue(queue_file)                 # re-read: jobs may have been appended
        status["order"] = [j["id"] for j in jobs]
        nxt = None
        for job in jobs:
            e = status["jobs"].get(job["id"], {})
            if e.get("status") in ("done", "failed", "skipped", "skipped_dependency"):
                continue
            blocked = [r for r in job.get("requires", [])
                       if status["jobs"].get(r, {}).get("status") != "done"]
            if blocked:
                status["jobs"][job["id"]] = {"status": "skipped_dependency", "finished_utc": utc_now(),
                                             "note": f"requires {blocked}",
                                             "description": job.get("description", "")}
                save_status(status)
                say(f"JOB skipped {job['id']}: requires {blocked}")
                record("job_skipped", job=job["id"], requires=blocked)
                continue
            nxt = job
            break
        if nxt is None:
            break
        run_job(nxt, status)

    status["state"] = "finished"
    status["queue_finished_utc"] = utc_now()
    save_status(status)
    counts = {}
    for e in status["jobs"].values():
        counts[e["status"]] = counts.get(e["status"], 0) + 1
    say(f"QUEUE finished: {counts}.  The instance is left running.")
    record("queue_finished", counts=counts)
    subprocess.run(["aws", "s3", "sync", str(LOGS), f"{VARS['S3']}/logs/", "--only-show-errors"], check=False)
    lock.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
