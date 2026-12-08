"""The queue of conditions D and E1: configs/queue.json, configs/expected_inputs.json, run_queue.py.

Nothing is run here; the files are read and checked against one another.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
import time
from pathlib import Path

import pytest

DE = Path(__file__).resolve().parents[1]
REPO = DE.parents[2]
sys.path.insert(0, str(DE))

import cli  # noqa: E402
import run_queue  # noqa: E402

QUEUE = json.loads((DE / "configs" / "queue.json").read_text(encoding="utf-8"))
JOBS = {job["id"]: job for job in QUEUE["jobs"]}
INPUTS = json.loads((DE / "configs" / "expected_inputs.json").read_text(encoding="utf-8"))


def test_the_runner_points_at_this_experiment_and_never_at_the_v2_folders():
    v = run_queue.v2q.VARS
    for key in ("MODELS", "CKPT", "RESULTS", "LOGS", "S3"):
        assert "analogy_conditions_d_e" in v[key], key
        assert "SLOG_FIM_convergence_v2" not in v[key] and "slog_fim_convergence_v2" not in v[key], key
    assert run_queue.v2q.EXPERIMENT_ID == "analogy_conditions_d_e"
    assert run_queue.v2q.STATUS.parent == Path(v["LOGS"])
    assert run_queue.v2q.preflight is run_queue.preflight


def test_every_placeholder_of_every_job_is_defined():
    for job in QUEUE["jobs"]:
        for word in job["cmd"]:
            for name in re.findall(r"\{(\w+)\}", word):
                assert name in run_queue.v2q.VARS, (job["id"], name)
        run_queue.v2q.fill(job["cmd"])


def test_training_commands_are_those_of_the_condition_files():
    for job_id, name in (("01_d_train", "condition_d.json"), ("05_e1_train", "condition_e1.json")):
        config = json.loads((DE / "configs" / name).read_text(encoding="utf-8"))
        assert JOBS[job_id]["cmd"] == config["cmd"], job_id


def test_training_commands_parse_and_carry_the_approved_budgets():
    expected = {"01_d_train": ("A,A,I", {"S": 0, "A": 2500, "I": 1250, "total": 3750}),
                "05_e1_train": ("S,S,A,S,S,A,I", {"S": 5000, "A": 2500, "I": 1250, "total": 8750})}
    import streams
    for job_id, (pattern, budget) in expected.items():
        argv = run_queue.v2q.fill(JOBS[job_id]["cmd"])[2:]
        args = cli.build_parser({}, "").parse_args(argv)
        assert args.pattern == pattern and args.cycles == 1250
        assert streams.budget(streams.parse_pattern(args.pattern), args.cycles) == budget
        assert (args.seed, args.seed_a, args.lr, args.warmup_cycles) == (42, 42, 1e-4, 17)
        assert (args.max_source_len_a, args.max_target_len_a) == (512, 128)
        assert args.overlap_report is not None and not args.smoke
        assert not args.run_id.startswith("smoke_")


def test_both_runs_differ_only_where_they_should():
    d = run_queue.v2q.fill(JOBS["01_d_train"]["cmd"])
    e = run_queue.v2q.fill(JOBS["05_e1_train"]["cmd"])

    def options(argv):
        out, key = {}, None
        for word in argv[2:]:
            if word.startswith("--"):
                key = word
                out[key] = []
            else:
                out[key].append(word)
        return out

    od, oe = options(d), options(e)
    differing = {k for k in set(od) | set(oe) if od.get(k) != oe.get(k)}
    assert differing == {"--run-id", "--out", "--ckpt-dir", "--pattern", "--semantic-train", "--semantic-dev",
                         "--dev-subset-ids", "--slog-val-every-cycles", "--max-hours"}


def test_jobs_require_what_they_need_and_come_after_it():
    order = [job["id"] for job in QUEUE["jobs"]]
    assert order == sorted(order) and len(set(order)) == len(order)
    for job in QUEUE["jobs"]:
        for needed in job.get("requires", []):
            assert order.index(needed) < order.index(job["id"]), job["id"]
    assert JOBS["01_d_train"]["requires"] == ["00_overlap_check"]
    assert JOBS["05_e1_train"]["requires"] == ["00_overlap_check"]
    for job_id, job in JOBS.items():
        if "eval_checkpoint.py" in " ".join(job["cmd"]):
            run = "01_d_train" if "condition_d_" in " ".join(job["cmd"]) else "05_e1_train"
            assert job["requires"] == [run], job_id


def test_evaluation_jobs_use_the_final_checkpoint_and_the_frozen_tools():
    evaluations = [job for job in QUEUE["jobs"] if "eval_checkpoint.py" in " ".join(job["cmd"])]
    assert len(evaluations) == 4
    for job in evaluations:
        cmd = job["cmd"]
        assert cmd[1] == "{V2}/eval_checkpoint.py"
        assert cmd[cmd.index("--model-dir") + 1].endswith("/ckpt_C01250")
        assert cmd[cmd.index("--label") + 1] == "final"
        assert cmd[cmd.index("--task") + 1] in ("analogy", "slog")
        assert "--smoke-limit" not in cmd
    tasks = sorted((cmd := job["cmd"])[cmd.index("--task") + 1] + ":" + cmd[cmd.index("--run-id") + 1][:11]
                   for job in evaluations)
    assert tasks == ["analogy:condition_d", "analogy:condition_e", "slog:condition_d", "slog:condition_e"]


def test_a_training_job_that_must_not_be_repeated_is_not_retried():
    for job_id in ("01_d_train", "05_e1_train"):
        job = JOBS[job_id]
        assert job["retries"] >= 1
        assert 10 not in job["no_retry_exit_codes"]            # stopped by --max-hours: continue
        for code in (4, 6, 7, 8, 11):                          # restore failed, overlap, resume, run id, non-finite
            assert code in job["no_retry_exit_codes"]


def test_the_overlap_job_checks_the_files_the_trainer_is_given():
    cmd = JOBS["00_overlap_check"]["cmd"]
    assert cmd[cmd.index("--train") + 1] == "{ANALOGY_TRAIN}"
    assert cmd[cmd.index("--validation") + 1] == "{ANALOGY_VAL}"
    assert cmd[cmd.index("--out") + 1] == "{OVERLAP_REPORT}"
    assert cmd[cmd.index("--manifest-sha256") + 1] == "{EVAL_MANIFEST_SHA256}"
    assert run_queue.v2q.VARS["EVAL_MANIFEST_SHA256"] == INPUTS["files"]["EVAL_MANIFEST"]["sha256"]
    for job_id in ("01_d_train", "05_e1_train"):
        train = JOBS[job_id]["cmd"]
        assert train[train.index("--overlap-report") + 1] == "{OVERLAP_REPORT}"
        assert train[train.index("--analogy-train") + 1] == "{ANALOGY_TRAIN}"
        assert train[train.index("--analogy-val") + 1] == "{ANALOGY_VAL}"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_expected_inputs_are_the_released_corpus_and_the_manifest_when_they_are_on_this_machine():
    release = REPO / "09_analogy_corpus/data/exports/training_corpus" / INPUTS["corpus_version"]
    local = {"ANALOGY_TRAIN": release / "train.jsonl",
             "ANALOGY_VAL": release / "validation.jsonl",
             "EVAL_MANIFEST": REPO / "results/analysis/eval_item_manifest/aeh_eval_items.jsonl"}
    if not all(path.is_file() for path in local.values()):
        pytest.skip("the corpus or the manifest is not on this machine")
    for key, path in local.items():
        assert _sha256(path) == INPUTS["files"][key]["sha256"], key
        assert sum(1 for _ in path.open("rb")) == INPUTS["files"][key]["lines"], key


def test_input_problems_reports_a_changed_file(tmp_path):
    files = {}
    for key in INPUTS["files"]:
        files[key] = tmp_path / f"{key}.jsonl"
        files[key].write_text("{}\n", encoding="utf-8")
    problems = run_queue.input_problems({k: str(v) for k, v in files.items()})
    assert len(problems) == 3 and all("differs" in p for p in problems)
    files["ANALOGY_VAL"].unlink()
    assert any("missing" in p for p in run_queue.input_problems({k: str(v) for k, v in files.items()}))


def test_the_runner_never_falls_back_to_the_v2_queue_file(monkeypatch):
    seen = {}
    monkeypatch.setattr(run_queue.v2q, "main", lambda: seen.setdefault("argv", list(sys.argv)) and 0)
    monkeypatch.setattr(sys, "argv", ["run_queue.py", "--status"])
    run_queue.main()
    queue_file = seen["argv"][seen["argv"].index("--queue") + 1]
    assert queue_file == str(DE / "configs" / "queue.json")


def test_queue_status_reads_the_records_and_writes_nothing(tmp_path, monkeypatch, capsys):
    """ops/queue_status.py on records shaped like the queue's and the trainer's."""
    spec = importlib.util.spec_from_file_location("de_queue_status", DE / "ops" / "queue_status.py")
    qs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(qs)
    logs, models, results = tmp_path / "logs", tmp_path / "models", tmp_path / "results"
    run = models / "condition_d_lr1e-4_seed42"
    final = results / "condition_d_lr1e-4_seed42" / "final"
    for folder in (logs, run, final / "analogy", final / "slog"):
        folder.mkdir(parents=True)
    monkeypatch.setattr(qs, "LOGS", logs)
    monkeypatch.setattr(qs, "MODELS", models)
    monkeypatch.setattr(qs, "RESULTS", results)
    now = time.time()
    (logs / "queue_status.json").write_text(json.dumps({
        "state": "running", "queue_started_utc": "2026-12-05T05:00:00Z", "current_job": "01_d_train",
        "jobs": {"00_overlap_check": {"status": "done", "started_utc": "2026-12-05T05:00:01Z",
                                      "finished_utc": "2026-12-05T05:00:20Z", "hours": 0.005, "exit_code": 0},
                 "01_d_train": {"status": "running", "started_utc": "2026-12-05T05:00:21Z"}}}))
    (logs / "progress.jsonl").write_text(json.dumps({"event": "job_retry", "job": "01_d_train", "attempt": 1}) + "\n")
    rows, counts = [], {"S": 0, "A": 0, "I": 0}
    for n in range(1, 91):                                      # 30 cycles of A,A,I
        stream = "AAI"[(n - 1) % 3]
        counts[stream] += 1
        rows.append({"total": n, "cycle": (n - 1) // 3 + 1, "stream": stream, **counts, "loss_mean": 1.0, "seconds": 3.0,
                     "truncated_sources": 0, "truncated_targets": 0, "gpu_peak_mb": 9500, "t": now - 4 * (90 - n)})
    (run / "updates.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows) + '{"total": 91, "cyc')   # a line being written
    (run / "history.json").write_text(json.dumps({
        "validation_analogy": [{"cycles_done": 0, "loss": 1.8}, {"cycles_done": 25, "loss": 0.9}],
        "validation_fim_heldout": [{"cycles_done": 0, "loss": 1.1}], "generation_analogy": [],
        "resume_events": [], "checkpoint_problems": []}))
    (run / "checkpoints.json").write_text(json.dumps({"resume": {"kind": "resume", "cycles_done": 25}}))
    (final / "eval_record.analogy.json").write_text(json.dumps(
        {"run_id": "condition_d_lr1e-4_seed42", "label": "final", "task": "analogy", "finished_utc": "x", "exit_code": 0}))
    (final / "analogy" / "analogy.headline.json").write_text(json.dumps({
        "analogy_pooled": {"n": 10, "correct": 5, "accuracy": 0.5, "macro_accuracy": 0.5},
        "controls_pooled": {"n": 4, "correct": 2, "accuracy": 0.5}, "per_benchmark": {"sat": {"accuracy": 0.5}}}))
    before = sorted(str(p) for p in tmp_path.rglob("*"))
    report = qs.gather()
    d = report["runs"]["condition_d_lr1e-4_seed42"]
    assert d["updates"] == {"S": 0, "A": 60, "I": 30, "total": 90, "cycles": 30}
    assert d["budget"] == {"S": 0, "A": 2500, "I": 1250, "total": 3750, "cycles": 1250}
    assert d["analogy_passes_over_training_file"] == round(60 * 16 / INPUTS["files"]["ANALOGY_TRAIN"]["lines"], 2)
    assert abs(d["seconds_left"] - (3750 - 90) * 4) < 1 and d["checkpoints"]["saved_state_at_cycle"] == 25
    assert d["validation"]["validation_analogy"][-1] == {"cycle": 25, "loss": 0.9}
    assert not report["runs"]["condition_e1_lr1e-4_seed42"]["started"]
    assert report["runs"]["condition_e1_lr1e-4_seed42"]["budget"]["S"] == 5000
    assert report["evaluation_results"][0]["analogy_pooled"]["correct"] == 5
    assert report["trouble"] == [{"event": "job_retry", "job": "01_d_train", "attempt": 1}]
    assert report["seconds_left_estimate"] > d["seconds_left"]          # the pending jobs are added from their estimates
    qs.show(report)
    text = capsys.readouterr().out
    assert "analogy 60 of 2500" in text and "FIM 30 of 1250" in text and "8 analogy benchmarks 5/10" in text
    assert sorted(str(p) for p in tmp_path.rglob("*")) == before        # nothing written
