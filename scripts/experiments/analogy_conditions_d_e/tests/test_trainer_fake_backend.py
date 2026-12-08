"""End-to-end tests of train_interleaved.py with stand-ins for torch / transformers (tests/fakes).

The REAL trainer, the real v2 helpers it imports and the real frozen core run in
a subprocess; only the model, tokenizer and optimizer are replaced by tiny fakes
(one small vector, made-up arithmetic).  So these tests check the program's
logic (schedule, counters, logs, validation bookkeeping, checkpoints,
restoration, refusals, exit codes) and say nothing about real training,
memory or speed.  The same steps on the real model are smoke/smoke_test.sh.
"""
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
FOLDER = HERE.parent
CODE_DIR = FOLDER.parents[2]
sys.path.insert(0, str(FOLDER))
sys.path.insert(0, str(FOLDER / "smoke"))

import compare_exposure  # noqa: E402
import compare_updates  # noqa: E402
import streams  # noqa: E402

pytest.importorskip("yaml")          # the trainer reads config.yaml
TRAINER = FOLDER / "train_interleaved.py"
D_PATTERN, E1_PATTERN = "A,A,I", "S,S,A,S,S,A,I"


# ---------------------------------------------------------------- tiny data

def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def analogy_rows(n, partition):
    kinds = [("AnalogyKB", "complete", "unique"), ("E-KAR", "explain", "reference"), ("ProPara", "choose", "unique")]
    rows = []
    for i in range(n):
        source, task, kind = kinds[i % 3]
        words = " ".join(f"w{(i * 7 + j) % 23}" for j in range(3 + i % 5))
        # a third of the unique answers equal the input's last word, which is what the fake model "generates"
        output = words.split()[-1] if i % 2 == 0 else f"answer{i} more words"
        rows.append({"example_id": f"{partition}-{i:03d}", "input": f"{task} : {words}", "output": output,
                     "source": source, "task": task, "answer_kind": kind, "partition": partition})
    return rows


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    d = {"root": root}
    d["analogy_train"] = write_jsonl(root / "analogy_train.jsonl", analogy_rows(41, "train"))
    d["analogy_val"] = write_jsonl(root / "analogy_val.jsonl", analogy_rows(13, "validation"))
    d["fim"] = write_jsonl(root / "fim.jsonl", [
        {"id": f"fim-{i}", "inputs": f"instruction {i} " + "x " * (i % 4), "targets": f"reply {i}",
         "task_name": "t", "submix": "m"} for i in range(15)])
    d["fim_heldout"] = write_jsonl(root / "fim_heldout.jsonl", [
        {"id": f"held-{i}", "inputs": f"instruction held {i} last{i % 2}", "targets": f"last{i % 2}",
         "task_name": "t", "submix": "m"} for i in range(6)])
    lf = "* cake ( 4 ) ; eat ( 1 ) AND agent ( 1 , Emma ) AND theme ( 1 , 4 )"
    d["semantic_train"] = root / "train.tsv"
    d["semantic_train"].write_text("".join(f"Emma ate the cake {i} .\t{lf}\tin_distribution\n" for i in range(30)),
                                   encoding="utf-8")
    d["semantic_dev"] = root / "dev.tsv"
    d["semantic_dev"].write_text("".join(f"Liam ate the cake {i} .\t{lf}\tin_distribution\n" for i in range(4046)),
                                 encoding="utf-8")
    d["dev_subset_ids"] = root / "subset.json"
    d["dev_subset_ids"].write_text(json.dumps({"ids": [f"dev/{i}" for i in range(0, 40, 4)]}), encoding="utf-8")
    d["overlap_report"] = root / "overlap_report.json"
    d["overlap_report"].write_text(json.dumps({
        "status": "pass", "prohibited_matches": 0,
        "corpus_files": {"train": {"sha256": streams.file_sha256(d["analogy_train"])},
                         "validation": {"sha256": streams.file_sha256(d["analogy_val"])}}}), encoding="utf-8")
    d["overlap_report_other"] = root / "overlap_report_other.json"
    d["overlap_report_other"].write_text(json.dumps({
        "status": "pass", "prohibited_matches": 0,
        "corpus_files": {"train": {"sha256": "0" * 64}, "validation": {"sha256": "0" * 64}}}), encoding="utf-8")
    d["runs"] = tmp_path_factory.mktemp("runs")
    return d


def run_python(argv, env_extra=None):
    env = dict(os.environ)
    env.update({"PYTHONPATH": str(HERE / "fakes"), "PYTHONDONTWRITEBYTECODE": "1"})
    for name in ("FAKE_CUDA", "FAKE_NAN_AT_FORWARD"):
        env.pop(name, None)
    env.update(env_extra or {})
    return subprocess.run([sys.executable] + [str(a) for a in argv], capture_output=True, text=True, env=env,
                          cwd=str(CODE_DIR), timeout=600)


def stream_args(data, pattern, smoke=True):
    args = ["--analogy-train", data["analogy_train"], "--analogy-val", data["analogy_val"],
            "--fim", data["fim"], "--fim-heldout", data["fim_heldout"]]
    if smoke:
        args += ["--analogy-val-limit", "10"]
    if "S" in pattern:
        args += ["--semantic-train", data["semantic_train"], "--semantic-dev", data["semantic_dev"],
                 "--dev-subset-ids", data["dev_subset_ids"]]
        if smoke:
            args += ["--dev-limit", "20", "--extra-val-limit", "5"]
    return args


SCHEDULE = ["--cycles", "6", "--warmup-cycles", "3", "--val-every-cycles", "2", "--slog-val-every-cycles", "3",
            "--save-at-cycles", "4", "--resume-every-cycles", "2", "--log-every", "1", "--max-hours", "1", "--smoke"]


def train(data, run_id, pattern, extra=(), env_extra=None, schedule=SCHEDULE, smoke=True):
    argv = [TRAINER, "--run-id", run_id, "--out", data["runs"] / "runs" / run_id,
            "--ckpt-dir", data["runs"] / "ckpt" / run_id, "--pattern", pattern,
            *schedule, *stream_args(data, pattern, smoke), *extra]
    return run_python(argv, env_extra)


def out_dir(data, run_id):
    return data["runs"] / "runs" / run_id


def ckpt_dir(data, run_id):
    return data["runs"] / "ckpt" / run_id


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_updates(data, run_id):
    return [json.loads(line) for line in (out_dir(data, run_id) / "updates.jsonl").read_text().splitlines() if line]


def ok(result, code=0):
    assert result.returncode == code, f"exit {result.returncode}\n{result.stdout[-3000:]}\n{result.stderr[-3000:]}"
    return result


@pytest.fixture(scope="module")
def d_full(data):
    ok(train(data, "smoke_d_full", D_PATTERN, ["--auto-resume"]))
    return "smoke_d_full"


@pytest.fixture(scope="module")
def e1_full(data):
    ok(train(data, "smoke_e1_full", E1_PATTERN, ["--auto-resume"]))
    return "smoke_e1_full"


# ---------------------------------------------------------------- an uninterrupted D run

def test_d_run_schedule_counters_and_learning_rate(data, d_full):
    rows = read_updates(data, d_full)
    assert [r["total"] for r in rows] == list(range(1, 19))
    assert "".join(r["stream"] for r in rows) == "AAI" * 6
    assert [r["cycle"] for r in rows] == [c for c in range(1, 7) for _ in range(3)]
    assert [r["stream_update"] for r in rows if r["stream"] == "A"] == list(range(1, 13))
    assert [r["stream_update"] for r in rows if r["stream"] == "I"] == list(range(1, 7))
    assert rows[-1]["S"] == 0 and rows[-1]["A"] == 12 and rows[-1]["I"] == 6
    for r in rows:
        assert r["lr_applied"] == 1e-4 * streams.lr_factor(r["total"] - 1, 3, 3)
        assert r["examples"] == 16 and r["seconds"] >= 0 and len(r["batch_digest"]) == 16
        assert r["gpu_peak_mb"] is None
        for key in ("loss_mean", "loss_last", "grad_norm", "clipped", "max_src_len", "max_tgt_len", "t",
                    "src_tokens", "tgt_tokens", "truncated_sources", "truncated_targets"):
            assert key in r
    assert rows[0]["lr_applied"] == 1e-4 / 3 and rows[6]["lr_applied"] == 1e-4 == rows[-1]["lr_applied"]


def test_d_run_batches_and_tokens_are_those_of_the_stream_generators(data, d_full):
    rows = read_updates(data, d_full)
    analogy = streams.load_analogy(data["analogy_train"], "train")
    gen = streams.analogy_batches(analogy, 2, 42)
    for r in [r for r in rows if r["stream"] == "A"]:
        batches = streams.draw_update(gen, 8)
        assert r["batch_digest"] == streams.update_digest(batches)
        examples = [ex for b in batches for ex in b]
        # the fake tokenizer gives one token per word plus the end marker; only input and output are counted
        assert r["src_tokens"] == sum(len(ex.inputs.split()) + 1 for ex in examples)
        assert r["tgt_tokens"] == sum(len(ex.targets.split()) + 1 for ex in examples)
        assert r["max_src_len"] == max(len(ex.inputs.split()) + 1 for ex in examples)
    # FIM: the frozen make_batches with seed 42 and its offset for a stream other than S
    fim_ids = [json.loads(line)["id"] for line in data["fim"].read_text().splitlines()]
    digests, epoch, drawn = [], 0, []
    while len(digests) < 6:
        order = list(range(len(fim_ids)))
        random.Random(f"{42 + 1_000_003}-{epoch}").shuffle(order)
        for lo in range(0, len(order) - 1, 2):
            drawn.append([fim_ids[i] for i in order[lo:lo + 2]])
        epoch += 1
        while len(drawn) >= 8 and len(digests) < 6:
            digests.append(streams.batch_digest([i for b in drawn[:8] for i in b]))
            drawn = drawn[8:]
    assert [r["batch_digest"] for r in rows if r["stream"] == "I"] == digests


def test_d_run_validation_is_separate_for_each_objective(data, d_full):
    h = read_json(out_dir(data, d_full) / "history.json")
    assert [e["total_updates"] for e in h["validation_analogy"]] == [0, 6, 12, 18]
    assert [e["cycles_done"] for e in h["validation_fim_heldout"]] == [0, 2, 4, 6]
    assert h["validation_slog_dev"] == [] and h["generation_slog_dev_subset"] == []
    for e in h["validation_analogy"]:
        groups = e["per_group"]
        assert set(groups) == {"AnalogyKB/complete", "E-KAR/explain", "ProPara/choose"}
        assert sum(g["examples"] for g in groups.values()) == e["examples"] == 10
        weighted = sum(g["loss"] * g["target_tokens"] for g in groups.values()) / e["target_tokens"]
        assert e["loss"] == pytest.approx(weighted, rel=1e-12)
        assert groups["E-KAR/explain"]["unique_answer"] == 0 and groups["E-KAR/explain"]["reference_answer"] > 0
        assert e["stream_updates"] == {"S": 0, "A": e["total_updates"] * 2 // 3, "I": e["total_updates"] // 3}
    assert not any("combined" in key or "total_loss" in key for key in h)
    assert [e["cycles_done"] for e in h["generation_analogy"]] == [4, 6]       # kept checkpoint and the end
    g = h["generation_analogy"][-1]
    assert g["n_unique"] == 7 and g["n_reference_loss_only"] == 3 and 0 < g["correct"] < g["n_unique"]
    assert g["per_group"]["E-KAR/explain"]["exact_match"] is None
    predictions = [json.loads(line) for line in Path(g["predictions"]).read_text().splitlines()]
    assert len(predictions) == 7 and sum(p["match"] for p in predictions) == g["correct"]
    assert [e["cycles_done"] for e in h["generation_fim_heldout"]] == [4, 6]
    assert h["generation_fim_heldout"][-1]["n"] == 6
    assert [e["total_updates"] for e in h["train_windows"]] == [6, 12, 18]
    assert h["train_windows"][0]["streams"]["A"]["updates"] == 4 and h["train_windows"][0]["streams"]["I"]["updates"] == 2
    assert h["resume_events"] == [] and h["checkpoint_problems"] == []


def test_d_run_checkpoints_summary_and_provenance(data, d_full):
    out, ck = out_dir(data, d_full), ckpt_dir(data, d_full)
    assert sorted(p.name for p in ck.iterdir()) == ["ckpt_C00004", "ckpt_C00006", "resume"]
    for name, total in (("ckpt_C00004", 12), ("ckpt_C00006", 18), ("resume", 18)):
        meta = read_json(ck / name / "checkpoint_meta.json")
        assert meta["total_updates"] == total and meta["run_id"] == d_full and meta["resumable"] is True
        assert meta["weights_sha256"] == streams.file_sha256(ck / name / "model.safetensors")
        assert meta["analogy_updates"] == total * 2 // 3 and meta["fim_updates"] == total // 3
    summary = read_json(out / "run_summary.json")
    assert summary["stop_reason"] == "budget_reached" and summary["training_complete"] is True
    assert summary["final_checkpoint"] == "ckpt_C00006"
    assert summary["budget"] == {"S": 0, "A": 12, "I": 6, "total": 18}
    a, i, s = (summary["streams"][k] for k in "AIS")
    assert (a["updates"], a["micro_batches"], a["examples"]) == (12, 96, 192)
    assert (i["updates"], i["micro_batches"], i["examples"]) == (6, 48, 96)
    assert s["updates"] == 0 and s["in_pattern"] is False
    assert a["batches_per_epoch"] == 20 and a["epochs_completed"] == 4            # 96 batches over 41 records
    rows = read_updates(data, d_full)
    for key in ("src_tokens", "tgt_tokens", "truncated_sources", "truncated_targets"):
        assert a[key] == sum(r[key] for r in rows if r["stream"] == "A")
    assert a["src_padded_positions"] >= a["src_tokens"] > 0 and a["tgt_padded_positions"] >= a["tgt_tokens"] > 0
    assert set(summary["timing"]) == {"A", "I"} and summary["timing"]["A"]["seconds_mean_per_update"] is not None
    prov = read_json(out / "aeh_provenance.json")
    assert prov["training_complete"] is True and prov["smoke"] is True
    assert prov["initialized_from"]["type"] == "pretrained" and prov["initialized_from"]["own_resume_events"] == []
    assert prov["overlap_gate"]["applied"] is False
    assert prov["training_procedure"]["streams"]["A"]["sha256"] == streams.file_sha256(data["analogy_train"])
    assert prov["code"]["sha256"]["trainer"] == streams.file_sha256(TRAINER)
    assert not (out / "checkpoint_manifest.json").exists()                         # smoke: nothing archived


def test_finished_run_is_not_trained_again_and_not_with_other_settings(data, d_full):
    before = (out_dir(data, d_full) / "updates.jsonl").read_text()
    again = ok(train(data, d_full, D_PATTERN, ["--auto-resume"]))
    assert "Already complete" in again.stdout
    ok(train(data, d_full, D_PATTERN, ["--auto-resume", "--seed-a", "43"]), 7)
    assert (out_dir(data, d_full) / "updates.jsonl").read_text() == before


# ---------------------------------------------------------------- interruption and resumption

def test_interrupted_run_resumes_only_as_itself_and_equals_the_uninterrupted_run(data, d_full):
    rid = "smoke_d_resumed"
    ok(train(data, rid, D_PATTERN, ["--auto-resume", "--debug-stop-after-cycle", "5"]), 9)
    assert len(read_updates(data, rid)) == 15                      # cycle 5 was made; the saved state is cycle 4
    assert read_json(ckpt_dir(data, rid) / "resume" / "checkpoint_meta.json")["total_updates"] == 12
    refused = ok(train(data, rid, D_PATTERN), 7)                   # a saved state, and --auto-resume not given
    assert "--auto-resume" in refused.stdout
    for change in (["--seed-a", "43"], ["--seed", "43"], ["--lr", "3e-4"], ["--warmup-cycles", "4"],
                   ["--grad-accum", "4"], ["--max-source-len-a", "256"]):
        refused = ok(train(data, rid, D_PATTERN, ["--auto-resume", *change]), 7)
        assert "REFUSED" in refused.stdout
    ok(train(data, rid, "A,I", ["--auto-resume"]), 7)              # another pattern
    ok(train(data, "smoke_other_id", D_PATTERN, ["--auto-resume", "--ckpt-dir", ckpt_dir(data, rid)]), 7)
    assert len(read_updates(data, rid)) == 15                      # the refusals changed nothing
    ok(train(data, rid, D_PATTERN, ["--auto-resume"]))
    report = read_json(out_dir(data, rid) / "restore_report.json")
    assert report["passed"] is True and report["total_updates"] == 12 and report["failed_checks"] == []
    assert report["checks"]["stream_last_digest_matches_log"] == {"A": True, "I": True}
    assert report["checks"]["next_stream"] == "A"
    discarded = list(out_dir(data, rid).glob("updates.discarded-*.jsonl"))
    assert len(discarded) == 1 and len(discarded[0].read_text().splitlines()) == 3
    assert compare_updates.compare(out_dir(data, d_full), out_dir(data, rid)) is True
    # exactly: the same random state was restored, so even the losses are equal
    assert [r["loss_mean"] for r in read_updates(data, rid)] == [r["loss_mean"] for r in read_updates(data, d_full)]
    events = read_json(out_dir(data, rid) / "history.json")["resume_events"]
    assert len(events) == 1 and events[0]["total_updates"] == 12 and events[0]["update_log_lines_discarded"] == 3


def test_changed_weights_or_a_tampered_log_stop_the_restoration(data):
    rid = "smoke_d_damaged"
    ok(train(data, rid, D_PATTERN, ["--auto-resume", "--debug-stop-after-cycle", "3"]), 9)
    log = out_dir(data, rid) / "updates.jsonl"
    original = log.read_text()
    lines = original.splitlines()
    row = json.loads(lines[4])
    row["batch_digest"] = "0" * 16                                  # the last analogy update before the saved state
    log.write_text("\n".join(lines[:4] + [json.dumps(row)] + lines[5:]) + "\n")
    ok(train(data, rid, D_PATTERN, ["--auto-resume"]), 4)
    assert "stream_order_reproduced" in read_json(out_dir(data, rid) / "restore_report.json")["failed_checks"]
    log.write_text("\n".join(lines[1:]) + "\n")                     # a line is missing
    ok(train(data, rid, D_PATTERN, ["--auto-resume"]), 4)
    assert "updates_log_complete" in read_json(out_dir(data, rid) / "restore_report.json")["failed_checks"]
    log.write_text(original)
    weights = ckpt_dir(data, rid) / "resume" / "model.safetensors"
    saved = weights.read_text()
    weights.write_text(json.dumps({"w": [9.0, 9.0, 9.0]}))          # weights that are not this run's
    ok(train(data, rid, D_PATTERN, ["--auto-resume"]), 4)
    weights.write_text(saved)
    ok(train(data, rid, D_PATTERN, ["--auto-resume"]))              # intact again: continues to the end
    assert read_json(out_dir(data, rid) / "run_summary.json")["final_checkpoint"] == "ckpt_C00006"


def test_kept_checkpoints_alone_are_never_a_starting_point(data):
    rid = "smoke_d_no_resume_state"
    ok(train(data, rid, D_PATTERN, ["--auto-resume", "--debug-stop-after-cycle", "5"]), 9)
    resume = ckpt_dir(data, rid) / "resume"
    resume.rename(ckpt_dir(data, rid) / "moved_away")
    refused = ok(train(data, rid, D_PATTERN, ["--auto-resume"]), 7)   # ckpt_C00004 exists but is not restored
    assert "no complete resume/ state" in refused.stdout


def test_max_hours_stops_between_cycles_and_the_run_continues(data, d_full):
    rid = "smoke_d_hours"
    schedule = [("1e-9" if w == "1" and SCHEDULE[k - 1] == "--max-hours" else w) for k, w in enumerate(SCHEDULE)]
    ok(train(data, rid, D_PATTERN, ["--auto-resume"], schedule=schedule), 10)
    summary = read_json(out_dir(data, rid) / "run_summary.json")
    assert summary["stop_reason"] == "max_hours" and summary["training_complete"] is False
    assert summary["cycles_done"] == 1 and summary["final_checkpoint"] is None
    ok(train(data, rid, D_PATTERN, ["--auto-resume"]))              # --max-hours is not part of the settings
    assert compare_updates.compare(out_dir(data, d_full), out_dir(data, rid)) is True


def test_non_finite_loss_stops_the_run_and_keeps_the_logs(data):
    rid = "smoke_d_nan"
    stopped = ok(train(data, rid, D_PATTERN, ["--auto-resume"], env_extra={"FAKE_NAN_AT_FORWARD": "20"}), 11)
    assert "STOPPED: Non-finite loss" in stopped.stdout
    assert len(read_updates(data, rid)) == 2                         # the 20th minibatch is in the third update
    summary = read_json(out_dir(data, rid) / "run_summary.json")
    assert summary["stop_reason"] == "non_finite_loss" and summary["training_complete"] is False
    assert summary["streams"]["A"]["updates"] == 2 and summary["streams"]["A"]["examples"] == 32
    h = read_json(out_dir(data, rid) / "history.json")
    assert h["non_finite"]["at_total_update"] == 3 and len(h["non_finite"]["microbatch_losses_before_failure"]) == 3
    again = ok(train(data, rid, D_PATTERN, ["--auto-resume"]), 11)   # not retried
    assert "not continued" in again.stdout


# ---------------------------------------------------------------- E1 and the D / E1 comparison

def test_e1_run(data, e1_full):
    rows = read_updates(data, e1_full)
    assert "".join(r["stream"] for r in rows) == "SSASSAI" * 6
    assert (rows[-1]["S"], rows[-1]["A"], rows[-1]["I"]) == (24, 12, 6)
    h = read_json(out_dir(data, e1_full) / "history.json")
    assert [e["cycles_done"] for e in h["validation_slog_dev"]] == [0, 3, 6]
    assert [e["cycles_done"] for e in h["validation_analogy"]] == [0, 2, 4, 6]
    assert h["validation_slog_dev"][0]["examples"] == 20
    assert [e["cycles_done"] for e in h["generation_slog_dev_subset"]] == [4, 6]
    assert h["generation_slog_dev_subset"][0]["n"] == 5
    summary = read_json(out_dir(data, e1_full) / "run_summary.json")
    assert summary["final_checkpoint"] == "ckpt_C00006" and summary["semantic_updates"] == 24
    assert set(summary["timing"]) == {"S", "A", "I"}
    assert sorted(p.name for p in ckpt_dir(data, e1_full).iterdir()) == ["ckpt_C00004", "ckpt_C00006", "resume"]


def test_d_and_e1_runs_received_identical_analogy_and_fim_exposure(data, d_full, e1_full, monkeypatch, capsys):
    d, e = (out_dir(data, r) / "updates.jsonl" for r in (d_full, e1_full))
    monkeypatch.setattr(sys, "argv", ["compare_exposure.py", str(d), str(e), "--streams", "A", "I"])
    assert compare_exposure.main() == 0
    assert "EXPOSURE IDENTICAL" in capsys.readouterr().out
    rows_d, rows_e = read_updates(data, d_full), read_updates(data, e1_full)
    for s in "AI":
        assert [r["lr_applied"] for r in rows_d if r["stream"] == s] == [r["lr_applied"] for r in rows_e if r["stream"] == s]
    # the losses differ, as expected: E1's weights have also had SLOG updates
    assert [r["loss_mean"] for r in rows_d if r["stream"] == "A"] != [r["loss_mean"] for r in rows_e if r["stream"] == "A"]


def test_verify_stream_order_predicts_what_the_trainer_did(data, d_full, e1_full):
    tool = FOLDER / "verify_stream_order.py"
    common = ["--cycles", "6", "--analogy-train", data["analogy_train"], "--fim", data["fim"]]
    d_json, e_json = data["root"] / "order_d.json", data["root"] / "order_e1.json"
    ok(run_python([tool, "--pattern", D_PATTERN, *common, "--out", d_json]))
    ok(run_python([tool, "--pattern", E1_PATTERN, *common, "--semantic-train", data["semantic_train"],
                   "--out", e_json]))
    same = ok(run_python([tool, "--compare", d_json, e_json, "--streams", "A", "I"]))
    assert "STREAM ORDER IDENTICAL" in same.stdout
    ok(run_python([tool, "--compare", d_json, e_json, "--streams", "S"]), 1)
    for path, run_id in ((d_json, d_full), (e_json, e1_full)):
        walk, rows = read_json(path)["streams"], read_updates(data, run_id)
        for s, entry in walk.items():
            assert entry["digests"] == [r["batch_digest"] for r in rows if r["stream"] == s]
            assert entry["updates"] == len(entry["digests"]) and entry["examples"] == 16 * entry["updates"]
    other = data["root"] / "order_seed43.json"
    ok(run_python([tool, "--pattern", D_PATTERN, *common, "--seed-a", "43", "--out", other]))
    different = ok(run_python([tool, "--compare", d_json, other, "--streams", "A", "I"]), 1)
    assert "A: DIFFERENT: first difference at update 1" in different.stdout and "I: identical" in different.stdout


# ---------------------------------------------------------------- refusals before any training

def test_overlap_gate(data):
    refused = ok(train(data, "smoke_gate_other", D_PATTERN, ["--overlap-report", data["overlap_report_other"]]), 6)
    assert "REFUSED (exit 6)" in refused.stdout and "corpus_files.train.sha256" in refused.stdout
    assert not (ckpt_dir(data, "smoke_gate_other") / "resume").exists()
    assert not (out_dir(data, "smoke_gate_other") / "updates.jsonl").exists()
    ok(train(data, "smoke_gate_missing", D_PATTERN, ["--overlap-report", data["root"] / "absent.json"]), 6)
    failing = data["root"] / "overlap_fail.json"
    report = read_json(data["overlap_report"])
    report["prohibited_matches"] = 2
    failing.write_text(json.dumps(report))
    ok(train(data, "smoke_gate_matches", D_PATTERN, ["--overlap-report", failing]), 6)
    # exchanging the two analogy files makes the hashes (and the partitions) wrong
    swapped = [TRAINER, "--run-id", "smoke_gate_swapped", "--out", data["runs"] / "runs" / "smoke_gate_swapped",
               "--pattern", D_PATTERN, *SCHEDULE, "--analogy-train", data["analogy_val"],
               "--analogy-val", data["analogy_train"], "--fim", data["fim"], "--fim-heldout", data["fim_heldout"],
               "--overlap-report", data["overlap_report"]]
    ok(run_python(swapped), 6)


def test_study_run_with_a_passing_overlap_report(data):
    """Not a smoke run: the report is required and recorded; all validation data are used."""
    schedule = ["--cycles", "2", "--val-every-cycles", "1", "--resume-every-cycles", "1", "--max-hours", "1"]
    usage = train(data, "condition_test_no_report", D_PATTERN, schedule=schedule, smoke=False)
    assert usage.returncode == 2 and "--overlap-report is required" in usage.stderr
    rid = "condition_test"
    ok(train(data, rid, E1_PATTERN, ["--overlap-report", data["overlap_report"], "--auto-resume"],
             schedule=schedule, smoke=False))
    prov = read_json(out_dir(data, rid) / "aeh_provenance.json")
    assert prov["smoke"] is False and prov["training_complete"] is True
    gate = prov["overlap_gate"]
    assert gate["applied"] is True and gate["passed"] is True
    assert gate["report_sha256"] == streams.file_sha256(data["overlap_report"])
    h = read_json(out_dir(data, rid) / "history.json")
    assert h["validation_analogy"][-1]["examples"] == 13 and h["validation_slog_dev"][-1]["examples"] == 4046
    assert read_json(out_dir(data, rid) / "run_summary.json")["final_checkpoint"] == "ckpt_C00002"


def test_run_id_and_smoke_must_agree(data):
    refused = ok(train(data, "not_a_smoke_name", D_PATTERN), 8)
    assert "REFUSED" in refused.stderr and not out_dir(data, "not_a_smoke_name").exists()
    schedule = [w for w in SCHEDULE if w != "--smoke"]
    refused = ok(train(data, "smoke_without_flag", D_PATTERN, ["--overlap-report", data["overlap_report"]],
                       schedule=schedule, smoke=False), 8)
    assert not out_dir(data, "smoke_without_flag").exists()


def test_bad_analogy_file_is_refused(data):
    bad = data["root"] / "dup.jsonl"
    rows = analogy_rows(10, "train")
    rows[3]["example_id"] = rows[2]["example_id"]
    write_jsonl(bad, rows)
    argv = [TRAINER, "--run-id", "smoke_bad_file", "--out", data["runs"] / "runs" / "smoke_bad_file",
            "--pattern", D_PATTERN, *SCHEDULE, "--analogy-train", bad, "--analogy-val", data["analogy_val"],
            "--fim", data["fim"], "--fim-heldout", data["fim_heldout"]]
    result = run_python(argv)
    assert result.returncode == 1 and "duplicate example_id" in result.stderr


# ---------------------------------------------------------------- the GPU-only bookkeeping

def test_gpu_bookkeeping_paths(data):
    cuda = {"FAKE_CUDA": "1"}
    ok(train(data, "smoke_gpu_full", E1_PATTERN, ["--auto-resume"], env_extra=cuda))
    rid = "smoke_gpu_resumed"
    ok(train(data, rid, E1_PATTERN, ["--auto-resume", "--debug-stop-after-cycle", "5"], env_extra=cuda), 9)
    ok(train(data, rid, E1_PATTERN, ["--auto-resume"], env_extra=cuda))
    assert compare_updates.compare(out_dir(data, "smoke_gpu_full"), out_dir(data, rid)) is True
    assert all(r["gpu_peak_mb"] is not None for r in read_updates(data, rid))
    summary = read_json(out_dir(data, rid) / "run_summary.json")
    assert all(v is not None for v in summary["peak_gpu_memory_mb"]["training_by_stream"].values())
    assert summary["peak_gpu_memory_mb"]["validation"] is not None
    assert read_json(out_dir(data, rid) / "restore_report.json")["rng_states_present"]["cuda"] is True
