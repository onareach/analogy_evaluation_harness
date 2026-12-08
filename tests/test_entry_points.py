"""The entry points of the numbered folders issue the commands the study recorded.

    python -m unittest tests.test_entry_points -v        (or: python -m pytest tests/test_entry_points.py)

Each entry point is run with AEH_DRY_RUN=1, which prints its commands and runs nothing.  The
printed commands are compared, argument by argument and in order, with the study's records:

    B, C (stage 1)        scripts/experiments/SLOG_FIM_convergence_v1/run_orchestrator.sh  (executed script)
    C (stage 2, and the   scripts/experiments/SLOG_FIM_convergence_v2/configs/queue.json   (jobs 01, 03, 05)
      evaluation of C)
    D, E                  scripts/experiments/analogy_conditions_d_e/configs/queue.json    (jobs 00, 01, 03, 05, 07, 08, 10)
                          and configs/condition_d.json, configs/condition_e1.json

Differences that are allowed, and only these:
  * where files are (folders differ; the last components of a path must agree);
  * --s3-prefix and --parent-best-note are not passed (they name the study's private archive);
  * the two checksums of the stage-1 state are the reader's own, not the study's.

What this test shows: the commands are the same.  What it does not show: that running them on
another machine gives the same numbers.  No GPU, no model, no data, no package.
Standard library only; needs bash.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
V1 = REPO / "scripts/experiments/SLOG_FIM_convergence_v1"
V2 = REPO / "scripts/experiments/SLOG_FIM_convergence_v2"
DE = REPO / "scripts/experiments/analogy_conditions_d_e"

# Options whose value is a location: how many trailing path components must agree.
PATH_OPTIONS = {
    "--out": 1, "--ckpt-dir": 1, "--run-dir": 1, "--model-dir": 2, "--model": 2,
    "--semantic-train": 3, "--semantic-dev": 3, "--fim": 1, "--fim-heldout": 2,
    "--analogy-train": 1, "--analogy-val": 1, "--dev-subset-ids": 2, "--resume-from": 2,
    "--train": 1, "--validation": 1,
    "--results-root": 0, "--out-root": 0, "--overlap-report": 0, "--manifest": 0,
}
DROPPED = {"--s3-prefix", "--parent-best-note"}
OWN_CHECKSUMS = {"--resume-weights-sha256", "--resume-state-sha256"}


def tail(value: str, n: int) -> str:
    return "<path>" if n == 0 else "/".join(Path(value).parts[-n:])


def normalise(tokens: list[str]) -> list[str]:
    """A command with locations reduced to their last components and the allowed differences removed."""
    out, i = [], 0
    program = next(k for k, t in enumerate(tokens) if t.endswith(".py"))
    out.append("/".join(Path(tokens[program]).parts[-2:]))
    i = program + 1
    while i < len(tokens):
        t = tokens[i]
        if t in DROPPED:
            i += 2
            continue
        if t in OWN_CHECKSUMS:
            out += [t, "<sha256>"]
            i += 2
            continue
        if t in PATH_OPTIONS:
            out += [t, tail(tokens[i + 1], PATH_OPTIONS[t])]
            i += 2
            continue
        out.append(t)
        i += 1
    return out


def dry_run(script: str, *args: str, smoke: bool = False) -> list[list[str]]:
    """The commands an entry point prints, each as a list of arguments."""
    with tempfile.TemporaryDirectory() as root:
        env = {k: v for k, v in os.environ.items()
               if k not in ("AEH_SMOKE", "AEH_SCRATCH", "AEH_CORPUS_DIR", "VIRTUAL_ENV", "CONDA_PREFIX",
                            "PARENT_RESUME", "RESUME_WEIGHTS_SHA256", "RESUME_STATE_SHA256")}
        env.update({"AEH_DRY_RUN": "1", "AEH_ROOT": root, "HF_HOME": root + "/hf", "PYTHON": "python"})
        if smoke:
            env["AEH_SMOKE"] = "1"
        done = subprocess.run(["bash", str(REPO / script), *args], env=env, cwd=root,
                              capture_output=True, text=True)
    if done.returncode != 0:
        raise AssertionError(f"{script} exited {done.returncode} in a dry run:\n{done.stderr}")
    return [shlex.split(line[2:]) for line in done.stdout.splitlines() if line.startswith("+ ")]


def study_variables() -> dict:
    """The values the study's queue runners gave the placeholders of a recorded command
    (VARS in SLOG_FIM_convergence_v2/run_queue.py; variables() in analogy_conditions_d_e/run_queue.py),
    with /study and /scratch standing for the two roots of the training machine."""
    inputs = json.loads((DE / "configs/expected_inputs.json").read_text(encoding="utf-8"))
    corpus = f"/study/data/analogy_corpus/{inputs['corpus_version']}"
    return {
        "PY": "python", "V2": str(V2), "DE": str(DE),
        "MODELS": "/study/models/EXPERIMENT", "CKPT": "/scratch/EXPERIMENT",
        "RESULTS": "/study/results/experiments/EXPERIMENT",
        "S3": "s3://private/experiments/EXPERIMENT", "S3_V1": "s3://private/experiments/SLOG_FIM_convergence_v1",
        "SLOG_TRAIN": "/study/data/raw/slog/data/cogs_LF/train.tsv",
        "SLOG_DEV": "/study/data/raw/slog/data/cogs_LF/dev.tsv",
        "FIM_TRAIN": "/study/data/fim/v1/fim_v1_train_pilot_exheld.jsonl",
        "FIM_HELDOUT": "/study/data/fim/v1/pilot_eval/instr_heldout.jsonl",
        "SUBSET": str(V2 / "configs" / "slog_dev_subset_ids.json"),
        "ANALOGY_TRAIN": f"{corpus}/train.jsonl", "ANALOGY_VAL": f"{corpus}/validation.jsonl",
        "EVAL_MANIFEST": f"{corpus}/aeh_eval_items.jsonl",
        "EVAL_MANIFEST_SHA256": inputs["files"]["EVAL_MANIFEST"]["sha256"],
        "OVERLAP_REPORT": "/study/logs/EXPERIMENT/overlap_report.json",
    }


def filled(cmd: list[str]) -> list[str]:
    return [str(c).format(**study_variables()) for c in cmd]      # as the queue runners do


def recorded_job(queue: Path, job_id: str) -> list[str]:
    jobs = json.loads(queue.read_text(encoding="utf-8"))["jobs"]
    return filled(next(j["cmd"] for j in jobs if j["id"] == job_id))


def orchestrator_commands() -> dict:
    """The training and evaluation commands of the executed run_orchestrator.sh, per run."""
    text = (V1 / "run_orchestrator.sh").read_text(encoding="utf-8")
    variables = dict(re.findall(r'^([A-Z_]+)=([0-9.]+)$', text, flags=re.M))

    def block(program: str) -> str:
        start = text.index(f"python scripts/experiments/${{EXP_ID}}/{program}")
        end = text.index("2>&1", start)
        return text[start:end].replace("\\\n", " ")

    commands = {}
    for schedule, run_id in re.findall(r'^train_one (\w+) "(\w+)"$', text, flags=re.M):
        local = dict(variables, schedule=schedule, run_id=run_id, out=f"MODELS/{run_id}",
                     SLOG_TRAIN="raw/slog/data/cogs_LF/train.tsv", SLOG_DEV="raw/slog/data/cogs_LF/dev.tsv",
                     model=f"MODELS/{run_id}/selected", RESULTS="RESULTS", EXP_ID="SLOG_FIM_convergence_v1")
        fim = "--fim fim_v1_train_pilot_exheld.jsonl" if schedule == "interleaved" else ""

        def fill(s: str) -> list[str]:
            s = s.replace('"${fim_args[@]}"', fim)
            s = re.sub(r"\$\{?(\w+)\}?", lambda m: local[m.group(1)], s)
            return shlex.split(s)

        commands[run_id] = {"train": fill(block("train_with_early_stopping.py")),
                            "evaluate": fill(block("run_final_eval.py"))}
    return commands


@unittest.skipUnless(shutil.which("bash"), "bash is not available")
class RecordedCommands(unittest.TestCase):
    maxDiff = None

    def same(self, issued: list[str], recorded: list[str]) -> None:
        self.assertEqual(normalise(issued), normalise(recorded))

    # ---- B and C, stage 1 -------------------------------------------------------------------
    def test_B_training_and_evaluation(self):
        rec = orchestrator_commands()["slog_no_fim_early_stopping"]
        (train,) = dry_run("11_condition_B/train.sh")
        (evaluate,) = dry_run("11_condition_B/evaluate.sh")
        self.same(train, rec["train"])
        self.same(evaluate, rec["evaluate"])
        self.assertNotIn("--fim", train)

    def test_C_stage_1_training(self):
        rec = orchestrator_commands()["slog_interleaved_fim_early_stopping"]
        (train,) = dry_run("12_condition_C/train.sh")
        self.same(train, rec["train"])

    # ---- C, stage 2 -------------------------------------------------------------------------
    def test_C_continuation_training(self):
        (train,) = dry_run("12_condition_C/continue.sh")
        recorded = recorded_job(V2 / "configs/queue.json", "01_continuation_train")
        self.same(train, recorded)
        # The restoration arguments are present, and the checksums are computed, not copied.
        for option in ("--resume-from", "--resume-weights-sha256", "--resume-state-sha256", "--parent-run",
                       "--no-early-stop", "--auto-resume"):
            self.assertIn(option, train)
        self.assertNotIn(recorded[recorded.index("--resume-weights-sha256") + 1], train)

    def test_C_evaluation_of_the_final_checkpoint(self):
        queue = V2 / "configs/queue.json"
        # Condition C: the final checkpoint (10,000 SLOG updates)
        analogy, slog = dry_run("12_condition_C/evaluate.sh")
        self.same(analogy, recorded_job(queue, "03_continuation_analogy_final"))
        self.same(slog, recorded_job(queue, "05_continuation_slog_final"))
        self.assertEqual(analogy[analogy.index("--which") + 1], "final")

    def test_C_evaluation_takes_no_argument(self):
        for args in (["selected"], ["7500"], ["all"], ["--earlier", "7500"]):
            with self.subTest(args=args), tempfile.TemporaryDirectory() as root:
                env = dict(os.environ, AEH_DRY_RUN="1", AEH_ROOT=root, PYTHON="python")
                done = subprocess.run(["bash", str(REPO / "12_condition_C/evaluate.sh"), *args], env=env, cwd=root,
                                      capture_output=True, text=True)
                self.assertEqual(done.returncode, 2)
                self.assertNotIn("+ ", done.stdout)

    def test_the_comparison_of_own_runs_takes_C_from_the_final_checkpoint(self):
        (cmd,) = dry_run("16_reproduce_tables/compare_own_runs.sh")
        models = dict(cmd[i + 1].split("=", 1) for i, t in enumerate(cmd) if t == "--model")
        self.assertEqual(list(models), ["A", "B", "C", "D", "E"])
        self.assertTrue(models["C"].endswith("/C/interleaved_continuation_lr1e-4_seed42/S10000/analogy/analogy.jsonl"))
        self.assertEqual(cmd[cmd.index("--reference") + 1], "A")

    # ---- D and E ----------------------------------------------------------------------------
    def test_D_training_and_evaluation(self):
        queue = DE / "configs/queue.json"
        overlap, train = dry_run("13_condition_D/train.sh")
        self.same(overlap, recorded_job(queue, "00_overlap_check"))
        self.same(train, recorded_job(queue, "01_d_train"))
        self.same(train, filled(json.loads((DE / "configs/condition_d.json").read_text())["cmd"]))
        analogy, slog = dry_run("13_condition_D/evaluate.sh")
        self.same(analogy, recorded_job(queue, "03_d_analogy_final"))
        self.same(slog, recorded_job(queue, "10_d_slog_final"))

    def test_E_training_and_evaluation(self):
        queue = DE / "configs/queue.json"
        overlap, train = dry_run("14_condition_E/train.sh")
        self.same(overlap, recorded_job(queue, "00_overlap_check"))
        self.same(train, recorded_job(queue, "05_e1_train"))
        self.same(train, filled(json.loads((DE / "configs/condition_e1.json").read_text())["cmd"]))
        analogy, slog = dry_run("14_condition_E/evaluate.sh")
        self.same(analogy, recorded_job(queue, "07_e1_analogy_final"))
        self.same(slog, recorded_job(queue, "08_e1_slog_final"))

    def test_the_overlap_check_is_given_the_recorded_checksum_of_the_item_list(self):
        overlap, _ = dry_run("13_condition_D/train.sh")
        expected = json.loads((DE / "configs/expected_inputs.json").read_text())["files"]["EVAL_MANIFEST"]["sha256"]
        self.assertEqual(overlap[overlap.index("--manifest-sha256") + 1], expected)

    # ---- A ----------------------------------------------------------------------------------
    def test_A_evaluation(self):
        first, scan, slog, relations = dry_run("10_condition_A/evaluate.sh")
        # The study's command: python -m aeh.run --model large --benchmarks tier1 control --split test --out <file>
        self.assertEqual(first[1:-1], ["-m", "aeh.run", "--model", "large", "--benchmarks", "tier1", "control",
                                       "--split", "test", "--out"])
        self.assertEqual(Path(first[-1]).name, "large.jsonl")
        # The study's command for SCAN: python -m aeh.run --model large --benchmarks scan --split test --out <file>
        self.assertEqual(scan[1:-1], ["-m", "aeh.run", "--model", "large", "--benchmarks", "scan",
                                      "--split", "test", "--out"])
        self.assertEqual(Path(scan[-1]).name, "scan_large.jsonl")
        # The SLOG evaluation: the settings recorded in the manifest of the zero-shot baseline.
        record = json.loads((REPO / "provenance/experiments/pretrained_baseline/"
                             "2026-12-02_slog_zero_shot/manifest.json").read_text())["evaluation"]
        self.assertEqual(record["script"], "scripts/eval_slog.py")
        self.assertEqual(record["settings"]["decoding"]["batch_size"], 8)
        self.assertEqual(slog[1:-1], ["scripts/eval_slog.py", "--model", "large", "--splits", "test", "gen",
                                      "--batch-size", "8", "--out"])
        # The relation-level metrics: the labels of the two prediction files are the recorded ones.
        recorded = json.loads((REPO / "provenance/experiments/pretrained_baseline/"
                               "2026-12-02_slog_zero_shot/manifest.json").read_text())["micro_f1"]["command"]
        labels = lambda cmd: [cmd[i + 1].split("=")[0] for i, t in enumerate(cmd) if t == "--pred"]
        self.assertEqual(relations[1], "scripts/analysis/" + recorded[0])
        self.assertEqual(labels(relations), labels(recorded))


# Entry points that take arguments: every form in which they are meant to be called.
ARGUMENTS = {}


@unittest.skipUnless(shutil.which("bash"), "bash is not available")
class EveryEntryPoint(unittest.TestCase):
    """Each entry point parses, and a dry run of it ends without error."""

    SCRIPTS = sorted(p for d in REPO.glob("[0-9][0-9]_*") for p in d.glob("*.sh"))

    def test_there_are_entry_points(self):
        self.assertGreaterEqual(len(self.SCRIPTS), 20)

    def test_syntax(self):
        for script in self.SCRIPTS:
            with self.subTest(script=script.relative_to(REPO).as_posix()):
                self.assertEqual(subprocess.run(["bash", "-n", str(script)]).returncode, 0)

    def test_executable(self):
        for script in self.SCRIPTS:
            if script.name == "common.sh":
                continue                      # sourced, not run
            with self.subTest(script=script.relative_to(REPO).as_posix()):
                self.assertTrue(os.access(script, os.X_OK))

    def test_dry_runs(self):
        skip = {"03_shared_components/common.sh",      # sourced
                "02_environment/check.sh",             # imports the packages
                "16_reproduce_tables/run.sh"}          # runs the table program (tested on its own)
        for script in self.SCRIPTS:
            name = script.relative_to(REPO).as_posix()
            if name in skip:
                continue
            for args in ARGUMENTS.get(name, [[]]):
                with self.subTest(script=name, args=args):
                    dry_run(name, *args)

    def test_smoke_mode_never_uses_a_study_run_identifier_or_folder(self):
        for name, args in (("11_condition_B/train.sh", []), ("12_condition_C/train.sh", []),
                           ("12_condition_C/continue.sh", []), ("13_condition_D/train.sh", []),
                           ("14_condition_E/train.sh", [])):
            with self.subTest(script=name):
                train = dry_run(name, *args, smoke=True)[-1]
                run_id = train[train.index("--run-id") + 1]
                self.assertTrue(run_id.startswith("smoke_"), run_id)
                self.assertIn("/smoke/", train[train.index("--out") + 1])
                self.assertNotIn("5000", train)
                self.assertNotIn("1250", train)

    def test_every_option_is_declared_by_the_program_it_is_passed_to(self):
        """In normal and in smoke mode, each --option of each printed command is declared by an
        add_argument call of the program (read from its source; nothing is imported, so the
        programs that need torch are covered on a machine without it)."""
        skip = {"03_shared_components/common.sh", "02_environment/check.sh", "02_environment/setup.sh",
                "16_reproduce_tables/run.sh"}
        checked = 0
        for script in self.SCRIPTS:
            name = script.relative_to(REPO).as_posix()
            if name in skip:
                continue
            for smoke in (False, True):
                for tokens in (t for args in ARGUMENTS.get(name, [[]]) for t in dry_run(name, *args, smoke=smoke)):
                    program = program_of(tokens)
                    if program is None:
                        continue
                    declared = declared_options(program)
                    for option in (t for t in tokens if t.startswith("--")):
                        with self.subTest(script=name, smoke=smoke, program=program.name, option=option):
                            self.assertIn(option, declared)
                            checked += 1
        self.assertGreater(checked, 300)


def program_of(tokens: list[str]) -> Path | None:
    """The source file of the Python program a printed command runs."""
    for k, t in enumerate(tokens):
        if t == "-m" and k + 1 < len(tokens):
            return REPO / (tokens[k + 1].replace(".", "/") + ".py")
        if t.endswith(".py"):
            if Path(t).is_absolute():
                return Path(t)
            # relative to the top folder, or to the corpus folder (its builders run from there)
            return next((base / t for base in (REPO, REPO / "09_analogy_corpus") if (base / t).is_file()), REPO / t)
    return None


# A program whose parser is built in another file of the same folder.
PARSER_IN = {"train_interleaved.py": ["cli.py"]}


def declared_options(program: Path) -> set[str]:
    import ast
    found = set()
    for path in [program] + [program.parent / other for other in PARSER_IN.get(program.name, [])]:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
                found.update(a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str))
    return found


if __name__ == "__main__":
    unittest.main()
