"""The code and the settings of this repository are those the study's runs recorded.

    python -m unittest tests.test_recorded_runs -v       (or: python -m pytest tests/test_recorded_runs.py)

Two kinds of check.

RecordedCode (needs nothing but Python).  When Conditions D and E were trained, the trainer
wrote the SHA-256 of nine code files into its run summary, and the study's job queue verified
the 17 files listed in SLOG_FIM_convergence_v2/configs/expected_hashes.json before each job.
Those records are published under 15_results/records/ and scripts/.  The test computes the
checksums of the files of this repository and compares.

RecordedSettings (needs PyYAML and your data: steps 05, 07, 08 and 09 done; skipped otherwise).
The trainer of D and E defines a run by a dictionary of settings: pattern, cycles, seeds,
learning rate, warm-up, batch size, accumulation, clipping, length limits, the checksum of
every data file, the model revision and the precision.  It wrote that dictionary and its
checksum into every checkpoint.  The test takes the command that 13_condition_D/train.sh or
14_condition_E/train.sh would issue on this machine, builds the dictionary with the trainer's
own statements (read from train_interleaved.py; the trainer itself is not imported, so no GPU
and no torch are needed), and compares it with the recorded one, key by key and by checksum.

What equality shows: the entry point, on the data you built, defines exactly the run the study
recorded.  What it does not show: that training it gives the same weights.  Training on a GPU
is not bit-reproducible.
Written for the public release (2026-12-07).
"""
from __future__ import annotations

import hashlib
import json
import os
import shlex
import subprocess
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
V2 = REPO / "scripts/experiments/SLOG_FIM_convergence_v2"
DE = REPO / "scripts/experiments/analogy_conditions_d_e"
RECORDS = REPO / "15_results/records/experiments/analogy_conditions_d_e"

# The public name of each condition, its entry point, and the run identifier in the records.
RUNS = {
    "D": ("13_condition_D/train.sh", "condition_d_lr1e-4_seed42"),
    "E": ("14_condition_E/train.sh", "condition_e1_lr1e-4_seed42"),   # recorded as E1
}
# The names under which the trainer recorded the checksums of its code.
CODE_FILES = {
    "trainer": DE / "train_interleaved.py", "streams": DE / "streams.py", "cli": DE / "cli.py",
    "train_v2": V2 / "train_v2.py", "v2_metrics": V2 / "v2_metrics.py", "archive_run": V2 / "archive_run.py",
    "train_slog": REPO / "scripts/train_slog.py", "train_streams": REPO / "scripts/train_streams.py",
    "aeh_slog": REPO / "aeh/slog.py",
}
DATA_OPTIONS = ("--analogy-train", "--analogy-val", "--semantic-train", "--semantic-dev", "--fim", "--fim-heldout")

# Run in a separate process, so that the trainer's helper modules (cli, streams) are imported
# under their own names without touching this process.  It executes four assignments of the
# trainer's main() exactly as they are written there: files, sha, spec, settings.
SETTINGS_PROGRAM = r"""
import ast, json, sys
from pathlib import Path
repo, de, argv = Path(sys.argv[1]), Path(sys.argv[2]), json.loads(sys.argv[3])
sys.path.insert(0, str(de))
import yaml, cli, streams
cfg = yaml.safe_load((repo / "config.yaml").read_text(encoding="utf-8"))
ap = cli.build_parser(cfg.get("slog", {}))
args = ap.parse_args(argv)
pattern = cli.validate_args(ap, args)
used = [s for s in streams.STREAMS if s in pattern]
tree = ast.parse((de / "train_interleaved.py").read_text(encoding="utf-8"))
ns = {"args": args, "cfg": cfg, "pattern": pattern, "used": used, "streams": streams}
def run(node):
    exec(compile(ast.Module(body=[node], type_ignores=[]), "train_interleaved.py", "exec"), ns)
def assigns(body, names):
    for node in body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id in names):
            yield node.targets[0].id, node
found = []
for name, node in assigns(tree.body, {"EXPERIMENT_ID"}):
    run(node); found.append(name)
main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
for name, node in assigns(main.body, {"files", "sha", "spec", "settings"}):
    run(node); found.append(name)
assert found == ["EXPERIMENT_ID", "files", "sha", "spec", "settings"], found
print(json.dumps({"settings": ns["settings"], "sha256": streams.settings_hash(ns["settings"])}))
"""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def trainer_arguments(script: str) -> list[str]:
    """The arguments of the training command the entry point would issue on this machine."""
    env = {k: v for k, v in os.environ.items() if k != "AEH_SMOKE"}
    env["AEH_DRY_RUN"] = "1"
    done = subprocess.run(["bash", str(REPO / script)], env=env, capture_output=True, text=True)
    if done.returncode != 0:
        raise AssertionError(f"{script} exited {done.returncode} in a dry run:\n{done.stderr}")
    for line in done.stdout.splitlines():
        tokens = shlex.split(line[2:]) if line.startswith("+ ") else []
        for k, token in enumerate(tokens):
            if token.endswith("train_interleaved.py"):
                return tokens[k + 1:]
    raise AssertionError(f"{script} printed no training command")


class RecordedCode(unittest.TestCase):
    def test_code_checksums_recorded_by_the_runs_of_d_and_e(self):
        for name, (_script, run_id) in RUNS.items():
            recorded = json.loads((RECORDS / "training" / run_id / "run_summary.json").read_text())["code_sha256"]
            self.assertEqual(set(recorded), set(CODE_FILES))
            for key, path in CODE_FILES.items():
                with self.subTest(condition=name, file=path.relative_to(REPO).as_posix()):
                    self.assertEqual(sha256(path), recorded[key])

    def test_the_trainer_checksum_in_the_evaluated_checkpoints(self):
        for name, (_script, run_id) in RUNS.items():
            record = json.loads((RECORDS / "evaluations" / run_id / "final/eval_record.analogy.json").read_text())
            with self.subTest(condition=name):
                self.assertEqual(sha256(DE / "train_interleaved.py"), record["checkpoint_meta"]["trainer_sha256"])

    def test_the_17_files_the_job_queue_verified(self):
        expected = json.loads((V2 / "configs/expected_hashes.json").read_text())
        files = {**expected["frozen_code"], **expected["added_module"]}
        self.assertEqual(len(files), 17)
        for rel, want in files.items():
            with self.subTest(file=rel):
                self.assertEqual(sha256(REPO / rel), want)


class RecordedSettings(unittest.TestCase):
    def check(self, name: str):
        script, run_id = RUNS[name]
        try:
            import yaml  # noqa: F401
        except ImportError:
            self.skipTest("PyYAML is not installed (./02_environment/setup.sh)")
        argv = trainer_arguments(script)
        missing = [argv[i + 1] for i, a in enumerate(argv) if a in DATA_OPTIONS and not Path(argv[i + 1]).is_file()]
        if missing:
            self.skipTest("data not built yet (steps 05, 07, 08, 09): " + ", ".join(Path(m).name for m in missing))
        done = subprocess.run([sys.executable, "-c", SETTINGS_PROGRAM, str(REPO), str(DE), json.dumps(argv)],
                              capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        here = json.loads(done.stdout)
        meta = json.loads((RECORDS / "evaluations" / run_id / "final/eval_record.analogy.json").read_text())["checkpoint_meta"]
        summary = json.loads((RECORDS / "training" / run_id / "run_summary.json").read_text())
        recorded = meta["settings"]
        self.assertEqual(set(here["settings"]), set(recorded))
        for key in sorted(recorded):
            with self.subTest(condition=name, setting=key):
                self.assertEqual(here["settings"][key], recorded[key])
        self.assertEqual(here["sha256"], meta["settings_sha256"])
        self.assertEqual(here["sha256"], summary["settings_sha256"])

    def test_condition_d_defines_the_recorded_run(self):
        self.check("D")

    def test_condition_e_defines_the_recorded_run(self):
        self.check("E")


if __name__ == "__main__":
    unittest.main()
