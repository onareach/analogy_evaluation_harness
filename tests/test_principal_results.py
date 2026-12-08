"""The principal results compare Conditions A to E, and Condition C is the final checkpoint of its
training (10,000 SLOG updates).

    python -m unittest tests.test_principal_results -v     (or: python -m pytest tests/test_principal_results.py)

Quick checks that need no bootstrap; ./16_reproduce_tables/run.sh recomputes every interval and test.

  * the mapping from condition to column of the study's per-question table, and to checkpoint;
  * the checkpoint that was evaluated as Condition C is the final one of the run, by checksum, and
    is not the checkpoint with the lowest development loss;
  * the per-question data of the principal results are, column for column, those of the records;
  * the counts of the principal results equal counts made here, independently, from the records;
  * the numbers quoted for the conditions in the README files equal the principal results;
  * the records and the analysis programs have the checksums recorded with the principal results
    (15_results/principal/summary.json).

Standard library only.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RECORDS = REPO / "15_results/records"
PRINCIPAL = REPO / "15_results/principal"
FROZEN_TABLE = RECORDS / "analysis/full_program_analogy_comparison/2026-12-06_six_conditions/tables/per_question.csv"
C_RUN = RECORDS / "experiments/slog_fim_convergence_v2"
C_EVAL = C_RUN / "evaluations/interleaved_continuation_lr1e-4_seed42/S10000"

COLUMNS = {"A": "A_pretrained", "B": "B_slog", "C": "C_slog_fim_10000", "D": "D_analogy_fim", "E": "E1_slog_analogy_fim"}
SLOG_FOLDERS = {
    "A": "experiments/pretrained_baseline/flan_t5_large/2026-12-02_slog_zero_shot/evaluations/semantic_parsing/slog",
    "B": "experiments/slog_fim_convergence_v1/slog_no_fim_early_stopping/evaluations/semantic_parsing/slog",
    "C": "experiments/slog_fim_convergence_v2/evaluations/interleaved_continuation_lr1e-4_seed42/S10000/slog",
    "D": "experiments/analogy_conditions_d_e/evaluations/condition_d_lr1e-4_seed42/final/slog",
    "E": "experiments/analogy_conditions_d_e/evaluations/condition_e1_lr1e-4_seed42/final/slog",
}
AGGREGATES = {      # name in aggregates.csv -> benchmarks
    "conventional word-pair (SAT, U2, U4, Google, BATS)": {"sat", "u2", "u4", "google", "bats"},
    "narrative (ARN, AnaloBench)": {"arn", "analobench"},
    "SCAN": {"scan"},
    "tier 1, excluding SCAN": {"sat", "u2", "u4", "google", "bats", "arn", "analobench"},
    "all eight analogy benchmarks": {"sat", "u2", "u4", "google", "bats", "arn", "analobench", "scan"},
    "controls (PIQA, COPA)": {"piqa", "copa"},
}
# Condition C at its final checkpoint: correct answers, as reported.
C_CORRECT = {"conventional word-pair (SAT, U2, U4, Google, BATS)": 1798, "narrative (ARN, AnaloBench)": 682, "SCAN": 213,
             "tier 1, excluding SCAN": 2480, "all eight analogy benchmarks": 2693, "controls (PIQA, COPA)": 1370}
C_SLOG = {"test": (3983, 4046), "gen": (4652, 17000)}
C_WEIGHTS = "eb71aa4d35e21900763484f4eeaa010a63a08f0eb92ce9aec2e37070ca9124c4"
MINUS = "\u2212"


def table(path: Path) -> list:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def number(text: str) -> float:
    return float(text.replace(",", "").replace(MINUS, "-").replace("+", ""))


def md_rows(path: Path, heading: str) -> dict:
    """The rows of the first table after a heading of a Markdown file: first cell -> the other cells."""
    lines = path.read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(heading))
    rows, seen = {}, False
    for line in lines[start + 1:]:
        if line.startswith("|"):
            seen = True
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if not set(cells[0]) <= set("-: "):
                rows[cells[0]] = cells[1:]
        elif seen:
            break
    return rows


class ConditionC(unittest.TestCase):
    """Which checkpoint Condition C is."""

    @classmethod
    def setUpClass(cls):
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(REPO / "16_reproduce_tables"))
        import principal_results
        cls.pr = principal_results
        cls.record = json.loads((C_RUN / "summary_report/continuation_record.json").read_text(encoding="utf-8"))

    def test_the_five_conditions_and_their_columns(self):
        self.assertEqual(self.pr.COLUMNS, COLUMNS)
        self.assertEqual(list(self.pr.CONDITIONS), ["A", "B", "C", "D", "E"])
        self.assertEqual({k: v[0] for k, v in self.pr.CONDITIONS.items()}, COLUMNS)

    def test_update_counts(self):
        updates = {k: v[2] for k, v in self.pr.CONDITIONS.items()}
        self.assertEqual(updates, {"A": (0, 0, 0), "B": (5000, 0, 0), "C": (10000, 0, 2499),
                                   "D": (0, 2500, 1250), "E": (5000, 2500, 1250)})

    def test_the_training_ended_at_10000_slog_updates(self):
        run = self.record["continuation"]["run_summary"]
        self.assertEqual((run["semantic_updates"], run["fim_updates"], run["total_updates"]), (10000, 2499, 12499))
        final = run["checkpoints"][run["final_checkpoint"]]
        self.assertEqual(run["final_checkpoint"], "ckpt_S10000")
        self.assertEqual(final["semantic_updates"], 10000)
        self.assertEqual(final["weights_sha256"], C_WEIGHTS)
        # the state after the last update holds the same weights
        self.assertEqual(run["checkpoints"]["resume"]["weights_sha256"], C_WEIGHTS)

    def test_the_evaluated_weights_are_those_of_the_final_checkpoint(self):
        for task in ("analogy", "slog"):
            with self.subTest(task=task):
                e = json.loads((C_EVAL / f"eval_record.{task}.json").read_text(encoding="utf-8"))
                self.assertEqual(e["weights_sha256"], C_WEIGHTS)
                self.assertEqual(e["checkpoint_meta"]["semantic_updates"], 10000)
                self.assertEqual(e["exit_code"], 0)
                self.assertIsNone(e["smoke_limit"])        # every item was scored

    def test_the_evaluated_checkpoint_is_not_the_one_with_the_lowest_development_loss(self):
        run = self.record["continuation"]["run_summary"]
        best = run["checkpoints"]["best"]
        self.assertNotEqual(best["weights_sha256"], C_WEIGHTS)
        self.assertNotEqual(best["semantic_updates"], 10000)
        self.assertLess(best["dev_loss"], run["checkpoints"][run["final_checkpoint"]]["dev_loss"])

    def test_the_training_was_restored_twice(self):
        events = self.record["continuation"]["resume_events"]
        self.assertEqual([(e["kind"], e["semantic_updates"]) for e in events], [("parent", 5000), ("self", 6000)])
        for e in events:
            self.assertAlmostEqual(e["dev_loss_recomputed"], e["dev_loss_recorded"], places=6)

    def test_the_record_function_of_the_generator_agrees(self):
        self.pr.configure()
        c = self.pr.condition_c_record()        # it also asserts the same facts itself
        self.assertEqual(c["final_weights_sha256"], C_WEIGHTS)
        self.assertEqual({t: e["weights_sha256"] for t, e in c["evaluations"].items()}, {"analogy": C_WEIGHTS, "slog": C_WEIGHTS})
        self.assertEqual((c["fim_heldout_final"]["correct"], c["fim_heldout_final"]["n"]), (80, 200))


class PrincipalData(unittest.TestCase):
    """The data files of 15_results/principal/ against the records."""

    @classmethod
    def setUpClass(cls):
        cls.frozen = table(FROZEN_TABLE)
        cls.ours = table(PRINCIPAL / "per_question.csv")

    def test_the_same_questions_in_the_same_order(self):
        self.assertEqual(len(self.ours), 8105)
        for field in ("id", "benchmark", "group", "kind", "category", "n_options", "answer", "rule"):
            self.assertEqual([r[field] for r in self.ours], [r[field] for r in self.frozen], field)

    def test_each_condition_is_its_column_of_the_records(self):
        for label, column in COLUMNS.items():
            for suffix in ("pred", "correct", "correct_likelihood", "correct_calibrated", "correct_letter"):
                with self.subTest(condition=label, field=suffix):
                    self.assertEqual([r[f"{label}_{suffix}"] for r in self.ours],
                                     [r[f"{column}_{suffix}"] for r in self.frozen])

    def test_no_other_checkpoint_is_in_the_principal_data(self):
        models = {m.group(1) for name in self.ours[0] if (m := re.fullmatch(r"(.+)_pred", name))}
        self.assertEqual(models, set(COLUMNS))
        text = "".join(p.read_text(encoding="utf-8") for p in PRINCIPAL.glob("*.csv") if p.name != "per_question.csv")
        for label in ("C_slog_fim", "C@", "E1"):
            self.assertNotIn(label, text)

    def test_counts_by_aggregate(self):
        reported = {(r["condition"], r["aggregate"]): (int(r["correct"]), int(r["n"])) for r in table(PRINCIPAL / "aggregates.csv")}
        # the five conditions, and the external reference model, which is not a condition
        self.assertEqual({c for c, _ in reported}, set(COLUMNS) | {"Sol"})
        self.assertEqual(len(reported), 6 * len(AGGREGATES))
        for label, column in COLUMNS.items():
            for name, benchmarks in AGGREGATES.items():
                rows = [r for r in self.frozen if r["benchmark"] in benchmarks]
                counted = (sum(int(r[f"{column}_correct"]) for r in rows), len(rows))
                with self.subTest(condition=label, aggregate=name):
                    self.assertEqual(reported[label, name], counted)
        for name, correct in C_CORRECT.items():
            self.assertEqual(reported["C", name][0], correct, name)

    def test_paired_differences_are_differences_of_the_counts(self):
        counts = {(r["condition"], r["aggregate"]): int(r["correct"]) for r in table(PRINCIPAL / "aggregates.csv")}
        rows = table(PRINCIPAL / "pairwise_by_aggregate.csv")
        self.assertEqual(len(rows), 10 * len(AGGREGATES))             # ten pairs of five conditions
        for r in rows:
            with self.subTest(pair=(r["y"], r["x"]), aggregate=r["aggregate"]):
                self.assertEqual((int(r["x_correct"]), int(r["y_correct"])),
                                 (counts[r["x"], r["aggregate"]], counts[r["y"], r["aggregate"]]))
                self.assertAlmostEqual(float(r["diff"]), (int(r["y_correct"]) - int(r["x_correct"])) / int(r["n"]), places=6)
                self.assertEqual(int(r["only_y"]) - int(r["only_x"]), int(r["y_correct"]) - int(r["x_correct"]))
                self.assertLessEqual(float(r["ci95_bootstrap_lo"]), float(r["diff"]))
                self.assertLessEqual(float(r["diff"]), float(r["ci95_bootstrap_hi"]))
                self.assertGreaterEqual(float(r["holm_p"]), float(r["mcnemar_p"]) - 1e-15)
                self.assertEqual(r["supported"], str(int(float(r["holm_p"]) < 0.05)))

    def test_discordant_counts_of_the_comparisons_with_C(self):
        """C against A, B, D and E on all eight benchmarks, counted here from the records."""
        rows = {(r["y"], r["x"]): r for r in table(PRINCIPAL / "pairwise_by_aggregate.csv")
                if r["aggregate"] == "all eight analogy benchmarks"}
        analogy = [r for r in self.frozen if r["group"] == "analogy"]
        for y, x in (("C", "A"), ("C", "B"), ("D", "C"), ("E", "C")):
            fy = [int(r[f"{COLUMNS[y]}_correct"]) for r in analogy]
            fx = [int(r[f"{COLUMNS[x]}_correct"]) for r in analogy]
            with self.subTest(pair=(y, x)):
                self.assertEqual(int(rows[y, x]["only_y"]), sum(a and not b for a, b in zip(fy, fx)))
                self.assertEqual(int(rows[y, x]["only_x"]), sum(b and not a for a, b in zip(fy, fx)))

    def test_slog_counts(self):
        reported = {(r["condition"], r["split"]): (int(r["correct"]), int(r["n"]))
                    for r in table(PRINCIPAL / "slog.csv") if r["record_type"] == "ALL"}
        for label, folder in SLOG_FOLDERS.items():
            for split in ("test", "gen"):
                with (RECORDS / folder / f"{split}.predictions.jsonl").open(encoding="utf-8") as fh:
                    flags = [bool(json.loads(line)["match"]) for line in fh]
                with self.subTest(condition=label, split=split):
                    self.assertEqual(reported[label, split], (sum(flags), len(flags)))
        self.assertEqual({s: reported["C", s] for s in ("test", "gen")}, C_SLOG)
        pairs = [(r["split"], r["y"], r["x"]) for r in table(PRINCIPAL / "slog_pairwise.csv")]
        self.assertEqual(pairs, [(s, y, x) for s in ("test", "gen") for y, x in (("C", "B"), ("E", "B"), ("E", "C"))])


class Documents(unittest.TestCase):
    """The numbers quoted in the README files are those of the principal results."""

    @classmethod
    def setUpClass(cls):
        agg = table(PRINCIPAL / "aggregates.csv")
        cls.correct = {(r["condition"], r["aggregate"]): (int(r["correct"]), int(r["n"])) for r in agg}
        cls.diff = {(r["y"], r["x"], r["aggregate"]): (int(r["y_correct"]) - int(r["x_correct"])) / int(r["n"])
                    for r in table(PRINCIPAL / "pairwise_by_aggregate.csv")}
        cls.slog = {(r["condition"], r["split"]): (int(r["correct"]), int(r["n"]))
                    for r in table(PRINCIPAL / "slog.csv") if r["record_type"] == "ALL"}

    ROWS = {"Conventional word-pair": "conventional word-pair (SAT, U2, U4, Google, BATS)", "Narrative": "narrative (ARN, AnaloBench)",
            "SCAN": "SCAN", "Tier 1 excluding SCAN": "tier 1, excluding SCAN",
            "All eight analogy benchmarks": "all eight analogy benchmarks", "Controls": "controls (PIQA, COPA)"}

    def value(self, label: str, first_cell: str):
        """(correct, n) for a row of a README results table, or None if the row is something else."""
        if first_cell.startswith("SLOG test"):
            return self.slog[label, "test"]
        if first_cell.startswith("SLOG generalization"):
            return self.slog[label, "gen"]
        for prefix, name in self.ROWS.items():
            if first_cell.startswith(prefix):
                return self.correct[label, name]
        return None

    def test_main_readme_results_table(self):
        rows = md_rows(REPO / "README.md", "## Results")
        checked = 0
        for first, cells in rows.items():
            for label, cell in zip("ABCDE", cells[1:]):
                v = self.value(label, first)
                if v is None:
                    continue
                with self.subTest(row=first, condition=label):
                    self.assertEqual(int(number(cells[0])), v[1])
                    self.assertEqual(cell, f"{100 * v[0] / v[1]:.2f}")
                    checked += 1
        self.assertEqual(checked, 35)

    def test_main_readme_conditions_table(self):
        rows = md_rows(REPO / "README.md", "## The experiment")
        self.assertEqual(rows["**C**"][1], "10,000 / 0 / 2,499")
        self.assertEqual({k: v[1] for k, v in rows.items() if k.startswith("**")},
                         {"**A**": "0 / 0 / 0", "**B**": "5,000 / 0 / 0", "**C**": "10,000 / 0 / 2,499",
                          "**D**": "0 / 2,500 / 1,250", "**E**": "5,000 / 2,500 / 1,250"})

    def test_condition_readmes(self):
        """Correct counts, per cent, and the difference each README quotes (B from A; D and E from C)."""
        for folder, label, reference in (("10_condition_A", "A", None), ("11_condition_B", "B", "A"),
                                         ("12_condition_C", "C", None), ("13_condition_D", "D", "C"),
                                         ("14_condition_E", "E", "C")):
            rows = md_rows(REPO / folder / "README.md", "## Reported results")
            checked = 0
            for first, cells in rows.items():
                v = self.value(label, first)
                if v is None:
                    continue
                with self.subTest(condition=label, row=first):
                    m = re.fullmatch(r"([\d,]+) / ([\d,]+)", cells[0])
                    if m:                                   # "1,680 / 3,296" and a separate per cent cell
                        got = (int(number(m.group(1))), int(number(m.group(2))), cells[1])
                    else:                                   # "1,798 (54.55)", n in the first cell
                        m = re.fullmatch(r"([\d,]+) \(([\d.]+)\)", cells[0])
                        n = int(number(re.search(r"\(n ([\d,]+)\)", first).group(1)))
                        got = (int(number(m.group(1))), n, m.group(2))
                    self.assertEqual(got, (v[0], v[1], f"{100 * v[0] / v[1]:.2f}"))
                    checked += 1
                    if reference and not first.startswith("SLOG"):
                        name = next(n for p, n in self.ROWS.items() if first.startswith(p))
                        self.assertAlmostEqual(number(cells[2]), 100 * self.diff[label, reference, name], places=2)
                        self.assertEqual(cells[2], f"{100 * self.diff[label, reference, name]:+.2f}".replace("-", MINUS))
            self.assertGreaterEqual(checked, 7, folder)

    def test_the_main_sequence_names_no_earlier_checkpoint(self):
        """The main README and the principal tables present one Condition C."""
        for path in ("README.md", "15_results/tables.md", "15_results/paired_comparisons.md"):
            text = (REPO / path).read_text(encoding="utf-8")
            with self.subTest(file=path):
                for label in ("C@7500", "C@10000", "4,800", "evaluate.sh all", "evaluate.sh selected"):
                    self.assertNotIn(label, text)


class RecordsUnchanged(unittest.TestCase):
    """The records and the analysis programs have the checksums recorded with the principal results."""

    @classmethod
    def setUpClass(cls):
        cls.summary = json.loads((PRINCIPAL / "summary.json").read_text(encoding="utf-8"))

    def test_input_records(self):
        inputs = self.summary["inputs"]
        self.assertEqual(len(inputs), 34)
        for path, digest in inputs.items():
            with self.subTest(file=path):
                self.assertTrue(path.startswith("15_results/records/"))
                self.assertEqual(sha256(REPO / path), digest)

    def test_analysis_programs(self):
        programs = self.summary["analysis_programs_sha256"]
        self.assertEqual(sorted(programs), ["scripts/analysis/compare_analogy_models.py",
                                            "scripts/analysis/compare_paired_runs.py",
                                            "scripts/analysis/full_program_report.py"])
        for path, digest in programs.items():
            with self.subTest(file=path):
                self.assertEqual(sha256(REPO / path), digest)


if __name__ == "__main__":
    unittest.main()
