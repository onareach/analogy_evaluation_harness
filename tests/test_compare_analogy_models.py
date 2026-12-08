"""Tests for scripts/analysis/compare_analogy_models.py.

Pure Python on small synthetic records; reads no result files and loads no model.
"""

from __future__ import annotations

import importlib.util
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "analysis" / "compare_analogy_models.py"


def _load():
    spec = importlib.util.spec_from_file_location("compare_analogy_models", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


cam = _load()


def rec(i, bench, kind, answer, pred, n_options=4, **extra):
    """One aeh.run record with the fields the tool reads."""
    row = {"id": i, "benchmark": bench, "subset": bench, "split": "test", "category": "c", "kind": kind,
           "n_options": n_options, "answer": answer, "pred": pred, "option_tokens": [1] * n_options,
           "shots_used": 1, "demos": [], "run": {"template": "bare"}, "time": "2026-01-01T00:00:00+00:00"}
    row.update(extra)
    return row


def all_rules(choice):
    return {"likelihood": choice, "calibrated": choice, "letter": choice}


class TestMatchedPairsWald(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(cam.matched_pairs_wald(0, 0, 0), [0.0, 0.0])

    def test_no_discordant_pairs_gives_zero_width(self):
        self.assertEqual(cam.matched_pairs_wald(0, 0, 50), [0.0, 0.0])

    def test_balanced_discordance_is_centred_on_zero(self):
        lo, hi = cam.matched_pairs_wald(8, 8, 100)
        self.assertAlmostEqual(lo, -hi)
        self.assertAlmostEqual(hi, cam.Z95 * math.sqrt(16) / 100)

    def test_known_value(self):
        # b = 10 (X only), c = 30 (Y only), n = 200: d = 0.10, se = sqrt(40 - 400/200) / 200
        lo, hi = cam.matched_pairs_wald(10, 30, 200)
        se = math.sqrt(40 - 2) / 200
        self.assertAlmostEqual(lo, 0.10 - cam.Z95 * se)
        self.assertAlmostEqual(hi, 0.10 + cam.Z95 * se)

    def test_narrower_than_an_independent_samples_interval_when_outcomes_agree(self):
        # 1000 questions, both models right on 600, each alone right on 20.
        n, both, b, c = 1000, 600, 20, 20
        lo, hi = cam.matched_pairs_wald(b, c, n)
        px, py = (both + b) / n, (both + c) / n
        independent_half_width = cam.Z95 * math.sqrt(px * (1 - px) / n + py * (1 - py) / n)
        self.assertLess(hi - lo, 2 * independent_half_width / 3)


class TestCompare(unittest.TestCase):
    def test_counts_and_difference(self):
        fx = [1, 1, 0, 0, 1, 0]
        fy = [1, 0, 1, 1, 1, 0]
        s = cam.compare(fx, fy, 200, 0)
        self.assertEqual((s["n"], s["x_correct"], s["y_correct"]), (6, 3, 4))
        self.assertEqual((s["only_x"], s["only_y"], s["both"], s["neither"]), (1, 2, 2, 1))
        self.assertAlmostEqual(s["diff"], 1 / 6)
        self.assertLessEqual(s["ci95_bootstrap"][0], s["diff"])
        self.assertGreaterEqual(s["ci95_bootstrap"][1], s["diff"])
        self.assertAlmostEqual(s["mcnemar_p"], 1.0)        # 1 vs 2 discordant: two-sided exact p is 1

    def test_empty(self):
        self.assertEqual(cam.compare([], [], 10, 0), {"n": 0})

    def test_deterministic(self):
        fx, fy = [1, 0] * 30, [0, 1, 1] * 20
        self.assertEqual(cam.compare(fx, fy, 300, 7), cam.compare(fx, fy, 300, 7))


class TestMacroPaired(unittest.TestCase):
    def test_point_estimate_is_unweighted_mean_of_benchmark_differences(self):
        small = ([1, 0], [1, 1])                 # +0.5 on 2 questions
        large = ([1] * 50 + [0] * 50, [1] * 50 + [0] * 50)   # 0 on 100 questions
        m = cam.macro_paired([small, large], 200, 0)
        self.assertEqual(m["strata"], 2)
        self.assertAlmostEqual(m["diff"], 0.25)
        self.assertAlmostEqual(m["x"], (0.5 + 0.5) / 2)
        self.assertAlmostEqual(m["y"], (1.0 + 0.5) / 2)
        self.assertLessEqual(m["ci95_bootstrap"][0], m["ci95_bootstrap"][1])

    def test_identical_models_give_zero(self):
        m = cam.macro_paired([([1, 0, 1], [1, 0, 1])], 100, 0)
        self.assertEqual((m["diff"], m["ci95_bootstrap"]), (0.0, [0.0, 0.0]))


class TestRules(unittest.TestCase):
    def test_headline_rule_by_kind(self):
        self.assertEqual(cam.rule_for(rec("sat/test/0", "sat", "word", 0, {}), "letter"), "likelihood")
        self.assertEqual(cam.rule_for(rec("arn/test/0", "arn", "story", 0, {}), "letter"), "calibrated")

    def test_controls_use_the_control_rule_whatever_their_kind(self):
        self.assertEqual(cam.rule_for(rec("piqa/validation/0", "piqa", "piqa", 0, {}), "likelihood"), "likelihood")
        self.assertEqual(cam.rule_for(rec("copa/validation/0", "copa", "copa-cause", 0, {}), "letter"), "letter")

    def test_unknown_kind_is_an_error_not_a_guess(self):
        with self.assertRaises(SystemExit):
            cam.rule_for(rec("x/test/0", "newbench", "mystery", 0, {}), "likelihood")

    def test_groups(self):
        self.assertEqual([cam.group_of(b) for b in ("sat", "scan", "analobench", "piqa", "copa")],
                         ["analogy", "analogy", "analogy", "control", "control"])

    def test_correct_is_none_when_the_rule_was_not_scored(self):
        r = rec("scan/test/0", "scan", "word", 2, {"likelihood": 2, "calibrated": 1})
        self.assertEqual(cam.correct(r, "likelihood"), 1)
        self.assertEqual(cam.correct(r, "calibrated"), 0)
        self.assertIsNone(cam.correct(r, "letter"))


class TestIds(unittest.TestCase):
    def test_repeated_identical_records_collapse_and_are_reported(self):
        rows = [rec("a", "sat", "word", 0, all_rules(0)), rec("a", "sat", "word", 0, all_rules(0)),
                rec("b", "sat", "word", 1, all_rules(1))]
        kept, identical, conflicting = cam.dedupe(rows)
        self.assertEqual(sorted(kept), ["a", "b"])
        self.assertEqual((identical, conflicting), (["a"], []))

    def test_repeated_conflicting_records_are_removed(self):
        rows = [rec("a", "sat", "word", 0, all_rules(0)), rec("a", "sat", "word", 0, all_rules(1)),
                rec("b", "sat", "word", 1, all_rules(1))]
        kept, identical, conflicting = cam.dedupe(rows)
        self.assertEqual(sorted(kept), ["b"])
        self.assertEqual((identical, conflicting), ([], ["a"]))

    def test_missing_and_disagreeing_questions_are_excluded_and_counted(self):
        m1 = {r["id"]: r for r in [rec("piqa/1", "piqa", "piqa", 0, all_rules(0), n_options=2),
                                   rec("sat/1", "sat", "word", 0, all_rules(0)),
                                   rec("sat/2", "sat", "word", 1, all_rules(0)),
                                   rec("sat/3", "sat", "word", 1, all_rules(0))]}
        m2 = {r["id"]: r for r in [rec("sat/1", "sat", "word", 0, all_rules(0)),
                                   rec("sat/2", "sat", "word", 3, all_rules(0)),        # different gold answer
                                   rec("piqa/1", "piqa", "piqa", 0, all_rules(1), n_options=2),
                                   rec("u2/9", "u2", "word", 0, all_rules(0))]}          # only in the second model
        ids, report = cam.align_models({"one": m1, "two": m2})
        self.assertEqual(ids, ["sat/1", "piqa/1"])                  # benchmark order, controls last
        self.assertEqual(report["ids_in_any_model"], 5)
        self.assertEqual(report["ids_in_every_model"], 3)
        self.assertEqual(report["ids_with_disagreeing_item_fields"], 1)
        self.assertEqual(report["disagreeing_examples"], {"sat/2": ["answer"]})
        self.assertEqual(report["missing_per_model"], {"one": 1, "two": 1})
        self.assertEqual(report["usable_common_ids"], 2)


class TestAnalyse(unittest.TestCase):
    def setUp(self):
        # 4 word-analogy questions (sat), 2 story questions (arn), 2 control questions (piqa).
        def model(sat, arn, piqa, scan_letter=True):
            rows = []
            for k, ok in enumerate(sat):
                rows.append(rec(f"sat/{k}", "sat", "word", 0, {"likelihood": 0 if ok else 1, "calibrated": 1, "letter": 1}))
            for k, ok in enumerate(arn):       # story: only `calibrated` counts
                rows.append(rec(f"arn/{k}", "arn", "story", 1, {"likelihood": 0, "calibrated": 1 if ok else 0, "letter": 0},
                                n_options=2))
            for k, ok in enumerate(piqa):
                rows.append(rec(f"piqa/{k}", "piqa", "piqa", 0, {"likelihood": 0 if ok else 1, "calibrated": 0, "letter": 1},
                                n_options=2))
            return {r["id"]: r for r in rows}
        self.models = {"ref": model([1, 1, 1, 0], [1, 0], [1, 1]),
                       "a": model([1, 0, 0, 0], [0, 0], [0, 1]),
                       "b": model([1, 1, 0, 1], [1, 0], [1, 1])}
        self.ids, _ = cam.align_models(self.models)
        self.res = cam.analyse(self.models, self.ids, [("b", "a"), ("b", "ref"), ("a", "ref")], "ref", "likelihood", 200, 0)

    def test_scopes_are_kept_apart(self):
        self.assertEqual(self.res["counts"]["by_scope"], {"analogy": 6, "control": 2, "combined": 8})
        acc = self.res["accuracy"]["by_scope"]
        self.assertEqual([acc["analogy"][m]["correct"] for m in ("ref", "a", "b")], [4, 1, 4])
        self.assertEqual([acc["control"][m]["correct"] for m in ("ref", "a", "b")], [2, 1, 2])
        self.assertEqual([acc["combined"][m]["correct"] for m in ("ref", "a", "b")], [6, 2, 6])

    def test_each_question_is_scored_under_its_own_rule(self):
        by = self.res["accuracy"]["by_benchmark"]
        self.assertEqual((by["sat"]["rule"], by["arn"]["rule"], by["piqa"]["rule"]), ("likelihood", "calibrated", "likelihood"))
        self.assertEqual(by["arn"]["ref"]["correct"], 1)

    def test_combined_difference_decomposes_exactly(self):
        for c in self.res["comparisons"]:
            parts = c["combined_decomposition"]
            total = parts["analogy"]["contribution_to_combined_diff"] + parts["control"]["contribution_to_combined_diff"]
            self.assertAlmostEqual(total, c["by_scope"]["combined"]["diff"])

    def test_pair_direction_is_y_minus_x(self):
        c = self.res["comparisons"][0]
        self.assertEqual((c["y"], c["x"]), ("b", "a"))
        self.assertAlmostEqual(c["by_scope"]["analogy"]["diff"], (4 - 1) / 6)
        self.assertEqual((c["by_scope"]["analogy"]["only_x"], c["by_scope"]["analogy"]["only_y"]), (0, 3))

    def test_holm_families_are_present(self):
        for c in self.res["comparisons"]:
            self.assertIn("p_holm_across_comparisons", c["by_scope"]["analogy"])
            self.assertIn("p_holm_across_comparisons", c["by_scope"]["control"])
            self.assertNotIn("p_holm_across_comparisons", c["by_scope"]["combined"])
            for b in ("sat", "arn"):
                self.assertIn("p_holm_within_comparison", c["by_benchmark"][b])
                self.assertIn("p_holm_all_comparisons_and_benchmarks", c["by_benchmark"][b])
                self.assertGreaterEqual(c["by_benchmark"][b]["p_holm_all_comparisons_and_benchmarks"],
                                        c["by_benchmark"][b]["p_holm_within_comparison"] - 1e-12)
            self.assertNotIn("p_holm_all_comparisons_and_benchmarks", c["by_benchmark"]["piqa"])

    def test_kept_and_gained_relative_to_the_reference(self):
        an = self.res["retention"]["scopes"]["analogy"]
        self.assertEqual((an["reference_correct"], an["reference_wrong"]), (4, 2))
        self.assertEqual((an["models"]["a"]["kept"], an["models"]["a"]["lost"], an["models"]["a"]["gained"]), (1, 3, 0))
        self.assertEqual((an["models"]["b"]["kept"], an["models"]["b"]["lost"], an["models"]["b"]["gained"]), (3, 1, 1))
        self.assertEqual(an["models"]["b"]["net_change_in_correct"], 0)
        self.assertEqual(len(an["between_models"]), 1)             # only the pair without the reference
        self.assertEqual(an["between_models"][0]["on_reference_correct"]["n"], 4)

    def test_question_without_a_prediction_under_its_rule_is_excluded_and_listed(self):
        models = {k: dict(v) for k, v in self.models.items()}
        broken = dict(models["a"]["sat/0"])
        broken["pred"] = {"calibrated": 0, "letter": 0}             # no likelihood prediction
        models["a"]["sat/0"] = broken
        ids, _ = cam.align_models(models)
        res = cam.analyse(models, ids, [("b", "a")], None, "likelihood", 50, 0)
        self.assertEqual(res["questions_without_a_prediction_under_the_rule"], ["sat/0"])
        self.assertEqual(res["counts"]["by_scope"]["analogy"], 5)
        self.assertIsNone(res["retention"])


if __name__ == "__main__":
    unittest.main()
