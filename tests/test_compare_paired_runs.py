"""Tests for the statistics helpers of scripts/analysis/compare_paired_runs.py.

Pure Python; reads no result files and loads no model.
"""

from __future__ import annotations

import importlib.util
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "analysis" / "compare_paired_runs.py"


def _load():
    spec = importlib.util.spec_from_file_location("compare_paired_runs", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


cpr = _load()


class TestMcNemar(unittest.TestCase):
    def test_no_discordant_pairs(self):
        self.assertEqual(cpr.mcnemar_exact(0, 0), 1.0)

    def test_known_values(self):
        # 0 of 5 one way: 2 * (1/32)
        self.assertAlmostEqual(cpr.mcnemar_exact(0, 5), 2 / 32)
        self.assertAlmostEqual(cpr.mcnemar_exact(5, 0), 2 / 32)
        # balanced counts give p = 1 (capped)
        self.assertEqual(cpr.mcnemar_exact(7, 7), 1.0)
        # 1 vs 9: 2 * (C(10,0) + C(10,1)) / 2^10
        self.assertAlmostEqual(cpr.mcnemar_exact(1, 9), 2 * 11 / 1024)

    def test_agrees_with_project_implementation(self):
        from aeh.report import mcnemar_exact
        for b, c in [(0, 0), (3, 11), (18, 13), (120, 75), (7, 7)]:
            self.assertEqual(cpr.mcnemar_exact(b, c), mcnemar_exact(b, c))


class TestHolm(unittest.TestCase):
    def test_textbook_example(self):
        adj = cpr.holm([0.01, 0.04, 0.03, 0.005])
        for got, want in zip(adj, [0.03, 0.06, 0.06, 0.02]):
            self.assertAlmostEqual(got, want)

    def test_monotone_and_capped(self):
        adj = cpr.holm([0.5, 0.6, 0.9])
        self.assertEqual(adj, [1.0, 1.0, 1.0])
        self.assertEqual(cpr.holm([]), [])
        self.assertEqual(cpr.holm([0.2]), [0.2])


class TestPairedBinary(unittest.TestCase):
    def test_counts_and_difference(self):
        a = [1, 1, 0, 0, 1, 0, 1, 1]
        b = [1, 0, 1, 1, 1, 1, 1, 0]
        s = cpr.paired_binary(a, b, n_boot=200, seed=0)
        self.assertEqual((s["a_correct"], s["b_correct"], s["only_a"], s["only_b"], s["both"]), (5, 6, 2, 3, 3))
        self.assertAlmostEqual(s["diff"], 1 / 8)
        self.assertLessEqual(s["ci95"][0], s["diff"])
        self.assertGreaterEqual(s["ci95"][1], s["diff"])
        self.assertEqual(s["p"], cpr.mcnemar_exact(2, 3))

    def test_deterministic(self):
        a, b = [1, 0] * 50, [0, 1, 1, 1] * 25
        self.assertEqual(cpr.paired_binary(a, b, 300, 7), cpr.paired_binary(a, b, 300, 7))

    def test_identical_runs(self):
        a = [1, 0, 1, 1, 0]
        s = cpr.paired_binary(a, list(a), 100, 0)
        self.assertEqual((s["diff"], s["ci95"], s["p"]), (0.0, [0.0, 0.0], 1.0))


class TestSignFlip(unittest.TestCase):
    def test_all_zero(self):
        self.assertEqual(cpr.sign_flip_p([0.0] * 20, 100, 0), 1.0)

    def test_one_sided_differences_are_extreme(self):
        # 12 equal positive differences: only all-plus or all-minus are as extreme, 2 / 4096
        p = cpr.sign_flip_p([0.5] * 12, 20000, 0)
        self.assertLess(p, 0.005)

    def test_balanced_differences_are_not(self):
        p = cpr.sign_flip_p([0.3, -0.3] * 30, 2000, 0)
        self.assertGreater(p, 0.9)

    def test_matches_exact_enumeration(self):
        d = [0.9, 0.4, -0.2, 0.7, 0.1, -0.3, 0.6, 0.0]
        nz = [x for x in d if x]
        obs = abs(sum(nz))
        exact = sum(1 for bits in range(2 ** len(nz))
                    if abs(sum(-x if bits >> i & 1 else x for i, x in enumerate(nz))) >= obs - 1e-12) / 2 ** len(nz)
        self.assertAlmostEqual(cpr.sign_flip_p(d, 40000, 3), exact, delta=0.01)


class TestF1(unittest.TestCase):
    def test_micro_formula(self):
        self.assertEqual(cpr.f1_of(0, 0, 0), 1.0)
        self.assertEqual(cpr.f1_of(0, 3, 0), 0.0)
        self.assertAlmostEqual(cpr.f1_of(3, 4, 6), 0.6)

    def test_paired_f1(self):
        rows_a = [{"f1": 1.0, "matched": 2, "n_pred": 2, "n_gold": 2}, {"f1": 0.5, "matched": 1, "n_pred": 2, "n_gold": 2}]
        rows_b = [{"f1": 1.0, "matched": 2, "n_pred": 2, "n_gold": 2}, {"f1": 1.0, "matched": 2, "n_pred": 2, "n_gold": 2}]
        s = cpr.paired_f1(rows_a, rows_b, "f1", "matched", n_boot=100, n_perm=100, seed=0)
        self.assertAlmostEqual(s["macro"]["a"], 0.75)
        self.assertAlmostEqual(s["macro"]["b"], 1.0)
        self.assertAlmostEqual(s["micro"]["a"], 0.75)
        self.assertAlmostEqual(s["micro"]["diff"], 0.25)
        self.assertEqual(s["macro"]["examples_with_different_f1"], 1)
        self.assertTrue(math.isfinite(s["macro"]["p_sign_flip"]))


class TestVerdict(unittest.TestCase):
    def test_labels(self):
        self.assertEqual(cpr.verdict(0.01, [0.1, 0.2]), "supported")
        self.assertEqual(cpr.verdict(0.2, [0.1, 0.2]), "not supported")
        self.assertEqual(cpr.verdict(None, [0.1, 0.2]), "interval excludes 0")
        self.assertEqual(cpr.verdict(None, [-0.1, 0.2]), "interval includes 0")


if __name__ == "__main__":
    unittest.main()
