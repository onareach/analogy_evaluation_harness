"""Tests for aeh.lf_relational_metrics (relation-level comparison of COGS / SLOG
logical forms).

    python3 -m unittest tests.test_lf_relational_metrics

CPU only, standard library only, no model and no network.  The tests that read
archived prediction files skip themselves when the files are absent (results/
is not tracked by Git).
"""

from __future__ import annotations

import json
import os
import random
import unittest
from collections import Counter
from pathlib import Path

from aeh.lf_relational_metrics import (
    Atom, aggregate, align, compare_lfs, parse_lf, prf, score_mapping, tokenize,
)
from aeh.slog import exact_match

ROOT = Path(__file__).resolve().parents[1]

G3 = "* dog ( x _ 1 ) ; sell . agent ( x _ 2 , Emma ) AND sell . theme ( x _ 2 , x _ 1 )"
CHASE = "cat ( x _ 1 ) AND dog ( x _ 3 ) AND chase . agent ( x _ 2 , x _ 1 ) AND chase . theme ( x _ 2 , x _ 3 )"
CENTER = ("* cat ( x _ 1 ) ; * dog ( x _ 4 ) ; * rat ( x _ 7 ) ; cat . nmod ( x _ 1 , x _ 9 ) AND "
          "dog . nmod ( x _ 4 , x _ 8 ) AND chase . agent ( x _ 8 , x _ 7 ) AND chase . theme ( x _ 8 , x _ 4 ) AND "
          "bite . agent ( x _ 9 , x _ 4 ) AND bite . theme ( x _ 9 , x _ 1 ) AND sleep . agent ( x _ 10 , x _ 1 )")


# --------------------------------------------------------------------------- #
# Independent reference implementations (do not call the library's scorer)      #
# --------------------------------------------------------------------------- #

def _apply(atom: Atom, phi: dict):
    args = []
    for a in atom.args:
        if isinstance(a, int):
            if phi.get(a) is None:
                return None
            args.append(phi[a])
        else:
            args.append(a)
    return (atom.definite, atom.predicate, tuple(args))


def _score(gold, pred, phi) -> int:
    have = Counter((a.definite, a.predicate, a.args) for a in pred)
    want = Counter(x for x in (_apply(a, phi) for a in gold) if x is not None)
    return sum(min(n, have[k]) for k, n in want.items())


def brute_force(gold, pred) -> int:
    """Best matched-atom count over EVERY injective partial variable mapping."""
    gv = sorted({v for a in gold for v in a.variables()})
    pv = sorted({v for a in pred for v in a.variables()})
    best = 0

    def rec(i, phi, used):
        nonlocal best
        if i == len(gv):
            best = max(best, _score(gold, pred, phi))
            return
        phi[gv[i]] = None
        rec(i + 1, phi, used)
        for u in pv:
            if u not in used:
                phi[gv[i]] = u
                used.add(u)
                rec(i + 1, phi, used)
                used.discard(u)
        del phi[gv[i]]

    rec(0, {}, set())
    return best


def lf(atoms) -> str:
    """Render atoms in the benchmark format (definite atoms in the prefix)."""
    d = [a.render() for a in atoms if a.definite]
    m = [a.render() for a in atoms if not a.definite]
    if d and m:
        return " ; ".join(d) + " ; " + " AND ".join(m)
    return " ; ".join(d) if d else " AND ".join(m)


def rename(atoms, mapping):
    return [Atom(a.definite, a.predicate, tuple(mapping[x] if isinstance(x, int) else x for x in a.args))
            for a in atoms]


def random_atoms(rng, n, nv):
    out = []
    for _ in range(n):
        k = rng.random()
        if k < 0.3:
            out.append(Atom(rng.random() < 0.3, (rng.choice("ab"),), (rng.randrange(nv),)))
        elif k < 0.85:
            second = rng.randrange(nv) if rng.random() < 0.8 else rng.choice(["Emma", "Liam"])
            out.append(Atom(False, (rng.choice("pq"), rng.choice(["agent", "theme"])), (rng.randrange(nv), second)))
        else:
            out.append(Atom(False, (rng.choice("ab"), "nmod"),
                            (rng.randrange(nv), rng.randrange(nv), rng.randrange(nv))))
    return out


def random_chain(rng, n_events, labels="pq", names=("Emma", "Liam")):
    """An embedding chain with repeated verbs, like CP recursion: the hard case
    for alignment because many atoms carry the same predicate."""
    atoms = []
    for v in range(n_events):
        atoms.append(Atom(False, (rng.choice(labels), "agent"), (v, rng.choice(names))))
        if v + 1 < n_events:
            atoms.append(Atom(False, (rng.choice(labels), "ccomp"), (v, v + 1)))
    return atoms


def shuffled_copy(rng, atoms):
    """Same structure: variables renamed by a random permutation, atoms shuffled."""
    vs = sorted({v for a in atoms for v in a.variables()})
    out = rename(atoms, dict(zip(vs, rng.sample(vs, len(vs)))))
    rng.shuffle(out)
    return out


# --------------------------------------------------------------------------- #
# Parsing                                                                       #
# --------------------------------------------------------------------------- #

class TestParsing(unittest.TestCase):
    def test_gold_form_structure(self):
        p = parse_lf(G3)
        self.assertEqual(p.status, "ok")
        self.assertEqual(p.atoms, [Atom(True, ("dog",), (1,)),
                                   Atom(False, ("sell", "agent"), (2, "Emma")),
                                   Atom(False, ("sell", "theme"), (2, 1))])
        self.assertEqual(p.warnings, [])
        self.assertEqual([a.atom_class for a in p.atoms], ["noun", "verb_role", "verb_role"])

    def test_atom_classes_of_modifiers_and_off_inventory(self):
        p = parse_lf("cat . nmod . on ( x _ 1 , x _ 4 ) AND cat . nmod ( x _ 1 , x _ 6 ) AND "
                     "see . theme ( x _ 2 , ? ) AND like . frog ( x _ 16 ) AND donut ( x _ 1 , x _ 2 )")
        self.assertEqual(p.status, "ok")
        self.assertEqual([a.atom_class for a in p.atoms],
                         ["pp_modifier", "rc_modifier", "verb_role", "off_inventory", "off_inventory"])
        self.assertEqual(p.atoms[2].args, (2, "?"))

    def test_spacing_does_not_matter(self):
        compact = "*dog(x_1);sell.agent(x_2,Emma) AND sell.theme(x_2,x_1)"
        self.assertEqual(parse_lf(compact).atoms, parse_lf(G3).atoms)
        self.assertEqual(parse_lf("  " + G3.replace(" ", "   ") + " ").atoms, parse_lf(G3).atoms)
        self.assertEqual(tokenize("cat(x_12)"), ["cat", "(", "x", "_", "12", ")"])

    def test_capitalized_noun_and_render_round_trip(self):
        p = parse_lf("* TV ( x _ 1 ) ; see . agent ( x _ 2 , x _ 1 )")
        self.assertEqual(p.atoms[0], Atom(True, ("TV",), (1,)))
        self.assertEqual(lf(p.atoms), "* TV ( x _ 1 ) ; see . agent ( x _ 2 , x _ 1 )")

    def test_empty_strings(self):
        for s in ("", "   ", "\n\t"):
            p = parse_lf(s)
            self.assertEqual((p.status, p.n_units), ("empty", 0))

    def test_malformed_segments_are_kept_with_a_reason(self):
        cases = {
            "cat ( x _ 1": "truncated_atom",                       # unbalanced bracket
            "cat ( x _": "truncated_atom",
            "cat ( x": "truncated_atom",
            "cat (": "truncated_atom",
            "cat": None,                                            # bare primitive -> unsupported, below
            "see . agent ( x _ 2 ,": "truncated_atom",
            "see . agent": "truncated_atom",
            "see .": "malformed_predicate",
            "cat x _ 1 )": "missing_open_paren",
            "cat ( ( x _ 1 ) )": "invalid_argument",                # nesting is not in the grammar
            "cat ( x _ roll )": "invalid_variable",
            "cat ( x 1 )": "invalid_variable",
            "cat ( x _ 01 )": "invalid_variable",
            "cat ( y _ 1 )": "invalid_argument",
            "cat ( emma )": "invalid_argument",                     # constants are capitalized
            "cat ( )": "empty_argument_list",
            "cat ( x _ 1 x _ 2 )": "missing_comma_or_close_paren",
            "cat ( x _ 1 ) dog ( x _ 2 )": "trailing_tokens",
            "( x _ 1 )": "missing_predicate",
            "* house / x _ 23 )": "unknown_character",
            "* father - 20 - 24 )": "unknown_character",
            "cat ( x _ 1 ) OR dog ( x _ 2 )": "trailing_tokens",    # unsupported operator
            "NOT cat ( x _ 1 )": "missing_open_paren",
        }
        for text, reason in cases.items():
            if reason is None:
                continue
            p = parse_lf(text)
            self.assertEqual(p.status, "malformed", text)
            self.assertEqual([m.reason for m in p.malformed], [reason], text)
            self.assertEqual(p.atoms, [], text)

    def test_incomplete_conjunction_and_truncation_keep_the_good_atoms(self):
        p = parse_lf("cat ( x _ 1 ) AND")
        self.assertEqual((p.status, len(p.atoms), [m.reason for m in p.malformed]),
                         ("malformed", 1, ["empty_segment"]))
        p = parse_lf(G3[:-6])                               # cut inside the last atom
        self.assertEqual((p.status, len(p.atoms), [m.reason for m in p.malformed]),
                         ("malformed", 2, ["truncated_atom"]))
        self.assertEqual(p.n_units, 3)

    def test_unsupported_constructs_are_reported_not_scored(self):
        p = parse_lf("LAMBDA a . LAMBDA e . hold . theme ( e , a )")
        self.assertEqual((p.status, p.unsupported_reason), ("unsupported", "lambda_abstraction"))
        p = parse_lf("shark")
        self.assertEqual((p.status, p.unsupported_reason), ("unsupported", "bare_primitive"))

    def test_definite_marker_outside_prefix_is_a_warning_only(self):
        p = parse_lf("cat ( x _ 1 ) AND * dog ( x _ 2 )")
        self.assertEqual(p.status, "ok")
        self.assertEqual(p.atoms[1], Atom(True, ("dog",), (2,)))
        self.assertIn("definite_atom_not_in_prefix", p.warnings)
        self.assertIn("indefinite_atom_in_prefix", parse_lf("cat ( x _ 1 ) ; dog ( x _ 2 )").warnings)

    def test_parser_never_raises_on_token_soup(self):
        rng = random.Random(3)
        vocab = ["cat", "x", "_", "1", "12", "(", ")", ",", ".", ";", "AND", "*", "?", "Emma",
                 "LAMBDA", "/", "-", "agent", "é", "x_3", "((", "A"]
        for _ in range(3000):
            s = " ".join(rng.choice(vocab) for _ in range(rng.randrange(0, 14)))
            p = parse_lf(s)
            self.assertIn(p.status, ("ok", "malformed", "empty", "unsupported"))
            c = compare_lfs(G3, s)
            if c.scorable:
                self.assertLessEqual(c.matched, min(c.n_gold, c.n_pred))
                self.assertTrue(0.0 <= c.f1 <= 1.0)
            else:
                self.assertTrue(c.unscorable_reason.startswith("prediction_unsupported"))


# --------------------------------------------------------------------------- #
# Comparison behaviour                                                          #
# --------------------------------------------------------------------------- #

class Base(unittest.TestCase):
    def check(self, gold, pred, matched, *, equivalent=False, n_gold=None, n_pred=None):
        c = compare_lfs(gold, pred)
        self.assertTrue(c.scorable)
        self.assertTrue(c.alignment_proven_optimal)
        self.assertEqual(c.matched, matched, (gold, pred))
        self.assertEqual(c.matched_upper_bound, matched)
        self.assertEqual(brute_force(parse_lf(gold).atoms, parse_lf(pred).atoms), matched, (gold, pred))
        self.assertIs(c.structurally_equivalent, equivalent)
        if n_gold is not None:
            self.assertEqual(c.n_gold, n_gold)
        if n_pred is not None:
            self.assertEqual(c.n_pred, n_pred)
        self.assertAlmostEqual(c.precision, matched / c.n_pred if c.n_pred else (1.0 if not c.n_gold else 0.0))
        self.assertAlmostEqual(c.recall, matched / c.n_gold if c.n_gold else (1.0 if not c.n_pred else 0.0))
        return c


class TestStructuralAgreement(Base):
    def test_identical_forms(self):
        c = self.check(G3, G3, 3, equivalent=True)
        self.assertEqual((c.f1, c.index_sensitive_matched, c.alignment_method), (1.0, 3, "identical"))
        self.assertTrue(exact_match(G3, G3))

    def test_consistently_renamed_variables_are_equivalent_but_not_exact_match(self):
        pred = "* dog ( x _ 7 ) ; sell . agent ( x _ 3 , Emma ) AND sell . theme ( x _ 3 , x _ 7 )"
        c = self.check(G3, pred, 3, equivalent=True)
        self.assertEqual(c.f1, 1.0)
        self.assertEqual(c.mapping, {"1": 7, "2": 3})
        self.assertFalse(exact_match(pred, G3))
        self.assertEqual(c.index_sensitive_matched, 0)        # the index-sensitive view sees nothing shared
        self.assertFalse(c.index_preserving_alignment)

    def test_swapped_variable_names_are_equivalent(self):
        pred = "* dog ( x _ 2 ) ; sell . agent ( x _ 1 , Emma ) AND sell . theme ( x _ 1 , x _ 2 )"
        self.check(G3, pred, 3, equivalent=True)

    def test_reordered_atoms_are_equivalent(self):
        pred = "* dog ( x _ 1 ) ; sell . theme ( x _ 2 , x _ 1 ) AND sell . agent ( x _ 2 , Emma )"
        c = self.check(G3, pred, 3, equivalent=True)
        self.assertFalse(exact_match(pred, G3))
        self.assertTrue(c.index_preserving_alignment)
        self.assertEqual(c.index_sensitive_f1, 1.0)


class TestPredicateIdentity(Base):
    def test_different_predicate(self):
        c = self.check(G3, G3.replace("dog", "cat"), 2, n_gold=3, n_pred=3)
        self.assertAlmostEqual(c.f1, 2 / 3)
        self.check(G3, G3.replace("sell . theme", "buy . theme"), 2)

    def test_missing_unary_predicate(self):
        c = self.check(G3, "sell . agent ( x _ 2 , Emma ) AND sell . theme ( x _ 2 , x _ 1 )", 2, n_pred=2)
        self.assertEqual((c.precision, c.recall), (1.0, 2 / 3))
        self.assertAlmostEqual(c.f1, 0.8)

    def test_extra_predicate(self):
        c = self.check(G3, G3 + " AND cat ( x _ 5 )", 3, n_pred=4)
        self.assertEqual((c.precision, c.recall), (0.75, 1.0))
        self.assertAlmostEqual(c.f1, 6 / 7)

    def test_wrong_arity(self):
        c = self.check(G3, G3.replace("dog ( x _ 1 )", "dog ( x _ 1 , x _ 2 )"), 2)
        self.assertEqual(c.pred_status, "ok")
        self.check("give . agent ( x _ 1 , Emma )", "give . agent ( x _ 1 , Emma , Liam )", 0)

    def test_definiteness_is_part_of_the_predicate(self):
        self.check(G3, "dog ( x _ 1 ) AND sell . agent ( x _ 2 , Emma ) AND sell . theme ( x _ 2 , x _ 1 )", 2)

    def test_constants(self):
        self.check("sell . agent ( x _ 2 , Emma )", "sell . agent ( x _ 2 , Liam )", 0)
        self.check("sell . agent ( x _ 2 , Emma )", "sell . agent ( x _ 2 , x _ 5 )", 0)   # variable is not a name
        self.check("see . theme ( x _ 2 , ? )", "see . theme ( x _ 2 , Emma )", 0)


class TestArgumentsAndRoles(Base):
    def test_agent_theme_reversal_is_not_equivalent(self):
        pred = "cat ( x _ 1 ) AND dog ( x _ 3 ) AND chase . agent ( x _ 2 , x _ 3 ) AND chase . theme ( x _ 2 , x _ 1 )"
        c = self.check(CHASE, pred, 2)
        self.assertEqual(c.f1, 0.5)
        self.assertEqual(c.predicate_label_matched, 4)     # a bag-of-predicates view would call this perfect
        self.check("sell . agent ( x _ 2 , Emma ) AND sell . theme ( x _ 2 , Liam )",
                   "sell . agent ( x _ 2 , Liam ) AND sell . theme ( x _ 2 , Emma )", 0)

    def test_argument_order(self):
        gold = "cat ( x _ 1 ) AND mat ( x _ 4 ) AND cat . nmod . on ( x _ 1 , x _ 4 )"
        self.check(gold, "cat ( x _ 1 ) AND mat ( x _ 4 ) AND cat . nmod . on ( x _ 4 , x _ 1 )", 2)

    def test_wrong_role_label(self):
        self.check(G3, G3.replace("sell . theme", "sell . recipient"), 2)

    def test_missing_role(self):
        gold = "give . agent ( x _ 3 , Mia ) AND give . theme ( x _ 3 , ? ) AND give . recipient ( x _ 3 , Emma )"
        c = self.check(gold, "give . agent ( x _ 3 , Mia ) AND give . theme ( x _ 3 , ? )", 2)
        self.assertEqual((c.precision, c.recall), (1.0, 2 / 3))

    def test_added_relation(self):
        c = self.check(CHASE, CHASE + " AND chase . recipient ( x _ 2 , x _ 1 )", 4, n_pred=5)
        self.assertEqual((c.precision, c.recall), (0.8, 1.0))

    def test_shared_variable_split(self):
        # gold: one selling event; prediction: agent and theme attached to different events
        self.check(G3, "* dog ( x _ 1 ) ; sell . agent ( x _ 2 , Emma ) AND sell . theme ( x _ 3 , x _ 1 )", 2)

    def test_distinct_variables_merged(self):
        gold = "cat ( x _ 1 ) AND dog ( x _ 2 ) AND chase . agent ( x _ 3 , x _ 1 ) AND chase . theme ( x _ 3 , x _ 2 )"
        pred = "cat ( x _ 1 ) AND dog ( x _ 1 ) AND chase . agent ( x _ 3 , x _ 1 ) AND chase . theme ( x _ 3 , x _ 1 )"
        self.check(gold, pred, 2)
        self.check(pred, gold, 2)                         # and the reverse: one gold variable cannot be split

    def test_reflexive_pattern_must_be_preserved(self):
        self.check("see . theme ( x _ 1 , x _ 1 )", "see . theme ( x _ 1 , x _ 2 )", 0)
        self.check("see . theme ( x _ 1 , x _ 2 )", "see . theme ( x _ 3 , x _ 3 )", 0)


class TestGraphStructure(Base):
    def test_shared_entity_across_events(self):
        gold = "boy ( x _ 1 ) AND run . agent ( x _ 2 , x _ 1 ) AND see . agent ( x _ 4 , x _ 1 )"
        self.check(gold, "boy ( x _ 1 ) AND run . agent ( x _ 2 , x _ 1 ) AND see . agent ( x _ 4 , x _ 5 )", 2)
        self.check(gold, "boy ( x _ 9 ) AND see . agent ( x _ 8 , x _ 9 ) AND run . agent ( x _ 7 , x _ 9 )", 3,
                   equivalent=True)

    def test_multiple_events_with_repeated_predicates(self):
        gold = ("like . agent ( x _ 1 , Emma ) AND like . ccomp ( x _ 1 , x _ 4 ) AND like . agent ( x _ 4 , Liam ) "
                "AND like . ccomp ( x _ 4 , x _ 7 ) AND run . agent ( x _ 7 , Noah )")
        renamed = ("run . agent ( x _ 1 , Noah ) AND like . ccomp ( x _ 9 , x _ 1 ) AND like . agent ( x _ 9 , Liam ) "
                   "AND like . ccomp ( x _ 5 , x _ 9 ) AND like . agent ( x _ 5 , Emma )")
        self.check(gold, renamed, 5, equivalent=True)
        # Emma and Liam exchanged: two different alignments each recover 3 atoms, none recovers more
        swapped = gold.replace("Emma", "#").replace("Liam", "Emma").replace("#", "Liam")
        self.check(gold, swapped, 3)

    def test_duplicate_atoms_count_once_each(self):
        c = self.check("cat ( x _ 1 )", "cat ( x _ 1 ) AND cat ( x _ 1 )", 1, n_pred=2)
        self.assertEqual((c.precision, c.recall), (0.5, 1.0))
        c = self.check("cat ( x _ 1 ) AND cat ( x _ 1 )", "cat ( x _ 1 )", 1, n_gold=2)
        self.assertEqual((c.precision, c.recall), (1.0, 0.5))
        self.check("cat ( x _ 1 ) AND cat ( x _ 1 )", "cat ( x _ 4 ) AND cat ( x _ 4 )", 2, equivalent=True)
        # two distinct gold cats cannot both map onto one predicted cat mentioned twice
        self.check("cat ( x _ 1 ) AND cat ( x _ 2 )", "cat ( x _ 5 ) AND cat ( x _ 5 )", 1)

    def test_center_embedded_form(self):
        p = parse_lf(CENTER)
        self.assertEqual((p.status, len(p.atoms)), ("ok", 10))
        rng = random.Random(5)
        for _ in range(5):
            self.check(CENTER, lf(shuffled_copy(rng, p.atoms)), 10, equivalent=True)
        # the two relative clauses attach their objects to the wrong nouns
        wrong = CENTER.replace("chase . theme ( x _ 8 , x _ 4 )", "chase . theme ( x _ 8 , x _ 1 )") \
                      .replace("bite . theme ( x _ 9 , x _ 1 )", "bite . theme ( x _ 9 , x _ 4 )")
        c = self.check(CENTER, wrong, 8)
        self.assertEqual(c.matched_gold_by_class["verb_role"], 3)
        self.assertEqual(c.gold_atoms_by_class, {"noun": 3, "verb_role": 5, "rc_modifier": 2})

    def test_global_alignment_beats_identity_and_greedy_choices(self):
        gold = "a ( x _ 1 ) AND p . agent ( x _ 2 , x _ 1 ) AND p . theme ( x _ 2 , x _ 3 ) AND b ( x _ 3 )"
        pred = ("a ( x _ 1 ) AND a ( x _ 6 ) AND p . agent ( x _ 5 , x _ 6 ) AND p . theme ( x _ 5 , x _ 7 ) "
                "AND b ( x _ 7 )")
        c = self.check(gold, pred, 4, n_pred=5)
        self.assertEqual(c.index_sensitive_matched, 1)       # keeping x _ 1 -> x _ 1 would recover one atom
        self.assertEqual(c.mapping, {"1": 6, "2": 5, "3": 7})

    def test_global_alignment_differs_from_per_atom_matching(self):
        # every gold atom has a same-predicate partner, but no single renaming serves them all
        pred = "cat ( x _ 1 ) AND dog ( x _ 3 ) AND chase . agent ( x _ 2 , x _ 3 ) AND chase . theme ( x _ 2 , x _ 1 )"
        c = compare_lfs(CHASE, pred)
        g, p = parse_lf(CHASE).atoms, parse_lf(pred).atoms
        per_atom = sum(1 for a in g if any(align([a], [b]).matched for b in p))
        self.assertEqual(per_atom, 4)
        self.assertEqual(c.matched, 2)


# --------------------------------------------------------------------------- #
# Metrics, empty and malformed policy                                           #
# --------------------------------------------------------------------------- #

class TestMetrics(Base):
    def test_f1_one_and_zero(self):
        self.assertEqual(compare_lfs(G3, G3).f1, 1.0)
        c = self.check(G3, "cat ( x _ 1 ) AND run . agent ( x _ 2 , x _ 1 )", 0)
        self.assertEqual((c.precision, c.recall, c.f1), (0.0, 0.0, 0.0))

    def test_analytic_partial_scores(self):
        # 3 of 4 gold atoms recovered by a 6-atom prediction: P = 1/2, R = 3/4, F1 = 3/5
        pred = ("cat ( x _ 1 ) AND dog ( x _ 3 ) AND chase . agent ( x _ 2 , x _ 1 ) AND chase . theme ( x _ 2 , x _ 9 ) "
                "AND rat ( x _ 9 ) AND rat ( x _ 8 )")
        c = self.check(CHASE, pred, 3, n_gold=4, n_pred=6)
        self.assertEqual((c.precision, c.recall), (0.5, 0.75))
        self.assertAlmostEqual(c.f1, 0.6)

    def test_prf_definition(self):
        self.assertEqual(prf(0, 0, 0), (1.0, 1.0, 1.0))
        self.assertEqual(prf(0, 0, 5), (0.0, 0.0, 0.0))
        self.assertEqual(prf(0, 5, 0), (0.0, 0.0, 0.0))
        self.assertEqual(prf(2, 4, 8), (0.5, 0.25, 2 * 0.5 * 0.25 / 0.75))

    def test_empty_policy(self):
        c = compare_lfs("", "")
        self.assertEqual((c.scorable, c.f1, c.structurally_equivalent), (True, 1.0, True))
        c = compare_lfs(G3, "")
        self.assertEqual((c.scorable, c.pred_status, c.n_pred, c.matched), (True, "empty", 0, 0))
        self.assertEqual((c.precision, c.recall, c.f1, c.structurally_equivalent), (0.0, 0.0, 0.0, False))
        c = compare_lfs("", G3)
        self.assertEqual((c.scorable, c.precision, c.recall, c.f1, c.structurally_equivalent),
                         (True, 0.0, 0.0, 0.0, False))

    def test_malformed_prediction_policy(self):
        # two good atoms, the third cut off: the fragment counts as a wrong predicted unit
        c = compare_lfs(G3, G3[:-6])
        self.assertEqual((c.pred_status, c.n_pred, c.n_pred_malformed, c.matched), ("malformed", 3, 1, 2))
        self.assertAlmostEqual(c.f1, 2 / 3)
        self.assertIs(c.structurally_equivalent, False)
        # every gold atom present plus garbage: full recall, never "equivalent"
        c = compare_lfs(G3, G3 + " AND cat ( x _")
        self.assertEqual((c.n_pred, c.matched, c.recall, c.precision), (4, 3, 1.0, 0.75))
        self.assertIs(c.structurally_equivalent, False)
        # one malformed segment replacing one atom keeps the counts equal but is still not equivalent
        c = compare_lfs("cat ( x _ 1 )", "cat ( x _ 1")
        self.assertEqual((c.n_gold, c.n_pred, c.matched, c.f1), (1, 1, 0, 0.0))
        self.assertIs(c.structurally_equivalent, False)
        c = compare_lfs(G3, "this is not a logical form")
        self.assertEqual((c.scorable, c.n_pred, c.matched, c.f1), (True, 1, 0, 0.0))

    def test_unscorable_examples_are_flagged_not_zeroed(self):
        for gold, pred, reason in [
            ("LAMBDA a . cat ( a )", "cat ( x _ 1 )", "gold_unsupported:lambda_abstraction"),
            ("shark", "shark", "gold_unsupported:bare_primitive"),
            ("cat ( x _ 1", "cat ( x _ 1 )", "gold_malformed"),
            ("cat ( x _ 1 )", "LAMBDA a . cat ( a )", "prediction_unsupported:lambda_abstraction"),
            ("cat ( x _ 1 )", "cat", "prediction_unsupported:bare_primitive"),
        ]:
            c = compare_lfs(gold, pred)
            self.assertEqual((c.scorable, c.unscorable_reason), (False, reason))
            self.assertIsNone(c.structurally_equivalent)

    def test_aggregate_micro_macro_and_exclusions(self):
        pairs = [
            ("cat ( x _ 1 )", "cat ( x _ 1 )"),                                              # 1 / 1 / 1
            (CHASE, "cat ( x _ 1 ) AND rat ( x _ 2 )"),                                      # 1 of 4 gold, 2 predicted
            ("cat ( x _ 1 )", "cat ( x _ 5 )"),                                              # renamed
            ("LAMBDA a . cat ( a )", "cat ( x _ 1 )"),                                       # unscorable
        ]
        rows = []
        for g, p in pairs:
            d = compare_lfs(g, p).to_dict()
            d["official_exact_match"] = exact_match(p, g)
            rows.append(d)
        a = aggregate(rows)
        self.assertEqual((a["n_examples"], a["n_scorable"], a["n_unscorable"]), (4, 3, 1))
        self.assertEqual(a["unscorable_reasons"], {"gold_unsupported:lambda_abstraction": 1})
        self.assertEqual(a["official_exact_match"], {"correct": 1, "n": 4, "accuracy": 0.25})
        self.assertEqual(a["structural_equivalence"]["equivalent"], 2)
        self.assertAlmostEqual(a["structural_equivalence"]["accuracy"], 2 / 3)
        m = a["relational_micro"]
        self.assertEqual((m["gold_atoms"], m["pred_units"], m["matched"]), (6, 4, 3))
        self.assertAlmostEqual(m["precision"], 0.75)
        self.assertAlmostEqual(m["recall"], 0.5)
        self.assertAlmostEqual(m["f1"], 0.6)
        self.assertAlmostEqual(a["relational_macro_f1"], (1 + 1 / 3 + 1) / 3)
        self.assertEqual(a["alignment"]["unresolved"], 0)
        self.assertEqual(a["recall_by_atom_class"]["noun"], {"gold": 4, "matched": 3, "recall": 0.75})
        self.assertAlmostEqual(a["diagnostic_index_sensitive_micro_f1"], 2 * (2 / 4) * (2 / 6) / (2 / 4 + 2 / 6))
        self.assertEqual(aggregate([])["official_exact_match"]["accuracy"], None)


# --------------------------------------------------------------------------- #
# Exactness of the alignment search                                             #
# --------------------------------------------------------------------------- #

class TestAlignmentExactness(unittest.TestCase):
    def assert_alignment_valid(self, g, p, al):
        vals = list(al.mapping.values())
        self.assertEqual(len(vals), len(set(vals)), "mapping must be one-to-one")
        self.assertEqual(_score(g, p, al.mapping), al.matched)
        self.assertEqual(score_mapping(g, p, al.mapping), al.matched)
        self.assertEqual(len(al.matched_gold), al.matched)
        self.assertEqual(len(set(al.matched_gold)), al.matched)
        self.assertEqual(len(set(al.matched_pred)), al.matched)
        for i, j in zip(al.matched_gold, al.matched_pred):
            self.assertEqual(_apply(g[i], al.mapping), (p[j].definite, p[j].predicate, p[j].args))

    def test_agrees_with_brute_force_on_random_forms(self):
        rng = random.Random(617)
        methods = Counter()
        for _ in range(1500):
            g = random_atoms(rng, rng.randrange(0, 9), rng.randrange(1, 6))
            p = random_atoms(rng, rng.randrange(0, 9), rng.randrange(1, 6))
            if rng.random() < 0.4:                      # a damaged, renamed copy of gold
                p = rename(g, dict(zip(range(6), rng.sample(range(10, 16), 6))))
                rng.shuffle(p)
                p = p[:rng.randrange(len(p) + 1)] + random_atoms(rng, rng.randrange(3), 4)
            al = align(g, p)
            methods[al.method] += 1
            self.assertTrue(al.proven_optimal)
            self.assertEqual(al.matched, brute_force(g, p), (g, p))
            self.assertEqual(al.upper_bound, al.matched)
            self.assert_alignment_valid(g, p, al)
        self.assertGreater(methods["no_search_needed"], 100)

    def test_agrees_with_brute_force_on_chains_with_repeated_predicates(self):
        rng = random.Random(2026)
        searched = 0
        for _ in range(500):
            g = random_chain(rng, rng.randrange(2, 6))
            p = shuffled_copy(rng, random_chain(rng, rng.randrange(2, 6)) if rng.random() < 0.5 else g)
            if rng.random() < 0.6 and p:
                p.pop(rng.randrange(len(p)))
            if rng.random() < 0.5:
                p += random_chain(rng, 2)
            al = align(g, p)
            searched += al.nodes > 0
            self.assertTrue(al.proven_optimal)
            self.assertEqual(al.matched, brute_force(g, p), (g, p))
            self.assert_alignment_valid(g, p, al)
        self.assertGreater(searched, 25, "these cases must exercise the branch-and-bound search")

    def test_budget_stop_reports_bounds_never_a_false_optimum(self):
        rng = random.Random(11)
        stopped = 0
        for _ in range(300):
            g = random_chain(rng, 5, labels="p", names=("Emma",))
            p = shuffled_copy(rng, g)
            if rng.random() < 0.5:
                p.pop(rng.randrange(len(p)))
            truth = brute_force(g, p)
            full = align(g, p)
            self.assertTrue(full.proven_optimal)
            self.assertEqual(full.matched, truth)
            cut = align(g, p, node_budget=0)
            self.assertLessEqual(cut.matched, truth)
            self.assertGreaterEqual(cut.upper_bound, truth)
            self.assert_alignment_valid(g, p, cut)
            if cut.proven_optimal:
                self.assertEqual(cut.matched, truth)
                continue
            stopped += 1
            self.assertEqual(cut.stopped_by, "node_budget")
            self.assertLess(cut.matched, cut.upper_bound)
            c = compare_lfs(lf(g), lf(p), node_budget=0)
            self.assertFalse(c.alignment_proven_optimal)
            self.assertGreater(c.f1_upper_bound, c.f1)
            self.assertIsNot(c.structurally_equivalent, True)
        self.assertGreaterEqual(stopped, 5, "the budget path must be exercised")

    def test_unresolved_equivalence_is_reported_as_unknown_not_as_false(self):
        # Renamed, reordered copies of 12-deep chains: equivalent by construction.
        rng = random.Random(5)
        unknown = 0
        for _ in range(300):
            g = random_chain(rng, 12)
            p = shuffled_copy(rng, g)
            self.assertIs(compare_lfs(lf(g), lf(p)).structurally_equivalent, True)
            c = compare_lfs(lf(g), lf(p), node_budget=0)
            if c.alignment_proven_optimal:
                self.assertIs(c.structurally_equivalent, True)
                continue
            unknown += 1
            self.assertIsNone(c.structurally_equivalent)
            self.assertEqual(c.alignment_stopped_by, "node_budget")
            self.assertLess(c.matched, c.n_gold)
            self.assertEqual(c.matched_upper_bound, c.n_gold)
            self.assertEqual(c.f1_upper_bound, 1.0)
            d = c.to_dict()
            d["official_exact_match"] = False
            a = aggregate([d])
            self.assertEqual(a["structural_equivalence"], {"equivalent": 0, "unknown": 1, "n": 1,
                                                            "accuracy": 0.0, "accuracy_upper_bound": 1.0})
            self.assertEqual(a["alignment"]["unresolved"], 1)
            self.assertGreater(a["relational_micro"]["f1_upper_bound"], a["relational_micro"]["f1"])
            self.assertGreater(a["relational_macro_f1_upper_bound"], a["relational_macro_f1"])
        self.assertGreaterEqual(unknown, 5, "the equivalence-unknown outcome must be exercised")

    def test_deep_recursion_is_solved_quickly_and_exactly(self):
        rng = random.Random(4)
        for depth in (12, 20, 30):
            g = random_chain(rng, depth, labels="pqr", names=("Emma", "Liam", "Noah"))
            al = align(g, shuffled_copy(rng, g))
            self.assertTrue(al.proven_optimal)
            self.assertEqual(al.matched, len(g))
            damaged = shuffled_copy(rng, g)[: len(g) - 5]
            al = align(g, damaged)
            self.assertTrue(al.proven_optimal)
            self.assertEqual(al.matched, len(damaged))
            self.assertLess(al.seconds, 5.0)


# --------------------------------------------------------------------------- #
# Invariance                                                                    #
# --------------------------------------------------------------------------- #

class TestInvariance(unittest.TestCase):
    def test_scores_do_not_depend_on_variable_names_or_atom_order(self):
        rng = random.Random(99)
        for _ in range(400):
            g = random_atoms(rng, rng.randrange(1, 10), rng.randrange(1, 7))
            p = random_atoms(rng, rng.randrange(1, 10), rng.randrange(1, 7))
            if rng.random() < 0.5:
                p = g[: rng.randrange(1, len(g) + 1)] + random_atoms(rng, rng.randrange(3), 5)
            base = compare_lfs(lf(g), lf(p))
            g2 = rename(g, dict(zip(range(7), rng.sample(range(20, 40), 7))))
            p2 = rename(p, dict(zip(range(7), rng.sample(range(50, 90), 7))))
            rng.shuffle(g2)
            rng.shuffle(p2)
            other = compare_lfs(lf(g2), lf(p2))
            for f in ("n_gold", "n_pred", "matched", "f1", "structurally_equivalent", "predicate_label_matched",
                      "gold_atoms_by_class"):
                self.assertEqual(getattr(base, f), getattr(other, f), (f, lf(g), lf(p)))

    def test_any_renamed_reordered_copy_is_equivalent_and_symmetric(self):
        rng = random.Random(7)
        for _ in range(300):
            g = random_atoms(rng, rng.randrange(1, 12), rng.randrange(1, 8))
            p = shuffled_copy(rng, g)
            c = compare_lfs(lf(g), lf(p))
            self.assertIs(c.structurally_equivalent, True)
            self.assertEqual(c.f1, 1.0)
            self.assertIs(compare_lfs(lf(p), lf(g)).structurally_equivalent, True)

    def test_matched_count_is_symmetric(self):
        rng = random.Random(8)
        for _ in range(300):
            g = random_atoms(rng, rng.randrange(0, 9), rng.randrange(1, 6))
            p = random_atoms(rng, rng.randrange(0, 9), rng.randrange(1, 6))
            self.assertEqual(align(g, p).matched, align(p, g).matched)


# --------------------------------------------------------------------------- #
# Regression on real archived predictions (strings copied from the archive)     #
# --------------------------------------------------------------------------- #

REAL = [
    # (source, gold, prediction, n_gold, n_pred, matched, equivalent, index_sensitive_matched)
    ("primitives_1x slog gen/12194  'What was seen ?'  (verb index off by one)",
     "see . theme ( x _ 2 , ? )", "see . theme ( x _ 3 , ? )", 1, 1, 1, True, 0),
    ("primitives_1x slog gen/13060  'What did Mia give Emma ?'  (atoms reordered)",
     "give . agent ( x _ 3 , Mia ) AND give . theme ( x _ 3 , ? ) AND give . recipient ( x _ 3 , Emma )",
     "give . agent ( x _ 3 , Mia ) AND give . recipient ( x _ 3 , Emma ) AND give . theme ( x _ 3 , ? )",
     3, 3, 3, True, 3),
    ("primitives_1x cogs gen/3960  'A girl in a house ate Emma .'  (event merged with noun, repetition, cut off)",
     "girl ( x _ 1 ) AND girl . nmod . in ( x _ 1 , x _ 4 ) AND house ( x _ 4 ) AND eat . agent ( x _ 5 , x _ 1 ) "
     "AND eat . theme ( x _ 5 , Emma )",
     "girl ( x _ 1 ) AND girl . nmod . in ( x _ 1 , x _ 4 ) AND house ( x _ 4 ) AND eat . agent ( x _ 4 , x _ 1 ) "
     "AND eat . theme ( x _ 4 , Emma ) AND eat . agent ( x _ 4 , x _ 1 ) AND girl . nmod . in ( ",
     5, 7, 3, False, 3),
    ("primitives_1x slog gen/15227  'What was given to the child in the cup ?'",
     "* child ( x _ 5 ) ; * cup ( x _ 8 ) ; give . theme ( x _ 2 , ? ) AND give . recipient ( x _ 2 , x _ 5 ) "
     "AND child . nmod . in ( x _ 5 , x _ 8 )",
     "* child ( x _ 3 ) ; * cup ( x _ 6 ) ; give . theme ( x _ 3 , ? ) AND give . recipient ( x _ 3 , x _ 6 ) "
     "AND give . agent ( x _ 3 , x _ 9 ) AND give . theme ( x _ 3 , ? ) AND child . nmod . in ( x _ 6 , x ",
     5, 7, 2, False, 0),
    ("primitives_1x cogs gen/2249  'A doll on a table was eaten .'  (verb index wrong, one atom repeated)",
     "doll ( x _ 1 ) AND doll . nmod . on ( x _ 1 , x _ 4 ) AND table ( x _ 4 ) AND eat . theme ( x _ 6 , x _ 1 )",
     "doll ( x _ 1 ) AND doll . nmod . on ( x _ 1 , x _ 4 ) AND table ( x _ 4 ) AND eat . theme ( x _ 3 , x _ 1 ) "
     "AND doll . nmod . on ( x _ 1 , x _ 4 )",
     4, 5, 4, False, 3),
    ("primitives_1x slog gen/12163  'What was eaten by the boy ?'  (event and entity merged)",
     "* boy ( x _ 5 ) ; eat . theme ( x _ 2 , ? ) AND eat . agent ( x _ 2 , x _ 5 )",
     "* boy ( x _ 3 ) ; eat . theme ( x _ 3 , ? ) AND eat . agent ( x _ 3 , x _ 3 )",
     3, 3, 1, False, 0),
    ("primitives_1x cogs gen/4511  cp_recursion, 25 gold atoms; prediction has 3-argument and off-inventory atoms",
     "* horse ( x _ 1 ) ; * judge ( x _ 18 ) ; * donut ( x _ 26 ) ; * shoe ( x _ 29 ) ; * tree ( x _ 32 ) ; "
     "like . agent ( x _ 2 , x _ 1 ) AND like . ccomp ( x _ 2 , x _ 5 ) AND like . agent ( x _ 5 , Ava ) AND "
     "like . ccomp ( x _ 5 , x _ 8 ) AND wish . agent ( x _ 8 , Charlotte ) AND wish . ccomp ( x _ 8 , x _ 12 ) AND "
     "girl ( x _ 11 ) AND say . agent ( x _ 12 , x _ 11 ) AND say . ccomp ( x _ 12 , x _ 15 ) AND "
     "respect . agent ( x _ 15 , Oliver ) AND respect . ccomp ( x _ 15 , x _ 19 ) AND believe . agent ( x _ 19 , x _ 18 ) "
     "AND believe . ccomp ( x _ 19 , x _ 24 ) AND hero ( x _ 22 ) AND give . recipient ( x _ 24 , x _ 22 ) AND "
     "give . theme ( x _ 24 , x _ 26 ) AND give . agent ( x _ 24 , x _ 35 ) AND donut . nmod . in ( x _ 26 , x _ 29 ) "
     "AND shoe . nmod . beside ( x _ 29 , x _ 32 ) AND child ( x _ 35 )",
     "* horse ( x _ 1 ) ; * shoe ( x _ 13 ) ; * tree ( x _ 16 ) ; like . agent ( x _ 2 , x _ 1 ) AND "
     "like . ccomp ( x _ 2 , x _ 5 ) AND like . agent ( x _ 5 , Ava ) AND like . ccomp ( x _ 5 , x _ 9 ) AND "
     "wish . agent ( x _ 9 , Charlotte ) AND wish . ccomp ( x _ 9 , x _ 13 ) AND girl ( x _ 12 ) AND "
     "say . agent ( x _ 13 , x _ 12 ) AND say . ccomp ( x _ 13 , x _ 16 ) AND respect . agent ( x _ 16 , Oliver ) AND "
     "respect . ccomp ( x _ 16 , x _ 18 ) AND believe . agent ( x _ 18 , Oliver ) AND believe . ccomp ( x _ 18 , x _ 19 ) "
     "AND hero ( x _ 21 ) AND give . recipient ( x _ 19 , x _ 21 ) AND give . theme ( x _ 19 , x _ 13 ) AND "
     "give . agent ( x _ 19 , x _ 21 ) AND donut ( x _ 13 , x _ 16 ) AND donut . nmod . in ( x _ 13 , x _ 16 , x _ 19 ) "
     "AND shoe . nmod . beside ( x _ 16 , x _ 19 ) AND child ( x _ 21 )",
     25, 24, 15, False, 4),
]


class TestRealDataRegression(unittest.TestCase):
    def test_archived_examples(self):
        for src, gold, pred, n_gold, n_pred, matched, equivalent, idx in REAL:
            c = compare_lfs(gold, pred)
            self.assertFalse(exact_match(pred, gold), src)
            self.assertTrue(c.scorable and c.alignment_proven_optimal, src)
            self.assertEqual((c.n_gold, c.n_pred, c.matched), (n_gold, n_pred, matched), src)
            self.assertIs(c.structurally_equivalent, equivalent, src)
            self.assertEqual(c.index_sensitive_matched, idx, src)
            self.assertAlmostEqual(c.f1, 2 * matched / (n_gold + n_pred), msg=src)

    def test_small_real_cases_agree_with_brute_force(self):
        for src, gold, pred, *_ in REAL[:6]:
            g, p = parse_lf(gold).atoms, parse_lf(pred).atoms
            self.assertEqual(align(g, p).matched, brute_force(g, p), src)

    def test_real_gold_forms_survive_renaming_and_reordering(self):
        rng = random.Random(1)
        for src, gold, *_ in REAL:
            atoms = parse_lf(gold).atoms
            for _ in range(3):
                self.assertIs(compare_lfs(gold, lf(shuffled_copy(rng, atoms))).structurally_equivalent, True, src)


RUNOFF = ROOT / "results" / "experiments" / "semantic_corpus_fim_runoff_v1"
RUNOFF_FILES = sorted(RUNOFF.glob("*/semantic_*.predictions.jsonl")) if RUNOFF.is_dir() else []


@unittest.skipUnless(RUNOFF_FILES, "archived run-off predictions are not on this machine")
class TestArchivedRunoffFiles(unittest.TestCase):
    def test_exact_match_is_reproduced_and_implies_equivalence(self):
        for path in RUNOFF_FILES:
            rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            summary = json.loads(path.with_name(path.name.replace(".predictions.jsonl", ".summary.json")).read_text())
            self.assertEqual(len(rows), summary["n"], path)
            em = 0
            for r in rows:
                official = exact_match(r["prediction"], r["gold"])
                self.assertEqual(official, bool(r["match"]), (path, r["id"]))
                em += official
                self.assertEqual(parse_lf(r["gold"]).status, "ok", (path, r["id"]))
                self.assertEqual(parse_lf(r["gold"]).warnings, [], (path, r["id"]))
                c = compare_lfs(r["gold"], r["prediction"])
                self.assertTrue(c.scorable and c.alignment_proven_optimal, (path, r["id"]))
                if official:
                    self.assertIs(c.structurally_equivalent, True, (path, r["id"]))
                    self.assertEqual(c.f1, 1.0)
            self.assertEqual(em, summary["correct"], path)


EXPERIMENTS = ROOT / "results" / "experiments"
ALL_SEMANTIC_FILES = sorted(
    list(EXPERIMENTS.glob("cogs_slog_primitive_exposure/*/evaluations/semantic_parsing/*/*.predictions.jsonl"))
    + list(EXPERIMENTS.glob("slog_only_pilot/*/evaluations/semantic_parsing/*/*.predictions.jsonl"))
    + RUNOFF_FILES) if EXPERIMENTS.is_dir() else []


@unittest.skipUnless(os.environ.get("AEH_LF_FULL_VALIDATION") == "1" and ALL_SEMANTIC_FILES,
                     "set AEH_LF_FULL_VALIDATION=1 to run the heavier check on archived predictions (about 3 minutes)")
class TestArchivedPredictionsFullValidation(unittest.TestCase):
    """Independent checks on real model output, not only on synthetic forms.

        AEH_LF_FULL_VALIDATION=1 python3 -m unittest -v \\
            tests.test_lf_relational_metrics.TestArchivedPredictionsFullValidation
    """

    PER_FILE = 400

    def test_brute_force_agreement_and_invariance_on_archived_errors(self):
        rng = random.Random(20261123)
        brute_checked = invariance_checked = 0
        for path in ALL_SEMANTIC_FILES:
            errors = []
            with path.open(encoding="utf-8") as fh:
                for line in fh:
                    r = json.loads(line)
                    if not exact_match(r["prediction"], r["gold"]):
                        errors.append(r)
            small = []
            for r in errors:
                g, p = parse_lf(r["gold"]), parse_lf(r["prediction"])
                if len(g.variables()) <= 5 and len(p.variables()) <= 5:
                    small.append((r, g, p))
            step = max(1, len(small) // self.PER_FILE)
            for r, g, p in small[::step][: self.PER_FILE]:
                al = align(g.atoms, p.atoms)
                self.assertTrue(al.proven_optimal)
                self.assertEqual(al.matched, brute_force(g.atoms, p.atoms), (path, r["id"]))
                brute_checked += 1
            step = max(1, len(errors) // self.PER_FILE)
            for r in errors[::step][: self.PER_FILE]:
                g, p = parse_lf(r["gold"]), parse_lf(r["prediction"])
                base = align(g.atoms, p.atoms)
                gv, pv = sorted(g.variables()), sorted(p.variables())
                g2 = rename(g.atoms, dict(zip(gv, rng.sample(range(100, 200), len(gv)))))
                p2 = rename(p.atoms, dict(zip(pv, rng.sample(range(300, 400), len(pv)))))
                rng.shuffle(g2)
                rng.shuffle(p2)
                other = align(g2, p2)
                self.assertTrue(base.proven_optimal and other.proven_optimal)
                self.assertEqual(base.matched, other.matched, (path, r["id"]))
                self.assertEqual(align(p.atoms, g.atoms).matched, base.matched, (path, r["id"]))
                invariance_checked += 1
        print(f"\n[full validation] files={len(ALL_SEMANTIC_FILES)} brute_force_checked={brute_checked} "
              f"invariance_checked={invariance_checked}")
        self.assertGreater(brute_checked, 1000)
        self.assertGreater(invariance_checked, 1000)


if __name__ == "__main__":
    unittest.main()
