"""Automated checks for the SCAN adapter (aeh/scan.py).  Standard library only.

    AEH_ROOT=/path/with/data python -m unittest tests.test_scan -v

Needs the raw files (relbert dataset/scan/*.jsonl) and, for the metadata
tests, the two sidecars fetched by `scripts/download_data.py --only
scan_mappings,scan_original`.  Tests that need an absent sidecar are skipped,
not failed, so the suite can run on a machine that only has the questions.
Tests that need the questions are skipped when the questions are absent
(added for the public release, 2026-12-07; no assertion was changed).
"""

from __future__ import annotations

import itertools
import unittest

from aeh import scan
from aeh.datasets import (BENCHMARKS, CONTROL, TIER1, TIER2, _read_jsonl, expected_rows, load,
                          validate)
from aeh.prompts import WORD_TEMPLATES, demos_for_item, WORD_DEMO_POOL

HAVE_QUESTIONS = all((scan.QUESTIONS_DIR / f"{s}.jsonl").is_file() for s in ("test", "valid"))
HAVE_MAPPINGS = scan.MAPPINGS_FILE.is_file()
HAVE_ORIGINAL = scan.ORIGINAL_CSV.is_file()


@unittest.skipUnless(HAVE_QUESTIONS, "SCAN questions not downloaded (./05_analogy_benchmarks/download.sh)")
class LoaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = {s: scan.load_scan(s) for s in ("test", "valid")}
        cls.raw = {s: list(_read_jsonl(scan.QUESTIONS_DIR / f"{s}.jsonl")) for s in ("test", "valid")}

    def test_counts_match_manifest(self):
        for split, items in self.items.items():
            exp = expected_rows("scan", split)
            self.assertIsNotNone(exp, "scan missing from MANIFEST.json")
            self.assertEqual(len(items), exp, split)
        self.assertEqual(len(self.items["test"]), 1616)
        self.assertEqual(len(self.items["valid"]), 178)

    def test_registry_uses_this_loader(self):
        via_registry = load("scan", "valid")
        direct = self.items["valid"]
        self.assertEqual([it.to_dict() for it in via_registry], [it.to_dict() for it in direct])

    def test_registry_declares_unsupported_methods(self):
        """aeh.run drops these for SCAN only; the seven Tier 1 sets declare none."""
        self.assertEqual(tuple(BENCHMARKS["scan"]["unsupported_methods"]), scan.UNSUPPORTED_METHODS)
        self.assertEqual(scan.UNSUPPORTED_METHODS, ("letter",))
        for name in TIER1 + CONTROL:
            self.assertEqual(BENCHMARKS[name].get("unsupported_methods", ()), (), name)
        self.assertIn("scan", TIER2)
        self.assertNotIn("scan", TIER1)
        self.assertEqual(TIER1, ("sat", "u2", "u4", "google", "bats", "arn", "analobench"))

    def test_structural_validation_passes(self):
        for items in self.items.values():
            warnings = validate(items)          # raises on duplicate ids, bad answers, empty terms
            self.assertEqual(warnings, [])      # every option has two terms like the stem

    def test_identity_with_published_rows(self):
        """Same row order, same stem/candidates/answer as relbert published,
        apart from stripping surrounding whitespace.  Nothing dropped or reordered."""
        for split, items in self.items.items():
            for it, row in zip(items, self.raw[split]):
                self.assertEqual(it.id, f"scan/{split}/{int(it.id.rsplit('/', 1)[1])}")
                self.assertEqual(list(it.stem), [t.strip() for t in row["stem"]])
                self.assertEqual([list(o) for o in it.options], [[t.strip() for t in c] for c in row["choice"]])
                self.assertEqual(it.answer, row["answer"])
                self.assertEqual(it.n_options, len(row["choice"]))

    def test_only_whitespace_was_changed(self):
        changed = {(t, t.strip()) for rows in self.raw.values() for r in rows
                   for t in r["stem"] + [x for c in r["choice"] for x in c] if t != t.strip()}
        self.assertEqual(changed, {("public ", "public")})
        for items in self.items.values():
            for it in items:
                for t in list(it.stem) + [x for o in it.options for x in o]:
                    self.assertEqual(t, t.strip())
                    self.assertTrue(t)

    def test_answer_index_and_candidate_uniqueness(self):
        for items in self.items.values():
            for it in items:
                self.assertTrue(0 <= it.answer < it.n_options, it.id)
                self.assertEqual(len(set(it.options)), it.n_options, f"{it.id}: duplicate candidate")
                # the gold is never also present reversed (orientation is unambiguous)
                c, d = it.options[it.answer]
                self.assertNotIn((d, c), it.options, it.id)

    def test_candidate_counts_are_triangular(self):
        seen = set()
        for items in self.items.values():
            for it in items:
                k = scan._n_terms(it.n_options)          # raises if not k(k-1)/2
                self.assertEqual(k * (k - 1) // 2, it.n_options)
                seen.add(it.n_options)
        self.assertEqual(seen, {3, 10, 15, 21, 28, 36, 45, 55, 78, 91, 120, 136, 153})

    def test_chance_is_per_question(self):
        test = self.items["test"]
        self.assertAlmostEqual(scan.mean_chance(test), 0.02477, places=4)
        self.assertEqual(min(it.n_options for it in test), 3)
        self.assertEqual(max(it.n_options for it in test), 153)

    def test_category_is_type(self):
        for items in self.items.values():
            self.assertEqual({it.category for it in items}, {"science", "metaphor"})
            for it in items:
                self.assertEqual(it.category, it.meta["analogy_type"])

    def test_pilot_sample_is_reproducible(self):
        a = scan.pilot_sample(self.items["test"], 4, 0)
        b = scan.pilot_sample(self.items["test"], 4, 0)
        self.assertEqual(a, b)
        self.assertEqual(len(a), len(set(a)))
        by_id = {it.id: it for it in self.items["test"]}
        counts = {n: 0 for n in {it.n_options for it in self.items["test"]}}
        for i in a:
            counts[by_id[i].n_options] += 1
        self.assertEqual(counts[3], 4)                 # only four 3-candidate items exist
        self.assertTrue(all(c == 4 for n, c in counts.items() if n != 3))

    def test_prompt_rendering_matches_other_word_sets(self):
        """The frozen 'bare' template renders a SCAN item like any relbert item;
        multiword terms pass through untouched."""
        t = WORD_TEMPLATES["bare"]
        it = next(x for x in self.items["test"] if any(" " in w for w in x.stem))
        self.assertEqual(t.prompt(it.stem), f"Complete the analogy. {it.stem[0]} is to {it.stem[1]} as")
        self.assertEqual(t.option_text(it.options[0], it.stem), f"{it.options[0][0]} is to {it.options[0][1]}")

    def test_demo_pool_overlap_is_not_total(self):
        """The per-item overlap filter must leave at least one demonstration for
        most items (the frozen protocol is 1-shot)."""
        short = [it.id for it in self.items["test"] if len(demos_for_item(WORD_DEMO_POOL, it)) < 1]
        self.assertLess(len(short), 0.05 * len(self.items["test"]), short[:5])


@unittest.skipUnless(HAVE_MAPPINGS, "relbert mapping sidecar not downloaded")
class MappingMetadataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = scan.load_scan("test") + scan.load_scan("valid")
        cls.maps = {m["id"]: m for m in scan.load_mappings()}

    def test_every_question_has_a_mapping(self):
        self.assertEqual(len(self.maps), 45)
        for it in self.items:
            self.assertIn("mapping_id", it.meta, it.id)
            self.assertIn(it.meta["mapping_id"], self.maps)
        self.assertEqual({it.meta["mapping_id"] for it in self.items}, set(self.maps))

    def test_gold_is_the_aligned_target_pair(self):
        """stem = (source_i, source_j) must map to gold = (target_i, target_j)
        in the same mapping, same orientation."""
        for it in self.items:
            m = self.maps[it.meta["mapping_id"]]
            S = [t.strip() for t in m["source"]]
            T = [t.strip() for t in m["target"]]
            a, b = it.stem
            c, d = it.options[it.answer]
            ok = any(S[i] == a and S[j] == b and T[i] == c and T[j] == d
                     for i, j in itertools.permutations(range(len(S)), 2))
            self.assertTrue(ok, f"{it.id}: {it.stem} -> {it.options[it.answer]} not aligned in {m['reference']}")

    def test_candidates_are_all_pairs_of_the_mapping_terms(self):
        """Every candidate list is exactly the C(k,2) pairs of k target terms,
        each pair in one fixed orientation; all questions of a mapping share the
        same SET of candidates (the published order is shuffled per question)."""
        sets_by_mapping: dict[int, set] = {}
        orders_by_mapping: dict[int, set] = {}
        for it in self.items:
            terms = sorted({t for o in it.options for t in o})
            self.assertEqual(len(terms), it.meta["n_terms"])
            self.assertEqual(len(it.options), len(terms) * (len(terms) - 1) // 2)
            unordered = {frozenset(o) for o in it.options}
            self.assertEqual(unordered, {frozenset(p) for p in itertools.combinations(terms, 2)})
            m = self.maps[it.meta["mapping_id"]]
            self.assertTrue(set(terms) <= {t.strip() for t in m["target"]})
            sets_by_mapping.setdefault(it.meta["mapping_id"], set()).add(frozenset(it.options))
            orders_by_mapping.setdefault(it.meta["mapping_id"], set()).add(tuple(it.options))
        for mid, s in sets_by_mapping.items():
            self.assertEqual(len(s), 1, f"mapping {mid} has {len(s)} different candidate sets")
        # the order differs between questions (relbert shuffled it), so no
        # scorer may rely on list position carrying over within a mapping
        self.assertTrue(all(len(o) > 1 for mid, o in orders_by_mapping.items() if mid not in (14, 37)))

    def test_gold_position_is_not_uniform(self):
        """Documented property of the release: the answer index is always below
        k (= number of terms), never in the tail of long candidate lists.  A
        position-sensitive scorer, or one that looked only at the first 26
        candidates, would be helped by this; the likelihood scorers are
        position-blind.  If this assertion ever fails the data changed."""
        for it in self.items:
            self.assertLess(it.answer, it.meta["n_terms"], it.id)
        self.assertEqual(max(it.answer for it in self.items), 17)

    def test_question_count_per_mapping(self):
        counts: dict[int, int] = {}
        for it in self.items:
            counts[it.meta["mapping_id"]] = counts.get(it.meta["mapping_id"], 0) + 1
        for mid, n in counts.items():
            k = next(it.meta["n_terms"] for it in self.items if it.meta["mapping_id"] == mid)
            self.assertEqual(n, k * (k - 1) // 2, f"mapping {mid}")

    def test_type_matches_mapping(self):
        for it in self.items:
            self.assertEqual(it.category, self.maps[it.meta["mapping_id"]]["type"])
        types = {m["type"] for m in self.maps.values()}
        self.assertEqual(types, {"science", "metaphor"})
        self.assertEqual(sum(m["type"] == "science" for m in self.maps.values()), 11)

    @unittest.skipUnless(HAVE_ORIGINAL, "original SCAN CSV not downloaded")
    def test_original_domains_resolved(self):
        for it in self.items:
            doms = it.meta["stem_source_domains"]
            self.assertEqual(len(doms), 2, it.id)
            self.assertTrue(all(doms), f"{it.id}: unresolved stem word")
            self.assertIsInstance(it.meta["cross_source"], bool)


if __name__ == "__main__":
    unittest.main()
