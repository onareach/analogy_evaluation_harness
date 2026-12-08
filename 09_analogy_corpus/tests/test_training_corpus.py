"""The training-corpus builder (scripts/build_training_corpus.py).

Two kinds of test, neither of which uses the database:

- the rules, on made-up material: text comparison, grouping, partitioning,
  and the benchmark-overlap rules (no question of a real benchmark is quoted);
- the release, when it has been built (data/exports/training_corpus/v1 is not
  in Git, so these are skipped on a machine without it): every promise the
  documentation makes about it is checked on the files themselves.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
import tomllib
from collections import Counter, defaultdict
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "data" / "exports" / "training_corpus" / "v1"
CONFIG = ROOT / "config" / "training_corpus_v1.toml"

_spec = importlib.util.spec_from_file_location("build_training_corpus", ROOT / "scripts" / "build_training_corpus.py")
builder = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = builder          # dataclasses look the module up by name
_spec.loader.exec_module(builder)


# ---------------------------------------------------------------------------
# Rules, on made-up material
# ---------------------------------------------------------------------------


def test_norm_and_sentences():
    assert builder.norm("  Hot   Water ") == "hot water"
    assert builder.sentences("The sun warms the sea. Water rises!  Clouds form?") == [
        "the sun warms the sea", "water rises", "clouds form"]


@pytest.mark.parametrize("words", [("athlete", "athletes"), ("make", "makes", "making"), ("walk", "walked", "walks"),
                                   ("box", "boxes")])
def test_stemmer_gives_one_stem_to_the_forms_of_a_word(words):
    assert len({builder.stem_word(w) for w in words}) == 1


def test_stemmer_leaves_short_words_alone():
    assert builder.stem_word("gas") == "gas"
    assert builder.stem_word("the") == "the"


def test_groups_join_what_shares_material():
    groups = builder.Groups()
    groups.join("a", "b")
    groups.join("c", "d")
    groups.join("b", "c")
    assert len({groups.find(x) for x in "abcd"}) == 1
    assert groups.find("e") != groups.find("a")


def test_partition_keeps_groups_whole_and_is_reproducible():
    sizes = {f"g{n:03d}": 1 + n % 7 for n in range(200)}
    first = builder.partition_groups(sizes, 0.10, 20261204, "test")
    again = builder.partition_groups(dict(reversed(list(sizes.items()))), 0.10, 20261204, "test")
    assert first == again                                   # the order of the input does not matter
    assert set(first.values()) == {"train", "validation"}
    held = sum(sizes[g] for g, part in first.items() if part == "validation")
    assert abs(held - 0.10 * sum(sizes.values())) <= 1
    assert builder.partition_groups(sizes, 0.10, 1, "test") != first       # another seed, another choice


def test_partition_never_gives_validation_more_than_its_share():
    sizes = {"huge": 95, "a": 3, "b": 2}
    assignment = builder.partition_groups(sizes, 0.10, 5, "test")
    assert assignment["huge"] == "train"


@pytest.fixture()
def benchmarks(tmp_path):
    items = [
        {"aeh_item_id": "sat:1", "benchmark": "sat", "kind": "word", "category": None,
         "stem": ["gardener", "hedge"], "options": [["baker", "anvil"], ["barber", "beard"]], "answer_no": 2},
        {"aeh_item_id": "bats:1", "benchmark": "bats", "kind": "word", "category": "I05 verb_inf - 3pSg",
         "stem": ["allow", "allows"], "options": [["make", "makes"], ["run", "ran"]], "answer_no": 1},
        {"aeh_item_id": "scan:1", "benchmark": "scan", "kind": "word", "category": "science",
         "stem": ["oxygen", "carbon dioxide"], "options": [["oxygen", "carbon dioxide"], ["a", "b"]], "answer_no": 1},
        {"aeh_item_id": "arn:1", "benchmark": "arn", "kind": "story",
         "stem": "The old king walked slowly through the silent frozen garden. He wept.",
         "options": ["A merchant lost every coin he had ever earned in one night.", "Nothing happened."], "answer_no": 1},
    ]
    path = tmp_path / "manifest.jsonl"
    path.write_text("".join(json.dumps(i) + "\n" for i in items), encoding="utf-8")
    return builder.Benchmarks(path)


def test_pair_rule_catches_a_stem_or_an_answer_in_either_direction(benchmarks):
    assert benchmarks.pair_hit(("gardener", "hedge")) == "sat:1"
    assert benchmarks.pair_hit(("Hedge", " gardener")) == "sat:1"
    assert benchmarks.pair_hit(("barber", "beard")) == "sat:1"


def test_pair_rule_permits_a_wrong_choice_and_a_single_term(benchmarks):
    assert benchmarks.pair_hit(("baker", "anvil")) is None
    assert ("baker", "anvil") in benchmarks.every_pairing          # known, so it can be counted, but permitted
    assert benchmarks.pair_hit(("gardener", "spade")) is None


def test_four_term_rule_for_a_proportional_example(benchmarks):
    assert benchmarks.terms_hit({"gardener", "beard", "hedge", "barber", "other"}) == "sat:1"
    assert benchmarks.terms_hit({"gardener", "beard", "hedge"}) is None


def test_four_term_rule_for_text_needs_stem_and_answer_in_different_passages(benchmarks):
    assert benchmarks.passages_hit(["The gardener trimmed the hedges.", "Two barbers shaped his beard."]) == "sat:1"
    assert benchmarks.passages_hit(["The gardener trimmed the hedges while two barbers shaped his beard."]) is None
    assert benchmarks.passages_hit(["The gardener trimmed the hedges.", "Nothing else."]) is None


def test_four_term_rule_for_text_leaves_out_word_forms_and_repeated_words(benchmarks):
    assert benchmarks.passages_hit(["They allow it; she allows it.", "He makes what they make."]) is None
    assert benchmarks.passages_hit(["Oxygen and carbon dioxide.", "Carbon dioxide and oxygen."]) is None
    assert benchmarks.terms_hit({"allow", "allows", "make", "makes"}) == "bats:1"      # proportional: still caught


def test_text_rule_catches_a_shared_sentence_or_a_run_of_eight_words(benchmarks):
    assert benchmarks.text_hit("Once. A merchant lost every coin he had ever earned in one night.") == "arn:1"
    assert benchmarks.text_hit("Then the old king walked slowly through the silent frozen orchard") == "arn:1"
    assert benchmarks.text_hit("The old king walked slowly home.") is None
    assert benchmarks.text_hit("He wept.") is None                      # a short sentence is not evidence


# ---------------------------------------------------------------------------
# The configuration
# ---------------------------------------------------------------------------


def test_configuration_states_the_approved_decisions():
    config = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
    assert config["story_analogy"]["excluded_domains"] == ["wordanalogy"]
    assert config["limits"] == {"max_input_tokens": 512, "max_output_tokens": 128}
    excluded = config["proparalogy"]["excluded"]
    assert len(excluded) == 7 and all(e["reason"] for e in excluded)
    assert config["targets"] == {"story_analogy": 4500, "analogykb": 3000, "ekar": 1300, "proparalogy": 700}


# ---------------------------------------------------------------------------
# The release
# ---------------------------------------------------------------------------

needs_release = pytest.mark.skipif(not (RELEASE / "manifest.json").is_file(),
                                   reason="the training corpus has not been built on this machine")


def _read(name: str) -> list[dict]:
    return [json.loads(line) for line in (RELEASE / name).open(encoding="utf-8") if line.strip()]


@pytest.fixture(scope="module")
def release():
    return {"train": _read("train.jsonl"), "validation": _read("validation.jsonl"),
            "manifest": json.loads((RELEASE / "manifest.json").read_text(encoding="utf-8"))}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@needs_release
def test_release_files_have_the_checksums_the_manifest_records(release):
    recorded = json.dumps(release["manifest"])
    for name in ("train.jsonl", "validation.jsonl"):
        assert _sha256(RELEASE / name) in recorded, name


@needs_release
def test_every_example_is_complete_and_in_the_file_of_its_partition(release):
    required = {"example_id", "partition", "source", "analogy_form", "task", "answer_kind", "answer_origin", "input",
                "output", "source_group", "partition_group", "source_items", "transformations", "input_tokens",
                "output_tokens"}
    ids = Counter()
    for name in ("train", "validation"):
        for example in release[name]:
            assert required <= set(example), example.get("example_id")
            assert example["partition"] == name
            assert example["input"].strip() and example["output"].strip()
            assert example["source_items"], example["example_id"]
            assert not any(key.startswith("_") for key in example)
            ids[example["example_id"]] += 1
    assert max(ids.values()) == 1
    share = len(release["validation"]) / sum(ids.values())
    assert 0.09 <= share <= 0.11


@needs_release
def test_no_group_and_no_source_item_is_in_both_partitions(release):
    def groups(rows):
        return {(r["source"], r["partition_group"]) for r in rows}

    def items(rows):
        return {(i.get("file"), i.get("record_no"), i.get("list_field"), i.get("item_no"), i.get("original_record_id"))
                for r in rows for i in r["source_items"] if not i["role"].startswith("distractor")}

    assert not groups(release["train"]) & groups(release["validation"])
    assert not items(release["train"]) & items(release["validation"])


@needs_release
def test_no_example_is_over_the_length_limits_and_counts_are_recorded(release):
    for rows in (release["train"], release["validation"]):
        assert max(r["input_tokens"] for r in rows) <= 512
        assert max(r["output_tokens"] for r in rows) <= 128


@needs_release
def test_recognition_answers_are_one_of_the_choices_and_positions_are_spread(release):
    positions = defaultdict(Counter)
    for rows in (release["train"], release["validation"]):
        for r in rows:
            if r["task"] != "recognition":
                continue
            choices, n = r["choices"], r["answer_no"]
            assert 1 <= n <= len(choices)
            assert len(set(choices)) == len(choices), r["example_id"]
            letter = "ABCDEFGH"[n - 1]
            assert f"\n{letter}. {choices[n - 1]}" in r["input"], r["example_id"]
            assert r["output"] in (letter, choices[n - 1]), r["example_id"]
            positions[(r["source"], len(choices))][n] += 1
    for (source, size), counts in positions.items():
        total = sum(counts.values())
        if total >= 200:        # the answer is not at a favoured position
            assert max(counts.values()) / total < 1.0 / size + 0.08, (source, size, counts)


@needs_release
def test_the_answer_is_not_given_away_by_the_input(release):
    """The input holds the question only: no explanation, no source field naming the answer."""
    for rows in (release["train"], release["validation"]):
        for r in rows:
            assert not re.search(r"(?im)^\s*(answer|explanation|correct( choice)?)\s*:", r["input"]), r["example_id"]
            if r["task"] == "recognition":
                # Nothing but the question: one line of instruction, one line of base material, the choices.
                assert len(r["input"].split("\n")) == 2 + len(r["choices"]), r["example_id"]
            if r["task"] == "completion":
                assert r["input"].rstrip().endswith(" is to"), r["example_id"]
                assert r["output"].lower() not in r["input"].lower().split(" as ")[-1], r["example_id"]


@needs_release
def test_approved_exclusions_hold_in_the_release(release):
    config = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
    banned = {(e["set"], e["record_no"]) for e in config["proparalogy"]["excluded"]}
    for rows in (release["train"], release["validation"]):
        for r in rows:
            for item in r["source_items"]:
                assert item.get("domain") != "wordanalogy", r["example_id"]
                if r["source"] == "ProPara-Logy":
                    assert (item.get("set"), item.get("record_no")) not in banned, r["example_id"]


@needs_release
def test_analogykb_examples_carry_complete_locators(release):
    seen = 0
    for rows in (release["train"], release["validation"]):
        for r in rows:
            if r["source"] != "AnalogyKB":
                continue
            seen += 1
            contributing = [i for i in r["source_items"] if i["role"] in ("base", "answer")]
            assert len(contributing) == 2, r["example_id"]
            for item in r["source_items"]:
                for key in ("file", "file_sha256", "record_no", "list_field", "item_no", "relation", "value",
                            "value_kind", "terms"):
                    assert key in item, (r["example_id"], key)
    assert seen > 2000
