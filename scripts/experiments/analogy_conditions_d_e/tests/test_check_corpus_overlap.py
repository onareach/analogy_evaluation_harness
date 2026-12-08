"""Tests of the overlap safeguard with clean and deliberately contaminated material.

    python3 -m pytest scripts/experiments/analogy_conditions_d_e/tests/test_check_corpus_overlap.py

The benchmark manifest here is a small made-up one in the format of
results/analysis/eval_item_manifest/aeh_eval_items.jsonl. Nothing is read
from the real corpus or the real manifest.
"""
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import check_corpus_overlap as chk  # noqa: E402
import streams  # noqa: E402

STORY = ("The old fisherman mended his torn net every single evening by the harbour wall. "
         "In the morning the net held, and the catch was good.")
CHOICE = "A gardener who prunes her roses each autumn is rewarded with a full bloom when spring arrives again."

MANIFEST = [
    {"aeh_item_id": "sat/test/0", "benchmark": "sat", "kind": "word", "category": "real SAT",
     "stem": ["trophy", "athlete"], "options": [["recipe", "chef"], ["canvas", "sailor"]], "answer_no": 1},
    {"aeh_item_id": "bats/test/5", "benchmark": "bats", "kind": "word", "category": "I05 verb_inf - 3pSg",
     "stem": ["allow", "allows"], "options": [["maintain", "maintains"], ["go", "went"]], "answer_no": 1},
    {"aeh_item_id": "scan/test/9", "benchmark": "scan", "kind": "word", "category": "science",
     "stem": ["oxygen", "carbon dioxide"], "options": [["oxygen", "carbon dioxide"], ["fuel", "heat"]], "answer_no": 1},
    {"aeh_item_id": "ekar/test/3", "benchmark": "ekar", "kind": "word", "category": "3-term",
     "stem": ["wood", "table", "furniture"], "options": [["wheat", "bread", "food"], ["lily", "flower", "medicine"]], "answer_no": 1},
    {"aeh_item_id": "arn/test/1", "benchmark": "arn", "kind": "story", "category": "far/high",
     "stem": STORY, "options": [CHOICE, "Something else entirely happened to the baker on that long cold winter night."],
     "answer_no": 1},
]


def example(example_id, text_in, text_out, **more):
    return {"example_id": example_id, "input": text_in, "output": text_out, "source": "test", "task": "test",
            "answer_kind": "unique", **more}


CLEAN = [
    example("clean-1", "Complete the analogy: France is to Paris as Japan is to", "Tokyo", partition="train"),
    example("clean-2", "Which choice completes the analogy?\nhand is to glove as\nA. foot is to sock\nB. sock is to foot",
            "foot is to sock", partition="train"),
    example("clean-3", "Story: A boy planted a seed. It grew into a tree.\nWhich of these stories is most analogous to it?\n"
                       "A. A girl saved a coin. It grew into a fortune.\nB. The rain fell all day.",
            "A girl saved a coin. It grew into a fortune.", partition="train"),
]


def run(tmp_path, train, validation=None, manifest=MANIFEST, sha=True):
    paths = {}
    for name, rows in (("train", train), ("validation", validation or [example("val-1", "Complete the analogy: cat is to kitten as dog is to", "puppy")]),
                       ("manifest", manifest)):
        paths[name] = tmp_path / f"{name}.jsonl"
        paths[name].write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    out = tmp_path / "report.json"
    code = chk.run(paths["train"], paths["validation"], paths["manifest"],
                   chk.sha256_file(paths["manifest"]) if sha is True else sha, out)
    report = json.loads(out.read_text(encoding="utf-8")) if out.exists() else None
    return code, report, paths


def rules(report):
    return sorted({m["rule"].split(":")[0] for m in report["prohibited"]})


def test_clean_material_passes_and_names_its_files(tmp_path):
    code, report, paths = run(tmp_path, CLEAN)
    assert code == chk.EXIT_PASS
    assert report["status"] == "pass" and report["prohibited_matches"] == 0 and report["prohibited"] == []
    assert report["corpus_files"]["train"]["sha256"] == chk.sha256_file(paths["train"])
    assert report["corpus_files"]["validation"]["sha256"] == chk.sha256_file(paths["validation"])
    assert report["corpus_files"]["train"]["examples"] == 3
    assert report["benchmark_manifest"]["items"] == len(MANIFEST)


@pytest.mark.parametrize("text_in,text_out", [
    ("Complete the analogy: trophy is to athlete as joy is to", "optimist"),                       # the stem
    ("Complete the analogy: joy is to optimist as athlete is to", "trophy"),                       # the stem reversed, split over input and output
    ("Which choice completes the analogy?\nx is to y as\nA. recipe is to chef\nB. p is to q", "p is to q"),   # the answer as a choice
    ("Which choice completes the analogy?\nx : y : z is like\nA. wood : table : furniture\nB. p : q : r", "p : q : r"),  # three terms
    ("Explain the analogy: m is to n as chef is to recipe.", "Because."),                     # in an explanation
])
def test_a_benchmark_stem_or_answer_pairing_is_prohibited(tmp_path, text_in, text_out):
    code, report, _ = run(tmp_path, CLEAN + [example("bad", text_in, text_out)])
    assert code == chk.EXIT_PROHIBITED and report["status"] == "fail"
    assert "pair" in rules(report)
    assert {m["example_id"] for m in report["prohibited"]} == {"bad"}
    assert report["prohibited"][0]["evaluation_item"] in ("sat/test/0", "ekar/test/3")


def test_a_pairing_that_is_only_a_wrong_choice_is_permitted_and_counted(tmp_path):
    code, report, _ = run(tmp_path, CLEAN + [example("ok", "Complete the analogy: canvas is to sailor as x is to", "y")])
    assert code == chk.EXIT_PASS
    assert report["permitted_shared_knowledge_examples"]["a pairing that is only a wrong choice of a benchmark question"] == 1


def test_a_single_shared_term_is_permitted(tmp_path):
    code, report, _ = run(tmp_path, CLEAN + [example("ok", "Complete the analogy: trophy is to beast as day is to", "night")])
    assert code == chk.EXIT_PASS
    assert report["permitted_shared_knowledge_examples"]["a single term shared with a benchmark question"] >= 1


def test_the_four_terms_rearranged_among_pairings_are_prohibited(tmp_path):
    bad = example("bad", "Complete the analogy: trophy is to recipe as athlete is to", "chef")
    code, report, _ = run(tmp_path, CLEAN + [bad])
    assert code == chk.EXIT_PROHIBITED
    assert rules(report) == ["four terms (a)"]


def test_stem_in_one_line_and_answer_in_another_is_prohibited(tmp_path):
    bad = example("bad", "Story: Athletes prize a trophy in all its forms.\nWhich of these stories is most analogous to it?\n"
                         "A. Chefs follow a recipe as their highest goal.\nB. The rain fell.", "Chefs follow a recipe as their highest goal.")
    code, report, _ = run(tmp_path, CLEAN + [bad])
    assert code == chk.EXIT_PROHIBITED
    assert rules(report) == ["four terms (b)"]
    assert report["prohibited"][0]["evaluation_item"] == "sat/test/0"


def test_four_terms_in_a_single_line_are_permitted_and_counted(tmp_path):
    ok = example("ok", "Write a short story that is analogous to this one.\n"
                       "Story: The athlete loved a trophy and the chef loved a recipe.", "Two friends liked different things.")
    code, report, _ = run(tmp_path, CLEAN + [ok])
    assert code == chk.EXIT_PASS
    assert report["permitted_shared_knowledge_examples"]["the four terms of a question within a single line of text"] == 1


def test_word_form_questions_do_not_trigger_the_line_rule_but_do_trigger_the_pair_rule(tmp_path):
    text = example("ok", "Story: The rules allow visitors, and each rule allows one guest.\nWhich is most analogous?\n"
                         "A. They maintain the garden; she maintains the hedge.\nB. Nothing.", "They maintain the garden; she maintains the hedge.")
    code, report, _ = run(tmp_path, CLEAN + [text])
    assert code == chk.EXIT_PASS
    pair = example("bad", "Complete the analogy: allow is to allows as run is to", "runs")
    code, report, _ = run(tmp_path, CLEAN + [pair])
    assert code == chk.EXIT_PROHIBITED and rules(report) == ["pair"]


def test_a_question_whose_stem_and_answer_are_the_same_words_does_not_trigger_the_line_rule(tmp_path):
    text = example("ok", "Process 1: The lungs take in oxygen and give off carbon dioxide.\n"
                         "Process 2: A fire uses oxygen and gives off carbon dioxide.\nWhich relations correspond?", "(lungs, take in, oxygen)")
    code, report, _ = run(tmp_path, CLEAN + [text])
    assert code == chk.EXIT_PASS
    pair = example("bad", "Complete the analogy: oxygen is to carbon dioxide as fuel is to", "ash")
    code, report, _ = run(tmp_path, CLEAN + [pair])
    assert code == chk.EXIT_PROHIBITED


@pytest.mark.parametrize("story", [
    "Once upon a time. " + STORY.split(". ")[0] + ". And so it went.",                 # a whole sentence of the benchmark story
    "It is said that a gardener who prunes her roses each autumn is rewarded, or so they say.",  # a run of eight words from a choice
])
def test_text_shared_with_a_benchmark_story_is_prohibited(tmp_path, story):
    bad = example("bad", f"Write a short story that is analogous to this one.\nStory: {story}", "Another story.")
    code, report, _ = run(tmp_path, CLEAN + [bad])
    assert code == chk.EXIT_PROHIBITED
    assert rules(report) == ["text"]
    assert report["prohibited"][0]["evaluation_item"] == "arn/test/1"


def test_a_declared_wordanalogy_source_is_prohibited_and_its_source_is_reported(tmp_path):
    bad = example("bad", "Write a short story that is analogous to this one.\nStory: A cat sat.", "A dog sat.",
                  source_items=[{"role": "pair", "dataset": "StoryAnalogy", "file": "StoryAnalogy.csv", "record_no": 3507,
                                 "domain": "wordanalogy"}])
    code, report, _ = run(tmp_path, CLEAN + [bad])
    assert code == chk.EXIT_PROHIBITED and rules(report) == ["provenance"]
    assert report["prohibited"][0]["source_items"][0]["record_no"] == 3507


def test_contamination_in_the_validation_file_is_found_too(tmp_path):
    bad = example("bad-val", "Complete the analogy: trophy is to athlete as a is to", "b")
    code, report, _ = run(tmp_path, CLEAN, validation=[bad])
    assert code == chk.EXIT_PROHIBITED and report["prohibited"][0]["file"] == "validation"


def test_wrong_manifest_missing_file_and_duplicate_ids_are_refused(tmp_path):
    code, report, _ = run(tmp_path, CLEAN, sha="0" * 64)
    assert code == chk.EXIT_INPUT and report is None
    code, report, _ = run(tmp_path, CLEAN + [CLEAN[0]])
    assert code == chk.EXIT_INPUT
    assert chk.run(tmp_path / "missing.jsonl", tmp_path / "validation.jsonl", tmp_path / "manifest.jsonl", None,
                   tmp_path / "r.json") == chk.EXIT_INPUT


def test_the_trainer_gate_accepts_only_a_passing_report_for_exactly_its_files(tmp_path):
    code, report, paths = run(tmp_path, CLEAN)
    train_sha, val_sha = chk.sha256_file(paths["train"]), chk.sha256_file(paths["validation"])
    assert streams.overlap_gate_problems(report, train_sha, val_sha) == []
    # the same report, but the trainer was given another training file
    assert streams.overlap_gate_problems(report, "f" * 64, val_sha)
    # a failing report
    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    code, bad_report, bad_paths = run(bad_dir, CLEAN + [example("bad", "Complete the analogy: trophy is to athlete as a is to", "b")])
    assert code == chk.EXIT_PROHIBITED
    problems = streams.overlap_gate_problems(bad_report, chk.sha256_file(bad_paths["train"]), chk.sha256_file(bad_paths["validation"]))
    assert any("status" in p for p in problems) and any("prohibited_matches" in p for p in problems)
