"""Unit tests of streams.py (pure Python; no torch, no GPU).

    python3 -m pytest scripts/experiments/analogy_conditions_d_e/tests
"""
import json
import random
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import streams  # noqa: E402

D = streams.parse_pattern("A,A,I")
E1 = streams.parse_pattern("S,S,A,S,S,A,I")


class Rec:
    """Stand-in for a SLOG or FIM record: only `id` matters to the generators."""

    def __init__(self, rid):
        self.id = rid

    def __repr__(self):
        return f"Rec({self.id})"


def recs(prefix, n):
    return [Rec(f"{prefix}{i}") for i in range(n)]


def make_batches_replica(records, batch_size, seed, stream):
    """The body of scripts/train_streams.py::make_batches (that module imports torch, so it cannot be
    imported here), with the same per-epoch order rule as aeh.slog.epoch_order."""
    epoch = 0
    while True:
        rng = random.Random(f"{seed + (0 if stream == 'S' else 1_000_003)}-{epoch}")
        order = list(range(len(records)))
        rng.shuffle(order)
        for lo in range(0, len(order), batch_size):
            idx = order[lo:lo + batch_size]
            if len(idx) < batch_size:
                break
            yield [records[i] for i in idx]
        epoch += 1


def ids(batch):
    return [r.id for r in batch]


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def row(i, partition="train", **over):
    base = {"example_id": f"ex{i}", "input": f"question {i}", "output": f"answer {i}", "source": "src",
            "task": "choose", "answer_kind": "unique", "partition": partition}
    base.update(over)
    return base


# ---------------------------------------------------------------- pattern, budget, schedule

def test_parse_pattern():
    assert D == ("A", "A", "I")
    assert E1 == ("S", "S", "A", "S", "S", "A", "I")
    assert streams.parse_pattern(" A , I ") == ("A", "I")
    assert streams.parse_pattern("S") == ("S",)          # any stream may be absent


@pytest.mark.parametrize("bad", ["", "  ", "A,,I", "A,B", "a,a,i", "A;A;I", "AAI", "A,I,", None])
def test_parse_pattern_refuses(bad):
    with pytest.raises(ValueError):
        streams.parse_pattern(bad)


def test_budgets_of_d_and_e1():
    assert streams.budget(D, 1250) == {"S": 0, "A": 2500, "I": 1250, "total": 3750}
    assert streams.budget(E1, 1250) == {"S": 5000, "A": 2500, "I": 1250, "total": 8750}
    for bad in (0, -1, 1.5, True):
        with pytest.raises(ValueError):
            streams.budget(D, bad)


def test_schedule_follows_the_pattern():
    assert [streams.stream_for_update(D, t) for t in range(7)] == ["A", "A", "I", "A", "A", "I", "A"]
    assert [streams.stream_for_update(E1, t) for t in range(8)] == ["S", "S", "A", "S", "S", "A", "I", "S"]
    for pattern in (D, E1):
        counts = {s: 0 for s in streams.STREAMS}
        for total in range(200):
            assert streams.stream_updates_after(pattern, total) == counts
            counts[streams.stream_for_update(pattern, total)] += 1
    assert streams.stream_updates_after(E1, 8750) == {"S": 5000, "A": 2500, "I": 1250}


# ---------------------------------------------------------------- learning rate

def lr_factors_by_stream(pattern, cycles, warmup_cycles=17):
    out = {s: [] for s in streams.STREAMS}
    for total in range(len(pattern) * cycles):
        out[streams.stream_for_update(pattern, total)].append(streams.lr_factor(total, len(pattern), warmup_cycles))
    return out


def test_lr_factor_values():
    assert streams.lr_factor(0, 3, 17) == 1 / 17
    assert streams.lr_factor(2, 3, 17) == 1 / 17             # the whole first cycle
    assert streams.lr_factor(3, 3, 17) == 2 / 17
    assert streams.lr_factor(47, 3, 17) == 16 / 17
    assert streams.lr_factor(48, 3, 17) == 1.0               # cycle 16: full rate from update 49 of D
    assert streams.lr_factor(50, 3, 17) == 1.0
    assert streams.lr_factor(3749, 3, 17) == 1.0             # constant, no decay
    assert streams.lr_factor(0, 7, 17) == 1 / 17
    assert streams.lr_factor(6, 7, 17) == 1 / 17
    assert streams.lr_factor(7, 7, 17) == 2 / 17
    assert streams.lr_factor(0, 3, 0) == 1.0                 # no warm-up


def test_kth_update_of_a_stream_has_the_same_lr_in_d_and_e1():
    d, e1 = lr_factors_by_stream(D, 1250), lr_factors_by_stream(E1, 1250)
    assert d["A"][:200] == e1["A"][:200]
    assert d["A"] == e1["A"] and len(d["A"]) == 2500        # every analogy update, exactly
    assert d["I"] == e1["I"] and len(d["I"]) == 1250
    assert 1e-4 * d["A"][0] == 1e-4 * e1["A"][0]
    # and it does not depend on the total budget
    assert lr_factors_by_stream(D, 300)["A"] == d["A"][:600]


# ---------------------------------------------------------------- analogy batches

def test_same_seed_same_order_other_seed_other_order():
    data = recs("a", 101)
    g1, g2, g3 = (streams.analogy_batches(data, 2, seed) for seed in (42, 42, 43))
    a = [ids(next(g1)) for _ in range(300)]
    assert a == [ids(next(g2)) for _ in range(300)]
    assert a != [ids(next(g3)) for _ in range(300)]


def test_order_is_pinned():
    """The order rule is random.Random(f"analogy-{seed}-{epoch}") shuffling range(n); if this changes,
    earlier runs can no longer be reproduced."""
    assert streams.analogy_epoch_order(10, 0, 42) == [2, 9, 1, 6, 5, 8, 7, 4, 0, 3]
    assert streams.analogy_epoch_order(10, 1, 42) == [5, 7, 9, 3, 4, 1, 8, 6, 2, 0]
    g = streams.analogy_batches(recs("a", 10), 2, 42)
    assert [ids(next(g)) for _ in range(5)] == [["a2", "a9"], ["a1", "a6"], ["a5", "a8"], ["a7", "a4"], ["a0", "a3"]]
    assert ids(next(g)) == ["a5", "a7"]                      # next pass, new shuffle


def test_order_does_not_depend_on_other_generators_or_global_random():
    data = recs("a", 37)
    reference_gen = streams.analogy_batches(data, 2, 42)
    reference = [ids(next(reference_gen)) for _ in range(120)]
    g = streams.analogy_batches(data, 2, 42)
    other = streams.analogy_batches(recs("x", 11), 2, 42)
    slog = make_batches_replica(recs("s", 50), 2, 42, "S")
    fim = make_batches_replica(recs("i", 20), 2, 42, "I")
    noise = random.Random(7)
    got = []
    for k in range(120):
        for _ in range(noise.randrange(4)):                  # other streams advance in between
            next(other), next(slog), next(fim)
        random.seed(k)                                       # the global state changes in between
        random.random()
        random.shuffle(list(range(10)))
        got.append(ids(next(g)))
    assert got == reference


def test_generator_does_not_disturb_global_random_state():
    random.seed(123)
    before = random.getstate()
    g = streams.analogy_batches(recs("a", 9), 2, 42)
    for _ in range(50):
        next(g)
    assert random.getstate() == before


def test_epochs_reshuffle_and_drop_the_incomplete_batch():
    data = recs("a", 7)                                      # 3 batches of 2 per pass; one record left out
    g = streams.analogy_batches(data, 2, 42)
    passes = [[ids(next(g)) for _ in range(3)] for _ in range(4)]
    for p in passes:
        flat = [i for batch in p for i in batch]
        assert len(flat) == 6 and len(set(flat)) == 6         # no repeat within a pass
        assert all(len(batch) == 2 for batch in p)
    assert len({json.dumps(p) for p in passes}) > 1           # passes differ
    # same convention as make_batches: both drop the incomplete last batch
    m = make_batches_replica(data, 2, 42, "I")
    first = [ids(next(m)) for _ in range(3)]
    assert len({i for b in first for i in b}) == 6
    with pytest.raises(ValueError):
        streams.analogy_batches(recs("a", 1), 2, 42)
    with pytest.raises(ValueError):
        streams.analogy_batches([], 2, 42)


def test_generator_is_not_affected_by_later_changes_to_the_list():
    data = recs("a", 10)
    g = streams.analogy_batches(data, 2, 42)
    data.reverse()
    assert ids(next(g)) == ["a2", "a9"]


# ---------------------------------------------------------------- D and E1 get the same A and I batches

def iterators_for(pattern, data):
    return streams.make_stream_iterators(pattern, data, 2, 42, 42, make_batches_replica)


def test_d_and_e1_receive_identical_analogy_and_fim_batches():
    data = {"S": recs("s", 301), "A": recs("a", 97), "I": recs("i", 53)}
    d = streams.walk_schedule(D, 60, iterators_for(D, data), 8)
    e1 = streams.walk_schedule(E1, 60, iterators_for(E1, data), 8)
    assert set(d) == {"A", "I"} and set(e1) == {"S", "A", "I"}
    assert d["A"]["digests"] == e1["A"]["digests"] and len(d["A"]["digests"]) == 120
    assert d["I"]["digests"] == e1["I"]["digests"] and len(d["I"]["digests"]) == 60
    assert d["A"]["examples"] == 120 * 16 and d["A"]["micro_batches"] == 120 * 8
    assert e1["S"]["updates"] == 240
    # a different analogy seed changes A only
    other = streams.walk_schedule(D, 60, streams.make_stream_iterators(D, data, 2, 42, 43, make_batches_replica), 8)
    assert other["A"]["digests"] != d["A"]["digests"]
    assert other["I"]["digests"] == d["I"]["digests"]
    # S and I get the seed handling of train_v2.py: the stream letter selects the offset
    s_direct = make_batches_replica(data["S"], 2, 42, "S")
    assert e1["S"]["digests"][0] == streams.update_digest([next(s_direct) for _ in range(8)])


def test_make_stream_iterators_refuses_too_few_records():
    with pytest.raises(ValueError):
        iterators_for(D, {"A": recs("a", 10), "I": recs("i", 1)})


def test_draw_update_and_digests():
    g = streams.analogy_batches(recs("a", 10), 2, 42)
    batches = streams.draw_update(g, 3)
    assert [ids(b) for b in batches] == [["a2", "a9"], ["a1", "a6"], ["a5", "a8"]]
    assert streams.update_digest(batches) == streams.batch_digest(["a2", "a9", "a1", "a6", "a5", "a8"])
    assert streams.batch_digest(["a", "b", "c"]) == "fa1844c2988ad15a"          # stable across versions
    assert streams.batch_digest(["a", "b", "c"]) != streams.batch_digest(["a", "c", "b"])   # order matters
    assert streams.batch_digest(["ab", "c"]) != streams.batch_digest(["a", "bc"])
    assert streams.batch_digest([]) != streams.batch_digest([""])
    assert len(streams.batch_digest(["x"])) == 16


# ---------------------------------------------------------------- loader

def test_load_analogy_keeps_only_input_and_output_for_the_model(tmp_path):
    path = write_jsonl(tmp_path / "train.jsonl", [
        row(1, source="AnalogyKB", task="complete", extra_field="never used"),
        row(2, answer_kind="reference", source="E-KAR", task="explain"),
        {"example_id": 3, "input": " keep spaces ", "output": "x", "answer_kind": "unique", "partition": "train"},
    ])
    loaded = streams.load_analogy(path, "train")
    assert [r.id for r in loaded] == ["ex1", "ex2", "3"]
    first = loaded[0]
    assert (first.inputs, first.targets) == ("question 1", "answer 1")       # what InstrCollator reads
    assert (first.source, first.task, first.answer_kind) == ("AnalogyKB", "complete", "unique")
    assert set(vars(first)) == {"id", "inputs", "targets", "source", "task", "answer_kind"}
    assert loaded[2].inputs == " keep spaces " and loaded[2].source == "unknown"
    assert streams.group_key(loaded[1]) == "E-KAR/explain"
    assert list(streams.group_records(loaded)) == ["AnalogyKB/complete", "E-KAR/explain", "unknown/unknown"]


@pytest.mark.parametrize("rows, message", [
    ([row(1), row(1)], "duplicate"),
    ([row(1, input="")], "input"),
    ([row(1, input="   ")], "input"),
    ([row(1, output="")], "output"),
    ([row(1, output=None)], "output"),
    ([row(1), row(2, partition="validation")], "partition"),
    ([row(1, partition=None)], "partition"),
    ([row(1, answer_kind="multiple")], "answer_kind"),
    ([row(1, example_id="")], "example_id"),
    ([], "no records"),
])
def test_load_analogy_refuses(tmp_path, rows, message):
    path = write_jsonl(tmp_path / "f.jsonl", rows)
    with pytest.raises(ValueError, match=message):
        streams.load_analogy(path, "train")


def test_load_analogy_checks_the_expected_partition(tmp_path):
    path = write_jsonl(tmp_path / "val.jsonl", [row(1, "validation"), row(2, "validation")])
    assert len(streams.load_analogy(path, "validation")) == 2
    with pytest.raises(ValueError, match="partition"):
        streams.load_analogy(path, "train")
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"example_id": "x", \n', encoding="utf-8")
    with pytest.raises(ValueError, match="JSON"):
        streams.load_analogy(bad, "train")


# ---------------------------------------------------------------- counters, settings, refusals

def test_counters_and_epochs():
    c = streams.new_counters()
    assert all(c[k] == 0 for k in streams.COUNTER_KEYS) and c["seconds"] == 0.0
    assert streams.epochs_completed(0, 9001, 2) == {"batches_per_epoch": 4500, "epochs_completed": 0,
                                                    "epochs_exact": 0.0}
    assert streams.epochs_completed(20000, 9001, 2)["epochs_completed"] == 4     # 2,500 updates x 8
    assert streams.epochs_completed(20000, 9001, 2)["epochs_exact"] == 4.4444


def test_settings_hash_and_resume_problems():
    a = {"pattern": ["A", "A", "I"], "cycles": 1250, "seed_a": 42, "lr": 1e-4, "sha": "abc"}
    assert streams.settings_hash(a) == streams.settings_hash(dict(reversed(list(a.items()))))
    assert streams.settings_hash({"b": 1, "a": [1, 2]}) == \
        "94a786c3662bc7beeb598efa7d8cb58d7bea25d6c275ea9785a0230ff1f8c2ba"
    assert streams.resume_problems("run", dict(a), "run", a) == []
    assert len(streams.resume_problems("other", dict(a), "run", a)) == 1
    for key, value in (("pattern", ["S", "S", "A", "S", "S", "A", "I"]), ("cycles", 1251), ("seed_a", 43),
                       ("lr", 3e-4), ("sha", "abd")):
        problems = streams.resume_problems("run", {**a, key: value}, "run", a)
        assert len(problems) == 1 and key in problems[0]
    assert streams.resume_problems("run", None, "run", a)
    assert streams.resume_problems("run", {**a, "extra": 1}, "run", a)


def test_run_id_and_smoke():
    assert streams.run_id_problem("condition_d_lr1e-4_seed42", False) is None
    assert streams.run_id_problem("smoke_d", True) is None
    assert streams.run_id_problem("smoke_d", False)
    assert streams.run_id_problem("condition_d_lr1e-4_seed42", True)
    assert streams.run_id_problem("my_smoke_run", True)       # must BEGIN with smoke_


def good_report():
    return {"status": "pass", "prohibited_matches": 0,
            "corpus_files": {"train": {"sha256": "t" * 64}, "validation": {"sha256": "v" * 64}}}


def test_overlap_gate_passes_only_a_matching_clean_report():
    assert streams.overlap_gate_problems(good_report(), "t" * 64, "v" * 64) == []


@pytest.mark.parametrize("change", [
    lambda r: r.update(status="fail"),
    lambda r: r.update(status="PASS"),
    lambda r: r.pop("status"),
    lambda r: r.update(prohibited_matches=1),
    lambda r: r.update(prohibited_matches=False),
    lambda r: r.update(prohibited_matches="0"),
    lambda r: r.update(prohibited_matches=None),
    lambda r: r.pop("prohibited_matches"),
    lambda r: r["corpus_files"]["train"].update(sha256="x" * 64),
    lambda r: r["corpus_files"]["validation"].update(sha256="x" * 64),
    lambda r: r["corpus_files"].pop("validation"),
    lambda r: r.pop("corpus_files"),
    lambda r: r.update(corpus_files="train"),
])
def test_overlap_gate_refuses(change):
    report = good_report()
    change(report)
    assert streams.overlap_gate_problems(report, "t" * 64, "v" * 64)


def test_overlap_gate_refuses_other_inputs():
    assert streams.overlap_gate_problems([], "t" * 64, "v" * 64)
    assert streams.overlap_gate_problems(None, "t" * 64, "v" * 64)
    assert streams.overlap_gate_problems(good_report(), "v" * 64, "t" * 64)      # files swapped
    assert streams.overlap_gate_problems(good_report(), None, None)
    r = good_report()
    r["corpus_files"] = {"train": {}, "validation": {}}
    assert streams.overlap_gate_problems(r, None, None)                          # None never matches None


# ---------------------------------------------------------------- exact match

def test_answers_match_is_whitespace_normalized_equality():
    assert streams.answers_match("  king :  queen\n", "king : queen")
    assert not streams.answers_match("King : queen", "king : queen")
    assert not streams.answers_match("king:queen", "king : queen")
    assert not streams.answers_match("", "x")


def test_summarize_generation_scores_unique_answers_only(tmp_path):
    path = write_jsonl(tmp_path / "v.jsonl", [
        row(1, "validation", source="K", task="complete"), row(2, "validation", source="K", task="complete"),
        row(3, "validation", source="E", task="explain", answer_kind="reference"),
        row(4, "validation", source="P", task="choose"),
    ])
    records = streams.load_analogy(path, "validation")
    rows = [{"group": "K/complete", "match": True}, {"group": "K/complete", "match": False},
            {"group": "P/choose", "match": True}]
    s = streams.summarize_generation(rows, records)
    assert (s["n_unique"], s["correct"], s["n_reference_loss_only"]) == (3, 2, 1)
    assert s["exact_match"] == 2 / 3
    assert s["per_group"]["K/complete"]["exact_match"] == 0.5
    assert s["per_group"]["E/explain"] == {"source": "E", "task": "explain", "unique": 0,
                                           "reference_loss_only": 1, "correct": 0, "exact_match": None}
    with pytest.raises(ValueError):
        streams.summarize_generation(rows[:2], records)        # a unique-answer example without a prediction


def test_file_sha256(tmp_path):
    f = tmp_path / "x"
    f.write_bytes(b"abc")
    assert streams.file_sha256(f) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
