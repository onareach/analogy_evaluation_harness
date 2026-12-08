"""Tests of evaluate.py with invented questions and a stand-in for the API client. Nothing is sent.

    .venv/bin/python -m pytest scripts/experiments/external_reference_gpt_6_1_sol/tests -q
"""
from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evaluate as ev  # noqa: E402
from aeh.datasets import Item  # noqa: E402

CFG = {"template": "bare", "shots": 1, "seed": 0}


def word(i: int, answer: int = 1, benchmark: str = "sat") -> Item:
    return Item(id=f"{benchmark}/test/{i}", benchmark=benchmark, subset=benchmark, split="test", category="c", kind="word",
                stem=(f"alpha{i}", f"beta{i}"), options=[(f"gamma{i}", f"delta{i}"), (f"eps{i}", f"zeta{i}"), (f"eta{i}", f"theta{i}")],
                answer=answer)


def story(i: int) -> Item:
    return Item(id=f"arn/test/{i}", benchmark="arn", subset="arn", split="test", category="c", kind="story",
                stem=f"A fox waited {i} days.", options=[f"A heron stood {i} hours.", f"A fox ran {i} miles."], answer=0)


def test_question_text_is_the_letter_method_prompt_with_numbers():
    text = ev.render(word(3), {**CFG, "shots": 0})
    assert text == ("Complete the analogy. alpha3 is to beta3 as\n1. gamma3 is to delta3\n2. eps3 is to zeta3\n3. eta3 is to theta3")
    with_demo = ev.render(word(3), CFG)
    assert with_demo.endswith(text) and with_demo.startswith("Complete the analogy. ") and with_demo.count("\n") == 4
    assert ev.render(story(2), {**CFG, "shots": 0}) == (
        "Story: A fox waited 2 days.\nWhich of the following is most analogous to the story above? \n"
        "1. A heron stood 2 hours.\n2. A fox ran 2 miles.")
    piqa = Item(id="piqa/validation/0", benchmark="piqa", subset="piqa", split="validation", category="piqa", kind="piqa",
                stem="open a jar", options=["twist the lid", "shake it"], answer=0)
    assert ev.render(piqa, CFG) == ("Goal: open a jar\nWhich of the following is the better way to achieve this goal? \n"
                                    "1. twist the lid\n2. shake it")


def test_nothing_of_the_gold_answer_or_the_id_reaches_the_request():
    items = [word(i, answer=i % 3) for i in range(7)]
    texts = {it.id: ev.render(it, CFG) for it in items}
    for it in items:
        it.answer = (it.answer + 1) % 3
    assert {it.id: ev.render(it, CFG) for it in items} == texts
    sent = ev.request_text([texts[it.id] for it in items])
    assert "sat/" not in sent and "answer" not in sent.lower() and sent.count("[Q") == 7


def test_batches_are_seeded_and_keep_benchmarks_apart():
    items = [word(i) for i in range(23)] + [story(i) for i in range(5)]
    texts = {it.id: ev.render(it, CFG) for it in items}
    plan = ev.batches_of(items, texts, 10, "main")
    assert [len(b) for b in plan] == [10, 10, 3, 5]
    assert all(len({it.benchmark for it in b}) == 1 for b in plan)
    assert sorted(it.id for b in plan for it in b) == sorted(it.id for it in items)
    assert [[it.id for it in b] for b in plan] == [[it.id for it in b] for b in ev.batches_of(items[::-1], texts, 10, "main")]
    assert [it.id for it in plan[0]] != [f"sat/test/{i}" for i in range(10)]            # not the file's order
    assert [[it.id for it in b] for b in plan] != [[it.id for it in b] for b in ev.batches_of(items, texts, 10, "other")]


def test_long_questions_make_smaller_batches(monkeypatch):
    items = [word(i) for i in range(6)]
    texts = {it.id: ev.render(it, CFG) for it in items}
    monkeypatch.setattr(ev, "MAX_CHARS", 2 * max(len(t) for t in texts.values()) + 1)
    assert [len(b) for b in ev.batches_of(items, texts, 10, "main")] == [2, 2, 2]


def test_read_answers_accepts_only_complete_aligned_answers():
    good = json.dumps({"answers": [{"label": "Q1", "choice": 2}, {"label": "Q2", "choice": 1}]})
    assert ev.read_answers(good, [3, 2]) == [2, 1]
    for bad in ({"answers": [{"label": "Q1", "choice": 2}]},                                         # one missing
                {"answers": [{"label": "Q2", "choice": 2}, {"label": "Q1", "choice": 1}]},           # out of order
                {"answers": [{"label": "Q1", "choice": 4}, {"label": "Q2", "choice": 1}]},           # no such option
                {"answers": [{"label": "Q1", "choice": 0}, {"label": "Q2", "choice": 1}]},
                {"answers": [{"label": "Q1", "choice": "2"}, {"label": "Q2", "choice": 1}]},
                {"judgments": []}):
        with pytest.raises((ValueError, KeyError, TypeError)):
            ev.read_answers(json.dumps(bad), [3, 2])
    with pytest.raises(ValueError):
        ev.read_answers("not json", [3, 2])


class FakeResponse:
    def __init__(self, text, status="completed"):
        self.data = {"model": "gpt-6.1-sol-test", "id": "resp_1", "status": status,
                     "usage": {"input_tokens": 400, "output_tokens": 60, "input_tokens_details": {"cached_tokens": 0},
                               "output_tokens_details": {"reasoning_tokens": 20}},
                     "output": [{"content": [{"type": "output_text", "text": text}]}]}

    def model_dump(self):
        return self.data


class FakeClient:
    """Answers from a list, one for each request, and keeps what it was sent."""

    def __init__(self, replies):
        self.replies, self.sent = list(replies), []
        self.responses = self

    def with_options(self, **_):
        return self

    def create(self, **kwargs):
        self.sent.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return FakeResponse(reply)


@pytest.fixture()
def results(tmp_path, monkeypatch):
    for name in ("ANSWERS", "USAGE", "RUNS", "PASSES"):
        monkeypatch.setattr(ev, name, tmp_path / getattr(ev, name).name)
    monkeypatch.setattr(ev, "RESULTS", tmp_path)
    monkeypatch.setattr(ev.time, "sleep", lambda s: None)
    return tmp_path


def answers(*choices):
    return json.dumps({"answers": [{"label": f"Q{i + 1}", "choice": c} for i, c in enumerate(choices)]})


def test_ask_logs_every_attempt_and_writes_answers_once(results):
    items = [word(0), word(1)]
    texts = [ev.render(it, CFG) for it in items]
    client = FakeClient([answers(2, 9), answers(2, 3)])               # the first reply names an option that does not exist
    budget = ev.api.Budget(1.0, 0.0)
    assert ev.ask(client, "sk-secret", budget, "main", items, texts, threading.Lock(), threading.Event())
    usage = ev.read_jsonl(ev.USAGE)
    assert [u["status"] for u in usage] == ["malformed", "ok"] and [u["attempt"] for u in usage] == [1, 2]
    assert budget.reserved == pytest.approx(0.0) and budget.spent == pytest.approx(sum(u["cost_counted_usd"] for u in usage))
    got = ev.answered("main")
    assert {k: v["choice"] for k, v in got.items()} == {"sat/test/0": 2, "sat/test/1": 3}
    sent = client.sent[0]
    assert sent["model"] == "gpt-6.1-sol" and sent["reasoning"] == {"effort": "low"} and sent["store"] is False
    assert sent["text"]["format"]["strict"] is True and sent["input"] == ev.request_text(texts)
    logged = (results / "api_usage.jsonl").read_text() + (results / "answers.jsonl").read_text()
    assert "alpha0" not in logged and "sk-secret" not in logged       # no question text, no credential


def test_ask_stops_at_the_cap_without_sending(results):
    items = [word(0)]
    client = FakeClient([answers(1)])
    budget = ev.api.Budget(0.001, 0.0)                                # less than one request could cost
    stop = threading.Event()
    with pytest.raises(ev.api.Stop):
        ev.ask(client, "k", budget, "main", items, [ev.render(items[0], CFG)], threading.Lock(), stop)
    assert stop.is_set() and client.sent == [] and not ev.USAGE.exists()


def test_a_request_that_fails_three_times_leaves_its_items_unanswered(results):
    items = [word(0)]
    client = FakeClient([TimeoutError("slow"), "not json", answers(7)])
    budget = ev.api.Budget(5.0, 0.0)
    assert not ev.ask(client, "k", budget, "main", items, [ev.render(items[0], CFG)], threading.Lock(), threading.Event())
    usage = ev.read_jsonl(ev.USAGE)
    assert [u["status"] for u in usage] == ["error", "malformed", "malformed"] and usage[0]["cost_assumed"] is True
    assert ev.answered("main") == {}


def test_an_account_without_credit_stops_the_run_at_the_first_attempt(results):
    class NoCredit(Exception):
        status_code = 429

    items = [word(0)]
    client = FakeClient([NoCredit("Error code: 429 - You have no credits remaining."), answers(1)])
    stop = threading.Event()
    with pytest.raises(ev.api.Stop):
        ev.ask(client, "k", ev.api.Budget(5.0, 0.0), "main", items, [ev.render(items[0], CFG)], threading.Lock(), stop)
    usage = ev.read_jsonl(ev.USAGE)
    assert stop.is_set() and len(client.sent) == 1 and len(usage) == 1 and usage[0]["cost_counted_usd"] == 0.0


def test_mcnemar_and_pooling():
    assert ev.mcnemar_exact(0, 0) == 1.0 and ev.mcnemar_exact(5, 5) == 1.0
    assert ev.mcnemar_exact(0, 6) == pytest.approx(2 / 64)
    per = {"arn": {"n": 10, "correct": 5, "accuracy": 0.5}, "analobench": {"n": 30, "correct": 27, "accuracy": 0.9}}
    got = ev.pooled(per, ("arn", "analobench"))
    assert got["correct"] == 32 and got["accuracy"] == pytest.approx(0.8) and got["macro_accuracy"] == pytest.approx(0.7)
    assert sum(ev.EXPECTED[b] for b in ev.ANALOGY) == 6167 and sum(ev.EXPECTED.values()) == 8105
