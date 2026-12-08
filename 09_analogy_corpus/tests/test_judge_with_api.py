"""The API judge (scripts/judge_with_api.py) and the judge a judgment records (scripts/vet_training_corpus.py).

No request is sent and no key is needed: the tests replace the client. They cover what must not go wrong:
the cost counted against the cap, the cap with requests in flight, what a failed request is charged, and
that a judgment names the model that made it.
"""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import judge_with_api as api  # noqa: E402
import vet_training_corpus as vet  # noqa: E402


def test_schema_asks_for_exactly_what_collect_checks():
    item = api.SCHEMA["properties"]["judgments"]["items"]
    assert set(item["required"]) == set(item["properties"]) == vet.FIELDS
    assert set(item["properties"]["disposition"]["enum"]) == set(vet.DISPOSITIONS)
    assert set(item["properties"]["defects"]["items"]["enum"]) == vet.DEFECTS
    assert set(item["properties"]["notes"]["items"]["enum"]) == vet.NOTES
    for name in ("analogy", "item", "knowledge"):
        assert set(item["properties"][name]["enum"]) == vet.ALLOWED[name]


def test_cost_by_usage_and_the_larger_cost_counted_against_the_cap():
    usage = {"input_tokens": 5000, "cached_input_tokens": 2000, "cache_write_tokens": None,
             "output_tokens": 1000, "reasoning_tokens": 400}
    cost, counted = api.cost_of("gpt-6.1-terra", usage)
    assert cost == pytest.approx((3000 * 1.0 + 2000 * 0.05 + 1000 * 5.0) / 1e6)
    assert counted == pytest.approx((3000 * 1.25 + 2000 * 0.05 + 1000 * 5.0) / 1e6)
    exact, same = api.cost_of("gpt-6.1-terra", {**usage, "cache_write_tokens": 1000})
    assert exact == same == pytest.approx((2000 * 1.0 + 1000 * 1.25 + 2000 * 0.05 + 1000 * 5.0) / 1e6)


def test_the_bound_for_a_request_is_above_any_cost_it_can_report():
    text_bytes, limit = 14000, api.max_output_tokens(10)
    worst = {"input_tokens": text_bytes // 3, "cached_input_tokens": 0, "cache_write_tokens": None,
             "output_tokens": limit, "reasoning_tokens": 0}
    assert api.most_it_could_cost("gpt-6.1-sol", text_bytes, limit) >= api.cost_of("gpt-6.1-sol", worst)[1]


def test_budget_counts_requests_in_flight():
    budget = api.Budget(cap=1.00, spent=0.50)
    assert budget.reserve(0.20) and budget.reserve(0.20)
    assert not budget.reserve(0.20)              # 0.50 spent + 0.40 in flight + 0.20 would pass the cap
    budget.settle(0.20, 0.05)                    # one came back cheaper than set aside
    assert budget.reserve(0.20)
    assert budget.spent == pytest.approx(0.55) and budget.reserved == pytest.approx(0.40)


def test_usage_is_read_with_cached_and_reasoning_tokens():
    data = {"usage": {"input_tokens": 4700, "input_tokens_details": {"cached_tokens": 2304},
                      "output_tokens": 1900, "output_tokens_details": {"reasoning_tokens": 640}}}
    assert api.read_usage(data) == {"input_tokens": 4700, "cached_input_tokens": 2304, "cache_write_tokens": None,
                                    "output_tokens": 1900, "reasoning_tokens": 640}


def test_no_key_survives_in_an_error_message():
    key = "sk" "-proj-abcDEF123456_secret"
    assert "abcDEF" not in api.scrub(f"Incorrect API key provided: {key}. Also {'sk'}-other-9999999999.", key)
    assert "9999999999" not in api.scrub(f"Incorrect API key provided: {key}. Also {'sk'}-other-9999999999.", key)


class _Response:
    def __init__(self, data):
        self._data = data

    def model_dump(self):
        return self._data


class _Client:
    """Stands in for the OpenAI client: answers every example with ACCEPT, or fails as told."""

    def __init__(self, fail=0, sent=None):
        self.fail, self.sent, self.responses = fail, sent if sent is not None else [], self

    def with_options(self, **_):
        return self

    def create(self, **request):
        self.sent.append(request)
        if self.fail:
            self.fail -= 1
            raise TimeoutError("timed out")
        ids = [json.loads(line)["id"] for line in request["input"].split("\n\n", 1)[1].splitlines()]
        rows = [{"id": i, "disposition": "ACCEPT", "analogy": "sound", "item": "adequate", "knowledge": "sufficient",
                 "defects": [], "competing": [], "notes": [], "reason": ""} for i in ids]
        return _Response({"id": "resp_1", "model": "gpt-6-luna-test", "status": "completed",
                          "output": [{"type": "message", "content": [{"type": "output_text", "text": json.dumps({"judgments": rows})}]}],
                          "usage": {"input_tokens": 3000, "input_tokens_details": {"cached_tokens": 0},
                                    "output_tokens": 300, "output_tokens_details": {"reasoning_tokens": 100}}})


@pytest.fixture
def work(tmp_path, monkeypatch):
    """A vetting folder with two candidates and one API job of one batch."""
    monkeypatch.setattr(vet, "WORK", tmp_path)
    monkeypatch.setattr(api, "WORK", tmp_path)
    monkeypatch.setattr(api, "USAGE_LOG", tmp_path / "api_usage.jsonl")
    monkeypatch.setattr(api.time, "sleep", lambda _: None)
    examples = [{"example_id": f"x-{n}", "source": "AnalogyKB", "analogy_form": "proportional", "task": "completion",
                 "input": f"a is to b as c{n} is to", "output": "d", "answer_origin": "source", "source_items": [],
                 "choices": None, "partition": "train", "partition_group": f"g{n}"} for n in (1, 2)]
    vet.write_jsonl(tmp_path / "candidates" / "v1.jsonl", examples)
    ids = tmp_path / "ids.jsonl"
    vet.write_jsonl(ids, [{"id": e["example_id"]} for e in examples])
    vet.make_jobs("trial", None, None, ids, 1e9, vet.parse_judge("openai:gpt-6-luna:low"), batch_size=10)
    return tmp_path


def test_a_judgment_records_the_model_that_made_it_and_nothing_but_the_batch_is_sent(work):
    job = vet.jobs_log()[0]
    assert job["judge"] == {"provider": "openai", "api": "responses", "model": "gpt-6-luna", "reasoning_effort": "low"}
    assert not (work / "jobs" / "job_0001.md").exists()          # no job file for an API judge
    client, budget = _Client(), api.Budget(1.0, 0.0)
    assert api.judge_batch(client, "sk" "-test-key-000000", budget, "test", job, job["batches"][0], "PROMPT",
                           threading.Lock(), threading.Event())
    request = client.sent[0]
    assert request["instructions"] == "PROMPT" and request["model"] == "gpt-6-luna" and request["store"] is False
    assert request["reasoning"] == {"effort": "low"} and request["max_output_tokens"] == api.max_output_tokens(2)
    assert request["input"].split("\n\n", 1)[1] == (work / "batches" / "job_0001_b1.jsonl").read_text().strip()
    vet.collect()
    judged = vet.read_jsonl(work / "judgments.jsonl")
    assert len(judged) == 2 and all(j["judge_config"]["model_returned"] == "gpt-6-luna-test" for j in judged)
    assert all(j["judge_config"]["reasoning_effort"] == "low" and j["judge_config"]["examples_in_request"] == 2 for j in judged)
    assert all("gpt-6-luna-test" in j["judge"] and "Fable" not in j["judge"] for j in judged)
    assert vet.judge_key(judged[0]) == "openai:gpt-6-luna-test:low:2-per-request"
    assert vet.judge_key({"judge": vet.JUDGE}) == "cursor-subagent:claude-fable-5.2"
    log = vet.read_jsonl(work / "api_usage.jsonl")
    assert len(log) == 1 and log[0]["reasoning_tokens"] == 100 and log[0]["attempt"] == 1
    assert budget.spent == pytest.approx(log[0]["cost_counted_usd"]) and budget.reserved == pytest.approx(0.0)
    assert "sk" "-test" not in (work / "api_usage.jsonl").read_text()


def test_adopt_gives_a_production_judgment_only_where_there_is_none_and_only_from_the_same_configuration(work):
    job = vet.jobs_log()[0]
    api.judge_batch(_Client(), "sk" "-test-key-000000", api.Budget(1.0, 0.0), "test", job, job["batches"][0], "PROMPT",
                    threading.Lock(), threading.Event())
    vet.collect()
    judge = vet.parse_judge("openai:gpt-6-luna:low")
    vet.adopt("trial", judge, 10)                 # the trial had two examples in its request, not ten
    assert vet.judgments("first") == {}
    vet.adopt("trial", vet.parse_judge("openai:gpt-6-luna:medium"), 2)
    assert vet.judgments("first") == {}
    vet.adopt("trial", judge, 2)
    first, trial = vet.judgments("first"), vet.judgments("trial")
    assert set(first) == set(trial) == {"x-1", "x-2"}
    assert all(first[i]["adopted_from"]["pass"] == "trial" and first[i]["disposition"] == trial[i]["disposition"]
               and first[i]["judge_config"] == trial[i]["judge_config"] for i in first)
    vet.adopt("trial", judge, 2)                  # a candidate with a production judgment is never given another
    assert len(vet.read_jsonl(work / "judgments.jsonl")) == 4
    assert vet.role("first") == "production" and vet.role("audit") == "audit"
    assert vet.role("cal_sol_low_b10") == "calibration" and vet.role("check1") == "supplementary"


def test_the_audit_sample_is_drawn_within_each_production_judge(work, monkeypatch):
    rows = [{"example_id": f"y-{n}", "source": "AnalogyKB", "analogy_form": "proportional", "task": "completion",
             "input": f"a is to b as c{n} is to", "output": "d", "answer_origin": "source", "source_items": [],
             "choices": None, "partition": "train", "partition_group": f"h{n}"} for n in range(40)]
    vet.write_jsonl(work / "candidates" / "more.jsonl", rows)
    base = {"disposition": "ACCEPT", "pass": "first", "job": 1, "prompt_sha256": "x"}
    api_judge = {"judge_config": {"provider": "openai", "model_returned": "m", "reasoning_effort": "low", "examples_in_request": 10}}
    vet.append_jsonl(work / "judgments.jsonl", [{**base, "id": f"y-{n}", **(api_judge if n < 20 else {})} for n in range(40)])
    vet.audit_sample()
    drawn = vet.read_jsonl(work / "audit_sample.jsonl")
    assert len(drawn) == 4 and sorted(r["cell"].rsplit(" | ", 1)[1] for r in drawn) == [
        "claude-fable-5.2 (Cursor subagent)"] * 2 + ["m (low effort, API)"] * 2


def test_a_request_that_fails_without_usage_is_charged_in_full_and_tried_again(work):
    job = vet.jobs_log()[0]
    client, budget = _Client(fail=1), api.Budget(1.0, 0.0)
    assert api.judge_batch(client, "sk" "-test-key-000000", budget, "test", job, job["batches"][0], "PROMPT",
                           threading.Lock(), threading.Event())
    first, second = vet.read_jsonl(work / "api_usage.jsonl")
    assert first["status"] == "error" and first["cost_assumed"] and first["cost_counted_usd"] > second["cost_counted_usd"]
    assert second["status"] == "ok" and second["attempt"] == 2
    assert budget.spent == pytest.approx(first["cost_counted_usd"] + second["cost_counted_usd"])


def test_nothing_is_sent_when_the_cap_would_be_passed(work):
    job = vet.jobs_log()[0]
    client, stop = _Client(), threading.Event()
    with pytest.raises(api.Stop):
        api.judge_batch(client, "sk" "-test-key-000000", api.Budget(0.0001, 0.0), "test", job, job["batches"][0], "PROMPT",
                        threading.Lock(), stop)
    assert client.sent == [] and stop.is_set() and not (work / "results" / "job_0001_b1.jsonl").exists()


def test_a_cursor_job_is_made_as_before(work):
    ids = work / "ids.jsonl"
    vet.make_jobs("other", None, None, ids, 1e9)
    job = vet.jobs_log()[-1]
    assert "judge" not in job and "batch_size" not in job and (work / "jobs" / f"job_{job['job']:04d}.md").exists()
