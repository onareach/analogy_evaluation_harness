"""Judge batches of candidate training examples with an OpenAI model, by direct API requests.

    python3 scripts/judge_with_api.py check                  # credentials and model availability; no inference, no cost
    python3 scripts/judge_with_api.py run PASS --budget NAME --cap USD [--concurrency 8] [--limit N] [--dry-run]
    python3 scripts/judge_with_api.py usage [--budget NAME]  # what the usage log holds

The work is prepared and taken in by scripts/vet_training_corpus.py:

    vet_training_corpus.py jobs PASS --ids FILE --judge openai:MODEL:EFFORT --batch 10
    judge_with_api.py run PASS --budget NAME --cap USD
    vet_training_corpus.py collect

`run` sends each batch of the pass that has no results file as one request: the
judge prompt, unchanged, as the instructions, and the lines of the batch file as
the input. The model, the reasoning effort and the batch size are the ones the
job records; this program takes no model argument. The answer is a JSON object
held to a schema, and its judgments are written as the results file that
`collect` checks. Nothing but the prompt and the batch file is sent: the model
sees no earlier judgment.

Every attempt, successful or not, is one line of api_usage.jsonl: model asked
for and model reported, reasoning effort, examples in the request, tokens
(input, cached input, output, reasoning), latency, attempt number and cost. The
log holds no source text and no credential.

Spending. `--cap` is the most that the named budget may cost over all runs,
models and retries; what the budget has cost so far is read from the usage
log. Before an attempt is sent, the most it could cost (its input counted
generously, its whole permitted output) is set aside, and it is not sent
unless spent + set aside for requests in flight + this stays within the cap.
An attempt that fails without reporting its usage is charged in full. When the
cap stops the run, results already written are kept.

The request, retry, timeout, usage and spend-cap logic is adapted from
src/analogy_gold/review/client.py and pricing.py as they stood at the Git tag
`pre-architecture-revision` (the Phase 4 pipeline of 2026-11-18). The database
tables of that pipeline are not used: the usage log is a file.

Needs the `openai` package (`pip install -e '.[judge]'`); `check` and `run`
need a key in ANALOGY_GOLD_OPENAI_API_KEY or OPENAI_API_KEY, which is never
written anywhere.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from vet_training_corpus import DEFECTS, DISPOSITIONS, LETTERS, NOTES, PROMPT, WORK, ALLOWED, append_jsonl, now, read_jsonl

USAGE_LOG = WORK / "api_usage.jsonl"

# USD per million tokens, standard processing, as published on 2026-12-04 at
# https://developers.openai.com/api/docs/pricing and on each model's page.
# A model that is not listed here is refused. Cache writes are billed at 1.25 times the input price.
PRICES = {
    "gpt-6-luna": {"input": 0.10, "cached_input": 0.01, "output": 0.50},
    "gpt-6.1-terra": {"input": 1.00, "cached_input": 0.05, "output": 5.00},
    "gpt-6.1-sol": {"input": 2.00, "cached_input": 0.10, "output": 10.00},
}
CACHE_WRITE_FACTOR = 1.25
EFFORTS = {"gpt-6-luna": ("none", "low", "medium", "high"), "gpt-6.1-terra": ("none", "low", "medium", "high"),
           "gpt-6.1-sol": ("low", "medium", "high")}

MAX_ATTEMPTS = 3
FRAME = ("Examples to judge: {n}. They follow, one JSON object on a line. Judge each as the instructions say and "
         "return exactly one judgment for each, in the order given, with each `id` copied exactly.\n\n{lines}")
SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["judgments"],
    "properties": {"judgments": {"type": "array", "items": {
        "type": "object", "additionalProperties": False,
        "required": ["id", "disposition", "analogy", "item", "knowledge", "defects", "competing", "notes", "reason"],
        "properties": {
            "id": {"type": "string"},
            "disposition": {"type": "string", "enum": list(DISPOSITIONS)},
            "analogy": {"type": "string", "enum": sorted(ALLOWED["analogy"])},
            "item": {"type": "string", "enum": sorted(ALLOWED["item"])},
            "knowledge": {"type": "string", "enum": sorted(ALLOWED["knowledge"])},
            "defects": {"type": "array", "items": {"type": "string", "enum": sorted(DEFECTS)}},
            "competing": {"type": "array", "items": {"type": "string", "enum": list(LETTERS)}},
            "notes": {"type": "array", "items": {"type": "string", "enum": sorted(NOTES)}},
            "reason": {"type": "string"},
        }}}},
}
FORMAT_SHA = hashlib.sha256((FRAME + json.dumps(SCHEMA, sort_keys=True)).encode("utf-8")).hexdigest()


class Stop(Exception):
    """The run must not send anything more."""


# --------------------------------------------------------------------------
# Money
# --------------------------------------------------------------------------


def cost_of(model: str, usage: dict) -> tuple:
    """(cost by the usage reported, the most it can have cost) in USD.

    The second figure is the one counted against the cap: where the response does not say how many input
    tokens were written to the cache, all the uncached ones are taken to have been, at the higher price.
    """
    p = PRICES[model]
    uncached = max(0, usage["input_tokens"] - usage["cached_input_tokens"])
    written = usage.get("cache_write_tokens")
    rest = usage["cached_input_tokens"] * p["cached_input"] + usage["output_tokens"] * p["output"]
    if written is None:
        return ((uncached * p["input"] + rest) / 1e6, (uncached * p["input"] * CACHE_WRITE_FACTOR + rest) / 1e6)
    exact = ((uncached - written) * p["input"] + written * p["input"] * CACHE_WRITE_FACTOR + rest) / 1e6
    return exact, exact


def most_it_could_cost(model: str, text_bytes: int, max_output_tokens: int) -> float:
    """An upper bound for one attempt: three bytes to a token of input (English runs above four), with 500
    tokens for the schema, all of it at the cache-write price, and the whole permitted output."""
    p = PRICES[model]
    return ((math.ceil(text_bytes / 3) + 500) * p["input"] * CACHE_WRITE_FACTOR + max_output_tokens * p["output"]) / 1e6


class Budget:
    """Spent and set aside against a cap; safe to use from several threads."""

    def __init__(self, cap: float, spent: float) -> None:
        self.cap, self.spent, self.reserved = cap, spent, 0.0
        self.lock = threading.Lock()

    def reserve(self, amount: float) -> bool:
        with self.lock:
            if self.spent + self.reserved + amount > self.cap + 1e-12:
                return False
            self.reserved += amount
            return True

    def settle(self, reserved: float, cost: float) -> None:
        with self.lock:
            self.reserved -= reserved
            self.spent += cost


def spent_so_far(budget: str) -> float:
    return sum(u["cost_counted_usd"] for u in read_jsonl(USAGE_LOG) if u["budget"] == budget)


# --------------------------------------------------------------------------
# The request
# --------------------------------------------------------------------------


def api_key() -> tuple:
    for name in ("ANALOGY_GOLD_OPENAI_API_KEY", "OPENAI_API_KEY"):
        if os.environ.get(name, "").strip():
            return os.environ[name].strip(), name
    raise SystemExit("no API key: set ANALOGY_GOLD_OPENAI_API_KEY or OPENAI_API_KEY in the environment")


def scrub(text: str, key: str) -> str:
    """An error message with anything that looks like a key taken out."""
    return re.sub(r"sk-[A-Za-z0-9_\-*.]{6,}", "sk-…", text.replace(key, "…"))[:400]


def user_text(lines: list) -> str:
    return FRAME.format(n=len(lines), lines="\n".join(lines))


def max_output_tokens(n: int) -> int:
    """Room for the judgments (about 110 tokens each as JSON) and for reasoning; the request cannot bill more."""
    return 1000 + 500 * n


def read_usage(data: dict) -> dict:
    usage = data.get("usage") or {}
    details_in = usage.get("input_tokens_details") or {}
    details_out = usage.get("output_tokens_details") or {}
    written = [v for k, v in details_in.items() if ("write" in k or "creation" in k) and isinstance(v, int)]
    return {"input_tokens": int(usage.get("input_tokens") or 0),
            "cached_input_tokens": int(details_in.get("cached_tokens") or 0),
            "cache_write_tokens": sum(written) if written else None,
            "output_tokens": int(usage.get("output_tokens") or 0),
            "reasoning_tokens": int(details_out.get("reasoning_tokens") or 0)}


def output_text(data: dict) -> str:
    chunks = []
    for item in data.get("output") or []:
        for part in (item.get("content") or []) if isinstance(item, dict) else []:
            if isinstance(part, dict) and part.get("type") == "output_text" and isinstance(part.get("text"), str):
                chunks.append(part["text"])
    return "".join(chunks)


def judge_batch(client, key: str, budget: Budget, budget_name: str, job: dict, batch: dict, instructions: str,
                log_lock: threading.Lock, stop: threading.Event) -> bool:
    """One batch: up to MAX_ATTEMPTS requests, each logged; the results file is written if one succeeds."""
    judge = job["judge"]
    model, effort = judge["model"], judge["reasoning_effort"]
    lines = [line for line in (WORK / "batches" / batch["batch"]).read_text(encoding="utf-8").splitlines() if line.strip()]
    if [json.loads(line)["id"] for line in lines] != batch["ids"]:
        raise Stop(f"{batch['batch']} does not hold the examples its job lists")
    text = user_text(lines)
    limit = max_output_tokens(len(lines))
    reserve = most_it_could_cost(model, len((instructions + text).encode("utf-8")), limit)
    timeout = 45 + 12 * len(lines)
    for attempt in range(1, MAX_ATTEMPTS + 1):
        if stop.is_set():
            return False
        if not budget.reserve(reserve):
            stop.set()
            raise Stop(f"the cap would be exceeded: spent ${budget.spent:.4f}, set aside ${budget.reserved:.4f}, "
                       f"next request up to ${reserve:.4f}, cap ${budget.cap:.2f}")
        row = {"budget": budget_name, "pass": job["pass"], "job": job["job"], "batch": batch["batch"],
               "examples": len(lines), "model_requested": model, "reasoning_effort": effort,
               "max_output_tokens": limit, "attempt": attempt, "prompt_sha256": job["prompt_sha256"],
               "request_format_sha256": FORMAT_SHA, "started": now()}
        usage, retry, t0 = None, False, time.monotonic()
        try:
            response = client.with_options(timeout=timeout).responses.create(
                model=model, instructions=instructions, input=text,
                text={"format": {"type": "json_schema", "name": "judgments", "strict": True, "schema": SCHEMA}},
                reasoning={"effort": effort}, max_output_tokens=limit, store=False)
            data = response.model_dump()
            usage = read_usage(data)
            row.update({"model_returned": data.get("model"), "response_id": data.get("id"), "usage_reported": data.get("usage")})
            if data.get("status") != "completed":
                row["status"] = "incomplete"            # ran out of permitted output; asking again would do the same
                row["error"] = json.dumps(data.get("incomplete_details"))
            else:
                try:
                    rows = json.loads(output_text(data))["judgments"]
                    row["status"] = "ok"
                except (ValueError, KeyError, TypeError) as error:
                    row["status"], row["error"], retry = "unreadable", f"{type(error).__name__}", True
        except Exception as error:  # noqa: BLE001 - every failure is logged and classified below
            name = type(error).__name__
            row["status"], row["error"] = "error", f"{name}: {scrub(str(error), key)}"
            code = getattr(error, "status_code", None)
            row["http_status"] = code
            if code is not None and 400 <= code < 500 and code not in (408, 409, 429):
                row["fatal"] = True                      # a refused request (bad parameter, model, key): not billed
            else:
                retry = True
        row["latency_s"] = round(time.monotonic() - t0, 3)
        row["finished"] = now()
        if usage is not None:
            row.update(usage)
            row["cost_usd"], row["cost_counted_usd"] = (round(c, 8) for c in cost_of(model, usage))
        elif row.get("fatal") or row.get("http_status") == 429:
            row["cost_usd"] = row["cost_counted_usd"] = 0.0
        else:                                            # timed out or broke off: it may have been billed
            row["cost_usd"], row["cost_counted_usd"], row["cost_assumed"] = None, round(reserve, 8), True
        budget.settle(reserve, row["cost_counted_usd"])
        if row["status"] == "ok":
            target = WORK / "results" / batch["batch"]
            scratch = target.with_suffix(".tmp")
            scratch.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
            with log_lock:
                append_jsonl(USAGE_LOG, [row])           # the usage record first: `collect` wants both
                scratch.rename(target)
            return True
        with log_lock:
            append_jsonl(USAGE_LOG, [row])
        if row.get("fatal"):
            stop.set()
            raise Stop(f"{batch['batch']}: {row['error']}")
        if not retry or attempt == MAX_ATTEMPTS:
            return False
        time.sleep(min(2 ** attempt, 8) * (4 if row.get("http_status") == 429 else 1))
    return False


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------


def make_client(key: str):
    from openai import OpenAI
    return OpenAI(api_key=key, max_retries=0)            # retries are made, counted and logged here, not in the library


def check() -> None:
    key, name = api_key()
    listed = {m.id for m in make_client(key).models.list().data}
    print(f"credential: environment variable {name} (value not shown); {len(listed)} models listed")
    for model, p in PRICES.items():
        print(f"  {model}: {'available' if model in listed else 'NOT LISTED'}; reasoning effort {', '.join(EFFORTS[model])}; "
              f"${p['input']}/M input, ${p['cached_input']}/M cached, ${p['output']}/M output")


def run(pass_name: str, budget_name: str, cap: float, concurrency: int, limit: int | None, dry_run: bool) -> None:
    # Jobs of the pass that were made for a Cursor subagent are not this program's to run.
    jobs = [j for j in read_jsonl(WORK / "jobs.jsonl") if j["pass"] == pass_name and (j.get("judge") or {}).get("provider") == "openai"]
    if not jobs:
        raise SystemExit(f"no API jobs for pass {pass_name}")
    prompt_sha = hashlib.sha256(PROMPT.read_bytes()).hexdigest()
    for job in jobs:
        judge = job["judge"]
        if judge["model"] not in PRICES or judge["reasoning_effort"] not in EFFORTS[judge["model"]]:
            raise SystemExit(f"job {job['job']}: no price or no such reasoning effort for {judge['model']}")
        if job["prompt_sha256"] != prompt_sha:
            raise SystemExit(f"job {job['job']} was made for another version of the judge prompt")
    instructions = PROMPT.read_text(encoding="utf-8")
    todo = [(job, batch) for job in jobs for batch in job["batches"] if not (WORK / "results" / batch["batch"]).exists()]
    # A batch that has failed three times in this budget is left for a person to look at.
    failures = Counter(u["batch"] for u in read_jsonl(USAGE_LOG) if u["status"] != "ok" and u["budget"] == budget_name)
    given_up = [b["batch"] for _, b in todo if failures[b["batch"]] >= MAX_ATTEMPTS]
    todo = [(job, b) for job, b in todo if failures[b["batch"]] < MAX_ATTEMPTS]
    if given_up:
        print(f"{len(given_up)} batches have failed {MAX_ATTEMPTS} times and are not sent again: {given_up[:5]}")
    todo = todo[:limit] if limit is not None else todo
    budget = Budget(cap, spent_so_far(budget_name))
    examples = sum(len(b["ids"]) for _, b in todo)
    print(f"pass {pass_name}: {len(todo)} requests for {examples} examples; budget {budget_name}: "
          f"${budget.spent:.4f} of ${cap:.2f} spent before this run")
    if dry_run or not todo:
        bound = sum(most_it_could_cost(job["judge"]["model"], len(instructions.encode("utf-8")) + 1200 * len(b["ids"]),
                                       max_output_tokens(len(b["ids"]))) for job, b in todo)
        print(f"dry run: nothing sent; these requests could cost at most about ${bound:.2f}")
        return
    key, _ = api_key()
    client = make_client(key)
    (WORK / "results").mkdir(parents=True, exist_ok=True)
    log_lock, stop = threading.Lock(), threading.Event()
    done = failed = judged = 0
    reason = None
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        waiting, queue = {}, list(todo)
        while queue or waiting:
            while queue and len(waiting) < concurrency and not stop.is_set():
                job, batch = queue.pop(0)
                waiting[pool.submit(judge_batch, client, key, budget, budget_name, job, batch, instructions,
                                    log_lock, stop)] = batch
            if not waiting:
                break
            finished, _ = wait(waiting, return_when=FIRST_COMPLETED)
            for future in finished:
                batch = waiting.pop(future)
                try:
                    if future.result():
                        done, judged = done + 1, judged + len(batch["ids"])
                    else:
                        failed += 1
                except Stop as error:
                    failed, reason = failed + 1, reason or str(error)
            if stop.is_set():
                queue.clear()
    elapsed = time.monotonic() - started
    print(f"{done} requests answered ({judged} examples), {failed} not, in {elapsed:.1f} s with up to {concurrency} "
          f"at once: {judged / elapsed * 60:.0f} examples a minute. Budget {budget_name}: ${budget.spent:.4f} of ${cap:.2f}.")
    if reason:
        print("STOPPED:", reason)


def usage_report(budget: str | None) -> None:
    rows = [u for u in read_jsonl(USAGE_LOG) if budget is None or u["budget"] == budget]
    groups = defaultdict(list)
    for u in rows:
        groups[(u["pass"], u["model_requested"], u["reasoning_effort"])].append(u)
    print(f"{'pass':<22}{'model':<15}{'effort':<8}{'req':>5}{'fail':>5}{'examples':>9}{'input':>9}{'cached':>9}"
          f"{'output':>8}{'reason.':>8}{'p50 s':>7}{'p90 s':>7}{'cost $':>9}{'counted $':>10}")
    for (pass_name, model, effort), g in sorted(groups.items()):
        ok = [u for u in g if u["status"] == "ok"]
        lat = sorted(u["latency_s"] for u in ok) or [0.0]
        total = lambda k: sum(u.get(k) or 0 for u in g)  # noqa: E731
        print(f"{pass_name:<22}{model:<15}{effort:<8}{len(g):>5}{len(g) - len(ok):>5}{sum(u['examples'] for u in ok):>9}"
              f"{total('input_tokens'):>9}{total('cached_input_tokens'):>9}{total('output_tokens'):>8}"
              f"{total('reasoning_tokens'):>8}{statistics.median(lat):>7.1f}{lat[int(0.9 * (len(lat) - 1))]:>7.1f}"
              f"{total('cost_usd'):>9.4f}{total('cost_counted_usd'):>10.4f}")
    print(f"total: {len(rows)} requests, cost by reported usage ${sum(u.get('cost_usd') or 0 for u in rows):.4f}, "
          f"counted against the cap ${sum(u['cost_counted_usd'] for u in rows):.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check")
    p = sub.add_parser("run")
    p.add_argument("pass_name")
    p.add_argument("--budget", required=True, help="name of the budget the cap applies to, over all runs")
    p.add_argument("--cap", type=float, required=True, help="most the budget may cost in all, USD")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--limit", type=int, help="send at most this many requests")
    p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("usage")
    p.add_argument("--budget")
    args = parser.parse_args()
    if args.command == "check":
        check()
    elif args.command == "run":
        run(args.pass_name, args.budget, args.cap, args.concurrency, args.limit, args.dry_run)
    else:
        usage_report(args.budget)


if __name__ == "__main__":
    main()
