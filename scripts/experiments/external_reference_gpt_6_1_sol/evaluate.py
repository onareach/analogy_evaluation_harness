#!/usr/bin/env python3
"""Ask an OpenAI model the AEH benchmark questions, as an external reference model.

    python evaluate.py check                                   # item sets, gold isolation, lengths; nothing is sent
    python evaluate.py run PASS --cap USD [--batch 10] [--sample N] [--concurrency 8] [--dry-run]
    python evaluate.py compare PASS_A PASS_B                   # the same items asked two ways (batching effect)
    python evaluate.py report PASS [--docs FOLDER]             # accuracy, usage, item-level predictions

Run with the interpreter of the repository's .venv (it has pyarrow, which COPA's file needs).

What is asked. The 8,105 questions of `aeh.run --benchmarks tier1 scan control --split test`: SAT, U2, U4,
Google, BATS, SCAN, ARN, AnaloBench (6,167 analogy questions) and PIQA and COPA (1,938). They are loaded by
aeh.datasets, so ids, options, their order and the gold answers are the harness's own.

How it is asked. Each question is the harness's letter-method prompt (aeh/scoring.py, `_letter_scores`): the
frozen template of config.yaml with the first demonstration draw, then the options listed one on a line. Two
things differ: the options are numbered 1, 2, 3 ... instead of lettered (SCAN has up to 153), in the
benchmark's own order with no rotation, and the closing "Answer:" is left out because the answer is returned
as JSON. Several questions go in one request under neutral labels (Q1, Q2 ...); the model never sees an item
id, a benchmark name, a gold answer or anyone's earlier answer. Within a benchmark the questions are put in
a seeded random order before they are batched, so that neighbours in the file (which often share a relation)
do not travel together.

The model chooses by generating an answer. FLAN-T5 is scored by the likelihood of each option. The two are
different procedures and the figures are not a controlled comparison: see the README of this experiment.

API requests, retries, usage accounting and the spending cap are those of analogy_gold's
scripts/judge_with_api.py, imported from it (prices, cost of a response, the most a request could cost, the
budget with amounts set aside for requests in flight, reading of the credential). The request loop here
follows its `judge_batch` and `run`. Nothing is read from or written to analogy_gold: every file of this
evaluation is under results/experiments/external_reference_gpt_6_1_sol/ in AEH.

Files written there:
    answers.jsonl     one line for each answer taken: pass, item id, option chosen (1-based), request
    api_usage.jsonl   one line for each attempt: tokens, latency, status, cost; no question text, no credential
    runs.jsonl        one line for each invocation of `run`
    passes.json       what each pass asks (model, effort, item set), fixed at its first run
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import statistics
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[2]
if "AEH_ROOT" not in os.environ and (CODE / "data" / "raw").is_dir():
    os.environ["AEH_ROOT"] = str(CODE)             # on the Mac the raw benchmark files are inside the repository
sys.path.insert(0, str(CODE))
GOLD_SCRIPTS = CODE / "09_analogy_corpus" / "scripts"
sys.path.insert(0, str(GOLD_SCRIPTS))

import yaml  # noqa: E402

from aeh import RAW_DIR  # noqa: E402
from aeh.datasets import ANALOGY_KINDS, BENCHMARKS, Item, load, validate  # noqa: E402
from aeh.prompts import STORY_DEMO_POOL, WORD_DEMO_POOL, demos_for_item, draw_demos, get_template  # noqa: E402

import judge_with_api as api  # noqa: E402  (analogy_gold/scripts: the vetting API client; only its functions are used)

EXPERIMENT_ID = "external_reference_gpt_6_1_sol"
RESULTS = CODE / "results" / "experiments" / EXPERIMENT_ID
ANSWERS, USAGE, RUNS, PASSES = (RESULTS / n for n in ("answers.jsonl", "api_usage.jsonl", "runs.jsonl", "passes.json"))
BUDGET_NAME = "sol_benchmark_evaluation"

MODEL = "gpt-6.1-sol"
EFFORT = "low"
ANALOGY = ("sat", "u2", "u4", "google", "bats", "scan", "arn", "analobench")
CONTROLS = ("piqa", "copa")
EXPECTED = {"sat": 337, "u2": 228, "u4": 432, "google": 500, "bats": 1799, "scan": 1616, "arn": 975,
            "analobench": 280, "piqa": 1838, "copa": 100}
GROUPS = {
    "analogy, 8 benchmarks": ANALOGY,
    "tier 1 (SAT, U2, U4, Google, BATS, ARN, AnaloBench)": ("sat", "u2", "u4", "google", "bats", "arn", "analobench"),
    "word-pair (SAT, U2, U4, Google, BATS, SCAN)": ("sat", "u2", "u4", "google", "bats", "scan"),
    "narrative (ARN, AnaloBench)": ("arn", "analobench"),
    "PIQA and COPA": CONTROLS,
}
SEED = "external-reference-1"
PROMPT_VERSION = "1"
MAX_CHARS = 60000                       # of question text in one request; a batch is closed before it passes this

INSTRUCTIONS = (
    "Each question below is a multiple-choice question whose options are numbered from 1. "
    "Answer every question, each one on its own and without regard to the other questions. "
    "For each question choose the one option that answers it best. "
    "Return one answer for each question, in the order given: the label of the question copied exactly, "
    "and the number of the option you choose.")
FRAME = "Questions: {n}. Each begins with its label in square brackets on a line of its own.\n\n{blocks}"
SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["answers"],
    "properties": {"answers": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["label", "choice"],
        "properties": {"label": {"type": "string"}, "choice": {"type": "integer"}}}}},
}
FORMAT_SHA = hashlib.sha256((INSTRUCTIONS + FRAME + json.dumps(SCHEMA, sort_keys=True)).encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path: Path) -> list:
    return api.read_jsonl(path)


def eval_config() -> dict:
    return yaml.safe_load((CODE / "config.yaml").read_text(encoding="utf-8"))["eval"]


# --------------------------------------------------------------------------
# The questions
# --------------------------------------------------------------------------


def load_items() -> list:
    """The items of `aeh.run --benchmarks tier1 scan control --split test`, in the harness's order."""
    items = []
    for name in ANALOGY + CONTROLS:
        split = "test" if "test" in BENCHMARKS[name]["splits"] else BENCHMARKS[name]["splits"][0]
        got = load(name, split)
        validate(got)
        items += got
    return items


def demonstrations(item: Item, cfg: dict) -> list:
    """The first demonstration draw of the frozen protocol, as aeh.run makes it (none for PIQA and COPA)."""
    shots = cfg["shots"] if item.kind in ANALOGY_KINDS else 0
    if not shots:
        return []
    pool = demos_for_item(WORD_DEMO_POOL if item.kind == "word" else STORY_DEMO_POOL, item)
    return draw_demos(pool, min(shots, len(pool)), item.id, cfg["seed"], 0)


def question_text(stem, options: list, kind: str, demos: list, template_spec: str) -> str:
    """The text of one question. It is given the stem, the options and the demonstrations, and nothing else:
    not the item, so neither its id nor its gold answer can reach the text."""
    template = get_template(kind, template_spec)
    listing = "\n".join(f"{j + 1}. {template.option_text(o, stem)}" for j, o in enumerate(options))
    return f"{template.prompt(stem, demos)}\n{listing}"


def render(item: Item, cfg: dict) -> str:
    return question_text(item.stem, item.options, item.kind, demonstrations(item, cfg), cfg["template"])


def request_text(texts: list) -> str:
    return FRAME.format(n=len(texts), blocks="\n\n".join(f"[Q{i + 1}]\n{t}" for i, t in enumerate(texts)))


def batches_of(items: list, texts: dict, batch: int, pass_name: str) -> list:
    """Requests for these items: within a benchmark, in a seeded random order, `batch` to a request, fewer
    where the text would pass MAX_CHARS."""
    out = []
    by = defaultdict(list)
    for it in items:
        by[it.benchmark].append(it)
    for name in ANALOGY + CONTROLS:
        group = sorted(by.get(name, []), key=lambda it: it.id)
        random.Random(f"{SEED}|{pass_name}|{name}").shuffle(group)
        current, size = [], 0
        for it in group:
            n = len(texts[it.id])
            if current and (len(current) == batch or size + n > MAX_CHARS):
                out.append(current)
                current, size = [], 0
            current.append(it)
            size += n
        if current:
            out.append(current)
    return out


def pilot_sample(items: list, k: int) -> list:
    """k items of each benchmark, by a fixed seed."""
    by = defaultdict(list)
    for it in items:
        by[it.benchmark].append(it)
    chosen = set()
    for name, group in by.items():
        group = sorted(group, key=lambda it: it.id)
        chosen |= {it.id for it in random.Random(f"{SEED}|pilot|{name}").sample(group, min(k, len(group)))}
    return [it for it in items if it.id in chosen]


def read_answers(text: str, option_counts: list) -> list:
    """The option chosen for each question of a request, 1-based, or ValueError saying what is wrong."""
    rows = json.loads(text)["answers"]
    if [r["label"] for r in rows] != [f"Q{i + 1}" for i in range(len(option_counts))]:
        raise ValueError(f"labels {[r['label'] for r in rows][:12]} for {len(option_counts)} questions")
    for r, n in zip(rows, option_counts):
        if isinstance(r["choice"], bool) or not isinstance(r["choice"], int) or not 1 <= r["choice"] <= n:
            raise ValueError(f"{r['label']}: choice {r['choice']!r} outside 1..{n}")
    return [r["choice"] for r in rows]


# --------------------------------------------------------------------------
# check: nothing is sent
# --------------------------------------------------------------------------


def raw_files() -> dict:
    """The raw files the ten benchmarks are read from: path under data/raw -> (source, name in MANIFEST.json)."""
    out = {}
    for name in ANALOGY + CONTROLS:
        source, files = BENCHMARKS[name]["manifest"]
        split = "test" if "test" in files else next(iter(files))
        out[f"{source}/{files[split]}"] = (source, files[split])
    out["piqa/dev-labels.lst"] = ("piqa", "dev-labels.lst")
    return out


def check(pretrained: list, manifest: Path, manifest_sha: str) -> dict:
    cfg = eval_config()
    problems, report = [], {"checked_utc": api.now()}
    recorded = json.loads((RAW_DIR / "MANIFEST.json").read_text(encoding="utf-8"))["sources"]
    files = {}
    for rel, (source, name) in raw_files().items():
        got, want = sha256_file(RAW_DIR / rel), recorded[source]["files"][name]["sha256"]
        files[rel] = got
        if got != want:
            problems.append(f"raw file {rel} has sha256 {got[:12]}, MANIFEST.json records {want[:12]}")
    report["raw_files_sha256"] = files
    report["dev_slices_sha256"] = sha256_file(CODE / "data" / "dev_slices.json")
    print(f"raw files: {len(files)} have the checksums of data/raw/MANIFEST.json" if not problems else problems)

    items = load_items()
    counts = dict(Counter(it.benchmark for it in items))
    report["items"] = counts
    if counts != EXPECTED or len({it.id for it in items}) != len(items):
        problems.append(f"item counts {counts} differ from {EXPECTED}, or ids repeat")
    print(f"items: {len(items)} ({sum(counts[b] for b in ANALOGY)} analogy, {sum(counts[b] for b in CONTROLS)} PIQA and COPA)")

    # The pretrained FLAN-T5-large run: the same ids, numbers of options, gold answers and first demonstrations.
    earlier = {}
    for path in pretrained:
        for row in read_jsonl(path):
            if row["benchmark"] in EXPECTED:
                earlier[row["id"]] = row
    differ = [it.id for it in items if it.id not in earlier or earlier[it.id]["n_options"] != it.n_options
              or earlier[it.id]["answer"] != it.answer]
    listed = lambda d: [list(x) if isinstance(x, tuple) else x for x in d]  # noqa: E731
    demo_differ = [it.id for it in items if it.id in earlier
                   and [listed(d) for d in demonstrations(it, cfg)] != earlier[it.id]["demos"]]
    report["pretrained_run"] = {"files": {str(p.relative_to(CODE)): sha256_file(p) for p in pretrained},
                                "rows": len(earlier), "items_differing": len(differ),
                                "items_with_other_demonstrations": len(demo_differ)}
    if len(earlier) != len(items) or differ or demo_differ:
        problems.append(f"pretrained run: {len(earlier)} rows; {len(differ)} items differ (first {differ[:3]}); "
                        f"{len(demo_differ)} with other demonstrations (first {demo_differ[:3]})")
    print(f"pretrained FLAN-T5-large run: {len(earlier)} rows; ids, option counts and gold answers differ in "
          f"{len(differ)}; first demonstration differs in {len(demo_differ)}")

    # The manifest of evaluation items (analogy items only): stem, options and answer.
    got_sha = sha256_file(manifest)
    listed_items = {r["aeh_item_id"]: r for r in read_jsonl(manifest) if r["in_principal_evaluation"]}
    wrong = []
    for it in items:
        if it.benchmark in ANALOGY:
            d, m = it.to_dict(), listed_items.get(it.id)
            if m is None or m["stem"] != d["stem"] or m["options"] != d["options"] or m["answer_no"] != it.answer + 1:
                wrong.append(it.id)
    report["eval_item_manifest"] = {"sha256": got_sha, "principal_items": len(listed_items), "items_differing": len(wrong)}
    if got_sha != manifest_sha or len(listed_items) != sum(EXPECTED[b] for b in ANALOGY) or wrong:
        problems.append(f"evaluation-item manifest: sha256 {got_sha[:12]}, {len(listed_items)} principal items, "
                        f"{len(wrong)} differ (first {wrong[:3]})")
    print(f"evaluation-item manifest {got_sha[:12]}: {len(listed_items)} principal items; stem, options or answer "
          f"differ in {len(wrong)}")

    # Gold isolation: the text sent is the same whatever the gold answers are.
    texts = {it.id: render(it, cfg) for it in items}
    moved = []
    for it in items:
        other = copy.copy(it)
        other.answer = (it.answer + 1) % it.n_options
        if render(other, cfg) != texts[it.id]:
            moved.append(it.id)
    plan = batches_of(items, texts, 10, "main")
    sent = [request_text([texts[it.id] for it in b]) for b in plan]
    leaks = sum(1 for it in items if it.id in texts[it.id])
    named = sum(1 for s in sent if any(b in s.lower() for b in ("relbert", "analobench", "piqa/", "copa/", "/test/", "/validation/")))
    report["gold_isolation"] = {"texts_changing_with_the_gold_answer": len(moved), "texts_holding_an_item_id": leaks,
                                "requests_naming_a_source_path": named}
    if moved or leaks or named:
        problems.append(f"gold isolation: {len(moved)} texts change with the answer, {leaks} hold an id, {named} name a source")
    print(f"gold isolation: {len(moved)} question texts change when the gold answer is changed; "
          f"{leaks} hold an item id; {named} requests name a source file or split")
    report["prompt"] = {"version": PROMPT_VERSION, "format_sha256": FORMAT_SHA, "template": cfg["template"],
                        "shots": cfg["shots"], "seed": cfg["seed"],
                        "question_texts_sha256": hashlib.sha256("\n".join(
                            f"{it.id}\t{hashlib.sha256(texts[it.id].encode()).hexdigest()}" for it in items).encode()).hexdigest()}

    # Lengths, and the most the whole evaluation could cost at ten to a request.
    print(f"\n{'benchmark':<12}{'items':>6}{'options':>9}{'chars: mean':>12}{'max':>7}{'requests':>9}")
    lengths = {}
    for name in ANALOGY + CONTROLS:
        group = [it for it in items if it.benchmark == name]
        chars = [len(texts[it.id]) for it in group]
        opts = sorted(it.n_options for it in group)
        reqs = sum(1 for b in plan if b[0].benchmark == name)
        lengths[name] = {"items": len(group), "chars_mean": round(statistics.mean(chars)), "chars_max": max(chars), "requests": reqs}
        print(f"{name:<12}{len(group):>6}{f'{opts[0]}-{opts[-1]}':>9}{statistics.mean(chars):>12.0f}{max(chars):>7}{reqs:>9}")
    bound = sum(api.most_it_could_cost(MODEL, len((INSTRUCTIONS + s).encode("utf-8")), api.max_output_tokens(len(b)))
                for s, b in zip(sent, plan))
    chars = sum(len(s) + len(INSTRUCTIONS) for s in sent)
    report["lengths"] = lengths
    report["main_pass_at_ten"] = {"requests": len(plan), "characters": chars, "input_tokens_at_4_chars": round(chars / 4),
                                  "most_it_could_cost_usd": round(bound, 2)}
    print(f"\nmain pass at ten to a request: {len(plan)} requests, {chars:,} characters (about {chars / 4:,.0f} input tokens); "
          f"upper bound of cost if every request used its whole permitted output: ${bound:.2f}")
    report["problems"] = problems
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "check.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print("\nCHECK PASSED" if not problems else "\nCHECK FAILED:\n  " + "\n  ".join(problems))
    return report


# --------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------


def spent_so_far() -> float:
    return sum(u["cost_counted_usd"] for u in read_jsonl(USAGE) if u["budget"] == BUDGET_NAME)


def ask(client, key: str, budget, pass_name: str, items: list, texts: list, log_lock: threading.Lock,
        stop: threading.Event) -> bool:
    """One request: up to api.MAX_ATTEMPTS attempts, each logged; the answers are written if one succeeds."""
    text = request_text(texts)
    limit = api.max_output_tokens(len(items))
    reserve = api.most_it_could_cost(MODEL, len((INSTRUCTIONS + text).encode("utf-8")), limit)
    request_sha = hashlib.sha256((MODEL + EFFORT + INSTRUCTIONS + text).encode("utf-8")).hexdigest()
    timeout = 45 + 12 * len(items)
    for attempt in range(1, api.MAX_ATTEMPTS + 1):
        if stop.is_set():
            return False
        if not budget.reserve(reserve):
            stop.set()
            raise api.Stop(f"the cap would be exceeded: spent ${budget.spent:.4f}, set aside ${budget.reserved:.4f}, "
                           f"next request up to ${reserve:.4f}, cap ${budget.cap:.2f}")
        row = {"budget": BUDGET_NAME, "pass": pass_name, "request_sha256": request_sha, "benchmark": items[0].benchmark,
               "questions": len(items), "model_requested": MODEL, "reasoning_effort": EFFORT, "max_output_tokens": limit,
               "attempt": attempt, "format_sha256": FORMAT_SHA, "started": api.now()}
        usage, retry, choices, t0 = None, False, None, time.monotonic()
        try:
            response = client.with_options(timeout=timeout).responses.create(
                model=MODEL, instructions=INSTRUCTIONS, input=text,
                text={"format": {"type": "json_schema", "name": "answers", "strict": True, "schema": SCHEMA}},
                reasoning={"effort": EFFORT}, max_output_tokens=limit, store=False)
            data = response.model_dump()
            usage = api.read_usage(data)
            row.update({"model_returned": data.get("model"), "response_id": data.get("id"), "usage_reported": data.get("usage")})
            if data.get("status") != "completed":
                row["status"], row["error"] = "incomplete", json.dumps(data.get("incomplete_details"))
            else:
                try:
                    choices = read_answers(api.output_text(data), [it.n_options for it in items])
                    row["status"] = "ok"
                except (ValueError, KeyError, TypeError) as error:
                    row["status"], retry = "malformed", True
                    row["error"] = f"{type(error).__name__}: {str(error)[:200]}"   # labels and numbers only
        except Exception as error:  # noqa: BLE001 - every failure is logged and classified below
            row["status"], row["error"] = "error", f"{type(error).__name__}: {api.scrub(str(error), key)}"
            code = getattr(error, "status_code", None)
            row["http_status"] = code
            no_credit = getattr(error, "code", None) == "insufficient_quota" or "no credits remaining" in str(error).lower()
            if no_credit or (code is not None and 400 <= code < 500 and code not in (408, 409, 429)):
                row["fatal"] = True                      # a refused request, or an account without credit: not billed
            else:
                retry = True
        row["latency_s"] = round(time.monotonic() - t0, 3)
        row["finished"] = api.now()
        if usage is not None:
            row.update(usage)
            row["cost_usd"], row["cost_counted_usd"] = (round(c, 8) for c in api.cost_of(MODEL, usage))
        elif row.get("fatal") or row.get("http_status") == 429:
            row["cost_usd"] = row["cost_counted_usd"] = 0.0
        else:                                            # timed out or broke off: it may have been billed
            row["cost_usd"], row["cost_counted_usd"], row["cost_assumed"] = None, round(reserve, 8), True
        budget.settle(reserve, row["cost_counted_usd"])
        with log_lock:
            api.append_jsonl(USAGE, [row])               # the usage record first
            if row["status"] == "ok":
                api.append_jsonl(ANSWERS, [
                    {"pass": pass_name, "id": it.id, "choice": c, "label": f"Q{i + 1}", "questions_in_request": len(items),
                     "request_sha256": request_sha, "response_id": row.get("response_id"),
                     "model_returned": row.get("model_returned"), "attempt": attempt, "time": row["finished"]}
                    for i, (it, c) in enumerate(zip(items, choices))])
        if row["status"] == "ok":
            return True
        if row.get("fatal"):
            stop.set()
            raise api.Stop(f"request refused: {row['error']}")
        if not retry or attempt == api.MAX_ATTEMPTS:
            return False
        time.sleep(min(2 ** attempt, 8) * (4 if row.get("http_status") == 429 else 1))
    return False


def answered(pass_name: str) -> dict:
    """Item id -> the answer row of this pass (the first, should an item ever have two)."""
    out = {}
    for row in read_jsonl(ANSWERS):
        if row["pass"] == pass_name:
            out.setdefault(row["id"], row)
    return out


def items_of_pass(pass_name: str, sample: int | None, items: list) -> list:
    """The items a pass asks. Fixed when the pass is first run; a later run must ask for the same."""
    chosen = pilot_sample(items, sample) if sample else items
    ids_sha = hashlib.sha256("\n".join(it.id for it in chosen).encode()).hexdigest()
    passes = json.loads(PASSES.read_text(encoding="utf-8")) if PASSES.exists() else {}
    spec = {"model": MODEL, "reasoning_effort": EFFORT, "sample_per_benchmark": sample, "items": len(chosen),
            "item_ids_sha256": ids_sha, "prompt_version": PROMPT_VERSION, "format_sha256": FORMAT_SHA}
    if pass_name in passes:
        if {k: passes[pass_name][k] for k in spec} != spec:
            raise SystemExit(f"pass {pass_name} was begun with other settings: {passes[pass_name]}")
    else:
        passes[pass_name] = {**spec, "first_run": api.now()}
        RESULTS.mkdir(parents=True, exist_ok=True)
        PASSES.write_text(json.dumps(passes, indent=1) + "\n", encoding="utf-8")
    return chosen


def run(pass_name: str, cap: float, batch: int, sample: int | None, concurrency: int, limit: int | None, dry_run: bool) -> None:
    cfg = eval_config()
    items = load_items()
    if dict(Counter(it.benchmark for it in items)) != EXPECTED:
        raise SystemExit("the item sets are not the expected ones; run `check`")
    chosen = items_of_pass(pass_name, sample, items)
    have = answered(pass_name)
    todo = [it for it in chosen if it.id not in have]
    texts = {it.id: render(it, cfg) for it in todo}
    plan = batches_of(todo, texts, batch, pass_name)
    plan = plan[:limit] if limit is not None else plan
    budget = api.Budget(cap, spent_so_far())
    bound = sum(api.most_it_could_cost(MODEL, len((INSTRUCTIONS + request_text([texts[it.id] for it in b])).encode("utf-8")),
                                       api.max_output_tokens(len(b))) for b in plan)
    print(f"pass {pass_name}: {len(chosen)} items, {len(have)} answered; {len(plan)} requests for "
          f"{sum(len(b) for b in plan)} questions, up to {batch} to a request; budget {BUDGET_NAME}: "
          f"${budget.spent:.4f} of ${cap:.2f} spent; these requests could cost at most ${bound:.2f}")
    if dry_run or not plan:
        print("nothing sent")
        return
    key, _ = api.api_key()
    client = api.make_client(key)
    log_lock, stop = threading.Lock(), threading.Event()
    done = failed = asked = 0
    reason = None
    started, t0 = api.now(), time.monotonic()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        waiting, queue = {}, list(plan)
        while queue or waiting:
            while queue and len(waiting) < concurrency and not stop.is_set():
                b = queue.pop(0)
                waiting[pool.submit(ask, client, key, budget, pass_name, b, [texts[it.id] for it in b], log_lock, stop)] = b
            if not waiting:
                break
            finished, _ = wait(waiting, return_when=FIRST_COMPLETED)
            for future in finished:
                b = waiting.pop(future)
                try:
                    if future.result():
                        done, asked = done + 1, asked + len(b)
                    else:
                        failed += 1
                except api.Stop as error:
                    failed, reason = failed + 1, reason or str(error)
            if stop.is_set():
                queue.clear()
    elapsed = time.monotonic() - t0
    api.append_jsonl(RUNS, [{"pass": pass_name, "started": started, "finished": api.now(), "elapsed_s": round(elapsed, 1),
                             "batch": batch, "concurrency": concurrency, "requests_answered": done, "requests_not_answered": failed,
                             "questions_answered": asked, "stopped": reason, "spent_after_usd": round(budget.spent, 6)}])
    print(f"{done} requests answered ({asked} questions), {failed} not, in {elapsed:.1f} s with up to {concurrency} at once: "
          f"{asked / elapsed * 60:.0f} questions a minute. Budget {BUDGET_NAME}: ${budget.spent:.4f} of ${cap:.2f}.")
    if reason:
        print("STOPPED:", reason)


# --------------------------------------------------------------------------
# compare and report
# --------------------------------------------------------------------------


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar probability for b and c discordant items."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


def compare(pass_a: str, pass_b: str) -> dict:
    items = {it.id: it for it in load_items()}
    a, b = answered(pass_a), answered(pass_b)
    both = sorted(set(a) & set(b))
    rows = []
    print(f"{'benchmark':<12}{'items':>6}{'same choice':>12}{pass_a + ' correct':>22}{pass_b + ' correct':>22}")
    for name in ANALOGY + CONTROLS + ("all",):
        ids = [i for i in both if name == "all" or items[i].benchmark == name]
        if not ids:
            continue
        same = sum(a[i]["choice"] == b[i]["choice"] for i in ids)
        ca = sum(a[i]["choice"] - 1 == items[i].answer for i in ids)
        cb = sum(b[i]["choice"] - 1 == items[i].answer for i in ids)
        rows.append({"benchmark": name, "items": len(ids), "same_choice": same, f"{pass_a}_correct": ca, f"{pass_b}_correct": cb})
        print(f"{name:<12}{len(ids):>6}{same:>12}{ca:>22}{cb:>22}")
    only_a = sum(a[i]["choice"] - 1 == items[i].answer and b[i]["choice"] - 1 != items[i].answer for i in both)
    only_b = sum(b[i]["choice"] - 1 == items[i].answer and a[i]["choice"] - 1 != items[i].answer for i in both)
    p = mcnemar_exact(only_a, only_b)
    print(f"correct only in {pass_a}: {only_a}; only in {pass_b}: {only_b}; exact McNemar p = {p:.4f}")
    out = {"passes": [pass_a, pass_b], "items_in_both": len(both), "rows": rows,
           f"correct_only_in_{pass_a}": only_a, f"correct_only_in_{pass_b}": only_b, "mcnemar_exact_p": p}
    (RESULTS / f"compare.{pass_a}.{pass_b}.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return out


def pooled(per: dict, names: tuple) -> dict:
    got = [per[n] for n in names]
    n, c = sum(g["n"] for g in got), sum(g["correct"] for g in got)
    return {"benchmarks": list(names), "n": n, "correct": c, "accuracy": c / n,
            "macro_accuracy": sum(g["accuracy"] for g in got) / len(got)}


def usage_summary(pass_name: str) -> dict:
    rows = [u for u in read_jsonl(USAGE) if u["pass"] == pass_name]
    ok = [u for u in rows if u["status"] == "ok"]
    lat = sorted(u["latency_s"] for u in ok) or [0.0]
    total = lambda k, of=rows: sum(u.get(k) or 0 for u in of)  # noqa: E731
    sessions = [r for r in read_jsonl(RUNS) if r["pass"] == pass_name]
    wall = sum(r["elapsed_s"] for r in sessions)
    questions = sum(u["questions"] for u in ok)
    return {
        "attempts": len(rows), "answered": len(ok), "by_status": dict(Counter(u["status"] for u in rows)),
        "retries": sum(1 for u in rows if u["attempt"] > 1),
        "models_returned": dict(Counter(u.get("model_returned") for u in ok)),
        "input_tokens": total("input_tokens"), "cached_input_tokens": total("cached_input_tokens"),
        "output_tokens": total("output_tokens"), "reasoning_tokens": total("reasoning_tokens"),
        "cost_usd": round(total("cost_usd"), 4), "cost_counted_against_cap_usd": round(total("cost_counted_usd"), 4),
        "latency_s": {"median": statistics.median(lat), "p90": lat[int(0.9 * (len(lat) - 1))], "max": lat[-1]},
        "wall_seconds": wall, "questions_per_minute": round(questions / wall * 60, 1) if wall else None,
        "requests_per_minute": round(len(ok) / wall * 60, 1) if wall else None,
        "per_question": {"input_tokens": round(total("input_tokens", ok) / questions, 1),
                         "output_tokens": round(total("output_tokens", ok) / questions, 1),
                         "reasoning_tokens": round(total("reasoning_tokens", ok) / questions, 1)} if questions else None,
        "by_benchmark": {name: {"requests": len(g), "questions": sum(u["questions"] for u in g),
                                "input_tokens": total("input_tokens", g), "output_tokens": total("output_tokens", g),
                                "reasoning_tokens": total("reasoning_tokens", g), "cost_usd": round(total("cost_usd", g), 4)}
                         for name in ANALOGY + CONTROLS for g in [[u for u in ok if u["benchmark"] == name]] if g},
    }


def git_commit(folder: Path) -> str:
    return subprocess.run(["git", "-C", str(folder), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def report(pass_name: str, docs: Path | None) -> dict:
    items = load_items()
    have = answered(pass_name)
    passes = json.loads(PASSES.read_text(encoding="utf-8"))
    asked_ids = {it.id for it in items_of_pass(pass_name, passes[pass_name]["sample_per_benchmark"], items)}
    rows, per = [], {}
    for it in items:
        if it.id not in asked_ids:
            continue
        got = have.get(it.id)
        pred = got["choice"] - 1 if got else None
        rows.append({"id": it.id, "benchmark": it.benchmark, "kind": it.kind, "category": it.category,
                     "n_options": it.n_options, "answer": it.answer, "pred": pred, "correct": pred == it.answer,
                     "answered": got is not None, "questions_in_request": got["questions_in_request"] if got else None,
                     "response_id": got["response_id"] if got else None})
    for name in ANALOGY + CONTROLS:
        g = [r for r in rows if r["benchmark"] == name]
        if g:
            c = sum(r["correct"] for r in g)
            per[name] = {"n": len(g), "correct": c, "accuracy": c / len(g), "missing": sum(not r["answered"] for r in g),
                         "chance": sum(1 / r["n_options"] for r in g) / len(g)}
    summary = {
        "experiment_id": EXPERIMENT_ID, "pass": pass_name, "reported_utc": api.now(),
        "designation": "external reference model; not a controlled FLAN-T5 training condition",
        "model_requested": MODEL, "reasoning_effort": EFFORT, "pass_settings": passes[pass_name],
        "scoring": "the option the model names; a question with no valid answer counts as wrong",
        "per_benchmark": per,
        "aggregates": {label: pooled(per, names) for label, names in GROUPS.items() if all(n in per for n in names)},
        "missing_answers": sum(not r["answered"] for r in rows),
        "usage": usage_summary(pass_name),
        "budget": {"name": BUDGET_NAME, "counted_against_cap_usd_all_passes": round(spent_so_far(), 4),
                   "cost_by_reported_usage_usd_all_passes": round(sum(u.get("cost_usd") or 0 for u in read_jsonl(USAGE)), 4)},
        "provenance": {
            "aeh_commit": git_commit(CODE), "analogy_gold_commit": git_commit(CODE / "analogy_gold"),
            "evaluate_py_sha256": sha256_file(Path(__file__)),
            "judge_with_api_py_sha256": sha256_file(GOLD_SCRIPTS / "judge_with_api.py"),
            "prompt_version": PROMPT_VERSION, "format_sha256": FORMAT_SHA, "instructions": INSTRUCTIONS,
            "frame": FRAME, "schema": SCHEMA, "eval_config": {k: eval_config()[k] for k in ("template", "shots", "seed")},
            "prices_usd_per_million_tokens": api.PRICES[MODEL],
            "check": json.loads((RESULTS / "check.json").read_text(encoding="utf-8")) if (RESULTS / "check.json").exists() else None,
        },
    }
    predictions = RESULTS / f"predictions.{pass_name}.jsonl"
    predictions.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    summary["predictions_sha256"] = sha256_file(predictions)
    (RESULTS / f"summary.{pass_name}.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    if docs is not None:
        docs.mkdir(parents=True, exist_ok=True)
        (docs / f"summary.{pass_name}.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
        # Item ids, the option chosen and the gold index: no question text.
        (docs / f"predictions.{pass_name}.jsonl").write_text("".join(json.dumps(
            {k: r[k] for k in ("id", "n_options", "answer", "pred", "correct")}) + "\n" for r in rows), encoding="utf-8")
    print(f"{'benchmark':<12}{'correct':>8}{'n':>6}{'accuracy':>10}{'chance':>8}{'missing':>8}")
    for name, v in per.items():
        print(f"{name:<12}{v['correct']:>8}{v['n']:>6}{v['accuracy']:>10.4f}{v['chance']:>8.3f}{v['missing']:>8}")
    for label, v in summary["aggregates"].items():
        print(f"{label}: {v['correct']}/{v['n']} = {v['accuracy']:.4f} (macro {v['macro_accuracy']:.4f})")
    u = summary["usage"]
    print(f"usage: {u['attempts']} attempts, {u['by_status']}; tokens input {u['input_tokens']:,} (cached "
          f"{u['cached_input_tokens']:,}), output {u['output_tokens']:,} (reasoning {u['reasoning_tokens']:,}); "
          f"cost ${u['cost_usd']:.4f}, counted against the cap ${u['cost_counted_against_cap_usd']:.4f}; latency median "
          f"{u['latency_s']['median']:.1f} s, p90 {u['latency_s']['p90']:.1f} s; {u['questions_per_minute']} questions a minute")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("check")
    p.add_argument("--pretrained", type=Path, nargs="+",
                   default=[CODE / "results" / "A" / "large.jsonl", CODE / "results" / "A" / "scan_large.jsonl"])
    p.add_argument("--manifest", type=Path, default=CODE / "results" / "analysis" / "eval_item_manifest" / "aeh_eval_items.jsonl")
    p.add_argument("--manifest-sha256", default="24c321e08360d0db8d7a05e25d53ca3d5ed01e71f30250a54eeec7e13249a76f")
    p = sub.add_parser("run")
    p.add_argument("pass_name")
    p.add_argument("--cap", type=float, required=True, help="most this evaluation may cost in all, over every pass, USD")
    p.add_argument("--batch", type=int, default=10, help="questions in a request")
    p.add_argument("--sample", type=int, help="ask only this many items of each benchmark (a pilot)")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--limit", type=int, help="send at most this many requests")
    p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("compare")
    p.add_argument("pass_a")
    p.add_argument("pass_b")
    p = sub.add_parser("report")
    p.add_argument("pass_name")
    p.add_argument("--docs", type=Path, help="folder for the summary and the predictions without question text")
    args = parser.parse_args()
    if args.command == "check":
        raise SystemExit(1 if check(args.pretrained, args.manifest, args.manifest_sha256)["problems"] else 0)
    if args.command == "run":
        run(args.pass_name, args.cap, args.batch, args.sample, args.concurrency, args.limit, args.dry_run)
    elif args.command == "compare":
        compare(args.pass_a, args.pass_b)
    else:
        report(args.pass_name, args.docs)


if __name__ == "__main__":
    main()
