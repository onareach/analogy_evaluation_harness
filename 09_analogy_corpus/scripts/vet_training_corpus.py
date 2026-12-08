"""AI-assisted vetting of candidate training examples: the bookkeeping.

    python scripts/vet_training_corpus.py add STAGE FILE.jsonl   # register candidate examples
    python scripts/vet_training_corpus.py jobs PASS [--stage S] [--max N] [--ids FILE]
                                               [--judge openai:MODEL:EFFORT] [--batch N] [--batches-per-job N]
    python scripts/vet_training_corpus.py collect                # take in the judgments that have come back
    python scripts/vet_training_corpus.py adopt PASS --judge openai:MODEL:EFFORT --batch N
                                                                 # see "Which judgment decides" below
    python scripts/vet_training_corpus.py progress [--note TEXT] # write the progress file
    python scripts/vet_training_corpus.py audit-sample           # draw the 10 % second-pass sample
    python scripts/vet_training_corpus.py export                 # copy the record (no source text) to docs/

This program calls no model. A judge is a language model that is given one job
file (jobs/job_NNNN.md), which tells it to read the judge prompt and up to
three batch files in turn and to write one results file for each. `collect`
checks every results file and appends the sound judgments to judgments.jsonl,
which is never rewritten: work that has been collected is never repeated, and
a batch that did not come back is simply put into a later job.

There are two kinds of judge, and every judgment records which one made it.
A job made without --judge is for a Cursor subagent, as above. A job made with
--judge openai:MODEL:EFFORT is for scripts/judge_with_api.py, which sends each
batch of the job as one request to that model, with the same judge prompt and
the same batch file, and writes the same kind of results file; `collect` then
takes the model the API reported from the usage log that program keeps.

Passes, and the role of each: "first" is the production judgment, the one
that decides whether a candidate is accepted; "audit" is an independent second
judgment of a stratified tenth, which can take an accepted candidate out and
can never put one in; "check1" and "check2" are supplementary (Fable's two side
checks); "cal_*" are calibration passes. Supplementary and calibration passes
decide nothing.

Which judgment decides. A candidate has at most one judgment in pass "first",
and that is its production judgment; a candidate that has one is never given
another, so there is never a choice to make between judgments. It comes from
one of three places, in this order of time: Fable's first pass; `adopt`, which
copies into pass "first" the judgment a calibration pass made of a candidate
that had no production judgment, provided it was made under exactly the
production configuration (model, reasoning effort, examples to a request,
judge prompt), and leaves the calibration judgment where it was; and the
production run. Which calibration pass is adopted is named on the command
line, not chosen by what the judgments say.

Everything is written under data/exports/training_corpus/vetting/v2/ (ignored
by Git: it holds source text), except the progress file and the exported
record, which hold no source text and are under docs/training_corpus/v2/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "data" / "exports" / "training_corpus" / "vetting" / "v2"
DOCS = ROOT / "docs" / "training_corpus" / "v2"
PROMPT = ROOT / "config" / "vetting_judge_prompt_v2.md"
PROMPT_VERSION = "2"
EFFORTS = ("none", "low", "medium", "high")
JUDGE = ("Cursor subagent (generalPurpose) on the model of the coordinating session, "
         "which reports itself as Claude Fable 5.2; own knowledge only, no tools but file reading and writing")
SEED = "vetting-v2"
BATCH = 30            # examples in a batch
BATCHES_PER_JOB = 3   # batches one judge takes in turn
TARGET = 10000        # accepted tasks aimed at
AUDIT_SHARE = 0.10

DISPOSITIONS = ("ACCEPT", "QUESTIONABLE", "REJECT")
FIELDS = {"id", "disposition", "analogy", "item", "knowledge", "defects", "competing", "notes", "reason"}
ALLOWED = {
    "disposition": set(DISPOSITIONS),
    "analogy": {"sound", "weak", "defective"},
    "item": {"adequate", "flawed"},
    "knowledge": {"sufficient", "unverified", "uncertain", "established"},
}
DEFECTS = {"factual_error", "factual_doubt", "weak_correspondence", "unclear", "wrong_output", "inadequate_output",
           "competing_choice", "needs_context", "near_duplicate", "surface_cue", "low_value", "garbled", "other"}
NOTES = {"easy_distractors", "rough_wording", "obscure", "other_answers", "implied_context"}
LETTERS = "ABCDEFGH"

JOB_TEXT = """# Assignment: judge analogy training examples (job {job})

You are acting as a judge of analogy training examples. Do exactly this.

1. Read the instructions file:
   {prompt}

2. Handle these batches ONE AT A TIME and in this order. Each batch file is JSON Lines, one example on a line.
   For each batch: read it, judge every example in it as the instructions say, and write your judgments
   with the Write tool to its results file BEFORE you read the next batch.

{batches}

Rules:

- Use only your own knowledge. Do not read any other file, do not search the repository or the web, and do not
  run any program or shell command.
- Judge each example by reading it. Do not generate judgments with a script.
- Do not create or change any other file.
- A results file is JSON Lines: one JSON object on one line for each example of its batch, in the form the
  instructions give, and nothing else in the file. Every example gets exactly one judgment, and each `id` is
  copied exactly.
- Give the last example of the last batch the same care as the first example of the first.

When all results files are written, reply with one line only: the number of judgments written and the count of
each disposition.
"""


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def stamp(seconds: float) -> str:
    return datetime.fromtimestamp(seconds, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def seconds_of(text: str) -> float:
    return datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> list:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def append_jsonl(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for r in rows:
            handle.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")


def write_jsonl(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def content_sha(example: dict) -> str:
    return sha256_text(example["input"] + "\n" + example["output"])


def judge_view(example: dict) -> dict:
    """What the judge is shown: the example as the model sees it, and where its parts came from."""
    answer_is = {"recognition": "the designated answer among the choices",
                 "completion": "the answer the source lists for this relation"}.get(
        example["task"], "one acceptable answer among many")
    view = {
        "id": example["example_id"],
        "source": example["source"],
        "analogy_form": example["analogy_form"],
        "task": example["task"],
        "input": example["input"],
        "expected_output": example["output"],
        "answer_is": answer_is,
        "answer_origin": example["answer_origin"],
    }
    if example.get("distractor_origin"):
        view["wrong_choices_origin"] = example["distractor_origin"]
    if example["source"] == "AnalogyKB":
        view["source_relations"] = {item["role"]: item["relation"] for item in example["source_items"]
                                    if item["role"] in ("base", "answer")}
    return view


# --------------------------------------------------------------------------
# State, read from the files every time
# --------------------------------------------------------------------------


def candidates() -> dict:
    """Every registered candidate by id, with the stage that registered it."""
    found = {}
    for path in sorted((WORK / "candidates").glob("*.jsonl")):
        for e in read_jsonl(path):
            if e["example_id"] in found:
                raise SystemExit(f"candidate {e['example_id']} is registered twice ({path.name})")
            found[e["example_id"]] = {**e, "_stage": path.stem}
    return found


def judgments(pass_name: str | None = None) -> dict:
    """Collected judgments, by pass and then by candidate id."""
    by_pass = defaultdict(dict)
    for j in read_jsonl(WORK / "judgments.jsonl"):
        by_pass[j["pass"]][j["id"]] = j
    return by_pass if pass_name is None else by_pass.get(pass_name, {})


def jobs_log() -> list:
    return read_jsonl(WORK / "jobs.jsonl")


def parse_judge(text: str | None) -> dict | None:
    """`openai:MODEL:EFFORT` as the judge settings a job records; None is the Cursor subagent."""
    if text is None:
        return None
    parts = text.split(":")
    if len(parts) != 3 or parts[0] != "openai" or not parts[1] or parts[2] not in EFFORTS:
        raise SystemExit(f"--judge must be openai:MODEL:EFFORT with EFFORT one of {', '.join(EFFORTS)}")
    return {"provider": "openai", "api": "responses", "model": parts[1], "reasoning_effort": parts[2]}


def api_usage() -> dict:
    """The record of the request that produced each results file, by batch (kept by judge_with_api.py)."""
    return {u["batch"]: u for u in read_jsonl(WORK / "api_usage.jsonl") if u["status"] == "ok"}


def judge_of(job: dict, batch: dict, usage: dict) -> dict:
    """What a judgment records about its judge."""
    settings = job.get("judge")
    if settings is None:
        return {"judge": JUDGE}
    u = usage[batch["batch"]]
    return {"judge": f"OpenAI API ({settings['api']}), model {u['model_returned']}, reasoning effort "
                     f"{settings['reasoning_effort']}, {len(batch['ids'])} example(s) in the request; "
                     "own knowledge only, no tools",
            "judge_config": {**settings, "model_returned": u["model_returned"], "examples_in_request": len(batch["ids"]),
                             "max_output_tokens": u["max_output_tokens"], "response_id": u.get("response_id"),
                             "request_format_sha256": u.get("request_format_sha256")}}


def judge_name(j: dict) -> str:
    """The judge without the size of the request: what the audit is stratified by and the reports count by."""
    c = j.get("judge_config")
    return "claude-fable-5.2 (Cursor subagent)" if c is None else f"{c['model_returned']} ({c['reasoning_effort']} effort, API)"


def role(pass_name: str) -> str:
    if pass_name in ("first", "audit"):
        return {"first": "production", "audit": "audit"}[pass_name]
    return "calibration" if pass_name.startswith("cal_") else "supplementary"


def judge_key(j: dict) -> str:
    """A short name for the judge of a judgment, for the exported record."""
    c = j.get("judge_config")
    if c is None:
        return "cursor-subagent:claude-fable-5.2"
    return f"{c['provider']}:{c['model_returned']}:{c['reasoning_effort']}:{c['examples_in_request']}-per-request"


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------


def add(stage: str, source: Path) -> None:
    target = WORK / "candidates" / f"{stage}.jsonl"
    if target.exists():
        raise SystemExit(f"stage {stage} is already registered")
    known = candidates()
    rows = read_jsonl(source)
    clash = [e["example_id"] for e in rows if e["example_id"] in known]
    if clash or len({e["example_id"] for e in rows}) != len(rows):
        raise SystemExit(f"{len(clash)} candidate ids are already registered or repeated, e.g. {clash[:3]}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("".join(json.dumps(e, ensure_ascii=False, sort_keys=True) + "\n" for e in rows), encoding="utf-8")
    append_jsonl(WORK / "stages.jsonl", [{"stage": stage, "added": now(), "candidates": len(rows),
                                         "from": str(source), "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}])
    print(f"stage {stage}: {len(rows)} candidates registered")


def make_jobs(pass_name: str, stage: str | None, limit: int | None, ids_file: Path | None, older: float,
              judge: dict | None = None, batch_size: int = BATCH, batches_per_job: int = BATCHES_PER_JOB) -> None:
    pool = candidates()
    done = judgments(pass_name)
    if ids_file is not None:
        wanted = [json.loads(line)["id"] for line in ids_file.open(encoding="utf-8") if line.strip()]
    elif pass_name == "audit":
        wanted = [r["id"] for r in read_jsonl(WORK / "audit_sample.jsonl")]
    elif pass_name == "first":
        wanted = [i for i, e in pool.items() if stage is None or e["_stage"] == stage]
    else:
        raise SystemExit("a pass other than first and audit needs --ids")
    # Candidates in a batch of this pass whose results file has not come back are left alone, unless the job
    # is older than `older` minutes (then it is taken to be lost and its candidates are put into a new job).
    # A candidate whose batch came back without a sound judgment for it is judged again.
    pending = set()
    for job in jobs_log():
        if job["pass"] == pass_name and time.time() - seconds_of(job["created"]) < older * 60:
            for batch in job["batches"]:
                if not (WORK / "results" / batch["batch"]).exists():
                    pending.update(batch["ids"])
    todo = sorted(i for i in wanted if i not in done and i not in pending)
    if not todo:
        print("nothing to judge")
        return
    log = jobs_log()
    number = max((j["job"] for j in log), default=0)
    round_no = max((j["round"] for j in log), default=0) + 1
    random.Random(f"{SEED}|{pass_name}|{round_no}").shuffle(todo)
    per_job = batch_size * batches_per_job
    if limit is not None:
        todo = todo[:limit * per_job]
    created, new = now(), []
    for start in range(0, len(todo), per_job):
        number += 1
        batches, lines = [], []
        for b, at in enumerate(range(start, min(start + per_job, len(todo)), batch_size), start=1):
            ids = todo[at:at + batch_size]
            batch = WORK / "batches" / f"job_{number:04d}_b{b}.jsonl"
            result = WORK / "results" / f"job_{number:04d}_b{b}.jsonl"
            write_jsonl(batch, [judge_view(pool[i]) for i in ids])
            batches.append({"batch": batch.name, "ids": ids})
            lines.append(f"   Batch {b} ({len(ids)} examples): {batch}\n   Results file {b}: {result}\n")
        (WORK / "results").mkdir(parents=True, exist_ok=True)
        (WORK / "jobs").mkdir(parents=True, exist_ok=True)
        record = {"job": number, "round": round_no, "pass": pass_name, "created": created, "batches": batches,
                  "prompt_version": PROMPT_VERSION, "prompt_sha256": hashlib.sha256(PROMPT.read_bytes()).hexdigest()}
        if judge is None:     # a job file for a Cursor subagent; an API job needs none
            (WORK / "jobs" / f"job_{number:04d}.md").write_text(
                JOB_TEXT.format(job=number, prompt=PROMPT, batches="\n".join(lines)), encoding="utf-8")
        else:
            record.update({"judge": judge, "batch_size": batch_size})
        new.append(record)
    append_jsonl(WORK / "jobs.jsonl", new)
    print(f"round {round_no}, pass {pass_name}: jobs {new[0]['job']} to {new[-1]['job']} "
          f"({sum(len(b['ids']) for j in new for b in j['batches'])} examples); "
          f"{len([i for i in wanted if i not in done and i not in pending]) - len(todo)} left for later")
    for j in new:
        if "judge" not in j:
            print(WORK / "jobs" / f"job_{j['job']:04d}.md")


def check_rows(rows: list, wanted: list, pool: dict) -> tuple:
    """The sound judgments of a results file, and what is wrong with the others."""
    good, problems, seen = [], [], set()
    for r in rows:
        i = r.get("id") if isinstance(r, dict) else None
        if i not in wanted or i in seen:
            problems.append(f"{i}: not in this batch, or repeated")
            continue
        bad = [k for k, allowed in ALLOWED.items() if r.get(k) not in allowed]
        if set(r) != FIELDS:
            bad.append("fields " + ",".join(sorted(set(r) ^ FIELDS)))
        for name, allowed in (("defects", DEFECTS), ("notes", NOTES)):
            if not isinstance(r.get(name), list) or not set(r[name]) <= allowed:
                bad.append(name)
        n_choices = len(pool[i].get("choices") or [])
        if not isinstance(r.get("competing"), list) or not set(r["competing"]) <= set(LETTERS[:n_choices]):
            bad.append("competing")
        if r.get("disposition") in ("QUESTIONABLE", "REJECT") and not str(r.get("reason", "")).strip():
            bad.append("no reason")
        if bad:
            problems.append(f"{i}: {bad}")
        else:
            seen.add(i)
            good.append(r)
    missing = [i for i in wanted if i not in seen]
    if missing:
        problems.append(f"{len(missing)} without a sound judgment")
    return good, problems


def collect() -> None:
    pool = candidates()
    have = judgments()
    taken = {(j["pass"], j["batch"]) for p in have.values() for j in p.values()}
    usage = api_usage()
    new, report = [], []
    for job in jobs_log():
        for batch in job["batches"]:
            result = WORK / "results" / batch["batch"]
            if (job["pass"], batch["batch"]) in taken or not result.exists():
                continue
            if "judge" in job and batch["batch"] not in usage:
                report.append(f"{batch['batch']}: results file without a usage record; not taken")
                continue
            try:
                rows = read_jsonl(result)
            except json.JSONDecodeError as error:
                report.append(f"{batch['batch']}: not JSON Lines ({error})")
                continue
            good, problems = check_rows(rows, batch["ids"], pool)
            if problems:
                report.append(f"{batch['batch']}: " + "; ".join(problems[:6]))
            judged_at = usage[batch["batch"]]["finished"] if "judge" in job else stamp(result.stat().st_mtime)
            judge = judge_of(job, batch, usage)
            for r in good:
                if r["id"] in have[job["pass"]]:
                    continue                      # judged already in this pass (a job taken to be lost came back)
                new.append({**r, "pass": job["pass"], "job": job["job"], "round": job["round"], "batch": batch["batch"],
                            "judged_at": judged_at, "prompt_version": job["prompt_version"],
                            "prompt_sha256": job["prompt_sha256"], **judge,
                            "sha256_input_output": content_sha(pool[r["id"]])})
                have[job["pass"]][r["id"]] = new[-1]
    append_jsonl(WORK / "judgments.jsonl", new)
    by_pass = Counter(j["pass"] for j in new)
    print(f"collected {len(new)} new judgments {dict(by_pass)}; {len(report)} results file(s) with problems")
    for line in report:
        print("   ", line)
    if report:
        append_jsonl(WORK / "collect_problems.jsonl", [{"at": now(), "problem": line} for line in report])


def adopt(from_pass: str, judge: dict, batch_size: int) -> None:
    """Calibration judgments made under the production configuration become the production judgments of
    candidates that have none. The calibration judgments themselves are left as they are."""
    have = judgments()
    prompt_sha = hashlib.sha256(PROMPT.read_bytes()).hexdigest()
    new, other = [], 0
    for i, j in sorted(have.get(from_pass, {}).items()):
        if i in have.get("first", {}):
            continue
        c = j.get("judge_config") or {}
        if (c.get("provider"), c.get("model"), c.get("reasoning_effort"), c.get("examples_in_request"), j["prompt_sha256"]) != (
                judge["provider"], judge["model"], judge["reasoning_effort"], batch_size, prompt_sha):
            other += 1
            continue
        new.append({**j, "pass": "first", "adopted_from": {"pass": from_pass, "adopted": now()}})
    append_jsonl(WORK / "judgments.jsonl", new)
    print(f"adopted {len(new)} judgments of pass {from_pass} as production judgments; "
          f"{other} without a production judgment were made under another configuration and were left")


def api_stats(passes: tuple = ("first", "audit")) -> dict:
    """What the production and audit requests have used, from the usage log of judge_with_api.py."""
    rows = [u for u in read_jsonl(WORK / "api_usage.jsonl") if u["pass"] in passes and u.get("budget", "").startswith("production")]
    if not rows:
        return {}
    ok = [u for u in rows if u["status"] == "ok"]
    busy, end = 0.0, 0.0
    for a, b in sorted((seconds_of(u["started"]), seconds_of(u["finished"])) for u in rows):
        if b > end:
            busy += b - max(a, end)
            end = b
    total = lambda k: sum(u.get(k) or 0 for u in rows)  # noqa: E731
    examples = sum(u["examples"] for u in ok)
    began = min(seconds_of(u["started"]) for u in rows)
    return {"requests": len(rows), "failed_or_retried": len(rows) - len(ok), "examples": examples,
            "input_tokens": total("input_tokens"), "cached_input_tokens": total("cached_input_tokens"),
            "visible_output_tokens": total("output_tokens") - total("reasoning_tokens"),
            "reasoning_tokens": total("reasoning_tokens"), "cost_usd": round(total("cost_counted_usd"), 4),
            "began": stamp(began), "elapsed_minutes": round((end - began) / 60, 1), "busy_minutes": round(busy / 60, 1),
            "examples_per_minute": round(examples / (busy / 60), 1) if busy else None,
            "usd_per_1000_examples": round(1000 * total("cost_counted_usd") / examples, 3) if examples else None}


def intervals(log: list, judged: list) -> float:
    """Seconds of judging: the union of the spans from a job's creation to its last results file."""
    last = defaultdict(float)
    for j in judged:
        last[j["job"]] = max(last[j["job"]], seconds_of(j["judged_at"]))
    spans = sorted((seconds_of(job["created"]), last[job["job"]]) for job in log if job["job"] in last)
    total, end = 0.0, 0.0
    for a, b in spans:
        if b > end:
            total += b - max(a, end)
            end = b
    return total


def cell(e: dict) -> str:
    return f"{e['source']} | {e['analogy_form']} | {e['task']}"


def progress(note: str | None) -> None:
    pool = candidates()
    all_judged = read_jsonl(WORK / "judgments.jsonl")
    first = {j["id"]: j for j in all_judged if j["pass"] == "first"}
    log = jobs_log()
    state_path = WORK / "progress_state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"milestones": [], "notes": []}
    if note:
        state["notes"].append({"at": now(), "note": note})

    disp = Counter(j["disposition"] for j in first.values())
    accepted = disp["ACCEPT"]
    by_source, by_form, by_cell, by_stage = (defaultdict(Counter) for _ in range(4))
    for i, j in first.items():
        e = pool[i]
        for table, key in ((by_source, e["source"]), (by_form, e["analogy_form"]), (by_cell, cell(e)), (by_stage, e["_stage"])):
            table[key][j["disposition"]] += 1
    replacements = sum(sum(c.values()) for stage, c in by_stage.items() if stage != "v1")
    started = min((seconds_of(j["created"]) for j in log), default=time.time())
    latest = max((seconds_of(j["judged_at"]) for j in all_judged), default=started)
    cursor_jobs = {j["job"] for j in log if "judge" not in j}
    by_cursor = [j for j in all_judged if j["job"] in cursor_jobs and "adopted_from" not in j]
    busy = intervals([j for j in log if j["job"] in cursor_jobs], by_cursor)
    rate = len(by_cursor) / (busy / 60) if busy else 0.0
    share = accepted / len(first) if first else 0.0
    needed = max(0, TARGET - accepted)
    more = round(needed / share) if share else None
    api = api_stats()
    unjudged = sum(i not in first for i in pool)
    audit_left = max(0, round(AUDIT_SHARE * len(pool)) - sum(j["pass"] == "audit" for j in all_judged))
    by_judge = Counter(judge_name(j) for j in first.values())
    snapshot = {
        "at": now(),
        "candidates_assessed": len(first),
        "accepted": accepted, "questionable": disp["QUESTIONABLE"], "rejected": disp["REJECT"],
        "acceptance_rate": round(share, 4),
        "accepted_by_source": {k: v["ACCEPT"] for k, v in sorted(by_source.items())},
        "assessed_by_source": {k: sum(v.values()) for k, v in sorted(by_source.items())},
        "accepted_by_form": {k: v["ACCEPT"] for k, v in sorted(by_form.items())},
        "assessed_by_form": {k: sum(v.values()) for k, v in sorted(by_form.items())},
        "replacement_candidates_assessed": replacements,
        "judgments_total": len(all_judged),
        "judgments_by_pass": dict(Counter(j["pass"] for j in all_judged)),
        "agent_requests": sum("judge" not in j for j in log),
        "api_requests": sum(len(j["batches"]) for j in log if "judge" in j),
        "elapsed_minutes": round((latest - started) / 60, 1),
        "judging_minutes": round(busy / 60, 1),
        "judgments_per_minute": round(rate, 1),
        "estimate_more_first_judgments": more,
        "first_judgments_by_judge": dict(by_judge),
        "registered": len(pool), "registered_not_judged": unjudged, "audit_judgments_to_come": audit_left,
        "api": api,
    }
    if api and api["examples"]:
        left = unjudged + audit_left
        snapshot["projected_more_usd"] = round(left * api["usd_per_1000_examples"] / 1000, 2)
        snapshot["projected_more_minutes"] = round(left / api["examples_per_minute"]) if api["examples_per_minute"] else None
    reached = {m["milestone"] for m in state["milestones"]}
    for tenth in range(1, 11):
        if accepted >= tenth * TARGET // 10 and tenth * 10 not in reached:
            state["milestones"].append({"milestone": tenth * 10, **snapshot})
    state_path.write_text(json.dumps(state, indent=1) + "\n", encoding="utf-8")

    def block(s: dict) -> list:
        lines = [
            f"- Candidates assessed (first pass): **{s['candidates_assessed']}**",
            f"- Accepted **{s['accepted']}**, questionable {s['questionable']}, rejected {s['rejected']} "
            f"(acceptance rate {s['acceptance_rate']:.1%})",
            "- Accepted by source: " + ", ".join(
                f"{k} {v} of {s['assessed_by_source'][k]} ({v / s['assessed_by_source'][k]:.0%})"
                for k, v in s["accepted_by_source"].items()),
            "- Accepted by analogy form: " + ", ".join(
                f"{k} {v} of {s['assessed_by_form'][k]} ({v / s['assessed_by_form'][k]:.0%})"
                for k, v in s["accepted_by_form"].items()),
            f"- Replacement candidates assessed (not part of corpus v1): {s['replacement_candidates_assessed']}",
            f"- Judgments performed in all: {s['judgments_total']} " + json.dumps(s["judgments_by_pass"])
            + f"; agent requests (judges started): {s['agent_requests']}; API requests prepared: {s.get('api_requests', 0)}",
            f"- Wall-clock time since the first judge was started: {s['elapsed_minutes']} min; "
            f"of which Cursor judges were at work: {s['judging_minutes']} min, at {s['judgments_per_minute']} judgments a minute",
        ]
        if "registered" in s:
            lines.append("- Production judgments by judge: " + ", ".join(f"{k} {v}" for k, v in sorted(s["first_judgments_by_judge"].items())))
        a = s.get("api")
        if a:
            lines += [
                f"- API production and audit requests: {a['requests']} ({a['failed_or_retried']} failed or retried), "
                f"{a['examples']} examples judged; actual expenditure **${a['cost_usd']:.2f}** "
                f"(${a['usd_per_1000_examples']} per 1,000 examples)",
                f"- Tokens: input {a['input_tokens']:,}, of which cached {a['cached_input_tokens']:,}; visible output "
                f"{a['visible_output_tokens']:,}; reasoning {a['reasoning_tokens']:,}",
                f"- Measured throughput: {a['examples_per_minute']} examples a minute while requests were in flight "
                f"({a['busy_minutes']} min); elapsed since the first production request ({a['began']}): {a['elapsed_minutes']} min",
                f"- Still to do among the candidates registered so far: {s['registered_not_judged']} first judgments and "
                f"{s['audit_judgments_to_come']} audit judgments; projected at the measured rates: "
                f"about ${s.get('projected_more_usd', 0):.2f} and {s.get('projected_more_minutes')} minutes of judging",
            ]
        lines.append((f"- To reach {TARGET} accepted at this acceptance rate: about {s['estimate_more_first_judgments']} more "
                      f"first-pass judgments (the 10 % audit adds a tenth)") if s["estimate_more_first_judgments"] else
                     f"- The target of {TARGET} accepted has been reached")
        return lines

    out = ["# Vetting of training-corpus candidates for corpus v2: progress", "",
           f"Updated {snapshot['at']} (UTC) by `scripts/vet_training_corpus.py progress`. "
           f"Target: about {TARGET} accepted tasks. Milestones are counted in accepted tasks.", "",
           "Two kinds of judge have worked. For the Cursor subagents (Claude Fable 5.2), token use and billing cannot be "
           "read from inside the session; the number of judgments and of agent requests (judges started; each judges up "
           "to 90 examples) are given in their place. For the API judge, tokens and cost are those each response reported, "
           "at the published prices. \"Accepted\" counts production judgments; the audit, which can only take accepted "
           "examples out, is applied when the corpus is built.", "",
           "## Now", ""] + block(snapshot) + ["", "### By source, analogy form and task", "",
                                             "| Cell | Assessed | Accepted | Questionable | Rejected | Accepted % |", "|---|---|---|---|---|---|"]
    for k, c in sorted(by_cell.items()):
        n = sum(c.values())
        out.append(f"| {k} | {n} | {c['ACCEPT']} | {c['QUESTIONABLE']} | {c['REJECT']} | {c['ACCEPT'] / n:.0%} |")
    out += ["", "### By stage (where the candidates came from)", "", "| Stage | Registered | Assessed | Accepted | Accepted % |", "|---|---|---|---|---|"]
    registered = Counter(e["_stage"] for e in pool.values())
    for k in sorted(registered):
        c = by_stage.get(k, Counter())
        n = sum(c.values())
        out.append(f"| {k} | {registered[k]} | {n} | {c['ACCEPT']} | {c['ACCEPT'] / n:.0%} |" if n else f"| {k} | {registered[k]} | 0 | 0 | |")
    out += ["", "## Milestones", ""]
    for m in state["milestones"]:
        out += [f"### {m['milestone']} % of the target ({m['at']})", ""] + block(m) + [""]
    if not state["milestones"]:
        out += ["None reached yet.", ""]
    out += ["## Notes on unexpected developments", ""]
    out += [f"- {n['at']}: {n['note']}" for n in state["notes"]] or ["None."]
    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / "vetting_progress.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(block(snapshot)))
    print("milestones reached:", [m["milestone"] for m in state["milestones"]])


def audit_sample() -> None:
    """A tenth of the candidates that have a first judgment, drawn by cell; earlier draws are kept."""
    pool = candidates()
    first = judgments("first")
    have = read_jsonl(WORK / "audit_sample.jsonl")
    drawn = {r["id"] for r in have}
    by_cell = defaultdict(list)
    for i in sorted(first):
        by_cell[f"{cell(pool[i])} | {judge_name(first[i])}"].append(i)   # source, form, task and production judge
    new = []
    for key, ids in sorted(by_cell.items()):
        want = round(AUDIT_SHARE * len(ids))
        already = [i for i in ids if i in drawn]
        rest = [i for i in ids if i not in drawn]
        random.Random(f"{SEED}|audit|{key}|{len(have)}").shuffle(rest)
        new += [{"id": i, "cell": key} for i in rest[:max(0, want - len(already))]]
    append_jsonl(WORK / "audit_sample.jsonl", new)
    print(f"audit sample: {len(have)} drawn before, {len(new)} added, {len(first)} candidates with a first judgment")


def export() -> None:
    """The record without source text: candidates with checksums, judgments with reasons, jobs."""
    pool = candidates()
    DOCS.mkdir(parents=True, exist_ok=True)
    with (DOCS / "vetting_candidates.tsv").open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("example_id\tstage\tsource\tanalogy_form\ttask\tpartition\tpartition_group\tsha256_input_output\n")
        for i in sorted(pool):
            e = pool[i]
            handle.write("\t".join((i, e["_stage"], e["source"], e["analogy_form"], e["task"], e["partition"],
                                    e["partition_group"], content_sha(e))) + "\n")
    rows = sorted(read_jsonl(WORK / "judgments.jsonl"), key=lambda j: (j["pass"], j["id"]))
    with (DOCS / "vetting_judgments.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for j in rows:
            # Without the reason (it may quote the example, and source text is kept out of docs/) and without
            # the long description of the judge, which the summary holds once.
            handle.write(json.dumps({**{k: v for k, v in j.items() if k not in ("judge", "reason")},
                                     "judge": judge_key(j), "judge_name": judge_name(j), "role": role(j["pass"])},
                                    ensure_ascii=False, sort_keys=True) + "\n")
    judges = {}
    for j in rows:
        entry = judges.setdefault(judge_key(j), {"description": j["judge"], "config": j.get("judge_config") and {
            k: v for k, v in j["judge_config"].items() if k != "response_id"}, "judgments": Counter()})
        entry["judgments"][j["pass"]] += 1
    summary = {
        "judges": judges, "prompt": {"file": str(PROMPT.relative_to(ROOT)), "version": PROMPT_VERSION,
                                   "sha256": hashlib.sha256(PROMPT.read_bytes()).hexdigest()},
        "batch_size_of_cursor_jobs": BATCH, "batches_per_cursor_judge": BATCHES_PER_JOB,
        "stages": read_jsonl(WORK / "stages.jsonl"),
        "jobs": [{"job": j["job"], "round": j["round"], "pass": j["pass"], "created": j["created"],
                  "examples": sum(len(b["ids"]) for b in j["batches"]), "judge": j.get("judge"),
                  "batch_size": j.get("batch_size", BATCH)} for j in jobs_log()],
        "judgments": dict(Counter(j["pass"] for j in rows)),
        "roles": {name: role(name) for name in sorted({j["pass"] for j in rows})},
        "adopted_production_judgments": dict(Counter(j["adopted_from"]["pass"] for j in rows if "adopted_from" in j)),
        "reasons": "not exported; every judgment with its reason is in data/exports/training_corpus/vetting/v2/judgments.jsonl",
    }
    (DOCS / "vetting_record.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"exported {len(pool)} candidates and {len(rows)} judgments to {DOCS}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("add")
    p.add_argument("stage")
    p.add_argument("file", type=Path)
    p = sub.add_parser("jobs")
    p.add_argument("pass_name")
    p.add_argument("--stage")
    p.add_argument("--max", type=int)
    p.add_argument("--ids", type=Path)
    p.add_argument("--older", type=float, default=1e9, help="minutes after which a job that has not come back is taken to be lost")
    p.add_argument("--judge", help="openai:MODEL:EFFORT for jobs to be run by judge_with_api.py; omitted for Cursor subagents")
    p.add_argument("--batch", type=int, default=BATCH, help="examples in a batch (one request, for an API judge)")
    p.add_argument("--batches-per-job", type=int, default=BATCHES_PER_JOB)
    sub.add_parser("collect")
    p = sub.add_parser("adopt")
    p.add_argument("from_pass")
    p.add_argument("--judge", required=True)
    p.add_argument("--batch", type=int, required=True)
    p = sub.add_parser("progress")
    p.add_argument("--note")
    sub.add_parser("audit-sample")
    sub.add_parser("export")
    args = parser.parse_args()
    if args.command == "add":
        add(args.stage, args.file)
    elif args.command == "jobs":
        make_jobs(args.pass_name, args.stage, args.max, args.ids, args.older,
                  parse_judge(args.judge), args.batch, args.batches_per_job)
    elif args.command == "collect":
        collect()
    elif args.command == "adopt":
        adopt(args.from_pass, parse_judge(args.judge), args.batch)
    elif args.command == "progress":
        progress(args.note)
    elif args.command == "audit-sample":
        audit_sample()
    elif args.command == "export":
        export()


if __name__ == "__main__":
    main()
