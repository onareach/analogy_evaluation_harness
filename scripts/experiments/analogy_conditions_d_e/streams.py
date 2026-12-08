"""Pure-Python parts of the interleaved trainer for Conditions D and E1.

Nothing here imports torch, so everything can be unit-tested without a GPU
(tests/test_streams.py).  train_interleaved.py and verify_stream_order.py both
use these functions, so the order of batches that the verification tool reports
is produced by the same code that feeds the trainer.

Streams:  S = SLOG semantic parsing, A = analogy, I = FIM instruction retention.
A pattern such as ("A", "A", "I") says whose turn each optimizer update is; it is
repeated `cycles` times.  Each stream has its own batch generator whose order
depends only on that stream's records and seed: never on the pattern, on the
other streams, or on the global `random` state.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

STREAMS = ("S", "A", "I")
ANSWER_KINDS = ("unique", "reference")
COUNTER_KEYS = ("updates", "micro_batches", "examples", "src_tokens", "tgt_tokens",
                "src_padded_positions", "tgt_padded_positions", "truncated_sources", "truncated_targets")


# --------------------------------------------------------------------------- #
# 1. Pattern, schedule, budget                                                 #
# --------------------------------------------------------------------------- #

def parse_pattern(text: str) -> tuple:
    """'S,S,A,S,S,A,I' -> ('S', 'S', 'A', 'S', 'S', 'A', 'I').  Only S, A and I are
    allowed; any of them may be absent; the pattern may not be empty."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("the pattern is empty; give for example A,A,I")
    parts = [p.strip() for p in text.split(",")]
    bad = sorted({p for p in parts if p not in STREAMS})
    if bad:
        raise ValueError(f"pattern {text!r}: {bad} not allowed; use only {', '.join(STREAMS)} separated by commas")
    return tuple(parts)


def stream_for_update(pattern: tuple, total_updates_done: int) -> str:
    """The stream of the next optimizer update, given how many were already made."""
    if total_updates_done < 0:
        raise ValueError("total_updates_done is negative")
    return pattern[total_updates_done % len(pattern)]


def budget(pattern: tuple, cycles: int) -> dict:
    """Optimizer updates per stream and in total for `cycles` repetitions."""
    if not isinstance(cycles, int) or isinstance(cycles, bool) or cycles < 1:
        raise ValueError("cycles must be a positive whole number")
    out = {s: pattern.count(s) * cycles for s in STREAMS}
    out["total"] = len(pattern) * cycles
    return out


def stream_updates_after(pattern: tuple, total_updates_done: int) -> dict:
    """How many updates each stream has had once `total_updates_done` updates were made."""
    full, rest = divmod(total_updates_done, len(pattern))
    return {s: pattern.count(s) * full + pattern[:rest].count(s) for s in STREAMS}


def lr_factor(total_updates_done: int, pattern_len: int, warmup_cycles: int) -> float:
    """Learning-rate multiplier for the next update.  Linear warm-up counted in
    pattern cycles, then constant: every update of cycle c (from 0) is given
    min(1, (c + 1) / warmup_cycles).  The k-th update of a stream lies in the
    same cycle whatever else the pattern contains (as long as the stream has the
    same number of turns per cycle), so its learning rate is the same in D and
    E1 and does not depend on the total budget."""
    if warmup_cycles <= 0:
        return 1.0
    cycle_index = total_updates_done // pattern_len
    return min(1.0, (cycle_index + 1) / warmup_cycles)


# --------------------------------------------------------------------------- #
# 2. Analogy records                                                           #
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class AnalogyRecord:
    """One analogy example.  `id`, `inputs` and `targets` are the attributes the
    existing InstrCollator reads (it reads only `inputs` and `targets`, so
    nothing else can reach the model).  `source`, `task` and `answer_kind` are
    carried for reporting only."""
    id: str
    inputs: str
    targets: str
    source: str
    task: str
    answer_kind: str


def load_analogy(path, expected_partition: str) -> list:
    """Read an analogy corpus file (JSON Lines).  Raises ValueError for a
    duplicate example_id, an empty input or output, a partition other than
    `expected_partition`, or an answer_kind other than unique / reference."""
    path = Path(path)
    records, seen = [], set()
    with path.open(encoding="utf-8") as fh:
        for number, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            where = f"{path} line {number}"
            try:
                ex = json.loads(line)
            except json.JSONDecodeError as err:
                raise ValueError(f"{where}: not valid JSON ({err})") from None
            if not isinstance(ex, dict):
                raise ValueError(f"{where}: not a JSON object")
            eid = ex.get("example_id")
            if isinstance(eid, int) and not isinstance(eid, bool):
                eid = str(eid)
            if not isinstance(eid, str) or not eid.strip():
                raise ValueError(f"{where}: example_id is missing or empty")
            if eid in seen:
                raise ValueError(f"{where}: duplicate example_id {eid!r}")
            seen.add(eid)
            for field in ("input", "output"):
                if not isinstance(ex.get(field), str) or not ex[field].strip():
                    raise ValueError(f"{where} ({eid}): {field} is missing or empty")
            if ex.get("partition") != expected_partition:
                raise ValueError(f"{where} ({eid}): partition is {ex.get('partition')!r}, "
                                 f"expected {expected_partition!r}")
            if ex.get("answer_kind") not in ANSWER_KINDS:
                raise ValueError(f"{where} ({eid}): answer_kind is {ex.get('answer_kind')!r}, "
                                 f"expected one of {ANSWER_KINDS}")
            records.append(AnalogyRecord(eid, ex["input"], ex["output"],
                                         str(ex.get("source") or "unknown"), str(ex.get("task") or "unknown"),
                                         ex["answer_kind"]))
    if not records:
        raise ValueError(f"{path}: no records")
    return records


def group_key(record) -> str:
    """Reporting group of an analogy record: '<source>/<task>'."""
    return f"{record.source}/{record.task}"


def group_records(records: list) -> dict:
    """Records by reporting group, groups in sorted order, records in file order."""
    groups = {}
    for r in records:
        groups.setdefault(group_key(r), []).append(r)
    return {k: groups[k] for k in sorted(groups)}


# --------------------------------------------------------------------------- #
# 3. Batches                                                                   #
# --------------------------------------------------------------------------- #

def analogy_epoch_order(n: int, epoch: int, seed: int) -> list:
    """Order of the analogy records in one pass.  Uses its own random generator,
    so the global `random` state is neither read nor changed."""
    rng = random.Random(f"analogy-{seed}-{epoch}")
    order = list(range(n))
    rng.shuffle(order)
    return order


def analogy_batches(records: list, batch_size: int, seed: int):
    """Endless generator of analogy minibatches (lists of records).  Pass e is
    shuffled with random.Random(f"analogy-{seed}-{e}"); an incomplete last batch
    of a pass is dropped, as scripts/train_streams.py::make_batches does."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if len(records) < batch_size:
        raise ValueError(f"analogy stream has {len(records)} records, fewer than one batch of {batch_size}")
    records = list(records)

    def generate():
        epoch = 0
        while True:
            order = analogy_epoch_order(len(records), epoch, seed)
            for lo in range(0, len(order) - batch_size + 1, batch_size):
                yield [records[i] for i in order[lo:lo + batch_size]]
            epoch += 1

    return generate()


def make_stream_iterators(pattern: tuple, records: dict, batch_size: int, seed: int, seed_a: int,
                          make_batches) -> dict:
    """One batch generator for each stream of the pattern.  S and I use the
    existing `make_batches` (passed in, because its module imports torch) with
    the seed handling of train_v2.py, so their order is the order Conditions B
    and C had; A uses analogy_batches with its own seed."""
    iterators = {}
    for s in STREAMS:
        if s not in pattern:
            continue
        if len(records[s]) < batch_size:
            raise ValueError(f"stream {s} has {len(records[s])} records, fewer than one batch of {batch_size}")
        if s == "A":
            iterators[s] = analogy_batches(records[s], batch_size, seed_a)
        else:
            iterators[s] = make_batches(records[s], batch_size, seed, s)
    return iterators


def draw_update(iterator, grad_accum: int) -> list:
    """The minibatches of one optimizer update: the next `grad_accum` batches of one stream."""
    return [next(iterator) for _ in range(grad_accum)]


def batch_digest(example_ids) -> str:
    """Short SHA-256 of an ordered list of example ids."""
    text = json.dumps([str(i) for i in example_ids], ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("ascii")).hexdigest()[:16]


def update_digest(batches: list) -> str:
    """Digest of the ordered example ids of all minibatches of one update."""
    return batch_digest([r.id for batch in batches for r in batch])


def walk_schedule(pattern: tuple, cycles: int, iterators: dict, grad_accum: int) -> dict:
    """Follow the schedule without a model: for each stream, the digest of every
    one of its updates, in order, and its counts."""
    out = {s: {"updates": 0, "micro_batches": 0, "examples": 0, "digests": []} for s in STREAMS if s in pattern}
    for total in range(budget(pattern, cycles)["total"]):
        s = stream_for_update(pattern, total)
        batches = draw_update(iterators[s], grad_accum)
        out[s]["updates"] += 1
        out[s]["micro_batches"] += len(batches)
        out[s]["examples"] += sum(len(b) for b in batches)
        out[s]["digests"].append(update_digest(batches))
    return out


# --------------------------------------------------------------------------- #
# 4. Counters                                                                  #
# --------------------------------------------------------------------------- #

def new_counters() -> dict:
    """Exposure counters of one stream."""
    c = {k: 0 for k in COUNTER_KEYS}
    c["seconds"] = 0.0
    c["gpu_peak_mb"] = None
    return c


def epochs_completed(micro_batches: int, n_records: int, batch_size: int) -> dict:
    """Passes over a stream's records after `micro_batches` minibatches."""
    per_epoch = n_records // batch_size
    return {"batches_per_epoch": per_epoch, "epochs_completed": micro_batches // per_epoch,
            "epochs_exact": round(micro_batches / per_epoch, 4)}


# --------------------------------------------------------------------------- #
# 5. Settings, refusals                                                        #
# --------------------------------------------------------------------------- #

def file_sha256(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def settings_hash(settings: dict) -> str:
    """SHA-256 of the settings that define a run (sorted keys, compact JSON)."""
    text = json.dumps(settings, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def resume_problems(saved_run_id, saved_settings, run_id: str, settings: dict) -> list:
    """Reasons why a saved state may not be continued by this command: it must
    belong to the same run id and have exactly the same settings."""
    problems = []
    if saved_run_id != run_id:
        problems.append(f"the saved state belongs to run {saved_run_id!r}, not {run_id!r}")
    if not isinstance(saved_settings, dict):
        problems.append("the saved state records no settings")
    elif settings_hash(saved_settings) != settings_hash(settings):
        for key in sorted(set(saved_settings) | set(settings)):
            if saved_settings.get(key) != settings.get(key):
                problems.append(f"setting {key}: saved {saved_settings.get(key)!r}, now {settings.get(key)!r}")
    return problems


def run_id_problem(run_id: str, smoke: bool):
    """Smoke runs and study runs can never be confused: the names say which is which."""
    is_smoke_name = run_id.startswith("smoke_")
    if is_smoke_name and not smoke:
        return f"run id {run_id!r} begins with smoke_ but --smoke was not given"
    if smoke and not is_smoke_name:
        return f"--smoke was given but run id {run_id!r} does not begin with smoke_"
    return None


def overlap_gate_problems(report, train_sha256: str, val_sha256: str) -> list:
    """Reasons to refuse training, from the overlap report.  Empty list = pass.
    The report must say status 'pass' and 0 prohibited matches, and must have
    been made for exactly the training and validation files given (SHA-256)."""
    if not isinstance(report, dict):
        return ["the overlap report is not a JSON object"]
    problems = []
    if report.get("status") != "pass":
        problems.append(f"report status is {report.get('status')!r}, not 'pass'")
    matches = report.get("prohibited_matches")
    if type(matches) is not int or matches != 0:
        problems.append(f"report prohibited_matches is {matches!r}, not 0")
    files = report.get("corpus_files")
    for name, actual in (("train", train_sha256), ("validation", val_sha256)):
        entry = files.get(name) if isinstance(files, dict) else None
        recorded = entry.get("sha256") if isinstance(entry, dict) else None
        if not isinstance(actual, str) or recorded != actual:
            problems.append(f"report corpus_files.{name}.sha256 is {recorded!r}; "
                            f"the {name} file given to the trainer has {actual!r}")
    return problems


# --------------------------------------------------------------------------- #
# 6. Exact match on generated answers                                          #
# --------------------------------------------------------------------------- #

def normalize_answer(text: str) -> str:
    """Strip and collapse runs of whitespace; nothing else is changed."""
    return " ".join(text.split())


def answers_match(prediction: str, gold: str) -> bool:
    return normalize_answer(prediction) == normalize_answer(gold)


def summarize_generation(rows: list, records: list) -> dict:
    """Exact match per (source, task) group.  `rows` holds one entry
    {'group', 'match'} for every record whose answer_kind is 'unique'; records
    with answer_kind 'reference' are counted as loss-only and never scored."""
    per = {}
    for r in records:
        g = per.setdefault(group_key(r), {"source": r.source, "task": r.task, "unique": 0,
                                          "reference_loss_only": 0, "correct": 0, "scored": 0})
        g["unique" if r.answer_kind == "unique" else "reference_loss_only"] += 1
    for row in rows:
        per[row["group"]]["scored"] += 1
        per[row["group"]]["correct"] += int(bool(row["match"]))
    for key, g in per.items():
        if g["scored"] != g["unique"]:
            raise ValueError(f"group {key}: {g['scored']} predictions for {g['unique']} unique-answer examples")
        del g["scored"]
        g["exact_match"] = g["correct"] / g["unique"] if g["unique"] else None
    n = sum(g["unique"] for g in per.values())
    correct = sum(g["correct"] for g in per.values())
    return {"n_unique": n, "n_reference_loss_only": sum(g["reference_loss_only"] for g in per.values()),
            "correct": correct, "exact_match": correct / n if n else None,
            "per_group": {k: per[k] for k in sorted(per)}}


def is_finite_positive(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0
