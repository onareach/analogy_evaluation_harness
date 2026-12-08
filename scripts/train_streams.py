#!/usr/bin/env python3
"""Train FLAN-T5-large on semantic parsing (S) and/or FIM instruction rehearsal (I).

Schedules (every new ordering-comparison run initializes from the pretrained checkpoint
unless --init-from is given):

    S_only      semantic updates only
    I_only      instruction updates only
    I_then_S    all I updates, then all S updates (saves an intermediate checkpoint)
    S_then_I    all S updates, then all I updates (saves an intermediate checkpoint)
    interleaved fixed, deterministic batch sequence mixing S and I

Reuses the Adafactor / FP32 / effective-batch-16 recipe of scripts/train_slog.py.
Writes aeh_provenance.json that records the *actual* procedure (never hard-codes "B").

Examples:
    python scripts/train_streams.py --schedule I_only --i-updates 75 \\
        --fim ~/aeh/data/fim/v1/fim_v1.jsonl --out ~/aeh/models/fim_pilot/I_only_u75 \\
        --run-id fim_pilot_I_only_u75 --init-from ~/aeh/models/C_cogs_slog_1x

    python scripts/train_streams.py --schedule interleaved --s-updates 300 --i-updates 75 \\
        --semantic-train ~/aeh/data/processed/cogs_and_slog_train.tsv \\
        --fim ~/aeh/data/fim/v1/fim_v1.jsonl --out ~/aeh/models/fim_pilot/interleaved_s300_i75 \\
        --run-id fim_pilot_interleaved_s300_i75
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml

CODE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_DIR))

from aeh import AEH_ROOT                                                      # noqa: E402
from aeh.models import read_config                                            # noqa: E402
from aeh.slog import SlogCollator, SlogRecord, epoch_order                    # noqa: E402
import importlib.util                                                         # noqa: E402
_spec = importlib.util.spec_from_file_location(
    "train_slog", CODE_DIR / "scripts" / "train_slog.py")
_ts = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ts)
Log = _ts.Log
build_optimizer = _ts.build_optimizer
build_scheduler = _ts.build_scheduler
hardware = _ts.hardware
save_checkpoint = _ts.save_checkpoint
software_versions = _ts.software_versions
train_micro_step = _ts.train_micro_step
optimizer_update = _ts.optimizer_update


@dataclass
class InstrRecord:
    id: str
    inputs: str
    targets: str
    task_name: str
    submix: str


class InstrCollator:
    """Teacher-forced batch for Flan-style instruction examples (no extra prefix)."""

    def __init__(self, tokenizer, max_source_len: int, max_target_len: int):
        self.tokenizer = tokenizer
        self.max_source_len = max_source_len
        self.max_target_len = max_target_len
        self.truncated = {"source": 0, "target": 0}

    def __call__(self, records: list[InstrRecord]) -> dict:
        sources = [r.inputs for r in records]
        targets = [r.targets for r in records]
        encoded = self.tokenizer(sources, max_length=self.max_source_len,
                                 truncation=True, padding=True, return_tensors="pt")
        labels = self.tokenizer(text_target=targets, max_length=self.max_target_len,
                                truncation=True, padding=True, return_tensors="pt")["input_ids"]
        labels = labels.clone()
        labels[labels == self.tokenizer.pad_token_id] = -100
        # Length stats without building a second full padded batch (avoids CPU/RAM spikes).
        for src, tgt in zip(sources, targets):
            if len(self.tokenizer(src, add_special_tokens=True)["input_ids"]) > self.max_source_len:
                self.truncated["source"] += 1
            if len(self.tokenizer(text_target=tgt, add_special_tokens=True)["input_ids"]) > self.max_target_len:
                self.truncated["target"] += 1
        return {"input_ids": encoded["input_ids"], "attention_mask": encoded["attention_mask"],
                "labels": torch.as_tensor(labels)}


def load_fim(path: Path, limit: int | None = None) -> list[InstrRecord]:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            ex = json.loads(line)
            rows.append(InstrRecord(ex["id"], ex["inputs"], ex["targets"],
                                    ex.get("task_name", ""), ex.get("submix", "")))
            if limit and len(rows) >= limit:
                break
    return rows


def load_semantic_tsv(path: Path, limit: int | None = None) -> list[SlogRecord]:
    """Load the merged COGS/SLOG training TSV (sentence, LF[, type])."""
    records = []
    with path.open(encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2 or not parts[0].strip() or not parts[1].strip():
                continue
            rtype = parts[2].strip() if len(parts) >= 3 and parts[2].strip() else "unknown"
            records.append(SlogRecord(f"semantic/{i}", "train", parts[0], parts[1], rtype))
            if limit and len(records) >= limit:
                break
    return records


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build_interleaved_schedule(n_s: int, n_i: int, seed: int) -> list[str]:
    """Deterministic sequence of 'S' and 'I' update labels with exact counts."""
    labels = ["S"] * n_s + ["I"] * n_i
    rng = random.Random(seed)
    rng.shuffle(labels)
    return labels


def make_batches(records, batch_size: int, seed: int, stream: str):
    """Infinite cyclic iterator of minibatches with deterministic per-epoch shuffles."""
    if not records:
        raise ValueError(f"no records for stream {stream}")
    epoch = 0
    while True:
        order = epoch_order(len(records), epoch, seed + (0 if stream == "S" else 1_000_003))
        for lo in range(0, len(order), batch_size):
            idx = order[lo:lo + batch_size]
            if len(idx) < batch_size:
                break  # drop partial batch so effective size stays constant
            yield [records[i] for i in idx]
        epoch += 1


@torch.no_grad()
def stream_dev_loss(model, collator, records, batch_size, device) -> float | None:
    if not records:
        return None
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for lo in range(0, min(len(records), 256), batch_size):
        batch = records[lo:lo + batch_size]
        enc = {k: v.to(device) for k, v in collator(batch).items()}
        n_tokens = int((enc["labels"] != -100).sum())
        loss = model(**enc).loss
        total_loss += float(loss) * n_tokens
        total_tokens += n_tokens
    model.train()
    return total_loss / max(total_tokens, 1)


def main() -> int:
    cfg = read_config()
    sc = cfg.get("slog", {})
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--schedule", required=True,
                    choices=["S_only", "I_only", "I_then_S", "S_then_I", "interleaved"])
    ap.add_argument("--model", default="large", help="config.yaml models: name for pretrained init")
    ap.add_argument("--init-from", type=Path,
                    help="optional local checkpoint to continue from (default: pretrained --model)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--run-id", required=True, help="stable identifier written into provenance")
    ap.add_argument("--semantic-train", type=Path,
                    default=Path(os.environ.get("AEH_ROOT", str(AEH_ROOT))) / "data/processed/cogs_and_slog_train.tsv")
    ap.add_argument("--fim", type=Path, help="fim_v1.jsonl")
    ap.add_argument("--s-updates", type=int, default=0)
    ap.add_argument("--i-updates", type=int, default=0)
    ap.add_argument("--prefix", default=sc.get("prefix", "Translate this sentence into a logical form: "))
    ap.add_argument("--lr", type=float, default=sc.get("learning_rate", 1e-4))
    ap.add_argument("--warmup", type=int, default=None, help="default: min(50, total_updates//10)")
    ap.add_argument("--batch-size", type=int, default=sc.get("physical_batch_size", 4))
    ap.add_argument("--grad-accum", type=int, default=sc.get("grad_accumulation", 4))
    ap.add_argument("--max-grad-norm", type=float, default=sc.get("max_grad_norm", 1.0))
    ap.add_argument("--max-source-len-s", type=int, default=sc.get("max_source_len", 64))
    ap.add_argument("--max-target-len-s", type=int, default=sc.get("max_target_len", 512))
    ap.add_argument("--max-source-len-i", type=int, default=512)
    ap.add_argument("--max-target-len-i", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-every", type=int, default=16)
    ap.add_argument("--checkpoint-every", type=int, default=0,
                    help="0 = only scheduled intermediates and final")
    ap.add_argument("--keep-checkpoints", type=int, default=1)
    ap.add_argument("--max-hours", type=float, default=6.0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--limit-s", type=int, help="use first N semantic rows (engineering)")
    ap.add_argument("--limit-i", type=int, help="use first N FIM rows (engineering)")
    args = ap.parse_args()

    if args.schedule in ("S_only", "I_then_S", "S_then_I", "interleaved") and args.s_updates <= 0:
        ap.error("--s-updates must be > 0 for this schedule")
    if args.schedule in ("I_only", "I_then_S", "S_then_I", "interleaved") and args.i_updates <= 0:
        ap.error("--i-updates must be > 0 for this schedule")
    if args.schedule != "S_only" and not args.fim:
        ap.error("--fim is required unless schedule is S_only")

    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out / "train_log.txt")
    started = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    # ---- load model ----------------------------------------------------------
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    spec = cfg["models"][args.model]
    if args.init_from:
        init_path = args.init_from.expanduser()
        log(f"Initializing from local checkpoint {init_path}")
        tokenizer = AutoTokenizer.from_pretrained(init_path)
        model = AutoModelForSeq2SeqLM.from_pretrained(init_path)
        init_desc = {"type": "local_checkpoint", "path": str(init_path),
                     "sha256_weights": file_sha256(init_path / "model.safetensors")
                     if (init_path / "model.safetensors").is_file() else None}
    else:
        log(f"Initializing from pretrained {spec['repo_id']} @ {spec['revision'][:12]}")
        tokenizer = AutoTokenizer.from_pretrained(spec["repo_id"], revision=spec["revision"])
        model = AutoModelForSeq2SeqLM.from_pretrained(spec["repo_id"], revision=spec["revision"])
        init_desc = {"type": "pretrained", "repo_id": spec["repo_id"], "revision": spec["revision"]}
    model.to(device).train()
    n_params = sum(p.numel() for p in model.parameters())

    # ---- data ----------------------------------------------------------------
    semantic, fim = [], []
    needs_s = args.schedule in ("S_only", "I_then_S", "S_then_I", "interleaved")
    needs_i = args.schedule in ("I_only", "I_then_S", "S_then_I", "interleaved")
    if needs_s:
        semantic = load_semantic_tsv(args.semantic_train.expanduser(), args.limit_s)
        log(f"Semantic train: {len(semantic)} rows from {args.semantic_train}")
    if needs_i:
        fim = load_fim(args.fim.expanduser(), args.limit_i)
        log(f"FIM: {len(fim)} rows from {args.fim}")

    slog_collator = SlogCollator(tokenizer, args.prefix, args.max_source_len_s, args.max_target_len_s)
    instr_collator = InstrCollator(tokenizer, args.max_source_len_i, args.max_target_len_i)

    # ---- schedule of updates -------------------------------------------------
    if args.schedule == "S_only":
        plan = ["S"] * args.s_updates
    elif args.schedule == "I_only":
        plan = ["I"] * args.i_updates
    elif args.schedule == "I_then_S":
        plan = ["I"] * args.i_updates + ["S"] * args.s_updates
    elif args.schedule == "S_then_I":
        plan = ["S"] * args.s_updates + ["I"] * args.i_updates
    else:
        plan = build_interleaved_schedule(args.s_updates, args.i_updates, args.seed)
    total_updates = len(plan)
    warmup = args.warmup if args.warmup is not None else min(50, max(1, total_updates // 10))
    (out / "batch_schedule.json").write_text(
        json.dumps({"schedule": args.schedule, "seed": args.seed, "updates": plan}, indent=1) + "\n",
        encoding="utf-8")
    log(f"Schedule {args.schedule}: {total_updates} updates "
        f"(S={plan.count('S')}, I={plan.count('I')}); warmup {warmup}; "
        f"effective batch {args.batch_size * args.grad_accum}")

    optimizer = build_optimizer(model, args.lr)
    scheduler = build_scheduler(optimizer, warmup, total_updates, "warmup_constant")
    s_iter = make_batches(semantic, args.batch_size, args.seed, "S") if semantic else None
    i_iter = make_batches(fim, args.batch_size, args.seed, "I") if fim else None

    history = {"train": [], "phase_markers": [], "dev": []}
    examples_seen = {"S": 0, "I": 0}
    intermediate_path = None
    switch_at = None
    if args.schedule == "I_then_S":
        switch_at = args.i_updates
    elif args.schedule == "S_then_I":
        switch_at = args.s_updates

    for update_i, stream in enumerate(plan, start=1):
        if (time.time() - started) / 3600 > args.max_hours:
            log("max-hours reached; stopping")
            break
        collator = slog_collator if stream == "S" else instr_collator
        it = s_iter if stream == "S" else i_iter
        pending = 0
        last_loss = 0.0
        while pending < args.grad_accum:
            batch = next(it)
            enc = {k: v.to(device) for k, v in collator(batch).items()}
            last_loss = train_micro_step(model, enc, args.grad_accum)
            examples_seen[stream] += len(batch)
            pending += 1
        grad_norm = optimizer_update(model, optimizer, scheduler, args.max_grad_norm)

        if update_i % args.log_every == 0 or update_i == 1 or update_i == total_updates:
            entry = {"update": update_i, "stream": stream, "loss": round(last_loss, 5),
                     "grad_norm": round(grad_norm, 4),
                     "lr": scheduler.get_last_lr()[0],
                     "examples_seen": dict(examples_seen)}
            history["train"].append(entry)
            log(f"upd {update_i}/{total_updates} {stream} loss={last_loss:.4f} "
                f"gn={grad_norm:.3f} lr={scheduler.get_last_lr()[0]:.2e}")

        # Intermediate checkpoint at the phase switch for sequential schedules.
        if switch_at is not None and update_i == switch_at:
            tag = f"intermediate_after_{'I' if args.schedule == 'I_then_S' else 'S'}"
            intermediate_path = out / tag
            if intermediate_path.exists():
                shutil.rmtree(intermediate_path)
            intermediate_path.mkdir(parents=True)
            model.save_pretrained(intermediate_path)
            tokenizer.save_pretrained(intermediate_path)
            history["phase_markers"].append({"update": update_i, "saved": str(intermediate_path)})
            log(f"saved intermediate checkpoint at update {update_i} -> {intermediate_path}")

        if args.checkpoint_every and update_i % args.checkpoint_every == 0:
            state = {"update": update_i, "examples_seen": examples_seen, "history": history}
            save_checkpoint(out, f"step-{update_i:05d}", model, tokenizer, optimizer, scheduler,
                            state, args.keep_checkpoints)

    hours = (time.time() - started) / 3600
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)

    # Drop heavy training checkpoints under out/checkpoints if any remain (disk).
    ckpt_dir = out / "checkpoints"
    if ckpt_dir.is_dir():
        shutil.rmtree(ckpt_dir)

    # Label the semantic stream from the path so alternate corpora (e.g. SLOG-only
    # vs COGS/SLOG 1×) are distinguishable in provenance without hard-coding a letter.
    semantic_name = "semantic_parsing"
    sem_path_s = str(args.semantic_train)
    if "cogs_and_slog_train_100" in sem_path_s:
        semantic_name = "semantic_parsing_cogs_slog_100x"
    elif "cogs_and_slog_train" in sem_path_s:
        semantic_name = "semantic_parsing_cogs_slog_1x"
    elif "/slog/" in sem_path_s or sem_path_s.endswith("cogs_LF/train.tsv"):
        semantic_name = "semantic_parsing_slog_only"

    provenance = {
        "run_id": args.run_id,
        "training_procedure": {
            "schedule": args.schedule,
            "streams": {
                "S": {"name": semantic_name,
                      "file": str(args.semantic_train),
                      "sha256": file_sha256(args.semantic_train.expanduser()) if args.semantic_train.expanduser().is_file() else None,
                      "records_used": len(semantic),
                      "updates": plan.count("S"),
                      "examples_seen": examples_seen["S"],
                      "prefix": args.prefix},
                "I": {"name": "fim_v1_train_pilot_exheld",
                      "file": str(args.fim) if args.fim else None,
                      "sha256": file_sha256(args.fim.expanduser()) if args.fim and args.fim.expanduser().is_file() else None,
                      "records_used": len(fim),
                      "updates": plan.count("I"),
                      "examples_seen": examples_seen["I"]},
            },
            "batch_schedule_file": str(out / "batch_schedule.json"),
            # Same seed + same semantic file => S minibatch order matches across
            # S_only and interleaved (I updates do not advance the S iterator).
            "same_semantic_minibatches_across_fim_regimes": True,
            "same_examples_across_orderings": True,
        },
        "initialized_from": init_desc,
        "base_model": {"name": args.model, "repo_id": spec["repo_id"], "revision": spec["revision"],
                       "tokenizer_revision": spec["revision"], "parameters": n_params},
        "revision": spec["revision"],
        "optimizer": {"name": "Adafactor (transformers.optimization)", "lr": args.lr,
                      "relative_step": False, "scale_parameter": False, "warmup_init": False},
        "schedule": {"kind": "warmup_constant", "warmup_updates": warmup},
        "precision": "fp32",
        "physical_batch_size": args.batch_size,
        "grad_accumulation": args.grad_accum,
        "effective_batch_size": args.batch_size * args.grad_accum,
        "max_grad_norm": args.max_grad_norm,
        "max_source_len_s": args.max_source_len_s, "max_target_len_s": args.max_target_len_s,
        "max_source_len_i": args.max_source_len_i, "max_target_len_i": args.max_target_len_i,
        "truncated_sequences": {"S": slog_collator.truncated, "I": instr_collator.truncated},
        "optimizer_updates": update_i,
        "planned_updates": total_updates,
        "completed_updates": update_i,
        "seed": args.seed,
        "software": software_versions(),
        "hardware": hardware(),
        "peak_gpu_memory_mb": round(torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else None,
        "wall_clock_hours": round(hours, 3),
        "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_code": {
            "note": "instance code folder is not a git checkout; script path recorded",
            "script": str(Path(__file__).resolve()),
        },
        "historical_label_policy": "This provenance records the actual training procedure. "
                                   "It does not assign the historical condition letter B.",
        "intermediate_checkpoint": str(intermediate_path) if intermediate_path else None,
    }
    (out / "aeh_provenance.json").write_text(json.dumps(provenance, indent=1) + "\n", encoding="utf-8")
    (out / "history.json").write_text(json.dumps(history, indent=1) + "\n", encoding="utf-8")
    log(f"final: {update_i} updates in {hours:.2f} h; wrote model and provenance to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
