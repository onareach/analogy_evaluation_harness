#!/usr/bin/env python3
"""SLOG (± interleaved FIM) training with full-dev early stopping.

Progress is counted in **semantic updates**. Validation uses teacher-forced
token-weighted loss on the complete SLOG development set (4046 examples).

Stopping rule (identical for both regimes):
  - check every --val-every semantic updates (default 200)
  - improve if relative reduction vs best >= --min-rel-improve (default 0.001)
  - stop after --patience consecutive non-improving checks
  - or at --max-semantic-updates (default 5000) → status capped_not_converged

Does not modify AEH scoring. Writes provenance + history under --out.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

CODE_DIR = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(CODE_DIR))

from aeh import AEH_ROOT  # noqa: E402
from aeh.models import read_config  # noqa: E402
from aeh.slog import SlogCollator, load_split, minibatches  # noqa: E402

import importlib.util

_spec = importlib.util.spec_from_file_location("train_streams", CODE_DIR / "scripts" / "train_streams.py")
_tsm = importlib.util.module_from_spec(_spec)
sys.modules["train_streams"] = _tsm  # required before exec for @dataclass
_spec.loader.exec_module(_tsm)
InstrCollator = _tsm.InstrCollator
load_fim = _tsm.load_fim
load_semantic_tsv = _tsm.load_semantic_tsv
make_batches = _tsm.make_batches
file_sha256 = _tsm.file_sha256

_spec2 = importlib.util.spec_from_file_location("train_slog", CODE_DIR / "scripts" / "train_slog.py")
_ts = importlib.util.module_from_spec(_spec2)
sys.modules["train_slog"] = _ts
_spec2.loader.exec_module(_ts)
Log = _ts.Log
build_optimizer = _ts.build_optimizer
build_scheduler = _ts.build_scheduler
hardware = _ts.hardware
software_versions = _ts.software_versions
train_micro_step = _ts.train_micro_step
optimizer_update = _ts.optimizer_update
dev_loss = _ts.dev_loss


def save_best(out: Path, model, tokenizer, meta: dict) -> Path:
    dest = out / "best"
    tmp = out / "best.partial"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    model.save_pretrained(tmp)
    tokenizer.save_pretrained(tmp)
    (tmp / "best_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    if dest.exists():
        shutil.rmtree(dest)
    tmp.rename(dest)
    return dest


def save_resume(out: Path, model, tokenizer, optimizer, scheduler, state: dict) -> Path:
    dest = out / "resume"
    tmp = out / "resume.partial"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    model.save_pretrained(tmp)
    tokenizer.save_pretrained(tmp)
    torch.save(
        {
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "state": state,
            "rng": {
                "python": random.getstate(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
        },
        tmp / "training_state.pt",
    )
    if dest.exists():
        shutil.rmtree(dest)
    tmp.rename(dest)
    return dest


def next_stream(schedule: str, total_updates_done: int) -> str:
    """Deterministic 4S:1I pattern for interleaved; always S for S_only."""
    if schedule == "S_only":
        return "S"
    # positions 0..3 -> S, position 4 -> I, repeat
    return "I" if (total_updates_done % 5) == 4 else "S"


def main() -> int:
    cfg = read_config()
    sc = cfg.get("slog", {})
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--schedule", required=True, choices=["S_only", "interleaved"])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--semantic-train", type=Path, required=True)
    ap.add_argument("--semantic-dev", type=Path, required=True)
    ap.add_argument("--fim", type=Path)
    ap.add_argument("--model", default="large")
    ap.add_argument("--lr", type=float, default=sc.get("learning_rate", 1e-4))
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--prefix", default=sc.get("prefix", "Translate this sentence into a logical form: "))
    ap.add_argument("--max-source-len-s", type=int, default=sc.get("max_source_len", 64))
    ap.add_argument("--max-target-len-s", type=int, default=sc.get("max_target_len", 512))
    ap.add_argument("--max-source-len-i", type=int, default=512)
    ap.add_argument("--max-target-len-i", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-every", type=int, default=200, help="semantic updates between val checks")
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--min-rel-improve", type=float, default=0.001)
    ap.add_argument("--max-semantic-updates", type=int, default=5000)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--val-batch-size", type=int, default=4)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--max-hours", type=float, default=48.0)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    if args.schedule == "interleaved" and not args.fim:
        ap.error("--fim required for interleaved")

    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    # Already completed?
    done_marker = out / "aeh_provenance.json"
    if done_marker.is_file():
        prov = json.loads(done_marker.read_text(encoding="utf-8"))
        if prov.get("training_complete"):
            print(f"Already complete: {args.run_id}")
            return 0

    log = Log(out / "train_log.txt")
    started = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    spec = cfg["models"][args.model]
    log(f"Initializing from pretrained {spec['repo_id']} @ {spec['revision'][:12]}")
    tokenizer = AutoTokenizer.from_pretrained(spec["repo_id"], revision=spec["revision"])
    model = AutoModelForSeq2SeqLM.from_pretrained(spec["repo_id"], revision=spec["revision"])
    model.to(device).train()
    n_params = sum(p.numel() for p in model.parameters())

    semantic = load_semantic_tsv(args.semantic_train.expanduser())
    # Full published SLOG dev via load_split path override
    dev = load_split("dev", args.semantic_dev.expanduser())
    if len(dev) != 4046:
        raise SystemExit(f"Expected 4046 SLOG dev rows, got {len(dev)}")
    log(f"Semantic train {len(semantic)} from {args.semantic_train}")
    log(f"Semantic DEV (full) {len(dev)} from {args.semantic_dev} sha={file_sha256(args.semantic_dev.expanduser())}")

    fim = []
    if args.schedule == "interleaved":
        fim = load_fim(args.fim.expanduser())
        log(f"FIM {len(fim)} from {args.fim}")

    slog_collator = SlogCollator(tokenizer, args.prefix, args.max_source_len_s, args.max_target_len_s)
    instr_collator = InstrCollator(tokenizer, args.max_source_len_i, args.max_target_len_i) if fim else None

    # Scheduler horizon: enough for max semantic (+ FIM if interleaved)
    max_total = args.max_semantic_updates if args.schedule == "S_only" else int(args.max_semantic_updates * 5 / 4)
    optimizer = build_optimizer(model, args.lr)
    scheduler = build_scheduler(optimizer, args.warmup, max_total, "warmup_constant")
    s_iter = make_batches(semantic, args.batch_size, args.seed, "S")
    i_iter = make_batches(fim, args.batch_size, args.seed, "I") if fim else None

    history = {
        "train": [],
        "validation": [],
        "early_stopping": {
            "val_every_semantic": args.val_every,
            "patience": args.patience,
            "min_rel_improve": args.min_rel_improve,
            "max_semantic_updates": args.max_semantic_updates,
        },
    }
    examples_seen = {"S": 0, "I": 0}
    semantic_updates = 0
    fim_updates = 0
    total_updates = 0
    best_val = float("inf")
    best_semantic_update = 0
    patience_left = args.patience
    stop_reason = None
    train_loss_s_window = []
    train_loss_i_window = []

    # Initial validation (update 0)
    t_val0 = time.time()
    v0 = dev_loss(model, slog_collator, dev, args.val_batch_size, device)
    val0_sec = time.time() - t_val0
    history["validation"].append({
        "semantic_updates": 0,
        "fim_updates": 0,
        "total_updates": 0,
        "dev_loss": round(v0, 6),
        "best_dev_loss": round(v0, 6),
        "patience_remaining": args.patience,
        "improved": True,
        "val_seconds": round(val0_sec, 2),
        "lr": scheduler.get_last_lr()[0],
    })
    best_val = v0
    best_semantic_update = 0
    save_best(out, model, tokenizer, {
        "semantic_updates": 0, "dev_loss": v0, "note": "initial pretrained",
    })
    log(f"val@0 full-dev loss={v0:.6f} ({val0_sec:.1f}s) -> saved as initial best")

    while semantic_updates < args.max_semantic_updates:
        if (time.time() - started) / 3600 > args.max_hours:
            stop_reason = "max_hours"
            log("max-hours reached")
            break

        stream = next_stream(args.schedule, total_updates)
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
        total_updates += 1
        if stream == "S":
            semantic_updates += 1
            train_loss_s_window.append(last_loss)
        else:
            fim_updates += 1
            train_loss_i_window.append(last_loss)

        if total_updates % args.log_every == 0 or total_updates == 1:
            entry = {
                "total_update": total_updates,
                "semantic_updates": semantic_updates,
                "fim_updates": fim_updates,
                "stream": stream,
                "loss": round(last_loss, 5),
                "grad_norm": round(grad_norm, 4),
                "lr": scheduler.get_last_lr()[0],
                "examples_seen": dict(examples_seen),
            }
            history["train"].append(entry)
            log(
                f"upd tot={total_updates} S={semantic_updates} I={fim_updates} "
                f"{stream} loss={last_loss:.4f} gn={grad_norm:.3f}"
            )

        # Validation on semantic milestones
        if stream == "S" and semantic_updates > 0 and semantic_updates % args.val_every == 0:
            t_val = time.time()
            v = dev_loss(model, slog_collator, dev, args.val_batch_size, device)
            val_sec = time.time() - t_val
            rel = (best_val - v) / best_val if best_val > 0 else 0.0
            improved = rel >= args.min_rel_improve
            if improved:
                best_val = v
                best_semantic_update = semantic_updates
                patience_left = args.patience
                save_best(out, model, tokenizer, {
                    "semantic_updates": semantic_updates,
                    "fim_updates": fim_updates,
                    "total_updates": total_updates,
                    "dev_loss": v,
                    "relative_improvement": rel,
                })
                log(f"val@S{semantic_updates} loss={v:.6f} IMPROVED rel={rel:.4f} "
                    f"({val_sec:.1f}s); patience reset; best saved")
            else:
                patience_left -= 1
                log(f"val@S{semantic_updates} loss={v:.6f} no improve (rel={rel:.4f} vs best {best_val:.6f}); "
                    f"patience={patience_left} ({val_sec:.1f}s)")

            mean_s = sum(train_loss_s_window) / max(len(train_loss_s_window), 1)
            mean_i = sum(train_loss_i_window) / max(len(train_loss_i_window), 1) if train_loss_i_window else None
            history["validation"].append({
                "semantic_updates": semantic_updates,
                "fim_updates": fim_updates,
                "total_updates": total_updates,
                "dev_loss": round(v, 6),
                "best_dev_loss": round(best_val, 6),
                "best_semantic_updates": best_semantic_update,
                "relative_vs_best": round(rel, 6),
                "improved": improved,
                "patience_remaining": patience_left,
                "mean_train_loss_S_since_last_val": round(mean_s, 5),
                "mean_train_loss_I_since_last_val": round(mean_i, 5) if mean_i is not None else None,
                "val_seconds": round(val_sec, 2),
                "lr": scheduler.get_last_lr()[0],
                "peak_gpu_memory_mb": round(torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else None,
                "elapsed_hours": round((time.time() - started) / 3600, 3),
            })
            train_loss_s_window.clear()
            train_loss_i_window.clear()
            (out / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
            save_resume(out, model, tokenizer, optimizer, scheduler, {
                "semantic_updates": semantic_updates,
                "fim_updates": fim_updates,
                "total_updates": total_updates,
                "best_val": best_val,
                "best_semantic_update": best_semantic_update,
                "patience_left": patience_left,
                "examples_seen": examples_seen,
                "history": history,
            })

            if patience_left <= 0:
                stop_reason = "early_stopping_patience"
                log(f"Early stopping: {args.patience} non-improving checks after best@S{best_semantic_update}")
                break

    if stop_reason is None:
        if semantic_updates >= args.max_semantic_updates:
            stop_reason = "capped_not_converged"
        else:
            stop_reason = "loop_exit"

    hours = (time.time() - started) / 3600
    # Ensure best exists; copy best -> final selected for eval clarity
    selected = out / "selected"
    if (out / "best").is_dir():
        if selected.exists():
            shutil.rmtree(selected)
        shutil.copytree(out / "best", selected)
    else:
        raise SystemExit("No best checkpoint saved")

    # Drop heavy resume weights after writing provenance if desired — keep resume
    # for crash recovery until orchestrator archives. Keep best/selected.

    provenance = {
        "run_id": args.run_id,
        "experiment_id": "SLOG_FIM_convergence_v1",
        "training_complete": True,
        "stop_reason": stop_reason,
        "training_procedure": {
            "schedule": args.schedule,
            "interleave_pattern": "SSSSI repeating" if args.schedule == "interleaved" else "S_only",
            "streams": {
                "S": {
                    "name": "semantic_parsing_slog_only",
                    "file": str(args.semantic_train),
                    "sha256": file_sha256(args.semantic_train.expanduser()),
                    "records_used": len(semantic),
                    "updates": semantic_updates,
                    "examples_seen": examples_seen["S"],
                    "prefix": args.prefix,
                },
                "I": {
                    "name": "fim_v1_train_pilot_exheld",
                    "file": str(args.fim) if args.fim else None,
                    "sha256": file_sha256(args.fim.expanduser()) if args.fim and args.fim.expanduser().is_file() else None,
                    "records_used": len(fim),
                    "updates": fim_updates,
                    "examples_seen": examples_seen["I"],
                },
            },
            "same_semantic_minibatches_note": (
                "S stream uses seed 42 epoch_order; I updates do not advance S iterator. "
                "S_only and interleaved share the same S minibatch sequence through any shared S-update count."
            ),
            "budget_confound": (
                "Interleaved regime receives additional FIM optimizer updates; "
                "effects may reflect rehearsal and/or extra optimization."
            ),
        },
        "early_stopping": {
            "validation_file": str(args.semantic_dev),
            "validation_sha256": file_sha256(args.semantic_dev.expanduser()),
            "validation_n": len(dev),
            "metric": "teacher_forced_token_weighted_cross_entropy",
            "val_every_semantic_updates": args.val_every,
            "patience_checks": args.patience,
            "min_relative_improvement": args.min_rel_improve,
            "max_semantic_updates": args.max_semantic_updates,
            "best_semantic_updates": best_semantic_update,
            "best_dev_loss": best_val,
            "stop_reason": stop_reason,
            "initial_val_seconds": history["validation"][0]["val_seconds"] if history["validation"] else None,
        },
        "initialized_from": {"type": "pretrained", "repo_id": spec["repo_id"], "revision": spec["revision"]},
        "base_model": {"name": args.model, "repo_id": spec["repo_id"], "revision": spec["revision"],
                       "parameters": n_params},
        "optimizer": {"name": "Adafactor", "lr": args.lr},
        "precision": "fp32",
        "physical_batch_size": args.batch_size,
        "grad_accumulation": args.grad_accum,
        "effective_batch_size": args.batch_size * args.grad_accum,
        "semantic_updates_completed": semantic_updates,
        "fim_updates_completed": fim_updates,
        "total_optimizer_updates": total_updates,
        "seed": args.seed,
        "software": software_versions(),
        "hardware": hardware(),
        "peak_gpu_memory_mb": round(torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else None,
        "wall_clock_hours": round(hours, 3),
        "selected_checkpoint": str(selected),
        "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "historical_label_policy": "Does not assign proposal letters A–F.",
    }
    (out / "aeh_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    (out / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    log(f"DONE {args.run_id}: stop={stop_reason} best@S{best_semantic_update} "
        f"loss={best_val:.6f} S={semantic_updates} I={fim_updates} tot={total_updates} {hours:.2f}h")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
