#!/usr/bin/env python3
"""Condition B: fine-tune FLAN-T5 to translate SLOG sentences into logical forms.

This is the ENG 617A Assignment 3 program (docs/SLOG_project.py, one teacher-
forced update of FLAN-T5-base on one SLOG example) extended into a complete,
resumable training run.  The correspondence, function by function:

    classroom program                  here
    ---------------------------------  ------------------------------------------------
    load_training_example(path, row)   aeh.slog.load_split(): every record, same validity check
    preprocess_example(...)            aeh.slog.SlogCollator: same tokenizer call for a batch,
                                       same "-100 masks target padding" rule
    train_one_step(model, batch, lr)   train_micro_step() + optimizer_update(): the same
                                       forward / finite-loss check / backward / clip to 1.0 /
                                       finite-gradient check / step, except that the loss of
                                       several minibatches is accumulated before one update
                                       and the optimizer object persists for the whole run
    main()                             main(): same seed (42), same device choice, same FP32,
                                       plus the loop, dev loss, checkpoints, resume, logging

What changed and why:
  * Model: google/flan-t5-large (783M) at the revision pinned in config.yaml,
    the study's primary model; the classroom used flan-t5-base.
  * Optimizer: Adafactor (transformers.optimization) with a fixed learning rate
    instead of AdamW.  AdamW keeps two full-size moment tensors per parameter
    (about 6 GB for large on top of weights and gradients) and did not fit on the
    T4 (dev_logs/2026-11-12.md); Adafactor stores factored second moments and
    peaked at 6.4 GB in the probe.  relative_step/scale_parameter/warmup_init
    are off so the learning rate is exactly the one we set.
  * Effective batch 16 = physical batch 4 x 4 accumulation steps (the T4 fits 4;
    the course notebook's recipe used 16).  One optimizer update = 16 examples.
  * Learning-rate schedule: linear warm-up over 50 updates, then constant 1e-4.
  * Precision stays FP32 (FP16 gave non-finite losses on the T4).

Usage (on the instance, inside tmux; see scripts/train_condition_b.sh):
    python scripts/train_slog.py                         # settings from config.yaml slog:
    python scripts/train_slog.py --resume                # continue from the latest checkpoint
    python scripts/train_slog.py --model small --limit-train 64 --max-updates 20 \
        --out /tmp/slog_smoke --dev-subset 16 --eval-every 10 --checkpoint-every 10   # engineering test

Outputs under --out (default $AEH_ROOT/models/B_slog):
    config.json, model.safetensors, tokenizer files    final model, loadable by aeh.models.load_model
    aeh_provenance.json        base revision, data commit and hashes, every setting, counts, versions, hardware
    history.json               training loss per logged step, dev loss per evaluation, checkpoint list
    train_log.txt              everything printed
    checkpoints/step-NNNNN/    resumable: model + tokenizer + training_state.pt (optimizer, scheduler, RNG,
                               position); the last 2 are kept
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml

CODE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_DIR))

from aeh import AEH_ROOT, MANIFEST_PATH, MODELS_DIR            # noqa: E402
from aeh.models import read_config                              # noqa: E402
from aeh.slog import (SlogCollator, epoch_order, fixed_subset,  # noqa: E402
                      load_split, minibatches)


# --------------------------------------------------------------------------- #
# 1. One training step, in two parts                                           #
# --------------------------------------------------------------------------- #

def train_micro_step(model, batch: dict, accumulation_steps: int) -> float:
    """Forward and backward pass for one minibatch (first half of the classroom
    train_one_step()).  The loss is divided by the number of accumulation steps
    so that the gradient after `accumulation_steps` minibatches equals the
    gradient of one batch of `accumulation_steps x physical batch` examples."""
    model.train()
    # Full FP32: FP16 caused non-finite losses in the Colab / T4 tests.
    loss = model(**batch).loss
    if not torch.isfinite(loss).item():
        raise RuntimeError(f"Non-finite loss before the backward pass: {loss.item()}")
    (loss / accumulation_steps).backward()
    return float(loss.detach().cpu())


def optimizer_update(model, optimizer, scheduler, max_grad_norm: float) -> float:
    """Clip, check, and apply one optimizer update (second half of the classroom
    train_one_step()).  Returns the pre-clipping global gradient norm."""
    # Clip the global gradient norm to limit unusually large parameter updates.
    # Check for non-finite gradients before updating.
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
    if not torch.isfinite(grad_norm).item():
        optimizer.zero_grad(set_to_none=True)
        raise RuntimeError("Non-finite gradients; optimizer step was not performed")
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    return float(grad_norm)


def build_optimizer(model, learning_rate: float):
    """Adafactor with an explicit, fixed learning rate (see module docstring)."""
    from transformers.optimization import Adafactor
    return Adafactor(model.parameters(), lr=learning_rate,
                     relative_step=False, scale_parameter=False, warmup_init=False)


def build_scheduler(optimizer, warmup_updates: int, total_updates: int, kind: str):
    """warmup_constant: 0 -> lr over `warmup_updates`, then lr.
       warmup_linear:   same warm-up, then linear decay to 0 at `total_updates`."""
    def factor(update: int) -> float:
        if warmup_updates > 0 and update < warmup_updates:
            return (update + 1) / warmup_updates
        if kind == "warmup_linear":
            remaining = max(total_updates - warmup_updates, 1)
            return max(0.0, (total_updates - update) / remaining)
        return 1.0
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


# --------------------------------------------------------------------------- #
# 2. Development loss                                                          #
# --------------------------------------------------------------------------- #

@torch.no_grad()
def dev_loss(model, collator, records, batch_size: int, device) -> float:
    """Mean per-token cross-entropy over a fixed set of dev records (teacher
    forced, no generation).  Weighted by target tokens so the result does not
    depend on how the records are batched."""
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for batch in minibatches(records, batch_size):
        enc = {k: v.to(device) for k, v in collator(batch).items()}
        n_tokens = int((enc["labels"] != -100).sum())
        loss = model(**enc).loss
        total_loss += float(loss) * n_tokens
        total_tokens += n_tokens
    model.train()
    return total_loss / max(total_tokens, 1)


# --------------------------------------------------------------------------- #
# 3. Checkpoints                                                               #
# --------------------------------------------------------------------------- #

def save_checkpoint(out: Path, tag: str, model, tokenizer, optimizer, scheduler, state: dict, keep: int):
    folder = out / "checkpoints" / tag
    tmp = out / "checkpoints" / f"{tag}.partial"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    model.save_pretrained(tmp)
    tokenizer.save_pretrained(tmp)
    torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "state": state,
                "rng": {"python": random.getstate(), "torch": torch.get_rng_state(),
                        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}},
               tmp / "training_state.pt")
    if folder.exists():
        shutil.rmtree(folder)
    tmp.rename(folder)
    # keep only the most recent `keep` checkpoints
    existing = sorted(p for p in (out / "checkpoints").iterdir() if p.is_dir() and p.name.startswith("step-"))
    for old in existing[:-keep]:
        shutil.rmtree(old)
    return folder


def latest_checkpoint(out: Path) -> Path | None:
    folder = out / "checkpoints"
    if not folder.is_dir():
        return None
    steps = sorted(p for p in folder.iterdir() if p.is_dir() and p.name.startswith("step-"))
    return steps[-1] if steps else None


# --------------------------------------------------------------------------- #
# 4. Main                                                                      #
# --------------------------------------------------------------------------- #

class Log:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = path.open("a", encoding="utf-8")

    def __call__(self, msg: str):
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        self.fh.write(line + "\n")
        self.fh.flush()


def software_versions() -> dict:
    import transformers
    return {"python": platform.python_version(), "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda": torch.version.cuda if torch.cuda.is_available() else None}


def hardware() -> dict:
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        return {"gpu": p.name, "gpu_memory_mb": round(p.total_memory / 2**20), "host": platform.node()}
    return {"gpu": None, "host": platform.node()}


def data_provenance(train_file: Path | None) -> dict:
    """What the manifest says about the SLOG files (commit, hashes); or the path
    of an override file for smoke tests."""
    if train_file is not None:
        return {"note": "override file, not the manifest source", "train_file": str(train_file)}
    if MANIFEST_PATH.is_file():
        src = json.loads(MANIFEST_PATH.read_text()).get("sources", {}).get("slog")
        if src:
            return {"repo": src.get("repo"), "revision": src.get("revision"), "url": src.get("url"),
                    "files": {k: {"sha256": v.get("sha256"), "rows": v.get("rows")}
                              for k, v in src.get("files", {}).items()}}
    return {"note": "slog not in MANIFEST.json"}


def main() -> int:
    cfg = read_config()
    sc = cfg.get("slog", {})
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=sc.get("base_model", "large"), help="short name in config.yaml models:")
    ap.add_argument("--out", type=Path, default=MODELS_DIR / "B_slog")
    ap.add_argument("--train-file", type=Path, help="override the manifest train file (engineering tests)")
    ap.add_argument("--dev-file", type=Path, help="override the manifest dev file")
    ap.add_argument("--limit-train", type=int, help="use only the first N training records (engineering tests)")
    ap.add_argument("--prefix", default=sc.get("prefix"))
    ap.add_argument("--lr", type=float, default=sc.get("learning_rate", 1e-4))
    ap.add_argument("--warmup", type=int, default=sc.get("warmup_updates", 50))
    ap.add_argument("--schedule", default=sc.get("schedule", "warmup_constant"),
                    choices=["warmup_constant", "warmup_linear"])
    ap.add_argument("--batch-size", type=int, default=sc.get("physical_batch_size", 4))
    ap.add_argument("--grad-accum", type=int, default=sc.get("grad_accumulation", 4))
    ap.add_argument("--max-grad-norm", type=float, default=sc.get("max_grad_norm", 1.0))
    ap.add_argument("--epochs", type=float, default=sc.get("epochs", 1))
    ap.add_argument("--max-updates", type=int, help="stop after this many optimizer updates (overrides --epochs)")
    ap.add_argument("--max-source-len", type=int, default=sc.get("max_source_len", 64))
    ap.add_argument("--max-target-len", type=int, default=sc.get("max_target_len", 512))
    ap.add_argument("--dev-subset", type=int, default=sc.get("dev_subset", 512))
    ap.add_argument("--eval-every", type=int, default=sc.get("eval_every_updates", 128))
    ap.add_argument("--checkpoint-every", type=int, default=sc.get("checkpoint_every_updates", 512))
    ap.add_argument("--keep-checkpoints", type=int, default=2)
    ap.add_argument("--log-every", type=int, default=16, help="optimizer updates between loss lines")
    ap.add_argument("--seed", type=int, default=sc.get("seed", 42))
    ap.add_argument("--max-hours", type=float, default=sc.get("max_hours", 6))
    ap.add_argument("--resume", action="store_true", help="continue from the latest checkpoint under --out")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    if not math.isfinite(args.lr) or args.lr <= 0:
        ap.error("--lr must be a finite positive number")
    if not args.prefix:
        ap.error("no prefix: set slog.prefix in config.yaml or pass --prefix")

    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out / "train_log.txt")
    started = time.time()

    # Seed PyTorch's random operations (dropout) and Python's (data order).
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    spec = cfg["models"][args.model]
    log(f"== train_slog.py started {datetime.now(timezone.utc).isoformat(timespec='seconds')}")
    log(f"Device: {device} | Model: {spec['repo_id']} @ {spec['revision'][:12]} | Precision: FP32")
    log(f"Hardware: {hardware()} | Software: {software_versions()}")

    # ---- data -------------------------------------------------------------
    train = load_split("train", args.train_file, args.limit_train)
    dev_all = load_split("dev", args.dev_file)
    dev = fixed_subset(dev_all, args.dev_subset, args.seed)
    log(f"Training records: {len(train)} | dev records for periodic loss: {len(dev)} (fixed sample, seed {args.seed})")
    log(f"Prefix: {args.prefix!r}")
    log(f"First training example: {train[0].sentence!r} -> {train[0].logical_form!r}")

    updates_per_epoch = math.ceil(len(train) / (args.batch_size * args.grad_accum))
    total_updates = args.max_updates or math.ceil(args.epochs * updates_per_epoch)
    log(f"Physical batch {args.batch_size} x accumulation {args.grad_accum} = effective batch "
        f"{args.batch_size * args.grad_accum}; {updates_per_epoch} updates per epoch; "
        f"planned {total_updates} updates ({total_updates / updates_per_epoch:.2f} epochs)")

    # ---- model, optimizer, schedule -----------------------------------------
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    resume_from = latest_checkpoint(out) if args.resume else None
    load_from = str(resume_from) if resume_from else spec["repo_id"]
    load_kwargs = {} if resume_from else {"revision": spec["revision"]}
    tokenizer = AutoTokenizer.from_pretrained(load_from, **load_kwargs)
    model = AutoModelForSeq2SeqLM.from_pretrained(load_from, dtype=torch.float32, **load_kwargs).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"Loaded {'checkpoint ' + str(resume_from) if resume_from else 'pretrained weights'}: "
        f"{n_params / 1e6:.0f}M parameters")

    collator = SlogCollator(tokenizer, args.prefix, args.max_source_len, args.max_target_len)
    optimizer = build_optimizer(model, args.lr)
    scheduler = build_scheduler(optimizer, args.warmup, total_updates, args.schedule)

    state = {"update": 0, "epoch": 0, "micro_index": 0, "examples_seen": 0,
             "history": {"train": [], "dev": [], "checkpoints": [], "lr": []}}
    if resume_from:
        ts = torch.load(resume_from / "training_state.pt", map_location="cpu", weights_only=False)
        optimizer.load_state_dict(ts["optimizer"])
        scheduler.load_state_dict(ts["scheduler"])
        state = ts["state"]
        random.setstate(ts["rng"]["python"])
        torch.set_rng_state(ts["rng"]["torch"])
        if ts["rng"]["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(ts["rng"]["cuda"])
        log(f"Resumed at update {state['update']}, epoch {state['epoch']}, minibatch {state['micro_index']}")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    # ---- initial dev loss ---------------------------------------------------
    if state["update"] == 0:
        d0 = dev_loss(model, collator, dev, args.batch_size, device)
        state["history"]["dev"].append({"update": 0, "dev_loss": round(d0, 5)})
        log(f"update 0  dev loss {d0:.4f} (untrained starting point)")

    # ---- training loop ----------------------------------------------------------
    stop_reason = "planned updates reached"
    running, running_n = 0.0, 0
    pending_micro = 0                       # minibatches accumulated since the last update
    t_last = time.time()
    try:
        while state["update"] < total_updates:
            order = epoch_order(len(train), state["epoch"], args.seed)
            batches = list(minibatches(train, args.batch_size, order))
            while state["micro_index"] < len(batches) and state["update"] < total_updates:
                batch = batches[state["micro_index"]]
                enc = {k: v.to(device) for k, v in collator(batch).items()}
                loss = train_micro_step(model, enc, args.grad_accum)
                running += loss
                running_n += 1
                state["micro_index"] += 1
                state["examples_seen"] += len(batch)
                pending_micro += 1
                if pending_micro == args.grad_accum or state["micro_index"] == len(batches):
                    grad_norm = optimizer_update(model, optimizer, scheduler, args.max_grad_norm)
                    pending_micro = 0
                    state["update"] += 1
                    u = state["update"]
                    if u % args.log_every == 0 or u == 1:
                        mean_loss = running / max(running_n, 1)
                        running, running_n = 0.0, 0
                        now = time.time()
                        rate = args.log_every / max(now - t_last, 1e-6) if u > 1 else 0.0
                        t_last = now
                        eta_h = (total_updates - u) / rate / 3600 if rate else float("nan")
                        mem = f" | peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MB" if torch.cuda.is_available() else ""
                        state["history"]["train"].append({"update": u, "loss": round(mean_loss, 5),
                                                          "grad_norm": round(grad_norm, 4),
                                                          "lr": scheduler.get_last_lr()[0]})
                        log(f"update {u:>5}/{total_updates}  loss {mean_loss:.4f}  grad {grad_norm:.3f}  "
                            f"lr {scheduler.get_last_lr()[0]:.2e}  {rate * 60:.1f} upd/min  ETA {eta_h:.2f} h{mem}")
                    if u % args.eval_every == 0 or u == total_updates:
                        d = dev_loss(model, collator, dev, args.batch_size, device)
                        state["history"]["dev"].append({"update": u, "dev_loss": round(d, 5)})
                        log(f"update {u:>5}  dev loss {d:.4f}")
                    if u % args.checkpoint_every == 0 and u < total_updates:
                        folder = save_checkpoint(out, f"step-{u:05d}", model, tokenizer, optimizer, scheduler,
                                                 state, args.keep_checkpoints)
                        state["history"]["checkpoints"].append({"update": u, "path": str(folder)})
                        log(f"checkpoint saved: {folder}")
                    if (time.time() - started) / 3600 > args.max_hours:
                        stop_reason = f"wall-clock guard ({args.max_hours} h) reached"
                        raise KeyboardInterrupt
            if state["micro_index"] >= len(batches):
                state["epoch"] += 1
                state["micro_index"] = 0
    except KeyboardInterrupt:
        if stop_reason == "planned updates reached":
            stop_reason = "interrupted"
        # Rewind to the last completed optimizer update so that no minibatch is
        # half-counted: gradients accumulated since then are discarded here and
        # recomputed on resume.
        if pending_micro:
            lost = batches[state["micro_index"] - pending_micro:state["micro_index"]]
            state["examples_seen"] -= sum(len(b) for b in lost)
            state["micro_index"] -= pending_micro
            optimizer.zero_grad(set_to_none=True)
        folder = save_checkpoint(out, f"step-{state['update']:05d}", model, tokenizer, optimizer, scheduler,
                                 state, args.keep_checkpoints)
        state["history"]["checkpoints"].append({"update": state["update"], "path": str(folder)})
        log(f"stopped: {stop_reason}; resumable checkpoint saved at {folder}; rerun with --resume")
        (out / "history.json").write_text(json.dumps(state["history"], indent=1))
        return 3
    except torch.cuda.OutOfMemoryError:
        log("CUDA out of memory.  Lower --batch-size and raise --grad-accum to keep the effective batch, "
            "or lower --max-target-len; see the module docstring.")
        return 2

    # ---- final export ----------------------------------------------------------
    hours = (time.time() - started) / 3600
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    final_dev = dev_loss(model, collator, dev_all, args.batch_size * 2, device)
    state["history"]["dev"].append({"update": state["update"], "dev_loss_full": round(final_dev, 5)})
    log(f"final: {state['update']} updates, {state['examples_seen']} examples seen "
        f"({state['examples_seen'] / len(train):.2f} epochs), {hours:.2f} h; dev loss on all {len(dev_all)} "
        f"dev records {final_dev:.4f}; truncated sequences {collator.truncated}")
    provenance = {
        "condition": "B",
        "task": "SLOG semantic parsing (English sentence -> COGS-style logical form)",
        "base_model": {"name": args.model, "repo_id": spec["repo_id"], "revision": spec["revision"],
                       "tokenizer_revision": spec["revision"], "parameters": n_params},
        "revision": spec["revision"],              # read by aeh.models.resolve for result provenance
        "data": data_provenance(args.train_file),
        "train_file": str(args.train_file or "data/raw/slog/data/cogs_LF/train.tsv"),
        "dev_file": str(args.dev_file or "data/raw/slog/data/cogs_LF/dev.tsv"),
        "prefix": args.prefix,
        "optimizer": {"name": "Adafactor (transformers.optimization)", "lr": args.lr,
                      "relative_step": False, "scale_parameter": False, "warmup_init": False},
        "schedule": {"kind": args.schedule, "warmup_updates": args.warmup},
        "precision": "fp32",
        "physical_batch_size": args.batch_size, "grad_accumulation": args.grad_accum,
        "effective_batch_size": args.batch_size * args.grad_accum,
        "max_grad_norm": args.max_grad_norm,
        "max_source_len": args.max_source_len, "max_target_len": args.max_target_len,
        "truncated_sequences": collator.truncated,
        "training_records": len(train), "examples_seen": state["examples_seen"],
        "epochs_completed": round(state["examples_seen"] / len(train), 4),
        "optimizer_updates": state["update"], "planned_updates": total_updates,
        "stop_reason": stop_reason,
        "checkpoint_selection": "final checkpoint (last update); periodic dev losses in history.json",
        "dev_subset_for_monitoring": len(dev), "final_dev_loss_full_dev_set": round(final_dev, 5),
        "seed": args.seed,
        "software": software_versions(), "hardware": hardware(),
        "peak_gpu_memory_mb": round(torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else None,
        "wall_clock_hours": round(hours, 3),
        "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "lineage": "extends docs/SLOG_project.py (ENG 617A Assignment 3); see scripts/train_slog.py docstring",
    }
    (out / "aeh_provenance.json").write_text(json.dumps(provenance, indent=1))
    (out / "history.json").write_text(json.dumps(state["history"], indent=1))
    log(f"model, tokenizer, aeh_provenance.json and history.json written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
