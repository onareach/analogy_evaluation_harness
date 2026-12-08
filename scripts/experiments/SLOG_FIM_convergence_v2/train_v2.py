#!/usr/bin/env python3
"""SLOG (± interleaved FIM) training for SLOG_FIM_convergence_v2.

Derived from the trainer that actually ran SLOG_FIM_convergence_v1 on EC2
(scripts/experiments/SLOG_FIM_convergence_v1/train_with_early_stopping.py,
sha256 1ebc86cc74a8...).  Unchanged from that trainer: model, Adafactor settings,
warm-up-then-constant learning rate, FP32, batch 2 x 8 accumulation, gradient
clipping, the SSSSI interleaving pattern, the order of training examples, the
full-development-set loss every --val-every semantic updates, and the
early-stopping rule.  The helper functions are imported from the same
scripts/train_slog.py and scripts/train_streams.py.

Added in v2:
  * --resume-from: continue from a saved resume folder (the v1 format or this
    script's own).  Restores weights (SHA-256 checked), Adafactor state, scheduler
    state, Python / CPU / CUDA random states, counters, both data-stream
    positions, best-validation state and patience.  The development loss is
    recomputed and must match the recorded value before any update is made.
  * --auto-resume: continue this run's own resume folder after an interruption.
  * --save-at: full resumable checkpoints at chosen semantic-update counts.
  * --extra-val-at: monitoring metrics (SLOG development exact match and
    micro-F1 on a fixed subset; FIM held-out loss and exact match).  Random
    states are saved and restored around them; they never affect selection.
  * updates.jsonl: one line per optimizer update (stream, loss, gradient norm
    before clipping, whether clipped, learning rate applied).
  * A non-finite loss or gradient stops the run cleanly and keeps the logs.
  * Experiment id, seed and learning rate are recorded from the arguments.

Progress is counted in semantic (SLOG) updates, as in v1.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import random
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
CODE_DIR = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, str(HERE))

from aeh.models import read_config  # noqa: E402
from aeh.slog import SlogCollator, load_split  # noqa: E402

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

STATE_FORMAT = "SLOG_FIM_convergence_v2/1"
EXIT_RESTORE_FAILED = 4
EXIT_DEBUG_STOP = 9


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def rng_snapshot() -> dict:
    return {
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def rng_restore(snapshot: dict) -> None:
    random.setstate(snapshot["python"])
    torch.set_rng_state(snapshot["torch"])
    if snapshot.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(snapshot["cuda"])


def save_checkpoint(dest: Path, model, tokenizer, meta: dict, training: dict | None = None,
                    verify=None) -> dict:
    """Write weights, tokenizer, optional training state and checkpoint_meta.json
    to `dest` (through a .partial folder, then rename).  Returns the metadata
    including the SHA-256 of the files written.  `verify(folder)` is called on the
    complete .partial folder before it is given its final name."""
    tmp = dest.with_name(dest.name + ".partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    model.save_pretrained(tmp)
    tokenizer.save_pretrained(tmp)
    meta = dict(meta)
    if training is not None:
        torch.save(training, tmp / "training_state.pt")
        meta["training_state_sha256"] = file_sha256(tmp / "training_state.pt")
        meta["training_state_bytes"] = (tmp / "training_state.pt").stat().st_size
        meta["resumable"] = True
    else:
        meta["resumable"] = False
    meta["weights_sha256"] = file_sha256(tmp / "model.safetensors")
    meta["weights_bytes"] = (tmp / "model.safetensors").stat().st_size
    meta["created_utc"] = utc_now()
    write_json(tmp / "checkpoint_meta.json", meta)
    if verify is not None:
        verify(tmp)
    if dest.exists():
        shutil.rmtree(dest)
    tmp.rename(dest)
    return meta


def verify_saved_checkpoint(folder: Path, model, expected: dict) -> None:
    """Read a freshly written checkpoint back from disk and compare it with the live training state.
    Raises RuntimeError on any difference."""
    from safetensors import safe_open

    live = model.state_dict()
    with safe_open(str(folder / "model.safetensors"), framework="pt", device="cpu") as fh:
        keys = list(fh.keys())
        if len(keys) < len(list(model.parameters())):
            raise RuntimeError(f"saved weights hold {len(keys)} tensors, fewer than the model's parameters")
        for key in keys:
            if key not in live:
                raise RuntimeError(f"saved tensor {key} is not a model tensor")
            saved = fh.get_tensor(key)
            if tuple(saved.shape) != tuple(live[key].shape):
                raise RuntimeError(f"saved tensor {key} has the wrong shape")
            if not torch.equal(saved, live[key].detach().cpu()):
                raise RuntimeError(f"saved tensor {key} differs from the model in memory")
    payload = torch.load(folder / "training_state.pt", map_location="cpu", weights_only=False)
    st = payload["state"]
    for key, value in expected.items():
        if st.get(key) != value:
            raise RuntimeError(f"saved training state {key}={st.get(key)!r}, expected {value!r}")
    steps = {int(s["step"]) for s in payload["optimizer"]["state"].values() if s}
    if steps != {expected["total_updates"]}:
        raise RuntimeError(f"saved optimizer steps {sorted(steps)} do not equal {expected['total_updates']}")
    if any(payload["rng"].get(k) is None for k in ("python", "torch")):
        raise RuntimeError("saved random states are incomplete")
    meta = json.loads((folder / "checkpoint_meta.json").read_text(encoding="utf-8"))
    if file_sha256(folder / "model.safetensors") != meta["weights_sha256"] \
            or file_sha256(folder / "training_state.pt") != meta["training_state_sha256"]:
        raise RuntimeError("files on disk do not match the hashes in checkpoint_meta.json")


def own_resumable_states(ckpt_root: Path) -> list:
    """This run's saved states that can be resumed, newest first: (total updates, folder).  The rolling
    resume folder is preferred over a kept checkpoint at the same update count."""
    found = []
    folders = [ckpt_root / "resume"] + sorted(ckpt_root.glob("ckpt_S[0-9]*"))
    for rank, folder in enumerate(folders):
        if folder.name.endswith((".partial", ".download")):
            continue
        meta_file = folder / "checkpoint_meta.json"
        if not (meta_file.is_file() and (folder / "training_state.pt").is_file()
                and (folder / "model.safetensors").is_file()):
            continue
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        found.append((int(meta["total_updates"]), -rank, folder))
    found.sort(reverse=True)
    return [(total, folder) for total, _, folder in found]


def restore_newest_from_s3(s3_run: str, ckpt_root: Path) -> dict | None:
    """Download this run's newest verified kept checkpoint from S3 (used when the local checkpoint disk
    was erased).  Every downloaded file is checked against the SHA-256 in the archive record."""
    listing = subprocess.run(["aws", "s3", "ls", s3_run], capture_output=True, text=True)
    names = sorted((l.split()[-1].rstrip("/") for l in listing.stdout.splitlines()
                    if l.strip().startswith("PRE ckpt_S")), reverse=True)
    for name in names:
        got = subprocess.run(["aws", "s3", "cp", f"{s3_run}{name}/ARCHIVE_VERIFIED.json", "-", "--only-show-errors"],
                             capture_output=True, text=True)
        if got.returncode != 0:
            continue
        record = json.loads(got.stdout)
        files = {e["file"]: e["sha256"] for e in record.get("files", [])}
        if not record.get("verified") or "training_state.pt" not in files or "model.safetensors" not in files:
            continue
        tmp = ckpt_root / (name + ".download")
        if tmp.exists():
            shutil.rmtree(tmp)
        print(f"No local saved state; downloading {s3_run}{name}/ ...", flush=True)
        if subprocess.run(["aws", "s3", "sync", f"{s3_run}{name}/", str(tmp), "--only-show-errors"]).returncode != 0:
            continue
        bad = [f for f, sha in files.items() if not (tmp / f).is_file() or file_sha256(tmp / f) != sha]
        if bad:
            print(f"  downloaded files do not match the archive record: {bad}; not used", flush=True)
            continue
        final = ckpt_root / name
        if final.exists():                       # an incomplete local folder: keep it aside, never delete
            final.rename(ckpt_root / f"{name}.incomplete-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}")
        tmp.rename(final)
        return {"s3_source": f"{s3_run}{name}/", "checkpoint": name, "files_verified": len(files),
                "archive_verified_utc": record.get("verified_utc"), "downloaded_utc": utc_now()}
    return None


def next_stream(schedule: str, total_updates_done: int) -> str:
    """Deterministic 4S:1I pattern for interleaved; always S for S_only."""
    if schedule == "S_only":
        return "S"
    # positions 0..3 -> S, position 4 -> I, repeat
    return "I" if (total_updates_done % 5) == 4 else "S"


def window_stats(win: dict) -> dict | None:
    if not win["grad_norm"]:
        return None
    return {
        "updates": len(win["grad_norm"]),
        "clipped": int(sum(win["clipped"])),
        "clipped_fraction": round(sum(win["clipped"]) / len(win["clipped"]), 4),
        "grad_norm_mean": round(statistics.fmean(win["grad_norm"]), 4),
        "grad_norm_median": round(statistics.median(win["grad_norm"]), 4),
        "grad_norm_max": round(max(win["grad_norm"]), 4),
        "loss_mean_all_microbatches": round(statistics.fmean(win["loss_mean"]), 6),
    }


def new_window() -> dict:
    return {"loss_last": [], "loss_mean": [], "grad_norm": [], "clipped": []}


def main() -> int:
    cfg = read_config()
    sc = cfg.get("slog", {})
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # ---- arguments of the v1 trainer (same names, same defaults) ----
    ap.add_argument("--schedule", required=True, choices=["S_only", "interleaved"])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out", type=Path, required=True, help="run folder for logs, history and provenance")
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
    # ---- added in v2 ----
    ap.add_argument("--experiment-id", default="SLOG_FIM_convergence_v2")
    ap.add_argument("--ckpt-dir", type=Path, help="folder for weight checkpoints (default: --out)")
    ap.add_argument("--resume-from", type=Path, help="resume folder of a parent run (weights + training_state.pt)")
    ap.add_argument("--resume-weights-sha256", help="expected SHA-256 of the parent resume weights")
    ap.add_argument("--resume-state-sha256", help="expected SHA-256 of the parent training_state.pt")
    ap.add_argument("--parent-run", help="label of the parent run, e.g. <experiment>/<run>")
    ap.add_argument("--parent-best-note", help="where the parent's best checkpoint is kept")
    ap.add_argument("--resume-tolerance", type=float, default=1e-3,
                    help="largest relative difference allowed between recorded and recomputed dev loss")
    ap.add_argument("--restore-test-only", action="store_true",
                    help="restore, recompute the dev loss, write restore_report.json and exit")
    ap.add_argument("--auto-resume", action="store_true", help="continue this run's own resume folder if present")
    ap.add_argument("--save-at", type=int, nargs="*", default=[], help="semantic updates at which to keep a checkpoint")
    ap.add_argument("--extra-val-at", type=int, nargs="*", default=[], help="semantic updates for monitoring metrics")
    ap.add_argument("--dev-subset-ids", type=Path, help="JSON file with the fixed development-subset ids")
    ap.add_argument("--fim-heldout", type=Path, help="held-out FIM items (monitoring only)")
    ap.add_argument("--no-early-stop", action="store_true",
                    help="record when the early-stopping rule is met but train to the cap (screening runs)")
    ap.add_argument("--s3-prefix", help="if given, archive each --save-at checkpoint to this S3 prefix when written")
    ap.add_argument("--policy-note", help="reason recorded when the early-stopping policy differs from the saved state")
    ap.add_argument("--smoke", action="store_true", help="engineering test; never a study run")
    ap.add_argument("--dev-limit", type=int, help="smoke tests only: first N development rows")
    ap.add_argument("--extra-val-limit", type=int, help="smoke tests only: first N items of the development subset")
    ap.add_argument("--debug-stop-after-val", type=int, help="smoke tests only: exit after the resume save at this count")
    args = ap.parse_args()

    if args.schedule == "interleaved" and not args.fim:
        ap.error("--fim required for interleaved")
    if (args.dev_limit or args.extra_val_limit or args.debug_stop_after_val) and not args.smoke:
        ap.error("--dev-limit / --extra-val-limit / --debug-stop-after-val need --smoke")
    if args.extra_val_at and not args.dev_subset_ids:
        ap.error("--extra-val-at needs --dev-subset-ids")
    save_at = set(args.save_at)
    extra_val_at = set(args.extra_val_at)

    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    ckpt_root = (args.ckpt_dir or args.out).expanduser()
    ckpt_root.mkdir(parents=True, exist_ok=True)
    # Already completed?
    done_marker = out / "aeh_provenance.json"
    if done_marker.is_file() and not args.restore_test_only:
        prov = json.loads(done_marker.read_text(encoding="utf-8"))
        if prov.get("training_complete"):
            print(f"Already complete: {args.run_id}")
            return 0

    # Where to start from: this run's own newest saved state (the rolling resume folder or a kept
    # checkpoint), else the newest verified checkpoint of this run on S3, else the parent run, else pretrained.
    resume_dir, resume_kind, restored_from_s3 = None, None, None
    if not args.restore_test_only:
        own = own_resumable_states(ckpt_root)
        if own and not args.auto_resume:
            raise SystemExit(f"{own[0][1]} already holds a resume state; pass --auto-resume to continue it")
        if not own and args.auto_resume and args.s3_prefix:
            restored_from_s3 = restore_newest_from_s3(
                f"{args.s3_prefix.rstrip('/')}/models/{args.run_id}/", ckpt_root)
            own = own_resumable_states(ckpt_root)
        if own:
            resume_dir, resume_kind = own[0][1], "self"
    if resume_dir is None and args.resume_from:
        resume_dir, resume_kind = args.resume_from.expanduser(), "parent"

    updates_path = out / "updates.jsonl"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if updates_path.exists() and resume_kind != "self" and not args.restore_test_only:
        # An earlier attempt that stopped before its first resume save: keep its log aside.
        updates_path.rename(out / f"updates.aborted-{stamp}.jsonl")

    log = Log(out / "train_log.txt")
    started = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    spec = cfg["models"][args.model]
    tokenizer = AutoTokenizer.from_pretrained(spec["repo_id"], revision=spec["revision"])
    restore = None
    if resume_dir is None:
        log(f"Initializing from pretrained {spec['repo_id']} @ {spec['revision'][:12]}")
        model = AutoModelForSeq2SeqLM.from_pretrained(spec["repo_id"], revision=spec["revision"])
    else:
        weights_file = resume_dir / "model.safetensors"
        state_file = resume_dir / "training_state.pt"
        for f in (weights_file, state_file):
            if not f.is_file():
                raise SystemExit(f"Resume file missing: {f}")
        meta_file = resume_dir / "checkpoint_meta.json"
        saved_meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.is_file() else {}
        expected_w = args.resume_weights_sha256 if resume_kind == "parent" else saved_meta.get("weights_sha256")
        expected_s = args.resume_state_sha256 if resume_kind == "parent" else saved_meta.get("training_state_sha256")
        if not expected_w:
            raise SystemExit("No expected SHA-256 for the resume weights (--resume-weights-sha256)")
        actual_w = file_sha256(weights_file)
        actual_s = file_sha256(state_file)
        restore = {
            "run_id": args.run_id, "resume_dir": str(resume_dir), "resume_kind": resume_kind,
            "parent_run": args.parent_run, "checked_utc": utc_now(),
            "weights_sha256_expected": expected_w, "weights_sha256_actual": actual_w,
            "training_state_sha256_expected": expected_s, "training_state_sha256_actual": actual_s,
            "checks": {"weights_sha256": actual_w == expected_w,
                       "training_state_sha256": (actual_s == expected_s) if expected_s else None},
        }
        log(f"Resuming ({resume_kind}) from {resume_dir}")
        log(f"  weights sha256 {actual_w} expected {expected_w} -> "
            f"{'OK' if actual_w == expected_w else 'MISMATCH'}")
        if actual_w != expected_w or (expected_s and actual_s != expected_s):
            restore["passed"] = False
            restore["failure"] = "checksum mismatch"
            write_json(out / "restore_report.json", restore)
            log("RESTORE FAILED: checksum mismatch; no training performed")
            return EXIT_RESTORE_FAILED
        model = AutoModelForSeq2SeqLM.from_pretrained(str(resume_dir))
    model.to(device).train()
    n_params = sum(p.numel() for p in model.parameters())

    semantic = load_semantic_tsv(args.semantic_train.expanduser())
    # Full published SLOG dev via load_split path override
    dev = load_split("dev", args.semantic_dev.expanduser())
    if len(dev) != 4046:
        raise SystemExit(f"Expected 4046 SLOG dev rows, got {len(dev)}")
    dev_all = dev
    if args.dev_limit:
        dev = dev[:args.dev_limit]
    dev_sha = file_sha256(args.semantic_dev.expanduser())
    log(f"Semantic train {len(semantic)} from {args.semantic_train}")
    log(f"Semantic DEV {len(dev)} of {len(dev_all)} from {args.semantic_dev} sha={dev_sha}")

    fim = []
    if args.schedule == "interleaved":
        fim = load_fim(args.fim.expanduser())
        log(f"FIM {len(fim)} from {args.fim}")

    dev_subset = None
    if args.dev_subset_ids:
        import v2_metrics
        dev_subset = v2_metrics.load_dev_subset(dev_all, args.dev_subset_ids.expanduser())
        if args.extra_val_limit:
            dev_subset = dev_subset[:args.extra_val_limit]
        log(f"Monitoring: development subset {len(dev_subset)} items; FIM held-out "
            f"{args.fim_heldout if args.fim_heldout else 'not used'}")

    slog_collator = SlogCollator(tokenizer, args.prefix, args.max_source_len_s, args.max_target_len_s)
    instr_collator = InstrCollator(tokenizer, args.max_source_len_i, args.max_target_len_i) if fim else None

    # Scheduler horizon: enough for max semantic (+ FIM if interleaved).  Not used by warmup_constant.
    max_total = args.max_semantic_updates if args.schedule == "S_only" else int(args.max_semantic_updates * 5 / 4)
    optimizer = build_optimizer(model, args.lr)
    scheduler = build_scheduler(optimizer, args.warmup, max_total, "warmup_constant")
    s_iter = make_batches(semantic, args.batch_size, args.seed, "S")
    i_iter = make_batches(fim, args.batch_size, args.seed, "I") if fim else None

    settings = {
        "schedule": args.schedule, "seed": args.seed, "lr": args.lr, "batch_size": args.batch_size,
        "grad_accum": args.grad_accum, "max_grad_norm": args.max_grad_norm, "warmup": args.warmup,
        "prefix": args.prefix, "max_source_len_s": args.max_source_len_s, "max_target_len_s": args.max_target_len_s,
        "max_source_len_i": args.max_source_len_i, "max_target_len_i": args.max_target_len_i,
        "val_every": args.val_every, "patience": args.patience, "min_rel_improve": args.min_rel_improve,
        "val_batch_size": args.val_batch_size, "dev_limit": args.dev_limit,
        "semantic_train_sha256": file_sha256(args.semantic_train.expanduser()),
        "semantic_dev_sha256": dev_sha,
        "fim_sha256": file_sha256(args.fim.expanduser()) if fim else None,
        "base_model": f"{spec['repo_id']}@{spec['revision']}",
    }

    history = {
        "train": [],
        "validation": [],
        "early_stopping": {
            "val_every_semantic": args.val_every,
            "patience": args.patience,
            "min_rel_improve": args.min_rel_improve,
            "max_semantic_updates": args.max_semantic_updates,
            "enforced": not args.no_early_stop,
        },
        "milestones": [],
        "extra_validation": [],
        "resume_events": [],
        "policy_changes": [],
        "checkpoint_schedule": {"save_at_semantic_updates": sorted(save_at), "s3_prefix": args.s3_prefix},
    }
    examples_seen = {"S": 0, "I": 0}
    semantic_updates = 0
    fim_updates = 0
    total_updates = 0
    best_val = float("inf")
    best_semantic_update = 0
    patience_left = args.patience
    stop_reason = None
    windows = {"S": new_window(), "I": new_window()}
    prior_hours = 0.0
    early_stop_first_met = None
    last_dev_loss = None
    checkpoints = {}
    best_location = None
    ck_file = out / "checkpoints.json"
    trainer_sha = file_sha256(Path(__file__).resolve())

    def elapsed_hours() -> float:
        return prior_hours + (time.time() - started) / 3600

    def ckpt_meta(kind: str, dev_value) -> dict:
        return {
            "experiment_id": args.experiment_id, "run_id": args.run_id, "parent_run": args.parent_run,
            "kind": kind, "schedule": args.schedule, "seed": args.seed, "learning_rate": args.lr,
            "semantic_updates": semantic_updates, "fim_updates": fim_updates, "total_updates": total_updates,
            "dev_loss": dev_value, "base_model": {"repo_id": spec["repo_id"], "revision": spec["revision"]},
            "trainer_sha256": trainer_sha, "smoke": bool(args.smoke),
            "early_stopping_enforced": not args.no_early_stop,
            "max_semantic_updates": args.max_semantic_updates,
            "best_semantic_updates": best_semantic_update, "best_dev_loss": best_val,
            "patience_remaining": patience_left,
        }

    def training_payload(dev_value) -> dict:
        return {
            "format": STATE_FORMAT,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "state": {
                "semantic_updates": semantic_updates,
                "fim_updates": fim_updates,
                "total_updates": total_updates,
                "best_val": best_val,
                "best_semantic_update": best_semantic_update,
                "patience_left": patience_left,
                "examples_seen": dict(examples_seen),
                "history": history,
                "stream_batches": {k: v // args.batch_size for k, v in examples_seen.items()},
                "windows": windows,
                "dev_loss_at_save": dev_value,
                "elapsed_hours": elapsed_hours(),
                "early_stop_first_met": early_stop_first_met,
                "best_location": best_location,
                "settings": settings,
            },
            "rng": rng_snapshot(),
        }

    def record_checkpoint(name: str, folder: Path, meta: dict) -> None:
        checkpoints[name] = {"dir": str(folder), **{k: meta[k] for k in (
            "kind", "semantic_updates", "fim_updates", "total_updates", "dev_loss", "weights_sha256",
            "weights_bytes", "resumable", "created_utc")}}
        write_json(ck_file, checkpoints)

    def save_best(dev_value, extra: dict) -> None:
        nonlocal best_location
        dest = ckpt_root / "best"
        meta = save_checkpoint(dest, model, tokenizer, {**ckpt_meta("best", dev_value), **extra})
        write_json(dest / "best_meta.json", {"semantic_updates": semantic_updates, "fim_updates": fim_updates,
                                              "total_updates": total_updates, "dev_loss": dev_value, **extra})
        best_location = str(dest)
        record_checkpoint("best", dest, meta)

    def save_resume(dev_value) -> None:
        dest = ckpt_root / "resume"
        meta = save_checkpoint(dest, model, tokenizer, ckpt_meta("resume", dev_value), training_payload(dev_value))
        record_checkpoint("resume", dest, meta)

    manifest_file = out / "checkpoint_manifest.json"

    def archive_kept(folder: Path, name: str, meta: dict) -> bool:
        """Upload one kept checkpoint to its own S3 location and verify it there (archive_run.py)."""
        s3_run = f"{args.s3_prefix.rstrip('/')}/models/{args.run_id}/"
        cmd = [sys.executable, str(HERE / "archive_run.py"), "dir", "--dir", str(folder),
               "--s3-dest", f"{s3_run}{name}/", "--immutable", "--name", name,
               "--manifest", str(manifest_file), "--manifest-s3", f"{s3_run}checkpoint_manifest.json",
               "--expect", f"experiment_id={args.experiment_id}", f"run_id={args.run_id}",
               f"seed={args.seed}", f"learning_rate={args.lr}", f"semantic_updates={meta['semantic_updates']}",
               f"weights_sha256={meta['weights_sha256']}"]
        t0 = time.time()
        try:
            rc = subprocess.run(cmd).returncode
        except OSError as err:
            rc = f"could not start: {err}"
        log(f"archive {name}: "
            + (f"verified on S3 at {s3_run}{name}/" if rc == 0
               else f"NOT verified (exit {rc}); the local copy is kept and the run's archive job will retry")
            + f" ({time.time() - t0:.0f}s)")
        return rc == 0

    def archived_names() -> dict:
        if not manifest_file.is_file():
            return {}
        entries = json.loads(manifest_file.read_text(encoding="utf-8")).get("checkpoints", {})
        return {k: v for k, v in entries.items() if v.get("verified")}

    def save_milestone(dev_value) -> None:
        name = f"ckpt_S{semantic_updates:05d}"
        dest = ckpt_root / name
        if (dest / "checkpoint_meta.json").is_file():
            # Never replace a kept checkpoint (this count was reached before an interruption).
            meta = json.loads((dest / "checkpoint_meta.json").read_text(encoding="utf-8"))
            log(f"milestone checkpoint {name} already exists (weights sha256 {meta['weights_sha256'][:12]}...); kept")
        else:
            counters = {"semantic_updates": semantic_updates, "fim_updates": fim_updates,
                        "total_updates": total_updates}
            try:
                meta = save_checkpoint(dest, model, tokenizer, ckpt_meta("milestone", dev_value),
                                       training_payload(dev_value),
                                       verify=lambda folder: verify_saved_checkpoint(folder, model, counters))
            except (RuntimeError, OSError) as err:
                log(f"milestone checkpoint {name} NOT saved: {err}; training continues")
                history.setdefault("checkpoint_problems", []).append(
                    {"utc": utc_now(), "checkpoint": name, "error": str(err)})
                return
            record_checkpoint(name, dest, meta)
            log(f"milestone checkpoint {name} saved and read back (weights sha256 {meta['weights_sha256'][:12]}...)")
        if not args.s3_prefix:
            return
        if name not in archived_names():
            archive_kept(dest, name, meta)
        # Keep a copy of the best-validation checkpoint on S3 too, under a name that states its update count.
        best_dir = ckpt_root / "best"
        if (best_dir / "checkpoint_meta.json").is_file():
            best_meta = json.loads((best_dir / "checkpoint_meta.json").read_text(encoding="utf-8"))
            best_name = f"best_S{best_meta['semantic_updates']:05d}"
            if best_name not in archived_names():
                archive_kept(best_dir, best_name, best_meta)

    def run_extra_validation() -> None:
        if any(e["semantic_updates"] == semantic_updates for e in history["extra_validation"]):
            return
        import v2_metrics
        snapshot = rng_snapshot()
        res = v2_metrics.extra_validation(
            model, tokenizer, device, prefix=args.prefix, dev_subset=dev_subset,
            fim_heldout=args.fim_heldout.expanduser() if args.fim_heldout else None,
            out_dir=out / "extra_val" / f"S{semantic_updates:05d}")
        model.train()
        rng_restore(snapshot)
        entry = {"semantic_updates": semantic_updates, "fim_updates": fim_updates, "total_updates": total_updates,
                 "dev_loss": last_dev_loss, "elapsed_hours": round(elapsed_hours(), 3), **res}
        history["extra_validation"].append(entry)
        write_json(out / "history.json", history)
        d = res["slog_dev_subset"]
        f = res.get("fim_heldout")
        log(f"extra-val@S{semantic_updates} dev-subset EM {d['exact_match_correct']}/{d['n']} "
            f"micro-F1 {d['micro_f1']:.4f}"
            + (f"; FIM held-out loss {f['loss']:.4f} EM {f['exact_match_correct']}/{f['n']}" if f else "")
            + f" ({res['seconds']:.0f}s)")

    # ------------------------------------------------------------------ #
    # Start: restore a saved state, or begin from the pretrained model     #
    # ------------------------------------------------------------------ #
    if resume_dir is not None:
        payload = torch.load(resume_dir / "training_state.pt", map_location="cpu", weights_only=False)
        st = payload["state"]
        optimizer.load_state_dict(payload["optimizer"])
        scheduler.load_state_dict(payload["scheduler"])

        semantic_updates = int(st["semantic_updates"])
        fim_updates = int(st["fim_updates"])
        total_updates = int(st["total_updates"])
        best_val = float(st["best_val"])
        best_semantic_update = int(st["best_semantic_update"])
        patience_left = int(st["patience_left"])
        examples_seen = {k: int(v) for k, v in st["examples_seen"].items()}
        saved_history = st["history"]
        for key, value in history.items():
            saved_history.setdefault(key, value)
        history = saved_history
        # Record a change of the early-stopping policy or of the update cap explicitly.
        es = history["early_stopping"]
        was_enforced = es.get("enforced", True)
        if was_enforced != (not args.no_early_stop) or es.get("max_semantic_updates") != args.max_semantic_updates:
            history["policy_changes"].append({
                "utc": utc_now(), "at_semantic_updates": semantic_updates, "at_total_updates": total_updates,
                "early_stopping_enforced": {"before": was_enforced, "after": not args.no_early_stop},
                "max_semantic_updates": {"before": es.get("max_semantic_updates"), "after": args.max_semantic_updates},
                "patience_remaining_at_change": patience_left,
                "best_at_change": {"semantic_updates": best_semantic_update, "dev_loss": best_val},
                "note": args.policy_note,
            })
        es["enforced"] = not args.no_early_stop
        es["max_semantic_updates"] = args.max_semantic_updates
        history["checkpoint_schedule"] = {"save_at_semantic_updates": sorted(save_at),
                                          "s3_prefix": args.s3_prefix}
        if st.get("windows"):
            windows = st["windows"]
        early_stop_first_met = st.get("early_stop_first_met")
        prior_hours = float(st.get("elapsed_hours") or (history["validation"][-1].get("elapsed_hours") or 0.0))
        if resume_kind == "self":
            best_location = st.get("best_location")
            if ck_file.is_file():
                checkpoints.update(json.loads(ck_file.read_text(encoding="utf-8")))
            # Local folders that no longer exist (for example after the checkpoint disk was erased).
            lost = [n for n, c in checkpoints.items() if not (Path(c["dir"]) / "checkpoint_meta.json").is_file()]
            for n in lost:
                history.setdefault("lost_local_checkpoints", []).append(
                    {"utc": utc_now(), "name": n, **{k: checkpoints[n][k] for k in ("semantic_updates", "weights_sha256")}})
                del checkpoints[n]
            for folder in sorted(ckpt_root.glob("ckpt_S[0-9]*")):
                mf = folder / "checkpoint_meta.json"
                if folder.name not in checkpoints and mf.is_file() and not folder.name.endswith((".partial", ".download")):
                    m = json.loads(mf.read_text(encoding="utf-8"))
                    checkpoints[folder.name] = {"dir": str(folder), **{k: m.get(k) for k in (
                        "kind", "semantic_updates", "fim_updates", "total_updates", "dev_loss", "weights_sha256",
                        "weights_bytes", "resumable", "created_utc")}}
            if best_location and str(best_location).startswith("/") and not Path(best_location).is_dir():
                best_location = f"lost with the local checkpoint disk (was {best_location}); see checkpoint_manifest.json"
        else:
            best_location = args.parent_best_note or f"parent run {args.parent_run}: best checkpoint"

        checks = restore["checks"]
        params = list(model.parameters())
        states = [optimizer.state.get(p) for p in params]
        checks["optimizer_state_entries"] = sum(s is not None and len(s) > 0 for s in states)
        checks["model_parameter_tensors"] = len(params)
        checks["optimizer_state_complete"] = checks["optimizer_state_entries"] == len(params)
        steps = sorted({int(s["step"]) for s in states if s})
        checks["optimizer_steps"] = steps
        checks["optimizer_steps_match_total_updates"] = steps == [total_updates]
        shapes_ok = True
        for p, s in zip(params, states):
            if not s:
                shapes_ok = False
            elif "exp_avg_sq" in s:
                shapes_ok &= tuple(s["exp_avg_sq"].shape) == tuple(p.shape)
            else:
                shapes_ok &= (tuple(s["exp_avg_sq_row"].shape) == tuple(p.shape[:-1])
                              and tuple(s["exp_avg_sq_col"].shape) == tuple(p.shape[:-2] + p.shape[-1:]))
        checks["optimizer_state_shapes_match_parameters"] = bool(shapes_ok)
        checks["scheduler_last_epoch"] = scheduler.last_epoch
        checks["scheduler_matches_total_updates"] = scheduler.last_epoch == total_updates
        checks["learning_rate_restored"] = optimizer.param_groups[0]["lr"]
        checks["base_learning_rate"] = list(scheduler.base_lrs)
        expected_lr = args.lr * (min(total_updates + 1, args.warmup) / args.warmup if args.warmup > 0 else 1.0)
        checks["learning_rate_matches_argument"] = (
            abs(scheduler.base_lrs[0] - args.lr) <= 1e-12 * max(args.lr, 1.0)
            and abs(optimizer.param_groups[0]["lr"] - expected_lr) <= 1e-9 * max(expected_lr, 1e-12))
        # data-stream positions
        batches = st.get("stream_batches") or {k: v // args.batch_size for k, v in examples_seen.items()}
        checks["stream_batches_consumed"] = dict(batches)
        checks["stream_positions_consistent"] = (
            all(examples_seen[k] == batches[k] * args.batch_size for k in batches)
            and batches["S"] == semantic_updates * args.grad_accum
            and batches.get("I", 0) == fim_updates * args.grad_accum)
        if args.schedule == "interleaved":
            checks["interleave_position_consistent"] = (
                fim_updates == total_updates // 5 and semantic_updates + fim_updates == total_updates)
        else:
            checks["interleave_position_consistent"] = fim_updates == 0 and semantic_updates == total_updates
        checks["next_stream"] = next_stream(args.schedule, total_updates)
        saved_settings = st.get("settings")
        if saved_settings is not None:
            diff = {k: [saved_settings.get(k), settings[k]] for k in settings if saved_settings.get(k) != settings[k]}
            checks["settings_identical"] = not diff
            checks["settings_differences"] = diff
        else:  # v1 state: only the early-stopping settings were stored
            es = history["early_stopping"]
            checks["settings_identical"] = (
                es["val_every_semantic"] == args.val_every and es["patience"] == args.patience
                and es["min_rel_improve"] == args.min_rel_improve)
            checks["settings_note"] = ("v1 state stores only the early-stopping settings; data hashes are "
                                       "checked by the queue preflight, learning rate by the scheduler state")
        for _ in range(batches["S"]):
            next(s_iter)
        for _ in range(batches.get("I", 0)):
            next(i_iter)

        # The recorded development loss must be reproduced before any update.
        expected = st.get("dev_loss_at_save")
        source = "state.dev_loss_at_save"
        if expected is None:
            last = history["validation"][-1]
            checks["history_ends_at_resume_point"] = last["semantic_updates"] == semantic_updates
            expected = last["dev_loss"]
            source = "history.validation[-1].dev_loss (recorded to 6 decimals)"
        t0 = time.time()
        recomputed = dev_loss(model, slog_collator, dev, args.val_batch_size, device)
        tolerance = max(args.resume_tolerance * abs(expected), 6e-7)
        checks["dev_loss_reproduced"] = abs(recomputed - expected) <= tolerance
        restore.update({
            "semantic_updates": semantic_updates, "fim_updates": fim_updates, "total_updates": total_updates,
            "best_val": best_val, "best_semantic_update": best_semantic_update, "patience_left": patience_left,
            "examples_seen": examples_seen,
            "dev_loss_expected": expected, "dev_loss_expected_source": source,
            "dev_loss_recomputed": recomputed, "dev_loss_abs_difference": abs(recomputed - expected),
            "dev_loss_tolerance": tolerance, "dev_rows": len(dev), "dev_loss_seconds": round(time.time() - t0, 1),
            "rng_states_present": {k: payload["rng"].get(k) is not None for k in ("python", "torch", "cuda")},
        })
        required = ["weights_sha256", "optimizer_state_complete", "optimizer_steps_match_total_updates",
                    "optimizer_state_shapes_match_parameters", "scheduler_matches_total_updates",
                    "learning_rate_matches_argument", "stream_positions_consistent",
                    "interleave_position_consistent", "settings_identical", "dev_loss_reproduced"]
        if "history_ends_at_resume_point" in checks:
            required.append("history_ends_at_resume_point")
        failed = [k for k in required if checks.get(k) is not True]
        if not all(restore["rng_states_present"].values()) and device.type == "cuda":
            failed.append("rng_states_present")
        restore["passed"] = not failed
        restore["failed_checks"] = failed
        restore["restored_from_s3"] = restored_from_s3
        restore["early_stopping_enforced"] = not args.no_early_stop
        write_json(out / "restore_report.json", restore)
        if not args.restore_test_only:     # keep every restoration report, not only the latest
            write_json(out / f"restore_report.S{semantic_updates:05d}.{stamp}.json", restore)
        log(f"restore check: dev loss recomputed {recomputed:.9f}, recorded {expected} "
            f"(|diff| {abs(recomputed - expected):.2e}, tolerance {tolerance:.2e}); "
            f"S={semantic_updates} I={fim_updates} tot={total_updates} best {best_val:.6f}@S{best_semantic_update} "
            f"patience={patience_left} lr={optimizer.param_groups[0]['lr']}")
        if failed:
            log(f"RESTORE FAILED: {failed}; no training performed")
            return EXIT_RESTORE_FAILED
        log("RESTORE VERIFIED")
        if args.restore_test_only:
            return 0
        last_dev_loss = recomputed

        if resume_kind == "self" and updates_path.exists():
            kept, dropped = [], []
            for line in updates_path.read_text(encoding="utf-8").splitlines():
                (kept if json.loads(line)["total"] <= total_updates else dropped).append(line)
            if dropped:
                (out / f"updates.discarded-{stamp}.jsonl").write_text("\n".join(dropped) + "\n", encoding="utf-8")
                updates_path.write_text("".join(l + "\n" for l in kept), encoding="utf-8")
        history["resume_events"].append({
            "utc": utc_now(), "kind": resume_kind, "from": str(resume_dir), "parent_run": args.parent_run,
            "semantic_updates": semantic_updates, "total_updates": total_updates,
            "dev_loss_recomputed": recomputed, "dev_loss_recorded": expected,
            "weights_sha256": restore["weights_sha256_actual"],
            "restored_from_s3": restored_from_s3,
            "early_stopping_enforced": not args.no_early_stop,
            "trainer_sha256": trainer_sha, "command": sys.argv,
        })
        # Random states last, so that nothing above has consumed them.
        rng_restore(payload["rng"])
        del payload
        if semantic_updates in extra_val_at:
            run_extra_validation()
    else:
        if args.restore_test_only:
            raise SystemExit("--restore-test-only needs --resume-from")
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
        last_dev_loss = v0
        save_best(v0, {"note": "initial pretrained"})
        log(f"val@0 full-dev loss={v0:.6f} ({val0_sec:.1f}s) -> saved as initial best")

    updates_fh = updates_path.open("a", encoding="utf-8")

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
        micro_losses = []
        lr_applied = optimizer.param_groups[0]["lr"]
        try:
            while pending < args.grad_accum:
                batch = next(it)
                enc = {k: v.to(device) for k, v in collator(batch).items()}
                last_loss = train_micro_step(model, enc, args.grad_accum)
                micro_losses.append(last_loss)
                examples_seen[stream] += len(batch)
                pending += 1
            grad_norm = optimizer_update(model, optimizer, scheduler, args.max_grad_norm)
        except RuntimeError as err:
            if not str(err).startswith("Non-finite"):
                raise
            stop_reason = "non_finite_loss" if "loss" in str(err) else "non_finite_gradients"
            log(f"STOPPED: {err} at total update {total_updates + 1} ({stream}); "
                f"weights are those after update {total_updates}; logs kept")
            history["non_finite"] = {"error": str(err), "stream": stream, "at_total_update": total_updates + 1,
                                     "semantic_updates": semantic_updates, "fim_updates": fim_updates,
                                     "microbatch_losses_before_failure": micro_losses, "utc": utc_now()}
            optimizer.zero_grad(set_to_none=True)
            break
        total_updates += 1
        clipped = grad_norm > args.max_grad_norm
        loss_mean = sum(micro_losses) / len(micro_losses)
        if stream == "S":
            semantic_updates += 1
        else:
            fim_updates += 1
        win = windows[stream]
        win["loss_last"].append(last_loss)
        win["loss_mean"].append(loss_mean)
        win["grad_norm"].append(grad_norm)
        win["clipped"].append(bool(clipped))
        updates_fh.write(json.dumps({
            "total": total_updates, "S": semantic_updates, "I": fim_updates, "stream": stream,
            "loss_last": round(last_loss, 6), "loss_mean": round(loss_mean, 6),
            "grad_norm": round(grad_norm, 5), "clipped": bool(clipped), "lr_applied": lr_applied,
            "t": round(time.time(), 1)}) + "\n")
        updates_fh.flush()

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

        if stream != "S":
            continue
        at_val = semantic_updates % args.val_every == 0
        at_milestone = semantic_updates in save_at
        at_extra = semantic_updates in extra_val_at
        if not (at_val or at_milestone or at_extra):
            continue

        # Validation on semantic milestones (the v1 rule)
        if at_val:
            t_val = time.time()
            v = dev_loss(model, slog_collator, dev, args.val_batch_size, device)
            val_sec = time.time() - t_val
            last_dev_loss = v
            rel = (best_val - v) / best_val if best_val > 0 else 0.0
            improved = rel >= args.min_rel_improve
            if improved:
                best_val = v
                best_semantic_update = semantic_updates
                patience_left = args.patience
                save_best(v, {"relative_improvement": rel})
                log(f"val@S{semantic_updates} loss={v:.6f} IMPROVED rel={rel:.4f} "
                    f"({val_sec:.1f}s); patience reset; best saved")
            else:
                patience_left -= 1
                log(f"val@S{semantic_updates} loss={v:.6f} no improve (rel={rel:.4f} vs best {best_val:.6f}); "
                    f"patience={patience_left} ({val_sec:.1f}s)")
            if patience_left <= 0 and early_stop_first_met is None:
                early_stop_first_met = semantic_updates

            ws, wi = windows["S"], windows["I"]
            mean_s = sum(ws["loss_last"]) / max(len(ws["loss_last"]), 1)
            mean_i = sum(wi["loss_last"]) / max(len(wi["loss_last"]), 1) if wi["loss_last"] else None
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
                "elapsed_hours": round(elapsed_hours(), 3),
                # added in v2
                "dev_loss_exact": v,
                "window_S": window_stats(ws),
                "window_I": window_stats(wi),
            })
            windows["S"], windows["I"] = new_window(), new_window()
            write_json(out / "history.json", history)
        elif at_milestone:
            t_val = time.time()
            v = dev_loss(model, slog_collator, dev, args.val_batch_size, device)
            last_dev_loss = v
            history["milestones"].append({
                "semantic_updates": semantic_updates, "fim_updates": fim_updates, "total_updates": total_updates,
                "dev_loss_exact": v, "val_seconds": round(time.time() - t_val, 2),
                "note": "between scheduled validations; not part of the early-stopping record",
                "elapsed_hours": round(elapsed_hours(), 3)})
            write_json(out / "history.json", history)
            log(f"milestone@S{semantic_updates} full-dev loss={v:.6f} (not an early-stopping check)")
        else:
            v = None

        if at_extra:
            if not at_val and not at_milestone:
                last_dev_loss = None
            run_extra_validation()
        if at_val:
            save_resume(v)
        if at_milestone:
            save_milestone(v)

        if at_val and args.debug_stop_after_val and semantic_updates == args.debug_stop_after_val:
            log(f"DEBUG stop after validation at S{semantic_updates} (smoke test of interruption)")
            return EXIT_DEBUG_STOP

        if at_val and patience_left <= 0:
            if args.no_early_stop:
                if early_stop_first_met == semantic_updates:
                    log(f"early-stopping rule met at S{semantic_updates} (best@S{best_semantic_update}); "
                        f"continuing to the cap because --no-early-stop is set")
            else:
                stop_reason = "early_stopping_patience"
                log(f"Early stopping: {args.patience} non-improving checks after best@S{best_semantic_update}")
                break

    updates_fh.close()
    if stop_reason is None:
        if semantic_updates >= args.max_semantic_updates:
            stop_reason = "capped_not_converged"
        else:
            stop_reason = "loop_exit"

    # Monitoring metrics for the final state, if a validation was just taken there.
    if extra_val_at and stop_reason in ("capped_not_converged", "early_stopping_patience") \
            and semantic_updates % args.val_every == 0:
        run_extra_validation()

    hours = (time.time() - started) / 3600
    final_name = None
    for name in (f"ckpt_S{semantic_updates:05d}", "resume"):
        if name in checkpoints and checkpoints[name]["semantic_updates"] == semantic_updates:
            final_name = name
            break
    best_local = "best" in checkpoints and checkpoints["best"]["semantic_updates"] == best_semantic_update
    selected = {
        "criterion": "lowest full-development loss under the v1 early-stopping rule",
        "semantic_updates": best_semantic_update, "dev_loss": best_val,
        "checkpoint": "best" if best_local else None,
        "location": checkpoints["best"]["dir"] if best_local else best_location,
        "held_by_parent_run": not best_local,
        "s3_archive": archived_names().get(f"best_S{best_semantic_update:05d}", {}).get("s3_dest"),
    }
    write_json(out / "selected.json", selected)

    provenance = {
        "run_id": args.run_id,
        "experiment_id": args.experiment_id,
        "parent_run": args.parent_run,
        "smoke": bool(args.smoke),
        "training_complete": True,
        "stop_reason": stop_reason,
        "training_procedure": {
            "schedule": args.schedule,
            "interleave_pattern": "SSSSI repeating" if args.schedule == "interleaved" else "S_only",
            "streams": {
                "S": {
                    "name": "semantic_parsing_slog_only",
                    "file": str(args.semantic_train),
                    "sha256": settings["semantic_train_sha256"],
                    "records_used": len(semantic),
                    "updates": semantic_updates,
                    "examples_seen": examples_seen["S"],
                    "prefix": args.prefix,
                },
                "I": {
                    "name": Path(args.fim).stem if args.fim else None,
                    "file": str(args.fim) if args.fim else None,
                    "sha256": settings["fim_sha256"],
                    "records_used": len(fim),
                    "updates": fim_updates,
                    "examples_seen": examples_seen["I"],
                },
            },
            "data_order_note": (
                f"Each stream is reshuffled every pass by aeh.slog.epoch_order with seed {args.seed} (S) and "
                f"{args.seed} + 1,000,003 (I); FIM updates do not advance the SLOG stream."
            ),
            "budget_confound": (
                "Interleaved regime receives additional FIM optimizer updates; "
                "effects may reflect rehearsal and/or extra optimization."
            ),
        },
        "early_stopping": {
            "validation_file": str(args.semantic_dev),
            "validation_sha256": dev_sha,
            "validation_n": len(dev),
            "metric": "teacher_forced_token_weighted_cross_entropy",
            "val_every_semantic_updates": args.val_every,
            "patience_checks": args.patience,
            "min_relative_improvement": args.min_rel_improve,
            "max_semantic_updates": args.max_semantic_updates,
            "best_semantic_updates": best_semantic_update,
            "best_dev_loss": best_val,
            "stop_reason": stop_reason,
            "rule_enforced": not args.no_early_stop,
            "rule_first_met_at_semantic_updates": early_stop_first_met,
            "policy_changes": history.get("policy_changes", []),
        },
        "checkpoint_schedule": history.get("checkpoint_schedule"),
        "checkpoint_manifest": str(manifest_file) if manifest_file.is_file() else None,
        "initialized_from": (
            {"type": "pretrained", "repo_id": spec["repo_id"], "revision": spec["revision"]}
            if not history["resume_events"] else
            {"type": "resumed", "events": history["resume_events"],
             "base_model": {"repo_id": spec["repo_id"], "revision": spec["revision"]}}),
        "base_model": {"name": args.model, "repo_id": spec["repo_id"], "revision": spec["revision"],
                       "parameters": n_params},
        "optimizer": {"name": "Adafactor", "lr": args.lr, "relative_step": False, "scale_parameter": False,
                      "warmup_init": False, "schedule": "warmup_constant", "warmup_updates": args.warmup,
                      "learning_rate_at_end": optimizer.param_groups[0]["lr"]},
        "max_grad_norm": args.max_grad_norm,
        "precision": "fp32",
        "physical_batch_size": args.batch_size,
        "grad_accumulation": args.grad_accum,
        "effective_batch_size": args.batch_size * args.grad_accum,
        "semantic_updates_completed": semantic_updates,
        "fim_updates_completed": fim_updates,
        "total_optimizer_updates": total_updates,
        "seed": args.seed,
        "monitoring": {"extra_validation_at": sorted(extra_val_at),
                       "dev_subset_ids": str(args.dev_subset_ids) if args.dev_subset_ids else None,
                       "dev_subset_n": len(dev_subset) if dev_subset else None,
                       "fim_heldout": str(args.fim_heldout) if args.fim_heldout else None,
                       "note": "monitoring only; not used for checkpoint or learning-rate selection"},
        "checkpoints": checkpoints,
        "selected_checkpoint": selected,
        "final_checkpoint": final_name,
        "code": {"trainer": str(Path(__file__).resolve()), "trainer_sha256": trainer_sha,
                 "derived_from": "SLOG_FIM_convergence_v1/train_with_early_stopping.py sha256 1ebc86cc74a82dcc91261a649ea86bfd52494e173575f165326d9fafb1a71bad",
                 "train_slog_sha256": file_sha256(CODE_DIR / "scripts" / "train_slog.py"),
                 "train_streams_sha256": file_sha256(CODE_DIR / "scripts" / "train_streams.py")},
        "software": software_versions(),
        "hardware": hardware(),
        "peak_gpu_memory_mb": round(torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else None,
        "wall_clock_hours_this_session": round(hours, 3),
        "wall_clock_hours_cumulative": round(elapsed_hours(), 3),
        "command": sys.argv,
        "finished": utc_now(),
    }
    write_json(out / "history.json", history)
    write_json(out / "run_summary.json", {
        "experiment_id": args.experiment_id, "run_id": args.run_id, "stop_reason": stop_reason,
        "seed": args.seed, "learning_rate": args.lr,
        "early_stopping_enforced": not args.no_early_stop,
        "early_stopping_rule_first_met_at": early_stop_first_met,
        "policy_changes": history.get("policy_changes", []),
        "semantic_updates": semantic_updates, "fim_updates": fim_updates, "total_updates": total_updates,
        "best": selected, "final_checkpoint": final_name, "checkpoints": checkpoints,
        "ckpt_root": str(ckpt_root), "finished": provenance["finished"]})
    write_json(out / "aeh_provenance.json", provenance)
    log(f"DONE {args.run_id}: stop={stop_reason} best@S{best_semantic_update} "
        f"loss={best_val:.6f} S={semantic_updates} I={fim_updates} tot={total_updates} {hours:.2f}h")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
