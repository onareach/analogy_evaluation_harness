"""Command line of train_interleaved.py (no torch import, so it can be tested without a GPU).

There is deliberately no --resume-from, no --init-from and no restore from S3:
a run starts from the pretrained model, and the only state it can ever continue
is its own rolling resume/ folder (--auto-resume).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import streams

SMOKE_ONLY = ("dev_limit", "extra_val_limit", "analogy_val_limit", "debug_stop_after_cycle")
# Files each stream needs: (argument name, attribute).
STREAM_FILES = {
    "A": (("--analogy-train", "analogy_train"), ("--analogy-val", "analogy_val")),
    "S": (("--semantic-train", "semantic_train"), ("--semantic-dev", "semantic_dev"),
          ("--dev-subset-ids", "dev_subset_ids")),
    "I": (("--fim", "fim"), ("--fim-heldout", "fim_heldout")),
}


def build_parser(slog_config: dict, description: str = "") -> argparse.ArgumentParser:
    """`slog_config` is the slog: section of config.yaml (prefix and SLOG length limits, as train_v2.py)."""
    sc = slog_config or {}
    ap = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out", type=Path, required=True, help="run folder for logs, history and provenance")
    ap.add_argument("--ckpt-dir", type=Path, help="folder for weight checkpoints (default: --out)")
    ap.add_argument("--pattern", required=True, help="streams of one cycle, e.g. A,A,I or S,S,A,S,S,A,I")
    ap.add_argument("--cycles", type=int, required=True, help="how many times the pattern is repeated")
    # ---- stream A (analogy) ----
    ap.add_argument("--analogy-train", type=Path)
    ap.add_argument("--analogy-val", type=Path)
    ap.add_argument("--max-source-len-a", type=int, default=512)
    ap.add_argument("--max-target-len-a", type=int, default=128)
    ap.add_argument("--seed-a", type=int, default=42, help="seed of the analogy batch order")
    # ---- stream S (SLOG), same names and defaults as train_v2.py ----
    ap.add_argument("--semantic-train", type=Path)
    ap.add_argument("--semantic-dev", type=Path)
    ap.add_argument("--dev-subset-ids", type=Path, help="JSON file with the fixed development-subset ids")
    ap.add_argument("--prefix", default=sc.get("prefix", "Translate this sentence into a logical form: "))
    ap.add_argument("--max-source-len-s", type=int, default=sc.get("max_source_len", 64))
    ap.add_argument("--max-target-len-s", type=int, default=sc.get("max_target_len", 512))
    # ---- stream I (FIM), same names and defaults as train_v2.py ----
    ap.add_argument("--fim", type=Path)
    ap.add_argument("--fim-heldout", type=Path)
    ap.add_argument("--max-source-len-i", type=int, default=512)
    ap.add_argument("--max-target-len-i", type=int, default=256)
    # ---- optimization, as train_v2.py except the warm-up unit ----
    ap.add_argument("--model", default="large", help="config.yaml models: name (other than large: smoke only)")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup-cycles", type=int, default=17,
                    help="linear warm-up counted in pattern cycles, then constant")
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42, help="global seed; also the S and I batch order, as in v2")
    # ---- validation, checkpoints ----
    ap.add_argument("--val-every-cycles", type=int, default=125)
    ap.add_argument("--slog-val-every-cycles", type=int, default=250)
    ap.add_argument("--val-batch-size", type=int, default=4)
    ap.add_argument("--save-at-cycles", type=int, nargs="*", default=[],
                    help="cycles at which a checkpoint is kept; the last cycle is always kept")
    ap.add_argument("--resume-every-cycles", type=int, default=25)
    ap.add_argument("--auto-resume", action="store_true",
                    help="continue this run's own resume folder if present (same run id and settings only)")
    ap.add_argument("--s3-prefix", help="if given (and not --smoke), archive each kept checkpoint to this S3 prefix")
    ap.add_argument("--overlap-report", type=Path, help="JSON report of the overlap check (required unless --smoke)")
    ap.add_argument("--max-hours", type=float, default=48.0)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--device", default=None)
    # ---- engineering tests ----
    ap.add_argument("--smoke", action="store_true", help="engineering test; never a study run")
    ap.add_argument("--dev-limit", type=int, help="smoke tests only: first N SLOG development rows")
    ap.add_argument("--extra-val-limit", type=int, help="smoke tests only: first N items of the development subset")
    ap.add_argument("--analogy-val-limit", type=int, help="smoke tests only: first N analogy validation rows")
    ap.add_argument("--debug-stop-after-cycle", type=int, help="smoke tests only: exit after this cycle")
    return ap


def validate_args(ap: argparse.ArgumentParser, args) -> tuple:
    """Check the arguments against each other; returns the parsed pattern.  Usage errors end with exit code 2."""
    try:
        pattern = streams.parse_pattern(args.pattern)
        streams.budget(pattern, args.cycles)
    except ValueError as err:
        ap.error(str(err))
    for stream, pairs in STREAM_FILES.items():
        for flag, attr in pairs:
            value = getattr(args, attr)
            if stream in pattern and value is None:
                ap.error(f"{flag} is required because {stream} is in the pattern")
            if stream not in pattern and value is not None:
                ap.error(f"{flag} was given but {stream} is not in the pattern")
    given = [name for name in SMOKE_ONLY if getattr(args, name) is not None]
    if given and not args.smoke:
        ap.error(f"{', '.join('--' + n.replace('_', '-') for n in given)} need --smoke")
    if args.model != "large" and not args.smoke:
        ap.error("--model other than large needs --smoke")
    if "A" in pattern and args.overlap_report is None and not args.smoke:
        ap.error("--overlap-report is required unless --smoke")
    if "A" not in pattern and args.overlap_report is not None:
        ap.error("--overlap-report was given but A is not in the pattern")
    for name in ("batch_size", "grad_accum", "val_every_cycles", "slog_val_every_cycles", "val_batch_size",
                 "resume_every_cycles", "log_every", "max_source_len_a", "max_target_len_a",
                 "max_source_len_s", "max_target_len_s", "max_source_len_i", "max_target_len_i"):
        if getattr(args, name) < 1:
            ap.error(f"--{name.replace('_', '-')} must be at least 1")
    for name in SMOKE_ONLY:
        if getattr(args, name) is not None and getattr(args, name) < 1:
            ap.error(f"--{name.replace('_', '-')} must be at least 1")
    if args.warmup_cycles < 0:
        ap.error("--warmup-cycles must not be negative")
    for name in ("lr", "max_grad_norm", "max_hours"):
        if not streams.is_finite_positive(getattr(args, name)):
            ap.error(f"--{name.replace('_', '-')} must be a finite positive number")
    bad = [c for c in args.save_at_cycles if not 1 <= c <= args.cycles]
    if bad:
        ap.error(f"--save-at-cycles {bad} outside 1..{args.cycles}")
    return pattern
