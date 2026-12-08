#!/usr/bin/env python3
"""Fixed-budget interleaved training for Conditions D and E1 (analogy_conditions_d_e).

    Condition D    pattern A,A,I          x 1,250 cycles   (2,500 analogy, 1,250 FIM updates)
    Condition E1   pattern S,S,A,S,S,A,I  x 1,250 cycles   (5,000 SLOG, 2,500 analogy, 1,250 FIM)

    S = SLOG semantic parsing, A = analogy, I = FIM instruction retention.

Adapted from scripts/experiments/SLOG_FIM_convergence_v2/train_v2.py, which is
only imported here and never changed.  The same as v2: the pretrained model and
its loading code, Adafactor with a fixed learning rate, FP32, batch 2 x 8
accumulation, gradient clipping, one stream per optimizer update, the S and I
batch order, the checkpoint format (written to .partial, read back, renamed),
the S3 archive tool, the log files.

Different from v2 (docs/experiments/analogy_conditions_d_e/implementation.md):
  * A third stream, A, with its own files, seed and length limits.
  * The order of streams is a pattern given on the command line; progress is
    counted in pattern cycles, and the budget is cycles x pattern length.
  * Every run starts from the pretrained model.  There is no --resume-from, no
    --init-from and no restore from S3.  --auto-resume continues only this run's
    own resume/ folder, and only if run id and all settings are identical.
  * Warm-up is counted in pattern cycles, so the k-th update of a stream gets
    the same learning rate in D and in E1.
  * No early stopping and no best checkpoint: the final checkpoint is the result.
  * Counters, losses, validation and exposure are kept for each stream separately.
  * Training refuses to start unless the overlap report passes for exactly the
    analogy files given.
"""
from __future__ import annotations

import collections
import json
import os
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
CODE_DIR = Path(__file__).resolve().parents[3]
V2_DIR = CODE_DIR / "scripts" / "experiments" / "SLOG_FIM_convergence_v2"
for _folder in (CODE_DIR, V2_DIR, HERE):          # HERE ends first on the path
    sys.path.insert(0, str(_folder))

import cli  # noqa: E402
import streams  # noqa: E402
import train_v2 as v2  # noqa: E402  (read only; importing it runs no training code)
import v2_metrics  # noqa: E402     (read only)

EXPERIMENT_ID = "analogy_conditions_d_e"
STATE_FORMAT = "analogy_conditions_d_e/1"
EXIT_RESTORE_FAILED = v2.EXIT_RESTORE_FAILED    # 4: the saved state failed a restoration check
EXIT_OVERLAP_REFUSED = 6                        # the overlap report does not allow training
EXIT_RESUME_REFUSED = 7                         # saved state of another run / other settings / not asked for
EXIT_RUN_ID_REFUSED = 8                         # smoke_ run id without --smoke, or --smoke without it
EXIT_DEBUG_STOP = v2.EXIT_DEBUG_STOP            # 9: smoke test of an interruption
EXIT_MAX_HOURS = 10                             # stopped by --max-hours; resumable
EXIT_NON_FINITE = 11                            # non-finite loss or gradient
EXIT_FINAL_NOT_SAVED = 12                       # budget reached but the final checkpoint is not on disk
STATE_FILES = ("checkpoint_meta.json", "training_state.pt", "model.safetensors")


def is_complete_state(folder: Path) -> bool:
    return all((folder / name).is_file() for name in STATE_FILES)


@torch.no_grad()
def analogy_generation_eval(model, tokenizer, records: list, max_source_len: int, max_new_tokens: int,
                            batch_size: int, device, out_prefix: Path) -> dict:
    """Greedy decoding of the validation examples whose answer_kind is 'unique';
    exact match after whitespace normalization, per (source, task).  Only the
    `inputs` text is given to the model.  Predictions go to
    <out_prefix>.predictions.jsonl, the summary to <out_prefix>.summary.json."""
    model.eval()
    rows = []
    for group, group_recs in streams.group_records(records).items():
        todo = [r for r in group_recs if r.answer_kind == "unique"]
        for lo in range(0, len(todo), batch_size):
            batch = todo[lo:lo + batch_size]
            enc = tokenizer([r.inputs for r in batch], max_length=max_source_len, truncation=True,
                            padding=True, return_tensors="pt").to(device)
            out = model.generate(**enc, max_new_tokens=max_new_tokens, num_beams=1, do_sample=False)
            texts = tokenizer.batch_decode(out, skip_special_tokens=True)
            for r, pred in zip(batch, texts):
                rows.append({"id": r.id, "group": group, "source": r.source, "task": r.task,
                             "gold": r.targets, "prediction": pred,
                             "match": streams.answers_match(pred, r.targets)})
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    with Path(str(out_prefix) + ".predictions.jsonl").open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = streams.summarize_generation(rows, records)
    summary["decoding"] = {"greedy": True, "batch_size": batch_size, "max_new_tokens": max_new_tokens,
                           "max_source_len": max_source_len}
    summary["scoring"] = ("exact match after whitespace normalization, answer_kind 'unique' only; "
                          "answer_kind 'reference' examples have loss only")
    Path(str(out_prefix) + ".summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    cfg = v2.read_config()
    ap = cli.build_parser(cfg.get("slog", {}), __doc__)
    args = ap.parse_args()
    problem = streams.run_id_problem(args.run_id, args.smoke)
    if problem:
        print(f"REFUSED: {problem}", file=sys.stderr, flush=True)
        return EXIT_RUN_ID_REFUSED
    pattern = cli.validate_args(ap, args)
    used = [s for s in streams.STREAMS if s in pattern]
    plen = len(pattern)
    plan = streams.budget(pattern, args.cycles)
    total_budget = plan["total"]
    keep_cycles = set(args.save_at_cycles) | {args.cycles}
    s3_prefix = None if args.smoke else args.s3_prefix          # smoke runs never archive

    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    ckpt_root = (args.ckpt_dir or args.out).expanduser()
    ckpt_root.mkdir(parents=True, exist_ok=True)

    # ---- files and settings (hashed before anything else is done) ----------
    files = {name: (getattr(args, name).expanduser() if getattr(args, name) is not None else None)
             for name in ("analogy_train", "analogy_val", "semantic_train", "semantic_dev", "dev_subset_ids",
                          "fim", "fim_heldout")}
    for name, path in files.items():
        if path is not None and not path.is_file():
            raise SystemExit(f"--{name.replace('_', '-')}: file not found: {path}")
    sha = {name: (streams.file_sha256(path) if path is not None else None) for name, path in files.items()}
    spec = cfg["models"][args.model]
    settings = {
        "experiment_id": EXPERIMENT_ID, "pattern": list(pattern), "cycles": args.cycles,
        "seed": args.seed, "seed_a": args.seed_a if "A" in used else None,
        "lr": args.lr, "warmup_cycles": args.warmup_cycles,
        "batch_size": args.batch_size, "grad_accum": args.grad_accum, "max_grad_norm": args.max_grad_norm,
        "prefix": args.prefix if "S" in used else None,
        "max_source_len_s": args.max_source_len_s if "S" in used else None,
        "max_target_len_s": args.max_target_len_s if "S" in used else None,
        "max_source_len_a": args.max_source_len_a if "A" in used else None,
        "max_target_len_a": args.max_target_len_a if "A" in used else None,
        "max_source_len_i": args.max_source_len_i if "I" in used else None,
        "max_target_len_i": args.max_target_len_i if "I" in used else None,
        "analogy_train_sha256": sha["analogy_train"], "analogy_val_sha256": sha["analogy_val"],
        "semantic_train_sha256": sha["semantic_train"], "semantic_dev_sha256": sha["semantic_dev"],
        "dev_subset_ids_sha256": sha["dev_subset_ids"],
        "fim_sha256": sha["fim"], "fim_heldout_sha256": sha["fim_heldout"],
        "base_model": f"{spec['repo_id']}@{spec['revision']}",
        "precision": "fp32", "smoke": bool(args.smoke),
    }
    settings_sha = streams.settings_hash(settings)

    # Already finished (or stopped on a non-finite value)?  Nothing is trained again.
    done_marker = out / "aeh_provenance.json"
    if done_marker.is_file():
        prov = json.loads(done_marker.read_text(encoding="utf-8"))
        ended = prov.get("training_complete") or str(prov.get("stop_reason", "")).startswith("non_finite")
        if ended and (prov.get("run_id") != args.run_id or prov.get("settings_sha256") != settings_sha):
            print(f"REFUSED (exit {EXIT_RESUME_REFUSED}): {out} holds a finished run with another run id or "
                  f"other settings ({prov.get('run_id')}, settings sha256 {prov.get('settings_sha256')})",
                  file=sys.stderr, flush=True)
            return EXIT_RESUME_REFUSED
        if prov.get("training_complete"):
            print(f"Already complete: {args.run_id}")
            return 0
        if ended:
            print(f"{args.run_id} stopped earlier on a {prov['stop_reason']}; it is not continued. See {done_marker}")
            return EXIT_NON_FINITE

    log = v2.Log(out / "train_log.txt")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log(f"== train_interleaved.py {args.run_id} started {v2.utc_now()}"
        f"{' (SMOKE: engineering test, not a study run)' if args.smoke else ''}")
    log(f"Pattern {','.join(pattern)} x {args.cycles} cycles = {total_budget} updates "
        f"(S={plan['S']} A={plan['A']} I={plan['I']}); settings sha256 {settings_sha}")

    def refuse(code: int, message: str) -> int:
        log(f"REFUSED (exit {code}): {message}")
        return code

    # ---- overlap gate --------------------------------------------------------
    if args.smoke and args.s3_prefix:
        log("--s3-prefix ignored: smoke runs never archive to S3")
    gate = {"applied": False, "note": "no overlap report given (possible only with --smoke or without stream A)"}
    if args.overlap_report is not None:
        report_path = args.overlap_report.expanduser()
        if not report_path.is_file():
            return refuse(EXIT_OVERLAP_REFUSED, f"overlap report not found: {report_path}")
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except ValueError as err:
            return refuse(EXIT_OVERLAP_REFUSED, f"overlap report {report_path} is not valid JSON: {err}")
        gate_problems = streams.overlap_gate_problems(report, sha["analogy_train"], sha["analogy_val"])
        gate = {"applied": True, "report": str(report_path), "report_sha256": streams.file_sha256(report_path),
                "status": report.get("status") if isinstance(report, dict) else None,
                "prohibited_matches": report.get("prohibited_matches") if isinstance(report, dict) else None,
                "analogy_train_sha256": sha["analogy_train"], "analogy_val_sha256": sha["analogy_val"],
                "passed": not gate_problems, "problems": gate_problems, "checked_utc": v2.utc_now()}
        if gate_problems:
            return refuse(EXIT_OVERLAP_REFUSED, "the overlap report does not allow training: "
                          + "; ".join(gate_problems))
        log(f"Overlap gate passed: {report_path} (sha256 {gate['report_sha256']})")
    else:
        log("Overlap gate not applied: no report given")

    # ---- may this command continue a saved state? ---------------------------------
    # Only this run's own resume/ folder is ever restored: never a kept checkpoint,
    # never another run, never S3.
    resume_dir = ckpt_root / "resume"
    have_state = is_complete_state(resume_dir)
    if have_state:
        if not args.auto_resume:
            return refuse(EXIT_RESUME_REFUSED, f"{resume_dir} already holds a saved state; pass --auto-resume "
                          f"to continue it, or use a new run folder")
        saved_meta = json.loads((resume_dir / "checkpoint_meta.json").read_text(encoding="utf-8"))
        problems = streams.resume_problems(saved_meta.get("run_id"), saved_meta.get("settings"),
                                           args.run_id, settings)
        if problems:
            return refuse(EXIT_RESUME_REFUSED, f"{resume_dir} cannot be continued by this command: "
                          + "; ".join(problems))
    else:
        leftovers = sorted(p.name for p in ckpt_root.iterdir() if p.name.startswith(("ckpt_C", "resume")))
        if leftovers:
            return refuse(EXIT_RESUME_REFUSED, f"{ckpt_root} holds {leftovers} but no complete resume/ state. "
                          f"Nothing else is ever restored; inspect the folder or use a new run folder")

    updates_path = out / "updates.jsonl"
    if updates_path.exists() and not have_state:
        # An earlier attempt that stopped before its first resume save: keep its log aside.
        updates_path.rename(out / f"updates.aborted-{stamp}.jsonl")

    started = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    on_cuda = device.type == "cuda"

    # ---- model: pretrained, or this run's own resume state --------------------------
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(spec["repo_id"], revision=spec["revision"])
    restore = None
    if not have_state:
        log(f"Initializing from pretrained {spec['repo_id']} @ {spec['revision'][:12]}")
        model = AutoModelForSeq2SeqLM.from_pretrained(spec["repo_id"], revision=spec["revision"])
    else:
        actual_w = v2.file_sha256(resume_dir / "model.safetensors")
        actual_s = v2.file_sha256(resume_dir / "training_state.pt")
        expected_w, expected_s = saved_meta.get("weights_sha256"), saved_meta.get("training_state_sha256")
        restore = {
            "run_id": args.run_id, "resume_dir": str(resume_dir), "resume_kind": "self", "checked_utc": v2.utc_now(),
            "weights_sha256_expected": expected_w, "weights_sha256_actual": actual_w,
            "training_state_sha256_expected": expected_s, "training_state_sha256_actual": actual_s,
            "checks": {"weights_sha256": actual_w == expected_w, "training_state_sha256": actual_s == expected_s},
        }
        log(f"Resuming this run from {resume_dir}")
        log(f"  weights sha256 {actual_w} expected {expected_w} -> {'OK' if actual_w == expected_w else 'MISMATCH'}")
        if actual_w != expected_w or actual_s != expected_s:
            restore["passed"] = False
            restore["failure"] = "checksum mismatch"
            v2.write_json(out / "restore_report.json", restore)
            log("RESTORE FAILED: checksum mismatch; no training performed")
            return EXIT_RESTORE_FAILED
        model = AutoModelForSeq2SeqLM.from_pretrained(str(resume_dir))
    model.to(device).train()
    n_params = sum(p.numel() for p in model.parameters())

    # ---- data ----------------------------------------------------------------------
    records = {}
    data_checks = {}
    dev, dev_all, dev_subset, fim_heldout, analogy_val = [], [], None, [], []
    if "S" in used:
        records["S"] = v2.load_semantic_tsv(files["semantic_train"])
        dev_all = v2.load_split("dev", files["semantic_dev"])
        if len(dev_all) != 4046:
            raise SystemExit(f"Expected 4046 SLOG dev rows, got {len(dev_all)}")
        dev = dev_all[:args.dev_limit] if args.dev_limit else dev_all
        dev_subset = v2_metrics.load_dev_subset(dev_all, files["dev_subset_ids"])
        if args.extra_val_limit:
            dev_subset = dev_subset[:args.extra_val_limit]
        log(f"S: SLOG train {len(records['S'])} from {files['semantic_train']}; dev {len(dev)} of {len(dev_all)} "
            f"sha={sha['semantic_dev']}; development subset {len(dev_subset)}")
    if "I" in used:
        records["I"] = v2.load_fim(files["fim"])
        fim_heldout = v2.load_fim(files["fim_heldout"])
        shared = {r.id for r in fim_heldout} & {r.id for r in records["I"]}
        data_checks["fim_heldout_ids_in_fim_train"] = len(shared)
        if shared:
            raise SystemExit(f"{len(shared)} held-out FIM items are in the FIM training file")
        log(f"I: FIM train {len(records['I'])} from {files['fim']}; held-out {len(fim_heldout)}")
    if "A" in used:
        try:
            records["A"] = streams.load_analogy(files["analogy_train"], "train")
            analogy_val = streams.load_analogy(files["analogy_val"], "validation")
        except ValueError as err:
            raise SystemExit(f"Analogy corpus refused: {err}") from None
        shared = {r.id for r in analogy_val} & {r.id for r in records["A"]}
        data_checks["analogy_val_ids_in_train"] = len(shared)
        if shared:
            raise SystemExit(f"{len(shared)} analogy validation example ids are also in the training file")
        train_inputs = {r.inputs for r in records["A"]}
        data_checks["analogy_val_inputs_identical_to_a_train_input"] = sum(r.inputs in train_inputs
                                                                          for r in analogy_val)
        n_val_file = len(analogy_val)
        if args.analogy_val_limit:
            analogy_val = analogy_val[:args.analogy_val_limit]
        log(f"A: analogy train {len(records['A'])} from {files['analogy_train']}; validation {len(analogy_val)} "
            f"of {n_val_file}; checks {data_checks}")
    val_groups = streams.group_records(analogy_val)
    # Target tokens of each validation example as the collator will count them (after truncation).
    val_tgt_tokens = {}
    if analogy_val:
        lengths = tokenizer(text_target=[r.targets for r in analogy_val], max_length=args.max_target_len_a,
                            truncation=True)["input_ids"]
        val_tgt_tokens = {r.id: len(ids) for r, ids in zip(analogy_val, lengths)}

    def new_collator(stream: str):
        if stream == "S":
            return v2.SlogCollator(tokenizer, args.prefix, args.max_source_len_s, args.max_target_len_s)
        if stream == "I":
            return v2.InstrCollator(tokenizer, args.max_source_len_i, args.max_target_len_i)
        return v2.InstrCollator(tokenizer, args.max_source_len_a, args.max_target_len_a)

    # Training collators are used for training only, so their truncation counts are training counts.
    train_collators = {s: new_collator(s) for s in used}
    try:
        iters = streams.make_stream_iterators(pattern, records, args.batch_size, args.seed, args.seed_a,
                                              v2.make_batches)
    except ValueError as err:
        raise SystemExit(str(err)) from None

    optimizer = v2.build_optimizer(model, args.lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda update: streams.lr_factor(update, plen, args.warmup_cycles))

    # ---- run state -------------------------------------------------------------------
    history = {
        "note": ("Each objective is validated separately; no combined number is computed and nothing is "
                 "selected from these results. The final checkpoint is the one evaluated."),
        "schedule": {"pattern": ",".join(pattern), "cycles": args.cycles, "budget": plan,
                     "val_every_cycles": args.val_every_cycles,
                     "slog_val_every_cycles": args.slog_val_every_cycles if "S" in used else None,
                     "save_at_cycles": sorted(keep_cycles), "resume_every_cycles": args.resume_every_cycles,
                     "s3_prefix": s3_prefix},
        "train": [],
        "train_windows": [],
        "validation_analogy": [],
        "validation_fim_heldout": [],
        "validation_slog_dev": [],
        "generation_analogy": [],
        "generation_fim_heldout": [],
        "generation_slog_dev_subset": [],
        "resume_events": [],
        "checkpoint_problems": [],
    }
    counters = {s: streams.new_counters() for s in streams.STREAMS}
    windows = {s: v2.new_window() for s in used}
    total_updates = 0
    prior_hours = 0.0
    peak = {"validation_mb": None}
    checkpoints = {}
    ck_file = out / "checkpoints.json"
    manifest_file = out / "checkpoint_manifest.json"
    trainer_sha = v2.file_sha256(Path(__file__).resolve())

    def elapsed_hours() -> float:
        return prior_hours + (time.time() - started) / 3600

    def position() -> dict:
        return {"total_updates": total_updates, "cycles_done": total_updates // plen,
                "stream_updates": {s: counters[s]["updates"] for s in streams.STREAMS}}

    def counters_report() -> dict:
        report = {}
        for s in streams.STREAMS:
            entry = dict(counters[s])
            entry["in_pattern"] = s in used
            if s in used:
                entry["records"] = len(records[s])
                entry.update(streams.epochs_completed(entry["micro_batches"], len(records[s]), args.batch_size))
                entry["seconds_mean_per_update"] = (round(entry["seconds"] / entry["updates"], 4)
                                                    if entry["updates"] else None)
            entry["seconds"] = round(entry["seconds"], 2)
            report[s] = entry
        return report

    def gpu_peak_mb():
        return round(torch.cuda.max_memory_allocated() / 2**20) if on_cuda else None

    def ckpt_meta(kind: str) -> dict:
        pos = position()
        return {
            "experiment_id": EXPERIMENT_ID, "run_id": args.run_id, "kind": kind,
            "pattern": ",".join(pattern), "cycles_planned": args.cycles, "cycles_done": pos["cycles_done"],
            "seed": args.seed, "seed_a": args.seed_a, "learning_rate": args.lr,
            "semantic_updates": pos["stream_updates"]["S"], "analogy_updates": pos["stream_updates"]["A"],
            "fim_updates": pos["stream_updates"]["I"], "total_updates": total_updates,
            "base_model": {"repo_id": spec["repo_id"], "revision": spec["revision"]},
            "trainer_sha256": trainer_sha, "smoke": bool(args.smoke),
            "settings": settings, "settings_sha256": settings_sha,
        }

    def training_payload() -> dict:
        pos = position()
        return {
            "format": STATE_FORMAT,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "state": {
                "run_id": args.run_id, "settings": settings, "settings_sha256": settings_sha,
                "total_updates": total_updates, "cycles_done": pos["cycles_done"],
                "stream_updates": pos["stream_updates"],
                "counters": counters, "windows": windows, "history": history,
                "elapsed_hours": elapsed_hours(), "peak": peak,
            },
            "rng": v2.rng_snapshot(),
        }

    def record_checkpoint(name: str, folder: Path, meta: dict) -> None:
        checkpoints[name] = {"dir": str(folder), **{k: meta.get(k) for k in (
            "kind", "cycles_done", "semantic_updates", "analogy_updates", "fim_updates", "total_updates",
            "weights_sha256", "weights_bytes", "resumable", "created_utc")}}
        v2.write_json(ck_file, checkpoints)

    def checkpoint_problem(name: str, err) -> None:
        log(f"checkpoint {name} NOT saved: {err}; training continues")
        history["checkpoint_problems"].append({"utc": v2.utc_now(), "checkpoint": name, "error": str(err),
                                               **position()})

    def save_resume() -> None:
        """Rolling full state of this run (replaced each time)."""
        updates_fh.flush()
        os.fsync(updates_fh.fileno())
        dest = ckpt_root / "resume"
        try:
            meta = v2.save_checkpoint(dest, model, tokenizer, ckpt_meta("resume"), training_payload())
        except (RuntimeError, OSError) as err:
            checkpoint_problem("resume", err)
            return
        record_checkpoint("resume", dest, meta)

    def archive_kept(folder: Path, name: str, meta: dict) -> bool:
        """Upload one kept checkpoint to its own S3 location and verify it there (v2 archive_run.py)."""
        s3_run = f"{s3_prefix.rstrip('/')}/models/{args.run_id}/"
        cmd = [sys.executable, str(V2_DIR / "archive_run.py"), "dir", "--dir", str(folder),
               "--s3-dest", f"{s3_run}{name}/", "--immutable", "--name", name,
               "--manifest", str(manifest_file), "--manifest-s3", f"{s3_run}checkpoint_manifest.json",
               "--expect", f"experiment_id={EXPERIMENT_ID}", f"run_id={args.run_id}",
               f"seed={args.seed}", f"learning_rate={args.lr}", f"total_updates={meta['total_updates']}",
               f"cycles_done={meta['cycles_done']}", f"weights_sha256={meta['weights_sha256']}"]
        t0 = time.time()
        try:
            rc = subprocess.run(cmd).returncode
        except OSError as err:
            rc = f"could not start: {err}"
        log(f"archive {name}: "
            + (f"verified on S3 at {s3_run}{name}/" if rc == 0
               else f"NOT verified (exit {rc}); the local copy is kept")
            + f" ({time.time() - t0:.0f}s)")
        return rc == 0

    def archived_names() -> dict:
        if not manifest_file.is_file():
            return {}
        entries = json.loads(manifest_file.read_text(encoding="utf-8")).get("checkpoints", {})
        return {k: v for k, v in entries.items() if v.get("verified")}

    def save_kept() -> None:
        """A kept checkpoint, named by cycles; written once and never replaced."""
        name = f"ckpt_C{total_updates // plen:05d}"
        dest = ckpt_root / name
        if (dest / "checkpoint_meta.json").is_file():
            meta = json.loads((dest / "checkpoint_meta.json").read_text(encoding="utf-8"))
            log(f"kept checkpoint {name} already exists (weights sha256 {meta['weights_sha256'][:12]}...); kept")
            if name not in checkpoints:
                record_checkpoint(name, dest, meta)
        else:
            pos = position()
            expected = {"run_id": args.run_id, "settings_sha256": settings_sha, **pos}
            try:
                meta = v2.save_checkpoint(dest, model, tokenizer, ckpt_meta("kept"), training_payload(),
                                          verify=lambda folder: v2.verify_saved_checkpoint(folder, model, expected))
            except (RuntimeError, OSError) as err:
                checkpoint_problem(name, err)
                return
            record_checkpoint(name, dest, meta)
            log(f"kept checkpoint {name} saved and read back (weights sha256 {meta['weights_sha256'][:12]}...)")
        if s3_prefix and name not in archived_names():
            archive_kept(dest, name, meta)

    def validate_losses(main_objectives: bool, slog: bool) -> None:
        """Teacher-forced validation loss, each objective by itself.  Random
        states are saved and restored around it, so validation never changes training."""
        snapshot = v2.rng_snapshot()
        if on_cuda:
            torch.cuda.reset_peak_memory_stats()
        base = {**position(), "elapsed_hours": round(elapsed_hours(), 3), "lr": optimizer.param_groups[0]["lr"]}
        tag = f"val@C{base['cycles_done']}"
        if main_objectives and "A" in used:
            t0 = time.time()
            collator = new_collator("A")
            per_group, loss_sum, token_sum = {}, 0.0, 0
            for key, group in val_groups.items():
                loss = v2.dev_loss(model, collator, group, args.val_batch_size, device)
                tokens = sum(val_tgt_tokens[r.id] for r in group)
                per_group[key] = {"source": group[0].source, "task": group[0].task, "examples": len(group),
                                  "target_tokens": tokens, "loss": loss,
                                  "unique_answer": sum(r.answer_kind == "unique" for r in group),
                                  "reference_answer": sum(r.answer_kind == "reference" for r in group)}
                loss_sum += loss * tokens
                token_sum += tokens
            overall = loss_sum / max(token_sum, 1)
            history["validation_analogy"].append({
                **base, "loss": overall, "examples": len(analogy_val), "target_tokens": token_sum,
                "per_group": per_group, "truncated": dict(collator.truncated),
                "metric": "teacher-forced cross-entropy per target token (token-weighted over the groups)",
                "seconds": round(time.time() - t0, 2)})
            log(f"{tag} analogy validation loss={overall:.6f} ({len(analogy_val)} examples, {token_sum} tokens, "
                f"{len(per_group)} groups, {time.time() - t0:.1f}s)")
        if main_objectives and "I" in used:
            t0 = time.time()
            collator = v2.InstrCollator(tokenizer, v2_metrics.FIM_MAX_SOURCE_LEN, v2_metrics.FIM_MAX_TARGET_LEN)
            loss = v2.dev_loss(model, collator, fim_heldout, v2_metrics.FIM_BATCH_SIZE, device)
            history["validation_fim_heldout"].append({
                **base, "loss": loss, "examples": len(fim_heldout), "truncated": dict(collator.truncated),
                "seconds": round(time.time() - t0, 2)})
            log(f"{tag} FIM held-out loss={loss:.6f} ({len(fim_heldout)} items, {time.time() - t0:.1f}s)")
        if slog:
            t0 = time.time()
            loss = v2.dev_loss(model, new_collator("S"), dev, args.val_batch_size, device)
            history["validation_slog_dev"].append({
                **base, "loss": loss, "examples": len(dev), "seconds": round(time.time() - t0, 2)})
            log(f"{tag} SLOG full-dev loss={loss:.6f} ({len(dev)} rows, {time.time() - t0:.1f}s)")
        if main_objectives and any(windows[s]["grad_norm"] for s in used):
            entry = {**base, "streams": {}}
            for s in used:
                win = windows[s]
                stats = v2.window_stats(win)
                if stats is not None:
                    stats["loss_last_mean"] = round(sum(win["loss_last"]) / len(win["loss_last"]), 6)
                entry["streams"][s] = stats
                windows[s] = v2.new_window()
            history["train_windows"].append(entry)
        model.train()
        v2.rng_restore(snapshot)
        if on_cuda:
            peak["validation_mb"] = max(peak["validation_mb"] or 0, gpu_peak_mb())
        v2.write_json(out / "history.json", history)

    def validate_generation() -> None:
        """Greedy-generation exact match at a kept checkpoint, each objective by itself."""
        snapshot = v2.rng_snapshot()
        if on_cuda:
            torch.cuda.reset_peak_memory_stats()
        base = {**position(), "elapsed_hours": round(elapsed_hours(), 3)}
        name = f"C{base['cycles_done']:05d}"
        out_dir = out / "extra_val" / name
        if out_dir.exists():          # left by an attempt that was interrupted and is being repeated
            out_dir.rename(out / "extra_val" / f"{name}.superseded-{stamp}")
        out_dir.mkdir(parents=True)
        if "A" in used:
            t0 = time.time()
            res = analogy_generation_eval(model, tokenizer, analogy_val, args.max_source_len_a,
                                          args.max_target_len_a, args.val_batch_size, device,
                                          out_dir / "analogy_val")
            history["generation_analogy"].append({**base, **res, "seconds": round(time.time() - t0, 1),
                                                  "predictions": str(out_dir / "analogy_val.predictions.jsonl")})
            log(f"gen@{name} analogy validation exact match {res['correct']}/{res['n_unique']} "
                f"(unique answers; {res['n_reference_loss_only']} reference answers have loss only) "
                f"({time.time() - t0:.0f}s)")
        if "I" in used:
            t0 = time.time()
            res = v2_metrics.fim_heldout_eval(model, tokenizer, files["fim_heldout"], device, out_dir / "fim_heldout")
            history["generation_fim_heldout"].append({**base, **res, "seconds": round(time.time() - t0, 1)})
            log(f"gen@{name} FIM held-out loss {res['loss']:.4f} exact match "
                f"{res['exact_match_correct']}/{res['n']} ({time.time() - t0:.0f}s)")
        if "S" in used:
            t0 = time.time()
            res = v2_metrics.slog_generation_eval(model, tokenizer, args.prefix, dev_subset, device,
                                                  out_dir / "slog_dev_subset")
            history["generation_slog_dev_subset"].append({**base, **res, "seconds": round(time.time() - t0, 1)})
            f1 = res.get("micro_f1")          # None when no prediction can be scored
            log(f"gen@{name} SLOG dev-subset exact match {res['exact_match_correct']}/{res['n']} "
                f"micro-F1 {f'{f1:.4f}' if isinstance(f1, (int, float)) else 'not available'} "
                f"({time.time() - t0:.0f}s)")
        model.train()
        v2.rng_restore(snapshot)
        if on_cuda:
            peak["validation_mb"] = max(peak["validation_mb"] or 0, gpu_peak_mb())
        v2.write_json(out / "history.json", history)

    # ------------------------------------------------------------------ #
    # Start: restore this run's own state, or begin from the pretrained   #
    # ------------------------------------------------------------------ #
    if have_state:
        payload = torch.load(resume_dir / "training_state.pt", map_location="cpu", weights_only=False)
        st = payload["state"]
        problems = streams.resume_problems(st.get("run_id"), st.get("settings"), args.run_id, settings)
        if payload.get("format") != STATE_FORMAT:
            problems.append(f"state format is {payload.get('format')!r}, not {STATE_FORMAT!r}")
        if problems:
            return refuse(EXIT_RESUME_REFUSED, f"{resume_dir} cannot be continued by this command: "
                          + "; ".join(problems))
        optimizer.load_state_dict(payload["optimizer"])
        scheduler.load_state_dict(payload["scheduler"])
        total_updates = int(st["total_updates"])
        counters = st["counters"]
        windows = st["windows"]
        saved_history = st["history"]
        for key, value in history.items():
            saved_history.setdefault(key, value)
        schedule_before = saved_history["schedule"]
        saved_history["schedule"] = history["schedule"]
        history = saved_history
        prior_hours = float(st["elapsed_hours"])
        peak = st["peak"]
        if ck_file.is_file():
            checkpoints.update(json.loads(ck_file.read_text(encoding="utf-8")))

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
        expected_lr = args.lr * streams.lr_factor(total_updates, plen, args.warmup_cycles)
        checks["learning_rate_matches_argument"] = (
            abs(scheduler.base_lrs[0] - args.lr) <= 1e-12 * max(args.lr, 1.0)
            and abs(optimizer.param_groups[0]["lr"] - expected_lr) <= 1e-9 * max(expected_lr, 1e-12))
        # Stream positions: each stream has drawn exactly updates x grad_accum batches,
        # and the per-stream update counts are those the pattern gives for this total.
        checks["stream_positions"] = {s: {k: counters[s][k] for k in ("updates", "micro_batches", "examples")}
                                      for s in streams.STREAMS}
        checks["stream_positions_consistent"] = all(
            counters[s]["micro_batches"] == counters[s]["updates"] * args.grad_accum
            and counters[s]["examples"] == counters[s]["micro_batches"] * args.batch_size
            for s in streams.STREAMS)
        checks["pattern_position_consistent"] = (
            total_updates <= total_budget
            and {s: counters[s]["updates"] for s in streams.STREAMS}
            == streams.stream_updates_after(pattern, total_updates))
        checks["next_stream"] = (streams.stream_for_update(pattern, total_updates)
                                 if total_updates < total_budget else None)
        checks["settings_identical"] = True     # run id and settings were compared above (exit 7 otherwise)
        # The update log must hold exactly the updates made up to the saved state.
        kept, dropped = [], []
        if updates_path.exists():
            for line in updates_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    is_kept = json.loads(line)["total"] <= total_updates
                except (ValueError, KeyError, TypeError):
                    is_kept = False
                (kept if is_kept else dropped).append(line)
        kept_rows = [json.loads(line) for line in kept]
        checks["updates_log_complete"] = [r["total"] for r in kept_rows] == list(range(1, total_updates + 1))
        last_logged = {}
        for row in kept_rows:
            last_logged[row["stream"]] = row["batch_digest"]
        # Fast-forward each stream to its recorded position; the last update it
        # regenerates must be the one the update log says was trained on.
        digest_checks = {}
        for s in used:
            tail = collections.deque(maxlen=args.grad_accum)
            for _ in range(counters[s]["micro_batches"]):
                tail.append(next(iters[s]))
            if counters[s]["updates"]:
                digest_checks[s] = streams.update_digest(list(tail)) == last_logged.get(s)
        checks["stream_last_digest_matches_log"] = digest_checks
        checks["stream_order_reproduced"] = all(digest_checks.values())

        restore.update({
            **position(), "counters": counters,
            "rng_states_present": {k: payload["rng"].get(k) is not None for k in ("python", "torch", "cuda")},
            "note": ("Weights are checked by SHA-256. Unlike v2, no validation loss is recomputed at "
                     "restoration: resume states are also saved between validations."),
        })
        required = ["weights_sha256", "training_state_sha256", "optimizer_state_complete",
                    "optimizer_steps_match_total_updates", "optimizer_state_shapes_match_parameters",
                    "scheduler_matches_total_updates", "learning_rate_matches_argument",
                    "stream_positions_consistent", "pattern_position_consistent", "settings_identical",
                    "updates_log_complete", "stream_order_reproduced"]
        failed = [k for k in required if checks.get(k) is not True]
        if not all(restore["rng_states_present"].values()) and on_cuda:
            failed.append("rng_states_present")
        restore["passed"] = not failed
        restore["failed_checks"] = failed
        v2.write_json(out / "restore_report.json", restore)
        v2.write_json(out / f"restore_report.U{total_updates:06d}.{stamp}.json", restore)
        log(f"restore check: total={total_updates} cycles={total_updates // plen} "
            + " ".join(f"{s}={counters[s]['updates']}" for s in streams.STREAMS)
            + f" lr={optimizer.param_groups[0]['lr']}")
        if failed:
            log(f"RESTORE FAILED: {failed}; no training performed")
            return EXIT_RESTORE_FAILED
        log("RESTORE VERIFIED")

        if dropped:
            (out / f"updates.discarded-{stamp}.jsonl").write_text("\n".join(dropped) + "\n", encoding="utf-8")
            updates_path.write_text("".join(line + "\n" for line in kept), encoding="utf-8")
        history["resume_events"].append({
            "utc": v2.utc_now(), "kind": "self", "from": str(resume_dir), **position(),
            "weights_sha256": restore["weights_sha256_actual"],
            "update_log_lines_discarded": len(dropped),
            "schedule_before": schedule_before if schedule_before != history["schedule"] else "unchanged",
            "trainer_sha256": trainer_sha, "command": sys.argv,
        })
        # Random states last, so that nothing above has consumed them.
        v2.rng_restore(payload["rng"])
        del payload

    updates_fh = updates_path.open("a", encoding="utf-8")
    if have_state:
        # A kept checkpoint that was due at this point but was not written before the interruption.
        if total_updates % plen == 0 and total_updates // plen in keep_cycles:
            save_kept()
    else:
        validate_losses(True, "S" in used)          # starting point (update 0), losses only

    # ------------------------------------------------------------------ #
    # Training loop                                                       #
    # ------------------------------------------------------------------ #
    stop_reason = None
    non_finite = None
    session_start = total_updates
    while total_updates < total_budget:
        # Checked between cycles, and only after this session has made progress.
        if total_updates % plen == 0 and total_updates > session_start \
                and (time.time() - started) / 3600 > args.max_hours:
            stop_reason = "max_hours"
            log(f"max-hours reached after cycle {total_updates // plen}; saving the resume state")
            save_resume()
            break

        stream = streams.stream_for_update(pattern, total_updates)
        collator = train_collators[stream]
        lr_applied = optimizer.param_groups[0]["lr"]
        if on_cuda:
            torch.cuda.reset_peak_memory_stats()
        t_update = time.time()
        batches = streams.draw_update(iters[stream], args.grad_accum)
        digest = streams.update_digest(batches)
        truncated_before = dict(collator.truncated)
        this = {k: 0 for k in ("examples", "src_tokens", "tgt_tokens", "src_padded_positions",
                               "tgt_padded_positions")}
        max_src_len = max_tgt_len = 0
        micro_losses = []
        try:
            for batch in batches:
                enc = collator(batch)
                labels = enc["labels"]
                this["examples"] += len(batch)
                this["src_tokens"] += int(enc["attention_mask"].sum())
                this["tgt_tokens"] += int((labels != -100).sum())
                this["src_padded_positions"] += enc["input_ids"].numel()
                this["tgt_padded_positions"] += labels.numel()
                max_src_len = max(max_src_len, enc["input_ids"].shape[1])
                max_tgt_len = max(max_tgt_len, labels.shape[1])
                enc = {k: v.to(device) for k, v in enc.items()}
                micro_losses.append(v2.train_micro_step(model, enc, args.grad_accum))
            grad_norm = v2.optimizer_update(model, optimizer, scheduler, args.max_grad_norm)
        except RuntimeError as err:
            if not str(err).startswith("Non-finite"):
                raise
            stop_reason = "non_finite_loss" if "loss" in str(err) else "non_finite_gradients"
            log(f"STOPPED: {err} at total update {total_updates + 1} ({stream}); "
                f"weights are those after update {total_updates}; logs kept")
            non_finite = {"error": str(err), "stream": stream, "at_total_update": total_updates + 1,
                          "batch_digest": digest, "microbatch_losses_before_failure": micro_losses,
                          "utc": v2.utc_now(), **position()}
            history["non_finite"] = non_finite
            optimizer.zero_grad(set_to_none=True)
            break
        seconds = time.time() - t_update
        update_peak = gpu_peak_mb()

        # The update was made: count it for its stream.
        total_updates += 1
        c = counters[stream]
        c["updates"] += 1
        c["micro_batches"] += len(batches)
        for key, value in this.items():
            c[key] += value
        truncated_now = {"source": collator.truncated["source"] - truncated_before["source"],
                         "target": collator.truncated["target"] - truncated_before["target"]}
        c["truncated_sources"] += truncated_now["source"]
        c["truncated_targets"] += truncated_now["target"]
        c["seconds"] += seconds
        if update_peak is not None:
            c["gpu_peak_mb"] = max(c["gpu_peak_mb"] or 0, update_peak)
        clipped = grad_norm > args.max_grad_norm
        loss_last = micro_losses[-1]
        loss_mean = sum(micro_losses) / len(micro_losses)
        win = windows[stream]
        win["loss_last"].append(loss_last)
        win["loss_mean"].append(loss_mean)
        win["grad_norm"].append(grad_norm)
        win["clipped"].append(bool(clipped))
        updates_fh.write(json.dumps({
            "total": total_updates, "cycle": (total_updates - 1) // plen + 1, "stream": stream,
            "stream_update": c["updates"],
            "S": counters["S"]["updates"], "A": counters["A"]["updates"], "I": counters["I"]["updates"],
            "loss_mean": round(loss_mean, 6), "loss_last": round(loss_last, 6),
            "grad_norm": round(grad_norm, 5), "clipped": bool(clipped), "lr_applied": lr_applied,
            "seconds": round(seconds, 3), "examples": this["examples"],
            "src_tokens": this["src_tokens"], "tgt_tokens": this["tgt_tokens"],
            "max_src_len": max_src_len, "max_tgt_len": max_tgt_len,
            "truncated_sources": truncated_now["source"], "truncated_targets": truncated_now["target"],
            "batch_digest": digest, "gpu_peak_mb": update_peak, "t": round(time.time(), 1)}) + "\n")
        updates_fh.flush()

        if total_updates % args.log_every == 0 or total_updates == 1:
            history["train"].append({
                "total_update": total_updates, "cycle": (total_updates - 1) // plen + 1, "stream": stream,
                "stream_update": c["updates"], "loss": round(loss_last, 5), "grad_norm": round(grad_norm, 4),
                "lr": lr_applied, "seconds": round(seconds, 3),
                "streams": {s: {k: counters[s][k] for k in ("updates", "examples", "src_tokens", "tgt_tokens")}
                            for s in used}})
            log(f"upd tot={total_updates}/{total_budget} cyc={(total_updates - 1) // plen + 1} "
                f"{stream}#{c['updates']} loss={loss_last:.4f} gn={grad_norm:.3f} lr={lr_applied:.2e} "
                f"{seconds:.1f}s | " + " ".join(f"{s}={counters[s]['updates']}" for s in used))

        if total_updates % plen != 0:
            continue
        # ---- end of a cycle ------------------------------------------------------------
        cycles_done = total_updates // plen
        final = cycles_done == args.cycles
        at_val = final or cycles_done % args.val_every_cycles == 0
        at_slog_val = "S" in used and (final or cycles_done % args.slog_val_every_cycles == 0)
        at_keep = cycles_done in keep_cycles
        at_resume = at_val or at_slog_val or at_keep or cycles_done % args.resume_every_cycles == 0
        if at_val or at_slog_val:
            validate_losses(at_val, at_slog_val)
        if at_keep:
            validate_generation()
        if at_resume:
            save_resume()
        if at_keep:
            save_kept()
        if args.debug_stop_after_cycle and cycles_done == args.debug_stop_after_cycle:
            log(f"DEBUG stop after cycle {cycles_done} (smoke test of an interruption)")
            updates_fh.close()
            return EXIT_DEBUG_STOP

    updates_fh.close()
    if stop_reason is None:
        stop_reason = "budget_reached" if total_updates >= total_budget else "loop_exit"

    # ------------------------------------------------------------------ #
    # Summary and provenance                                              #
    # ------------------------------------------------------------------ #
    hours = (time.time() - started) / 3600
    pos = position()
    final_name = None
    name = f"ckpt_C{args.cycles:05d}"
    if stop_reason == "budget_reached" and name in checkpoints \
            and checkpoints[name]["total_updates"] == total_budget \
            and (Path(checkpoints[name]["dir"]) / "model.safetensors").is_file():
        final_name = name
    complete = final_name is not None
    report = counters_report()
    peak_report = {"training_by_stream": {s: counters[s]["gpu_peak_mb"] for s in used},
                   "validation": peak["validation_mb"]}
    code_sha = {
        "trainer": trainer_sha,
        "streams": v2.file_sha256(HERE / "streams.py"),
        "cli": v2.file_sha256(HERE / "cli.py"),
        "train_v2": v2.file_sha256(V2_DIR / "train_v2.py"),
        "v2_metrics": v2.file_sha256(V2_DIR / "v2_metrics.py"),
        "archive_run": v2.file_sha256(V2_DIR / "archive_run.py"),
        "train_slog": v2.file_sha256(CODE_DIR / "scripts" / "train_slog.py"),
        "train_streams": v2.file_sha256(CODE_DIR / "scripts" / "train_streams.py"),
        "aeh_slog": v2.file_sha256(CODE_DIR / "aeh" / "slog.py"),
    }
    stream_names = {"S": "semantic_parsing_slog_only", "A": "analogy", "I": "fim_instruction_retention"}
    stream_files = {"S": "semantic_train", "A": "analogy_train", "I": "fim"}
    provenance = {
        "run_id": args.run_id,
        "experiment_id": EXPERIMENT_ID,
        "smoke": bool(args.smoke),
        "training_complete": complete,
        "stop_reason": stop_reason,
        "training_procedure": {
            "schedule": "interleaved by a fixed pattern",
            "interleave_pattern": ",".join(pattern),
            "cycles_planned": args.cycles, "cycles_done": pos["cycles_done"],
            "budget": plan,
            "streams": {s: {
                "name": stream_names[s], "file": str(files[stream_files[s]]), "sha256": sha[stream_files[s]],
                **report[s],
                "max_source_len": getattr(args, f"max_source_len_{s.lower()}"),
                "max_target_len": getattr(args, f"max_target_len_{s.lower()}"),
                **({"prefix": args.prefix} if s == "S" else {}),
            } for s in used},
            "data_order_note": (
                f"S and I: scripts/train_streams.py::make_batches with seed {args.seed} (S) and "
                f"{args.seed} + 1,000,003 (I), as in Conditions B and C. A: streams.analogy_batches with "
                f"seed {args.seed_a}. Each stream's order depends only on its own file and seed; an update "
                f"of one stream does not advance another."),
            "not_equalized": ("Dropout uses the global torch random state, which other streams' updates "
                              "advance; only the data order and the learning rate are equal across patterns."),
        },
        "validation": {
            "analogy_file": str(files["analogy_val"]) if "A" in used else None,
            "analogy_sha256": sha["analogy_val"], "analogy_examples_used": len(analogy_val),
            "fim_heldout_file": str(files["fim_heldout"]) if "I" in used else None,
            "fim_heldout_sha256": sha["fim_heldout"],
            "slog_dev_file": str(files["semantic_dev"]) if "S" in used else None,
            "slog_dev_sha256": sha["semantic_dev"], "slog_dev_rows_used": len(dev),
            "dev_subset_ids": str(files["dev_subset_ids"]) if "S" in used else None,
            "dev_subset_n": len(dev_subset) if dev_subset else None,
            "note": "monitoring only; never used to choose a checkpoint, a learning rate or the training length",
        },
        "data_checks": data_checks,
        "overlap_gate": gate,
        "checkpoint_selection": "none: fixed budget, the final checkpoint is the result",
        "checkpoint_schedule": history["schedule"],
        "checkpoint_manifest": str(manifest_file) if manifest_file.is_file() else None,
        "initialized_from": {"type": "pretrained", "repo_id": spec["repo_id"], "revision": spec["revision"],
                             "own_resume_events": history["resume_events"]},
        "base_model": {"name": args.model, "repo_id": spec["repo_id"], "revision": spec["revision"],
                       "parameters": n_params},
        "optimizer": {"name": "Adafactor", "lr": args.lr, "relative_step": False, "scale_parameter": False,
                      "warmup_init": False, "schedule": "linear warm-up counted in pattern cycles, then constant",
                      "warmup_cycles": args.warmup_cycles, "warmup_updates": args.warmup_cycles * plen,
                      "learning_rate_at_end": optimizer.param_groups[0]["lr"]},
        "max_grad_norm": args.max_grad_norm,
        "precision": "fp32",
        "physical_batch_size": args.batch_size,
        "grad_accumulation": args.grad_accum,
        "effective_batch_size": args.batch_size * args.grad_accum,
        "semantic_updates_completed": pos["stream_updates"]["S"],
        "analogy_updates_completed": pos["stream_updates"]["A"],
        "fim_updates_completed": pos["stream_updates"]["I"],
        "total_optimizer_updates": total_updates,
        "seed": args.seed, "seed_a": args.seed_a if "A" in used else None,
        "settings": settings, "settings_sha256": settings_sha,
        "checkpoints": checkpoints,
        "final_checkpoint": final_name,
        "code": {"trainer": str(Path(__file__).resolve()), "sha256": code_sha,
                 "derived_from": "scripts/experiments/SLOG_FIM_convergence_v2/train_v2.py (imported, not changed)"},
        "software": v2.software_versions(),
        "hardware": v2.hardware(),
        "peak_gpu_memory_mb": peak_report,
        "wall_clock_hours_this_session": round(hours, 3),
        "wall_clock_hours_cumulative": round(elapsed_hours(), 3),
        "non_finite": non_finite,
        "command": sys.argv,
        "finished": v2.utc_now(),
    }
    v2.write_json(out / "history.json", history)
    v2.write_json(out / "run_summary.json", {
        "experiment_id": EXPERIMENT_ID, "run_id": args.run_id, "smoke": bool(args.smoke),
        "stop_reason": stop_reason, "training_complete": complete,
        "seed": args.seed, "seed_a": args.seed_a if "A" in used else None, "learning_rate": args.lr,
        "pattern": ",".join(pattern), "cycles_planned": args.cycles, "cycles_done": pos["cycles_done"],
        "budget": plan,
        "semantic_updates": pos["stream_updates"]["S"], "analogy_updates": pos["stream_updates"]["A"],
        "fim_updates": pos["stream_updates"]["I"], "total_updates": total_updates,
        "streams": report,
        "timing": {s: {"seconds_total": report[s]["seconds"],
                       "seconds_mean_per_update": report[s]["seconds_mean_per_update"]} for s in used},
        "peak_gpu_memory_mb": peak_report,
        "validation": {"history_file": str(out / "history.json"),
                       "entries": {k: len(v) for k, v in history.items()
                                   if k.startswith(("validation_", "generation_"))},
                       "predictions_dir": str(out / "extra_val")},
        "final_checkpoint": final_name, "checkpoints": checkpoints, "ckpt_root": str(ckpt_root),
        "data_sha256": sha, "code_sha256": code_sha, "overlap_gate": gate,
        "settings_sha256": settings_sha, "resume_events": len(history["resume_events"]),
        "wall_clock_hours_cumulative": round(elapsed_hours(), 3), "finished": provenance["finished"]})
    v2.write_json(out / "aeh_provenance.json", provenance)
    log(f"DONE {args.run_id}: stop={stop_reason} cycles={pos['cycles_done']}/{args.cycles} "
        + " ".join(f"{s}={counters[s]['updates']}" for s in streams.STREAMS)
        + f" tot={total_updates} final={final_name} {hours:.2f}h")
    if stop_reason == "budget_reached":
        if complete:
            return 0
        log(f"The budget was reached but the final checkpoint {name} is not on disk; "
            f"run again with --auto-resume to write it from the resume state")
        return EXIT_FINAL_NOT_SAVED
    if stop_reason == "max_hours":
        return EXIT_MAX_HOURS
    if stop_reason.startswith("non_finite"):
        return EXIT_NON_FINITE
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
