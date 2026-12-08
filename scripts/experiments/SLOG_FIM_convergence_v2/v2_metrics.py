#!/usr/bin/env python3
"""Monitoring metrics for SLOG_FIM_convergence_v2.

Nothing here is used to choose a checkpoint or a learning rate.  Selection stays
on the SLOG development loss, exactly as in SLOG_FIM_convergence_v1.

The measurements reuse the implementations of the earlier experiments:

    SLOG generation      scripts/eval_slog.py::generate, with the same batching rule
                         as its main loop (sort by gold length, batch 8, decoding
                         budget = longest gold in the batch + 32, source limit 128)
    exact match          aeh.slog.exact_match
    index-invariant F1   aeh.lf_relational_metrics.compare_lfs / aggregate, called
                         as in scripts/analysis/evaluate_lf_relations.py
    FIM held-out loss    scripts/train_slog.py::dev_loss with the training collator
                         (source 512, target 256), batch 4
    FIM held-out match   scripts/fim/run_pilot_eval.py::eval_instruction (batch 4,
                         source 512, 256 new tokens), as in the v1 final evaluation
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import torch

CODE_DIR = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(CODE_DIR))

from aeh.lf_relational_metrics import aggregate, compare_lfs  # noqa: E402
from aeh.slog import exact_match  # noqa: E402

SLOG_BATCH_SIZE = 8
SLOG_MAX_SOURCE_LEN = 128
FIM_BATCH_SIZE = 4
FIM_MAX_SOURCE_LEN = 512
FIM_MAX_TARGET_LEN = 256


def load_script(name: str, relative_path: str):
    """Import a script of the code tree as a module (it is not a package)."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, CODE_DIR / relative_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_dev_subset(dev_records: list, ids_path: Path) -> list:
    """The fixed development subset: ids listed in the tracked JSON file."""
    ids = json.loads(Path(ids_path).read_text(encoding="utf-8"))["ids"]
    by_id = {r.id: r for r in dev_records}
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise SystemExit(f"{len(missing)} development-subset ids are not in the development file, e.g. {missing[:3]}")
    return [by_id[i] for i in ids]


def score_rows(rows: list) -> dict:
    """Exact match and index-invariant relational scores for prediction rows
    holding 'gold' and 'prediction'."""
    scored = []
    for r in rows:
        d = compare_lfs(r["gold"], r["prediction"]).to_dict()
        d["official_exact_match"] = exact_match(r["prediction"], r["gold"])
        scored.append(d)
    a = aggregate(scored)
    return {
        "n": a["n_examples"],
        "exact_match_correct": a["official_exact_match"]["correct"],
        "exact_match": a["official_exact_match"]["accuracy"],
        "micro_f1": a["relational_micro"]["f1"],
        "micro_precision": a["relational_micro"]["precision"],
        "micro_recall": a["relational_micro"]["recall"],
        "gold_atoms": a["relational_micro"]["gold_atoms"],
        "matched_atoms": a["relational_micro"]["matched"],
        "structural_equivalence": a["structural_equivalence"]["accuracy"],
        "n_scorable": a["n_scorable"],
        "n_unscorable": a["n_unscorable"],
        "alignments_unresolved": a["alignment"]["unresolved"],
    }


@torch.no_grad()
def slog_generation_eval(model, tokenizer, prefix: str, records: list, device, out_prefix: Path) -> dict:
    """Greedy decoding of `records`, batched as in scripts/eval_slog.py."""
    generate = load_script("eval_slog_v1", "scripts/eval_slog.py").generate
    model.eval()
    gold_lens = {r.id: len(ids) for r, ids in
                 zip(records, tokenizer(text_target=[r.logical_form for r in records])["input_ids"])}
    todo = sorted(records, key=lambda r: (gold_lens[r.id], len(r.sentence)))
    done = {}
    for lo in range(0, len(todo), SLOG_BATCH_SIZE):
        batch = todo[lo:lo + SLOG_BATCH_SIZE]
        max_new = max(gold_lens[r.id] for r in batch) + 32
        preds = generate(model, tokenizer, prefix, [r.sentence for r in batch], max_new,
                         SLOG_MAX_SOURCE_LEN, device)
        for r, p in zip(batch, preds):
            done[r.id] = {"id": r.id, "record_type": r.record_type, "sentence": r.sentence,
                          "gold": r.logical_form, "prediction": p, "match": exact_match(p, r.logical_form)}
    rows = [done[r.id] for r in records]
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    with Path(str(out_prefix) + ".predictions.jsonl").open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = score_rows(rows)
    summary["decoding"] = {"greedy": True, "batch_size": SLOG_BATCH_SIZE,
                           "max_new_tokens": "longest gold in batch + 32",
                           "max_source_len": SLOG_MAX_SOURCE_LEN}
    Path(str(out_prefix) + ".summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    return summary


def fim_heldout_eval(model, tokenizer, heldout_path: Path, device, out_prefix: Path) -> dict:
    """Teacher-forced loss and generated exact match on the held-out FIM items."""
    train_slog = load_script("train_slog", "scripts/train_slog.py")
    train_streams = load_script("train_streams", "scripts/train_streams.py")
    pilot_eval = load_script("run_pilot_eval_v1", "scripts/fim/run_pilot_eval.py")
    records = train_streams.load_fim(Path(heldout_path))
    collator = train_streams.InstrCollator(tokenizer, FIM_MAX_SOURCE_LEN, FIM_MAX_TARGET_LEN)
    was_training = model.training
    loss = train_slog.dev_loss(model, collator, records, FIM_BATCH_SIZE, device)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    summary = pilot_eval.eval_instruction(model, tokenizer, Path(heldout_path), FIM_BATCH_SIZE,
                                          FIM_MAX_SOURCE_LEN, FIM_MAX_TARGET_LEN, device, out_prefix)
    model.train(was_training)
    return {"n": summary["n"], "loss": loss, "exact_match_correct": summary["correct"],
            "exact_match": summary["exact_match"], "per_submix": summary["per_submix"],
            "truncated": dict(collator.truncated)}


def extra_validation(model, tokenizer, device, *, prefix: str, dev_subset: list,
                     fim_heldout: Path | None, out_dir: Path) -> dict:
    """SLOG development subset (exact match, micro-F1) and FIM held-out items
    (loss, exact match).  Leaves the model in the mode it was found in."""
    was_training = model.training
    t0 = time.time()
    result = {"slog_dev_subset": slog_generation_eval(model, tokenizer, prefix, dev_subset, device,
                                                      out_dir / "slog_dev_subset")}
    result["slog_dev_subset_seconds"] = round(time.time() - t0, 1)
    if fim_heldout is not None:
        t1 = time.time()
        result["fim_heldout"] = fim_heldout_eval(model, tokenizer, fim_heldout, device, out_dir / "fim_heldout")
        result["fim_heldout_seconds"] = round(time.time() - t1, 1)
    model.train(was_training)
    result["seconds"] = round(time.time() - t0, 1)
    (out_dir / "extra_validation.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return result
