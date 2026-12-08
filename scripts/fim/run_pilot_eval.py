#!/usr/bin/env python3
"""Evaluate one FIM-pilot checkpoint on the fixed pilot development subsets.

Writes under results/fim_pilot/<run_id>/ (never inside archived A/B/CS* folders).
Analogy scoring uses the frozen aeh.run harness (likelihood / calibrated / letter).
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import torch

CODE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(CODE_DIR))

from aeh import AEH_ROOT  # noqa: E402
from aeh.models import load_model, read_config  # noqa: E402
from aeh.slog import SlogRecord, normalize_lf  # noqa: E402

import importlib.util
_spec = importlib.util.spec_from_file_location("eval_slog", CODE_DIR / "scripts" / "eval_slog.py")
_es = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_es)
generate = _es.generate


def wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    if n <= 0:
        return None
    p = k / n
    den = 1 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round((centre - margin) / den, 4), round((centre + margin) / den, 4)]


def load_tsv(path: Path) -> list[SlogRecord]:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            rtype = parts[2].strip() if len(parts) >= 3 else "unknown"
            rows.append(SlogRecord(f"pilot/{path.stem}/{i}", "pilot", parts[0], parts[1], rtype))
    return rows


def eval_semantic(model, tokenizer, prefix, records, batch_size, max_source_len, device, out_prefix: Path):
    preds_path = Path(str(out_prefix) + ".predictions.jsonl")
    done = {}
    if preds_path.is_file():
        for line in preds_path.open(encoding="utf-8"):
            row = json.loads(line)
            done[row["id"]] = row
    todo = [r for r in records if r.id not in done]
    with preds_path.open("a", encoding="utf-8") as fh:
        for lo in range(0, len(todo), batch_size):
            batch = todo[lo:lo + batch_size]
            gold_tok = tokenizer([r.logical_form for r in batch], add_special_tokens=False)["input_ids"]
            max_new = max(len(t) for t in gold_tok) + 32
            texts = generate(model, tokenizer, prefix, [r.sentence for r in batch],
                             max_new, max_source_len, device)
            for r, pred in zip(batch, texts):
                match = normalize_lf(pred) == normalize_lf(r.logical_form)
                row = {"id": r.id, "record_type": r.record_type, "sentence": r.sentence,
                       "gold": r.logical_form, "prediction": pred, "match": match}
                done[r.id] = row
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    by_type = defaultdict(lambda: {"n": 0, "correct": 0})
    for row in done.values():
        by_type[row["record_type"]]["n"] += 1
        by_type[row["record_type"]]["correct"] += int(row["match"])
    n = len(done)
    correct = sum(int(r["match"]) for r in done.values())
    summary = {
        "n": n, "correct": correct,
        "exact_match": correct / n if n else None,
        "wilson_95": wilson(correct, n),
        "per_type": {k: {**v, "exact_match": v["correct"] / v["n"] if v["n"] else None}
                     for k, v in sorted(by_type.items())},
    }
    Path(str(out_prefix) + ".summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def eval_analogy_via_harness(model_dir: Path, id_map: dict, out_dir: Path, cfg) -> dict:
    """Frozen prompts/scoring via `python -m aeh.run` with --ids filters."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ids_dir = out_dir / "_ids"
    ids_dir.mkdir(exist_ok=True)
    ev = cfg.get("eval", {})
    combined = out_dir / "analogy.jsonl"
    # Fresh run file for this checkpoint (resumable within the file).
    for bench, ids in sorted(id_map.items()):
        id_file = ids_dir / f"{bench}.ids"
        id_file.write_text("\n".join(ids) + "\n", encoding="utf-8")
        split = "dev" if bench in ("arn", "analobench") else "valid"
        cmd = [
            sys.executable, "-m", "aeh.run",
            "--model", str(model_dir),
            "--benchmarks", bench,
            "--split", split,
            "--ids", str(id_file),
            "--out", str(combined),
            "--template", str(ev.get("template", "bare")),
            "--shots", str(ev.get("shots", 1)),
            "--methods", "likelihood", "calibrated", "letter",
            "--batch-size", str(ev.get("batch_size", 8)),
            "--seed", str(ev.get("seed", 0)),
        ]
        print(" ".join(cmd), flush=True)
        subprocess.check_call(cmd, cwd=str(CODE_DIR))

    method = "likelihood"
    by_bench = defaultdict(lambda: {"n": 0, "correct": 0})
    rows = [json.loads(l) for l in combined.read_text(encoding="utf-8").splitlines() if l.strip()]
    for row in rows:
        by_bench[row["benchmark"]]["n"] += 1
        by_bench[row["benchmark"]]["correct"] += int(row["pred"][method] == row["answer"])
    n = len(rows)
    correct = sum(int(r["pred"][method] == r["answer"]) for r in rows)
    summary = {
        "method": method, "n": n, "correct": correct,
        "accuracy": correct / n if n else None,
        "wilson_95": wilson(correct, n),
        "per_benchmark": {k: {**v, "accuracy": v["correct"] / v["n"] if v["n"] else None}
                          for k, v in sorted(by_bench.items())},
        "jsonl": str(combined),
        "note": "Frozen AEH eval config (template/shots/methods from config.yaml)",
    }
    (out_dir / "analogy.summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


@torch.no_grad()
def eval_instruction(model, tokenizer, heldout: Path, batch_size, max_source_len, max_new, device, out_prefix: Path):
    examples = [json.loads(l) for l in heldout.read_text(encoding="utf-8").splitlines() if l.strip()]
    preds_path = Path(str(out_prefix) + ".predictions.jsonl")
    done = {}
    if preds_path.is_file():
        for line in preds_path.open(encoding="utf-8"):
            row = json.loads(line)
            done[row["id"]] = row
    todo = [ex for ex in examples if ex["id"] not in done]
    model.eval()
    with preds_path.open("a", encoding="utf-8") as fh:
        for lo in range(0, len(todo), batch_size):
            batch = todo[lo:lo + batch_size]
            enc = tokenizer([ex["inputs"] for ex in batch], max_length=max_source_len,
                            truncation=True, padding=True, return_tensors="pt").to(device)
            out = model.generate(**enc, max_new_tokens=max_new, num_beams=1, do_sample=False)
            texts = tokenizer.batch_decode(out, skip_special_tokens=True)
            for ex, pred in zip(batch, texts):
                gold = " ".join(ex["targets"].split())
                pred_n = " ".join(pred.split())
                row = {"id": ex["id"], "task_name": ex.get("task_name"), "submix": ex.get("submix"),
                       "gold": ex["targets"], "prediction": pred, "match": gold == pred_n}
                done[ex["id"]] = row
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    n = len(done)
    correct = sum(int(r["match"]) for r in done.values())
    by_sub = defaultdict(lambda: {"n": 0, "correct": 0})
    for r in done.values():
        by_sub[r.get("submix") or "?"]["n"] += 1
        by_sub[r.get("submix") or "?"]["correct"] += int(r["match"])
    summary = {
        "n": n, "correct": correct, "exact_match": correct / n if n else None,
        "wilson_95": wilson(correct, n),
        "per_submix": {k: {**v, "exact_match": v["correct"] / v["n"] if v["n"] else None}
                       for k, v in sorted(by_sub.items())},
    }
    Path(str(out_prefix) + ".summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def prefix_for(model_dir: Path, cfg) -> str:
    prov = model_dir / "aeh_provenance.json"
    if prov.is_file():
        data = json.loads(prov.read_text(encoding="utf-8"))
        streams = data.get("training_procedure", {}).get("streams", {})
        if "S" in streams and streams["S"].get("prefix"):
            return streams["S"]["prefix"]
        if data.get("prefix"):
            return data["prefix"]
    return cfg.get("slog", {}).get("prefix", "Translate this sentence into a logical form: ")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--eval-root", type=Path,
                    default=Path(AEH_ROOT) / "data/fim/v1/pilot_eval")
    ap.add_argument("--out-root", type=Path,
                    default=Path(AEH_ROOT) / "results/fim_pilot")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--device", default=None)
    ap.add_argument("--skip-analogy", action="store_true")
    ap.add_argument("--skip-instruction", action="store_true")
    ap.add_argument("--skip-semantic", action="store_true")
    args = ap.parse_args()

    cfg = read_config()
    model_dir = args.model.expanduser()
    out = args.out_root.expanduser() / args.run_id
    out.mkdir(parents=True, exist_ok=True)
    eval_root = args.eval_root.expanduser()

    model, tokenizer, info = load_model(str(model_dir), args.device)
    device = torch.device(info["device"])
    model.eval()
    prefix = prefix_for(model_dir, cfg)
    bundle = {
        "run_id": args.run_id,
        "model": str(model_dir),
        "model_info": info,
        "prefix": prefix,
        "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "eval_manifest": str(eval_root / "manifest.json"),
    }

    if not args.skip_semantic:
        ordinary = load_tsv(eval_root / "semantic_ordinary.tsv")
        bundle["semantic_ordinary"] = eval_semantic(
            model, tokenizer, prefix, ordinary, args.batch_size, 128, device,
            out / "semantic_ordinary")
        gen = load_tsv(eval_root / "semantic_gen.tsv")
        bundle["semantic_gen"] = eval_semantic(
            model, tokenizer, prefix, gen, args.batch_size, 128, device,
            out / "semantic_gen")

    if not args.skip_instruction:
        bundle["instruction"] = eval_instruction(
            model, tokenizer, eval_root / "instr_heldout.jsonl",
            args.batch_size, 512, 256, device, out / "instruction")

    # Free GPU before spawning aeh.run subprocesses (they reload the model).
    if not args.skip_analogy:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        id_map = json.loads((eval_root / "analogy_ids.json").read_text())["ids"]
        bundle["analogy"] = eval_analogy_via_harness(model_dir, id_map, out, cfg)

    bundle["finished"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    (out / "pilot_eval_bundle.json").write_text(json.dumps(bundle, indent=1) + "\n")
    print(json.dumps({k: bundle[k] for k in bundle if k in (
        "run_id", "semantic_ordinary", "semantic_gen", "analogy", "instruction")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
