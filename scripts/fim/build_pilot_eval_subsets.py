#!/usr/bin/env python3
"""Build fixed, stratified FIM-pilot development evaluation subsets.

Writes under data/fim/v1/pilot_eval/ (never inside archived experiment folders):

  semantic_ordinary.tsv   — stratified sample of COGS/SLOG-style LF from cogs_LF/dev
  semantic_gen.tsv        — per-case sample from SLOG gen_cogsLF (not the full 17k/21k)
  analogy_ids.json        — id lists from genuine validation / prompt-selection slices
  instr_heldout.jsonl     — FIM length-ok examples held out of the pilot train view
  fim_v1_train_pilot_exheld.jsonl — train view minus held-out (used by all schedules)
  manifest.json

Does not touch official final test sets as a tuning target; pilot reporting uses
these fixed subsets only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(CODE_DIR))

from aeh import AEH_ROOT  # noqa: E402
from aeh.datasets import load  # noqa: E402
from aeh.slog import load_split as load_slog_split  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_tsv(path: Path, rows: list[tuple[str, str, str]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for sent, lf, rtype in rows:
            fh.write(f"{sent}\t{lf}\t{rtype}\n")


def sample_dev_ordinary(dev_tsv: Path, per_type: int, seed: int) -> list[tuple[str, str, str]]:
    by: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    with dev_tsv.open(encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            rtype = parts[2].strip() if len(parts) >= 3 and parts[2].strip() else "unknown"
            by[rtype].append((parts[0], parts[1], rtype))
    rng = random.Random(seed)
    out = []
    for rtype in sorted(by):
        pool = by[rtype]
        k = min(per_type, len(pool))
        out.extend(rng.sample(pool, k))
    rng.shuffle(out)
    return out


def sample_gen(per_case: int, seed: int) -> list[tuple[str, str, str]]:
    """Sample from SLOG gen via aeh.slog (handles the README-published zip password)."""
    records = load_slog_split("gen")
    by: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for r in records:
        by[r.record_type].append((r.sentence, r.logical_form, r.record_type))
    rng = random.Random(seed)
    out = []
    for case in sorted(by):
        pool = by[case]
        k = min(per_case, len(pool))
        out.extend(rng.sample(pool, k))
    rng.shuffle(out)
    return out


def analogy_dev_ids(seed: int, word_per_bench: int) -> dict:
    """Use validation splits for RelBERT word benches; ARN/AnaloBench prompt-selection slices."""
    rng = random.Random(seed)
    out: dict[str, list[str]] = {}
    for name in ("sat", "u2", "u4", "google", "bats"):
        items = load(name, "valid")
        ids = [it.id for it in items]
        k = min(word_per_bench, len(ids))
        out[name] = sorted(rng.sample(ids, k)) if k < len(ids) else sorted(ids)
    # Genuine development / prompt-selection slices (not official final test reporting)
    out["arn"] = sorted(it.id for it in load("arn", "dev"))
    out["analobench"] = sorted(it.id for it in load("analobench", "dev"))
    return out


def split_fim_heldout(pilot_jsonl: Path, n_heldout: int, seed: int, out_dir: Path) -> dict:
    rows = []
    with pilot_jsonl.open(encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{pilot_jsonl}:{i}: {exc}") from exc
    rng = random.Random(seed)
    ids = [r["id"] for r in rows]
    held_ids = set(rng.sample(ids, min(n_heldout, len(ids))))
    held = [r for r in rows if r["id"] in held_ids]
    train = [r for r in rows if r["id"] not in held_ids]
    held_path = out_dir / "instr_heldout.jsonl"
    train_path = out_dir.parent / "fim_v1_train_pilot_exheld.jsonl"
    with held_path.open("w", encoding="utf-8") as fh:
        for r in held:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with train_path.open("w", encoding="utf-8") as fh:
        for r in train:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {
        "heldout": str(held_path),
        "heldout_n": len(held),
        "heldout_sha256": sha256(held_path),
        "train_exheld": str(train_path),
        "train_exheld_n": len(train),
        "train_exheld_sha256": sha256(train_path),
        "seed": seed,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path,
                    default=Path(AEH_ROOT) / "data/fim/v1/pilot_eval")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ordinary-per-type", type=int, default=40)
    ap.add_argument("--gen-per-case", type=int, default=15)
    ap.add_argument("--word-per-bench", type=int, default=40)
    ap.add_argument("--instr-heldout", type=int, default=200)
    ap.add_argument("--fim-pilot", type=Path,
                    default=Path(AEH_ROOT) / "data/fim/v1/fim_v1_train_pilot.jsonl")
    args = ap.parse_args()

    out = args.out_dir.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    root = Path(AEH_ROOT)

    ordinary = sample_dev_ordinary(
        root / "data/raw/slog/data/cogs_LF/dev.tsv", args.ordinary_per_type, args.seed)
    write_tsv(out / "semantic_ordinary.tsv", ordinary)

    gen_rows = sample_gen(args.gen_per_case, args.seed + 1)
    write_tsv(out / "semantic_gen.tsv", gen_rows)

    analogy = analogy_dev_ids(args.seed + 2, args.word_per_bench)
    (out / "analogy_ids.json").write_text(
        json.dumps({"seed": args.seed + 2, "word_per_bench": args.word_per_bench,
                    "note": "RelBERT validation samples + ARN/AnaloBench prompt-selection dev slices",
                    "ids": analogy,
                    "counts": {k: len(v) for k, v in analogy.items()}}, indent=1) + "\n",
        encoding="utf-8")

    fim_info = split_fim_heldout(args.fim_pilot.expanduser(), args.instr_heldout, args.seed + 3, out)

    manifest = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": args.seed,
        "semantic_ordinary": {
            "path": str(out / "semantic_ordinary.tsv"),
            "n": len(ordinary),
            "per_type_cap": args.ordinary_per_type,
            "source": "data/raw/slog/data/cogs_LF/dev.tsv",
            "sha256": sha256(out / "semantic_ordinary.tsv"),
        },
        "semantic_gen": {
            "path": str(out / "semantic_gen.tsv"),
            "n": len(gen_rows),
            "per_case_cap": args.gen_per_case,
            "source": "aeh.slog.load_split('gen') -> gen_cogsLF.tsv (password-protected zip; README password)",
            "sha256": sha256(out / "semantic_gen.tsv"),
            "cases": sorted({r[2] for r in gen_rows}),
        },
        "analogy": {
            "path": str(out / "analogy_ids.json"),
            "counts": {k: len(v) for k, v in analogy.items()},
            "total_items": sum(len(v) for v in analogy.values()),
        },
        "instruction_heldout": fim_info,
        "policy": [
            "Do not repeatedly tune against official final test / full gen batteries",
            "All pilot models evaluated on identical items",
            "All ordering schedules use fim_v1_train_pilot_exheld.jsonl (same I examples)",
        ],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: manifest[k] if k != "analogy" else manifest["analogy"]["counts"]
                      for k in ("semantic_ordinary", "semantic_gen", "analogy", "instruction_heldout")},
                     indent=1, default=str))
    print(f"wrote {out / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
