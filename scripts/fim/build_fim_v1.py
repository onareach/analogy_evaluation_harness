#!/usr/bin/env python3
"""Build FIM v1: a reproducible, contamination-filtered Flan Collection subset.

Streams the five official Flan Collection submixes published by the Data Provenance
Initiative (the same templated mixtures linked from google-research/FLAN v2), samples
a fixed number of examples under Longpre et al. (2023) mixing rates, excludes tasks
that collide with AEH evaluation material, and writes:

    data/fim/v1/
      fim_v1.jsonl                 canonical examples
      fim_v1.manifest.json         construction provenance
      fim_v1.task_mix.json         per-task counts
      fim_v1.construction_report.md

Usage (on the instance, with network):
    python scripts/fim/build_fim_v1.py --out ~/aeh/data/fim/v1 --n 12000

Does not download the full Flan Collection. Does not invent substitute datasets.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import re
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Mixing rates from google-research/FLAN flan/v2/run_example.py (Longpre et al. 2023).
SUBMIX_RATES = {
    "flan2021": 0.40,
    "t0": 0.32,
    "niv2": 0.20,
    "cot": 0.05,
    "dialog": 0.03,
}
REPOS = {
    "flan2021": "DataProvenanceInitiative/flan2021_submix_original",
    "t0": "DataProvenanceInitiative/t0_submix_original",
    "niv2": "DataProvenanceInitiative/niv2_submix_original",
    "cot": "DataProvenanceInitiative/cot_submix_original",
    "dialog": "DataProvenanceInitiative/dialog_submix_original",
}
# Prefer the official opt/noopt × zs/fs varieties in equal measure when present.
PREFERRED_TEMPLATES = ("zs_opt", "fs_opt", "zs_noopt", "fs_noopt")

# Tasks that must not enter FIM: AEH controls (PIQA, COPA), direct analogy training,
# and Lake & Baroni's SCAN command tasks in NIv2 (name collision with AEH's SCAN analogies).
BLOCK_TASK = re.compile(
    r"(piqa|copa|xcopa|analog|analogy|bats|analobench|relbert|"
    r"task1[12][0-9]{2}_bard_analogical|"
    r"task12[6-9]_scan_|task13[01]_scan_)",
    re.I,
)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def blocked(task_name: str) -> bool:
    return bool(BLOCK_TASK.search(task_name or ""))


def example_id(submix: str, task: str, template: str, inputs: str, targets: str) -> str:
    raw = f"{submix}|{task}|{template}|{inputs}|{targets}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def sample_submix(repo: str, submix: str, n_want: int, seed: int, scan_cap: int) -> tuple[list[dict], dict]:
    """Reservoir-sample n_want eligible examples from one streamed submix.

    Algorithm: classic reservoir sampling over eligible rows (Vitter), then a
    light rebalance that prefers equal counts across template types that appear
    in the reservoir when that is possible without changing the sample size.
    """
    from datasets import load_dataset

    rng = random.Random(int(hashlib.sha256(f"{seed}|{submix}".encode()).hexdigest()[:16], 16))
    ds = load_dataset(repo, split="train", streaming=True)
    reservoir: list[dict] = []
    seen = eligible = blocked_n = 0
    blocked_tasks = collections.Counter()
    template_seen = collections.Counter()

    for ex in ds:
        seen += 1
        task = ex.get("task_name") or ""
        tmpl = ex.get("template_type") or "unknown"
        template_seen[tmpl] += 1
        if blocked(task):
            blocked_n += 1
            blocked_tasks[task] += 1
        else:
            inputs, targets = ex.get("inputs") or "", ex.get("targets") or ""
            if str(inputs).strip() and str(targets).strip():
                eligible += 1
                item = {
                    "id": example_id(submix, task, tmpl, str(inputs), str(targets)),
                    "submix": submix,
                    "task_source": ex.get("task_source"),
                    "task_name": task,
                    "template_type": tmpl,
                    "inputs": str(inputs),
                    "targets": str(targets),
                    "source_repo": repo,
                }
                if len(reservoir) < n_want:
                    reservoir.append(item)
                else:
                    j = rng.randrange(eligible)
                    if j < n_want:
                        reservoir[j] = item
        if seen >= scan_cap:
            break

    if len(reservoir) < n_want:
        raise RuntimeError(f"{submix}: only {len(reservoir)}/{n_want} eligible in first {seen} rows")

    # Prefer a mix of template types when the reservoir allows it.
    by_tmpl = collections.defaultdict(list)
    for item in reservoir:
        by_tmpl[item["template_type"]].append(item)
    for bucket in by_tmpl.values():
        rng.shuffle(bucket)
    order = [t for t in PREFERRED_TEMPLATES if by_tmpl.get(t)] or sorted(by_tmpl)
    chosen, i = [], 0
    while len(chosen) < n_want:
        bucket = by_tmpl[order[i % len(order)]]
        if bucket:
            chosen.append(bucket.pop())
        i += 1
        if i > n_want * 50:
            break
    if len(chosen) < n_want:
        leftover = [x for b in by_tmpl.values() for x in b]
        rng.shuffle(leftover)
        chosen.extend(leftover[: n_want - len(chosen)])
    assert len(chosen) == n_want

    stats = {
        "rows_scanned": seen,
        "eligible_seen": eligible,
        "blocked_rows": blocked_n,
        "blocked_tasks": dict(blocked_tasks.most_common()),
        "template_counts_in_scan": dict(template_seen),
        "tasks_in_sample": dict(collections.Counter(x["task_name"] for x in chosen)),
        "templates_in_sample": dict(collections.Counter(x["template_type"] for x in chosen)),
    }
    return chosen, stats


def token_stats(examples: list[dict], tokenizer_name: str, revision: str) -> dict:
    """Approximate token lengths with the FLAN-T5 tokenizer (same revision as the study model)."""
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(tokenizer_name, revision=revision)
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}", "note": "token lengths not computed"}
    src, tgt = [], []
    for ex in examples:
        src.append(len(tok(ex["inputs"], add_special_tokens=True)["input_ids"]))
        tgt.append(len(tok(ex["targets"], add_special_tokens=True)["input_ids"]))
    def summary(xs):
        xs = sorted(xs)
        return {"n": len(xs), "min": xs[0], "p50": xs[len(xs)//2], "p90": xs[int(len(xs)*0.9)],
                "p99": xs[int(len(xs)*0.99)], "max": xs[-1], "mean": round(statistics.fmean(xs), 2)}
    return {"tokenizer": tokenizer_name, "revision": revision,
            "source_tokens": summary(src), "target_tokens": summary(tgt)}


def write_report(out: Path, manifest: dict) -> None:
    lines = [
        "# FIM v1 construction report",
        "",
        f"Built: {manifest['built_utc']}",
        f"Examples: {manifest['n_examples']}",
        f"Seed: {manifest['seed']}",
        "",
        "## Sources",
        "",
        "Official Flan Collection submixes (Data Provenance Initiative mirrors of the",
        "google-research/FLAN v2 mixtures). Mixing rates follow Longpre et al. (2023) /",
        "`flan/v2/run_example.py`.",
        "",
        "| Submix | Rate | Repo | Examples | Rows scanned | Blocked rows |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for name, rate in SUBMIX_RATES.items():
        s = manifest["submixes"][name]
        lines.append(f"| {name} | {rate:.2f} | `{s['repo']}` | {s['n']} | {s['stats']['rows_scanned']} | {s['stats']['blocked_rows']} |")
    lines += [
        "",
        "## Exclusions",
        "",
        "Task names matching PIQA, COPA/XCOPA, analogical-reasoning (NIv2 bard),",
        "or Lake & Baroni SCAN command tasks were excluded. See `block_pattern` in the manifest.",
        "",
        "## Checksums",
        "",
        f"- `fim_v1.jsonl` SHA-256: `{manifest['files']['fim_v1.jsonl']['sha256']}`",
        f"- bytes: {manifest['files']['fim_v1.jsonl']['bytes']}",
        "",
    ]
    if "token_lengths" in manifest and "error" not in manifest["token_lengths"]:
        tl = manifest["token_lengths"]
        lines += [
            "## Token lengths (FLAN-T5 tokenizer)",
            "",
            f"Source p50/p90/max: {tl['source_tokens']['p50']}/{tl['source_tokens']['p90']}/{tl['source_tokens']['max']}",
            f"Target p50/p90/max: {tl['target_tokens']['p50']}/{tl['target_tokens']['p90']}/{tl['target_tokens']['max']}",
            "",
        ]
    lines += [
        "## Unresolved concerns",
        "",
        "- Component dataset licenses vary; see `scripts/fim/hf_license_lookup_2026-11-21.json`.",
        "- Streaming sample is not a full epoch of each submix; FIM v1 is a fixed subset, not the full Flan Collection.",
        "- NIv2 Lake-SCAN tasks were excluded by name; they are not AEH's Czinczoll SCAN analogy benchmark.",
        "- Overlap audit against AEH evaluation text is a separate step (`scripts/fim/audit_fim_overlap.py`).",
        "",
    ]
    (out / "fim_v1.construction_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=12000, help="canonical example count")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--scan-cap", type=int, default=250000,
                    help="max rows to stream per submix (keeps construction bounded)")
    ap.add_argument("--tokenizer", default="google/flan-t5-large")
    ap.add_argument("--tokenizer-revision", default="0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a")
    ap.add_argument("--skip-token-stats", action="store_true")
    args = ap.parse_args()

    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    # Allocate counts; last submix absorbs rounding.
    names = list(SUBMIX_RATES)
    counts = {n: int(args.n * SUBMIX_RATES[n]) for n in names[:-1]}
    counts[names[-1]] = args.n - sum(counts.values())

    all_examples = []
    submix_info = {}
    for name in names:
        n_want = counts[name]
        print(f"== sampling {name}: {n_want} from {REPOS[name]}", flush=True)
        chosen, stats = sample_submix(REPOS[name], name, n_want, args.seed, args.scan_cap)
        assert len(chosen) == n_want
        all_examples.extend(chosen)
        submix_info[name] = {"repo": REPOS[name], "rate": SUBMIX_RATES[name], "n": n_want, "stats": stats}
        print(f"   scanned {stats['rows_scanned']}, blocked {stats['blocked_rows']}, "
              f"tasks in sample {len(stats['tasks_in_sample'])}", flush=True)

    # Deterministic final order.
    rng = random.Random(args.seed)
    rng.shuffle(all_examples)
    # Stable ids already; drop accidental duplicates.
    dedup, seen_ids = [], set()
    for ex in all_examples:
        if ex["id"] in seen_ids:
            continue
        seen_ids.add(ex["id"])
        dedup.append(ex)
    if len(dedup) != args.n:
        print(f"warning: {args.n - len(dedup)} duplicates removed; topping up not attempted", flush=True)
    all_examples = dedup

    jsonl = out / "fim_v1.jsonl"
    with jsonl.open("w", encoding="utf-8") as fh:
        for ex in all_examples:
            fh.write(json.dumps(ex, ensure_ascii=False) + "\n")

    task_mix = {
        "by_submix": {n: submix_info[n]["n"] for n in names},
        "by_task": dict(collections.Counter(ex["task_name"] for ex in all_examples).most_common()),
        "by_template": dict(collections.Counter(ex["template_type"] for ex in all_examples)),
        "by_submix_and_template": {
            n: dict(collections.Counter(ex["template_type"] for ex in all_examples if ex["submix"] == n))
            for n in names
        },
    }
    (out / "fim_v1.task_mix.json").write_text(json.dumps(task_mix, indent=1) + "\n", encoding="utf-8")

    token_lengths = {"skipped": True}
    if not args.skip_token_stats:
        print("== token length stats", flush=True)
        token_lengths = token_stats(all_examples, args.tokenizer, args.tokenizer_revision)

    manifest = {
        "dataset_id": "fim_v1",
        "what_this_is": "AEH FLAN Instruction Mixture v1: a fixed, contamination-filtered subset of the Flan Collection for instruction-rehearsal experiments",
        "built_utc": utc_now(),
        "builder": "scripts/fim/build_fim_v1.py",
        "seed": args.seed,
        "n_examples": len(all_examples),
        "mixing_rates": SUBMIX_RATES,
        "mixing_rates_source": "google-research/FLAN flan/v2/run_example.py flan2022_submix",
        "block_pattern": BLOCK_TASK.pattern,
        "block_rationale": [
            "PIQA and COPA are AEH control benchmarks",
            "NIv2 bard analogical_reasoning tasks are direct analogy training",
            "NIv2 Lake-SCAN command tasks share the name SCAN with AEH's analogy benchmark and are excluded",
        ],
        "submixes": submix_info,
        "token_lengths": token_lengths,
        "scan_cap_per_submix": args.scan_cap,
        "wall_clock_seconds": round(time.time() - started, 1),
        "files": {
            "fim_v1.jsonl": {"bytes": jsonl.stat().st_size, "sha256": sha256_file(jsonl)},
        },
        "notes": [
            "conceptofmind/*_submix_original mirrors returned 401 without a Hugging Face token on 2026-11-21; "
            "DataProvenanceInitiative mirrors of the same Flan Collection submixes were used instead",
            "This is not the full Flan Collection; it is a reproducible subset sized for AEH pilots",
        ],
    }
    (out / "fim_v1.manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    write_report(out, manifest)
    print(f"wrote {jsonl} ({len(all_examples)} examples, sha256 {manifest['files']['fim_v1.jsonl']['sha256'][:16]}…)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
