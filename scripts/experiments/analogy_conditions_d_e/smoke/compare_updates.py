#!/usr/bin/env python3
"""Smoke-test helper: compare a run that was interrupted and resumed with the same run uninterrupted.

    compare_updates.py <uninterrupted run folder> <resumed run folder> [--repeat <second uninterrupted run folder>]

Exit code 0 only if both runs made the same updates.

Must be equal exactly: the schedule, the batches (digest), the token counts and the learning rate
of every update; the per-stream counters; the kept checkpoints. The resumed run must record at
least one resume event.

Must be close: losses, gradient norms and validation losses. GPU arithmetic is not
bit-reproducible, and from the pretrained model the small differences grow from update to update
(two uninterrupted runs with the same seeds already differ before any interruption). So two
things are checked:

  - the first update after the resume point must have the same loss within 2e-3. Its loss is
    computed before any weight changes again, so it shows that weights, optimizer state and the
    random state for dropout were restored (a different dropout mask alone moves it by far more);
  - every other difference must be within 2e-3, or, when --repeat is given, within four times the
    largest difference between the two uninterrupted runs for the same quantity. That is: the
    resumed run may differ from the uninterrupted one about as much as the uninterrupted one
    differs from itself, and no more.

(Method of SLOG_FIM_convergence_v2/smoke/compare_updates.py, with the noise of a repeated run
measured instead of assumed.)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

EXACT = ("cycle", "stream", "stream_update", "S", "A", "I", "clipped", "lr_applied", "examples", "src_tokens",
         "tgt_tokens", "max_src_len", "max_tgt_len", "truncated_sources", "truncated_targets", "batch_digest")
# "clipped" is exact in principle, but it is decided by the gradient norm; see exact_fields().
CLOSE = ("loss_last", "loss_mean", "grad_norm")
TOLERANCE = 2e-3
NOISE_FACTOR = 4.0
VALIDATION_KEYS = ("validation_analogy", "validation_fim_heldout", "validation_slog_dev")


def updates(run: Path) -> dict:
    rows = [json.loads(line) for line in (run / "updates.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()]
    by_total = {r["total"]: r for r in rows}
    if len(by_total) != len(rows):
        raise SystemExit(f"{run}: an update number appears more than once in updates.jsonl")
    return by_total


def relative(a: float, b: float) -> float:
    return abs(a - b) / max(abs(a), 1e-9)


def history(run: Path) -> dict:
    return json.loads((run / "history.json").read_text(encoding="utf-8"))


def differences(a_dir: Path, b_dir: Path) -> dict:
    """Largest relative difference of each close quantity between two runs, and the exact mismatches."""
    a, b = updates(a_dir), updates(b_dir)
    shared = sorted(set(a) & set(b))
    mismatches = [(k, f, a[k][f], b[k][f]) for k in shared for f in EXACT if a[k][f] != b[k][f]]
    out = {"same_numbering": sorted(a) == sorted(b) == list(range(1, len(a) + 1)), "updates": (len(a), len(b)),
           "mismatches": mismatches,
           "close": {f: max([relative(a[k][f], b[k][f]) for k in shared] or [0.0]) for f in CLOSE},
           "per_update_loss_mean": {k: relative(a[k]["loss_mean"], b[k]["loss_mean"]) for k in shared},
           "validation": {}, "validation_same_points": True}
    ha, hb = history(a_dir), history(b_dir)
    for key in VALIDATION_KEYS:
        va = {e["total_updates"]: e["loss"] for e in ha.get(key, [])}
        vb = {e["total_updates"]: e["loss"] for e in hb.get(key, [])}
        out["validation_same_points"] &= sorted(va) == sorted(vb)
        out["validation"][key] = max([relative(va[t], vb[t]) for t in va if t in vb] or [0.0])
    return out


def exact_fields(mismatches: list, a_dir: Path) -> list:
    """Mismatches that count. "clipped" may differ only where the gradient norm is at the clipping limit."""
    rows = updates(a_dir)
    provenance = a_dir / "aeh_provenance.json"
    limit = json.loads(provenance.read_text(encoding="utf-8")).get("max_grad_norm") if provenance.is_file() else None
    kept = []
    for k, field, x, y in mismatches:
        if field == "clipped" and limit and relative(rows[k]["grad_norm"], limit) < 0.05:
            continue
        kept.append((k, field, x, y))
    return kept


def compare(a_dir: Path, b_dir: Path, repeat_dir: Path | None = None) -> bool:
    d = differences(a_dir, b_dir)
    ok = d["same_numbering"]
    print(f"updates: {d['updates'][0]} uninterrupted, {d['updates'][1]} resumed; same numbering: {ok}")
    bad = exact_fields(d["mismatches"], a_dir)
    for k, field, x, y in bad[:10]:
        print(f"  update {k} field {field}: {x!r} vs {y!r}")
    print(f"mismatched exact fields {len(bad)}")
    ok &= not bad

    allowed = {f: TOLERANCE for f in CLOSE}
    allowed_val = {k: TOLERANCE for k in VALIDATION_KEYS}
    if repeat_dir is not None:
        noise = differences(a_dir, repeat_dir)
        noise_bad = exact_fields(noise["mismatches"], a_dir)
        print(f"two uninterrupted runs: mismatched exact fields {len(noise_bad)}; largest relative difference "
              + ", ".join(f"{f} {noise['close'][f]:.2e}" for f in CLOSE)
              + "; " + ", ".join(f"{k} {v:.2e}" for k, v in noise["validation"].items()))
        ok &= not noise_bad and noise["same_numbering"]
        allowed = {f: max(TOLERANCE, NOISE_FACTOR * noise["close"][f]) for f in CLOSE}
        allowed_val = {k: max(TOLERANCE, NOISE_FACTOR * noise["validation"][k]) for k in VALIDATION_KEYS}
    for f in CLOSE:
        within = d["close"][f] <= allowed[f]
        print(f"{f}: largest relative difference {d['close'][f]:.2e} (allowed {allowed[f]:.2e}) {'ok' if within else 'TOO LARGE'}")
        ok &= within
    for key in VALIDATION_KEYS:
        within = d["validation"][key] <= allowed_val[key]
        print(f"{key}: largest relative difference {d['validation'][key]:.2e} (allowed {allowed_val[key]:.2e}) "
              f"{'ok' if within else 'TOO LARGE'}")
        ok &= within
    ok &= d["validation_same_points"]

    ha, hb = history(a_dir), history(b_dir)
    events = hb.get("resume_events", [])
    print(f"resume events: uninterrupted {len(ha.get('resume_events', []))}, resumed {len(events)}")
    ok &= len(events) >= 1 and not ha.get("resume_events")
    for event in events:
        first = int(event["total_updates"]) + 1
        if first in d["per_update_loss_mean"]:
            diff = d["per_update_loss_mean"][first]
            within = diff <= TOLERANCE
            print(f"first update after the resume point (update {first}): loss differs by {diff:.2e} "
                  f"(allowed {TOLERANCE:.0e}) {'ok' if within else 'TOO LARGE: the state was not restored exactly'}")
            ok &= within

    ca = json.loads((a_dir / "run_summary.json").read_text(encoding="utf-8"))
    cb = json.loads((b_dir / "run_summary.json").read_text(encoding="utf-8"))
    for s in ("S", "A", "I"):
        ea = {k: v for k, v in ca["streams"][s].items() if k not in ("seconds", "seconds_mean_per_update", "gpu_peak_mb")}
        eb = {k: v for k, v in cb["streams"][s].items() if k not in ("seconds", "seconds_mean_per_update", "gpu_peak_mb")}
        if ea != eb:
            print(f"  per-stream counters of {s} differ: {ea} vs {eb}")
            ok = False
    print(f"final checkpoint: {ca.get('final_checkpoint')} vs {cb.get('final_checkpoint')}; "
          f"kept: {sorted(ca['checkpoints'])} vs {sorted(cb['checkpoints'])}")
    ok &= ca.get("final_checkpoint") is not None and ca.get("final_checkpoint") == cb.get("final_checkpoint")
    ok &= sorted(ca["checkpoints"]) == sorted(cb["checkpoints"])
    return bool(ok)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("uninterrupted", type=Path)
    ap.add_argument("resumed", type=Path)
    ap.add_argument("--repeat", type=Path, default=None, help="a second uninterrupted run with the same settings")
    args = ap.parse_args()
    ok = compare(args.uninterrupted, args.resumed, args.repeat)
    print("COMPARE", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
