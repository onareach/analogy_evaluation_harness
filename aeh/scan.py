"""SCAN (Scientific and Creative Analogies) as an AEH word-analogy benchmark.

    python -m aeh.scan                 # mapping table, candidate-count distribution, checks
    python -m aeh.scan --show 5        # five items with their recovered metadata
    python -m aeh.scan --sample out.txt  # write the reproducible pilot sample of ids

What the data are
-----------------
SCAN (Czinczoll, Yannakoudakis, Mishra & Shutova 2022) is 65 whole-domain
mappings, e.g. solar system -> atom with sun -> nucleus, planet -> electron,
mass -> charge, ...; 11 are scientific, 54 are conceptual metaphors.  The
authors' task is to align the whole target vocabulary with the source
vocabulary.  The multiple-choice form we load is relbert's conversion
(relbert/analogy_questions, config `scan`), which is what every other word
benchmark in this harness also comes from:

  * relbert first grouped the 65 mappings BY TARGET DOMAIN into 45 term lists
    (relbert/scientific_and_creative_analogy, data.jsonl).  Fourteen of the 45
    merge two to four original source domains (career <- hill, journey,
    mountain, slope), so a "source" list can mix domains.
  * For each term list with k usable aligned term pairs it emitted all C(k,2)
    questions: stem = (source_i, source_j), candidates = every pair
    (target_x, target_y) with x < y, answer = (target_i, target_j).  k ranges
    from 3 to 18, so a question has 3 to 153 candidates, ALL questions of one
    mapping share the identical candidate list, and the only thing that
    changes between them is the stem (and therefore the answer index).
  * ~10 % of the questions were put in `valid`, drawn question by question, so
    41 of the 45 mappings appear in both splits.

Consequences this module makes explicit in `Item.meta`:
  mapping_id, mapping (source domain -> target domain as relbert names it),
  analogy_type (science | metaphor, from the authors' CSV via relbert's
  `type`), n_terms (k), stem_source_domains (the original SCAN source domain(s)
  the two stem words came from), cross_source (True when the two stem words
  come from different original source domains, a conversion artefact),
  candidate_list_shared_by_mapping (always True).

What this loader does and does not change
-----------------------------------------
Terms are kept exactly as relbert published them except that surrounding
whitespace is stripped (one term, "public ", carries a trailing space in the
release).  "CPU" keeps its case, as Google's proper nouns do in load_relbert.
No candidate is dropped, re-ordered or rewritten; the answer index is the
published one.  Ids are "scan/<split>/<row>" exactly as load_relbert would
give, so result files are comparable with earlier code.

Scoring
-------
The harness's `likelihood` and `calibrated` methods score each candidate in
isolation, so they already handle any number of candidates and are
order-free.  The `letter` method lists the candidates with letters; it is
limited to 26 options by construction and is NOT a supported method for SCAN
(see docs/scan/scan_feasibility.md).  Chance per question is 1/n_options.
"""

from __future__ import annotations

import argparse
import collections
import csv
import itertools
import json
import random
import sys
from pathlib import Path

from . import RAW_DIR
from .datasets import Item, _read_jsonl

QUESTIONS_DIR = RAW_DIR / "relbert" / "dataset" / "scan"
MAPPINGS_FILE = RAW_DIR / "scan_mappings" / "data.jsonl"            # relbert's 45 term lists
ORIGINAL_CSV = RAW_DIR / "scan_original" / "data" / "SCAN_dataset.csv"  # the authors' 65 mappings

UNSUPPORTED_METHODS = ("letter",)       # 3..153 options; the letter listing stops at 26


# --------------------------------------------------------------------------- #
# Sidecars                                                                     #
# --------------------------------------------------------------------------- #

def load_mappings() -> list[dict]:
    """relbert's 45 term lists: {id, reference: [src_domain, tgt_domain],
    source: [...], target: [...], type}.  Empty list if the sidecar is absent."""
    if not MAPPINGS_FILE.is_file():
        return []
    return list(_read_jsonl(MAPPINGS_FILE))


def load_original() -> dict[tuple[str, str], set[str]]:
    """(source_word, target_word) -> original SCAN source domain(s), from the
    authors' CSV; used to say which original domain each stem word belongs to.
    Keyed on the aligned pair because single words recur across mappings."""
    table: dict[tuple[str, str], set[str]] = collections.defaultdict(set)
    if not ORIGINAL_CSV.is_file():
        return {}
    with ORIGINAL_CSV.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            table[(row["src_word"].strip(), row["targ_word"].strip())].add(row["source"].strip())
            table[(row["source"].strip(), row["target"].strip())].add(row["source"].strip())
    return table


def _mapping_index(mappings: list[dict]) -> dict[tuple[str, str, str, str], dict]:
    """(src_i, src_j, tgt_i, tgt_j) -> mapping, for both orientations."""
    index: dict[tuple[str, str, str, str], dict] = {}
    for m in mappings:
        S = [t.strip() for t in m["source"]]
        T = [t.strip() for t in m["target"]]
        for i, j in itertools.combinations(range(len(S)), 2):
            for key in ((S[i], S[j], T[i], T[j]), (S[j], S[i], T[j], T[i])):
                index.setdefault(key, m)
    return index


# --------------------------------------------------------------------------- #
# The loader                                                                   #
# --------------------------------------------------------------------------- #

def load_scan(split: str = "test") -> list[Item]:
    """SCAN questions as word Items with mapping metadata.  Raises if a question
    cannot be matched to a mapping when the sidecar is present (none fails on
    the pinned revisions); with no sidecar the meta is minimal and a note says so."""
    path = QUESTIONS_DIR / f"{split}.jsonl"
    mappings = load_mappings()
    index = _mapping_index(mappings)
    original = load_original()
    items = []
    for i, row in enumerate(_read_jsonl(path)):
        stem = tuple(t.strip() for t in row["stem"])
        options = [tuple(t.strip() for t in c) for c in row["choice"]]
        answer = int(row["answer"])
        gold = options[answer]
        meta: dict = {"analogy_type": row.get("prefix", ""), "n_candidates": len(options),
                      "candidate_list_shared_by_mapping": True}
        if mappings:
            m = index.get((stem[0], stem[1], gold[0], gold[1]))
            if m is None:
                raise ValueError(f"scan/{split}/{i}: {stem} -> {gold} matches no relbert mapping")
            meta.update(mapping_id=m["id"], mapping=f"{m['reference'][0]} -> {m['reference'][1]}",
                        analogy_type=m["type"], n_terms=_n_terms(len(options)))
            if original:
                domains = [sorted(original.get((s, t), set())) for s, t in zip(stem, gold)]
                meta["stem_source_domains"] = domains
                meta["cross_source"] = bool(domains[0] and domains[1] and not set(domains[0]) & set(domains[1]))
        else:
            meta["note"] = "mapping sidecars absent; run scripts/download_data.py --only scan_mappings,scan_original"
        items.append(Item(
            id=f"scan/{split}/{i}", benchmark="scan", subset="scan", split=split,
            category=meta["analogy_type"], kind="word",
            stem=stem, options=options, answer=answer, meta=meta,
        ))
    return items


def _n_terms(n_candidates: int) -> int:
    """Invert n = k(k-1)/2."""
    k = int(round((1 + (1 + 8 * n_candidates) ** 0.5) / 2))
    if k * (k - 1) // 2 != n_candidates:
        raise ValueError(f"{n_candidates} candidates is not a triangular number")
    return k


# --------------------------------------------------------------------------- #
# Summaries used by the tests, the report and the pilot                         #
# --------------------------------------------------------------------------- #

def candidate_bucket(n: int) -> str:
    """Coarse candidate-count range for reporting."""
    if n <= 15:
        return "3-15"
    if n <= 45:
        return "21-45"
    if n <= 91:
        return "55-91"
    return "120-153"


def mean_chance(items: list[Item]) -> float:
    return sum(1 / it.n_options for it in items) / len(items)


def pilot_sample(items: list[Item], per_bucket: int = 4, seed: int = 0) -> list[str]:
    """A reproducible pilot sample: `per_bucket` items from every distinct
    candidate count (fewer if the count has fewer items), chosen by a seeded
    generator, favouring type variety where a count has both types."""
    by_n: dict[int, list[Item]] = collections.defaultdict(list)
    for it in items:
        by_n[it.n_options].append(it)
    rng = random.Random(seed)
    chosen: list[str] = []
    for n in sorted(by_n):
        pool = by_n[n]
        by_type: dict[str, list[Item]] = collections.defaultdict(list)
        for it in pool:
            by_type[it.category].append(it)
        picks: list[Item] = []
        types = sorted(by_type)
        while len(picks) < min(per_bucket, len(pool)):
            for t in types:
                if by_type[t] and len(picks) < min(per_bucket, len(pool)):
                    picks.append(by_type[t].pop(rng.randrange(len(by_type[t]))))
        chosen += [it.id for it in picks]
    return chosen


# --------------------------------------------------------------------------- #
# Command line                                                                 #
# --------------------------------------------------------------------------- #

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--show", type=int, metavar="N", help="print N items with metadata")
    ap.add_argument("--sample", type=Path, metavar="FILE", help="write the pilot sample ids (test split)")
    ap.add_argument("--per-bucket", type=int, default=4)
    args = ap.parse_args()

    test, valid = load_scan("test"), load_scan("valid")
    if args.show:
        for it in test[:args.show]:
            print(json.dumps(it.to_dict(), ensure_ascii=False))
        return 0
    if args.sample:
        ids = pilot_sample(test, args.per_bucket)
        args.sample.write_text("\n".join(ids) + "\n", encoding="utf-8")
        print(f"{len(ids)} ids written to {args.sample}")
        return 0

    for name, items in (("test", test), ("valid", valid)):
        dist = collections.Counter(it.n_options for it in items)
        print(f"{name}: {len(items)} questions, {sum(it.n_options for it in items)} candidates, "
              f"mean chance {mean_chance(items):.4f}, types {dict(collections.Counter(it.category for it in items))}")
        print("  candidates per question:", ", ".join(f"{n}x{c}" for n, c in sorted(dist.items())))
    per_map: dict = collections.defaultdict(lambda: {"test": 0, "valid": 0})
    for it in test + valid:
        per_map[(it.meta.get("mapping_id"), it.meta.get("mapping"), it.category, it.n_options)][it.split] += 1
    print(f"\n{'id':>3} {'type':8} {'n_cand':>6} {'test':>5} {'valid':>5}  mapping")
    for (mid, mapping, typ, n), c in sorted(per_map.items(), key=lambda kv: (kv[0][0] is None, kv[0][0])):
        print(f"{str(mid):>3} {typ:8} {n:>6} {c['test']:>5} {c['valid']:>5}  {mapping}")
    cross = sum(it.meta.get("cross_source", False) for it in test)
    print(f"\ntest questions whose two stem words come from different original source domains: {cross}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
