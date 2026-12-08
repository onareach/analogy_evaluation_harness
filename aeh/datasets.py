"""Load every benchmark from the raw files into one uniform record.

    python -m aeh.datasets            # table of counts (checked against MANIFEST.json) and one sample each
    python -m aeh.datasets --show sat # print the first few items of one benchmark

The raw files are exactly as published (downloaded and verified by
scripts/download_data.py).  This module absorbs every format quirk so that the
rest of the harness never sees a CSV or a JSON field name.

Two kinds of analogy item exist:
  * "word"  analogies: the stem is a pair of words (a, b); every option is a
            pair (c, d); the task is to find the pair with the same relation.
            Benchmarks: sat, u2, u4, google, bats, scan, ekar.
  * "story" analogies: the stem is a short text; every option is a text; the
            task is to find the text with the same underlying structure.
            Benchmarks: arn, analobench.
Non-analogy items carry their own kind, which selects a task-specific prompt
frame in prompts.CONTROL_TEMPLATES:
  * "piqa" (control): stem is a goal, options are two ways to achieve it.
  * "copa-cause" / "copa-effect" (secondary diagnostic): stem is a premise,
    options are two candidate causes or effects.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Callable, Iterator

from . import DEV_SLICES_PATH, MANIFEST_PATH, RAW_DIR


# --------------------------------------------------------------------------- #
# 1. The uniform record                                                        #
# --------------------------------------------------------------------------- #

@dataclass
class Item:
    id: str                 # unique across the whole study, e.g. "sat/test/12"
    benchmark: str          # sat | u2 | u4 | google | bats | scan | ekar | analobench | arn | piqa | copa
    subset: str             # analobench: subset|full; otherwise same as benchmark
    split: str              # test | valid | validation
    category: str           # per-benchmark grouping used in the report (see each loader)
    kind: str               # "word" | "story" | "piqa" | "copa-cause" | "copa-effect"
    stem: tuple | str       # word: (a, b) ; story: text
    options: list           # word: [(c, d), ...] ; story: [text, ...]
    answer: int             # index into options
    meta: dict = field(default_factory=dict)

    @property
    def n_options(self) -> int:
        return len(self.options)

    def to_dict(self) -> dict:
        d = asdict(self)
        if isinstance(d["stem"], tuple):
            d["stem"] = list(d["stem"])
        d["options"] = [list(o) if isinstance(o, tuple) else o for o in d["options"]]
        return d


# --------------------------------------------------------------------------- #
# 2. Loaders, one per source                                                   #
# --------------------------------------------------------------------------- #

RELBERT_SETS = ("sat", "u2", "u4", "google", "bats", "scan")


def _read_jsonl(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def _bats_category(prefix: str) -> str:
    """'./cache/BATS_3.0/3_Encyclopedic_semantics/E05 [name - occupation].txt'
       -> 'E05 name - occupation'"""
    m = re.search(r"/([A-Z]\d\d) \[(.*?)\]\.txt$", prefix)
    return f"{m.group(1)} {m.group(2)}" if m else prefix


def _sat_category(prefix: str) -> str:
    """Turney's SAT collection records where each question came from: 190
    questions from real SATs, the rest from preparation books ('KS type: N',
    'ML: <book title>').  170 distinct prefixes is too fine to report on, so
    collapse to the three source families."""
    if prefix.startswith("190 FROM REAL SATs"):
        return "real SAT"
    if prefix.startswith("KS"):
        return "KS prep book"
    if prefix.startswith("ML"):
        return "ML prep book"
    return "other"


def load_relbert(name: str, split: str = "test") -> list[Item]:
    """sat, u2, u4, google, bats, scan from relbert/analogy_questions.

    Raw row: {"stem": [a, b], "answer": k, "choice": [[c, d], ...], "prefix": str}
    Category: derived from the 'prefix' field (SAT: question source family;
    U2: grade; U4: level; Google: relation type; BATS: the 40 relation files,
    cleaned; SCAN: science or metaphor).
    """
    path = RAW_DIR / "relbert" / "dataset" / name / f"{split}.jsonl"
    items = []
    for i, row in enumerate(_read_jsonl(path)):
        prefix = row.get("prefix", "")
        category = (_bats_category(prefix) if name == "bats"
                    else _sat_category(prefix) if name == "sat" else prefix)
        items.append(Item(
            id=f"{name}/{split}/{i}", benchmark=name, subset=name, split=split,
            category=category, kind="word",
            stem=tuple(row["stem"]),
            options=[tuple(c) for c in row["choice"]],
            answer=int(row["answer"]),
        ))
    return items


def load_ekar(split: str = "test") -> list[Item]:
    """E-KAR English (jiangjiechen/ekar_english).  JSON Lines despite the .json name.

    Raw row: {"id", "question": "paddy:rice", "choices": {"label": [...], "text": [...]},
              "answerKey": "B", "explanation": [...], "relation": [...]}
    Some stems and options have three terms ("a:b:c"); they are kept as
    3-tuples and the verbalizer handles them.  Category: number of terms.

    Known defect in the release: test item 21 ("candle:electric light") has a
    blank third option ("\\n").  Blank options are dropped and the answer index
    remapped; the item's meta records the drop.  If the blank were the answer
    the item would be skipped (none is).
    """
    path = RAW_DIR / "ekar" / f"{split}.json"
    items = []
    for i, row in enumerate(_read_jsonl(path)):
        stem = tuple(t.strip() for t in row["question"].split(":"))
        labels = row["choices"]["label"]
        answer_label = row["answerKey"]
        kept = [(lab, tuple(t.strip() for t in text.split(":")))
                for lab, text in zip(labels, row["choices"]["text"]) if text.strip()]
        meta = {"source_id": row["id"], "explanation": row.get("explanation")}
        if len(kept) < len(labels):
            meta["dropped_blank_options"] = len(labels) - len(kept)
        kept_labels = [lab for lab, _ in kept]
        if answer_label not in kept_labels:
            continue
        items.append(Item(
            id=f"ekar/{split}/{i}", benchmark="ekar", subset="ekar", split=split,
            category=f"{len(stem)}-term", kind="word",
            stem=stem, options=[opt for _, opt in kept], answer=kept_labels.index(answer_label),
            meta=meta,
        ))
    return items


_OPTION_LINE = re.compile(r"^([A-D])\.\s*", re.MULTILINE)


def load_analobench(variant: str = "subset", split: str = "test") -> list[Item]:
    """AnaloBench T1-S1 (jhu-clsp/AnaloBench): 'subset' (340 human-written items)
    or 'full' (2,460 rows; the same 340 sentences with more option sets).

    Raw CSV columns: Index, Sentence, Options, Label.  'Options' is ONE cell
    holding four lines "A. ...\\nB. ...\\nC. ...\\nD. ...".  Category: 'subset'
    or 'full' (no finer grouping is published).  Only a 'test' split exists.
    """
    fname = {"subset": "AnaloBench-T1-Subset-S1.csv", "full": "AnaloBench-T1-Full-S1.csv"}[variant]
    path = RAW_DIR / "analobench" / fname
    items = []
    with path.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            # Split the Options cell at each "X. " that starts a line; the first
            # piece (before "A.") is empty.  Letters are kept to find the answer.
            pieces = _OPTION_LINE.split(row["Options"].strip())
            letters, texts = pieces[1::2], [t.strip() for t in pieces[2::2]]
            if letters != ["A", "B", "C", "D"]:
                raise ValueError(f"AnaloBench row {row['Index']}: options parsed as {letters}")
            items.append(Item(
                id=f"analobench-{variant}/test/{row['Index']}", benchmark="analobench",
                subset=variant, split="test", category=variant, kind="story",
                stem=row["Sentence"].strip(), options=texts,
                answer=letters.index(row["Label"].strip()),
            ))
    return items


def load_arn(split: str = "test") -> list[Item]:
    """ARN, Analogical Reasoning on Narratives (Sourati et al. 2024), from Zenodo.

    Raw CSV columns: id, proverb, query_narrative, first_choice, second_choice,
    distractor_similarity (high|low), analogy_level (far|near), correct_answer (1|2).
    Binary choice.  Category: "<analogy_level>/<distractor_similarity>", the
    four cells the paper reports separately.  The header is stripped of
    whitespace because one release had a trailing space in 'correct_answer '.
    """
    path = RAW_DIR / "arn" / "arn.csv"
    items = []
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = [h.strip() for h in next(reader)]
        for raw in reader:
            if not any(raw):
                continue
            row = dict(zip(header, raw))
            items.append(Item(
                id=f"arn/test/{row['id']}", benchmark="arn", subset="arn", split="test",
                category=f"{row['analogy_level']}/{row['distractor_similarity']}", kind="story",
                stem=row["query_narrative"].strip(),
                options=[row["first_choice"].strip(), row["second_choice"].strip()],
                answer=int(row["correct_answer"]) - 1,
                meta={"proverb": row["proverb"], "analogy_level": row["analogy_level"],
                      "distractor_similarity": row["distractor_similarity"]},
            ))
    return items


def load_piqa(split: str = "validation") -> list[Item]:
    """PIQA (Bisk et al. 2020), the non-analogy CONTROL set.

    Raw: dev.jsonl rows {id, goal, sol1, sol2} and dev-labels.lst with one
    0/1 label per line in the same order.  Only the dev split has public
    labels.  kind "piqa": the prompt frame lives in prompts.CONTROL_TEMPLATES.
    """
    folder = RAW_DIR / "piqa"
    rows = list(_read_jsonl(folder / "dev.jsonl"))
    labels = [int(l) for l in (folder / "dev-labels.lst").read_text(encoding="utf-8").split()]
    if len(labels) != len(rows):
        raise ValueError(f"PIQA: {len(rows)} rows but {len(labels)} labels")
    return [Item(
        id=f"piqa/validation/{i}", benchmark="piqa", subset="piqa", split="validation",
        category="piqa", kind="piqa", stem=row["goal"].strip(),
        options=[row["sol1"].strip(), row["sol2"].strip()], answer=label,
        meta={"piqa_id": row["id"]},
    ) for i, (row, label) in enumerate(zip(rows, labels))]


def load_copa(split: str = "validation") -> list[Item]:
    """COPA (Roemmele et al. 2011) via the SuperGLUE parquet, a SECONDARY
    DIAGNOSTIC, not a control: choosing a cause or effect is itself a relational
    judgment and cause is a PropBank role.

    Raw columns: premise, choice1, choice2, question (cause|effect), idx, label.
    kind "copa-cause" or "copa-effect" selects the matching prompt frame.
    Category = question type.
    """
    import pyarrow.parquet as pq
    table = pq.read_table(RAW_DIR / "copa" / "copa" / "validation-00000-of-00001.parquet")
    return [Item(
        id=f"copa/validation/{r['idx']}", benchmark="copa", subset="copa", split="validation",
        category=r["question"], kind=f"copa-{r['question']}", stem=r["premise"].strip(),
        options=[r["choice1"].strip(), r["choice2"].strip()], answer=int(r["label"]),
    ) for r in table.to_pylist()]


# --------------------------------------------------------------------------- #
# 3. Registry and the public entry point                                       #
# --------------------------------------------------------------------------- #

# name -> (loader taking split, splits available, manifest file for each split)
BENCHMARKS: dict[str, dict] = {
    **{name: {"load": (lambda s, n=name: load_relbert(n, s)),
              "splits": ("test", "valid"),
              "manifest": ("relbert", {"test": f"dataset/{name}/test.jsonl",
                                       "valid": f"dataset/{name}/valid.jsonl"})}
       for name in RELBERT_SETS},
    # SCAN: same relbert file, but loaded by aeh.scan, which strips a stray
    # trailing space and attaches mapping metadata (2026-11-16; ids, stems,
    # candidates and answers are identical to load_relbert("scan")).  Lazy
    # import because aeh.scan imports Item from this module.
    "scan": {"load": (lambda s: __import__("aeh.scan", fromlist=["load_scan"]).load_scan(s)),
             "splits": ("test", "valid"),
             "manifest": ("relbert", {"test": "dataset/scan/test.jsonl",
                                      "valid": "dataset/scan/valid.jsonl"}),
             # 3..153 candidates and a non-uniform gold position: the letter
             # listing is undefined past 26 options and would partly be a
             # position test below that (docs/scan/scan_feasibility.md §3).
             # aeh.run drops these methods for this benchmark and says so.
             "unsupported_methods": ("letter",)},
    "ekar": {"load": load_ekar, "splits": ("test", "validation"),
             "manifest": ("ekar", {"test": "test.json", "validation": "validation.json"})},
    # arn and analobench ship no validation split; a seeded dev slice of their
    # ids (data/dev_slices.json, made by scripts/make_dev_slices.py) is held
    # out of "test" and served as split "dev" for prompt selection.
    "analobench": {"load": (lambda s: load_analobench("subset")), "splits": ("test", "dev"),
                   "manifest": ("analobench", {"test": "AnaloBench-T1-Subset-S1.csv",
                                               "dev": "AnaloBench-T1-Subset-S1.csv"})},
    "analobench-full": {"load": (lambda s: load_analobench("full")), "splits": ("test",),
                        "manifest": ("analobench", {"test": "AnaloBench-T1-Full-S1.csv"})},
    "arn": {"load": load_arn, "splits": ("test", "dev"),
            "manifest": ("arn", {"test": "arn.csv", "dev": "arn.csv"})},
    # Non-analogy sets.  Only validation labels are public, so "validation" is
    # the reported split; run.py falls back to it when asked for "test".
    "piqa": {"load": load_piqa, "splits": ("validation",),
             "manifest": ("piqa", {"validation": "dev.jsonl"})},
    "copa": {"load": load_copa, "splits": ("validation",),
             "manifest": ("copa", {"validation": "copa/validation-00000-of-00001.parquet"})},
}

TIER1 = ("sat", "u2", "u4", "google", "bats", "arn", "analobench")
TIER2 = ("scan", "ekar", "analobench-full")
CONTROL = ("piqa", "copa")      # piqa = control; copa = secondary diagnostic
ANALOGY_KINDS = ("word", "story")


def dev_slice_ids(name: str) -> set[str]:
    """Ids held out of `name`'s test split for prompt selection (empty if none)."""
    if not DEV_SLICES_PATH.is_file():
        return set()
    return set(json.loads(DEV_SLICES_PATH.read_text(encoding="utf-8")).get("slices", {}).get(name, []))


def load(name: str, split: str = "test", limit: int | None = None) -> list[Item]:
    """Load one benchmark.  `limit` keeps only the first N items (for smoke tests).

    For benchmarks with a dev slice (arn, analobench) split "dev" returns the
    slice and split "test" returns everything else, so no item is ever used
    both to choose the prompt and to report a result.
    """
    spec = BENCHMARKS[name]
    if split not in spec["splits"]:
        raise ValueError(f"{name} has splits {spec['splits']}, not {split!r}")
    held = dev_slice_ids(name)
    if split == "dev":
        if not held:
            raise ValueError(f"{name}: no dev slice in {DEV_SLICES_PATH}; run scripts/make_dev_slices.py")
        items = [it for it in spec["load"]("test") if it.id in held]
        for it in items:
            it.split = "dev"
    else:
        items = [it for it in spec["load"](split) if it.id not in held]
    return items[:limit] if limit else items


def expected_rows(name: str, split: str) -> int | None:
    """Row count recorded in MANIFEST.json for this benchmark file, adjusted
    for the dev slice (test = file rows minus slice; dev = slice), or None."""
    if not MANIFEST_PATH.is_file():
        return None
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    source, files = BENCHMARKS[name]["manifest"]
    entry = manifest["sources"].get(source, {}).get("files", {}).get(files[split])
    if not entry:
        return None
    held = len(dev_slice_ids(name))
    return held if split == "dev" else entry["rows"] - held


def validate(items: list[Item]) -> list[str]:
    """Structural checks that catch a loader bug before any model runs.

    Hard errors (raised): duplicate ids, answer index out of range, fewer than
    two options, empty texts.  Soft warnings (returned): a word option whose
    number of terms differs from the stem.  E-KAR has two such items out of 262
    (a colon inside a phrase); the verbalizer copes, so they are kept and noted.
    """
    seen, warnings = set(), []
    for it in items:
        assert it.id not in seen, f"duplicate id {it.id}"
        seen.add(it.id)
        assert 0 <= it.answer < it.n_options, f"{it.id}: answer {it.answer} outside {it.n_options} options"
        assert it.n_options >= 2, f"{it.id}: fewer than 2 options"
        if it.kind == "word":
            assert all(all(t for t in o) for o in it.options) and all(it.stem), f"{it.id}: empty term"
            if any(len(o) != len(it.stem) for o in it.options):
                warnings.append(f"{it.id}: option term count differs from stem ({it.stem} vs {it.options})")
        else:
            assert isinstance(it.stem, str) and it.stem, f"{it.id}: empty stem"
            assert all(isinstance(o, str) and o for o in it.options), f"{it.id}: empty option"
    return warnings


# --------------------------------------------------------------------------- #
# 4. Command line                                                              #
# --------------------------------------------------------------------------- #

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--show", metavar="NAME", help="print the first items of one benchmark")
    parser.add_argument("-n", type=int, default=3, help="how many items --show prints")
    args = parser.parse_args()

    if args.show:
        for it in load(args.show)[:args.n]:
            print(json.dumps(it.to_dict(), ensure_ascii=False, indent=1))
        return 0

    print(f"raw data: {RAW_DIR}")
    print(f"{'benchmark':17} {'split':10} {'items':>6} {'manifest':>8} {'opts':>6} {'chance':>7}  sample stem")
    ok, warnings = True, []
    for name, spec in BENCHMARKS.items():
        for split in spec["splits"]:
            if split == "dev" and not dev_slice_ids(name):
                continue
            items = load(name, split)
            warnings += validate(items)
            exp = expected_rows(name, split)
            flag = "" if exp is None or exp == len(items) else "  <-- MISMATCH"
            ok &= not flag
            n_opts = sorted({it.n_options for it in items})
            opts = f"{n_opts[0]}" if len(n_opts) == 1 else f"{n_opts[0]}-{n_opts[-1]}"
            chance = sum(1 / it.n_options for it in items) / len(items)
            stem = items[0].stem
            stem = " : ".join(stem) if isinstance(stem, tuple) else stem[:40] + ("..." if len(stem) > 40 else "")
            print(f"{name:17} {split:10} {len(items):>6} {exp if exp is not None else '-':>8} {opts:>6} {chance:>7.3f}  {stem}{flag}")
    for w in warnings:
        print("warning:", w)
    print("\nall counts match MANIFEST.json" if ok else "\nCOUNT MISMATCH: investigate before running anything")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
