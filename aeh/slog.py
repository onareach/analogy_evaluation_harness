"""SLOG semantic-parsing data for condition B: records, batches, exact match.

    python -m aeh.slog                 # counts per split and record type, length statistics
    python -m aeh.slog --show 3        # print a few records of each split

Lineage.  This module generalizes two functions of the ENG 617A Assignment 3
program (docs/SLOG_project.py):

    load_training_example(path, row_index)  ->  load_split(): every record of a file,
                                                with the same validity check applied
                                                to each row instead of to one row
    preprocess_example(sentence, lf, ...)   ->  SlogCollator: the same tokenizer call
                                                (prefix + sentence, text_target = LF)
                                                for a whole minibatch, with the same
                                                "-100 masks target padding" rule, which
                                                now matters because padded batches have
                                                padding to mask

The raw files are exactly as published (downloaded and verified by
scripts/download_data.py, source "slog", pinned commit 1c55df85).  Each line is
    sentence <TAB> logical form <TAB> record type
with no header.  Targets are the SLOG gold logical forms verbatim; nothing is
normalized or rewritten.  The FLAN-T5 tokenizer round-trips them exactly (checked
for the four LF shapes: in-distribution, wh-question "?", primitive LAMBDA,
standalone NP), so no reversible transformation is needed.

Splits:
    train   data/cogs_LF/train.tsv              32,755   training only
    dev     data/cogs_LF/dev.tsv                 4,046   dev loss during training; never trained on
    test    data/cogs_LF/test.tsv                4,046   in-distribution exact match
    gen     data/generalization_sets.zip ->
            generalization_sets/gen_cogsLF.tsv  17,000   structural generalization, 17 cases;
                                                         never trained on, never used for selection
"""

from __future__ import annotations

import argparse
import csv
import io
import random
import re
import statistics
import sys
import zipfile
from dataclasses import dataclass, asdict
from pathlib import Path

from . import RAW_DIR

SLOG_DIR = RAW_DIR / "slog"
FILES = {
    "train": SLOG_DIR / "data" / "cogs_LF" / "train.tsv",
    "dev": SLOG_DIR / "data" / "cogs_LF" / "dev.tsv",
    "test": SLOG_DIR / "data" / "cogs_LF" / "test.tsv",
    "gen": SLOG_DIR / "data" / "generalization_sets.zip",
}
GEN_MEMBER = "generalization_sets/gen_cogsLF.tsv"
GEN_PASSWORD = b"SLOG"          # stated in the SLOG repository README
EXPECTED_ROWS = {"train": 32755, "dev": 4046, "test": 4046, "gen": 17000}


# --------------------------------------------------------------------------- #
# 1. Records                                                                   #
# --------------------------------------------------------------------------- #

@dataclass
class SlogRecord:
    id: str             # "<split>/<0-based row>"
    split: str
    sentence: str       # English input, exactly as in the file
    logical_form: str   # gold target, exactly as in the file
    record_type: str    # in_distribution | primitive | exposure_example_* | object_modifying_RC | ... | gen case name

    def to_dict(self) -> dict:
        return asdict(self)


def _parse_rows(lines, split: str, source: str) -> list[SlogRecord]:
    """The validity check of load_training_example(), applied to every row."""
    records = []
    reader = csv.reader(lines, delimiter="\t", quoting=csv.QUOTE_NONE)
    for index, fields in enumerate(reader):
        if not fields or (len(fields) == 1 and not fields[0].strip()):
            continue                                    # blank line
        if len(fields) < 2 or not fields[0].strip() or not fields[1].strip():
            raise ValueError(f"Invalid SLOG row {index} in {source}: {fields!r}")
        record_type = fields[2].strip() if len(fields) >= 3 and fields[2].strip() else "unknown"
        records.append(SlogRecord(f"{split}/{index}", split, fields[0], fields[1], record_type))
    return records


def load_split(split: str, path: Path | None = None, limit: int | None = None) -> list[SlogRecord]:
    """All records of one split.  Raises if the file is missing, a row is malformed,
    or the row count differs from the published figure (unless `path` is given,
    which is how the smoke test points at a small sample file)."""
    check_count = path is None
    path = path or FILES[split]
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run `python scripts/download_data.py --only slog`")
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            raw = archive.read(GEN_MEMBER, pwd=GEN_PASSWORD).decode("utf-8")
        records = _parse_rows(io.StringIO(raw, newline=""), split, f"{path}!{GEN_MEMBER}")
    else:
        with path.open(encoding="utf-8", newline="") as handle:
            records = _parse_rows(handle, split, str(path))
    if check_count and split in EXPECTED_ROWS and len(records) != EXPECTED_ROWS[split]:
        raise ValueError(f"{split}: {len(records)} records, expected {EXPECTED_ROWS[split]}")
    return records[:limit] if limit else records


def fixed_subset(records: list[SlogRecord], n: int, seed: int) -> list[SlogRecord]:
    """A reproducible sample (same seed -> same records) for periodic dev loss."""
    if n >= len(records):
        return list(records)
    rng = random.Random(seed)
    return rng.sample(records, n)


# --------------------------------------------------------------------------- #
# 2. Batches                                                                   #
# --------------------------------------------------------------------------- #

class SlogCollator:
    """Turn a list of records into one padded seq2seq batch.

    This is preprocess_example() from the classroom program for a minibatch:
    the input is PREFIX + sentence, the target is the gold logical form, and
    target padding is set to -100 so that it does not count toward the loss.
    Truncation at max lengths is recorded (self.truncated) so a run can report
    that no target was cut; with the limits in config.yaml none is.
    """

    def __init__(self, tokenizer, prefix: str, max_source_len: int, max_target_len: int):
        self.tokenizer = tokenizer
        self.prefix = prefix
        self.max_source_len = max_source_len
        self.max_target_len = max_target_len
        self.truncated = {"source": 0, "target": 0}

    def __call__(self, records: list[SlogRecord]) -> dict:
        import torch
        sources = [self.prefix + r.sentence for r in records]
        targets = [r.logical_form for r in records]
        # Same tokenizer call as preprocess_example(), now for a list, with padding.
        # Inputs and targets are tokenized separately so each has its own length limit.
        encoded = self.tokenizer(sources, max_length=self.max_source_len,
                                 truncation=True, padding=True, return_tensors="pt")
        labels = self.tokenizer(text_target=targets, max_length=self.max_target_len,
                                truncation=True, padding=True, return_tensors="pt")["input_ids"]
        # -100 tells PyTorch to ignore padding positions in the target loss.
        labels = labels.clone()
        labels[labels == self.tokenizer.pad_token_id] = -100
        # bookkeeping: did any sequence hit the length limit?  (untruncated lengths)
        src_len = [len(ids) for ids in self.tokenizer(sources)["input_ids"]]
        tgt_len = [len(ids) for ids in self.tokenizer(text_target=targets)["input_ids"]]
        self.truncated["source"] += sum(1 for n in src_len if n > self.max_source_len)
        self.truncated["target"] += sum(1 for n in tgt_len if n > self.max_target_len)
        return {"input_ids": encoded["input_ids"], "attention_mask": encoded["attention_mask"],
                "labels": torch.as_tensor(labels)}


def epoch_order(n: int, epoch: int, seed: int) -> list[int]:
    """Deterministic shuffle for one epoch: the same (seed, epoch) always gives the
    same order, so an interrupted run can resume at the same position."""
    rng = random.Random(f"{seed}-{epoch}")
    order = list(range(n))
    rng.shuffle(order)
    return order


def minibatches(records: list[SlogRecord], batch_size: int, order: list[int] | None = None):
    order = order if order is not None else list(range(len(records)))
    for lo in range(0, len(order), batch_size):
        yield [records[i] for i in order[lo:lo + batch_size]]


# --------------------------------------------------------------------------- #
# 3. Exact match                                                               #
# --------------------------------------------------------------------------- #

_WS = re.compile(r"\s+")


def normalize_lf(text: str) -> str:
    """The comparison form for exact match: strip, collapse whitespace runs to one
    space.  No symbol, index, or ordering is changed; this only removes the
    whitespace differences a tokenizer round-trip could introduce (none observed
    for FLAN-T5 on SLOG, so for this model it is literal string comparison)."""
    return _WS.sub(" ", text).strip()


def exact_match(prediction: str, gold: str) -> bool:
    return normalize_lf(prediction) == normalize_lf(gold)


# --------------------------------------------------------------------------- #
# 4. Command line: counts and a look at the data                               #
# --------------------------------------------------------------------------- #

def _summary(split: str, records: list[SlogRecord]) -> str:
    from collections import Counter
    types = Counter(r.record_type for r in records)
    lf_words = [len(r.logical_form.split()) for r in records]
    s_words = [len(r.sentence.split()) for r in records]
    lines = [f"{split}: {len(records)} records; sentence words max {max(s_words)}; "
             f"LF words mean {statistics.mean(lf_words):.1f} max {max(lf_words)}"]
    for t, n in sorted(types.items(), key=lambda kv: -kv[1]):
        lines.append(f"    {t:60} {n:>6}")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--show", type=int, default=0, help="print the first N records of each split")
    ap.add_argument("--splits", nargs="+", default=["train", "dev", "test", "gen"])
    args = ap.parse_args()
    for split in args.splits:
        records = load_split(split)
        print(_summary(split, records))
        for r in records[:args.show]:
            print(f"    [{r.id} {r.record_type}] {r.sentence}\n        -> {r.logical_form}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
