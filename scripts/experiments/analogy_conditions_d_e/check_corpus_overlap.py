"""Overlap safeguard: is the analogy training corpus free of AEH evaluation material?

    python scripts/experiments/analogy_conditions_d_e/check_corpus_overlap.py \
        --train PATH/train.jsonl --validation PATH/validation.jsonl \
        --manifest results/analysis/eval_item_manifest/aeh_eval_items.jsonl \
        --manifest-sha256 <expected sha256 of the manifest> \
        --out PATH/overlap_report.json

Exit code 0: no prohibited match (report status "pass").
Exit code 1: at least one prohibited match (report status "fail"); every match
             is listed in the report with the example, the evaluation item and
             the example's source records.
Exit code 2: an input is missing, unreadable or not the file expected.

The trainer (train_interleaved.py) refuses to train on stream A unless it is
given a report with status "pass" that was made for exactly its training and
validation files (by SHA-256).

This check is written independently of the program that built the corpus
(analogy_gold/scripts/build_training_corpus.py) and shares no code with it. It
reads what the model will be shown, the "input" and "output" of each example,
and compares it with all items of the evaluation manifest (principal items,
prompt-selection items and items that are loadable but not evaluated).

PROHIBITED (training is refused)
  pair        A pairing written in the example ("x is to y", "x : y", "x : y : z")
              is the stem or the designated answer of a benchmark word question,
              in either direction.
  four terms  The example holds the stem and the designated answer of one
              benchmark word question:
              (a) all their terms are among the terms of the example's pairings,
                  however they are arranged; or
              (b) both stem terms occur in one line of the example and both
                  answer terms in another line (whole words, compared after a
                  crude removal of -s, -es, -ed, -ing and a final -e). Questions about the
                  forms of one word (BATS I and D categories, Google "gram"
                  categories) are left out of (b) only, because any passage of
                  English holds such forms. So are questions whose stem and
                  answer are the same words: two lines that both say "oxygen"
                  and "carbon dioxide" hold two words twice, not four terms.
  text        The example shares a sentence of six or more words, or a run of
              eight consecutive words, with a benchmark story item (ARN,
              AnaloBench): its story or any of its choices.
  provenance  The example declares a StoryAnalogy source record of the domain
              "wordanalogy" (those pairs were written from SAT, U2, U4 and SCAN
              questions).

PERMITTED, counted in the report as ordinary shared knowledge
  - a pairing that is only a wrong choice of a benchmark question;
  - a single term shared with a benchmark question;
  - the four terms of a question scattered within a single line of text.

What this check cannot see: a paraphrase of a benchmark story; an analogy
between the same two domains as a SCAN mapping expressed in other words. Those
are dealt with when the corpus is built (see analogy_gold/docs/training_corpus.md).
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

EXIT_PASS, EXIT_PROHIBITED, EXIT_INPUT = 0, 1, 2

_WS = re.compile(r"\s+")
_WORD = re.compile(r"[a-z0-9]+")
_LABEL = re.compile(r"^\s*[A-H][.)]\s+")
_PREFIX = re.compile(r"^[^:\n]{1,60}:\s+(?=\S)")
_LINK = re.compile(r"\s+(?:as|is like|is analogous to)(?:\s+|$)")
_SENT = re.compile(r"(?<=[.!?])\s+")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def norm(text: str) -> str:
    return _WS.sub(" ", str(text).strip()).lower()


def crude_stem(word: str) -> str:
    """-ing, -ed, -es or -s removed when three letters remain, then a final -e:
    "aesthetes" and "aesthete" both become "aesthet"."""
    for ending in ("ing", "ed", "es", "s"):
        if word.endswith(ending) and len(word) - len(ending) >= 3:
            word = word[: -len(ending)]
            break
    if word.endswith("e") and len(word) >= 4:
        word = word[:-1]
    return word


def stems(text: str) -> frozenset:
    return frozenset(crude_stem(w) for w in _WORD.findall(text.lower()))


def words(text: str) -> list:
    return _WORD.findall(text.lower())


def sentence_keys(text: str) -> list:
    return [" ".join(words(part)) for part in _SENT.split(text.strip()) if part.strip()]


def pairings_in(text: str) -> list:
    """Every pairing written in a text, as tuples of normalized terms.

    Lines are read one by one. A choice label ("A. ") and a short instruction
    ending in a colon ("Complete the analogy: ") are removed; the line is then
    divided at " as ", " is like " and " is analogous to "; a part holding
    " is to " or " : " is a pairing.
    """
    found = []
    for line in text.split("\n"):
        line = _LABEL.sub("", line.strip())
        if " is to " not in line and " : " not in line:
            continue
        head = _PREFIX.match(line)
        if head and " is to " not in head.group(0) and " : " not in head.group(0) + " ":
            line = line[head.end():]
        for part in _LINK.split(line):
            part = part.strip().rstrip(".").strip()
            if " is to " in part:
                terms = part.split(" is to ")
            elif " : " in part:
                terms = part.split(" : ")
            else:
                continue
            terms = tuple(norm(t) for t in terms)
            if len(terms) >= 2 and all(terms):
                found.append(terms)
    return found


class Benchmarks:
    def __init__(self, manifest: Path) -> None:
        self.items = 0
        self.by_benchmark = Counter()
        self.key = {}                # pairing (either direction) -> item id: stems and designated answers
        self.wrong = set()           # pairings that are choices of some question
        self.four = defaultdict(list)    # one term -> [(all terms of stem and answer, item id)]
        self.lines = {}              # (stem word-stems, answer word-stems) -> item id
        self.by_stem_word = defaultdict(list)
        self.by_answer_word = defaultdict(list)
        self.sentences = {}
        self.runs = {}
        self.terms = set()
        with manifest.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                item = json.loads(line)
                self.items += 1
                self.by_benchmark[item["benchmark"]] += 1
                name = item["aeh_item_id"]
                if item["kind"] == "word":
                    stem = tuple(norm(t) for t in item["stem"])
                    options = [tuple(norm(t) for t in o) for o in item["options"]]
                    answer = options[item["answer_no"] - 1]
                    for pairing in (stem, answer):
                        self.key.setdefault(pairing, name)
                        self.key.setdefault(pairing[::-1], name)
                        self.terms.update(pairing)
                    for option in options:
                        self.wrong.update((option, option[::-1]))
                    every = frozenset(stem) | frozenset(answer)
                    self.four[min(every)].append((every, name))
                    category = item.get("category") or ""
                    word_forms = (item["benchmark"] == "bats" and category[:1] in ("I", "D")) or \
                                 (item["benchmark"] == "google" and category.startswith("gram"))
                    s = frozenset().union(*(stems(t) for t in stem))
                    a = frozenset().union(*(stems(t) for t in answer))
                    if s and a and s != a and not word_forms and (s, a) not in self.lines:
                        self.lines[(s, a)] = name
                        self.by_stem_word[min(s)].append((s, a))
                        self.by_answer_word[min(a)].append((s, a))
                else:
                    for text in (item["stem"], *item["options"]):
                        for key in sentence_keys(text):
                            if len(key.split()) >= 6:
                                self.sentences.setdefault(key, name)
                        w = words(text)
                        for i in range(len(w) - 7):
                            self.runs.setdefault(" ".join(w[i:i + 8]), name)


def check_example(example: dict, bench: Benchmarks) -> tuple:
    """(prohibited matches, permitted observations) for one example."""
    prohibited, permitted = [], []
    text_in, text_out = example["input"], example["output"]
    joined = text_in + " " + text_out
    pairings = []
    for text in (text_in, text_out, joined):
        for p in pairings_in(text):
            if p not in pairings:
                pairings.append(p)

    for p in pairings:
        if p in bench.key:
            prohibited.append({"rule": "pair", "evaluation_item": bench.key[p], "detail": " / ".join(p)})
        elif p in bench.wrong:
            permitted.append("a pairing that is only a wrong choice of a benchmark question")
    all_terms = {t for p in pairings for t in p}
    if all_terms & bench.terms:
        permitted.append("a single term shared with a benchmark question")
    hits = sorted({name for t in all_terms for every, name in bench.four.get(t, ()) if every <= all_terms})
    for name in hits[:3]:
        prohibited.append({"rule": "four terms (a): among the terms of the example's pairings", "evaluation_item": name,
                           "detail": ""})

    lines = [line for line in text_in.split("\n") if line.strip()] + [text_out]
    line_stems = [stems(line) for line in lines]
    with_stem, with_answer = defaultdict(set), defaultdict(set)
    for n, ws in enumerate(line_stems):
        for w in ws:
            for key in bench.by_stem_word.get(w, ()):
                if key[0] <= ws:
                    with_stem[key].add(n)
            for key in bench.by_answer_word.get(w, ()):
                if key[1] <= ws:
                    with_answer[key].add(n)
    names = sorted({bench.lines[key] for key, places in with_stem.items()
                    if with_answer.get(key) and len(places | with_answer[key]) > 1})
    for name in names[:3]:
        prohibited.append({"rule": "four terms (b): stem terms in one line, answer terms in another", "evaluation_item": name,
                           "detail": ""})
    if any(with_answer.get(key) and len(places | with_answer[key]) == 1 for key, places in with_stem.items()):
        permitted.append("the four terms of a question within a single line of text")

    for text in lines:
        hit = None
        for key in sentence_keys(text):
            if len(key.split()) >= 6 and key in bench.sentences:
                hit = (bench.sentences[key], key)
                break
        if hit is None:
            w = words(text)
            for i in range(len(w) - 7):
                run = " ".join(w[i:i + 8])
                if run in bench.runs:
                    hit = (bench.runs[run], run)
                    break
        if hit:
            prohibited.append({"rule": "text", "evaluation_item": hit[0], "detail": hit[1][:200]})
            break

    for item in example.get("source_items") or []:
        if isinstance(item, dict) and item.get("dataset") == "StoryAnalogy" and item.get("domain") == "wordanalogy":
            prohibited.append({"rule": "provenance", "evaluation_item": None,
                               "detail": f"StoryAnalogy record {item.get('record_no')} of domain wordanalogy"})
            break
    return prohibited, permitted


def run(train: Path, validation: Path, manifest: Path, manifest_sha256, out: Path) -> int:
    for path in (train, validation, manifest):
        if not path.is_file():
            print(f"REFUSED: file not found: {path}", file=sys.stderr)
            return EXIT_INPUT
    actual = sha256_file(manifest)
    if manifest_sha256 and actual != manifest_sha256:
        print(f"REFUSED: the manifest {manifest} has SHA-256 {actual}, expected {manifest_sha256}", file=sys.stderr)
        return EXIT_INPUT
    bench = Benchmarks(manifest)
    if bench.items == 0:
        print("REFUSED: the manifest holds no items", file=sys.stderr)
        return EXIT_INPUT

    prohibited, permitted = [], Counter()
    files, seen = {}, set()
    for name, path in (("train", train), ("validation", validation)):
        count = 0
        with path.open(encoding="utf-8") as fh:
            for number, line in enumerate(fh, start=1):
                if not line.strip():
                    continue
                try:
                    example = json.loads(line)
                    example_id = example["example_id"]
                    if not isinstance(example["input"], str) or not isinstance(example["output"], str):
                        raise KeyError("input/output")
                except (json.JSONDecodeError, KeyError, TypeError) as err:
                    print(f"REFUSED: {path} line {number} is not a usable example ({err})", file=sys.stderr)
                    return EXIT_INPUT
                if example_id in seen:
                    print(f"REFUSED: example_id {example_id!r} occurs twice", file=sys.stderr)
                    return EXIT_INPUT
                seen.add(example_id)
                count += 1
                bad, fine = check_example(example, bench)
                for kind in set(fine):
                    permitted[kind] += 1
                for match in bad:
                    prohibited.append({
                        "example_id": example_id, "file": name, "source": example.get("source"), "task": example.get("task"),
                        **match,
                        "benchmark": (match["evaluation_item"] or "").split("/")[0].split("-")[0] or None,
                        "source_items": [
                            {k: item.get(k) for k in ("role", "dataset", "file", "record_no", "original_record_id", "list_field",
                                                      "item_no", "relation", "terms", "domain") if item.get(k) is not None}
                            for item in (example.get("source_items") or []) if isinstance(item, dict)],
                        "input": example["input"][:400], "output": example["output"][:200],
                    })
        files[name] = {"path": str(path), "sha256": sha256_file(path), "examples": count}

    examples_hit = len({m["example_id"] for m in prohibited})
    report = {
        "what_this_is": "Overlap check of the analogy training corpus against the AEH evaluation-item manifest. "
                        "See the head of check_corpus_overlap.py for the rules.",
        "status": "pass" if not prohibited else "fail",
        "prohibited_matches": len(prohibited),
        "examples_with_a_prohibited_match": examples_hit,
        "prohibited_by_rule": dict(Counter(m["rule"].split(":")[0] for m in prohibited)),
        "prohibited_by_benchmark": dict(Counter(str(m["benchmark"]) for m in prohibited)),
        "permitted_shared_knowledge_examples": dict(sorted(permitted.items())),
        "corpus_files": files,
        "benchmark_manifest": {"path": str(manifest), "sha256": actual, "items": bench.items,
                               "items_by_benchmark": dict(sorted(bench.by_benchmark.items()))},
        "checker": {"path": "scripts/experiments/analogy_conditions_d_e/check_corpus_overlap.py",
                    "sha256": sha256_file(Path(__file__))},
        "checked_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "prohibited": prohibited,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    total = files["train"]["examples"] + files["validation"]["examples"]
    if prohibited:
        print(f"FAIL: {len(prohibited)} prohibited matches in {examples_hit} of {total} examples. Training must not start. "
              f"Report: {out}", file=sys.stderr)
        for m in prohibited[:10]:
            print(f"  {m['example_id']} [{m['rule']}] {m['evaluation_item']} {m['detail']}", file=sys.stderr)
        return EXIT_PROHIBITED
    print(f"PASS: no prohibited match in {total} examples against {bench.items} evaluation items. Report: {out}")
    return EXIT_PASS


def main() -> int:
    ap = argparse.ArgumentParser(description="Check the analogy training corpus against the AEH evaluation items.")
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--validation", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--manifest-sha256", help="refuse if the manifest is not this file")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    return run(args.train, args.validation, args.manifest, args.manifest_sha256, args.out)


if __name__ == "__main__":
    raise SystemExit(main())
