"""Build the analogy training corpus for AEH conditions D and E.

    python scripts/build_training_corpus.py config/training_corpus_v1.toml

Reads the retained source files (checked against their recorded checksums),
the AEH evaluation-item manifest and the FLAN-T5 tokenizer file, and writes a
release folder: train.jsonl, validation.jsonl, manifest.json,
exclusion_report.json, excluded_records.tsv, partition_manifest.tsv,
length_report.json, overlap_findings.json and representative_examples.jsonl.

The same configuration and the same files always give the same release, byte
for byte. Nothing is read from the database and no AEH code is used. The
policy is described in docs/training_corpus.md; every choice is in the
configuration file.

Order of work, the same for every source:
  1. read the source and drop what the policy excludes (each drop is counted);
  2. choose the analogies to use;
  3. put analogies that share material into one group, and give whole groups
     to the training or the validation partition;
  4. write the tasks, taking constructed wrong choices only from material of
     the same partition;
  5. check every finished example against the evaluation benchmarks and
     against the length limits.
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import random
import re
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

csv.field_size_limit(2**31 - 1)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
LETTERS = "ABCDEFGH"

_SPACE = re.compile(r"\s+")
_WORD = re.compile(r"[a-z0-9]+")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------


def norm(text: str) -> str:
    """Lower case, outer spaces removed, inner runs of white space made one space."""
    return _SPACE.sub(" ", text.strip()).lower()


def one_line(text: str) -> str:
    """White space, line breaks included, made single spaces."""
    return _SPACE.sub(" ", text.strip())


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def stem_word(word: str) -> str:
    """A crude stemmer: drops a final -ing, -ed, -es or -s when three letters remain, then a final -e.

    So "aesthetes" and "aesthete" both give "aesthet", and "making", "makes" and "make" give "mak".
    """
    for ending in ("ing", "ed", "es", "s"):
        if word.endswith(ending) and len(word) - len(ending) >= 3:
            word = word[: -len(ending)]
            break
    if word.endswith("e") and len(word) >= 4:
        word = word[:-1]
    return word


def word_stems(text: str) -> frozenset[str]:
    return frozenset(stem_word(word) for word in _WORD.findall(text.lower()))


def plain_words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def sentences(text: str) -> list[str]:
    """Sentences as strings of plain words, for comparing texts."""
    return [" ".join(plain_words(part)) for part in _SENTENCE_END.split(text.strip()) if part.strip()]


class Groups:
    """Union-find: things joined to one another end up in one group."""

    def __init__(self) -> None:
        self.parent: dict = {}

    def find(self, x):
        parent = self.parent
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def join(self, a, b) -> None:
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b, key=repr)] = min(a, b, key=repr)


def partition_groups(sizes: dict[str, int], share: float, seed: int, label: str) -> dict[str, str]:
    """Give whole groups to validation until it holds about `share` of the tasks.

    Groups are visited in an order fixed by the seed. A group goes to
    validation if it still fits; otherwise it goes to training.
    """
    order = sorted(sizes)
    random.Random(f"{seed}|partition|{label}").shuffle(order)
    target = share * sum(sizes.values())
    held, assignment = 0, {}
    for group in order:
        if held + sizes[group] <= target + 0.5:
            assignment[group] = "validation"
            held += sizes[group]
        else:
            assignment[group] = "train"
    return assignment


# --------------------------------------------------------------------------
# The evaluation benchmarks: what must not be trained on
# --------------------------------------------------------------------------


def is_word_form_question(item: dict) -> bool:
    """Questions about the forms of one word (plural, tense, derivation), not about a relation between things.

    They are BATS categories I01-I10 and D01-D10 and the Google "gram" categories.
    """
    category = item.get("category") or ""
    return (item["benchmark"] == "bats" and category[:1] in ("I", "D")) or \
           (item["benchmark"] == "google" and category.startswith("gram"))


class Benchmarks:
    """The AEH evaluation items, arranged for the overlap rules.

    Three rules decide that an example is prohibited:
      pair rule       a pairing of the example is the stem or the designated
                      answer of a benchmark word question, in either direction;
      four-term rule  the example holds the stem and the designated answer of
                      one benchmark word question: all their terms among the
                      terms of a proportional example, or the stem's terms in
                      one passage of a text example and the answer's terms in
                      another (words compared after crude stemming). In text
                      the rule leaves out questions about the forms of one
                      word ("allow : allows"), because any passage of English
                      holds such forms, and questions whose stem and answer are
                      the same words; in proportional examples it leaves out neither;
      text rule       a text example shares a sentence of six or more words, or
                      a run of eight words, with a benchmark story.
    A single shared term, or a pairing that is only a wrong choice of a
    benchmark question, is ordinary shared knowledge and is not prohibited.
    """

    def __init__(self, manifest: Path) -> None:
        self.every_pairing: set[tuple[str, ...]] = set()       # stems and all choices, both directions
        self.key_pairing: dict[tuple[str, ...], str] = {}       # stems and designated answers, both directions
        self.questions: dict[tuple[frozenset, frozenset], str] = {}
        self.question_terms: dict[frozenset, str] = {}
        self.sentences: dict[str, str] = {}
        self.runs: dict[str, str] = {}
        self.items = 0
        for line in manifest.open(encoding="utf-8"):
            item = json.loads(line)
            self.items += 1
            name = item["aeh_item_id"]
            if item["kind"] == "word":
                stem = tuple(norm(t) for t in item["stem"])
                options = [tuple(norm(t) for t in option) for option in item["options"]]
                answer = options[item["answer_no"] - 1]
                for pairing in (stem, *options):
                    self.every_pairing.update((pairing, pairing[::-1]))
                for pairing in (stem, answer):
                    self.key_pairing.setdefault(pairing, name)
                    self.key_pairing.setdefault(pairing[::-1], name)
                stem_stems = frozenset().union(*(word_stems(t) for t in stem))
                answer_stems = frozenset().union(*(word_stems(t) for t in answer))
                # Not for the text rule: questions about word forms, and questions whose stem and
                # answer are the same words (then there are no four terms, only two words repeated).
                if stem_stems and answer_stems and stem_stems != answer_stems and not is_word_form_question(item):
                    self.questions.setdefault((stem_stems, answer_stems), name)
                self.question_terms.setdefault(frozenset(stem) | frozenset(answer), name)
            else:
                for text in (item["stem"], *item["options"]):
                    for sentence in sentences(text):
                        if len(sentence.split()) >= 6:
                            self.sentences.setdefault(sentence, name)
                    words = plain_words(text)
                    for i in range(len(words) - 7):
                        self.runs.setdefault(" ".join(words[i:i + 8]), name)
        self._by_stem_word = collections.defaultdict(list)
        self._by_answer_word = collections.defaultdict(list)
        for key in self.questions:
            self._by_stem_word[min(key[0])].append(key)
            self._by_answer_word[min(key[1])].append(key)
        self._by_term = collections.defaultdict(list)
        for terms in self.question_terms:
            self._by_term[min(terms)].append(terms)

    # -- rules ---------------------------------------------------------

    def pair_hit(self, pairing: tuple[str, ...]) -> str | None:
        return self.key_pairing.get(tuple(norm(t) for t in pairing))

    def terms_hit(self, terms: set[str]) -> str | None:
        """Four-term rule for a proportional example, given all its terms."""
        hits = [self.question_terms[wanted] for term in terms for wanted in self._by_term.get(term, ()) if wanted <= terms]
        return min(hits) if hits else None

    def passages_hit(self, passages: list[str]) -> str | None:
        """Four-term rule for a text example, given its passages."""
        stems = [word_stems(p) for p in passages]
        with_stem = collections.defaultdict(set)
        with_answer = collections.defaultdict(set)
        for n, words in enumerate(stems):
            for word in words:
                for key in self._by_stem_word.get(word, ()):
                    if key[0] <= words:
                        with_stem[key].add(n)
                for key in self._by_answer_word.get(word, ()):
                    if key[1] <= words:
                        with_answer[key].add(n)
        hits = [self.questions[key] for key, places in with_stem.items()
                if with_answer.get(key) and len(places | with_answer[key]) > 1]
        return min(hits) if hits else None

    def text_hit(self, text: str) -> str | None:
        for sentence in sentences(text):
            if len(sentence.split()) >= 6 and sentence in self.sentences:
                return self.sentences[sentence]
        words = plain_words(text)
        for i in range(len(words) - 7):
            name = self.runs.get(" ".join(words[i:i + 8]))
            if name:
                return name
        return None


# --------------------------------------------------------------------------
# The builder
# --------------------------------------------------------------------------


@dataclass
class Item:
    """One pair of expressions listed by AnalogyKB under a relation."""

    a: str
    b: str
    value: float
    value_kind: str
    relation: str          # "P36 capital", "ConceptNet UsedFor"
    file: str
    record_no: int
    list_field: str
    item_no: int

    def key(self) -> frozenset:
        return frozenset((norm(self.a), norm(self.b)))

    def locator(self, role: str, sha: str) -> dict:
        return {"role": role, "dataset": "AnalogyKB", "file": self.file, "file_sha256": sha, "record_no": self.record_no,
                "list_field": self.list_field, "item_no": self.item_no, "relation": self.relation,
                "value": self.value, "value_kind": self.value_kind, "terms": [self.a, self.b]}


@dataclass
class Pool:
    """The usable items of one relation (or of one side of an analogous pair)."""

    name: str
    relation_ids: list[str]
    family: str                 # "ConceptNet" or "Wikidata"
    items: list[Item]
    listed: set[tuple[str, str]]
    partners: dict[str, set[str]]
    symmetric: bool
    single_answer: bool
    mismatch_allowed: bool
    group: str = ""
    partition: str = ""


@dataclass
class Builder:
    config: dict
    config_path: Path
    counts: dict = field(default_factory=lambda: collections.defaultdict(collections.Counter))
    excluded: list = field(default_factory=list)
    examples: list = field(default_factory=list)
    notes: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        cfg = self.config
        self.seed = cfg["seed"]
        self.share = cfg["validation_share"]
        self.sha: dict[str, str] = {}
        self.paths: dict[str, Path] = {}
        for key, relative in cfg["files"].items():
            self.paths[key] = RAW / relative
            self.sha[relative] = sha256_file(self.paths[key])
        self._check_recorded_checksums()
        manifest = (ROOT / cfg["benchmarks"]["manifest"]).resolve()
        if sha256_file(manifest) != cfg["benchmarks"]["sha256"]:
            sys.exit(f"The evaluation-item manifest is not the one named in the configuration: {manifest}")
        self.benchmarks = Benchmarks(manifest)
        tokenizer_path = ROOT / cfg["tokenizer"]["path"]
        if sha256_file(tokenizer_path) != cfg["tokenizer"]["sha256"]:
            sys.exit(f"The tokenizer file is not the one named in the configuration: {tokenizer_path}")
        from tokenizers import Tokenizer
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.max_in = cfg["limits"]["max_input_tokens"]
        self.max_out = cfg["limits"]["max_output_tokens"]

    def _check_recorded_checksums(self) -> None:
        """The files must be the ones whose checksums were recorded when they were retained."""
        recorded = {}
        listing = ROOT / "docs" / "retained_source_files.sha256"
        for line in listing.read_text(encoding="utf-8").splitlines():
            if line.strip():
                digest, name = line.split(None, 1)
                recorded[name.strip().lstrip("*")] = digest
        for relative, digest in self.sha.items():
            known = recorded.get(relative) or recorded.get("data/raw/" + relative)
            if known is None:
                sys.exit(f"No recorded checksum for {relative} in {listing}")
            if known != digest:
                sys.exit(f"{relative} does not have its recorded checksum")

    # -- common --------------------------------------------------------

    def rng(self, *parts) -> random.Random:
        return random.Random("|".join(str(p) for p in (self.seed, *parts)))

    def tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text).ids)

    def drop(self, source: str, reason: str, record: dict | None = None) -> None:
        self.counts[source]["excluded: " + reason] += 1
        if record is not None:
            self.excluded.append({"source": source, "reason": reason, **record})

    def benchmark_hit(self, example: dict) -> str | None:
        """The four-term rule and the text rule, on the lines the model will be shown."""
        lines = [line for line in example["input"].split("\n") if line.strip()] + [example["output"]]
        hit = self.benchmarks.passages_hit(lines)
        for line in lines:
            hit = hit or self.benchmarks.text_hit(line)
        return hit

    def add(self, example: dict) -> str:
        """Length and benchmark checks on a finished example: "ok" (released), "too long" or "benchmark"."""
        example["input_tokens"] = self.tokens(example["input"])
        example["output_tokens"] = self.tokens(example["output"])
        if example["input_tokens"] > self.max_in or example["output_tokens"] > self.max_out:
            return "too long"
        hit = self.benchmark_hit(example)
        if hit:
            example["_hit"] = hit
            return "benchmark"
        self.examples.append(example)
        return "ok"

    def add_or_drop(self, example: dict, record: dict | None = None) -> bool:
        status = self.add(example)
        if status == "too long":
            self.drop(example["source"], "too long", {"example_id": example["example_id"], **(record or {})})
        elif status == "benchmark":
            self.drop(example["source"], "the finished example holds the stem and answer of an evaluation question, or shares its text",
                      {"example_id": example["example_id"], "evaluation_item": example["_hit"], **(record or {})})
        return status == "ok"

    # ------------------------------------------------------------------
    # AnalogyKB
    # ------------------------------------------------------------------

    def analogykb(self) -> None:
        cfg = self.config["analogykb"]
        source = "AnalogyKB"
        blocked = set(cfg["blocked_words"])
        max_words = cfg["max_words_per_term"]
        symmetric = set(cfg["symmetric_relations"])
        single = set(cfg["single_answer_relations"])
        no_mismatch = set(cfg["no_mismatched_distractor"])
        owner: dict[frozenset, str] = {}   # the two expressions -> the relation that first listed them
        used: set[frozenset] = set()       # pairs already made part of an analogy

        def usable(a: str, b: str, enough: bool, relation: str, relation_id: str, where: dict, attested: bool) -> bool:
            count = self.counts[source]
            count["items read in the relations used"] += 1
            na, nb = norm(a), norm(b)
            if not na or not nb or na == nb or na in nb or nb in na:
                count["excluded: one term repeats or contains the other"] += 1
            elif max(len(a.split()), len(b.split())) > max_words:
                count[f"excluded: a term of more than {max_words} words"] += 1
            elif not enough:
                count["excluded: below the familiarity floor (page views) or the weight floor"] += 1
            elif not attested:
                count["excluded: an expression occurs in too few entries of the Wikidata file"] += 1
            elif blocked & set(plain_words(a + " " + b)):
                count["excluded: crude or offensive wording"] += 1
            elif (na, nb) in self.benchmarks.every_pairing:
                self.drop(source, "the pair is a stem or a choice of an evaluation question",
                          {**where, "terms": [a, b], "relation": relation})
            elif owner.setdefault(frozenset((na, nb)), relation_id) != relation_id:
                count["excluded: the same two expressions already listed under another relation used here"] += 1
            else:
                return True
            return False

        pools: dict[str, Pool] = {}

        def make_pool(name, ids, family, raw_items, file_key, record_no, list_field, relation, kind, floor) -> Pool:
            file = self.config["files"][file_key]
            items, listed, partners = [], set(), collections.defaultdict(set)
            for item_no, (a, b, value) in enumerate(raw_items, start=1):
                listed.add((norm(a), norm(b)))
                partners[norm(a)].add(norm(b))
            for item_no, (a, b, value) in enumerate(raw_items, start=1):
                where = {"file": file, "record_no": record_no, "list_field": list_field, "item_no": item_no}
                attested = family == "ConceptNet" or min(entries[norm(a)], entries[norm(b)]) >= cfg["min_entries_per_expression"]
                if usable(a, b, value >= floor, relation, ids[0], where, attested):
                    items.append(Item(a, b, value, kind, relation, file, record_no, list_field, item_no))
            self.rng("analogykb", name).shuffle(items)
            return Pool(name, ids, family, items, listed, partners, bool(set(ids) & symmetric),
                        all(i in single for i in ids), not (set(ids) & no_mismatch))

        # Same-relation lists. ConceptNet first, then Wikidata, each in the order of the configuration.
        conceptnet = {r["relation"]: (n, r) for n, r in enumerate(read_jsonl(self.paths["analogykb_same_conceptnet"]), start=1)}
        for name in cfg["conceptnet_relations"]:
            record_no, record = conceptnet[name]
            raw = [(a, b, weight) for (a, b), weight in record["tuple"]]
            pools[name] = make_pool(name, [name], "ConceptNet", raw, "analogykb_same_conceptnet", record_no, "tuple",
                                    "ConceptNet " + name, "ConceptNet weight", cfg["min_conceptnet_weight"])
        wikidata = {r["relation"][0]: (n, r) for n, r in enumerate(read_jsonl(self.paths["analogykb_same_wikidata"]), start=1)}
        entries: collections.Counter = collections.Counter()   # expression -> entries of the Wikidata file holding it
        for _, record in wikidata.values():
            for a, b, _ in record["tuple"]:
                entries[norm(a)] += 1
                entries[norm(b)] += 1
        subject_of = {pid: subject for subject, pids in cfg["wikidata_relations"].items() for pid in pids}
        if len(subject_of) != sum(len(pids) for pids in cfg["wikidata_relations"].values()):
            sys.exit("A Wikidata relation is listed under two subjects in the configuration")
        for pid, subject in subject_of.items():
            if pid not in wikidata:
                sys.exit(f"Wikidata relation {pid} of the configuration is not in the source file")
            record_no, record = wikidata[pid]
            raw = [(a, b, views) for a, b, views in record["tuple"]]
            pools[pid] = make_pool(pid, [pid], "Wikidata " + subject, raw, "analogykb_same_wikidata", record_no, "tuple",
                                   " ".join(record["relation"]), "Wikidata page views", cfg["min_page_views"])

        # Pairs of analogous relations: each record has its own two lists.
        analogous_records = read_jsonl(self.paths["analogykb_analogous_wikidata"])
        analogous: list[tuple[int, Pool, Pool]] = []
        for record_no in cfg["analogous_records"]:
            record = analogous_records[record_no - 1]
            sides = []
            for n, (relation_field, list_field) in enumerate((("relation1", "tuple_r1"), ("relation2", "tuple_r2")), start=1):
                pid, label = record[relation_field]
                raw = [(a, b, views) for (a, b), views in record[list_field]]
                sides.append(make_pool(f"analogous record {record_no} side {n}", [pid], "Wikidata " + subject_of.get(pid, "other"), raw,
                                       "analogykb_analogous_wikidata", record_no, list_field, f"{pid} {label}",
                                       "Wikidata page views", cfg["min_page_views"]))
            analogous.append((record_no, *sides))

        def distinct(items: list[Item], limit: int) -> list[Item]:
            """Items in their seeded order, none repeating a first or second expression."""
            seen_a, seen_b, chosen = set(), set(), []
            for item in items:
                a, b = norm(item.a), norm(item.b)
                if a in seen_a or b in seen_b or a in seen_b or b in seen_a or item.key() in used:
                    continue
                seen_a.add(a)
                seen_b.add(b)
                chosen.append(item)
                if len(chosen) == limit:
                    break
            return chosen

        # Units: (base item, answer item, pool for wrong choices, description).
        units = []
        minimum = cfg["min_tasks_per_relation"]
        for name, pool in pools.items():
            cap = cfg["tasks_per_conceptnet_relation"] if pool.family == "ConceptNet" else cfg["tasks_per_relation"]
            chosen = distinct(pool.items, 2 * cap)
            pairs = list(zip(chosen[0::2], chosen[1::2]))
            if len(pairs) >= minimum:
                used.update(item.key() for pair in pairs for item in pair)
            if len(pairs) < minimum:
                self.counts[source]["relations left out: too few usable items"] += 1
                self.notes.setdefault("analogykb_relations_too_small", []).append(pool.items[0].relation if pool.items else name)
                continue
            self.counts[source]["relations used"] += 1
            for base, answer in pairs:
                units.append((base, answer, pool, "same relation", [name]))
        used_analogous = []
        for record_no, side1, side2 in analogous:
            cap = cfg["tasks_per_analogous_pair"]
            first, second = distinct(side1.items, cap), distinct(side2.items, cap)
            pairs = [(x, y) for x, y in zip(first, second) if x.key() != y.key()]
            if len(pairs) < minimum:
                self.counts[source]["analogous relation pairs left out: too few usable items"] += 1
                self.notes.setdefault("analogykb_analogous_pairs_too_small", []).append(
                    f"record {record_no}: {side1.relation_ids[0]} ~ {side2.relation_ids[0]} ({len(side1.items)} and {len(side2.items)} usable items)")
                continue
            used.update(item.key() for pair in pairs for item in pair)
            self.counts[source]["analogous relation pairs used"] += 1
            used_analogous.append((side1.relation_ids[0], side2.relation_ids[0]))
            for base, answer in pairs:
                units.append((base, answer, side2, "analogous relations", [side1.relation_ids[0], side2.relation_ids[0]]))

        # Relation groups: families of the configuration, and relations joined by a used analogous pair.
        groups = Groups()
        for family in cfg["relation_families"]:
            for other in family[1:]:
                groups.join(family[0], other)
        for r1, r2 in used_analogous:
            groups.join(r1, r2)
        members = collections.defaultdict(set)
        for _, _, _, _, ids in units:
            for i in ids:
                members[groups.find(i)].add(i)
        group_name = {root: "AnalogyKB relations " + "+".join(sorted(ids)) for root, ids in members.items()}
        unit_group = [group_name[groups.find(ids[0])] for _, _, _, _, ids in units]
        sizes = collections.Counter(unit_group)
        assignment = partition_groups(sizes, self.share, self.seed, source)
        for name, pool in pools.items():
            pool.group = group_name.get(groups.find(name), "")
            pool.partition = assignment.get(pool.group, "")
        for _, side1, side2 in analogous:
            for side in (side1, side2):
                side.group = group_name.get(groups.find(side.relation_ids[0]), "")
                side.partition = assignment.get(side.group, "")

        # Wrong choices of the third kind come from other relation groups of the same partition and family.
        other_pools = collections.defaultdict(list)
        for pool in pools.values():
            if pool.partition and len(pool.items) >= 2 * minimum:
                other_pools[(pool.partition, pool.family)].append(pool)

        for number, ((base, answer, pool, kind, ids), group) in enumerate(zip(units, unit_group), start=1):
            partition = assignment[group]
            example_id = f"analogykb-{number:05d}"
            rng = self.rng(example_id)
            items = [base.locator("base", self.sha[base.file]), answer.locator("answer", self.sha[answer.file])]
            common = {
                "example_id": example_id, "partition": partition, "source": source, "analogy_form": "proportional",
                "source_group": f"{kind}: " + " ~ ".join(dict.fromkeys((base.relation, answer.relation))),
                "partition_group": group,
            }
            unique_partner = len(pool.partners[norm(answer.a)]) == 1
            if kind == "same relation" and pool.single_answer and unique_partner and number % 2 == 0:
                example = {
                    **common, "task": "completion", "answer_kind": "unique",
                    "answer_origin": "the last term of the answer item, as the source lists it",
                    "distractor_origin": None,
                    "input": f"Complete the analogy: {base.a} is to {base.b} as {answer.a} is to",
                    "output": answer.b, "choices": None, "answer_no": None, "source_items": items,
                    "transformations": ["two items of one source relation joined by us as base and answer",
                                        "the answer's last term left for the model to write"],
                }
            else:
                wrong = self._analogykb_wrong_choices(
                    base, answer, pool, other_pools[(partition, pool.family)],
                    [p for (place, family), ps in sorted(other_pools.items()) if place == partition and family != pool.family for p in ps],
                    group, rng)
                if wrong is None:
                    self.drop(source, "three sound wrong choices could not be made")
                    continue
                options = [((answer.a, answer.b), None, None), *wrong]
                rng.shuffle(options)
                answer_no = 1 + [o[1] for o in options].index(None)
                for (terms, how, item) in options:
                    if item is not None:
                        for it in item:
                            items.append(it.locator(f"distractor ({how})", self.sha[it.file]))
                joined = ("two items of one source relation joined by us as base and answer" if kind == "same relation"
                          else "one item from each of two relations the source names as analogous, joined by us as base and answer")
                example = {
                    **common, "task": "recognition", "answer_kind": "unique",
                    "answer_origin": "the answer item, as the source lists it",
                    "distractor_origin": "constructed by us: " + "; ".join(o[1] for o in options if o[1]),
                    "input": "Which choice completes the analogy?\n" + f"{base.a} is to {base.b} as\n"
                             + "\n".join(f"{LETTERS[i]}. {t[0]} is to {t[1]}" for i, (t, _, _) in enumerate(options)),
                    "output": f"{answer.a} is to {answer.b}",
                    "choices": [f"{t[0]} is to {t[1]}" for t, _, _ in options], "answer_no": answer_no,
                    "source_items": items,
                    "transformations": [joined, "three wrong choices constructed by us and shuffled with the answer by the seed",
                                        "the answer written out in place of a letter"],
                }
            pairings = [(base.a, base.b), (answer.a, answer.b)] + ([tuple(c.split(" is to ")) for c in example["choices"]]
                                                                 if example["choices"] else [])
            example["_pairings"] = [base.key(), answer.key()]
            hit = self._proportional_hit(pairings)
            if hit:
                self.drop(source, "the finished example holds the stem and answer of an evaluation question, or shares its text",
                          {"example_id": example_id, "evaluation_item": hit})
                continue
            self.add_or_drop(example)

    def _analogykb_wrong_choices(self, base: Item, answer: Item, pool: Pool, others: list[Pool], fallback: list[Pool],
                                 group: str, rng: random.Random):
        """Three wrong choices: a wrongly joined pair, a reversed pair, a pair of another relation.

        Where a kind cannot be used for the relation, a pair of another relation takes its place.
        A pair of another relation comes from the same subject (places, people, works, ...) and
        the same partition where there is one, otherwise from another subject of the same partition.
        Each is (terms, how it was made, the source items it came from).
        """
        taken = {norm(t) for t in (base.a, base.b, answer.a, answer.b)}
        free = [i for i in pool.items if not ({norm(i.a), norm(i.b)} & taken)]
        wrong = []
        if pool.mismatch_allowed and len(free) >= 2:
            for _ in range(20):
                x, y = rng.sample(free, 2)
                if (norm(x.a), norm(y.b)) not in pool.listed and (norm(y.b), norm(x.a)) not in pool.listed \
                        and norm(y.b) not in pool.partners.get(norm(x.a), ()) and norm(x.a) != norm(y.b):
                    wrong.append(((x.a, y.b), "first term of one item joined with the second term of another item of the answer's relation", [x, y]))
                    taken |= {norm(x.a), norm(y.b)}
                    break
        if not pool.symmetric:
            candidates = [i for i in free if not ({norm(i.a), norm(i.b)} & taken) and (norm(i.b), norm(i.a)) not in pool.listed]
            if candidates:
                x = rng.choice(candidates)
                wrong.append(((x.b, x.a), "an item of the answer's relation with its terms reversed", [x]))
                taken |= {norm(x.a), norm(x.b)}
        for candidates, how in (([p for p in others if p.group != group], "an item of another relation of the same subject"),
                                ([p for p in fallback if p.group != group], "an item of another relation")):
            tries = 0
            while len(wrong) < 3 and candidates and tries < 40:
                tries += 1
                other = rng.choice(candidates)
                x = rng.choice(other.items)
                if {norm(x.a), norm(x.b)} & taken or x.relation in [w[2][0].relation for w in wrong if w[1].startswith("an item of another")]:
                    continue
                wrong.append(((x.a, x.b), how, [x]))
                taken |= {norm(x.a), norm(x.b)}
        return wrong if len(wrong) == 3 else None

    def _proportional_hit(self, pairings: list[tuple[str, ...]]) -> str | None:
        for pairing in pairings:
            hit = self.benchmarks.pair_hit(pairing)
            if hit:
                return hit
        return self.benchmarks.terms_hit({norm(t) for pairing in pairings for t in pairing})

    # ------------------------------------------------------------------
    # E-KAR, training split
    # ------------------------------------------------------------------

    def ekar(self) -> None:
        source = "E-KAR"
        file = self.config["files"]["ekar_train"]
        records = read_jsonl(self.paths["ekar_train"])
        kept = []
        for record_no, r in enumerate(records, start=1):
            self.counts[source]["source records (questions)"] += 1
            where = {"file": file, "record_no": record_no, "original_record_id": r["id"]}
            stem = tuple(t.strip() for t in r["question"].split(":"))
            choices = [tuple(t.strip() for t in text.split(":")) for text in r["choices"]["text"]]
            answer = r["choices"]["label"].index(r["answerKey"])
            if any(len(c) != len(stem) for c in choices) or len(choices) != 4 or not all(all(c) for c in (stem, *choices)):
                self.drop(source, "choices and stem differ in number of terms, or a term is empty", where)
                continue
            hit = self._proportional_hit([stem, *choices])
            if hit:
                self.drop(source, "a pairing of the question is the stem or answer of an evaluation question, or the question holds both",
                          {**where, "evaluation_item": hit})
                continue
            kept.append((record_no, r, stem, choices, answer))

        # Questions sharing their stem pairing or their answer pairing go together.
        groups = Groups()
        for record_no, r, stem, choices, answer in kept:
            groups.join(("q", record_no), ("p", frozenset(norm(t) for t in stem)))
            groups.join(("q", record_no), ("p", frozenset(norm(t) for t in choices[answer])))
        first = {}
        for record_no, r, *_ in kept:
            first.setdefault(groups.find(("q", record_no)), r["id"])
        group_of = {record_no: "E-KAR group " + first[groups.find(("q", record_no))] for record_no, *_ in kept}
        self.counts[source]["groups of questions sharing a stem or answer pairing"] = len(set(group_of.values()))
        self.counts[source]["questions in a group of more than one"] = sum(
            n for n in collections.Counter(group_of.values()).values() if n > 1)

        with_explanation = [record_no for record_no, r, _, _, answer in kept
                            if len(r["explanation"]) == 5 and r["explanation"][0].strip() and r["explanation"][answer + 1].strip()]
        chosen = set(self.rng("ekar explanation").sample(with_explanation,
                                                         min(self.config["ekar"]["explanation_tasks"], len(with_explanation))))
        sizes = collections.Counter()
        for record_no, *_ in kept:
            sizes[group_of[record_no]] += 2 if record_no in chosen else 1
        assignment = partition_groups(sizes, self.share, self.seed, source)

        def said(terms: tuple[str, ...]) -> str:
            return " is to ".join(terms) if len(terms) == 2 else " : ".join(terms)

        for record_no, r, stem, choices, answer in kept:
            group = group_of[record_no]
            where = {"role": "question", "dataset": "E-KAR", "file": file, "file_sha256": self.sha[file],
                     "record_no": record_no, "original_record_id": r["id"], "split": "train"}
            common = {"_pairings": [frozenset(norm(t) for t in stem), frozenset(norm(t) for t in choices[answer])],
                      "partition": assignment[group], "source": source,
                      "analogy_form": "proportional" if len(stem) == 2 else "multi-term",
                      "source_group": "E-KAR question " + r["id"], "partition_group": group}
            example_id = f"ekar-{r['id']}-recognition"
            order = list(range(4))
            self.rng(example_id).shuffle(order)
            link = "as" if len(stem) == 2 else "is like"
            released = self.add_or_drop({
                "example_id": example_id, **common, "task": "recognition", "answer_kind": "unique",
                "answer_origin": "the source's designated answer",
                "distractor_origin": "the source's own wrong choices",
                "input": f"Which choice completes the analogy?\n{said(stem)} {link}\n"
                         + "\n".join(f"{LETTERS[i]}. {said(choices[k])}" for i, k in enumerate(order)),
                "output": said(choices[answer]),
                "choices": [said(choices[k]) for k in order], "answer_no": 1 + order.index(answer),
                "source_items": [where],
                "transformations": ["terms divided at ':'" + (" and written with 'is to'" if len(stem) == 2 else " and written with ' : '"),
                                    "the source's four choices put in a new order by the seed",
                                    "the answer written out in place of its letter"],
            }, {"file": file, "record_no": record_no})
            if record_no in chosen and released:
                example_id = f"ekar-{r['id']}-explanation"
                sentence = (f"Explain the analogy: {said(stem)} as {said(choices[answer])}." if len(stem) == 2
                            else f"Explain the analogy: {said(stem)} is like {said(choices[answer])}.")
                self.add_or_drop({
                    "example_id": example_id, **common, "task": "explanation", "answer_kind": "reference",
                    "answer_origin": "the source's explanation of the question followed by its explanation of the designated answer",
                    "distractor_origin": None,
                    "input": sentence,
                    "output": one_line(r["explanation"][0]) + " " + one_line(r["explanation"][answer + 1]),
                    "choices": None, "answer_no": None, "source_items": [where],
                    "transformations": ["terms divided at ':'", "the stem and the designated answer given together",
                                        "two of the source's five explanation sentences joined by a space"],
                }, {"file": file, "record_no": record_no})

    # ------------------------------------------------------------------
    # StoryAnalogy
    # ------------------------------------------------------------------

    def story_analogy(self) -> None:
        source = "StoryAnalogy"
        cfg = self.config["story_analogy"]
        file = self.config["files"]["story_pairs"]
        rows = list(csv.DictReader(self.paths["story_pairs"].open(encoding="utf-8", newline="")))
        questions = json.loads(self.paths["story_questions"].read_text(encoding="utf-8"))
        question_texts = {norm(t) for q in questions for t in (q["source"], *q["choices"])}
        seen_pairs = set()
        eligible = collections.defaultdict(list)
        for row_no, row in enumerate(rows, start=1):
            self.counts[source]["source records (story pairs)"] += 1
            where = {"file": file, "record_no": row_no, "domain": row["domain"]}
            s1, s2 = one_line(row["s1"]), one_line(row["s2"])
            relation, entity = float(row["relation"]), float(row["entity"])
            pair = frozenset((norm(s1), norm(s2)))
            if row["domain"] in cfg["excluded_domains"]:
                self.drop(source, f"domain {row['domain']}: made from SAT, U2, U4 and SCAN questions", where)
            elif norm(s1) in question_texts or norm(s2) in question_texts:
                self.drop(source, "shares a story with the authors' 360 multiple-choice questions", where)
            elif len(pair) == 1 or pair in seen_pairs:
                self.drop(source, "the two stories are the same, or the pair repeats an earlier one", where)
            elif not (relation >= cfg["min_relation_similarity"] and entity < cfg["max_entity_similarity_below"]):
                self.counts[source]["excluded: relation similarity under the floor, or entity similarity at or over the ceiling"] += 1
            else:
                hit = self.benchmarks.passages_hit([s1, s2]) or self.benchmarks.text_hit(s1) or self.benchmarks.text_hit(s2)
                if hit:
                    self.drop(source, "matches an evaluation question (its four terms in the two stories, or shared story text)",
                              {**where, "evaluation_item": hit})
                else:
                    seen_pairs.add(pair)
                    eligible[row["domain"]].append((relation / (1 + entity), row_no, s1, s2, relation, entity, row["domain"]))
        chosen = []
        for domain in sorted(eligible):
            ranked = sorted(eligible[domain], key=lambda e: (-e[0], e[1]))
            cap = cfg["domain_caps"].get(domain, len(ranked))
            chosen.extend(ranked[:cap])
            self.counts[source][f"qualifying pairs, {domain}"] = len(ranked)
            self.counts[source]["excluded: over the cap of its domain"] += max(0, len(ranked) - cap)
        chosen.sort(key=lambda e: e[1])

        # Pairs sharing a story, or a sentence of five or more words, go together.
        groups = Groups()
        for _, row_no, s1, s2, *_ in chosen:
            for text in (s1, s2):
                groups.join(("row", row_no), ("text", norm(text)))
                for sentence in sentences(text):
                    if len(sentence.split()) >= 5:
                        groups.join(("row", row_no), ("sentence", sentence))
        lowest = {}
        for _, row_no, *_ in chosen:
            root = groups.find(("row", row_no))
            lowest[root] = min(lowest.get(root, row_no), row_no)
        group_of = {row_no: f"StoryAnalogy group {lowest[groups.find(('row', row_no))]}" for _, row_no, *_ in chosen}
        sizes = collections.Counter(group_of.values())
        self.counts[source]["groups of pairs sharing a story or sentence"] = len(sizes)
        self.counts[source]["largest group (pairs)"] = max(sizes.values())
        assignment = partition_groups(sizes, self.share, self.seed, source)

        by_place = collections.defaultdict(list)
        for entry in chosen:
            by_place[(assignment[group_of[entry[1]]], entry[6])].append(entry)

        for _, row_no, s1, s2, relation, entity, domain in chosen:
            group, partition = group_of[row_no], assignment[group_of[row_no]]
            where = {"role": "pair", "dataset": "StoryAnalogy", "file": file, "file_sha256": self.sha[file], "record_no": row_no,
                     "domain": domain, "relation_similarity": relation, "entity_similarity": entity}
            common = {"partition": partition, "source": source, "analogy_form": "narrative",
                      "source_group": f"StoryAnalogy pair {row_no}", "partition_group": group}
            rng = self.rng("story", row_no)
            if rng.random() < 0.5:
                example_id = f"story-{row_no:05d}-generation"
                example = {
                    "example_id": example_id, **common, "task": "generation", "answer_kind": "reference",
                    "answer_origin": "the pair's second story; one acceptable answer among many",
                    "distractor_origin": None,
                    "input": f"Write a short story that is analogous to this one.\nStory: {s1}",
                    "output": s2, "choices": None, "answer_no": None, "source_items": [where],
                    "transformations": ["the pair's first story given, its second to be written", "white space made single spaces"],
                }
                example["_passages"] = [s1, s2]
            else:
                example_id = f"story-{row_no:05d}-recognition"
                example = None
                for _ in range(8):
                    others = [e for e in rng.sample(by_place[(partition, domain)], min(12, len(by_place[(partition, domain)])))
                              if group_of[e[1]] != group and norm(e[3]) not in (norm(s1), norm(s2))][:3]
                    if len(others) < 3 or len({norm(e[3]) for e in others}) < 3:
                        continue
                    options = [(s2, None), *((e[3], e) for e in others)]
                    rng.shuffle(options)
                    passages = [s1, *(text for text, _ in options)]
                    example = {
                        "_passages": passages,
                        "example_id": example_id, **common, "task": "recognition", "answer_kind": "unique",
                        "answer_origin": "the pair's second story",
                        "distractor_origin": "constructed by us: the second stories of three other pairs of the same domain and partition, "
                                             "from other groups; not judged by anyone to be non-analogous",
                        "input": f"Story: {s1}\nWhich of these stories is most analogous to it?\n"
                                 + "\n".join(f"{LETTERS[i]}. {text}" for i, (text, _) in enumerate(options)),
                        "output": s2,
                        "choices": [text for text, _ in options], "answer_no": 1 + [e for _, e in options].index(None),
                        "source_items": [where] + [
                            {"role": "distractor (second story of another pair)", "dataset": "StoryAnalogy", "file": file,
                             "file_sha256": self.sha[file], "record_no": e[1], "domain": e[6],
                             "relation_similarity": e[4], "entity_similarity": e[5]} for _, e in options if e is not None],
                        "transformations": ["the pair's second story shuffled by the seed with three constructed wrong choices",
                                            "the answer written out in place of a letter", "white space made single spaces"],
                    }
                    if self.benchmark_hit(example):
                        example = None
                        continue
                    break
                if example is None:
                    self.drop(source, "three sound wrong choices could not be made", {"record_no": row_no})
                    continue
            self.add_or_drop(example, {"file": file, "record_no": row_no})

    # ------------------------------------------------------------------
    # ProPara-Logy (ParallelPARC)
    # ------------------------------------------------------------------

    def proparalogy(self) -> None:
        source = "ProPara-Logy"
        cfg = self.config["proparalogy"]
        left_out = {(e["set"], e["record_no"]): e for e in cfg["excluded"]}
        records = []
        seen_ids = collections.Counter()
        for label in ("gold", "silver"):
            file = self.config["files"]["proparalogy_" + label]
            for record_no, row in enumerate(csv.DictReader(self.paths["proparalogy_" + label].open(encoding="utf-8", newline="")), start=1):
                self.counts[source][f"source records, {label} set"] += 1
                where = {"file": file, "record_no": record_no, "original_record_id": row["sample_id"], "set": label}
                seen_ids[(label, row["sample_id"])] += 1
                if (label, record_no) in left_out:
                    entry = left_out[(label, record_no)]
                    if entry["sample_id"] != row["sample_id"]:
                        sys.exit(f"ProPara-Logy exclusion {entry} does not match the record found there: {row['sample_id']}")
                    self.drop(source, entry["reason"], where)
                    continue
                base, target = one_line(row["source_paragraph"]), one_line(row["target_paragraph"])
                mapping = one_line(row["relations"])
                if not base or not target or not mapping:
                    self.drop(source, "a paragraph or the relation mapping is empty", where)
                    continue
                hit = self.benchmarks.passages_hit([base, target]) or self.benchmarks.text_hit(base) or self.benchmarks.text_hit(target)
                if hit:
                    self.drop(source, "matches an evaluation question (its four terms in the two paragraphs, or shared text)",
                              {**where, "evaluation_item": hit})
                    continue
                records.append({"label": label, "record_no": record_no, "row": row, "base": base, "target": target,
                                "mapping": mapping, "where": where,
                                "occurrence": seen_ids[(label, row["sample_id"])]})
        if set(left_out) - {(r["set"], r["record_no"]) for r in self.excluded if r["source"] == source and "set" in r}:
            sys.exit("A ProPara-Logy exclusion of the configuration was not found in the files")

        # Records with the same base title, target title or paragraph go together.
        groups = Groups()
        for n, r in enumerate(records):
            groups.join(("r", n), ("base", norm(r["row"]["source_subject"])))
            groups.join(("r", n), ("target", norm(r["row"]["target_subject"])))
            groups.join(("r", n), ("text", norm(r["base"])))
            groups.join(("r", n), ("text", norm(r["target"])))
        roots = {}
        for n in range(len(records)):
            roots.setdefault(groups.find(("r", n)), len(roots) + 1)
        for n, r in enumerate(records):
            r["group"] = f"ProPara-Logy group {roots[groups.find(('r', n))]:03d}"
        sizes = collections.Counter(r["group"] for r in records)
        self.counts[source]["groups of records sharing a base or target title"] = len(sizes)
        self.counts[source]["largest group (records)"] = max(sizes.values())
        assignment = partition_groups(sizes, self.share, self.seed, source)
        by_partition = collections.defaultdict(list)
        for r in records:
            r["partition"] = assignment[r["group"]]
            by_partition[r["partition"]].append(r)

        n_choices = cfg["recognition_choices"]
        for r in records:
            row, label = r["row"], r["label"]
            suffix = "" if r["occurrence"] == 1 else f"-{r['occurrence']}"
            stem = f"proparalogy-{label}-{r['record_no']:03d}"
            where = {"role": "pair", "dataset": "ProPara-Logy", "file": r["where"]["file"],
                     "file_sha256": self.sha[r["where"]["file"]], "record_no": r["record_no"],
                     "original_record_id": row["sample_id"], "set": label,
                     "original_use": "the authors' gold test set" if label == "gold" else "the authors' silver training set",
                     "base_title": row["source_subject"], "target_title": row["target_subject"],
                     "target_field": row["target_field"], "analogy_type": row.get("analogy_type")}
            common = {"partition": r["partition"], "source": source, "analogy_form": "scientific process",
                      "source_group": f"ProPara-Logy {label} record {r['record_no']}{suffix}", "partition_group": r["group"]}
            rng = self.rng(stem)
            mapping_example = {
                "_passages": [r["base"], r["target"]],
                "example_id": stem + "-explanation", **common, "task": "explanation", "answer_kind": "reference",
                "answer_origin": "the source's list of corresponding relations",
                "distractor_origin": None,
                "input": f"Process 1: {r['base']}\nProcess 2: {r['target']}\n"
                         "Which relations of process 1 correspond to which relations of process 2?",
                "output": r["mapping"], "choices": None, "answer_no": None, "source_items": [where],
                "transformations": ["the source's two analogous paragraphs given, its list of corresponding relations to be written",
                                    "white space, line breaks included, made single spaces"],
            }
            recognition_example = None
            pool = [o for o in by_partition[r["partition"]]
                    if norm(o["row"]["source_subject"]) != norm(row["source_subject"])
                    and norm(o["row"]["target_subject"]) != norm(row["target_subject"])
                    and o["group"] != r["group"]] or \
                   [o for o in by_partition[r["partition"]]
                    if norm(o["row"]["source_subject"]) != norm(row["source_subject"])
                    and norm(o["row"]["target_subject"]) != norm(row["target_subject"])]
            near = [o for o in pool if o["row"]["target_field"] == row["target_field"]]
            for _ in range(8):
                picked, seen = [], {norm(r["target"])}
                for candidates in (near, pool):
                    for o in rng.sample(candidates, len(candidates)):
                        if len(picked) < n_choices - 1 and norm(o["target"]) not in seen:
                            picked.append(o)
                            seen.add(norm(o["target"]))
                if len(picked) < n_choices - 1:
                    break
                options = [(r["target"], None), *((o["target"], o) for o in picked)]
                rng.shuffle(options)
                answer_no = 1 + [o for _, o in options].index(None)
                recognition_example = {
                    "_passages": [r["base"], *(text for text, _ in options)],
                    "example_id": stem + "-recognition", **common, "task": "recognition", "answer_kind": "unique",
                    "answer_origin": "the source's analogous paragraph",
                    "distractor_origin": "constructed by us: the analogous paragraphs of other records of the same partition, with another "
                                         "base and another target title, of the same target field where there is one; the source's own "
                                         "distractor and random paragraphs are not used",
                    "input": f"Process: {r['base']}\nWhich of these processes is most analogous to it?\n"
                             + "\n".join(f"{LETTERS[i]}. {text}" for i, (text, _) in enumerate(options)),
                    "output": LETTERS[answer_no - 1],
                    "choices": [text for text, _ in options], "answer_no": answer_no,
                    "source_items": [where] + [
                        {"role": "distractor (analogous paragraph of another record)", "dataset": "ProPara-Logy",
                         "file": o["where"]["file"], "file_sha256": self.sha[o["where"]["file"]], "record_no": o["record_no"],
                         "original_record_id": o["row"]["sample_id"], "set": o["label"],
                         "same_target_field": o["row"]["target_field"] == row["target_field"]} for _, o in options if o is not None],
                    "transformations": ["the source's analogous paragraph shuffled by the seed with constructed wrong choices",
                                        "the answer given as a letter, because the choices are paragraphs",
                                        "white space, line breaks included, made single spaces"],
                }
                if self.benchmark_hit(recognition_example):
                    recognition_example = None
                    continue
                break
            # One task a record. The seed decides which; if that one is too long, the other is tried.
            first, second = (recognition_example, mapping_example) if rng.random() < 0.5 else (mapping_example, recognition_example)
            statuses = []
            for attempt in (first, second):
                statuses.append(self.add(attempt) if attempt is not None else "benchmark")
                if statuses[-1] == "ok":
                    break
            if statuses[-1] == "ok" and len(statuses) == 2:
                self.counts[source]["given its other task because the first was too long or matched an evaluation question"] += 1
            elif statuses[-1] != "ok":
                self.drop(source, "neither task could be released (" + " and ".join(sorted(set(statuses))) + ")", r["where"])

    # ------------------------------------------------------------------
    # Release
    # ------------------------------------------------------------------

    def build(self) -> None:
        self.analogykb()
        self.ekar()
        self.story_analogy()
        self.proparalogy()
        self.remove_shared_text()
        ids = [e["example_id"] for e in self.examples]
        if len(ids) != len(set(ids)):
            sys.exit("Two examples have the same example_id")

    def remove_shared_text(self) -> None:
        """Last check across sources: no story, paragraph or sentence of five or more words in both partitions.

        Each source is partitioned on its own, and two sources can draw on the same original text
        (StoryAnalogy and ProPara-Logy both use ProPara paragraphs). A validation example that shares
        such text with a training example is taken out.
        """
        def texts(e: dict) -> set[str]:
            found = set()
            for passage in e.get("_passages", []):
                found.add(norm(passage))
                found.update(s for s in sentences(passage) if len(s.split()) >= 5)
            return found

        in_training = set()
        for e in self.examples:
            if e["partition"] == "train":
                in_training |= texts(e)
        kept = []
        for e in self.examples:
            if e["partition"] == "validation" and texts(e) & in_training:
                self.drop(e["source"], "validation example sharing a story, paragraph or sentence with a training example",
                          {"example_id": e["example_id"]})
            else:
                kept.append(e)
        self.examples = kept

    def length_report(self) -> dict:
        def spread(values: list[int]) -> dict:
            values = sorted(values)
            at = lambda p: values[min(len(values) - 1, int(p * len(values)))]
            return {"median": at(0.5), "p90": at(0.9), "p95": at(0.95), "p99": at(0.99), "longest": values[-1],
                    "mean": round(sum(values) / len(values), 1)}
        report = {"unit": "FLAN-T5 tokens, end-of-sequence token included",
                  "limits": {"input": self.max_in, "output": self.max_out},
                  "released examples over a limit": sum(e["input_tokens"] > self.max_in or e["output_tokens"] > self.max_out
                                                        for e in self.examples),
                  "by source and task": {}}
        cells = collections.defaultdict(list)
        for e in self.examples:
            cells[(e["source"], e["analogy_form"], e["task"])].append(e)
            cells[("all", "all", "all")].append(e)
        for (source, form, task), group in sorted(cells.items()):
            report["by source and task"][f"{source} | {form} | {task}"] = {
                "examples": len(group), "input": spread([e["input_tokens"] for e in group]),
                "output": spread([e["output_tokens"] for e in group]),
                "input over 256": sum(e["input_tokens"] > 256 for e in group),
                "input over 384": sum(e["input_tokens"] > 384 for e in group),
                "output over 64": sum(e["output_tokens"] > 64 for e in group),
                "total tokens": sum(e["input_tokens"] + e["output_tokens"] for e in group),
            }
        return report

    def overlap_findings(self) -> dict:
        """What the two partitions share. The first four must be nothing; the rest is reported."""
        train = [e for e in self.examples if e["partition"] == "train"]
        validation = [e for e in self.examples if e["partition"] == "validation"]

        def per_partition(function) -> tuple[set, set]:
            return ({x for e in train for x in function(e)}, {x for e in validation for x in function(e)})

        def source_pairings(e):
            return e.get("_pairings", [])

        def passages(e):
            return [norm(t) for t in e.get("_passages", [])]

        def long_sentences(e):
            return [s for p in passages(e) for s in sentences(p) if len(s.split()) >= 5]

        def terms(e):
            return [t for pairing in source_pairings(e) for t in pairing]

        findings = {}
        for name, function in (("groups in both partitions", lambda e: [e["partition_group"]]),
                               ("source pairings (AnalogyKB items; E-KAR stems and answers) in both partitions", source_pairings),
                               ("stories or paragraphs in both partitions", passages),
                               ("sentences of five or more words in both partitions", long_sentences)):
            a, b = per_partition(function)
            findings[name] = len(a & b)
        a, b = per_partition(terms)
        findings["single expressions of proportional examples in both partitions (ordinary shared vocabulary; not prevented)"] = {
            "count": len(a & b), "of validation expressions": len(b)}
        a, b = per_partition(lambda e: [(item["dataset"], item["file"], item["record_no"], item.get("list_field"), item.get("item_no"))
                                        for item in e["source_items"]])
        findings["source items in both partitions, wrong choices included"] = len(a & b)
        return findings

    def write(self) -> Path:
        out = ROOT / self.config["release_dir"]
        out.mkdir(parents=True, exist_ok=True)
        order = {"AnalogyKB": 0, "E-KAR": 1, "StoryAnalogy": 2, "ProPara-Logy": 3}
        self.examples.sort(key=lambda e: (order[e["source"]], e["example_id"]))
        files = {}
        findings = self.overlap_findings()

        def public(e: dict) -> dict:
            return {k: v for k, v in e.items() if not k.startswith("_")}

        for partition in ("train", "validation"):
            path = out / f"{partition}.jsonl"
            with path.open("w", encoding="utf-8", newline="\n") as handle:
                for e in self.examples:
                    if e["partition"] == partition:
                        handle.write(json.dumps(public(e), ensure_ascii=False, sort_keys=True) + "\n")
            files[path.name] = path

        counts = collections.defaultdict(collections.Counter)
        for e in self.examples:
            for key in (("by partition", e["partition"]), ("by source", e["source"]),
                        ("by source and partition", f"{e['source']} | {e['partition']}"),
                        ("by analogy form", e["analogy_form"]), ("by task", e["task"]), ("by answer kind", e["answer_kind"]),
                        ("by source, form, task and partition", f"{e['source']} | {e['analogy_form']} | {e['task']} | {e['partition']}")):
                counts[key[0]][key[1]] += 1
        underlying = {}
        for source in order:
            mine = [e for e in self.examples if e["source"] == source]
            records = {(i["file"], i["record_no"]) for e in mine for i in e["source_items"] if not i["role"].startswith("distractor")}
            items = {(i["file"], i["record_no"], i.get("list_field"), i.get("item_no")) for e in mine for i in e["source_items"]
                     if not i["role"].startswith("distractor")}
            underlying[source] = {
                "tasks": len(mine),
                "distinct analogies (one base-and-answer pairing, question, story pair or process pair)": len({e["source_group"] if source != "AnalogyKB" else e["example_id"] for e in mine}),
                "source records drawn on for analogies": len(records),
                "source items drawn on for analogies (AnalogyKB: list entries)": len(items),
                "partition groups": len({e["partition_group"] for e in mine}),
                "partition groups in validation": len({e["partition_group"] for e in mine if e["partition"] == "validation"}),
            }

        with (out / "partition_manifest.tsv").open("w", encoding="utf-8", newline="\n") as handle:
            handle.write("example_id\tpartition\tsource\tanalogy_form\ttask\tpartition_group\tsource_group\n")
            for e in self.examples:
                handle.write("\t".join(e[k] for k in ("example_id", "partition", "source", "analogy_form", "task",
                                                      "partition_group", "source_group")) + "\n")
        with (out / "excluded_records.tsv").open("w", encoding="utf-8", newline="\n") as handle:
            handle.write("source\treason\tfile\trecord_no\tdetail\n")
            for r in self.excluded:
                detail = {k: v for k, v in r.items() if k not in ("source", "reason", "file", "record_no")}
                handle.write("\t".join((r["source"], r["reason"], str(r.get("file", "")), str(r.get("record_no", "")),
                                        json.dumps(detail, ensure_ascii=False, sort_keys=True))) + "\n")
        (out / "exclusion_report.json").write_text(json.dumps(
            {"what this is": "Counts of what was read and what was left out, by source and reason. "
                             "excluded_records.tsv lists the records left out one by one, where a reason applies to single records.",
             "counts": {source: dict(sorted(c.items())) for source, c in self.counts.items()},
             "notes": self.notes}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        (out / "length_report.json").write_text(json.dumps(self.length_report(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        (out / "overlap_findings.json").write_text(json.dumps(findings, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

        samples = []
        cells = collections.defaultdict(list)
        for e in self.examples:
            cells[(e["source"], e["analogy_form"], e["task"])].append(e)
        for key in sorted(cells):
            group = cells[key]
            picks = self.rng("examples", *key).sample(group, min(2, len(group)))
            samples.extend(picks)
            samples.append(max(group, key=lambda e: e["input_tokens"] + e["output_tokens"]))
        with (out / "representative_examples.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
            for e in samples:
                handle.write(json.dumps(public(e), ensure_ascii=False, sort_keys=True) + "\n")

        for name in ("partition_manifest.tsv", "excluded_records.tsv", "exclusion_report.json", "length_report.json",
                     "overlap_findings.json", "representative_examples.jsonl"):
            files[name] = out / name
        manifest = {
            "corpus": "AEH analogy training corpus", "version": self.config["version"], "seed": self.seed,
            "built_by": {"script": "scripts/build_training_corpus.py", "script_sha256": sha256_file(Path(__file__)),
                         "configuration": str(self.config_path.relative_to(ROOT)), "configuration_sha256": sha256_file(self.config_path)},
            "inputs": {
                "source_files": {relative: digest for relative, digest in sorted(self.sha.items())},
                "evaluation_item_manifest": {"path": self.config["benchmarks"]["manifest"], "sha256": self.config["benchmarks"]["sha256"],
                                             "items": self.benchmarks.items},
                "tokenizer": {"model": "google/flan-t5-large", "path": self.config["tokenizer"]["path"],
                              "sha256": self.config["tokenizer"]["sha256"]},
            },
            "limits": self.config["limits"], "targets": self.config["targets"],
            "counts": {name: dict(sorted(c.items())) for name, c in counts.items()},
            "underlying_material": underlying,
            "train_validation_overlap": findings,
            "files": {name: {"sha256": sha256_file(path), "bytes": path.stat().st_size,
                             **({"examples": sum(1 for _ in path.open(encoding="utf-8"))} if name.endswith(".jsonl") else {})}
                      for name, path in sorted(files.items())},
        }
        (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    config_path = args.config.resolve()
    builder = Builder(tomllib.loads(config_path.read_text(encoding="utf-8")), config_path)
    builder.build()
    out = builder.write()
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    print(json.dumps({"release": str(out.relative_to(ROOT)), "counts": manifest["counts"],
                      "underlying_material": manifest["underlying_material"],
                      "train_validation_overlap": manifest["train_validation_overlap"]}, indent=1, ensure_ascii=False))
    print(json.dumps({source: dict(c) for source, c in builder.counts.items()}, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
