"""Build training corpus v2: v1's candidates and further candidates, kept where an AI judge accepted them.

    python scripts/build_training_corpus_v2.py config/training_corpus_v2.toml candidates STAGE OUT.jsonl [--limit N]
    python scripts/build_training_corpus_v2.py config/training_corpus_v2.toml release

The builder first makes corpus v1's examples again, with the v1 configuration
and the v1 rules, and stops unless they are the released v1 files byte for
byte. It then makes the further candidates, all with the partitions v1 gave
to their groups:

  story_reserve    StoryAnalogy pairs that qualified for v1 and were over the cap of their domain;
  analogykb_more   further pairs of items from the relations v1 used;
  second_tasks     for E-KAR and ProPara-Logy analogies the judge found sound, the task v1 did not make;
  refined          derived tasks for candidates whose analogy is sound and whose only fault is in the
                   way the task is put (competing wrong choices; a completion that needs a context).

`candidates` writes the candidates of one stage for the judge (the judgments
themselves are organized by scripts/vet_training_corpus.py). `release` makes
every candidate again, checks each one that was judged against its recorded
checksum, keeps those the judge accepted, and writes the release with the
same checks and reports as v1.

A candidate's partition is fixed, with its group, before it is judged: a
constructed wrong choice comes from material of the candidate's own
partition, and the task that is released must be the task that was judged.
After the selection the partition checks are run again on what is released.

The four source methods below are the v1 methods of build_training_corpus.py
with additions; the additions are marked "v2:". Nothing in v1's script,
configuration or release is changed.
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import sys
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_training_corpus import (LETTERS, RAW, ROOT, Builder, Groups, Item, Pool, norm, one_line,  # noqa: E402
                                   partition_groups, plain_words, read_jsonl, sentences, sha256_file)

STAGES = ("story_reserve", "analogykb_more", "second_tasks", "refined")


def judged_by(j: dict) -> dict:
    """Who made a judgment and how, as the exported record states it (scripts/vet_training_corpus.py export)."""
    c = j.get("judge_config")
    by = {"judge": j["judge"], "judge_name": j["judge_name"],
          "model": c["model_returned"] if c else "claude-fable-5.2",
          "access": f"{c['provider']} {c['api']} API" if c else "Cursor subagent",
          "reasoning_effort": c["reasoning_effort"] if c else None,
          "examples_in_request": c["examples_in_request"] if c else None,
          "prompt_version": j["prompt_version"], "prompt_sha256": j["prompt_sha256"],
          "pass": j["pass"], "job": j["job"], "batch": j["batch"], "judged_at": j["judged_at"]}
    if "adopted_from" in j:
        by["adopted_from"] = j["adopted_from"]
    return by


def content_sha(example: dict) -> str:
    return hashlib.sha256((example["input"] + "\n" + example["output"]).encode("utf-8")).hexdigest()


class Wide(Builder):
    """The v1 builder, also making the further candidates of v2."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.more = self.config["more"]
        self.extras: dict[str, list] = {stage: [] for stage in STAGES}
        self.more_counts = collections.defaultdict(collections.Counter)
        self.first: dict[str, dict] = {}     # first-pass judgments by candidate id
        self.audit: dict[str, dict] = {}
        path = ROOT / self.config["vetting"]["judgments"]
        if path.exists():
            for line in path.open(encoding="utf-8"):
                j = json.loads(line)
                if j["pass"] == "first":
                    self.first[j["id"]] = j
                elif j["pass"] == "audit":
                    self.audit[j["id"]] = j

    # -- common ----------------------------------------------------------

    def extra(self, stage: str, example: dict) -> bool:
        """The checks of add() on a further candidate; it is kept apart from v1's examples."""
        source = example["source"]
        if "_all_pairings" in example and self._proportional_hit(example["_all_pairings"]):
            self.more_counts[source][f"{stage}: holds the stem and answer of an evaluation question"] += 1
            return False
        example["input_tokens"] = self.tokens(example["input"])
        example["output_tokens"] = self.tokens(example["output"])
        if example["input_tokens"] > self.max_in or example["output_tokens"] > self.max_out:
            self.more_counts[source][f"{stage}: too long"] += 1
            return False
        if self.benchmark_hit(example):
            self.more_counts[source][f"{stage}: holds the stem and answer of an evaluation question, or shares its text"] += 1
            return False
        example["_stage"] = stage
        self.extras[stage].append(example)
        self.more_counts[source][f"{stage}: candidates made"] += 1
        return True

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

        def distinct(items: list[Item], limit: int, after: list[Item] = ()) -> list[Item]:
            """Items in their seeded order, none repeating a first or second expression.

            v2: `after` holds the items chosen before from the same list; the new ones repeat none of their expressions.
            """
            seen_a, seen_b, chosen = set(), set(), []
            for item in after:
                seen_a.add(norm(item.a))
                seen_b.add(norm(item.b))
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
        chosen_before: dict[str, list[Item]] = {}                      # v2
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
            chosen_before[name] = chosen                               # v2
            for base, answer in pairs:
                units.append((base, answer, pool, "same relation", [name]))
        used_analogous = []
        analogous_before: dict[int, tuple[list[Item], list[Item]]] = {}  # v2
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
            analogous_before[record_no] = (first, second)              # v2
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
        self._akb_other_pools = other_pools                            # v2
        self.akb_units: dict[str, tuple] = {}                          # v2: example id -> what it was made from

        for number, ((base, answer, pool, kind, ids), group) in enumerate(zip(units, unit_group), start=1):
            example_id = f"analogykb-{number:05d}"
            self.akb_units[example_id] = (number, base, answer, pool, kind, ids, group, assignment[group])
            example = self._akb_example(example_id, self.akb_units[example_id])
            if example is None:
                self.drop(source, "three sound wrong choices could not be made")
                continue
            hit = self._proportional_hit(example["_all_pairings"])
            if hit:
                self.drop(source, "the finished example holds the stem and answer of an evaluation question, or shares its text",
                          {"example_id": example_id, "evaluation_item": hit})
                continue
            self.add_or_drop(example)

        # v2: further pairs of items from the relations used, in the same seeded order, numbered after v1's.
        more = self.more["analogykb"]
        further = []
        for name, pool in pools.items():
            if name not in chosen_before:
                continue
            cap = more["extra_tasks_per_conceptnet_relation"] if pool.family == "ConceptNet" else more["extra_tasks_per_relation"]
            chosen = distinct(pool.items, 2 * cap, chosen_before[name])
            pairs = list(zip(chosen[0::2], chosen[1::2]))
            used.update(item.key() for pair in pairs for item in pair)
            further += [(rank, base, answer, pool, "same relation", [name]) for rank, (base, answer) in enumerate(pairs)]
        for record_no, side1, side2 in analogous:
            if record_no not in analogous_before:
                continue
            cap = more["extra_tasks_per_analogous_pair"]
            first = distinct(side1.items, cap, analogous_before[record_no][0])
            second = distinct(side2.items, cap, analogous_before[record_no][1])
            pairs = [(x, y) for x, y in zip(first, second) if x.key() != y.key()]
            used.update(item.key() for pair in pairs for item in pair)
            further += [(rank, base, answer, side2, "analogous relations", [side1.relation_ids[0], side2.relation_ids[0]])
                        for rank, (base, answer) in enumerate(pairs)]
        for number, (rank, base, answer, pool, kind, ids) in enumerate(further, start=len(units) + 1):
            example_id = f"analogykb-{number:05d}"
            group = group_name[groups.find(ids[0])]
            self.akb_units[example_id] = (number, base, answer, pool, kind, ids, group, assignment[group])
            example = self._akb_example(example_id, self.akb_units[example_id])
            if example is None:
                self.more_counts[source]["analogykb_more: three sound wrong choices could not be made"] += 1
                continue
            example["_rank"] = rank
            self.extra("analogykb_more", example)

    def _akb_example(self, example_id: str, unit: tuple, recognition_only: bool = False, avoid: frozenset = frozenset()):
        """One AnalogyKB task, as v1 makes it. v2: `recognition_only` and `avoid` serve the derived tasks."""
        number, base, answer, pool, kind, ids, group, partition = unit
        source = "AnalogyKB"
        other_pools = self._akb_other_pools
        rng = self.rng(example_id)
        items = [base.locator("base", self.sha[base.file]), answer.locator("answer", self.sha[answer.file])]
        common = {
            "example_id": example_id, "partition": partition, "source": source, "analogy_form": "proportional",
            "source_group": f"{kind}: " + " ~ ".join(dict.fromkeys((base.relation, answer.relation))),
            "partition_group": group,
        }
        unique_partner = len(pool.partners[norm(answer.a)]) == 1
        if not recognition_only and kind == "same relation" and pool.single_answer and unique_partner and number % 2 == 0:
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
            wrong = None
            for _ in range(12 if avoid else 1):
                wrong = self._analogykb_wrong_choices(
                    base, answer, pool, other_pools[(partition, pool.family)],
                    [p for (place, family), ps in sorted(other_pools.items()) if place == partition and family != pool.family for p in ps],
                    group, rng)
                if wrong is None or not any(frozenset(norm(t) for t in w[0]) in avoid for w in wrong):
                    break
                wrong = None
            if wrong is None:
                return None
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
        example["_all_pairings"] = [(base.a, base.b), (answer.a, answer.b)] + (
            [tuple(c.split(" is to ")) for c in example["choices"]] if example["choices"] else [])
        example["_pairings"] = [base.key(), answer.key()]
        return example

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

        self.ekar_questions: dict[str, tuple] = {}                     # v2: question id -> its parts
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
            self.ekar_questions[r["id"]] = (stem, choices, answer, order, link, said, where, common, file, record_no)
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
            # v2: the explanation task is made for every question that has an explanation; v1 released it
            # for the questions drawn by the seed, the others are second-task candidates.
            if record_no in with_explanation and released:
                example_id = f"ekar-{r['id']}-explanation"
                sentence = (f"Explain the analogy: {said(stem)} as {said(choices[answer])}." if len(stem) == 2
                            else f"Explain the analogy: {said(stem)} is like {said(choices[answer])}.")
                example = {
                    "example_id": example_id, **common, "task": "explanation", "answer_kind": "reference",
                    "answer_origin": "the source's explanation of the question followed by its explanation of the designated answer",
                    "distractor_origin": None,
                    "input": sentence,
                    "output": one_line(r["explanation"][0]) + " " + one_line(r["explanation"][answer + 1]),
                    "choices": None, "answer_no": None, "source_items": [where],
                    "transformations": ["terms divided at ':'", "the stem and the designated answer given together",
                                        "two of the source's five explanation sentences joined by a space"],
                }
                if record_no in chosen:
                    self.add_or_drop(example, {"file": file, "record_no": record_no})
                elif self.more["second_tasks"]["ekar"]:
                    example["_first_task"] = f"ekar-{r['id']}-recognition"
                    self.extra("second_tasks", example)

    def _ekar_without(self, example_id: str, question_id: str, competing: list[str]):
        """v2: the recognition task of an E-KAR question without one competing wrong choice."""
        stem, choices, answer, order, link, said, where, common, file, record_no = self.ekar_questions[question_id]
        drop = {order[LETTERS.index(letter)] for letter in competing}
        if len(drop) != 1 or answer in drop:
            return None
        left = [k for k in order if k not in drop]
        return {
            "example_id": example_id, **common, "task": "recognition", "answer_kind": "unique",
            "answer_origin": "the source's designated answer",
            "distractor_origin": "the source's own wrong choices, without one that the judge found as defensible as the answer",
            "input": f"Which choice completes the analogy?\n{said(stem)} {link}\n"
                     + "\n".join(f"{LETTERS[i]}. {said(choices[k])}" for i, k in enumerate(left)),
            "output": said(choices[answer]),
            "choices": [said(choices[k]) for k in left], "answer_no": 1 + left.index(answer),
            "source_items": [where],
            "transformations": ["terms divided at ':'" + (" and written with 'is to'" if len(stem) == 2 else " and written with ' : '"),
                                "the source's four choices put in a new order by the seed",
                                "one of the source's wrong choices left out, three choices remain",
                                "the answer written out in place of its letter"],
        }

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
        reserve = []                                                   # v2: qualifying pairs over the cap of their domain
        for domain in sorted(eligible):
            ranked = sorted(eligible[domain], key=lambda e: (-e[0], e[1]))
            cap = cfg["domain_caps"].get(domain, len(ranked))
            chosen.extend(ranked[:cap])
            reserve.extend(ranked[cap:])
            self.counts[source][f"qualifying pairs, {domain}"] = len(ranked)
            self.counts[source]["excluded: over the cap of its domain"] += max(0, len(ranked) - cap)
        chosen.sort(key=lambda e: e[1])
        reserve.sort(key=lambda e: e[1])

        # Pairs sharing a story, or a sentence of five or more words, go together.
        def grouping(entries: list) -> Groups:
            groups = Groups()
            for _, row_no, s1, s2, *_ in entries:
                for text in (s1, s2):
                    groups.join(("row", row_no), ("text", norm(text)))
                    for sentence in sentences(text):
                        if len(sentence.split()) >= 5:
                            groups.join(("row", row_no), ("sentence", sentence))
            return groups

        groups = grouping(chosen)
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

        self.story_rows: dict[int, tuple] = {}                         # v2: row -> (entry, partition, group name)
        for entry in chosen:
            row_no = entry[1]
            group, partition = group_of[row_no], assignment[group_of[row_no]]
            self.story_rows[row_no] = (entry, partition, group)
            rng = self.rng("story", row_no)
            if rng.random() < 0.5:
                example = self._story_generation(entry, partition, group)
            else:
                example = self._story_recognition(f"story-{row_no:05d}-recognition", entry, partition, group, rng,
                                                  by_place, group_of)
                if example is None:
                    self.drop(source, "three sound wrong choices could not be made", {"record_no": row_no})
                    continue
            self.add_or_drop(example, {"file": file, "record_no": row_no})

        # v2: the pairs over the caps. Grouped together with v1's pairs; a pair that falls into a group of
        # v1 takes that group's partition; a pair that would join a training group to a validation group
        # is left out; the remaining new groups are given to the partitions as v1's were.
        if not self.more["story_analogy"]["use_pairs_over_domain_caps"]:
            return
        wide = grouping(chosen + reserve)
        places = collections.defaultdict(set)
        names = {}
        for _, row_no, *_ in chosen:
            root = wide.find(("row", row_no))
            places[root].add(assignment[group_of[row_no]])
            names[root] = min(names.get(root, group_of[row_no]), group_of[row_no])
        new_sizes = collections.Counter()
        for _, row_no, *_ in reserve:
            root = wide.find(("row", row_no))
            if root not in places:
                lowest[root] = min(lowest.get(root, row_no), row_no)
                new_sizes[root] += 1
        new_assignment = partition_groups({f"StoryAnalogy group {lowest[root]}": n for root, n in new_sizes.items()},
                                          self.share, self.seed, source + " over the caps")
        self._story_wide_group = {}
        kept = []
        for entry in reserve:
            row_no = entry[1]
            root = wide.find(("row", row_no))
            if len(places.get(root, ())) == 2:
                self.more_counts[source]["story_reserve: would join a training group and a validation group"] += 1
                continue
            if root in places:
                group, partition = names[root], next(iter(places[root]))
            else:
                group = f"StoryAnalogy group {lowest[root]}"
                partition = new_assignment[group]
            self.story_rows[row_no] = (entry, partition, group)
            kept.append(entry)
        for entry in chosen + kept:
            self._story_wide_group[entry[1]] = wide.find(("row", entry[1]))
        self._story_by_place = collections.defaultdict(list)
        for entry in sorted(chosen + kept, key=lambda e: e[1]):
            self._story_by_place[(self.story_rows[entry[1]][1], entry[6])].append(entry)
        for entry in kept:
            row_no = entry[1]
            _, partition, group = self.story_rows[row_no]
            rng = self.rng("story", row_no)
            if rng.random() < 0.5:
                example = self._story_generation(entry, partition, group)
            else:
                example = self._story_recognition(f"story-{row_no:05d}-recognition", entry, partition, group, rng,
                                                  self._story_by_place, self._story_wide_group)
                if example is None:
                    self.more_counts[source]["story_reserve: three sound wrong choices could not be made"] += 1
                    continue
            self.extra("story_reserve", example)

    def _story_common(self, entry: tuple, partition: str, group: str) -> tuple:
        _, row_no, s1, s2, relation, entity, domain = entry
        file = self.config["files"]["story_pairs"]
        where = {"role": "pair", "dataset": "StoryAnalogy", "file": file, "file_sha256": self.sha[file], "record_no": row_no,
                 "domain": domain, "relation_similarity": relation, "entity_similarity": entity}
        common = {"partition": partition, "source": "StoryAnalogy", "analogy_form": "narrative",
                  "source_group": f"StoryAnalogy pair {row_no}", "partition_group": group}
        return where, common

    def _story_generation(self, entry: tuple, partition: str, group: str) -> dict:
        _, row_no, s1, s2, *_ = entry
        where, common = self._story_common(entry, partition, group)
        example = {
            "example_id": f"story-{row_no:05d}-generation", **common, "task": "generation", "answer_kind": "reference",
            "answer_origin": "the pair's second story; one acceptable answer among many",
            "distractor_origin": None,
            "input": f"Write a short story that is analogous to this one.\nStory: {s1}",
            "output": s2, "choices": None, "answer_no": None, "source_items": [where],
            "transformations": ["the pair's first story given, its second to be written", "white space made single spaces"],
        }
        example["_passages"] = [s1, s2]
        return example

    def _story_recognition(self, example_id: str, entry: tuple, partition: str, group: str, rng, by_place: dict,
                           group_of: dict, avoid: frozenset = frozenset()):
        """A StoryAnalogy recognition task, as v1 makes it. v2: `avoid` holds stories not to be used as wrong choices."""
        _, row_no, s1, s2, relation, entity, domain = entry
        file = self.config["files"]["story_pairs"]
        where, common = self._story_common(entry, partition, group)
        mine = group_of[row_no]
        example = None
        for _ in range(8):
            others = [e for e in rng.sample(by_place[(partition, domain)], min(12, len(by_place[(partition, domain)])))
                      if group_of[e[1]] != mine and norm(e[3]) not in (norm(s1), norm(s2)) and norm(e[3]) not in avoid][:3]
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
        return example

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

        self.proparalogy_records: dict[str, tuple] = {}                # v2: id stem -> what its tasks are made from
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
            pool = [o for o in by_partition[r["partition"]]
                    if norm(o["row"]["source_subject"]) != norm(row["source_subject"])
                    and norm(o["row"]["target_subject"]) != norm(row["target_subject"])
                    and o["group"] != r["group"]] or \
                   [o for o in by_partition[r["partition"]]
                    if norm(o["row"]["source_subject"]) != norm(row["source_subject"])
                    and norm(o["row"]["target_subject"]) != norm(row["target_subject"])]
            near = [o for o in pool if o["row"]["target_field"] == row["target_field"]]
            self.proparalogy_records[stem] = (r, where, common, pool, near)
            recognition_example = self._proparalogy_recognition(stem + "-recognition", stem, rng)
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
            # v2: the task v1 did not make is a second-task candidate.
            if statuses == ["ok"] and second is not None and self.more["second_tasks"]["proparalogy"]:
                second["_first_task"] = first["example_id"]
                self.extra("second_tasks", second)

    def _proparalogy_recognition(self, example_id: str, stem: str, rng, avoid: frozenset = frozenset()):
        """A ProPara-Logy recognition task, as v1 makes it. v2: `avoid` holds paragraphs not to be used as wrong choices."""
        r, where, common, pool, near = self.proparalogy_records[stem]
        row = r["row"]
        n_choices = self.config["proparalogy"]["recognition_choices"]
        recognition_example = None
        for _ in range(8):
            picked, seen = [], {norm(r["target"])} | set(avoid)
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
                "example_id": example_id, **common, "task": "recognition", "answer_kind": "unique",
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
        return recognition_example

    # ------------------------------------------------------------------
    # v2: all candidates
    # ------------------------------------------------------------------

    def build(self) -> None:
        """Corpus v1 again (checked against the release), then the further candidates."""
        super().build()
        self.check_v1()
        self.v1_examples = list(self.examples)
        v1_ids = {e["example_id"] for e in self.v1_examples}
        for e in self.v1_examples:
            e["_stage"] = "v1"
        # A second task is a candidate only where the judge found the analogy sound in the first task.
        self.extras["second_tasks"] = [e for e in self.extras["second_tasks"]
                                       if self.first.get(e["_first_task"], {}).get("analogy") == "sound"]
        self.refine()
        # A further candidate must not share a story, paragraph or sentence of five or more words with a
        # v1 example of the other partition (two sources can draw on the same original text).
        texts = {"train": set(), "validation": set()}
        for e in self.v1_examples:
            texts[e["partition"]] |= self._texts(e)
        for stage in STAGES:
            kept = []
            for e in self.extras[stage]:
                other = "validation" if e["partition"] == "train" else "train"
                if self._texts(e) & texts[other]:
                    self.more_counts[e["source"]][f"{stage}: shares text with a v1 example of the other partition"] += 1
                else:
                    kept.append(e)
            self.extras[stage] = kept
        self.everything = {e["example_id"]: e for e in self.v1_examples}
        for stage in STAGES:
            for e in self.extras[stage]:
                if e["example_id"] in self.everything:
                    sys.exit(f"Two candidates have the id {e['example_id']}")
                self.everything[e["example_id"]] = e
        assert v1_ids <= set(self.everything)

    @staticmethod
    def _texts(e: dict) -> set[str]:
        found = set()
        for passage in e.get("_passages", []):
            found.add(norm(passage))
            found.update(s for s in sentences(passage) if len(s.split()) >= 5)
        return found

    def check_v1(self) -> None:
        """The examples made by the v1 rules must be the released v1 files, byte for byte."""
        release = self.config["v1_release"]
        order = {"AnalogyKB": 0, "E-KAR": 1, "StoryAnalogy": 2, "ProPara-Logy": 3}
        self.examples.sort(key=lambda e: (order[e["source"]], e["example_id"]))
        for partition in ("train", "validation"):
            text = "".join(json.dumps({k: v for k, v in e.items() if not k.startswith("_")}, ensure_ascii=False, sort_keys=True) + "\n"
                           for e in self.examples if e["partition"] == partition)
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            on_disk = sha256_file(ROOT / release["dir"] / f"{partition}.jsonl")
            if not digest == on_disk == release[f"{partition}_sha256"]:
                sys.exit(f"Corpus v1 was not reproduced: {partition}.jsonl made again has sha256 {digest}, the released "
                         f"file {on_disk}, the configuration {release[f'{partition}_sha256']}")

    def refine(self) -> None:
        """Derived tasks for candidates whose analogy the judge found sound and whose only fault is in the task."""
        cfg = self.more["refinements"]
        candidates = {e["example_id"]: e for e in self.examples}
        for stage in ("story_reserve", "analogykb_more", "second_tasks"):
            candidates.update({e["example_id"]: e for e in self.extras[stage]})
        for original_id in sorted(self.first):
            j, e = self.first[original_id], candidates.get(original_id)
            if e is None or j["disposition"] == "ACCEPT" or j["analogy"] != "sound" or not j["defects"]:
                continue
            new_id, defects, derived, how = original_id + "-r1", set(j["defects"]), None, None
            if e["task"] == "recognition" and cfg["replace_competing_choices"] and defects == {"competing_choice"} and j["competing"]:
                competing = [e["choices"][LETTERS.index(letter)] for letter in j["competing"]]
                if e["answer_no"] - 1 in [LETTERS.index(letter) for letter in j["competing"]]:
                    continue
                how = "the judge found the analogy sound and a wrong choice as defensible as the answer; "
                if e["source"] == "AnalogyKB":
                    avoid = frozenset(frozenset(norm(t) for t in c.split(" is to ")) for c in competing)
                    derived = self._akb_example(new_id, self.akb_units[original_id], recognition_only=True, avoid=avoid)
                    how += "the wrong choices were made again without it"
                elif e["source"] == "StoryAnalogy":
                    row_no = e["source_items"][0]["record_no"]
                    entry, partition, group = self.story_rows[row_no]
                    derived = self._story_recognition(new_id, entry, partition, group, self.rng(new_id), self._story_by_place,
                                                      self._story_wide_group, frozenset(norm(c) for c in competing))
                    how += "the wrong choices were drawn again without it"
                elif e["source"] == "ProPara-Logy":
                    stem = original_id.rsplit("-", 1)[0]
                    derived = self._proparalogy_recognition(new_id, stem, self.rng(new_id), frozenset(norm(c) for c in competing))
                    if derived is not None:
                        derived["source_group"] = e["source_group"]
                    how += "the wrong choices were drawn again without it"
                elif e["source"] == "E-KAR":
                    derived = self._ekar_without(new_id, e["source_items"][0]["original_record_id"], j["competing"])
                    how += "that choice was left out"
            elif (e["task"] == "completion" and cfg["completion_to_recognition"]
                  and defects <= {"needs_context", "inadequate_output"}):
                derived = self._akb_example(new_id, self.akb_units[original_id], recognition_only=True)
                how = ("the judge found the analogy sound and the completion in need of a context, or not the only "
                       "right one; the same analogy was made a recognition task")
            if derived is None:
                if how:
                    self.more_counts[e["source"]]["refined: a derived task could not be made"] += 1
                continue
            derived["_derived_from"] = original_id
            derived["_refinement"] = how
            derived["transformations"] = derived["transformations"] + [f"derived from candidate {original_id}: {how}"]
            self.extra("refined", derived)

    # ------------------------------------------------------------------
    # v2: release
    # ------------------------------------------------------------------

    def release(self) -> Path:
        registered = {}
        with (ROOT / self.config["vetting"]["candidates"]).open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                registered[row["example_id"]] = row
        problems = []
        for i, row in registered.items():
            e = self.everything.get(i)
            if e is None:
                problems.append(f"{i}: judged, but not made by this build")
            elif content_sha(e) != row["sha256_input_output"] or e["partition"] != row["partition"]:
                problems.append(f"{i}: differs from the candidate that was judged")
            elif i in self.first and self.first[i]["sha256_input_output"] != row["sha256_input_output"]:
                problems.append(f"{i}: its judgment is of other text")
        if problems:
            sys.exit(f"{len(problems)} candidates are not as they were judged, e.g. " + "; ".join(problems[:5]))

        selected, vetting = [], collections.defaultdict(collections.Counter)
        judges, audit_judges, audit_outcomes = collections.Counter(), collections.Counter(), collections.defaultdict(collections.Counter)
        for i in registered:
            e, j, a = self.everything[i], self.first.get(i), self.audit.get(i)
            cell = f"{e['source']} | {e['analogy_form']} | {e['task']}"
            if j is None:
                vetting[cell]["not judged"] += 1
                continue
            vetting[cell][j["disposition"]] += 1
            if a is not None:
                audit_outcomes[f"{j['judge_name']}, audited by {a['judge_name']}"][f"{j['disposition']} then {a['disposition']}"] += 1
            if j["disposition"] != "ACCEPT":
                continue
            if a is not None and a["disposition"] != "ACCEPT":
                vetting[cell]["accepted, then not accepted by the second judge of the audit"] += 1
                continue
            e = dict(e)
            e["candidate_stage"] = e["_stage"]
            e["derived_from"] = e.get("_derived_from")
            e["refinement"] = e.get("_refinement")
            # The production judgment that admitted the example, with its judge; and, where the example was drawn
            # for the audit, the second judge, who also accepted it (otherwise it is not here).
            e["vetting"] = {"disposition": "ACCEPT", "notes": j["notes"], **judged_by(j), "audited": a is not None,
                            "audit": None if a is None else {"disposition": a["disposition"], **judged_by(a)}}
            judges[e["vetting"]["judge_name"]] += 1
            if a is not None:
                audit_judges[f"{e['vetting']['judge_name']}, audited by {a['judge_name']}"] += 1
            if e["task"] == "completion" and "other_answers" in j["notes"]:
                e["answer_kind"] = "reference"
                e["transformations"] = e["transformations"] + [
                    "answer kind set to 'reference': the judge noted that other answers would also be right"]
            selected.append(e)
        self.examples = selected
        before = len(self.examples)
        self.remove_shared_text()
        self.vetting_counts = {"by source, form and task": {k: dict(v) for k, v in sorted(vetting.items())},
                               "accepted": before,
                               "accepted by production judge": dict(sorted(judges.items())),
                               "accepted and audited, by the two judges": dict(sorted(audit_judges.items())),
                               "audit, production judgment then audit judgment": {
                                   k: dict(sorted(v.items())) for k, v in sorted(audit_outcomes.items())},
                               "audit rule": "an accepted example that the second judge did not accept is left out; "
                                             "a second judgment never admits an example the production judgment did not accept",
                               "validation examples taken out for sharing text with a training example": before - len(self.examples)}
        findings = self.overlap_findings()
        must_be_none = [k for k, v in findings.items() if isinstance(v, int) and v]
        if must_be_none:
            sys.exit(f"The partitions of the selection share material: { {k: findings[k] for k in must_be_none} }")
        for source, counter in self.more_counts.items():
            for reason, n in counter.items():
                self.counts[source]["v2 " + reason] = n
        out = self.write()
        manifest_path = out / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["built_by"] = {
            "script": "scripts/build_training_corpus_v2.py", "script_sha256": sha256_file(Path(__file__)),
            "v1_script": "scripts/build_training_corpus.py",
            "v1_script_sha256": sha256_file(Path(__file__).with_name("build_training_corpus.py")),
            "configuration": str(self.config_path.relative_to(ROOT)), "configuration_sha256": sha256_file(self.config_path),
            "v1_configuration": self.config["base"], "v1_configuration_sha256": sha256_file(ROOT / self.config["base"]),
        }
        manifest["description"] = ("AI-vetted: every example was accepted by an AI judge under the prompt named below; "
                                   "each example names its judge under 'vetting'. Two judging models are represented. "
                                   "Not human-validated and not a gold standard.")
        vetting_files = {name: {"path": self.config["vetting"][name], "sha256": sha256_file(ROOT / self.config["vetting"][name])}
                         for name in ("candidates", "judgments", "judge_prompt")}
        counts = collections.Counter(e["candidate_stage"] for e in self.examples)
        manifest["vetting"] = {"files": vetting_files, "candidates_judged": len(self.first),
                               "second_judgments_of_the_audit": len(self.audit), **self.vetting_counts,
                               "released by stage": dict(sorted(counts.items())),
                               "released by production judge": dict(sorted(collections.Counter(
                                   e["vetting"]["judge_name"] for e in self.examples).items())),
                               "released derived tasks": sum(e["derived_from"] is not None for e in self.examples)}
        manifest_path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        return out


def load_config(path: Path) -> dict:
    own = tomllib.loads(path.read_text(encoding="utf-8"))
    config = tomllib.loads((ROOT / own["base"]).read_text(encoding="utf-8"))
    config.update(own)
    return config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("config", type=Path)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("candidates")
    p.add_argument("stage", choices=STAGES)
    p.add_argument("out", type=Path)
    p.add_argument("--limit", type=int, help="analogykb_more: at most this many, taken evenly over the relations")
    p.add_argument("--registered", type=Path, help="candidates already registered (TSV); they are not written again")
    sub.add_parser("release")
    sub.add_parser("check")
    args = parser.parse_args()
    config_path = args.config.resolve()
    builder = Wide(load_config(config_path), config_path)
    builder.build()
    summary = {stage: len(items) for stage, items in builder.extras.items()}
    print(json.dumps({"v1 examples reproduced": len(builder.v1_examples), "further candidates": summary,
                      "counts": {s: dict(c) for s, c in builder.more_counts.items()}}, indent=1, ensure_ascii=False))
    if args.command == "candidates":
        done = set()
        if args.registered and args.registered.exists():
            with args.registered.open(encoding="utf-8") as handle:
                done = {row["example_id"] for row in csv.DictReader(handle, delimiter="\t")}
        rows = [e for e in builder.extras[args.stage] if e["example_id"] not in done]
        if args.stage == "analogykb_more":
            # No further tasks from a relation of which the judge accepted too small a share of v1's tasks.
            share = collections.defaultdict(lambda: [0, 0])
            for e in builder.v1_examples:
                j = builder.first.get(e["example_id"])
                if e["source"] == "AnalogyKB" and j:
                    share[e["source_group"]][0] += j["disposition"] == "ACCEPT"
                    share[e["source_group"]][1] += 1
            floor = builder.more["analogykb"]["min_accepted_share"]
            low = {g for g, (a, n) in share.items() if n and a / n < floor}
            print(f"relations with an accepted share under {floor}: {len(low)} of {len(share)}")
            rows = [e for e in rows if e["source_group"] not in low]
            rows.sort(key=lambda e: (e["_rank"], e["example_id"]))
        if args.limit is not None:
            rows = rows[:args.limit]
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8", newline="\n") as handle:
            for e in rows:
                handle.write(json.dumps({k: v for k, v in e.items() if not k.startswith("_")}, ensure_ascii=False, sort_keys=True) + "\n")
        print(f"{args.stage}: {len(rows)} candidates written to {args.out}")
        print(json.dumps(dict(collections.Counter(f"{e['source']} | {e['analogy_form']} | {e['task']} | {e['partition']}" for e in rows)), indent=1))
    elif args.command == "release":
        out = builder.release()
        manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        print(json.dumps({"release": str(out.relative_to(ROOT)), "counts": manifest["counts"],
                          "underlying_material": manifest["underlying_material"],
                          "train_validation_overlap": manifest["train_validation_overlap"],
                          "vetting": manifest["vetting"]}, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
