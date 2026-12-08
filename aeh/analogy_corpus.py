"""Analogy-recognition training corpus: four-option questions built from AnalogyKB
(ConceptNet and Wikidata relations) and UniMorph English (inflection and derivation).

    python -m aeh.analogy_corpus --out data/analogy_corpus/prototype_v1 [--seed 20261117] [--scale 1.0]

What a question is
------------------
A relation R from one of the sources supplies ordered concept pairs.  A question
takes two pairs of R, a SOURCE pair (a, b) shown complete and a TARGET pair (c, d)
whose second term is asked for, and four options: d and three distractors.
A pair of related concepts is not an analogy; the analogy is the claim that
(a, b) and (c, d) instantiate the same relation, and the question tests whether
the model can find the completion that preserves it.

    Complete the analogy by choosing the best answer.
    Paris is to France as Berlin is to:
    A. Germany
    B. Austria
    C. Munich
    D. German
    Answer:            -> "A"

Distractor strategies (recorded per option):
  same_neighborhood   an object of R for a different subject: right kind of thing,
                      wrong relation to c (Austria for Berlin)
  relation_confusion  a term related to c in the KB under a relation other than R
                      (Munich: shares a border / same country with Berlin)
  direction_reversal  a term of c's own type (a subject of R): confuses the roles
                      (Paris for Berlin)
  morphological       for UniMorph questions: another inflected or derived form of
                      the same lemma, the same form of a different lemma, or, for
                      irregular lemmas, the regular rule misapplied (flagged
                      constructed_form; it is a word form, not an asserted fact)
  random_negative     an object from an unrelated relation of the same source
A distractor is accepted only if it is not a KB-attested object of c under R or an
equivalent relation (both directions for symmetric relations), is not c or d, and
is not a duplicate of another option.  Because ConceptNet relations are open
(many true objects per subject are simply absent from the KB), questions on them
carry the flag `open_relation`; Wikidata facts are flagged `unverified_fact`
(checked against the KB only, not against live Wikidata); both are reported, not
hidden.

Sources, revisions and filters are in RELATIONS below; everything is deterministic
given --seed.  Output: train.jsonl, valid.jsonl (stratified 90/10 by broad
category, grouped by target pair so no completed analogy, target pair, or
option permutation of one appears in both), rejected.jsonl (with reasons),
summary.json.  The overlap audit against the AEH word benchmarks is in
summary.json and per question (`overlap`).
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
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import RAW_DIR

GENERATOR_VERSION = "0.1.0"
DEFAULT_SEED = 20261117
KB_DIR = RAW_DIR / "analogykb"
UNIMORPH_DIR = RAW_DIR / "unimorph_eng"
SOURCE_REVISIONS = {
    "analogykb": {"repo": "github.com/siyuyuan/analogykb", "commit": "81d6db5ab9caed41e723b47993f3e6daa051104f",
                  "zip_sha256": "f0adeef4e4ec49d89c9aa65682c1d2a22c98343e96d20d229c56b8d759939c34",
                  "license": "no LICENSE in repo; ConceptNet CC BY-SA 4.0, Wikidata CC0"},
    "unimorph_eng": {"repo": "github.com/unimorph/eng", "commit": "66e0e9e8e2dcd196da081a25a48e5c1fe3d8b49b",
                     "files": {"eng": "20a191cefdc7cad6fa74b00f49d6f658684f17b14541aae372e5a3d5a8c15c67",
                               "eng.derivations.tsv": "743fff8ddb3ff26ae413af1fa859806106ffff69628be4cb7ed4d34f677deed2"},
                     "license": "CC BY-SA 3.0"},
}
PROMPT_HEAD = "Complete the analogy by choosing the best answer."
LETTERS = "ABCD"
DETERMINER = re.compile(r"^(a|an|the|my|your|some|his|her|their|our|to|be) ")
BAD_TERM = re.compile(r"[\d()\[\]/:;\"'’,.!?]|^-|-$|^\W")


# --------------------------------------------------------------------------- #
# Relation specifications                                                      #
# --------------------------------------------------------------------------- #

@dataclass
class RelationSpec:
    key: str                      # our name, e.g. "wd:P36 capital"
    source: str                   # conceptnet | wikidata | unimorph
    source_relation: str          # label as it appears in the source
    broad_category: str           # encyclopedic | lexical_semantic | conceptual | morphological
    fine_category: str            # our working label, e.g. "country -> capital"
    quota: int                    # target number of questions at scale 1.0
    functional: bool = False      # one true object per subject expected (ambiguity if the KB lists several)
    symmetric: bool = False       # (x, y) in R implies (y, x) in R
    equivalent: tuple[str, ...] = ()   # other KB relation labels that assert the same fact
    min_score: float = 0.0        # ConceptNet weight / Wikidata page views
    max_words: int = 3
    top_k: int = 400              # eligible pairs considered, by score (well-known facts first)
    strip_determiners: bool = False
    note: str = ""
    # unimorph
    tag: str = ""                 # inflection tag, or derivation "POS:POS suffix"


RELATIONS: list[RelationSpec] = [
    # ---------------- encyclopedic / factual (Wikidata) -------------------------------
    RelationSpec("wd:P36 capital", "wikidata", "P36 capital", "encyclopedic", "country/region -> capital", 30,
                 functional=True, equivalent=("P1376 capital of",), min_score=1e6, top_k=600,
                 note="only pairs whose reverse is also listed under P1376 (reciprocity filter)"),
    RelationSpec("wd:P1376 capital of", "wikidata", "P1376 capital of", "encyclopedic", "capital -> country/region", 25,
                 functional=True, equivalent=("P36 capital", "P17 country", "P131 located in the administrative territorial entity"),
                 min_score=1e6, top_k=600, note="reciprocity filter as for P36"),
    RelationSpec("wd:P38 currency", "wikidata", "P38 currency", "encyclopedic", "country -> currency", 20,
                 functional=True, min_score=1e6, top_k=300),
    RelationSpec("wd:P37 official language", "wikidata", "P37 official language", "encyclopedic", "country -> official language", 20,
                 functional=True, min_score=1e6, top_k=300,
                 note="Wikidata lists several official languages for many states and the KB keeps one; flagged unverified_fact"),
    RelationSpec("wd:P27 country of citizenship", "wikidata", "P27 country of citizenship", "encyclopedic", "person -> country of citizenship", 15,
                 functional=True, min_score=5e6, top_k=300),
    RelationSpec("wd:P50 author", "wikidata", "P50 author", "encyclopedic", "work -> author", 15,
                 functional=True, min_score=2e6, top_k=400),
    RelationSpec("wd:P61 discoverer or inventor", "wikidata", "P61 discoverer or inventor", "encyclopedic", "discovery/invention -> discoverer", 10,
                 functional=True, min_score=1e6, top_k=300),
    RelationSpec("wd:P112 founded by", "wikidata", "P112 founded by", "encyclopedic", "organisation -> founder", 10,
                 functional=True, min_score=2e6, top_k=400),
    RelationSpec("wd:P1366 replaced by", "wikidata", "P1366 replaced by", "encyclopedic", "predecessor state -> successor", 5,
                 functional=True, min_score=2e6, top_k=200),
    # ---------------- lexical-semantic (ConceptNet, Wikidata) -------------------------------
    RelationSpec("cn:Antonym", "conceptnet", "Antonym", "lexical_semantic", "antonymy", 30,
                 symmetric=True, equivalent=("P461 opposite of",), min_score=1.0, max_words=1, top_k=200),
    RelationSpec("wd:P461 opposite of", "wikidata", "P461 opposite of", "lexical_semantic", "opposite of", 15,
                 symmetric=True, equivalent=("Antonym",), min_score=1e5, max_words=2, top_k=300),
    RelationSpec("cn:Synonym", "conceptnet", "Synonym", "lexical_semantic", "synonymy", 30,
                 symmetric=True, min_score=2.0, max_words=1, top_k=800,
                 note="ConceptNet synonyms are thesaurus-like and sometimes remote; weights are all near the 2.0 threshold"),
    RelationSpec("cn:IsA", "conceptnet", "IsA", "lexical_semantic", "hyponym -> hypernym", 35,
                 equivalent=("P279 subclass of", "P31 instance of"), min_score=2.5, max_words=2, top_k=800, strip_determiners=True),
    RelationSpec("cn:PartOf", "conceptnet", "PartOf", "lexical_semantic", "part -> whole", 25,
                 equivalent=("P361 part of", "AtLocation"), min_score=2.0, max_words=2, top_k=800, strip_determiners=True),
    RelationSpec("cn:HasA", "conceptnet", "HasA", "lexical_semantic", "whole -> part/possession", 15,
                 equivalent=("P527 has part",), min_score=2.5, max_words=2, top_k=400, strip_determiners=True),
    # ---------------- functional, causal, other conceptual (ConceptNet) -------------------------------
    RelationSpec("cn:UsedFor", "conceptnet", "UsedFor", "conceptual", "object -> purpose", 25,
                 min_score=3.0, max_words=2, top_k=600, strip_determiners=True),
    RelationSpec("cn:CapableOf", "conceptnet", "CapableOf", "conceptual", "agent -> capability", 15,
                 min_score=3.0, max_words=2, top_k=400, strip_determiners=True),
    RelationSpec("cn:AtLocation", "conceptnet", "AtLocation", "conceptual", "object -> typical location", 20,
                 equivalent=("PartOf",), min_score=3.0, max_words=2, top_k=600, strip_determiners=True),
    RelationSpec("cn:Causes", "conceptnet", "Causes", "conceptual", "cause -> effect", 15,
                 min_score=2.5, max_words=2, top_k=400, strip_determiners=True),
    RelationSpec("cn:HasPrerequisite", "conceptnet", "HasPrerequisite", "conceptual", "action -> prerequisite", 10,
                 min_score=3.0, max_words=3, top_k=400, strip_determiners=True),
    RelationSpec("cn:HasProperty", "conceptnet", "HasProperty", "conceptual", "thing -> property", 10,
                 min_score=2.5, max_words=2, top_k=300, strip_determiners=True),
    RelationSpec("cn:MadeOf", "conceptnet", "MadeOf", "conceptual", "object -> material", 5,
                 min_score=2.0, max_words=2, top_k=100, strip_determiners=True),
    # ---------------- grammatical / morphological (UniMorph) -------------------------------
    RelationSpec("um:N;PL", "unimorph", "N;PL", "morphological", "noun singular -> plural", 20, functional=True, max_words=1, tag="N;PL"),
    RelationSpec("um:V;PST", "unimorph", "V;PST", "morphological", "verb base -> past tense", 20, functional=True, max_words=1, tag="V;PST"),
    RelationSpec("um:V;V.PTCP;PRS", "unimorph", "V;V.PTCP;PRS", "morphological", "verb base -> present participle", 10, functional=True, max_words=1, tag="V;V.PTCP;PRS"),
    RelationSpec("um:V;PRS;3;SG", "unimorph", "V;PRS;3;SG", "morphological", "verb base -> 3rd person singular", 10, functional=True, max_words=1, tag="V;PRS;3;SG"),
    RelationSpec("um:ADJ;CMPR", "unimorph", "ADJ;CMPR", "morphological", "adjective -> comparative", 10, functional=True, max_words=1, tag="ADJ;CMPR"),
    RelationSpec("um:ADJ;SPRL", "unimorph", "ADJ;SPRL", "morphological", "adjective -> superlative", 5, functional=True, max_words=1, tag="ADJ;SPRL"),
    RelationSpec("um:ADJ:ADV -ly", "unimorph", "ADJ:ADV -ly", "morphological", "adjective -> adverb (-ly)", 10, functional=True, max_words=1, tag="ADJ:ADV -ly"),
    RelationSpec("um:ADJ:N -ness", "unimorph", "ADJ:N -ness", "morphological", "adjective -> noun (-ness)", 5, functional=True, max_words=1, tag="ADJ:N -ness"),
    RelationSpec("um:V:N -er", "unimorph", "V:N -er", "morphological", "verb -> agent noun (-er)", 5, functional=True, max_words=1, tag="V:N -er"),
    RelationSpec("um:ADJ:ADJ un-", "unimorph", "ADJ:ADJ un-", "morphological", "adjective -> negated adjective (un-)", 5, functional=True, max_words=1, tag="ADJ:ADJ un-"),
]
CATEGORY_TARGETS = {"encyclopedic": 150, "lexical_semantic": 150, "conceptual": 100, "morphological": 100}


# --------------------------------------------------------------------------- #
# Sources                                                                       #
# --------------------------------------------------------------------------- #

def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip()).lower()


def clean_term(raw: str, strip_det: bool) -> str | None:
    t = re.sub(r"\s+", " ", raw.strip())
    if strip_det:
        t = DETERMINER.sub("", t)
    if not t or BAD_TERM.search(t) or not t.isascii():
        return None
    return t


class KB:
    """Everything the generator looks up: pairs by relation (scored), and a
    pair -> relations index over the WHOLE AnalogyKB (all four files, lenient
    normalisation) used to reject distractors that are attested answers."""

    def __init__(self):
        self.by_rel: dict[str, list[tuple[str, str, float]]] = {}
        self.index: dict[tuple[str, str], set[str]] = collections.defaultdict(set)
        self.neighbours: dict[str, dict[str, set[str]]] = collections.defaultdict(lambda: collections.defaultdict(set))
        self.word_freq: collections.Counter = collections.Counter()

    def add_index(self, a: str, b: str, rel: str) -> None:
        na, nb = norm(DETERMINER.sub("", a.strip())), norm(DETERMINER.sub("", b.strip()))
        self.index[(na, nb)].add(rel)
        self.neighbours[na][rel].add(nb)

    def attested(self, c: str, x: str, rels: set[str], symmetric: bool) -> bool:
        nc, nx = norm(c), norm(x)
        if self.index.get((nc, nx), set()) & rels:
            return True
        if symmetric and self.index.get((nx, nc), set()) & rels:
            return True
        return False


def load_kb() -> KB:
    kb = KB()
    with (KB_DIR / "Same_Relation_ConceptNet.json").open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            rel = r["relation"]
            pairs = []
            for (a, b), w in r["tuple"]:
                pairs.append((a, b, float(w)))
                kb.add_index(a, b, rel)
                for t in (a, b):
                    t2 = DETERMINER.sub("", t.strip().lower())
                    if " " not in t2:
                        kb.word_freq[t2] += 1
            kb.by_rel[rel] = pairs
    with (KB_DIR / "Same_Relation_Wikidata.json").open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            rel = " ".join(r["relation"])
            pairs = [(a, b, float(v)) for a, b, v in r["tuple"]]
            for a, b, _ in pairs:
                kb.add_index(a, b, rel)
            kb.by_rel[rel] = pairs
    # the analogous-relation files only widen the "attested" index
    # records are [[x, y, z], score] (triples: x and z share relation to y) or [[a, b], score]
    with (KB_DIR / "Analogous_Relation_ConceptNet.json").open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            for (x, y, z), _ in r["tuple"]:
                kb.add_index(x, y, "analogous:" + r["relation"]); kb.add_index(z, y, "analogous:" + r["relation"])
    with (KB_DIR / "Analogous_Relation_Wikidata.json").open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if "relation1" in r:
                for (a, b), _ in r["tuple_r1"]:
                    kb.add_index(a, b, " ".join(r["relation1"]))
                for (a, b), _ in r["tuple_r2"]:
                    kb.add_index(a, b, " ".join(r["relation2"]))
            else:
                for (x, y, z), _ in r["tuple"]:
                    kb.add_index(x, y, "analogous:" + str(r["relation"])); kb.add_index(z, y, "analogous:" + str(r["relation"]))
    return kb


@dataclass
class Lemma:
    lemma: str
    pos: str
    forms: dict[str, str]           # tag -> form (inflection)
    derived: dict[str, str]         # "POS:POS affix" -> derived word


def load_unimorph(common: set[str]) -> dict[str, Lemma]:
    """Lemmas whose base form is a common word (ConceptNet frequency proxy) and
    whose forms are single ASCII words; a lemma is kept once per POS."""
    lemmas: dict[str, Lemma] = {}
    with (UNIMORPH_DIR / "eng").open(encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 3:
                continue
            lemma, form, tag = parts
            pos = tag.split(";")[0]
            if lemma not in common or " " in lemma or " " in form or not form.isascii() or not lemma.isalpha():
                continue
            key = f"{lemma}|{pos}"
            L = lemmas.setdefault(key, Lemma(lemma, pos, {}, {}))
            if tag in L.forms and L.forms[tag] != form:
                L.forms[tag + "#alt"] = form          # variant spelling (e.g. two past forms); keeps first as primary
            else:
                L.forms.setdefault(tag, form)
    with (UNIMORPH_DIR / "eng.derivations.tsv").open(encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 4:
                continue
            base, derived, poses, affix = parts
            if base not in common or derived not in common or not base.isalpha() or not derived.isalpha():
                continue
            pos = poses.split(":")[0]
            key = f"{base}|{pos}"
            L = lemmas.setdefault(key, Lemma(base, pos, {}, {}))
            L.derived.setdefault(f"{poses} {affix}", derived)
    return lemmas


# --------------------------------------------------------------------------- #
# Eligible pairs per relation                                                   #
# --------------------------------------------------------------------------- #

def eligible_pairs(spec: RelationSpec, kb: KB, lemmas: dict[str, Lemma]) -> tuple[list[tuple[str, str, float]], dict]:
    """Pairs that pass the spec's filters, best-scored first, with filter counts."""
    stats = collections.Counter()
    out = []
    if spec.source == "unimorph":
        for L in lemmas.values():
            form = L.forms.get(spec.tag) if ";" in spec.tag else L.derived.get(spec.tag)
            if not form:
                continue
            stats["candidates"] += 1
            if form == L.lemma:
                stats["form_equals_lemma"] += 1
                continue
            out.append((L.lemma, form, float(kb.word_freq[L.lemma])))
        out.sort(key=lambda p: -p[2])
        return out, dict(stats)
    pairs = kb.by_rel.get(spec.source_relation, [])
    subj_count = collections.Counter(norm(a) for a, _, _ in pairs)
    recip = None
    if spec.key.startswith("wd:P36") or spec.key.startswith("wd:P1376"):
        other = "P1376 capital of" if spec.key.startswith("wd:P36") else "P36 capital"
        recip = {(norm(b), norm(a)) for a, b, _ in kb.by_rel.get(other, [])}
    for a, b, score in pairs:
        stats["candidates"] += 1
        if score < spec.min_score:
            stats["below_min_score"] += 1
            continue
        ca, cb = clean_term(a, spec.strip_determiners), clean_term(b, spec.strip_determiners)
        if ca is None or cb is None:
            stats["bad_characters"] += 1
            continue
        if len(ca.split()) > spec.max_words or len(cb.split()) > spec.max_words:
            stats["too_many_words"] += 1
            continue
        if norm(ca) == norm(cb) or norm(ca) in norm(cb).split() or norm(cb) in norm(ca).split():
            stats["terms_overlap"] += 1
            continue
        if spec.functional and subj_count[norm(a)] > 1:
            stats["multi_valued_subject"] += 1
            continue
        if recip is not None and (norm(a), norm(b)) not in recip:
            stats["not_reciprocal"] += 1
            continue
        out.append((ca, cb, score))
    out.sort(key=lambda p: -p[2])
    # one pair per subject and per object within the relation (keeps questions unambiguous and varied)
    seen_a, seen_b, dedup = set(), set(), []
    for a, b, s in out:
        if norm(a) in seen_a or norm(b) in seen_b:
            stats["duplicate_subject_or_object"] += 1
            continue
        seen_a.add(norm(a)); seen_b.add(norm(b)); dedup.append((a, b, s))
    return dedup, dict(stats)


# --------------------------------------------------------------------------- #
# Distractors                                                                   #
# --------------------------------------------------------------------------- #

REGULAR = {
    "N;PL": lambda w: w + "es" if re.search(r"(s|x|z|ch|sh)$", w) else (w[:-1] + "ies" if re.search(r"[^aeiou]y$", w) else w + "s"),
    "V;PST": lambda w: w + "d" if w.endswith("e") else (w[:-1] + "ied" if re.search(r"[^aeiou]y$", w) else w + "ed"),
    "V;V.PTCP;PRS": lambda w: (w[:-1] if w.endswith("e") and not w.endswith("ee") else w) + "ing",
    "V;PRS;3;SG": lambda w: w + "es" if re.search(r"(s|x|z|ch|sh|o)$", w) else (w[:-1] + "ies" if re.search(r"[^aeiou]y$", w) else w + "s"),
    "ADJ;CMPR": lambda w: (w + "r" if w.endswith("e") else (w[:-1] + "ier" if re.search(r"[^aeiou]y$", w) else w + "er")),
    "ADJ;SPRL": lambda w: (w + "st" if w.endswith("e") else (w[:-1] + "iest" if re.search(r"[^aeiou]y$", w) else w + "est")),
}


class DistractorBuilder:
    def __init__(self, kb: KB, lemmas: dict[str, Lemma], pools: dict[str, list[tuple[str, str, float]]], rng: random.Random):
        self.kb, self.lemmas, self.pools, self.rng = kb, lemmas, pools, rng
        self.by_source: dict[str, list[str]] = collections.defaultdict(list)
        for spec in RELATIONS:
            self.by_source[spec.source].append(spec.key)

    def rel_labels(self, spec: RelationSpec) -> set[str]:
        return {spec.source_relation, *spec.equivalent}

    def ok(self, spec: RelationSpec, c: str, d: str, x: str, chosen: list[str]) -> bool:
        nx = norm(x)
        if not x or nx in (norm(c), norm(d)) or nx in {norm(o) for o in chosen}:
            return False
        if spec.source != "unimorph" and self.kb.attested(c, x, self.rel_labels(spec), spec.symmetric):
            return False
        if nx in norm(c).split() or norm(c) in nx.split():
            return False
        return True

    def build(self, spec: RelationSpec, a: str, b: str, c: str, d: str, lemma: Lemma | None) -> list[tuple[str, str, list[str]]] | None:
        """Three (option, strategy, flags) or None if three sound distractors cannot be found.
        Strategy order per question is seeded so that the mix varies."""
        chosen: list[tuple[str, str, list[str]]] = []
        texts: list[str] = []

        def take(cands: list[str], strategy: str, flags: list[str] = []) -> bool:
            self.rng.shuffle(cands)
            for x in cands:
                if norm(x) in (norm(a), norm(b)):
                    continue
                if self.ok(spec, c, d, x, texts):
                    chosen.append((x, strategy, list(flags))); texts.append(x)
                    return True
            return False

        if spec.source == "unimorph":
            assert lemma is not None
            sib = [f for t, f in {**lemma.forms, **lemma.derived}.items() if f not in (d, lemma.lemma)]
            take(sib, "morphological", ["sibling_form_same_lemma"])
            # the same tag of another lemma (right inflection, wrong word)
            others = [f for (l, f, _) in self.pools[spec.key] if l != lemma.lemma]
            take(others[:400], "morphological", ["same_form_other_lemma"])
            # irregular lemma: the regular rule misapplied (a constructed non-word; flagged)
            rule = REGULAR.get(spec.tag)
            if len(chosen) < 3 and rule is not None:
                reg = rule(lemma.lemma)
                if reg != d:
                    take([reg], "morphological", ["constructed_form"])
            if len(chosen) < 3:
                take([f for (l, f, _) in self.pools[spec.key][400:1200] if l != lemma.lemma], "morphological", ["same_form_other_lemma"])
            if len(chosen) < 3:
                take(sib, "morphological", ["sibling_form_same_lemma"])
            return chosen if len(chosen) == 3 else None

        strategies = ["same_neighborhood", "relation_confusion", "direction_reversal"]
        self.rng.shuffle(strategies)
        pool = self.pools[spec.key]
        for s in strategies:
            if len(chosen) == 3:
                break
            if s == "same_neighborhood":
                take([y for (_, y, _) in pool[:300]], s)
            elif s == "relation_confusion":
                nb = self.kb.neighbours.get(norm(c), {})
                cands = [y for rel, ys in nb.items() if rel not in self.rel_labels(spec) for y in ys
                         if " " not in y or spec.max_words > 1]
                cands = [y for y in cands if len(y.split()) <= spec.max_words and clean_term(y, True)]
                take(cands, s)
            elif s == "direction_reversal":
                take([x for (x, _, _) in pool[:300]], s)
        if len(chosen) < 3:
            others = [k for k in self.by_source[spec.source] if k != spec.key
                      and next(sp for sp in RELATIONS if sp.key == k).broad_category == spec.broad_category]
            cands = [y for k in others for (_, y, _) in self.pools[k][:100]]
            while len(chosen) < 3 and take(cands, "random_negative"):
                pass
        return chosen if len(chosen) == 3 else None


# --------------------------------------------------------------------------- #
# Questions                                                                     #
# --------------------------------------------------------------------------- #

@dataclass
class Question:
    id: str
    source_dataset: str
    source_relation: str
    relation_key: str
    broad_category: str
    fine_category: str
    source_pair: list[str]
    target_pair: list[str]
    source_record: dict
    target_record: dict
    prompt: str
    options: list[str]
    answer_letter: str
    answer_text: str
    distractors: list[dict]
    flags: list[str]
    overlap: dict
    group: str
    seed: int
    generator_version: str


def render(a: str, b: str, c: str, options: list[str]) -> str:
    lines = [PROMPT_HEAD, f"{a} is to {b} as {c} is to:"]
    lines += [f"{L}. {o}" for L, o in zip(LETTERS, options)]
    lines.append("Answer:")
    return "\n".join(lines)


def qid(spec: RelationSpec, c: str, d: str) -> str:
    h = hashlib.sha1(f"{spec.key}|{norm(c)}|{norm(d)}".encode()).hexdigest()[:10]
    return f"ac/{spec.broad_category}/{h}"


def generate(seed: int = DEFAULT_SEED, scale: float = 1.0, log=print) -> tuple[list[Question], list[dict], dict]:
    rng = random.Random(seed)
    log("loading AnalogyKB ...")
    kb = load_kb()
    common = {w for w, c in kb.word_freq.items() if c >= 3 and w.isalpha()}
    log(f"  {len(kb.index):,} indexed pairs; common-word proxy {len(common):,} words")
    log("loading UniMorph ...")
    lemmas = load_unimorph(common)
    log(f"  {len(lemmas):,} lemma/POS entries with common base forms")

    pools: dict[str, list[tuple[str, str, float]]] = {}
    filter_stats: dict[str, dict] = {}
    for spec in RELATIONS:
        pools[spec.key], filter_stats[spec.key] = eligible_pairs(spec, kb, lemmas)
        filter_stats[spec.key]["eligible"] = len(pools[spec.key])
    lemma_by_word = {}
    for L in lemmas.values():
        lemma_by_word.setdefault(L.lemma, []).append(L)

    builder = DistractorBuilder(kb, lemmas, pools, rng)
    questions: list[Question] = []
    rejected: list[dict] = []
    used_target: set[tuple[str, str]] = set()
    letter_cycle = {cat: [] for cat in CATEGORY_TARGETS}

    def next_letter(cat: str) -> int:
        if not letter_cycle[cat]:
            letter_cycle[cat] = [0, 1, 2, 3]
            rng.shuffle(letter_cycle[cat])
        return letter_cycle[cat].pop()

    for spec in RELATIONS:
        pool = pools[spec.key]
        quota = max(1, round(spec.quota * scale))
        top = pool[:spec.top_k]
        order = list(range(len(top)))
        rng.shuffle(order)
        made = 0
        source_use: collections.Counter = collections.Counter()
        for i in order:
            if made >= quota:
                break
            c, d, score = top[i]
            if (norm(c), norm(d)) in used_target:
                continue
            # source pair: a different, well-known pair of the same relation, sharing no term with the target
            src_cands = [p for p in top[:max(60, len(top) // 3)] if p is not top[i]
                         and not ({norm(p[0]), norm(p[1])} & {norm(c), norm(d)}) and source_use[(p[0], p[1])] < 3]
            if not src_cands:
                rejected.append({"relation_key": spec.key, "target_pair": [c, d], "reason": "no source pair available"})
                continue
            a, b, s_score = rng.choice(src_cands)
            lemma = None
            if spec.source == "unimorph":
                lemma = next(L for L in lemma_by_word[c] if spec.tag in L.forms or spec.tag in L.derived)
            dis = builder.build(spec, a, b, c, d, lemma)
            if dis is None:
                rejected.append({"relation_key": spec.key, "source_pair": [a, b], "target_pair": [c, d],
                                 "reason": "fewer than three sound distractors"})
                continue
            flags = []
            if spec.source == "wikidata":
                flags.append("unverified_fact")
            if spec.source == "conceptnet" and not spec.functional:
                flags.append("open_relation")
            if spec.source == "conceptnet" and spec.strip_determiners:
                flags.append("determiner_stripped_source")
            if spec.source == "unimorph" and any("constructed_form" in f for _, _, f in dis):
                flags.append("constructed_form_distractor")
            if spec.source != "unimorph" and score < 2 * spec.min_score:
                flags.append("low_popularity")
            if len({t[0].isupper() for t in (a, b, c, d)}) > 1:
                flags.append("mixed_capitalisation")
            strategies = collections.Counter(s for _, s, _ in dis)
            if strategies.get("random_negative", 0) >= 2:
                flags.append("mostly_random_distractors")
            gold_pos = next_letter(spec.broad_category)
            dtexts = [x for x, _, _ in dis]
            options = dtexts[:gold_pos] + [d] + dtexts[gold_pos:]
            dmeta = []
            for x, strat, fl in dis:
                dmeta.append({"option": x, "letter": LETTERS[options.index(x)], "strategy": strat, "flags": fl})
            q = Question(
                id=qid(spec, c, d), source_dataset=spec.source, source_relation=spec.source_relation,
                relation_key=spec.key, broad_category=spec.broad_category, fine_category=spec.fine_category,
                source_pair=[a, b], target_pair=[c, d],
                source_record={"terms": [a, b], "score": s_score}, target_record={"terms": [c, d], "score": score},
                prompt=render(a, b, c, options), options=options, answer_letter=LETTERS[gold_pos], answer_text=d,
                distractors=dmeta, flags=flags, overlap={}, group=f"{spec.key}|{norm(c)}|{norm(d)}",
                seed=seed, generator_version=GENERATOR_VERSION,
            )
            questions.append(q)
            used_target.add((norm(c), norm(d)))
            source_use[(a, b)] += 1
            made += 1
        filter_stats[spec.key]["questions"] = made
        filter_stats[spec.key]["quota"] = quota
        log(f"  {spec.key:28} eligible {len(pool):5}  questions {made:3}/{quota}")
    return questions, rejected, {"filters": filter_stats, "common_words": len(common), "lemmas": len(lemmas)}


# --------------------------------------------------------------------------- #
# Overlap audit against the AEH word benchmarks                                 #
# --------------------------------------------------------------------------- #

def eval_pairs() -> tuple[dict[tuple, list[str]], dict[tuple, list[str]], list[str]]:
    """(stem,gold) 4-tuples and component pairs of every word-analogy evaluation
    item we hold (test and selection splits).  Story benchmarks are skipped."""
    from .datasets import BENCHMARKS, load
    quads: dict[tuple, list[str]] = collections.defaultdict(list)
    pairs: dict[tuple, list[str]] = collections.defaultdict(list)
    covered = []
    for name in ("sat", "u2", "u4", "google", "bats", "scan"):
        for split in BENCHMARKS[name]["splits"]:
            try:
                items = load(name, split)
            except Exception as e:          # data not on this machine
                covered.append(f"{name}/{split}: NOT LOADED ({e})")
                continue
            covered.append(f"{name}/{split}: {len(items)} items")
            for it in items:
                a, b = (norm(t) for t in it.stem)
                c, d = (norm(t) for t in it.options[it.answer])
                quads[(a, b, c, d)].append(it.id)
                quads[(c, d, a, b)].append(it.id)
                for p in ((a, b), (c, d)):
                    pairs[p].append(it.id)
                    pairs[(p[1], p[0])].append(it.id + " (reversed)")
    return quads, pairs, covered


def audit(questions: list[Question]) -> dict:
    quads, pairs, covered = eval_pairs()
    exact, component = 0, 0
    for q in questions:
        a, b = (norm(t) for t in q.source_pair)
        c, d = (norm(t) for t in q.target_pair)
        hit_exact = quads.get((a, b, c, d), [])
        hit_src = pairs.get((a, b), [])
        hit_tgt = pairs.get((c, d), [])
        q.overlap = {"exact_analogy_in_eval": hit_exact[:5],
                     "source_pair_in_eval": hit_src[:5], "target_pair_in_eval": hit_tgt[:5]}
        exact += bool(hit_exact)
        component += bool(hit_src or hit_tgt)
        if hit_exact:
            q.flags.append("exact_eval_overlap")
        elif hit_src or hit_tgt:
            q.flags.append("component_pair_in_eval")
    return {"benchmarks_covered": covered, "exact_analogy_matches": exact, "questions_with_component_pair_in_eval": component,
            "note": "ARN, AnaloBench and E-KAR are story/phrase benchmarks with no word pairs to match: not audited (incomplete by construction)."}


# --------------------------------------------------------------------------- #
# Split                                                                         #
# --------------------------------------------------------------------------- #

def split(questions: list[Question], seed: int, valid_share: float = 0.10) -> tuple[list[Question], list[Question], dict]:
    rng = random.Random(seed + 1)
    by_cat: dict[str, list[Question]] = collections.defaultdict(list)
    for q in questions:
        by_cat[q.broad_category].append(q)
    train, valid = [], []
    for cat, qs in sorted(by_cat.items()):
        groups = sorted({q.group for q in qs})
        rng.shuffle(groups)
        n_valid = max(1, round(valid_share * len(groups)))
        vg = set(groups[:n_valid])
        for q in qs:
            (valid if q.group in vg else train).append(q)
    # a pair used as the target of a validation question must not appear in any
    # training question (as target it cannot, by grouping; as source it could)
    valid_targets = {tuple(norm(t) for t in q.target_pair) for q in valid}
    train_targets = {tuple(norm(t) for t in q.target_pair) for q in train}
    dropped = 0
    kept_train = []
    for q in train:
        if tuple(norm(t) for t in q.source_pair) in valid_targets:
            dropped += 1
            continue
        kept_train.append(q)
    kept_valid = []
    for q in valid:
        if tuple(norm(t) for t in q.source_pair) in train_targets:
            dropped += 1
            continue
        kept_valid.append(q)
    return kept_train, kept_valid, {"dropped_for_cross_split_pair_reuse": dropped}


# --------------------------------------------------------------------------- #
# Main                                                                          #
# --------------------------------------------------------------------------- #

def write_jsonl(path: Path, rows) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(asdict(r) if hasattr(r, "__dataclass_fields__") else r, ensure_ascii=False) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--scale", type=float, default=1.0, help="multiply every relation quota (1.0 = the ~500-question prototype)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    questions, rejected, stats = generate(args.seed, args.scale)
    overlap = audit(questions)
    # exact completed-analogy matches with an evaluation item are removed, not kept
    keep = [q for q in questions if "exact_eval_overlap" not in q.flags]
    for q in questions:
        if "exact_eval_overlap" in q.flags:
            rejected.append({"relation_key": q.relation_key, "source_pair": q.source_pair, "target_pair": q.target_pair,
                             "reason": "exact completed analogy appears in an evaluation set", "eval_ids": q.overlap["exact_analogy_in_eval"]})
    train, valid, split_stats = split(keep, args.seed)
    write_jsonl(args.out / "train.jsonl", train)
    write_jsonl(args.out / "valid.jsonl", valid)
    write_jsonl(args.out / "rejected.jsonl", rejected)
    cats = collections.Counter(q.broad_category for q in train + valid)
    summary = {
        "generator_version": GENERATOR_VERSION, "seed": args.seed, "scale": args.scale,
        "sources": SOURCE_REVISIONS, "prompt_head": PROMPT_HEAD,
        "category_targets": CATEGORY_TARGETS, "category_counts": dict(cats),
        "n_train": len(train), "n_valid": len(valid), "n_rejected": len(rejected),
        "answer_letters": {s: dict(collections.Counter(q.answer_letter for q in qs)) for s, qs in (("train", train), ("valid", valid))},
        "overlap_audit": overlap, "split": split_stats, **stats,
        "relations": [asdict(s) for s in RELATIONS],
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"train {len(train)}  valid {len(valid)}  rejected {len(rejected)}  by category {dict(cats)}")
    print(f"written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
