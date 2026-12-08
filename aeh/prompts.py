"""The wording shown to the model: templates, option verbalizers, demonstrations.

    python -m aeh.prompts                 # print every template rendered on one word and one story item
    python -m aeh.prompts --overlap sat   # which demonstration words collide with a benchmark's vocabulary

Why this module exists (see the harness plan, Part 3, "prompts.py"):
the benchmark files hold bare word pairs or bare stories.  The model only ever
sees English text, so something has to decide what that text says.  That
decision is the single biggest lever on a small model's accuracy, and it is a
CONSTANT across the four fine-tuning conditions, so we make it as precise as
we can and then freeze it.

A template produces three things for an item:
  prompt(stem, demos)           the text fed to the encoder
  option_text(option, stem)     the text whose probability is read off the decoder
  null_prompt(demos) /          the same with the question content replaced by a
  null_option_text(option)      placeholder; used by the calibrated scorer to
                                measure what an option "costs" regardless of the
                                question (Holtzman et al. 2021; Zhao et al. 2021)

Demonstrations (solved examples placed before the question) are handled here
too, with the two controls discussed on 2026-11-12: a vocabulary-overlap check
so no demonstration word appears in the benchmark being scored, and per-item
random draws (seeded) so that recency and majority effects average out.
"""

from __future__ import annotations

import argparse
import hashlib
import random
import re
import sys
from dataclasses import dataclass
from typing import Iterable

from .datasets import Item

NULL = "N/A"      # the content-free placeholder used by calibrated scoring


# --------------------------------------------------------------------------- #
# 1. Verbalizing a word pair                                                   #
# --------------------------------------------------------------------------- #

def pair_text(terms: tuple, connective: str = "is to") -> str:
    """('foot', 'sock') -> 'foot is to sock'.  Three-term E-KAR items become
    'a is to b is to c', which is awkward but consistent and rare."""
    return f" {connective} ".join(terms)


# --------------------------------------------------------------------------- #
# 2. Word-analogy templates                                                    #
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class WordTemplate:
    """A template family for word analogies.

    `prompt_fmt` may use {a} {b} (the stem) and {demos}; `option_fmt` may use
    {a} {b} (stem) and {c} {d} (the option, joined for 3-term items); `demo_fmt`
    renders one solved example and uses {a} {b} {c} {d}.
    """
    name: str
    description: str
    prompt_fmt: str
    option_fmt: str
    demo_fmt: str
    demo_sep: str = "\n"

    def _fields(self, stem: tuple, option: tuple | None = None) -> dict:
        f = {"a": stem[0], "b": pair_text(stem[1:]) if len(stem) > 2 else stem[1]}
        if option is not None:
            f["c"] = option[0]
            f["d"] = pair_text(option[1:]) if len(option) > 2 else option[-1]
        return f

    def demo_text(self, demo_stem: tuple, demo_answer: tuple) -> str:
        return self.demo_fmt.format(**self._fields(demo_stem, demo_answer))

    def prompt(self, stem: tuple, demos: Iterable[tuple[tuple, tuple]] = ()) -> str:
        demo_block = self.demo_sep.join(self.demo_text(s, a) for s, a in demos)
        if demo_block:
            demo_block += self.demo_sep
        return self.prompt_fmt.format(demos=demo_block, **self._fields(stem))

    def option_text(self, option: tuple, stem: tuple) -> str:
        return self.option_fmt.format(**self._fields(stem, option))

    # Content-free versions: the stem is replaced by the placeholder in BOTH the
    # prompt and the option text (the option may mention the stem in the
    # 'assertion' family).  Demonstrations are kept, since their contribution
    # to the option's prior is exactly what calibration should remove.
    def null_prompt(self, demos: Iterable[tuple[tuple, tuple]] = ()) -> str:
        return self.prompt((NULL, NULL), demos)

    def null_option_text(self, option: tuple) -> str:
        return self.option_text(option, (NULL, NULL))


WORD_TEMPLATES: dict[str, WordTemplate] = {
    "bare": WordTemplate(
        name="bare",
        description="The sentence frame alone; what the smoke tests used. Baseline to beat: "
                    "every model size preferred the prompt-word reversal 'glove is to hand' under it.",
        prompt_fmt="{demos}Complete the analogy. {a} is to {b} as",
        option_fmt="{c} is to {d}",
        demo_fmt="Complete the analogy. {a} is to {b} as {c} is to {d}.",
    ),
    "explicit": WordTemplate(
        name="explicit",
        description="Names the criterion: the same RELATIONSHIP, not related words.",
        prompt_fmt="{demos}Which pair of words has the same relationship to each other as "
                   "{a} has to {b}? Answer: ",
        option_fmt="{c} is to {d}",
        demo_fmt="Which pair of words has the same relationship to each other as {a} has to {b}? "
                 "Answer: {c} is to {d}.",
    ),
    "assertion": WordTemplate(
        name="assertion",
        description="Each option becomes a full statement of the relational claim, so the thing "
                    "rated for naturalness is the claim itself.",
        prompt_fmt="{demos}Is the following analogy correct? ",
        option_fmt="The relationship between {c} and {d} is the same as the relationship "
                   "between {a} and {b}.",
        demo_fmt="Is the following analogy correct? The relationship between {c} and {d} is the "
                 "same as the relationship between {a} and {b}. Yes.",
    ),
}


# --------------------------------------------------------------------------- #
# 3. Story-analogy templates (ARN, AnaloBench)                                 #
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class StoryTemplate:
    name: str
    description: str
    prompt_fmt: str          # uses {stem} and {demos}
    option_fmt: str = "{text}"
    demo_fmt: str = ""       # uses {stem} {text}; empty means demonstrations unsupported
    demo_sep: str = "\n\n"

    def demo_text(self, demo_stem: str, demo_answer: str) -> str:
        return self.demo_fmt.format(stem=demo_stem, text=demo_answer)

    def prompt(self, stem: str, demos: Iterable[tuple[str, str]] = ()) -> str:
        demo_block = self.demo_sep.join(self.demo_text(s, a) for s, a in demos)
        if demo_block:
            demo_block += self.demo_sep
        return self.prompt_fmt.format(stem=stem, demos=demo_block)

    def option_text(self, option: str, stem: str) -> str:
        return self.option_fmt.format(text=option)

    def null_prompt(self, demos: Iterable[tuple[str, str]] = ()) -> str:
        return self.prompt(NULL, demos)

    def null_option_text(self, option: str) -> str:
        return self.option_text(option, NULL)


STORY_TEMPLATES: dict[str, StoryTemplate] = {
    "bare": StoryTemplate(
        name="bare",
        description="Minimal: the story and a question.",
        prompt_fmt="{demos}Story: {stem}\nWhich of the following is most analogous to the story above? ",
        demo_fmt="Story: {stem}\nWhich of the following is most analogous to the story above? {text}",
    ),
    "explicit": StoryTemplate(
        name="explicit",
        description="Names the criterion: same underlying structure among events, surface details may differ.",
        prompt_fmt="{demos}Here is a story:\n{stem}\n\nChoose the story that has the same underlying "
                   "relationship among its events as the story above, even if the people, places, "
                   "and details are different. Answer: ",
        demo_fmt="Here is a story:\n{stem}\n\nChoose the story that has the same underlying "
                 "relationship among its events as the story above, even if the people, places, "
                 "and details are different. Answer: {text}",
    ),
}


# --------------------------------------------------------------------------- #
# 3b. Non-analogy control templates (PIQA control, COPA diagnostic)            #
# --------------------------------------------------------------------------- #

# One fixed frame per control kind.  These are not part of prompt selection:
# the control measures whether general ability survived fine-tuning, so its
# wording is held constant across every condition and every analogy template.
# Demonstrations are not supported (demo_fmt empty); shots are forced to 0.
CONTROL_TEMPLATES: dict[str, StoryTemplate] = {
    "piqa": StoryTemplate(
        name="piqa", description="PIQA control: a goal; choose the solution that achieves it.",
        prompt_fmt="Goal: {stem}\nWhich of the following is the better way to achieve this goal? ",
    ),
    "copa-cause": StoryTemplate(
        name="copa-cause", description="COPA diagnostic: a premise; choose the more plausible cause.",
        prompt_fmt="{stem}\nWhat was the cause of this? ",
    ),
    "copa-effect": StoryTemplate(
        name="copa-effect", description="COPA diagnostic: a premise; choose the more plausible effect.",
        prompt_fmt="{stem}\nWhat happened as a result? ",
    ),
}


def template_name_for(kind: str, spec: str) -> str:
    """Resolve a template spec to a name for one analogy kind.

    spec is either a single name used for every kind ("bare") or a per-kind
    list ("word=assertion,story=explicit").  A per-kind list with no entry for
    this kind falls back to "bare"; this lets Phase 3 freeze different families
    for word and story analogies when the validation data favour that.
    """
    if "=" not in spec:
        return spec
    table = dict(part.split("=", 1) for part in spec.split(",") if part.strip())
    return table.get(kind, "bare")


def get_template(kind: str, spec: str):
    """Template object for an item kind.  Control kinds ignore the spec."""
    if kind in CONTROL_TEMPLATES:
        return CONTROL_TEMPLATES[kind]
    table = WORD_TEMPLATES if kind == "word" else STORY_TEMPLATES
    name = template_name_for(kind, spec)
    if name not in table:
        raise KeyError(f"no {kind} template {name!r}; have {sorted(table)}")
    return table[name]


# --------------------------------------------------------------------------- #
# 4. Demonstrations                                                            #
# --------------------------------------------------------------------------- #

# Hand-written solved word analogies with clear, varied relations.  Chosen to
# avoid common benchmark vocabulary; the overlap check below verifies that
# against the actual files.  Each entry is (stem, correct completion).
WORD_DEMO_POOL: list[tuple[tuple, tuple]] = [
    (("puppy", "dog"), ("kitten", "cat")),             # young : adult
    (("sculptor", "statue"), ("composer", "symphony")),  # maker : product
    (("thermometer", "temperature"), ("barometer", "pressure")),  # instrument : quantity
    (("oar", "rowboat"), ("pedal", "bicycle")),        # part that propels : vehicle
    (("drought", "rainfall"), ("famine", "food")),     # condition : what is lacking
    (("whisper", "shout"), ("stroll", "sprint")),      # gentle : intense
    (("library", "books"), ("orchard", "trees")),      # place : what it holds
    (("novice", "expert"), ("seedling", "oak")),       # early stage : mature stage
]

# Story demonstrations are long and costly, so they are short and few.  Four
# pairs with disjoint vocabularies, so that the per-item overlap filter leaves
# at least one for nearly every ARN / AnaloBench item.  Each pair shares a
# structure (patient effort rewarded; small neglect, large loss; borrowed
# credit exposed; help refused then regretted) but no surface content.
STORY_DEMO_POOL: list[tuple[str, str]] = [
    ("A farmer planted seeds in spring, tended them all summer, and gathered a full harvest in autumn.",
     "A student studied steadily through the term and passed the final examination with ease."),
    ("The captain ignored a small leak below deck, and by nightfall the ship was sinking.",
     "The baker skipped checking the oven once, and the whole batch of loaves burned to charcoal."),
    ("A painter signed another artist's canvas as his own, and critics praised him until the original surfaced.",
     "A singer lip-synced to a recording at every concert, and fans adored her until the microphone cut out."),
    ("The hiker waved off the guide's warning about the storm and spent a cold night lost on the ridge.",
     "The merchant dismissed the accountant's caution about the loan and watched the shop go bankrupt."),
]

_WORD_RE = re.compile(r"[a-z]+")
# Function words and the lightest verbs: sharing one of these between a
# demonstration and an item is not a lexical cue.  Extended 2026-11-12 after
# "them" and "through" alone excluded the only story demonstration for 77 of
# 120 ARN dev items.
STOPWORDS = {"a", "an", "the", "is", "to", "as", "and", "of", "in", "on", "it", "its", "was", "were",
             "be", "by", "for", "with", "that", "this", "at", "from", "or", "but", "not", "he", "she",
             "they", "his", "her", "their", "had", "has", "have", "all", "one",
             "them", "him", "we", "you", "me", "my", "your", "our", "us", "who", "whom", "what",
             "which", "when", "while", "where", "how", "why", "then", "than", "there", "here",
             "through", "into", "onto", "over", "under", "after", "before", "until", "about",
             "out", "off", "up", "down", "away", "back", "again", "also", "just", "only", "even",
             "still", "very", "so", "if", "no", "nor", "any", "some", "more", "most", "much",
             "many", "such", "own", "same", "other", "each", "every", "both", "few", "would",
             "could", "should", "will", "can", "may", "might", "must", "did", "do", "does", "done",
             "been", "being", "are", "am", "get", "got", "gets", "getting", "go", "went", "gone",
             "goes", "going", "come", "came", "comes", "make", "made", "makes", "take", "took",
             "taken", "give", "gave", "given", "put", "let", "say", "said", "says", "tell", "told",
             "know", "knew", "known", "think", "thought", "see", "saw", "seen", "look", "looked",
             "want", "wanted", "need", "needed", "try", "tried", "keep", "kept", "seem", "seemed",
             "thing", "things", "something", "anything", "everything", "nothing", "someone",
             "everyone", "anyone", "people", "person", "way", "lot", "day", "days", "time", "times",
             "year", "years", "never", "always", "often", "soon", "later", "ago", "once", "now",
             "however", "although", "though", "because", "since", "whether", "yet", "too"}
# Adjectives such as big/little/old/new are deliberately NOT stopwords: in a
# word analogy they are the content.  None of the current pool words is listed.


def content_words(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(text.lower()) if w not in STOPWORDS and len(w) > 2}


def demo_vocabulary(demo: tuple) -> set[str]:
    stem, answer = demo
    parts = list(stem) + list(answer) if isinstance(stem, tuple) else [stem, answer]
    return set().union(*(content_words(p) for p in parts))


def item_vocabulary(item: Item) -> set[str]:
    texts = list(item.stem) if isinstance(item.stem, tuple) else [item.stem]
    for o in item.options:
        texts += list(o) if isinstance(o, tuple) else [o]
    return set().union(*(content_words(t) for t in texts))


def benchmark_vocabulary(items: Iterable[Item]) -> set[str]:
    return set().union(*(item_vocabulary(it) for it in items))


def usable_demos(pool: list[tuple], items: Iterable[Item]) -> tuple[list[tuple], list[tuple[tuple, set]]]:
    """Benchmark-level view, for reporting: demos with no content word anywhere
    in the benchmark, and those that collide somewhere (with the words).  A
    whole benchmark's vocabulary is large (every SAT demo collides somewhere),
    so the scorer uses the per-item filter below instead."""
    vocab = benchmark_vocabulary(items)
    clean, collided = [], []
    for demo in pool:
        hit = demo_vocabulary(demo) & vocab
        (collided if hit else clean).append((demo, hit) if hit else demo)
    return clean, collided


def demos_for_item(pool: list[tuple], item: Item) -> list[tuple]:
    """The pool minus any demonstration sharing a content word with THIS item's
    stem or options.  This is the overlap control that matters: it guarantees
    no option can be favoured for echoing a demonstration word."""
    vocab = item_vocabulary(item)
    return [d for d in pool if not demo_vocabulary(d) & vocab]


def draw_demos(pool: list[tuple], k: int, item_id: str, seed: int, draw: int = 0) -> list[tuple]:
    """k demonstrations for one item, chosen and ordered by a generator seeded
    from (seed, item_id, draw).  Different items get different demonstrations
    and orders; repeating a run reproduces them exactly; `draw` indexes
    independent re-draws when several are averaged."""
    if k == 0 or not pool:
        return []
    if k > len(pool):
        raise ValueError(f"asked for {k} demonstrations but only {len(pool)} are usable for this item")
    digest = hashlib.sha256(f"{seed}|{item_id}|{draw}".encode()).hexdigest()
    rng = random.Random(int(digest[:16], 16))
    return rng.sample(pool, k)


# --------------------------------------------------------------------------- #
# 5. Command line                                                              #
# --------------------------------------------------------------------------- #

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--overlap", metavar="BENCHMARK",
                        help="report demonstration words that occur in this benchmark")
    args = parser.parse_args()

    if args.overlap:
        from .datasets import load
        items = load(args.overlap)
        pool = WORD_DEMO_POOL if items[0].kind == "word" else STORY_DEMO_POOL
        clean, collided = usable_demos(pool, items)
        print(f"{args.overlap}: {len(clean)} of {len(pool)} demonstrations have no content-word overlap")
        for demo, hit in collided:
            print(f"  collides on {sorted(hit)}: {demo}")
        return 0

    stem, options = ("hand", "glove"), [("foot", "sock"), ("foot", "hat"), ("glove", "hand")]
    demos = WORD_DEMO_POOL[:1]
    for t in WORD_TEMPLATES.values():
        print(f"===== word/{t.name}: {t.description}")
        print("prompt      :", repr(t.prompt(stem)))
        print("option      :", repr(t.option_text(options[0], stem)))
        print("1-shot      :", repr(t.prompt(stem, demos)))
        print("null prompt :", repr(t.null_prompt()))
        print("null option :", repr(t.null_option_text(options[0])))
    story = "All that glitters is not gold."
    for t in STORY_TEMPLATES.values():
        print(f"===== story/{t.name}: {t.description}")
        print("prompt      :", repr(t.prompt(story)))
        print("1-shot      :", repr(t.prompt(story, STORY_DEMO_POOL[:1]))[:300], "...")
        print("null prompt :", repr(t.null_prompt()))
    print("\ndraw_demos example:", draw_demos(WORD_DEMO_POOL, 2, "sat/test/0", seed=0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
