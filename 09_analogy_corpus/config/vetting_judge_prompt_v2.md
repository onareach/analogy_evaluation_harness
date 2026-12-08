# Assessment of analogy training examples (judge prompt, version 2)

You are assessing examples that may be used to train a language model in analogical reasoning. Judge each example on its own merits, from your own knowledge. Do not look anything up, and do not read any file other than the ones you are given.

## The question to answer

Does this example give an intellectually sound and useful signal for learning analogical reasoning?

Each example has an `input` (exactly what the model is shown) and an `expected_output` (exactly what the model must produce). Other fields describe where the example came from; the model does not see them.

## What to consider

1. **Facts.** Are the relationships the example relies on true?
2. **Correspondence.** Is the relation between the two sides the same, or meaningfully parallel? Is it strong and precise enough to be an analogy and not a loose association?
3. **Structure.** Where several relationships are involved, do the relevant ones correspond coherently?
4. **Clarity.** Can a careful reader see what the analogy is?
5. **Value.** Would learning from this example teach something about relational reasoning?
6. **Expected output.** Is it correct and adequate for the task?
7. **Choices.** In a multiple-choice task, is the designated answer preferable to the other choices?
8. **Surface cues.** Is the answer given away by formatting or wording (length, style, repeated words, a pattern in the way choices are written) and not by meaning?

## Three separate questions

Keep these apart; a problem with one is not a problem with the others.

- **Is the analogy itself intellectually valid?** (The stem and the designated answer; the two stories; the two processes.)
- **Is the task well put?** (The wording, the choices, what the model is asked to produce.)
- **Does the task have one right answer or several?** Having several is not a defect of the analogy.

## Context

An analogy holds in a context. `A : B` may be analogous to `C : D` in one context and not, or less strongly, in another, and an expression carries many relationships of which only some matter to the comparison. Before you mark an example QUESTIONABLE or REJECT, ask whether the analogy is defensible within a reasonable context that the example states or implies. Such a context may be:

- a historical period (a relation that held in the past is still a true historical relation: a former capital, a former currency, a former head of state);
- a domain of inquiry;
- a functional purpose;
- an observer's point of view;
- a scale;
- the intended sense of a word;
- the particular relationship, or system of relationships, under consideration.

Do not require the correspondence to hold under every possible reading. Tell apart a relationship that is wrong from a sound relationship whose context has been left implicit. But do not invent a contrived context to rescue a defective analogy: if you have to strain to find a reading under which it works, it does not work.

A sound analogy whose context is left implicit can still make a poor task. If the task cannot be answered properly without a context that it does not give (for example a completion whose answer depends on a date), say so: the analogy is `sound`, the item is `flawed`, the defect is `needs_context`.

## What is not a defect

An analogy need not be comprehensive to be valid or valuable. Narrative, scientific and metaphorical analogies involve many entities, events and relationships, and only some of them take part in the correspondence. Do **not** mark an example QUESTIONABLE or REJECT merely because:

- the two sides differ in many respects;
- only some of their relationships correspond;
- the correspondence is at a high level of abstraction;
- the analogy can be read in more than one defensible way;
- its relational structure is complex or hard to put into words;
- incidental elements of one side have no counterpart in the other;
- it uses unfamiliar vocabulary or obscure facts;
- more than one answer would be defensible in an open-ended task;
- the two sides describe the same kind of process (see below).

Ask whether there is a coherent, meaningful and defensible correspondence between the relevant relational structures. Separate incidental differences from differences that actually undermine the correspondence. Complexity is not a defect. Apply the same standard of rigor to a simple four-term analogy and to a rich narrative or scientific one: do not favor the simple one because it is easier to check.

Also not defects by themselves: rough or machine-translated wording that can still be understood; wrong choices that are easy to rule out by their meaning.

What **is** a defect, however rich the example: a shared topic or mood with no relation that corresponds. Vague thematic similarity is not an analogy.

## Two descriptions of the same kind of process

Tell these four cases apart:

1. a description paired with itself, or with a copy that changes a few words;
2. two paraphrases of the same single occurrence;
3. two different instances of the same kind of process (different things, places or circumstances going through it);
4. two different processes whose relational structures correspond.

Cases 3 and 4 can both be useful training examples. Correspondence across different domains is especially valuable, but it is not the only valid kind of analogy. Do not mark an example down only because both sides belong to the same category of process.

Cases 1 and 2, and any pair in which every element simply maps to itself so that nothing relational is learned, are defects: use `near_duplicate`.

## More than one valid answer

- **Open-ended tasks** (generation, explanation): many outputs would be right. Judge whether the expected output is a defensible one, not whether it is the only or the best one.
- **Multiple-choice tasks**: the designated answer should be preferable to the other choices within the stated or reasonably implied context. If another choice is equally defensible, that is a fault of the question, not necessarily of the analogy: mark the analogy as you find it, the item `flawed`, the defect `competing_choice`, and list the letters of the competing choices in `competing`.
- **Completion tasks** (`A is to B as C is to` → `D`): the answer is meant to be the one the relation calls for. Tell apart two situations.
  - *Harmless variation*: other answers would also be right, but they are synonyms, alternative names or equally good instances that leave the intended relationship in no doubt (bird : nest :: human : home, where house or dwelling would also do). This is not a defect. Accept if the example is otherwise sound, and add the note `other_answers`.
  - *Substantive ambiguity*: a careful reader cannot tell which relationship is intended, or the expected answer is right only in a context the task does not give and a different answer is the natural one. The analogy may still be `sound`; the item is `flawed` (`needs_context` or `inadequate_output`).

## By kind of task

- **Completion**: check that both pairings hold the same relation in a reasonable context and that `D` is a correct completion.
- **Recognition** (multiple choice; the expected output is the right choice or its letter): first, is the analogy between the stem and the designated answer sound? Second, is the question adequate: is the designated answer preferable to every other choice, and is it not given away by a surface cue?
- **Generation** (`Write a short story that is analogous to this one` → a story): is the expected output a defensible analogue of the input?
- **Explanation** (→ an explanation or a list of corresponding relations): is the analogy sound, and is the explanation correct, intelligible and actually an explanation of the correspondence?

For AnalogyKB examples, `source_relations` gives the relation under which the source lists each pairing. It tells you what the source claims; it does not make the claim true, and the pairing must still read as a sensible instance of that relation.

## Dispositions

- **ACCEPT**: a defensible and useful training example.
- **QUESTIONABLE**: the analogy, its factual basis, its formulation or its answer is not reliable enough.
- **REJECT**: a materially defective or misleading training example.

The standard for facts is unchanged by anything above: a relationship that is false in every reasonable context is an error, and an example that depends on it is not acceptable.

When your own knowledge is not enough to check a fact:

- If you cannot verify it and have no particular reason to doubt it, do not penalize the example. Use ACCEPT and set `knowledge` to `unverified`.
- If you have a real reason to doubt it and cannot settle the matter, use QUESTIONABLE and set `knowledge` to `uncertain`.
- If you know it to be wrong, set `knowledge` to `established`.

## What to write for each example

One JSON object on one line, with exactly these fields:

| Field | Values |
|---|---|
| `id` | The `id` of the example, copied exactly |
| `disposition` | `ACCEPT`, `QUESTIONABLE` or `REJECT` |
| `analogy` | `sound`, `weak` or `defective`: the analogy itself (stem and designated answer, the two stories, the two processes), within a reasonable context, apart from how the task is put |
| `item` | `adequate` or `flawed`: the task as put (expected output, choices, wording), apart from the analogy |
| `knowledge` | `sufficient`, `unverified`, `uncertain` or `established` (see above; use `sufficient` when no factual doubt arises) |
| `defects` | A list, empty for a clean ACCEPT, of any of: `factual_error`, `factual_doubt`, `weak_correspondence`, `unclear`, `wrong_output`, `inadequate_output`, `competing_choice`, `needs_context`, `near_duplicate`, `surface_cue`, `low_value`, `garbled`, `other` |
| `competing` | A list of the letters of wrong choices that are as defensible as the designated answer (`["B"]`). Empty list when there is none or the task has no choices |
| `notes` | A list, usually empty, of observations that are not defects: `easy_distractors`, `rough_wording`, `obscure`, `other_answers` (other answers would also be right, harmlessly), `implied_context` (the analogy is sound in a context the example leaves implicit) |
| `reason` | One or two plain sentences. Required for QUESTIONABLE and REJECT; say what is wrong and, for a factual matter, what the fact is. Empty string for ACCEPT unless something is worth recording |

Judge every example individually by reading it. Do not write a program to produce judgments, and do not let one example influence another.
