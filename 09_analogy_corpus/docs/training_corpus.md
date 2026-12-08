# The analogy training corpus (version 1)

> **Note added for the public release.** This document describes the *base stage* of the corpus, the files named v1. It was written on 2026-12-04, before version 2 existed. No reported run trained on version 1: conditions D and E1 trained on version 2, which is built from this stage (`training_corpus_v2.md`). The sources, task forms, exclusions and partitioning described here apply to version 2 unchanged. The edits made to this document for the release are listed in `PROVENANCE.md` at the top of the repository.

This is the corpus that AEH conditions D and E train on. It is built by one program from the retained source files, and both conditions use the same two files.

- Built on 2026-12-04 by `scripts/build_training_corpus.py` from `config/training_corpus_v1.toml`.
- 9,199 examples: 8,281 for training and 918 for validation.
- Four sources: StoryAnalogy, AnalogyKB, E-KAR (training file) and ProPara-Logy.
- No AEH code is used. The sources are read from their published files as they stand.

## 1. How to build it

```bash
python scripts/build_training_corpus.py config/training_corpus_v1.toml
```

It takes about a minute. It needs the retained source files in `data/raw/`, the AEH evaluation-item manifest, and the FLAN-T5 tokenizer file (read with the `tokenizers` package). The program first checks every source file against the checksum recorded in `docs/retained_source_files.sha256`, and stops if one differs.

The same configuration and the same files always give the same files, byte for byte. This was checked by building twice with different Python hash seeds.

Every choice of policy is a value in the configuration file. To change the corpus, copy the file to a new version; do not edit version 1.

## 2. What is written

The release folder is `data/exports/training_corpus/v1/`. Git ignores it, because it holds source text whose redistribution rights are not established. Four small files that hold no source text are copied into `docs/training_corpus/v1/` and are in Git: `manifest.json`, `exclusion_report.json`, `length_report.json` and `overlap_findings.json`.

| File | What it holds |
|---|---|
| `train.jsonl` | 8,281 examples. SHA-256 `683cbfabf82de996ffec7a6e57f8d0d0b8e74c96b0bf17a8982196c0bec7f6ee` |
| `validation.jsonl` | 918 examples. SHA-256 `016be4d3c76b5239de9106bfbd39ef44bad8a313b5e42f24f85d94c264b784d5` |
| `manifest.json` | Checksums of every input and output, the counts, and the overlap findings |
| `exclusion_report.json` | How many records were left out, by source and reason |
| `excluded_records.tsv` | The records left out one by one, where a reason applies to single records |
| `partition_manifest.tsv` | One line per example: its group, its partition, its source items |
| `length_report.json` | Token lengths by source and task |
| `overlap_findings.json` | What the two partitions share |
| `representative_examples.jsonl` | 30 examples: for each source, form and task, two chosen by the seed and the longest |

Each example records:

- `input` and `output`: exactly what the model is given and what it must produce.
- `source`, `analogy_form`, `task`.
- `answer_kind`: `unique` when the output is the one right answer, `reference` when it is one acceptable text among many (a story, an explanation).
- `answer_origin` and `distractor_origin`: whether the answer and the wrong choices come from the source or were put together by the builder.
- `choices` and `answer_no` for recognition tasks.
- `source_items`: where every part came from. For AnalogyKB: the file and its checksum, the record number, the list field, the position in the list, the relation, the number given in the source and what that number means. Both contributing items of an analogy are listed, and so is the item behind each wrong choice.
- `source_group` and `partition_group`: the group that decided the partition.
- `transformations`: what the builder did to the source text.
- `input_tokens` and `output_tokens`.

## 3. Counts

### What the numbers count

These four numbers are different things, and the first three are given for each source below.

- **Source records**: lines or entries of the original files.
- **Distinct analogies**: one base-and-answer pairing, one question, one pair of stories, or one pair of processes.
- **Tasks**: training examples written from them. One analogy can give more than one task.
- **Partition groups**: sets of analogies that share material and are kept together.

| Source | Source records used | Distinct analogies | Tasks | Train | Validation | Groups (in validation) |
|---|---|---|---|---|---|---|
| StoryAnalogy | 4,484 story pairs | 4,484 | 4,484 | 4,036 | 448 | 3,896 (383) |
| AnalogyKB | 5,634 list entries of 193 records | 2,817 | 2,817 | 2,535 | 282 | 134 (18) |
| E-KAR | 722 questions | 722 | 1,214 | 1,094 | 120 | 703 (67) |
| ProPara-Logy | 684 records | 684 | 684 | 616 | 68 | 105 (16) |
| **All** | | **8,707** | **9,199** | **8,281** | **918** | |

E-KAR is the only source where one analogy gives two tasks: 492 of its 722 questions give both a recognition task and an explanation task. They are 722 analogies, not 1,214.

The targets were 4,500, 3,000, 1,300 and 700. The corpus is a little under each one, because examples were not made up to reach a number.

### By form and task

| Source | Form | Task | Train | Validation |
|---|---|---|---|---|
| AnalogyKB | proportional | completion | 342 | 30 |
| AnalogyKB | proportional | recognition | 2,193 | 252 |
| E-KAR | proportional (two terms) | recognition | 358 | 43 |
| E-KAR | proportional (two terms) | explanation | 260 | 26 |
| E-KAR | multi-term (three terms) | recognition | 291 | 30 |
| E-KAR | multi-term (three terms) | explanation | 185 | 21 |
| StoryAnalogy | narrative | recognition | 2,079 | 215 |
| StoryAnalogy | narrative | generation | 1,957 | 233 |
| ProPara-Logy | scientific process | recognition | 321 | 36 |
| ProPara-Logy | scientific process | explanation | 295 | 32 |

By form: proportional 3,504, multi-term 527, narrative 4,484, scientific process 684. By task: recognition 5,818, generation 2,190, explanation 819, completion 372. By answer kind: unique 6,190, reference 3,009.

## 4. The tasks

The templates are plain and the same for every example of a task.

| Task | Input | Output | Answer |
|---|---|---|---|
| Completion (AnalogyKB) | `Complete the analogy: A is to B as C is to` | `D` | Unique. Used only for relations where one thing has one partner (a country's capital, a person's father), and only when the source lists one partner for C. |
| Recognition (AnalogyKB, E-KAR) | `Which choice completes the analogy?` then the base pairing, then lettered choices | The right choice written out | Unique |
| Explanation (E-KAR) | `Explain the analogy: … is like … .` | The source's explanation | Reference |
| Generation (StoryAnalogy) | `Write a short story that is analogous to this one.` then the story | The paired story | Reference |
| Recognition (StoryAnalogy) | The story, `Which of these stories is most analogous to it?`, four lettered stories | The right story written out | Unique |
| Recognition (ProPara-Logy) | A process, `Which of these processes is most analogous to it?`, three lettered processes | The letter | Unique |
| Explanation (ProPara-Logy) | Two processes, `Which relations of process 1 correspond to which relations of process 2?` | The source's relation mapping | Reference |

Rules that hold for every example (the tests check them on the released files):

- The input holds the question only. No explanation and no source field that names the answer is in it.
- The order of choices is shuffled with a seed. The right answer is spread evenly over the positions.
- The output names the answer without doubt: the choice written out in full, or its letter where the choices are long paragraphs.
- Wrong choices come only from material of the example's own partition.

For the reference tasks (story generation and both explanation tasks) only validation loss is meaningful. Exact match is reported only for tasks with a unique answer. The trainer keeps the two apart.

### Where answers and wrong choices come from

| Source | Answer | Wrong choices |
|---|---|---|
| E-KAR | The source's designated answer | The source's own wrong choices |
| AnalogyKB | **Built by us**: two entries that the source lists under one relation (or under two relations the source calls analogous) are joined into one analogy | **Built by us**, three kinds: the first term of one entry with the second term of another; an entry turned round; an entry of another relation about the same subject |
| StoryAnalogy | The source's story pair, kept only if the source's raters gave it a relation similarity of 2.0 or more | **Built by us**: second stories of other pairs of the same domain |
| ProPara-Logy | The source's analogous paragraph | **Built by us**: analogous paragraphs of other records |

Limits of what we built:

- **AnalogyKB analogies are not each checked by a person.** The source says only that two entries hold the same relation. Whether "A is to B as C is to D" then reads as a good analogy is our assumption. In a seeded sample of 60 examples (120 entries), read by the AI assistant that built the corpus and not by a person, one entry was plainly wrong and about nine more were loose, dated or odd. That is roughly one entry in twelve, and about one analogy in eight holds such an entry. This is one reader's judgment, not a measured error rate.
- **Some AnalogyKB wrong choices can be rejected without understanding the relation.** A wrong choice from another relation often differs in kind from the answer (a disease among film titles). The other two kinds do not have this weakness. No wrong choice differs from the answer in form: all are "X is to Y".
- **A wrong choice built by us may happen to be acceptable.** Another story or process may also be analogous to the base. The builder does not check this. For ProPara-Logy the source's own distractor paragraphs were not used, because they were written to a different pattern from the analogous paragraphs and could be told apart by their form.
- **Page-view counts are used only as a floor on familiarity** (one million views). They say nothing about whether an entry is correct, and they were not used to rank entries.
- **E-KAR explanations are machine-translated** by the source and some read badly. They are used as they are.

### Things to know when reading results

- The words "is to … as … is to" are the ordinary English form of a proportional analogy. The frozen AEH evaluation prompt for word analogies uses the same words. So D and E gain familiarity with that form as well as with analogy. D and E gain it equally; conditions without analogy training do not.
- The ProPara-Logy gold set was published by its authors as a test set. We use it for training, with the silver set: 300 of the 684 records are from the gold set and 384 from the silver set, and each example records which. Results on ProPara-Logy from this project would therefore mean nothing, and none are reported.
- An E-KAR explanation task states the answer of the recognition task written from the same question. Both are always in the same partition.

## 5. What was left out

Counts are in `exclusion_report.json`; single records are in `excluded_records.tsv`.

**StoryAnalogy** (24,388 pairs read)

| Reason | Pairs |
|---|---|
| Domain `wordanalogy`: made from SAT, U2, U4 and SCAN questions | 7,503 |
| Shares a story with the authors' 360 multiple-choice questions (the source of an AEH benchmark) | 834 |
| Relation similarity under 2.0, or entity similarity 2.0 or more | 9,670 |
| Matches an evaluation question | 41 |
| Over the cap of its domain (ConceptNet 1,100; ROCStories 1,100; ProPara 2,400) | 1,856 |

**AnalogyKB** (744,398 entries read in the relations used)

| Reason | Entries |
|---|---|
| Under one million page views (Wikidata) or under weight 3.0 (ConceptNet) | 338,728 |
| A term of more than three words | 167,509 |
| An expression occurs in fewer than three entries of the Wikidata file | 91,349 |
| One term repeats or contains the other | 64,519 |
| The same two expressions are already listed under another relation used here | 6,670 |
| The pair is a stem or a choice of an evaluation question | 406 |
| Crude or offensive wording | 312 |

Relations were chosen by hand and are listed in the configuration with the reasons for leaving others out: relations whose answer can be read off the words, loose or noisy relations, and sensitive personal properties. 169 relations are used; 13 more had too few usable entries. Of the 31 pairs of relations the source calls analogous that were chosen, 24 are used and 7 had too few entries. Each relation gives at most 18 tasks, so no relation dominates.

**E-KAR** (868 questions read)

| Reason | Questions |
|---|---|
| A pairing of the question is the stem or answer of an evaluation question, or the question holds both | 143 |
| Stem and choices differ in number of terms, or a term is empty | 2 |
| Too long | 7 |
| The finished example matches an evaluation question | 1 |

The four questions found earlier to coincide with E-KAR evaluation questions are among the 143.

**ProPara-Logy** (713 records: gold 310, silver 403)

| Reason | Records |
|---|---|
| Same pair of domains as a SCAN mapping (virus / computer virus; respiration / combustion) | 4 |
| Target reuses the authors' generation example (water pump) | 3 |
| Matches an evaluation question | 21 |
| A validation example sharing text with a training example | 1 |

## 6. Overlap with the evaluation benchmarks

An example is prohibited, and left out, if any of these holds against the 9,723 items AEH evaluates:

1. **Pair.** A pairing it states is the stem or the designated answer of a benchmark question, in either direction.
2. **Four terms.** It holds the stem and the designated answer of one benchmark question: all their terms among its own terms; or, in text, the stem's terms in one line and the answer's terms in another, comparing words after crude stemming. In text the rule leaves out questions about the forms of one word ("allow : allows"), which any English passage holds.
3. **Text.** It shares a sentence of six or more words, or a run of eight words, with a benchmark story.
4. **Provenance.** It comes from StoryAnalogy's `wordanalogy` domain.

Not prohibited, because it is ordinary shared knowledge: a single shared term; a pairing that is only a wrong choice of a benchmark question; four terms that all fall within one line of running text.

The check is conservative in one direction: it drops some harmless examples (for instance, a science paragraph that happens to hold both "oxygen" and "lungs" in one line and "water" and "gills" in another). It cannot find a paraphrase of a benchmark story that shares no long run of words.

AEH checks the released files again with its own program, written separately (`scripts/experiments/analogy_conditions_d_e/check_corpus_overlap.py`), and its trainer refuses to start without a passing report for exactly these two files. That program found 30 matches the first build had missed; the builder was corrected and both now agree: 0 prohibited matches.

## 7. Training and validation partitions

About one tenth of each source goes to validation. Whole groups are assigned, in an order fixed by the seed.

| Source | What makes a group | Result |
|---|---|---|
| E-KAR | Questions that share a stem pairing or an answer pairing; both tasks of a question | 703 groups; 35 questions are in a group of more than one |
| AnalogyKB | A whole relation; relations of one family (capital and capital of; part of and has part; …); relations the source calls analogous | 134 groups |
| StoryAnalogy | Pairs that share a story or a sentence of five or more words | 3,896 groups; the largest holds 12 pairs |
| ProPara-Logy | Records that share a base title, a target title or a paragraph | 105 groups; the largest holds 95 records |

Measured on the released files (`overlap_findings.json`):

| Shared between training and validation | Count |
|---|---|
| Groups | 0 |
| Source pairings (AnalogyKB entries; E-KAR stems and answers) | 0 |
| Stories or paragraphs | 0 |
| Sentences of five or more words | 0 |
| Source items, wrong choices included | 0 |
| Single expressions of proportional examples | 463 of the 1,387 in validation |

What this prevents: a validation example cannot be answered by remembering the same analogy, the same question in another form, the same story or paragraph, or a wrong choice seen in training. For AnalogyKB it also means every validation relation is one that training never showed.

What may remain:

- Single words and names occur on both sides ("France", "water"). This is ordinary vocabulary and was not removed.
- Two different AnalogyKB relations in different partitions can be close in meaning if they are not in one of the listed families.
- StoryAnalogy pairs were generated from a few underlying collections. Pairs in different partitions can be about the same everyday subject without sharing a sentence.
- ProPara-Logy processes in different partitions can come from the same field of science under different titles.
- Facts about the world are shared, as they are with any text.

Because AnalogyKB validation uses unseen relations, its validation loss is a harder test than that of the other sources and should be read separately.

## 8. Lengths

Lengths are counted with the FLAN-T5-large tokenizer, end-of-sequence token included. The limits are 512 for the input and 128 for the output.

| Source and task | Examples | Input: median / 95th / longest | Output: median / 95th / longest |
|---|---|---|---|
| AnalogyKB completion | 372 | 21 / 27 / 34 | 4 / 9 / 17 |
| AnalogyKB recognition | 2,445 | 62 / 76 / 94 | 9 / 15 / 23 |
| E-KAR two-term recognition | 401 | 45 / 60 / 98 | 6 / 11 / 29 |
| E-KAR two-term explanation | 286 | 18 / 26 / 45 | 43 / 91 / 126 |
| E-KAR three-term recognition | 321 | 63 / 82 / 103 | 10 / 16 / 30 |
| E-KAR three-term explanation | 206 | 26 / 36 / 45 | 60 / 111 / 125 |
| StoryAnalogy generation | 2,190 | 37 / 49 / 81 | 22 / 35 / 56 |
| StoryAnalogy recognition | 2,294 | 129 / 163 / 231 | 22 / 34 / 79 |
| ProPara-Logy explanation | 327 | 159 / 202 / 256 | 65 / 83 / 111 |
| ProPara-Logy recognition | 357 | 300 / 356 / 421 | 2 / 2 / 2 |

No released example is over a limit, so nothing is cut short in training. The policy is: an example that would be over a limit is never truncated. It is given its other task if that fits, and left out otherwise. This removed 7 E-KAR questions (long explanations) and changed the task of 5 ProPara-Logy records. ProPara-Logy recognition has three choices, not four, so that its inputs stay under 512 tokens.

The trainer's own tokenizer was run over both files on the training machine and gave the same count for every example.

## 9. Tests

`tests/test_training_corpus.py` holds 24 tests. They check the rules on made-up material (stemming, grouping, partitioning, each overlap rule) and, when the release is on the machine, the released files themselves: checksums, complete records, no group or source item in both partitions, lengths, choices and answers, no answer in the input, the approved exclusions, and the AnalogyKB locators.

## 10. Earlier trial

An earlier trial program gave the first estimate of what the sources could yield. It is superseded by the builder and is not part of this repository.
