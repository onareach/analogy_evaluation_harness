# 09. The analogy training corpus

Builds the corpus that Conditions D and E trained on: 10,456 analogy tasks (9,456 for training, 1,000 for validation) made from four public sources. The corpus was built so that a model could be trained on analogy material that shares nothing with the benchmarks it is later evaluated on.

The corpus itself is **not** in this repository, because it consists of source text and one source grants no licence to redistribute. One command rebuilds it, byte for byte, from published source files and recorded judgments. It needs no database, no API key and no private file.

## Before you start

Steps 2 and 5 (the builder reads the list of evaluation items that step 5 writes). Python 3.11 or later with the package `tokenizers`, which is installed with `transformers`. Network access. No GPU.

## Command

```bash
./09_analogy_corpus/build.sh
```

It takes about three minutes after the downloads and stops at the first failure.

| Step | What it does |
|---|---|
| 1 | Fetches eight source files and one tokenizer file from their publishers, at the commits the study used, and checks each against its recorded checksum (`fetch_sources.py`) |
| 2 | Checks the list of the evaluation items (9,723 items; step 5), exporting it first if it is missing |
| 3 | Builds the base stage (`scripts/build_training_corpus.py config/training_corpus_v1.toml`) |
| 4 | Builds the final corpus from the recorded judgments (`scripts/build_training_corpus_v2.py config/training_corpus_v2.toml release`). No judge is called |
| 5 | Compares `train.jsonl`, `validation.jsonl`, `manifest.json` and six report files with the recorded checksums |
| 6 | Runs the harness's own overlap check (`scripts/experiments/analogy_conditions_d_e/check_corpus_overlap.py`), which shares no code with the builders |

## Outputs

`09_analogy_corpus/data/exports/training_corpus/v2/`, inside the repository in a folder Git ignores: `train.jsonl`, `validation.jsonl`, `manifest.json`, six report files and `overlap_report.json`. The training entry points of D and E read the corpus from there. The fetched source files (about 90 MB) are in `09_analogy_corpus/data/raw/`, also ignored. Neither folder may be committed or redistributed.

## How to verify

Step 5 prints `ok` for each of nine files, and step 6 ends with `PASS: no prohibited match in 10456 examples against 9723 evaluation items.` Expected checksums (SHA-256):

| File | Examples | Checksum |
|---|---:|---|
| `train.jsonl` | 9,456 | `b1a0b467448d1ecfd1e2eede400528942d1b156665df6ca5279af6708acd8b4c` |
| `validation.jsonl` | 1,000 | `f9596d5960412f645c1e396da93d7ced354fd62da2637b96ef9a7deff24638ca` |
| `manifest.json` | | `af70f0012857a63a54071544696c0115f28f9bcf6de116d948b51a706cac47f8` |

## What the corpus holds

| Source | Tasks | Kind of analogy | Tasks made from it |
|---|---:|---|---|
| StoryAnalogy | 4,674 | Pairs of short stories | Choose the analogous story; write an analogous story |
| AnalogyKB | 4,091 | Word pairs under a relation | Choose the pair that completes the analogy; complete it |
| E-KAR, training split | 1,082 | Word analogies with explanations | Choose the answer; explain it |
| ProPara-Logy (ParallelPARC) | 609 | Pairs of process descriptions | Choose the analogous process; say which relations correspond |

Each example is one line of JSON with an `input`, an `output`, its source and task, its partition, token counts, and a record of the judgment that admitted it. `docs/training_corpus.md` and `docs/training_corpus_v2.md` describe every field, every rule of selection and every exclusion.

**Evaluation material is kept out.** StoryAnalogy's `wordanalogy` domain, which its authors generated from SAT, U2, U4 and SCAN questions, is excluded whole; so is any item whose terms coincide with a stem or answer of an evaluation question; and validation examples share no source group with training examples. Two programs check the result independently: the builder's own, and the harness's `check_corpus_overlap.py`, which the trainer requires to have passed on exactly the files it is given.

The corpus was built in two stages, named `v1` (rules only; the base stage, on which no reported run trained) and `v2` (the final corpus) in the file names. The final builder first rebuilds the base stage.

## How the corpus was vetted

Every example in the corpus was accepted by an AI judge under one written set of criteria (`config/vetting_judge_prompt_v2.md`). Two judges made the judgments: `gpt-6.1-sol` through an API (12,796 candidates, 75.3 % accepted) and `claude-fable-5.2` as a coding-assistant subagent (1,080 candidates, 79.4 % accepted). A second pass by the API judge audited 1,389 judgments; an example whose audit declined it was left out.

The record is in `docs/training_corpus/v2/`: the 13,876 candidates (`vetting_candidates.tsv`), the 17,945 judgments without source text or written reasons (`vetting_judgments.jsonl`), the counts and the audit (`vetting_report.md`, `vetting_statistics.json`), and the checksums of every input and output of the build (`manifest.json`).

**The build uses these recorded judgments and does not call a judge.** The judging programs (`scripts/vet_training_corpus.py`, `judge_with_api.py`, `report_vetting_v2.py`) show how the judgments were made. Running them again would not give the same judgments, and a corpus built from new judgments is a different corpus.

## Sources and licences

`docs/sources.md` lists the eight files, where each comes from, the pinned commit, and the licence its publisher states. In brief: StoryAnalogy and ParallelPARC are published under MIT, E-KAR under AFL-3.0 according to its dataset card, and **AnalogyKB states no licence**. For that reason no source text is in this repository: not the sources, not the corpus, not the judges' written reasons, and not examples quoted in documents. The MIT licence of this repository covers the code and records here and nothing that the code downloads or builds.

## Limitations

- **AI-vetted, not human-validated.** No person checked the judgments. The record distinguishes *same-model repeatability* (the same judge asked again), *cross-model agreement* (two judges on the same examples), and *correctness*, which was not independently established.
- **Upstream rights are not established for some sources.** AnalogyKB states no licence. StoryAnalogy's MIT licence covers stories drawn from ROCStories and ProPara, whose terms its authors do not document.
- **Some stories and all ProPara-Logy paragraphs were written by language models**, as their publishers describe.

## Tests

```bash
python -m pytest 09_analogy_corpus/tests
```

The tests run on invented data and need no source file and no network.
