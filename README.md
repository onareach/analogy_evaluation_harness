# Analogy Evaluation Harness (AEH)

**Does fine-tuning FLAN-T5-large on formal semantic parsing, or on analogy material, change how well it solves analogy questions?**

This repository holds the code, the step-by-step procedure and the text-free results of a study of that question. One model, `google/flan-t5-large`, is evaluated as released and after four kinds of fine-tuning, on eight analogy benchmarks, two control sets and the SLOG semantic-parsing benchmark.

**Principal findings.** Fine-tuning on semantic parsing alone lowered analogy accuracy. Interleaving instruction-following data with that training recovered most of the loss. Adding an analogy training corpus raised accuracy on conventional word-pair analogies, and did not raise it on narrative analogies or on SCAN.

The repository was prepared as the final project of ENG 617A, Introduction to Computational Linguistics, at the University of Nevada, Reno (Fall 2026). It is the author's own work; the university and the course do not endorse it.

## The experiment

| Condition | Training, starting from the pretrained model | SLOG / analogy / FIM updates | Checkpoint in the comparison |
|---|---|---|---|
| **A** | None | 0 / 0 / 0 | The released weights |
| **B** | SLOG (semantic parsing) only | 5,000 / 0 / 0 | Lowest SLOG development loss |
| **C** | SLOG with FIM, four updates to one | 10,000 / 0 / 2,499 | Last checkpoint of a fixed length of training |
| **D** | Analogy corpus with FIM, two to one | 0 / 2,500 / 1,250 | Last checkpoint of a fixed length of training |
| **E** | SLOG, analogy corpus and FIM, four to two to one | 5,000 / 2,500 / 1,250 | Last checkpoint of a fixed length of training |

Each condition was trained once, with one seed. No benchmark result was used to stop a training run or to choose a checkpoint or a setting.

**Training data**

- **SLOG**: 32,755 sentences paired with logical forms (B, C, E).
- **FIM**: an instruction-following mixture, 8,522 examples drawn from the FLAN collection, interleaved with the other training so that fine-tuning does not erase the model's ability to follow instructions (C, D, E).
- **The analogy training corpus**: 9,456 analogy tasks built for this study from four public sources, with every item of the evaluation benchmarks kept out (D, E).

**Evaluation data**

- **Eight analogy benchmarks**, 6,167 questions: SAT, U2, U4, Google, BATS (conventional word-pair analogies); SCAN (scientific and creative analogies); ARN and AnaloBench (narrative analogies).
- **Two control sets**, 1,938 questions: PIQA and COPA. They are not analogy tasks; they show whether a change is specific to analogy.
- **SLOG**: its test split (4,046 sentences) and its generalization split (17,000).

## Results

Percentage correct, questions pooled, under the scoring rule fixed before any condition was trained.

| | n | A | B | C | D | E |
|---|---:|---:|---:|---:|---:|---:|
| Conventional word-pair (SAT, U2, U4, Google, BATS) | 3,296 | 57.89 | 50.97 | 54.55 | 60.98 | 64.14 |
| Narrative (ARN, AnaloBench) | 1,255 | 53.23 | 45.42 | 54.34 | 52.19 | 50.20 |
| SCAN | 1,616 | 14.91 | 13.55 | 13.18 | 12.50 | 13.74 |
| All eight analogy benchmarks | 6,167 | 45.68 | 40.04 | 43.67 | 46.49 | 48.09 |
| Controls (PIQA, COPA) | 1,938 | 71.21 | 65.89 | 70.69 | 70.23 | 69.71 |
| SLOG test, exact match | 4,046 | 0.00 | 97.97 | 98.44 | 0.00 | 96.94 |
| SLOG generalization, exact match | 17,000 | 0.00 | 27.12 | 27.36 | 0.00 | 23.85 |

On all eight benchmarks together, the paired differences from the pretrained model are B −5.64 points (95% interval −6.86 to −4.48), C −2.01 (−3.10 to −0.96), D +0.81 (−0.42 to +1.96, not supported after correction) and E +2.42 (+1.23 to +3.58).

The complete tables, with every interval and test, are in [`15_results/tables.md`](15_results/tables.md) and [`15_results/paired_comparisons.md`](15_results/paired_comparisons.md). They also carry a column for an external reference model reached through an API, which is not a condition of the experiment ([`15_results/README.md`](15_results/README.md)).

## The sixteen steps

The repository is laid out as a procedure. Each numbered folder has a short README that says what the step does and how to run it.

| Step | Folder | What it does | Command | GPU |
|---:|---|---|---|---|
| 1 | [`01_architecture/`](01_architecture/README.md) | Describes the computing arrangement and what a reproduction needs | (read) | |
| 2 | [`02_environment/`](02_environment/README.md) | Makes the Python environment | `./02_environment/setup.sh` | |
| 3 | [`03_shared_components/`](03_shared_components/README.md) | Indexes the code that the conditions share | (read) | |
| 4 | [`04_model/`](04_model/README.md) | Fetches FLAN-T5-large at the pinned revision and verifies it | `./04_model/download.sh` | |
| 5 | [`05_analogy_benchmarks/`](05_analogy_benchmarks/README.md) | Fetches the eight analogy benchmarks and lists the evaluation items | `./05_analogy_benchmarks/download.sh`, `verify.sh` | |
| 6 | [`06_piqa_copa/`](06_piqa_copa/README.md) | Fetches the two control sets | `./06_piqa_copa/download.sh` | |
| 7 | [`07_slog/`](07_slog/README.md) | Fetches SLOG | `./07_slog/download.sh` | |
| 8 | [`08_fim/`](08_fim/README.md) | Builds the FIM training data | `./08_fim/build.sh` | |
| 9 | [`09_analogy_corpus/`](09_analogy_corpus/README.md) | Builds the analogy training corpus | `./09_analogy_corpus/build.sh` | |
| 10 | [`10_condition_A/`](10_condition_A/README.md) | Evaluates the pretrained model | `./10_condition_A/evaluate.sh` | yes |
| 11 | [`11_condition_B/`](11_condition_B/README.md) | Trains and evaluates B | `./11_condition_B/train.sh`, `evaluate.sh` | yes |
| 12 | [`12_condition_C/`](12_condition_C/README.md) | Trains C in two stages and evaluates its final checkpoint | `./12_condition_C/train.sh`, `continue.sh`, `evaluate.sh` | yes |
| 13 | [`13_condition_D/`](13_condition_D/README.md) | Trains and evaluates D | `./13_condition_D/train.sh`, `evaluate.sh` | yes |
| 14 | [`14_condition_E/`](14_condition_E/README.md) | Trains and evaluates E | `./14_condition_E/train.sh`, `evaluate.sh` | yes |
| 15 | [`15_results/`](15_results/README.md) | Holds the reported results | (read) | |
| 16 | [`16_reproduce_tables/`](16_reproduce_tables/README.md) | Regenerates the results and compares them with the reported ones | `./16_reproduce_tables/run.sh` | |

Other folders: `aeh/` is the evaluation harness (benchmark loaders, prompts, scoring); `scripts/` holds the study's programs (downloaders, trainers, evaluators, analysis); `data/` holds source records and identifiers of the evaluation data, without benchmark text; `tests/` holds the tests; `provenance/` says which code, configuration and data produced each condition's results.

## Install the environment and obtain the data

Run every command from the top folder of the repository. Working files (data, models, results) go to the folder named by `AEH_ROOT` (default `~/aeh`), not into the repository. Two things are written inside the repository, in folders that Git ignores: the analogy corpus (`09_analogy_corpus/data/`) and the list of evaluation items (`results/analysis/eval_item_manifest/`).

```bash
export AEH_ROOT=~/aeh
./02_environment/setup.sh && ./02_environment/check.sh
./04_model/download.sh
./05_analogy_benchmarks/download.sh && ./05_analogy_benchmarks/verify.sh
./06_piqa_copa/download.sh
./07_slog/download.sh
./08_fim/build.sh
./09_analogy_corpus/build.sh
```

These steps need no GPU, and no credential or private file. Steps 5 to 9 can be done in any order after step 2, except that step 9 needs step 5. [`01_architecture/README.md`](01_architecture/README.md) gives the time and disk space of every step.

## Run the experiments

The study used one NVIDIA Tesla T4 (15 GB). The conditions are independent of one another; each condition's README lists the steps it needs.

```bash
./10_condition_A/evaluate.sh
./11_condition_B/train.sh && ./11_condition_B/evaluate.sh
./12_condition_C/train.sh && ./12_condition_C/continue.sh && ./12_condition_C/evaluate.sh
./13_condition_D/train.sh && ./13_condition_D/evaluate.sh
./14_condition_E/train.sh && ./14_condition_E/evaluate.sh

./16_reproduce_tables/compare_own_runs.sh      # compare your five conditions
```

On that GPU the study's training took 5.1 hours (B), 6.7 and about 8 hours (the two stages of C), 4.2 hours (D) and 8.7 hours (E); an evaluation took about 4 hours for D and about 8 hours for a condition trained on SLOG. A checkpoint is 3.1 GB.

To see what any step would run without running it, set `AEH_DRY_RUN=1`:

```bash
AEH_DRY_RUN=1 ./14_condition_E/train.sh
```

To try the software with tiny budgets, set `AEH_SMOKE=1` on any training or evaluation command; `./tests/gpu_smoke_test.sh` does this for all of them. The numbers of such a run mean nothing.

## Regenerate the results

This needs Python 3.11 or later and nothing else: no GPU, no download, no package. It takes about eight minutes.

```bash
git clone https://github.com/onareach/analogy_evaluation_harness.git aeh && cd aeh
./16_reproduce_tables/run.sh
```

It recomputes every table, paired difference, bootstrap interval, McNemar test and Holm correction of `15_results/` from the published per-question records, and compares the outcome with the files of the repository. It ends with `All checks passed.`

## Data, models and licences

Nothing below is distributed by this repository. The steps fetch each item from its publisher at the revision the study used and check it. **The MIT licence of this repository covers the author's software and documents only. It does not cover any dataset, benchmark or model weight, each of which keeps its own terms** ([`NOTICE.md`](NOTICE.md)).

| Item | Source and pinned revision | Licence, as the study recorded it |
|---|---|---|
| FLAN-T5-large | Hugging Face `google/flan-t5-large` @ `0613663d0d48` | Apache-2.0 (model card) |
| SAT, U2, U4, Google, BATS | Hugging Face `relbert/analogy_questions` @ `d607d2b6dbe4` | CC BY-NC 4.0 (per its README) |
| SCAN | Hugging Face `relbert/scientific_and_creative_analogy` @ `6c1379cb6e15`; GitHub `taczin/SCAN_analogies` @ `91cb1ef11817` | "other" on the dataset card; underlying data MIT |
| ARN | Zenodo record 11044026 | CC BY 4.0 (the Zenodo record, read 2026-12-05) |
| AnaloBench | Hugging Face `jhu-clsp/AnaloBench` @ `58c09414e35f` | Apache-2.0 (README of the pinned revision) |
| PIQA | `storage.googleapis.com/ai2-mosaic/public/physicaliqa` (no revision available) | AFL-3.0 per the Hugging Face dataset card |
| COPA | Hugging Face `aps/super_glue` @ `3de24cf8022e` | BSD 2-Clause |
| SLOG | GitHub `bingzhilee/SLOG` @ `1c55df85006d` | See the publisher's repository |
| FIM sources | Five public datasets streamed by `scripts/fim/build_fim_v1.py`; not pinned | They vary: `scripts/fim/hf_license_lookup_2026-11-21.json` |
| Analogy corpus sources | AnalogyKB, StoryAnalogy, ProPara-Logy, E-KAR training split, at pinned commits | [`09_analogy_corpus/docs/sources.md`](09_analogy_corpus/docs/sources.md). AnalogyKB states no licence |

These are the study's readings of the publishers' pages, not legal advice; where the table says "see", the study did not establish the terms. The package of SAT, U2 and U4 does not state the origin of the SAT questions, and the site U2 and U4 come from prohibits reproduction. Read the publisher's terms before reusing any of the data. Source records with citations: `data/MANIFEST.json`.

## Limitations

This is an exploratory study.

- **One run and one seed per condition.** The statistical tests treat the questions as the sample. They say nothing about variation between training runs.
- **The conditions differ in the amount of training as well as in its kind.** C has 10,000 SLOG updates; B and E have 5,000. B's checkpoint was chosen by early stopping; those of C, D and E are the ends of their training. C was trained in two stages, and the second was added after the first had been evaluated, so the length of its training was not fixed in advance.
- **The analogy corpus was vetted by AI models, not by people.** Its acceptance decisions were checked for repeatability and for agreement between two models, which is not the same as being established as correct.
- **A rerun will not give identical numbers.** Training on a GPU is not bit-reproducible, and the five source datasets of FIM were not pinned to a revision (step 8 detects a difference). The reported numbers are those of the study's original runs; the entry points of steps 10 to 14 reissue the commands those runs recorded.
- **The external reference model is a reference point, not a comparison.** It was evaluated by a different method and cannot be reproduced exactly.

## Citation

See [`CITATION.cff`](CITATION.cff).

> Long, David. 2026. *Analogy Evaluation Harness (AEH): code and records for a study of fine-tuning FLAN-T5-large on semantic parsing and analogy material.* Final project, ENG 617A, University of Nevada, Reno. https://github.com/onareach/analogy_evaluation_harness

## Licence and acknowledgements

The author's software and documents in this repository are released under the MIT licence ([`LICENSE`](LICENSE)). [`NOTICE.md`](NOTICE.md) lists what the licence does not cover: third-party datasets and benchmarks, model weights, and the files under `scripts/fim/flan_v2_pinned/`, which come from Google's FLAN repository under Apache-2.0.

The study depends on the work of the authors of FLAN-T5, SLOG and COGS, the FLAN collection, the analogy benchmarks (SAT, U2, U4, Google, BATS, SCAN, ARN, AnaloBench), PIQA, COPA, AnalogyKB, StoryAnalogy, ParallelPARC and E-KAR. Citations are in `data/MANIFEST.json` and `09_analogy_corpus/docs/sources.md`.
