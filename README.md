# Analogy Evaluation Harness (AEH)

This repository contains the code, step-by-step procedures, and results of research conducted for ENG 617A, Introduction to Computational Linguistics, at the University of Nevada, Reno (Fall 2026). The Analogy Evaluation Harness (AEH) provides a framework for evaluating analogical reasoning in language models and reproducing the experiments reported here. This is the author’s independent work and does not imply endorsement by the university. The central research question was:

**Does fine-tuning the FLAN-T5-large language model on formal semantic parsing, analogy tasks, or both change how well the model solves analogy questions?**

In this exploratory research project, one model, `google/flan-t5-large`, is evaluated using its pretrained weights and under four fine-tuning conditions. Each condition is evaluated on eight analogy benchmarks, two control datasets, and the SLOG semantic-parsing benchmark.

**Principal findings.** Fine-tuning on semantic parsing alone lowered analogy accuracy relative to the pretrained model. The condition that interleaved semantic parsing with instruction-following data recovered some of that loss. Both conditions that included analogy training improved accuracy on conventional word-pair analogies relative to the pretrained model, but neither improved accuracy on narrative or scientific analogies. The combined semantic-parsing, analogy, and instruction-following condition achieved the highest pooled analogy accuracy of the five conditions. Because training budgets and checkpoint-selection procedures differed, these findings do not isolate the effects of individual training components.

## The experiment

| Condition | Training, starting from the pretrained model | SLOG / analogy / FIM updates | Checkpoint in the comparison |
|---|---|---|---|
| **A** | None | 0 / 0 / 0 | Pretrained weights released on Hugging Face |
| **B** | SLOG (semantic parsing) only | 5,000 / 0 / 0 | Lowest SLOG development loss |
| **C** | SLOG with FIM, four updates to one | 10,000 / 0 / 2,499 | Final checkpoint |
| **D** | Analogy corpus with FIM, two to one | 0 / 2,500 / 1,250 | Final checkpoint |
| **E** | SLOG, analogy corpus and FIM, four to two to one | 5,000 / 2,500 / 1,250 | Final checkpoint |

Each fine-tuning condition was run once with a single random seed. Condition B used an early-stopping rule based on SLOG development loss, but the rule did not trigger: training reached its cap of 5,000 SLOG updates, which also yielded the lowest development loss. Condition C reached the same cap in its first stage and was subsequently extended to 10,000 SLOG updates; early stopping was not enforced in the final continuation. Conditions D and E used fixed update budgets. The continuation of C was motivated by provisional evaluation results, rather than specified in advance. Update counts in the table refer to optimizer updates, not individual training examples.

**Training data**

- **SLOG**: 32,755 sentences paired with logical forms (used in fine-tuning conditions B, C, E).
- **FIM**: an instruction-following mixture, 8,522 examples drawn from the FLAN collection, interleaved with the other training with the aim of preserving the pretrained model’s instruction-following ability during fine-tuning (used in fine-tuning conditions C, D, E).
- **The analogy training corpus**: 9,456 analogy tasks built for this study from four public sources, screened against the evaluation-item manifest to exclude benchmark overlap (used in fine-tuning conditions D, E).

**Evaluation data**

- **Eight analogy benchmarks**, 6,167 questions: SAT, U2, U4, Google, BATS (conventional word-pair analogies); SCAN (Scientific and Creative Analogy, a benchmark of cross-domain word-pair analogies involving scientific relationships and metaphor); ARN and AnaloBench (narrative analogies).
- **Two control sets**, 1,938 questions: PIQA and COPA. PIQA tests physical commonsense reasoning, and COPA tests causal commonsense reasoning. These non-analogy tasks provide a reference for whether changes in performance extend beyond analogy tasks.
- **SLOG**: its in-distribution test split (4,046 sentences) and out-of-distribution generalization split (17,000 sentences), used to assess semantic parsing.

## Results

The table reports pooled (micro-averaged) accuracy as a percentage: each evaluation item receives equal weight. For the analogy benchmarks and controls, the scoring rule was fixed before fine-tuning. SLOG is evaluated by exact match between predicted and reference logical forms.

| | n | A | B | C | D | E |
|---|---:|---:|---:|---:|---:|---:|
| Conventional word-pair (SAT, U2, U4, Google, BATS) | 3,296 | 57.89 | 50.97 | 54.55 | 60.98 | 64.14 |
| Narrative (ARN, AnaloBench) | 1,255 | 53.23 | 45.42 | 54.34 | 52.19 | 50.20 |
| SCAN | 1,616 | 14.91 | 13.55 | 13.18 | 12.50 | 13.74 |
| All eight analogy benchmarks | 6,167 | 45.68 | 40.04 | 43.67 | 46.49 | 48.09 |
| Controls (PIQA, COPA) | 1,938 | 71.21 | 65.89 | 70.69 | 70.23 | 69.71 |
| SLOG test, exact match | 4,046 | 0.00 | 97.97 | 98.44 | 0.00 | 96.94 |
| SLOG generalization, exact match | 17,000 | 0.00 | 27.12 | 27.36 | 0.00 | 23.85 |

Across all eight analogy benchmarks, the paired accuracy differences relative to the pretrained model are B −5.64 percentage points (95% paired bootstrap confidence interval: −6.86 to −4.48), C −2.01 (−3.10 to −0.96), D +0.81 (−0.42 to +1.96), and E +2.42 (+1.23 to +3.58). The differences for B, C, and E are statistically significant under the reported Holm-adjusted McNemar tests; the difference for D is not. These tests quantify differences across evaluation questions, not variability across independent training runs.

Complete results, including benchmark-level and macro-averaged accuracies, confidence intervals, and statistical tests, are in [`15_results/tables.md`](15_results/tables.md) and [`15_results/paired_comparisons.md`](15_results/paired_comparisons.md). The results also include an external reference model, identified in the study records as GPT-6.1-Sol and accessed through an API. Its scores provide descriptive context for the difficulty of the questions; it is not an experimental condition and was evaluated using a different scoring procedure (see [`15_results/README.md`](15_results/README.md)).

## The sixteen steps

The repository is organized into sixteen numbered steps. Each step has a README describing its purpose, prerequisites, commands, outputs, and verification procedures, as applicable.

| Step | Folder | What it does | Command | GPU |
|---:|---|---|---|---|
| 1 | [`01_architecture/`](01_architecture/README.md) | Describes the computing arrangement and what a reproduction needs | (read) | |
| 2 | [`02_environment/`](02_environment/README.md) | Sets up the Python environment | `./02_environment/setup.sh` | |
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
| 16 | [`16_reproduce_tables/`](16_reproduce_tables/README.md) | Recomputes reported tables and statistical analyses from the archived evaluation records | `./16_reproduce_tables/run.sh` | |

Other directories: `aeh/` contains the evaluation harness (benchmark loaders, prompts, and scoring); `scripts/` contains the study’s download, training, evaluation, and analysis programs; `data/` contains source records and evaluation-item identifiers, without benchmark text; `tests/` contains software tests, including smoke tests that check whether the training and evaluation programs work correctly (as distinct from benchmark questions used to measure model performance); and `provenance/` documents the code, configurations, and data associated with the reported results.

## Install the environment and obtain the data

Run the commands below from the root of the cloned repository. The repository directory and the working directory are distinct: `AEH_ROOT` specifies where the Python environment, downloaded data, model cache, and generated results are stored (default: `~/aeh`). The example below assumes the repository is cloned into a different directory. Checkpoints may also be directed to a separate disk by setting `AEH_SCRATCH`. Two generated artifacts are stored in Git-ignored directories within the repository itself: the analogy training corpus (`09_analogy_corpus/data/`) and the evaluation-item manifest (`results/analysis/eval_item_manifest/`).

```bash
git clone https://github.com/onareach/analogy_evaluation_harness.git ~/aeh_repo
cd ~/aeh_repo
export AEH_ROOT=~/aeh
./02_environment/setup.sh && ./02_environment/check.sh
./04_model/download.sh
./05_analogy_benchmarks/download.sh && ./05_analogy_benchmarks/verify.sh
./06_piqa_copa/download.sh
./07_slog/download.sh
./08_fim/build.sh
./09_analogy_corpus/build.sh
```

These steps require network access but do not require a GPU or credentials for the data and model hosting services. Steps 5 to 9 can be done in any order after step 2, except that step 9 needs step 5. [`01_architecture/README.md`](01_architecture/README.md) gives the time and disk space of every step.

## Run the experiments

The study used one NVIDIA Tesla T4 (15 GB). All four fine-tuning conditions start from the same pretrained weights. Condition C is trained in two successive stages; no condition starts from the final checkpoint of another condition. The README file in each condition's subdirectory lists the steps required to train and test it.

```bash
./10_condition_A/evaluate.sh
./11_condition_B/train.sh && ./11_condition_B/evaluate.sh
./12_condition_C/train.sh && ./12_condition_C/continue.sh && ./12_condition_C/evaluate.sh
./13_condition_D/train.sh && ./13_condition_D/evaluate.sh
./14_condition_E/train.sh && ./14_condition_E/evaluate.sh

./16_reproduce_tables/compare_own_runs.sh      # compare your five conditions
```

On the study’s GPU, training took 5.1 hours for condition B, 14.7 hours for C, 4.2 hours for D, and 8.7 hours for E. Evaluation took about 4 hours for D and about 8 hours for the SLOG-trained conditions (estimated for B). Each saved model checkpoint requires approximately 3.1 GB of disk space; additional space is needed for resumable training states and other artifacts.

To see what any step would run without running it, set `AEH_DRY_RUN=1`:

```bash
AEH_DRY_RUN=1 ./14_condition_E/train.sh
```

To check the software with reduced training and evaluation budgets, set `AEH_SMOKE=1` on a training or evaluation command. The script `./tests/gpu_smoke_test.sh` exercises the full set of experimental entry points, including checkpoint saving and restoration. Smoke-test outputs are stored separately under `$AEH_ROOT/smoke/`. These tests verify software operation; their accuracy scores are not research results.

## Regenerate the results

The reported tables can be regenerated independently of model training and evaluation. This requires Python 3.11 or later, but no GPU, additional data downloads, or third-party Python packages. It takes about eight minutes.

```bash
git clone https://github.com/onareach/analogy_evaluation_harness.git aeh && cd aeh
./16_reproduce_tables/run.sh
```

The script reads the archived, text-free evaluation records in `15_results/records/` and uses the study’s analysis programs to recompute the reported tables, paired accuracy differences, bootstrap confidence intervals, exact McNemar tests, and Holm-adjusted p-values. It compares the regenerated files byte for byte with the corresponding files in `15_results/`. A successful run ends with `All checks passed.`

This verifies that the reported statistics follow from the archived evaluation records. It does not independently verify that the models produce those records; that requires running the training and evaluation procedures in steps 10–14.

## Data, models and licenses

The repository does not distribute the datasets, benchmarks, or model weights listed below. The setup steps retrieve the materials from their sources, using pinned revisions where available and checking them as documented in the corresponding step. **The MIT license of this repository covers the author's software and documents only. It does not cover any dataset, benchmark or model weight, each of which keeps its own terms** ([`NOTICE.md`](NOTICE.md)).

| Item | Source and pinned revision | License, as the study recorded it |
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
| Analogy corpus sources | AnalogyKB, StoryAnalogy, ProPara-Logy, E-KAR training split, at pinned commits | [`09_analogy_corpus/docs/sources.md`](09_analogy_corpus/docs/sources.md). AnalogyKB states no license |

The license information above reflects the author’s reading of the available source documentation and is not legal advice. Where the terms could not be established, the relevant source is identified for further review. The package containing SAT, U2, and U4 does not identify the original source of the SAT questions, and the originating site for U2 and U4 prohibits reproduction. Consult the applicable source terms before reusing any data. Source records and citations are in [`data/MANIFEST.json`](data/MANIFEST.json).

## Limitations

This is an exploratory study.

- **One run and one seed per condition.** The statistical tests treat evaluation questions as the sample; they do not estimate variability across random seeds or independently repeated training runs. The experimental design evolved in response to provisional findings.
- **The conditions differ in the amount of training as well as in its kind.** C has 10,000 SLOG updates; B and E have 5,000. B’s checkpoint was selected by minimum development loss (at the update cap); C, D, and E were evaluated at their final checkpoints. C was trained in two stages, and the second was added after the first had been evaluated, so the length of its training was not fixed in advance.
- **The analogy corpus was partly vetted by AI models, not fully by people.** Acceptance decisions were checked for repeatability and agreement between two models, but agreement does not establish correctness.
- **A rerun may not give identical numbers.** GPU training is not guaranteed to be bitwise reproducible, and the five FIM source datasets were not pinned to specific revisions (step 8 checks for differences). The reported numbers are those of the study's original runs. The entry points of steps 10 to 14 reissue the commands those runs used.
- **The external reference model is not an experimental condition.** It was evaluated by a different method, its training data are unknown, and its API-generated responses cannot be reproduced exactly. Comparisons with it are descriptive.

## Citation

See [`CITATION.cff`](CITATION.cff).

> Long, David. 2026. *Analogy Evaluation Harness (AEH): code and records for a study of fine-tuning FLAN-T5-large on semantic parsing and analogy material.* Final project, ENG 617A, University of Nevada, Reno. https://github.com/onareach/analogy_evaluation_harness

## License and acknowledgements

The author's software and documents in this repository are released under the MIT license ([`LICENSE`](LICENSE)). [`NOTICE.md`](NOTICE.md) lists what the license does not cover: third-party datasets and benchmarks, model weights, and the files under `scripts/fim/flan_v2_pinned/`, which come from Google's FLAN repository under Apache-2.0.

The study depends on the work of the authors of FLAN-T5, SLOG and COGS, the FLAN collection, the analogy benchmarks (SAT, U2, U4, Google, BATS, SCAN, ARN, AnaloBench), PIQA, COPA, AnalogyKB, StoryAnalogy, ParallelPARC and E-KAR. Citations are in `data/MANIFEST.json` and `09_analogy_corpus/docs/sources.md`.
