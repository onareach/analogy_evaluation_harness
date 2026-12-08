# 15. Results

The results of the study: two documents to read, the same numbers as data files under `principal/`, and under `records/` the text-free records of the evaluations from which all of it is computed without a GPU (step 16). There is nothing to run in this step.

## The five conditions

| Condition | Training, from pretrained FLAN-T5-large | Checkpoint evaluated |
|---|---|---|
| A | None | The released weights |
| B | SLOG | Chosen by early stopping on SLOG development loss (5,000 SLOG updates) |
| C | SLOG + FIM | The final checkpoint, at 10,000 SLOG updates |
| D | Analogy + FIM | The final checkpoint |
| E | SLOG + Analogy + FIM | The final checkpoint |

## The documents

| File | What it holds |
|---|---|
| [`tables.md`](tables.md) | Every table, in nine sections (listed below) |
| [`paired_comparisons.md`](paired_comparisons.md) | The complete paired comparisons of the five conditions: every scope and every benchmark, under each scoring rule |

Both documents and the data files of `principal/` are **generated**: `16_reproduce_tables/principal_results.py` computes them from `records/` with the study's analysis programs, and `./16_reproduce_tables/run.sh` regenerates them and compares byte for byte. Do not edit them by hand.

| Result | Section of `tables.md` |
|---|---|
| The conditions, with their update counts | 1 |
| Accuracy on each of the eight analogy benchmarks, and on PIQA and COPA | 2 |
| Aggregates: conventional word-pair (SAT, U2, U4, Google, BATS); narrative (ARN, AnaloBench); SCAN; all eight; the controls. Pooled and macro-averaged | 3 |
| Paired comparisons on each aggregate: difference, bootstrap and Wald intervals, McNemar test, Holm correction over the ten pairs of conditions | 4 |
| The external reference model beside each condition | 5 |
| SLOG: the test split and the generalization split, by construction, with paired comparisons | 6 |
| The training record of Condition C; what the training runs of D and E were given | 7 |
| Validation during training, including held-out FIM | 8 |
| The input files and their checksums | 9 |

## Statistics

Paired bootstrap intervals (2,000 resamples, seed 0) and exact McNemar tests on the questions two conditions both answered; Holm correction over the ten pairs of the five conditions within an aggregate (three pairs on SLOG, for the conditions trained on it). The questions are the sample: the tests say nothing about variation between training runs.

## The external reference model

The column **Sol** is GPT-6.1-Sol, a commercial model reached through an API, evaluated once on the same questions (`scripts/experiments/external_reference_gpt_6_1_sol/evaluate.py`). It is a reference point for how hard the questions are, and it is **not a condition of the experiment**:

- it was evaluated by a different method. FLAN-T5 is scored by the likelihood it gives each option. Sol was shown the options and asked to name one;
- its training data are unknown, so it may have seen the benchmarks;
- it is a service, and its answers cannot be reproduced exactly.

Comparisons between Sol and the conditions are therefore descriptive.

## The data files of `principal/`

The numbers of the two documents, for tables and figures of your own. Conditions are labelled A to E.

| File | One row for |
|---|---|
| `aggregates.csv` | Each condition and aggregate: questions, correct, pooled and macro-averaged accuracy |
| `pairwise_by_aggregate.csv` | Each pair of conditions on each aggregate: difference, bootstrap and Wald intervals, discordant counts, McNemar p, Holm p over the ten pairs, and whether the difference is supported |
| `pairwise_macro_average.csv` | Each pair: the difference of macro-averages over the eight analogy benchmarks, with its bootstrap interval |
| `accuracy_by_condition.csv` | Each condition on each scope (analogy, control, combined) and each benchmark |
| `pairwise_by_scope.csv`, `pairwise_by_benchmark.csv` | Each pair on each scope, and on each benchmark, with Holm p within the comparison and over all comparisons and benchmarks |
| `slog.csv`, `slog_pairwise.csv` | SLOG exact match by condition, split and construction; the three pairs of the conditions trained on SLOG |
| `per_question.csv` | Each of the 8,105 questions: identifier, benchmark, number of options, index of the correct option, and for each of the five conditions the option chosen and whether it was correct, under each scoring rule. No text |
| `summary.json` | Everything above and the training records, in one file, with the checksums of the inputs and of the three analysis programs |

## The records

[`records/`](records/README.md) holds the per-question results, the SLOG results, and the training and evaluation records of C, D and E, 7 MB in all. It holds **no benchmark text**: no question, option, story, sentence or generated output. Questions are named by identifiers such as `sat/test/0`.

## If you run the conditions yourself

Your results go to `$AEH_ROOT/results/`, never into this folder. `./16_reproduce_tables/compare_own_runs.sh` builds the same comparison from them. Training on a GPU is not bit-reproducible, so expect numbers close to these, not equal.
