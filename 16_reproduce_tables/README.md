# 16. Reproduce the tables

Regenerates the results of the study from the published records and compares them with the results as reported: every table, every paired difference, every bootstrap interval, every McNemar test and every Holm correction.

## Before you start

Python 3.11 or later. Nothing else: no GPU, no download, no Python package, no earlier step.

## Command

```bash
./16_reproduce_tables/run.sh                 # about eight minutes
./16_reproduce_tables/run.sh ~/aeh_tables    # the same, and keep the regenerated files in that folder
```

`principal_results.py` recomputes everything from the records in `15_results/records/` with the study's analysis programs, and compares the outcome byte for byte with `15_results/tables.md`, `15_results/paired_comparisons.md` and the ten data files of `15_results/principal/`. Nothing is written into the repository.

## Expected output

```
aggregates and their paired comparisons (8105 questions, 2000 resamples, seed 0) ...
SLOG ...
scopes, benchmarks and scoring rules, every pair of conditions ...
ok         15_results/tables.md
ok         15_results/paired_comparisons.md
ok         15_results/principal/summary.json
  … nine more lines, one for each data file
The principal results in the repository are what the published records give.
All checks passed.
```

Any difference is printed and the script ends with an error. The bootstrap takes nearly all of the time; it uses a fixed seed, so the intervals are reproduced exactly.

This shows that the reported results are what the study's analysis programs compute from the published per-question records. It does not show that those records are what the models produce: that needs the evaluations of steps 10 to 14 on a GPU.

## How the results are computed

`principal_results.py` contains no statistical method of its own. It imports the study's three analysis programs from `scripts/analysis/`, unmodified, and calls their functions:

| Program of the study | What is used |
|---|---|
| `compare_paired_runs.py` | The paired bootstrap (2,000 resamples, seed 0), the exact McNemar test, the Holm correction |
| `compare_analogy_models.py` | The comparison by scope, by benchmark and by scoring rule, with the macro-average; the paired-comparison document |
| `full_program_report.py` | The aggregates and their paired comparisons, SLOG, the training records |

The five conditions are five columns of the study's per-question table. Condition C is the column `C_slog_fim_10000`, the final checkpoint of its training. The Holm correction is over all pairs of the conditions compared within one aggregate: 10 pairs for five conditions, and for SLOG the 3 pairs of the conditions trained on SLOG.

## After running the conditions yourself

```bash
./16_reproduce_tables/compare_own_runs.sh
```

runs the study's comparison program, `scripts/analysis/compare_analogy_models.py`, on the five sets of result files that the `evaluate.sh` of steps 10 to 14 wrote under `$AEH_ROOT/results/`, and writes accuracies, paired intervals, tests and a per-question table to `$AEH_ROOT/results/comparison/my_runs/`. No GPU; about five minutes.

The program writes its two pairwise tables with the two accuracies in the columns named `y` and `x`, so that no row says which pair it compares; the pairs are in its `summary.json` and `report.md`. In `15_results/principal/` the corresponding files name the pair in `y` and `x` and give the accuracies in `x_accuracy` and `y_accuracy`.

## Figures

No figure is generated here. A figure can be drawn from the CSV files of `15_results/principal/`, which hold the accuracies, differences and intervals of Conditions A to E.
