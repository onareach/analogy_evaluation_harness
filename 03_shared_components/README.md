# 03. Shared software components

The software that more than one step uses. There is nothing to run in this step.

The five conditions share one evaluation harness, one optimizer set-up and, between some of them, one trainer. Each program exists once; the condition folders hold only short entry points that call it. [`INDEX.md`](INDEX.md) lists every shared component and which conditions use it.

## Where the software is

| Folder | What it holds |
|---|---|
| `aeh/` | The evaluation harness, a Python package: benchmark loaders, prompts, scoring, the benchmark runner, SLOG data handling |
| `scripts/` | The programs of the study: downloaders, the SLOG trainer and evaluator, the FIM builder, the trainers and evaluators of each experiment (`scripts/experiments/`), the statistics (`scripts/analysis/`) |
| `config.yaml` | Pinned model revisions and the frozen evaluation settings |
| `data/` | Small records the loaders read: the manifest of the benchmark files (`MANIFEST.json`) and the development slices (`dev_slices.json`). No benchmark text |
| `09_analogy_corpus/` | The analogy-corpus builder |
| `03_shared_components/common.sh` | Settings and helper functions sourced by every entry point: where things are under `$AEH_ROOT`, the run identifiers, a dry-run mode and a smoke-test mode |
| `tests/` | Tests of the harness, the statistics and the entry points |

`aeh/`, `scripts/`, `config.yaml` and `data/` stay at the top of the repository because the programs find each other by their position, and the training programs check seventeen of these files against checksums recorded during the study (`scripts/experiments/SLOG_FIM_convergence_v2/configs/expected_hashes.json`).

## Environment variables the entry points read

| Variable | Meaning | Default |
|---|---|---|
| `AEH_ROOT` | Working folder for data, models, checkpoints and results | `~/aeh` |
| `PYTHON` | Interpreter to use | `python` of the active environment |
| `AEH_SCRATCH` | Where the large checkpoints of C (stage 2), D and E go | `$AEH_ROOT/checkpoints` |
| `AEH_CORPUS_DIR` | Folder of the analogy corpus, if it was built elsewhere | Where step 9 writes it |
| `AEH_DRY_RUN=1` | Print each command and run nothing | off |
| `AEH_SMOKE=1` | A test with tiny budgets, written under `$AEH_ROOT/smoke`. Never a study run | off |

```bash
AEH_DRY_RUN=1 ./13_condition_D/train.sh      # shows exactly what the entry point would execute
```

## How to verify

```bash
python -m pytest tests/test_entry_points.py     # or: python -m unittest tests.test_entry_points
```

The test runs every entry point in dry-run mode, compares the commands of the training and evaluation entry points, argument by argument, with the commands recorded during the study, and checks that every option they pass is one the called program declares. It needs no GPU, no data and no package.

All the tests (they skip what needs data that has not been downloaded):

```bash
python -m pytest tests 09_analogy_corpus/tests scripts/experiments/analogy_conditions_d_e/tests scripts/experiments/external_reference_gpt_6_1_sol/tests
```
