# Index of shared components

Each program below exists once. The entry points of the numbered folders call it; none of them holds a copy. Columns A to E say which conditions use the component: **T** in training, **E** in evaluation.

## The evaluation harness (`aeh/`)

| Component | File | What it does | A | B | C | D | E |
|---|---|---|---|---|---|---|---|
| Paths | `aeh/__init__.py` | Reads `AEH_ROOT` and derives every data, model and results folder from it | E | T E | T E | T E | T E |
| Settings | `config.yaml` | Pinned model revisions; the frozen evaluation settings (`eval:`); the SLOG prefix and length limits (`slog:`) | E | T E | T E | T E | T E |
| Model loading | `aeh/models.py` | Loads FLAN-T5 by short name at its pinned revision, or a checkpoint folder | E | T E | T E | T E | T E |
| Benchmark loaders | `aeh/datasets.py`, `aeh/scan.py`, `data/dev_slices.json`, `data/MANIFEST.json` | Turn each benchmark into one item format; hold out the development slices; check row counts | E | E | E | E | E |
| Prompts | `aeh/prompts.py` | Templates and demonstrations for word analogies, story analogies and the controls | E | E | E | E | E |
| Scoring | `aeh/scoring.py` | Scores every option of a question under three rules: likelihood, calibrated likelihood, option letter | E | E | E | E | E |
| Benchmark runner | `aeh/run.py` | `python -m aeh.run`: one result line per question, with the settings recorded in each line | E | E | E | E | E |
| Accuracy report | `aeh/report.py` | Tables by benchmark or category from a result file | E | E | E | E | E |
| SLOG data | `aeh/slog.py` | Reads SLOG, builds batches, normalizes logical forms, decides exact match | E | T E | T E | E | T E |
| SLOG evaluator | `scripts/eval_slog.py` | Greedy decoding on the test and generalization sets; exact match by category | E | E | E | E | E |
| Relation-level metrics | `aeh/lf_relational_metrics.py`, `scripts/analysis/evaluate_lf_relations.py` | Micro-F1 over the relations of a logical form, insensitive to variable naming | E | E | E | E | E |

`aeh/analogy_corpus.py` belongs to an early prototype and is used by no condition. It stays because the harness files are checked against recorded checksums. The corpus builder is `09_analogy_corpus/`.

## Training

| Component | File | What it does | A | B | C | D | E |
|---|---|---|---|---|---|---|---|
| Optimizer and update step | `scripts/train_slog.py`, `scripts/train_streams.py` | Build Adafactor and the warm-up schedule; one accumulated update with gradient clipping; the FIM stream | | T | T | T | T |
| Trainer with early stopping | `scripts/experiments/SLOG_FIM_convergence_v1/train_with_early_stopping.py` | SLOG alone, or SLOG and FIM 4:1; validation every 200 SLOG updates | | T | T (stage 1) | | |
| Resumable trainer | `scripts/experiments/SLOG_FIM_convergence_v2/train_v2.py`, `v2_metrics.py` | The same streams, with verified restoration from a saved state and kept milestone checkpoints | | | T (stage 2) | T | T |
| Three-stream trainer | `scripts/experiments/analogy_conditions_d_e/train_interleaved.py`, `streams.py`, `cli.py` | A repeating pattern of SLOG, analogy and FIM updates for a fixed number of cycles. It imports the update step and the checkpoint code of `train_v2.py` unchanged | | | | T | T |
| Overlap safeguard | `scripts/experiments/analogy_conditions_d_e/check_corpus_overlap.py` | Refuses a corpus that shares an item with the evaluation benchmarks; the trainer requires its passing report | | | | T | T |
| Stream checks | `scripts/experiments/analogy_conditions_d_e/compare_exposure.py`, `verify_stream_order.py` | Show from the update records that D and E received the same analogy and FIM batches in the same order | | | | T | T |

## Evaluation drivers

| Component | File | What it does | A | B | C | D | E |
|---|---|---|---|---|---|---|---|
| Driver for a selected checkpoint | `scripts/experiments/SLOG_FIM_convergence_v1/run_final_eval.py` | Runs the SLOG evaluator, the held-out FIM evaluation and the benchmark runner on one checkpoint | | E | | | |
| Checkpoint evaluator | `scripts/experiments/SLOG_FIM_convergence_v2/eval_checkpoint.py` | Verifies a checkpoint's checksum, then runs the benchmark runner or the SLOG evaluator on it | | | E | E | E |
| Held-out FIM evaluation | `scripts/fim/run_pilot_eval.py` | Exact match on the 200 FIM examples kept out of training | | E | E | | |

Condition A is evaluated by calling the benchmark runner and the SLOG evaluator directly.

## Data preparation

| Component | File | Step |
|---|---|---|
| Downloader of benchmarks, controls and SLOG | `scripts/download_data.py` | 05, 06, 07 |
| Downloader of the model | `scripts/download_models.py`; check: `04_model/verify.py` | 04 |
| List of evaluation items | `scripts/analysis/eval_item_manifest/export_eval_item_manifest.py` | 05 |
| FIM builder, length selection, overlap audit | `scripts/fim/build_fim_v1.py`, `08_fim/filter_by_length.py`, `scripts/fim/audit_fim_overlap.py` | 08 |
| Analogy corpus builder | `09_analogy_corpus/` | 09 |

## Statistics and tables

| Component | File | Step |
|---|---|---|
| Comparison of conditions on the same questions | `scripts/analysis/compare_analogy_models.py`, `compare_paired_runs.py` | 16 |
| Tables of the study | `scripts/analysis/full_program_report.py`; `16_reproduce_tables/principal_results.py` (the results of Conditions A to E, computed with the study's programs) | 16 |

## Settings common to every fine-tuned condition

| Setting | Value | Where it is set |
|---|---|---|
| Starting point | `google/flan-t5-large` at revision `0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a` (783,150,080 parameters) | `config.yaml`, `models:` |
| Objective | Teacher-forced cross-entropy on the target sequence, in every stream | `scripts/train_slog.py` |
| Optimizer | Adafactor, learning rate 1e-4, with `relative_step`, `scale_parameter` and `warmup_init` off | `scripts/train_slog.py` |
| Update | 16 examples: batches of 2 accumulated over 8; gradient clipping at 1.0; FP32 | The trainers' command lines |
| Seed | 42; one run per condition | The trainers' command lines |
| Analogy and control evaluation | Template `bare`, one demonstration, three scoring rules, batch 16, seed 0, test split. Headline rule: likelihood for the word benchmarks and the controls, calibrated likelihood for ARN and AnaloBench | `config.yaml`, `eval:` (frozen before any condition was trained) |
| SLOG evaluation | Greedy decoding, batch 8; exact match after whitespace normalization | `scripts/eval_slog.py`, `aeh/slog.py` |

What differs between conditions (data, pattern, budget, stopping rule) is in each condition's folder.
