# Provenance

Which code, configuration and data produced the reported results of each condition. Checksums are SHA-256.

## Common to every condition

| Item | Value | Where recorded |
|---|---|---|
| Model | `google/flan-t5-large`, revision `0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a`; weights `a9dd06ce490f139af36e9eb77dd3758b4fd07a08a73d5a1abe5ff2591e2d388e` | `config.yaml`, `models:` |
| Optimizer | Adafactor, learning rate 1e-4; gradient clipping at 1.0; FP32; 16 examples to an update; seed 42; one run per condition | `scripts/train_slog.py`; the run records |
| Analogy and control evaluation | `python -m aeh.run --benchmarks tier1 scan control --template bare --shots 1 --methods likelihood calibrated letter --batch-size 16 --seed 0`, test split. Headline rule: likelihood for the word benchmarks and the controls, calibrated likelihood for ARN and AnaloBench. Fixed on validation data before any condition was trained | `config.yaml`, `eval:` |
| SLOG evaluation | `scripts/eval_slog.py --splits test gen --batch-size 8`; greedy decoding; exact match after whitespace normalization | `aeh/slog.py` |
| Software | Python 3.13.13, torch 2.15.0+cu132, transformers 5.22.2, on one Tesla T4 | `requirements-lock.txt` |
| Data versions | The pinned revisions of the README's table | `data/MANIFEST.json` |
| Statistics | `scripts/analysis/compare_paired_runs.py`, `compare_analogy_models.py`, `full_program_report.py`, called by `16_reproduce_tables/principal_results.py` | Their checksums are in `15_results/principal/summary.json` |

## The conditions

| | Run in the study's records | Programs | Configuration | Checkpoint evaluated | Published records |
|---|---|---|---|---|---|
| **A** | Experiment `pretrained_baseline` | `aeh/run.py`, `scripts/eval_slog.py` | `config.yaml` | The released weights | Column `A_pretrained`; `15_results/records/experiments/pretrained_baseline/`; `provenance/experiments/pretrained_baseline/` |
| **B** | `SLOG_FIM_convergence_v1`, run `slog_no_fim_early_stopping`; trained 2026-11-22 | `scripts/experiments/SLOG_FIM_convergence_v1/train_with_early_stopping.py`, `run_final_eval.py`; `scripts/train_slog.py`, `scripts/train_streams.py` | The variables at the head of `run_orchestrator.sh` in the same folder | Lowest SLOG development loss, at 5,000 updates | Column `B_slog`; `15_results/records/experiments/slog_fim_convergence_v1/`; `provenance/experiments/SLOG_FIM_convergence_v1/manifest.json` |
| **C**, stage 1 | `SLOG_FIM_convergence_v1`, run `slog_interleaved_fim_early_stopping`; trained 2026-11-23 | As B | As B | (the state at 5,000 SLOG updates, from which stage 2 continues) | |
| **C**, stage 2 | `SLOG_FIM_convergence_v2`, run `interleaved_continuation_lr1e-4_seed42`; trained 2026-12-02 to 2026-12-03 | `scripts/experiments/SLOG_FIM_convergence_v2/train_v2.py`, `v2_metrics.py`, `eval_checkpoint.py` | `configs/queue.json` in the same folder, jobs `01_continuation_train`, `03_continuation_analogy_final`, `05_continuation_slog_final`; `configs/expected_hashes.json`; `configs/slog_dev_subset_ids.json` | The final one, `ckpt_S10000`; weights `eb71aa4d35e21900763484f4eeaa010a63a08f0eb92ce9aec2e37070ca9124c4` | Column `C_slog_fim_10000`; `15_results/records/experiments/slog_fim_convergence_v2/` |
| **D** | `analogy_conditions_d_e`, run `condition_d_lr1e-4_seed42`; trained 2026-12-05 | `scripts/experiments/analogy_conditions_d_e/train_interleaved.py`, `streams.py`, `cli.py`, `check_corpus_overlap.py`; evaluation with `eval_checkpoint.py` | `configs/condition_d.json`, `configs/queue.json` (jobs `00`, `01`, `03`, `10`), `configs/expected_inputs.json` | The final one, `ckpt_C01250`; weights `e204d6dd42ed2b6e6af5997604ae58bbc688c266641ddaa0d5b6d8753dfbd64e` | Column `D_analogy_fim`; `15_results/records/experiments/analogy_conditions_d_e/` |
| **E** (recorded as E1) | `analogy_conditions_d_e`, run `condition_e1_lr1e-4_seed42`; trained 2026-12-05 | As D | `configs/condition_e1.json`, `configs/queue.json` (jobs `00`, `05`, `07`, `08`), `configs/expected_inputs.json` | The final one, `ckpt_C01250`; weights `9b7e9d6ec3127ce0e318c3860bd6813a455b7d8ebe455d57a351df1eeccf7133` | Column `E1_slog_analogy_fim`; `15_results/records/experiments/analogy_conditions_d_e/` |

"Column" means the columns of that name in `15_results/records/analysis/full_program_analogy_comparison/2026-12-06_six_conditions/tables/per_question.csv`. Each evaluation record of C, D and E gives the checksum of the weights that were scored, which is that of the saved checkpoint.

**Training data.** SLOG `train.tsv` `4cd17fc7…0c04` (step 7); FIM `fim_v1_train_pilot_exheld.jsonl` `31cfedac…d80b` (step 8; the records of its construction are in `provenance/experiments/fim_v1/`); analogy corpus `train.jsonl` `b1a0b467…8b4c` (step 9; every input and output of its build is in `09_analogy_corpus/docs/training_corpus/v2/manifest.json`). The full checksums are in the READMEs of those steps.

**Entry points.** The scripts of the numbered folders were written for this repository. They issue the commands recorded above with locations under `$AEH_ROOT`; `tests/test_entry_points.py` compares them with the recorded commands, argument by argument.

## Identity of the code

- The seventeen harness files listed in `scripts/experiments/SLOG_FIM_convergence_v2/configs/expected_hashes.json` have the checksums the runs of C (stage 2), D and E verified before starting. The trainers, evaluators and configurations of those runs are identical to the code snapshots of the runs (`tests/test_recorded_runs.py`).
- For B and stage 1 of C, the scripts are the versions recovered from the training machine after the runs; no checksum was taken at launch.
- For A, the commit that produced each result file was not recorded; the settings are recorded in every result line.
- The revisions of the five datasets from which FIM was drawn were not recorded.

`config.yaml` is published unchanged because its checksum is verified. Its `slog:` batch settings and its entry `conditions: B` belong to an earlier prototype; the reported B used batches of 2 accumulated over 8 and 5,000 updates, set on the trainer's command line.

## Files changed for publication

[`edits.tsv`](edits.tsv) lists every file of the study that differs from its original, with what was done and the lines affected. The changes remove a private storage name, private paths and quoted source text; none changes what a program computes. `provenance/experiments/registry.json` is a reduced, descriptive copy of the study's experiment registry, read by the analysis programs. The files of `15_results/records/` that were reduced to remove benchmark text are listed in `15_results/records/README.md`.
