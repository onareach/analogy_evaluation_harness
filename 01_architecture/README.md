# 01. Computing architecture

The machine the study ran on, and what you need in its place. There is nothing to run in this step.

## What the study used

| Part | The study | What you need |
|---|---|---|
| GPU | One NVIDIA Tesla T4, 15 GB, on a rented cloud instance (8 virtual CPUs, 32 GB of memory) | A GPU with 15 GB or more for steps 10 to 14. Peak GPU memory in training was 12.3 GB (Conditions D and E) |
| Precision | FP32 throughout | The same, for comparability |
| System | Ubuntu 24.04, Python 3.13.13 | Linux; versions in `02_environment/` |
| Working folder | One folder, `$AEH_ROOT` (default `~/aeh`): environment, data, model cache, run records, results | Any folder. Every program takes its paths from `AEH_ROOT` |
| Checkpoint disk | A separate large disk for checkpoints (3.1 GB each) | Set `AEH_SCRATCH` to a large disk, or leave it unset and checkpoints go to `$AEH_ROOT/checkpoints` |

## What each part of the procedure needs

- **Step 16** (regenerating the tables): any computer with Python 3.11 or later. No GPU, no packages.
- **Steps 2 to 9** (environment, model, data): network access and about 5 GB of free disk, 3 GB of it the model. No GPU. Step 2 needs a platform for which PyTorch 2.4 or later is available.
- **Steps 10 to 14** (evaluation and training): one GPU with 15 GB or more, and free disk as in the table below.

## Time and disk, as measured in the study

All on one Tesla T4.

| Step | Time | Disk written |
|---|---|---|
| 10. Condition A: evaluation on the analogy benchmarks and controls; on SLOG | 3.3 h; not recorded | under 1 GB |
| 11. Condition B: training; evaluation | 5.1 h; about 8 h (estimate) | about 10 GB |
| 12. Condition C, stage 1: training to 5,000 SLOG updates | 6.7 h | about 10 GB |
| 12. Condition C, stage 2: training to 10,000 SLOG updates; evaluation on the benchmarks and controls; on SLOG | about 8 h; 3.3 h; 4.8 h | 19 GB of checkpoints, and a resumable state |
| 13. Condition D: training; evaluation on the benchmarks and controls; on SLOG | 4.2 h; 3.3 h; 0.6 h | 16 GB of checkpoints, and a resumable state |
| 14. Condition E: training; evaluation on the benchmarks and controls; on SLOG | 8.7 h; 3.3 h; 4.7 h | 16 GB of checkpoints, and a resumable state |

The evaluation time of B was not recorded; the estimate is the time of the same two scoring programs on the final checkpoint of C. SLOG evaluation is slow for a model that has learned SLOG, because it writes a complete logical form for each of 21,046 sentences.

## Checkpoints

- **B and stage 1 of C** keep three folders in the run folder: `best/` (lowest development loss so far), `selected/` (a copy of `best/` made when training ends; for B, the checkpoint that is evaluated) and `resume/` (the state after the last validation; for C, the state from which stage 2 continues). Their trainer cannot continue an interrupted run.
- **Stage 2 of C, D and E** save a resumable state at regular intervals and keep named checkpoints (`ckpt_S10000`, `ckpt_C01250`, …). Started again after an interruption, the same command continues from the last saved state and records that it did so. Each kept checkpoint has a `checkpoint_meta.json` with the SHA-256 of its weights, and the evaluator refuses a checkpoint whose weights do not match it.

If your disk is not persistent, copy your checkpoints somewhere safe; the entry points do no archiving.
