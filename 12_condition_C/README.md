# 12. Condition C: SLOG with FIM

Shows whether interleaving instruction-following data (FIM) with semantic-parsing training protects analogy accuracy. C is B's training data with one FIM update after every four SLOG updates.

**Condition C is the model after 10,000 SLOG updates of that training, evaluated at its final checkpoint.** The training was done in two stages, the second restoring the saved state of the first:

```bash
./12_condition_C/train.sh       # stage 1: from the pretrained model to 5,000 SLOG updates
./12_condition_C/continue.sh    # stage 2: restore that state, continue to 10,000
./12_condition_C/evaluate.sh    # evaluate the final checkpoint
```

## The training

| | Stage 1 | Stage 2 |
|---|---|---|
| Starts from | The pretrained model (step 4) | The state of stage 1 after 5,000 SLOG updates: weights, optimizer, schedule, random-number states and positions in both data streams |
| Training data | SLOG `train.tsv`, 32,755 sentences; FIM `fim_v1_train_pilot_exheld.jsonl`, 8,522 examples (step 8) | The same |
| Length limits, source / target | SLOG 64 / 512 tokens; FIM 512 / 256 | The same |
| Pattern of updates | S,S,S,S,I repeated: four SLOG updates, then one FIM update | The same, continued without a break in the pattern |
| Optimizer | Adafactor, learning rate 1e-4 after a linear warm-up of 50 updates; clipping at 1.0; FP32 | The same optimizer state, carried over |
| Update, seed | 16 examples (2 × 8); seed 42 | The same |
| Ends | At 5,000 SLOG updates. Early stopping on SLOG development loss was in force (a check every 200 SLOG updates, patience 5, minimum relative improvement 0.001) and did not trigger | At 10,000 SLOG updates, a fixed length. The early-stopping rule is computed and recorded and not enforced |
| Leaves | `resume/`: the complete state at 5,000 SLOG updates | Checkpoints at 6,000, 7,000, 7,500, 8,000, 9,000 and 10,000 SLOG updates |
| Updates at the end, SLOG / FIM | 5,000 / 1,249 | **10,000 / 2,499** (12,499 in all) |

The checkpoint of Condition C is the last one, `ckpt_S10000`: the end of the training, not the checkpoint with the lowest development loss. Condition C therefore has twice the SLOG training of Conditions B and E (5,000 SLOG updates each).

## Before you start

Steps 2, 4, 7 and 8 for training; steps 5 and 6 as well for evaluation. One GPU with 15 GB or more. Free disk: about 10 GB for stage 1 and 25 GB for stage 2.

## What the commands run

**`train.sh`** issues the command the study ran on 2026-11-23: B's command with `--schedule interleaved` and `--fim <FIM file>`.

**`continue.sh`** issues the command of the study's continuation (job `01_continuation_train` of `scripts/experiments/SLOG_FIM_convergence_v2/configs/queue.json`):

```
python scripts/experiments/SLOG_FIM_convergence_v2/train_v2.py --schedule interleaved \
  --run-id interleaved_continuation_lr1e-4_seed42 --out <run folder> --ckpt-dir <checkpoint folder> \
  --semantic-train <SLOG train.tsv> --semantic-dev <SLOG dev.tsv> --fim <FIM file> \
  --batch-size 2 --grad-accum 8 --val-every 200 --patience 5 --min-rel-improve 0.001 --val-batch-size 4 \
  --dev-subset-ids scripts/experiments/SLOG_FIM_convergence_v2/configs/slog_dev_subset_ids.json \
  --fim-heldout <held-out FIM file> --auto-resume --seed 42 --lr 1e-4 \
  --max-semantic-updates 10000 --max-hours 36 \
  --resume-from <stage 1>/resume --resume-weights-sha256 <…> --resume-state-sha256 <…> \
  --parent-run SLOG_FIM_convergence_v1/slog_interleaved_fim_early_stopping \
  --save-at 6000 7000 7500 8000 9000 10000 --extra-val-at 5000 6000 7000 7500 8000 9000 10000 \
  --no-early-stop --policy-note "…"
```

**`evaluate.sh`** issues the two commands of the study's evaluation of the final checkpoint (jobs `03_continuation_analogy_final` and `05_continuation_slog_final` of the same file): the checkpoint evaluator `scripts/experiments/SLOG_FIM_convergence_v2/eval_checkpoint.py` with `--which final`, first `--task analogy` (the eight analogy benchmarks and the two controls), then `--task slog` (test and generalization). The evaluator records the checksum of the weights it scored.

## The restoration

Before it makes any update, the stage-2 trainer:

1. compares the SHA-256 of the two files of `resume/` (`model.safetensors`, `training_state.pt`) with the two checksums it is given, and stops if either differs;
2. restores the weights, the optimizer state, the learning-rate schedule, the random-number states and the positions in the SLOG and FIM streams;
3. recomputes the SLOG development loss and stops unless it reproduces the loss stage 1 recorded.

It writes what it found to `restore_report.json` in the run folder.

The study's own stage-1 state is not distributed, so `continue.sh` computes the two checksums from **your** stage 1. Your stage 2 therefore continues your stage 1, which is close to the study's but not identical to it. If you do hold the study's state, set `PARENT_RESUME`, `RESUME_WEIGHTS_SHA256` and `RESUME_STATE_SHA256` (see the head of `continue.sh`).

In the study, stage 2 itself was stopped once, immediately after saving its state at 6,000 SLOG updates, and started again from that state with early stopping no longer enforced; no update was lost or repeated. `continue.sh` runs stage 2 as one process with the same sequence of updates. The record is in `15_results/tables.md`, section 7.1.

## Outputs

- **Stage 1:** `$AEH_ROOT/models/C/slog_interleaved_fim_early_stopping/`: `best/`, `selected/`, `resume/` (3.1 GB each). Stage 2 uses `resume/` only. The stage-1 trainer cannot continue an interrupted run; delete the folder and start again.
- **Stage 2:** `$AEH_ROOT/models/C/interleaved_continuation_lr1e-4_seed42/` holds the records (`history.json`, `restore_report.json`, `checkpoint_manifest.json`, `run_summary.json`). The checkpoints `ckpt_S06000` … `ckpt_S10000` and the resumable state go to `$AEH_SCRATCH/C/interleaved_continuation_lr1e-4_seed42/` (default `$AEH_ROOT/checkpoints/…`). Started again after an interruption, `continue.sh` continues from the last saved state.
- **Evaluation:** `$AEH_ROOT/results/C/interleaved_continuation_lr1e-4_seed42/S10000/`: `analogy/analogy.jsonl`, `slog/`, and two evaluation records naming the checkpoint and the checksum of its weights.

## How to verify

- `restore_report.json` lists every check of the restoration as passed.
- `checkpoint_manifest.json` lists the six checkpoints with their checksums, and `run_summary.json` gives 10,000 SLOG updates and 2,499 FIM updates.
- The checksum in the two evaluation records is that of `ckpt_S10000/model.safetensors`.
- SLOG test exact match should be about 98%. Expect numbers close to the reported ones, not equal.

## Reported results

Condition C, correct answers and per cent.

| | C |
|---|---:|
| Conventional word-pair (n 3,296) | 1,798 (54.55) |
| Narrative (n 1,255) | 682 (54.34) |
| SCAN (n 1,616) | 213 (13.18) |
| All eight analogy benchmarks (n 6,167) | 2,693 (43.67) |
| Controls (n 1,938) | 1,370 (70.69) |
| SLOG test, exact match (n 4,046) | 3,983 (98.44) |
| SLOG generalization, exact match (n 17,000) | 4,652 (27.36) |

Complete tables, intervals and tests: `15_results/tables.md`.

## Smoke test

With `AEH_SMOKE=1`, `train.sh` trains for 8 SLOG updates, `continue.sh` restores that state and continues to 16, keeping checkpoints at 12 and 16, and `evaluate.sh` scores four items of each benchmark at the final checkpoint. Everything is written under `$AEH_ROOT/smoke/`.

## Time and space

Stage 1: 6.7 hours of training on a Tesla T4. Stage 2: about 8 hours. Evaluation of the final checkpoint: about 8 hours. Disk: about 10 GB for stage 1; 19 GB of checkpoints and a resumable state for stage 2.
