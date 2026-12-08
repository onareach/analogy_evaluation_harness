# 14. Condition E: SLOG, analogy corpus and FIM

Shows whether semantic-parsing training and analogy training can be combined: whether a model can learn SLOG, as B and C do, and still gain on analogy, as D does. E interleaves all three kinds of training data.

> **A note on the name.** Condition E is recorded in the study's files as **E1**: the run identifier (`condition_e1_lr1e-4_seed42`), the configuration file (`condition_e1.json`), the queue jobs and the column labels in the data files (`E1_slog_analogy_fim`) keep that name, because checksums depend on it.

| | |
|---|---|
| Starts from | The pretrained model (step 4) |
| Training data | SLOG `train.tsv`, 32,755 sentences (step 7); analogy corpus `train.jsonl`, 9,456 examples (step 9); FIM `fim_v1_train_pilot_exheld.jsonl`, 8,522 examples (step 8) |
| Length limits, source / target | SLOG 64 / 512 tokens; analogy 512 / 128; FIM 512 / 256 |
| Pattern of updates | S,S,A,S,S,A,I repeated for 1,250 cycles: in each cycle four SLOG updates, two analogy updates and one FIM update |
| Updates | 5,000 SLOG, 2,500 analogy, 1,250 FIM; 8,750 in all |
| Optimizer | Adafactor, learning rate 1e-4 after a linear warm-up of 17 cycles; clipping at 1.0; FP32 |
| Update | 16 examples: batches of 2 accumulated over 8 |
| Seed | 42 (and 42 for the order of the analogy stream). One run |
| Stopping rule | Fixed length. No early stopping |
| Checkpoint evaluated | The last one, `ckpt_C01250` |
| Validation during training | Every 125 cycles: analogy validation and held-out FIM, as in D. Every 250 cycles: SLOG development loss. Recorded, and never used to choose anything |

No benchmark result was used to choose the checkpoint or any setting.

**How E relates to D.** E received the same analogy batches and the same FIM batches as D, in the same order (`scripts/experiments/analogy_conditions_d_e/compare_exposure.py` checks this on the two runs' update records). E differs from D in more than "SLOG added": it has 5,000 more updates in total, and FIM is one update in seven instead of one in three.

## Before you start

Steps 2, 4, 5, 7, 8 and 9 for training; step 6 as well for evaluation. One GPU with 15 GB or more (the peak in the study was 12.3 GB). About 25 GB of free disk.

## Commands

```bash
./14_condition_E/train.sh
./14_condition_E/evaluate.sh
```

`train.sh` issues two commands:

1. the overlap check on your corpus and your list of evaluation items, as in D;
2. the training command recorded in `scripts/experiments/analogy_conditions_d_e/configs/condition_e1.json`:

```
python scripts/experiments/analogy_conditions_d_e/train_interleaved.py \
  --run-id condition_e1_lr1e-4_seed42 --out <run folder> --ckpt-dir <checkpoint folder> \
  --pattern S,S,A,S,S,A,I --cycles 1250 \
  --analogy-train <corpus train.jsonl> --analogy-val <corpus validation.jsonl> \
  --max-source-len-a 512 --max-target-len-a 128 --seed-a 42 \
  --semantic-train <SLOG train.tsv> --semantic-dev <SLOG dev.tsv> \
  --dev-subset-ids scripts/experiments/SLOG_FIM_convergence_v2/configs/slog_dev_subset_ids.json \
  --fim <FIM file> --fim-heldout <held-out FIM file> \
  --batch-size 2 --grad-accum 8 --lr 1e-4 --warmup-cycles 17 --seed 42 \
  --val-every-cycles 125 --slog-val-every-cycles 250 --val-batch-size 4 \
  --save-at-cycles 250 500 750 1000 1250 --resume-every-cycles 25 \
  --overlap-report <report of command 1> --auto-resume --max-hours 24
```

`evaluate.sh` issues the study's two evaluation commands on the final checkpoint (jobs `07_e1_analogy_final` and `08_e1_slog_final` of `scripts/experiments/analogy_conditions_d_e/configs/queue.json`): `scripts/experiments/SLOG_FIM_convergence_v2/eval_checkpoint.py` with `--task analogy`, then with `--task slog`.

## Outputs

- **Run folder**, `$AEH_ROOT/models/E/condition_e1_lr1e-4_seed42/`: records only (`history.json`, `updates.jsonl`, `checkpoint_manifest.json`, `run_summary.json`, `aeh_provenance.json`).
- **Checkpoints**, `$AEH_SCRATCH/E/condition_e1_lr1e-4_seed42/` (default `$AEH_ROOT/checkpoints/…`): `ckpt_C00250` … `ckpt_C01250`, 3.1 GB each, and a resumable state saved every 25 cycles. Started again after an interruption, `train.sh` continues from the last saved state.
- **Evaluation**, `$AEH_ROOT/results/E/condition_e1_lr1e-4_seed42/final/`: `analogy/analogy.jsonl` (8,105 questions), `slog/` and the evaluation records.

## How to verify

- Before training, without a GPU: `python -m pytest tests/test_recorded_runs.py` shows that this entry point, on your data, defines the run the study recorded. The training log then prints the same checksum on its second line: `settings sha256 d74712835aa696d0f61aaf988a642ec61a12d08639416ab41cf0f73999ec40dc`.
- The overlap check ends with `PASS`.
- `run_summary.json` should show 1,250 of 1,250 cycles, `budget_reached`, and no truncated input or target.
- In the study, analogy validation loss fell from 1.7804 to 0.6226 at cycle 375 and was 0.7594 at the end; held-out FIM loss rose from 1.0829 to 1.1745; SLOG development loss fell from 2.1357 to 0.0011.
- SLOG test exact match should be about 97%.
- Expect numbers close to the reported ones, not equal: training on a GPU is not bit-reproducible.

## Reported results

| | Correct | % | Difference from C (points) |
|---|---:|---:|---:|
| Conventional word-pair | 2,114 / 3,296 | 64.14 | +9.59 |
| Narrative | 630 / 1,255 | 50.20 | −4.14 |
| SCAN | 222 / 1,616 | 13.74 | +0.56 |
| All eight analogy benchmarks | 2,966 / 6,167 | 48.09 | +4.43 |
| Controls (PIQA, COPA) | 1,351 / 1,938 | 69.71 | −0.98 |
| SLOG test, exact match | 3,922 / 4,046 | 96.94 | |
| SLOG generalization, exact match | 4,055 / 17,000 | 23.85 | |

Intervals and tests: `15_results/tables.md`, section 4.

## Smoke test

`AEH_SMOKE=1 ./14_condition_E/train.sh` runs 6 cycles of the three-stream pattern, and `AEH_SMOKE=1 ./14_condition_E/evaluate.sh` scores four items of each benchmark; both write under `$AEH_ROOT/smoke/`.

## Time and space

Training 8.7 hours on a Tesla T4. Evaluation: analogy and controls 3.3 hours, SLOG 4.7 hours. 16 GB of checkpoints, and a resumable state.
