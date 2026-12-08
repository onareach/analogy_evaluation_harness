# 13. Condition D: analogy corpus with FIM

Shows what training on analogy material does to analogy accuracy on benchmarks the model has never seen. D is the pretrained model fine-tuned on the analogy training corpus, with FIM interleaved, and without SLOG.

| | |
|---|---|
| Starts from | The pretrained model (step 4) |
| Training data | Analogy corpus `train.jsonl`, 9,456 examples (step 9); FIM `fim_v1_train_pilot_exheld.jsonl`, 8,522 examples (step 8) |
| Length limits, source / target | Analogy 512 / 128 tokens; FIM 512 / 256 |
| Pattern of updates | A,A,I repeated for 1,250 cycles: two analogy updates, then one FIM update |
| Updates | 2,500 analogy, 1,250 FIM; 3,750 in all |
| Optimizer | Adafactor, learning rate 1e-4 after a linear warm-up of 17 cycles; clipping at 1.0; FP32 |
| Update | 16 examples: batches of 2 accumulated over 8 |
| Seed | 42 (and 42 for the order of the analogy stream). One run |
| Stopping rule | Fixed length. No early stopping |
| Checkpoint evaluated | The last one, `ckpt_C01250` |
| Validation during training | Every 125 cycles: loss and exact match on the corpus's 1,000 validation examples, and loss on the 200 held-out FIM items. Recorded, and never used to choose anything |

No benchmark result was used to choose the checkpoint or any setting. The corpus shares no material with the evaluation benchmarks, and the trainer refuses to start unless the overlap check has passed on exactly the files it is given.

## Before you start

Steps 2, 4, 5, 8 and 9 for training; steps 6 and 7 as well for evaluation. One GPU with 15 GB or more (the peak in the study was 12.3 GB). About 25 GB of free disk.

## Commands

```bash
./13_condition_D/train.sh
./13_condition_D/evaluate.sh
```

`train.sh` issues two commands:

1. the overlap check, `scripts/experiments/analogy_conditions_d_e/check_corpus_overlap.py`, on your corpus and your list of evaluation items. It must report no prohibited match;
2. the training command recorded in `scripts/experiments/analogy_conditions_d_e/configs/condition_d.json`:

```
python scripts/experiments/analogy_conditions_d_e/train_interleaved.py \
  --run-id condition_d_lr1e-4_seed42 --out <run folder> --ckpt-dir <checkpoint folder> \
  --pattern A,A,I --cycles 1250 \
  --analogy-train <corpus train.jsonl> --analogy-val <corpus validation.jsonl> \
  --max-source-len-a 512 --max-target-len-a 128 --seed-a 42 \
  --fim <FIM file> --fim-heldout <held-out FIM file> \
  --batch-size 2 --grad-accum 8 --lr 1e-4 --warmup-cycles 17 --seed 42 \
  --val-every-cycles 125 --val-batch-size 4 --save-at-cycles 250 500 750 1000 1250 \
  --resume-every-cycles 25 --overlap-report <report of command 1> --auto-resume --max-hours 14
```

`evaluate.sh` issues the study's two evaluation commands on the final checkpoint (jobs `03_d_analogy_final` and `10_d_slog_final` of `scripts/experiments/analogy_conditions_d_e/configs/queue.json`): `scripts/experiments/SLOG_FIM_convergence_v2/eval_checkpoint.py` with `--task analogy`, then with `--task slog`. The evaluator checks the checkpoint's checksum against the one recorded when it was saved.

## Outputs

- **Run folder**, `$AEH_ROOT/models/D/condition_d_lr1e-4_seed42/`: records only (`history.json`, `updates.jsonl`, `checkpoint_manifest.json`, `run_summary.json`, `aeh_provenance.json`).
- **Checkpoints**, `$AEH_SCRATCH/D/condition_d_lr1e-4_seed42/` (default `$AEH_ROOT/checkpoints/…`): `ckpt_C00250` … `ckpt_C01250`, 3.1 GB each, and a resumable state saved every 25 cycles. Started again after an interruption, `train.sh` continues from the last saved state.
- **Evaluation**, `$AEH_ROOT/results/D/condition_d_lr1e-4_seed42/final/`: `analogy/analogy.jsonl` (8,105 questions), `slog/` and the evaluation records.

## How to verify

- Before training, without a GPU: `python -m pytest tests/test_recorded_runs.py` shows that this entry point, on your data, defines the run the study recorded. The training log then prints the same checksum on its second line: `settings sha256 1cf67ad1362ad95e0d249addb79ea7a39ab3855e011ad256f4d0fc2a43cab884`.
- The overlap check ends with `PASS`.
- `run_summary.json` should show 1,250 of 1,250 cycles, `budget_reached`, and no truncated input or target.
- In the study, analogy validation loss fell from 1.7804 to 0.6127 at cycle 500 and was 0.7321 at the end; held-out FIM loss rose from 1.0829 to 1.1747.
- Expect numbers close to the reported ones, not equal: training on a GPU is not bit-reproducible.

## Reported results

| | Correct | % | Difference from C (points) |
|---|---:|---:|---:|
| Conventional word-pair | 2,010 / 3,296 | 60.98 | +6.43 |
| Narrative | 655 / 1,255 | 52.19 | −2.15 |
| SCAN | 202 / 1,616 | 12.50 | −0.68 |
| All eight analogy benchmarks | 2,867 / 6,167 | 46.49 | +2.82 |
| Controls (PIQA, COPA) | 1,361 / 1,938 | 70.23 | −0.46 |
| SLOG test, exact match | 0 / 4,046 | 0.00 | |
| SLOG generalization, exact match | 0 / 17,000 | 0.00 | |

D was not trained on SLOG, so its SLOG score is zero by construction. Intervals and tests: `15_results/tables.md`, section 4.

## Smoke test

`AEH_SMOKE=1 ./13_condition_D/train.sh` runs 6 cycles, and `AEH_SMOKE=1 ./13_condition_D/evaluate.sh` scores four items of each benchmark; both write under `$AEH_ROOT/smoke/`.

## Time and space

Training 4.2 hours on a Tesla T4. Evaluation: analogy and controls 3.3 hours, SLOG 0.6 hours. 16 GB of checkpoints, and a resumable state.
