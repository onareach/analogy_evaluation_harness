# 11. Condition B: SLOG only

Shows what fine-tuning on formal semantic parsing alone does to analogy accuracy. B is the pretrained model fine-tuned on SLOG and nothing else.

| | |
|---|---|
| Starts from | The pretrained model (step 4) |
| Training data | SLOG `train.tsv`, 32,755 sentences (step 7). Length limits: source 64 tokens, target 512 |
| Objective | Teacher-forced cross-entropy on the logical form |
| Pattern of updates | SLOG only |
| Optimizer | Adafactor, learning rate 1e-4 after a linear warm-up of 50 updates; gradient clipping at 1.0; FP32 |
| Update | 16 examples: batches of 2 accumulated over 8 |
| Seed | 42. One run |
| Stopping rule | Early stopping on SLOG development loss (all 4,046 rows of `dev.tsv`): a check every 200 updates, patience 5, minimum relative improvement 0.001, at most 5,000 updates. In the study the rule did not trigger and training ended at 5,000 |
| Checkpoint evaluated | `selected/`: the checkpoint with the lowest development loss. In the study this was the one at 5,000 updates (loss 0.000603) |

No benchmark result was used to choose the checkpoint or any setting.

## Before you start

Steps 2, 4 and 7 for training; steps 5, 6 and 8 as well for evaluation (the evaluation includes the held-out FIM items). One GPU with 15 GB or more; about 10 GB of free disk.

## Commands

```bash
./11_condition_B/train.sh
./11_condition_B/evaluate.sh
```

`train.sh` issues one command, the one the study ran on 2026-11-22:

```
python scripts/experiments/SLOG_FIM_convergence_v1/train_with_early_stopping.py \
  --schedule S_only --run-id slog_no_fim_early_stopping --out $AEH_ROOT/models/B/slog_no_fim_early_stopping \
  --semantic-train <SLOG train.tsv> --semantic-dev <SLOG dev.tsv> --seed 42 \
  --batch-size 2 --grad-accum 8 --val-every 200 --patience 5 --min-rel-improve 0.001 \
  --max-semantic-updates 5000 --val-batch-size 4 --max-hours 36
```

`evaluate.sh` issues the study's evaluation command on `selected/`:

```
python scripts/experiments/SLOG_FIM_convergence_v1/run_final_eval.py \
  --model <run folder>/selected --run-id slog_no_fim_early_stopping --out-root $AEH_ROOT/results/B --batch-size 8
```

which runs SLOG test and generalization, the 200 held-out FIM items, and the eight analogy benchmarks with the two controls.

## Outputs

- **Training:** `$AEH_ROOT/models/B/slog_no_fim_early_stopping/` holds `best/` (lowest development loss so far), `selected/` (a copy of `best/` made when training ends) and `resume/`, each 3.1 GB, with `history.json` and `aeh_provenance.json`. **This trainer cannot continue an interrupted run.** If it is interrupted, delete the run folder and start again.
- **Evaluation:** `$AEH_ROOT/results/B/slog_no_fim_early_stopping/`: `slog/`, `instruction/`, `analogy/analogy.jsonl` (one line for each of 8,105 questions) and `final_eval_bundle.json`. Steps already finished are not repeated when the script is started again.

## How to verify

- Training ends by writing `selected/` and `aeh_provenance.json`, which records the data checksums, the settings and the update counts.
- Development loss should fall to the order of 0.001 or below and SLOG test exact match should be near 98%.
- Training on a GPU is not bit-reproducible: expect numbers close to the reported ones, not equal.

## Reported results

| | Correct | % | Difference from A (points) |
|---|---:|---:|---:|
| Conventional word-pair | 1,680 / 3,296 | 50.97 | −6.92 |
| Narrative | 570 / 1,255 | 45.42 | −7.81 |
| SCAN | 219 / 1,616 | 13.55 | −1.36 |
| All eight analogy benchmarks | 2,469 / 6,167 | 40.04 | −5.64 |
| Controls (PIQA, COPA) | 1,277 / 1,938 | 65.89 | −5.31 |
| SLOG test, exact match | 3,964 / 4,046 | 97.97 | |
| SLOG generalization, exact match | 4,610 / 17,000 | 27.12 | |

Intervals and tests: `15_results/tables.md`, section 4.

## Smoke test

`AEH_SMOKE=1 ./11_condition_B/train.sh` trains for 8 updates with a validation every 4, and `AEH_SMOKE=1 ./11_condition_B/evaluate.sh` scores four items of each benchmark; both write under `$AEH_ROOT/smoke/`.

## Time and space

Training 5.1 hours on a Tesla T4. The time of the evaluation was not recorded; allow about 8 hours. About 10 GB for the run folder.
