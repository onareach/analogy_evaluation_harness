# 10. Condition A: the pretrained model

The reference point of the study: FLAN-T5-large exactly as released, with no fine-tuning. Every other condition starts from this model, and every comparison "against the pretrained model" is against A.

| | |
|---|---|
| Model | `google/flan-t5-large` at revision `0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a` (step 4) |
| Training | None. There is no `train.sh` in this folder |
| Evaluation data | The eight analogy benchmarks (6,167 questions), PIQA and COPA (1,938), SLOG test (4,046) and generalization (17,000) |
| Evaluation settings | The frozen settings of `config.yaml`, `eval:`: template `bare`, one demonstration, three scoring rules, seed 0. SLOG: greedy decoding, batch 8 |

## Before you start

Steps 2, 4, 5, 6 and 7. One GPU with 15 GB or more.

## Command

```bash
./10_condition_A/evaluate.sh
```

It runs four commands, the ones the study ran:

1. `python -m aeh.run --model large --benchmarks tier1 control --split test` : SAT, U2, U4, Google, BATS, ARN, AnaloBench, PIQA, COPA;
2. `python -m aeh.run --model large --benchmarks scan --split test` : SCAN;
3. `python scripts/eval_slog.py --model large --splits test gen --batch-size 8` : SLOG;
4. `python scripts/analysis/evaluate_lf_relations.py …` : relation-level metrics of the SLOG outputs (no GPU).

An interrupted run of 1 or 2 continues where it stopped when the script is started again.

## Outputs

Under `$AEH_ROOT/results/A/`:

| File | What it holds |
|---|---|
| `large.jsonl` | One line for each of 6,489 questions: every option's score under each rule, the choice, correctness, and the settings |
| `scan_large.jsonl` | The same for the 1,616 SCAN questions |
| `slog/{test,gen}.predictions.jsonl`, `slog/{test,gen}.summary.json` | Generated logical forms and exact match by category |
| `lf_relational_metrics/pretrained_slog_zero_shot/` | Relation-level metrics |

These files contain benchmark text. Do not redistribute them.

## How to verify

```bash
python -m aeh.report $AEH_ROOT/results/A/large.jsonl --by benchmark
```

Evaluation is deterministic for given weights and settings; with other versions of torch or transformers than the study's, small differences from the reported counts are possible.

## Reported results

| | Correct | % |
|---|---:|---:|
| Conventional word-pair (SAT, U2, U4, Google, BATS) | 1,908 / 3,296 | 57.89 |
| Narrative (ARN, AnaloBench) | 668 / 1,255 | 53.23 |
| SCAN | 241 / 1,616 | 14.91 |
| All eight analogy benchmarks | 2,817 / 6,167 | 45.68 |
| Controls (PIQA, COPA) | 1,380 / 1,938 | 71.21 |
| SLOG test, exact match | 0 / 4,046 | 0.00 |
| SLOG generalization, exact match | 0 / 17,000 | 0.00 |

The pretrained model was never trained to produce SLOG's logical forms, so its SLOG score is zero by construction. Complete tables: `15_results/tables.md`.

## Smoke test

`AEH_SMOKE=1 ./10_condition_A/evaluate.sh` scores four items of each benchmark and writes under `$AEH_ROOT/smoke/`. Its numbers mean nothing.

## Time and space

About 3.3 hours for commands 1 and 2 on a Tesla T4. The time of command 3 was not recorded; the pretrained model generates long outputs on SLOG, so allow several hours. Results take under 1 GB.
