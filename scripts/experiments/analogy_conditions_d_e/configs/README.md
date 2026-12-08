# Configurations of Conditions D and E1

`condition_d.json` and `condition_e1.json` each hold one training run.

| Key | Meaning |
|---|---|
| `settings` | The values that define the run, for reading. |
| `cmd` | The command line of `train_interleaved.py`, one list item per word, in the style of `SLOG_FIM_convergence_v2/configs/queue.json`. This is what is run. |
| `defaults_not_on_the_command_line` | Values the trainer takes from its defaults or from `config.yaml`. |

`tests/test_streams.py` checks that `cmd` parses and agrees with `settings`.

## How `settings` maps to the command line

Each key is the argument of the same name with `_` written as `-`: `warmup_cycles` is `--warmup-cycles 17`, `save_at_cycles` is `--save-at-cycles 250 500 750 1000 1250`, and so on. `budget` is not an argument; it follows from `pattern` and `cycles` and is there to be checked.

## Placeholders

Words in braces are filled in when the command is run by `run_queue.py` of this folder (`str.format` with its `VARS`). `queue.json` holds the two commands again, with the evaluation and archiving jobs around them; a test checks that they are the same commands.

| Placeholder | Meaning | v2 value, where there is one |
|---|---|---|
| `{PY}` | Python of the training environment | `~/aeh/env/bin/python` |
| `{DE}` | This folder's parent, `scripts/experiments/analogy_conditions_d_e` | |
| `{MODELS}` | Folder for run logs | `~/aeh/models/analogy_conditions_d_e` |
| `{CKPT}` | Folder for checkpoints (large disk) | `/opt/dlami/nvme/aeh/analogy_conditions_d_e` |
| `{ANALOGY_TRAIN}` | Analogy corpus, training file (JSON Lines) | `~/aeh/data/analogy_corpus/v1/train.jsonl` |
| `{ANALOGY_VAL}` | Analogy corpus, validation file | `~/aeh/data/analogy_corpus/v1/validation.jsonl` |
| `{OVERLAP_REPORT}` | JSON report of the overlap check for exactly those two files | `~/aeh/logs/analogy_conditions_d_e/overlap_report.json`, written by the queue's first job |
| `{SLOG_TRAIN}` | SLOG training file (E1 only) | `~/aeh/data/raw/slog/data/cogs_LF/train.tsv` |
| `{SLOG_DEV}` | SLOG development file (E1 only) | `~/aeh/data/raw/slog/data/cogs_LF/dev.tsv` |
| `{SUBSET}` | Development-subset ids (E1 only) | `scripts/experiments/SLOG_FIM_convergence_v2/configs/slog_dev_subset_ids.json` |
| `{FIM_TRAIN}` | FIM training file | `~/aeh/data/fim/v1/fim_v1_train_pilot_exheld.jsonl` |
| `{FIM_HELDOUT}` | FIM held-out items | `~/aeh/data/fim/v1/pilot_eval/instr_heldout.jsonl` |
| `{S3}` | S3 prefix of this experiment; kept checkpoints go to `{S3}/models/<run id>/` | `s3://<bucket>/experiments/analogy_conditions_d_e` |

Leave out `--s3-prefix {S3}` to keep checkpoints on the local disk only.

## The two runs differ only in these arguments

| | D | E1 |
|---|---|---|
| `--run-id`, `--out`, `--ckpt-dir` | `condition_d_lr1e-4_seed42` | `condition_e1_lr1e-4_seed42` |
| `--pattern` | `A,A,I` | `S,S,A,S,S,A,I` |
| SLOG files, `--slog-val-every-cycles 250` | absent | present |
| `--max-hours` | 14 | 24 |

`--max-hours` is a guard, not a budget: a run stopped by it saves its state, exits with code 10 and continues when the same command is run again.

## The corpus and the queue

`expected_inputs.json` holds the checksums and line counts of the two corpus files and of the evaluation-item manifest. The queue does not start if a file on the training machine differs.

`queue.json` is the whole programme, in order: the overlap check; condition D (training, logs to S3, analogy evaluation); condition E1 (training, logs to S3, analogy evaluation, SLOG evaluation); SLOG evaluation of D last. In the study it was started by a launch script on the training machine, which is not part of this repository.

