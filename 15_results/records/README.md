# Published results, without benchmark text

These files are enough to regenerate every table, interval and test of `15_results/` without a GPU and without downloading any data:

```bash
./16_reproduce_tables/run.sh
```

They are a subset of the study's result files, at the same relative paths, so that the study's analysis programs read them unchanged.

| Path | What it holds | Treatment |
|---|---|---|
| `analysis/full_program_analogy_comparison/2026-12-06_six_conditions/tables/per_question.csv` | One row for each of the 8,105 questions: identifier, benchmark, category, number of options, index of the correct option, and for each evaluated checkpoint the index chosen and whether it was correct, under each scoring rule | Unchanged |
| The same folder, `summary.json` | The settings and question alignment of that comparison, which the analysis programs read | Unchanged |
| `experiments/…/slog/{test,gen}.predictions.jsonl` | For each SLOG sentence, `id` and `match` | **Reduced.** The sentence, the gold logical form and the model's output were removed |
| `experiments/…/slog/{test,gen}.summary.json`, `{test,gen}.lf_metrics.json` | Exact match by category; relation-level metrics | Unchanged |
| `experiments/…/analogy/analogy.headline.json` | Counts by benchmark under the headline rule | Unchanged |
| `experiments/slog_fim_convergence_v2/…/S10000/eval_record.analogy.json`, `eval_record.slog.json` | Condition C: which checkpoint was evaluated, the checksum of its weights, and when | Unchanged |
| `experiments/slog_fim_convergence_v2/summary_report/continuation_record.json` | Condition C, the training record of its second stage: the restorations, the stopping policy, the validation history including held-out FIM, and the checkpoints with their checksums | **Extract** of the study's summary: the parts about this run. A private storage name replaced by `<private-bucket>` |
| `experiments/analogy_conditions_d_e/training/<run>/` | `run_summary.json`, `history.json`, `checkpoint_manifest.json` of Conditions D and E: exposure, validation history, checkpoint checksums | A private storage name replaced by `<private-bucket>` |
| `experiments/analogy_conditions_d_e/evaluations/<run>/final/eval_record.analogy.json`, `logs/queue_status.json` | Which checkpoint was evaluated and when; the timing of each job | Unchanged |
| `experiments/external_reference_gpt_6_1_sol/predictions.main.jsonl` | The external reference model: identifier, benchmark, category, number of options, correct index, chosen index, correctness | **Reduced.** The API response identifiers were removed |

No file holds a question, an option, a story, a sentence or a model's generated text. Identifiers such as `sat/test/0` name a question by its benchmark, split and position in the publisher's file. The paths inside `summary.json` and the training records are those of the study's machines.

The files with every option's score for every question (about 80 MB, with the text of the questions) are not distributed and are not needed: the statistics use only which questions each condition answered correctly.

## Names

The files keep the study's own labels, on which their checksums depend.

| Condition | Label in the records |
|---|---|
| A | `A_pretrained` |
| B | `B_slog` |
| C | `C_slog_fim_10000`; folder `S10000` of run `interleaved_continuation_lr1e-4_seed42` |
| D | `D_analogy_fim` |
| E | `E1_slog_analogy_fim`; run `condition_e1_lr1e-4_seed42` |

The per-question table and `summary.json` also carry a column `C_slog_fim`, and there is one file under `S07500`. They belong to two earlier checkpoints of the training of C (4,800 and 7,500 SLOG updates), which the study evaluated on the way. They are not conditions and enter no reported result; they remain because the study's analysis programs read these files whole.
