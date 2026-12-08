# 06. PIQA and COPA: the control sets

Downloads two multiple-choice sets that are not analogy benchmarks, and checks them. A change in analogy accuracy after fine-tuning means little if accuracy on everything else moved the same way, so the controls are scored with the same harness, in the same run, as the analogy benchmarks.

| Set | Questions | Role | Source |
|---|---:|---|---|
| PIQA (Bisk et al. 2020) | 1,838 | **The control.** Two-choice questions about everyday physical knowledge | The development split with its labels, from the publisher's storage (`storage.googleapis.com/ai2-mosaic/public/physicaliqa`). There is no revision to pin |
| COPA (Roemmele et al. 2011) | 100 | **A secondary diagnostic.** Choosing a cause or an effect is itself a judgment about a relation | The validation split of the SuperGLUE packaging, Hugging Face `aps/super_glue` @ `3de24cf8022e` |
| **Total** | **1,938** | | |

Only these splits have public labels. The two sets are reported together as "Controls (PIQA, COPA)" and separately by benchmark. Licences: `NOTICE.md`. **Neither set is distributed with this repository.**

## Before you start

Step 2. Network access. No GPU.

## Commands

```bash
./06_piqa_copa/download.sh
```

## Outputs

`$AEH_ROOT/data/raw/piqa/{dev.jsonl,dev-labels.lst}` and `$AEH_ROOT/data/raw/copa/copa/validation-00000-of-00001.parquet`; under 1 MB.

## How to verify

The command prints the expected and found row counts (PIQA 1,838 questions and 1,838 labels; COPA 100) and stops if one differs. COPA is pinned to the study's revision in the same way as the benchmarks of step 5. PIQA cannot be pinned; if its publisher changes the file, the row count or the scores of Condition A will show it.

## Time and space

Seconds; under 1 MB.
