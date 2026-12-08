# 05. Analogy evaluation benchmarks

Downloads the eight analogy benchmarks from their publishers at the revisions the study used, checks them, and writes the list of every evaluation item. These 6,167 questions are what every condition is scored on. The list of items also keeps evaluation material out of the analogy training corpus (step 9).

## The benchmarks

All are multiple-choice. "Evaluated" is the number of questions in the principal evaluation.

| Benchmark | Kind | Evaluated | Left out of the evaluation | Source and pinned revision |
|---|---|---:|---|---|
| SAT | Word pairs | 337 | Validation split (37), used for prompt selection | Hugging Face `relbert/analogy_questions` @ `d607d2b6dbe4` |
| U2 | Word pairs | 228 | Validation split (24), likewise | the same |
| U4 | Word pairs | 432 | Validation split (48), likewise | the same |
| Google | Word pairs | 500 | Validation split (50), likewise | the same |
| BATS | Word pairs | 1,799 | Validation split (199), likewise | the same |
| SCAN | Word pairs across domains (science and metaphor) | 1,616 | Validation split (178), not used | the same, with two files for its categories: Hugging Face `relbert/scientific_and_creative_analogy` @ `6c1379cb6e15` and GitHub `taczin/SCAN_analogies` @ `91cb1ef11817` |
| ARN | Short narratives | 975 | A development slice of 120 of the 1,095 released items, used for prompt selection | Zenodo record 11044026 (no revision; one file) |
| AnaloBench | Short stories (task 1, one-sentence stories, the 340 human-written items) | 280 | A development slice of 60, used for prompt selection | Hugging Face `jhu-clsp/AnaloBench` @ `58c09414e35f` |
| **Total** | | **6,167** | | |

Groups used in the tables: conventional word-pair (SAT, U2, U4, Google, BATS; 3,296), narrative (ARN, AnaloBench; 1,255) and SCAN (1,616).

The development slices are fixed lists of item identifiers in `data/dev_slices.json`. The prompt settings were chosen on the validation splits and development slices before any condition was trained; none of those items is in the 6,167.

The downloader also fetches **E-KAR** (`jiangjiechen/ekar_english` @ `a4aa3ae597a4`). The study did not evaluate on it, but its test and validation items are in the list of evaluation items so that the analogy corpus, which draws on E-KAR's training split, excludes them.

Licences are the publishers' and differ from benchmark to benchmark; see `NOTICE.md`. **No benchmark file is distributed with this repository.**

## Before you start

Step 2. Network access. No GPU.

## Commands

```bash
./05_analogy_benchmarks/download.sh
./05_analogy_benchmarks/verify.sh
```

## Outputs

- `$AEH_ROOT/data/raw/{relbert,analobench,arn,scan_original,scan_mappings,ekar}/` and `$AEH_ROOT/data/raw/MANIFEST.json`, about 8 MB.
- `results/analysis/eval_item_manifest/aeh_eval_items.jsonl` inside the repository, in a folder Git ignores: one line for each of 9,723 items (the 6,167 evaluated, the 538 used for prompt selection, and 3,018 loadable but not evaluated). It contains benchmark text and must not be committed or redistributed.

## How to verify

- `download.sh` prints a table of every file with the expected and found number of rows, and stops if one differs. It pins each Hugging Face source to the study's revision by first copying the study's manifest (`data/MANIFEST.json`) to `$AEH_ROOT/data/raw/`.
- `verify.sh` ends with `ok: 9723 items, sha256 24c321e0…a76f`. The list records each item's stem, options and answer as the harness scores them, so an equal checksum means the benchmarks on your machine are the study's, item for item.

## Time and space

Under a minute; about 8 MB.
