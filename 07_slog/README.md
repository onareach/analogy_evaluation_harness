# 07. SLOG

Downloads the SLOG semantic-parsing benchmark at the commit the study used, and checks it. SLOG is the semantic-parsing training material of Conditions B, C and E, and every condition is evaluated on it.

SLOG (Li, Weissenhorn, Kim and Koller 2023) extends COGS (Kim and Linzen 2020). Each example is an English sentence and its logical form; the task is to generate the logical form.

| File | Rows | Use in the study |
|---|---:|---|
| `data/cogs_LF/train.tsv` | 32,755 | Training (B, C, E) |
| `data/cogs_LF/dev.tsv` | 4,046 | Development loss during training; early stopping in B |
| `data/cogs_LF/test.tsv` | 4,046 | **In-distribution test**: new sentences built from the structures seen in training |
| `data/generalization_sets.zip` | 17,000 | **Generalization set**: 17 kinds of structural generalization, 1,000 sentences each |

Source: GitHub `bingzhilee/SLOG` at commit `1c55df85006d58b842520c79dcb8e1b43df2836f`. The generalization set is a password-protected archive whose password is given in the publisher's README; the harness reads it in place. See the publisher's repository for the licence. **SLOG is not distributed with this repository.**

## Conventions of the study

| | |
|---|---|
| Input | The sentence, preceded by the prefix `Translate this sentence into a logical form: ` (`config.yaml`, `slog.prefix`) |
| Target | The logical form exactly as published (the `cogs_LF` representation) |
| Length limits in training | Source 64 tokens, target 512 (`config.yaml`, `slog:`) |
| Decoding in evaluation | Greedy, batch 8, at most the longest gold form in the batch plus 32 tokens |
| **Exact match** | The generated form equals the gold form after trimming and collapsing whitespace (`aeh/slog.py`, `normalize_lf`). The principal SLOG metric |
| **Relation-level micro-F1** | Precision and recall over the relations of the logical form, insensitive to how variables are numbered (`aeh/lf_relational_metrics.py`). A supplementary metric that gives partial credit |

## Before you start

Step 2. Network access. No GPU.

## Commands

```bash
./07_slog/download.sh
```

## Outputs

`$AEH_ROOT/data/raw/slog/` (five files, 9 MB).

## How to verify

The command prints the expected and found row counts and stops if one differs. The downloader also compares the SHA-256 of the four data files with the values recorded during the study:

| File | SHA-256 |
|---|---|
| `train.tsv` | `4cd17fc70cad89bd93304bb46bf5feae10c429680783b35c0bf57bd4d4d50c04` |
| `dev.tsv` | `177128c3f64be56732a102db119139bbec33a771c485a525ea0f9f4e45926a5c` |
| `test.tsv` | `b880e0b534f0b050ec43a8d7ede3e3113311561451806f6b72063f4561d3872f` |
| `generalization_sets.zip` | `99a13618b033b9f5721107f4c163d035d92a2fee340b217a5a1f6abc63842647` |

## Time and space

Seconds; 9 MB.
