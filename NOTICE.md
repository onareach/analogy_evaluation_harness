# What the licence of this repository covers

The MIT licence in [`LICENSE`](LICENSE) covers the software and documents that the author wrote for this study: the code under `aeh/`, `scripts/`, `09_analogy_corpus/`, `tests/` and the numbered folders, the configuration files, the documents of the numbered folders, and the results under `15_results/`.

It does **not** extend to anything below. Each keeps the terms of its own publisher, and using this repository does not grant any right to them.

## Third-party code included in this repository

| Files | Origin | Licence |
|---|---|---|
| `scripts/fim/flan_v2_pinned/` (templates, task configurations, mixtures, README) | Google's FLAN repository, "The Flan Collection" | Apache-2.0; the licence text is `scripts/fim/flan_v2_pinned/LICENSE` |

## Material this repository uses and does not include

| Material | Terms |
|---|---|
| Model weights of `google/flan-t5-large` | The publisher's (Apache-2.0 per the model card) |
| The evaluation benchmarks and control sets: SAT, U2, U4, Google, BATS, SCAN, ARN, AnaloBench, PIQA, COPA | Each publisher's. See the table in `README.md` and `data/MANIFEST.json` |
| SLOG and COGS | The publishers' |
| The datasets from which the FLAN instruction mixture is drawn | They vary: `scripts/fim/hf_license_lookup_2026-11-21.json` |
| The sources of the analogy corpus: AnalogyKB, StoryAnalogy, ProPara-Logy (ParallelPARC), E-KAR | `09_analogy_corpus/docs/sources.md`. AnalogyKB states no licence |
| Anything a reader builds from these with the scripts here (the analogy corpus, the FIM files, the list of evaluation items, model checkpoints) | Derived from the material above and subject to its terms. The MIT licence of the scripts does not make the outputs redistributable |

## Records derived from third-party material

Some records in this repository describe third-party material without reproducing its text:

- `09_analogy_corpus/docs/training_corpus/` holds identifiers, checksums, counts, and the accept or reject decision recorded for each candidate training example. It holds no source text and no judgment reasons.
- `15_results/records/` holds, for each evaluation question, its identifier, benchmark, category, number of options, the index of the correct option, the index a model chose, and whether that was correct. It holds no question text.
- `08_fim/ids/` holds identifiers that are hashes of content, and token counts.
- `data/MANIFEST.json`, `data/dev_slices.json` and `09_analogy_corpus/docs/retained_source_files.sha256` hold file names, checksums, counts and item identifiers.

The statements about licences in this repository are the author's reading of each publisher's documents on the dates given. They are not legal advice.
