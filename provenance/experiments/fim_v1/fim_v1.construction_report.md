# FIM v1 construction report

Built: 2026-11-21T23:09:03Z
Examples: 12000
Seed: 42

## Sources

Official Flan Collection submixes (Data Provenance Initiative mirrors of the
google-research/FLAN v2 mixtures). Mixing rates follow Longpre et al. (2023) /
`flan/v2/run_example.py`.

| Submix | Rate | Repo | Examples | Rows scanned | Blocked rows |
|---|---:|---|---:|---:|---:|
| flan2021 | 0.40 | `DataProvenanceInitiative/flan2021_submix_original` | 4800 | 200000 | 2179 |
| t0 | 0.32 | `DataProvenanceInitiative/t0_submix_original` | 3840 | 200000 | 0 |
| niv2 | 0.20 | `DataProvenanceInitiative/niv2_submix_original` | 2400 | 200000 | 2942 |
| cot | 0.05 | `DataProvenanceInitiative/cot_submix_original` | 600 | 183848 | 0 |
| dialog | 0.03 | `DataProvenanceInitiative/dialog_submix_original` | 360 | 200000 | 0 |

## Exclusions

Task names matching PIQA, COPA/XCOPA, analogical-reasoning (NIv2 bard),
or Lake & Baroni SCAN command tasks were excluded. See `block_pattern` in the manifest.

## Checksums

- `fim_v1.jsonl` SHA-256: `2d2849bb4bc6776d9ed5153c405165eb698cae654726e4cd614b0644eb158060`
- bytes: 25988812

## Token lengths (FLAN-T5 tokenizer)

Source p50/p90/max: 230/1364/16629
Target p50/p90/max: 7/56/6863

## Unresolved concerns

- Component dataset licenses vary; see `scripts/fim/hf_license_lookup_2026-11-21.json`.
- Streaming sample is not a full epoch of each submix; FIM v1 is a fixed subset, not the full Flan Collection.
- NIv2 Lake-SCAN tasks were excluded by name; they are not AEH's Czinczoll SCAN analogy benchmark.
- Overlap audit against AEH evaluation text is a separate step (`scripts/fim/audit_fim_overlap.py`).

