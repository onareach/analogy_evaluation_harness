# 08. FIM: the instruction-following training data

Builds FIM, a 12,000-example sample of the FLAN Collection, and selects from it the files the training runs used.

FLAN-T5 was trained to follow instructions. Fine-tuning on one narrow task can erase that ability, and the analogy benchmarks are posed as instructions. Conditions C, D and E therefore interleave FIM updates with their other updates. Condition B, which has no FIM stream, is the comparison.

## What FIM is

- **Source.** The five submixes of the FLAN Collection as published by the Data Provenance Initiative on the Hugging Face Hub (`DataProvenanceInitiative/{flan2021,t0,niv2,cot,dialog}_submix_original`), sampled at the mixing rates of Longpre et al. (2023): 40%, 32%, 20%, 5% and 3%.
- **Exclusions.** Tasks that collide with the evaluation are never sampled: PIQA, COPA, any analogy task, and the command tasks named SCAN in Natural Instructions (`BLOCK_TASK` in `scripts/fim/build_fim_v1.py`). An audit then looks for text shared with the evaluation benchmarks.
- **Selection by length.** An example is kept if its input has at most 512 tokens and its target at most 256, counted with the FLAN-T5-large tokenizer. 8,722 of the 12,000 pass.
- **Held-out examples.** 200 of the 8,722 are kept out of training and used to watch instruction-following during the training of C, D and E and in the evaluation of B.

| File under `$AEH_ROOT/data/fim/v1/` | Examples | SHA-256 in the study |
|---|---:|---|
| `fim_v1.jsonl` | 12,000 | `2d2849bb4bc6776d9ed5153c405165eb698cae654726e4cd614b0644eb158060` |
| `fim_v1_train_pilot.jsonl` | 8,722 | `e9c327500457bdc057eb247f769bd6996821db3b79fe77bd2ba1a2e2493a1f38` |
| `fim_v1_train_pilot_exheld.jsonl` (what C, D and E trained on) | 8,522 | `31cfedacc1dc4acd7d5bfc34c820f7b7e2141a094508b7f4b419afb33937d80b` |
| `pilot_eval/instr_heldout.jsonl` | 200 | `1c44bf779f2374f0633ee71a041522c3c10868147c59288ebc15cca274f53023` |

**FIM text is not distributed with this repository**, because its component datasets carry different licences (`scripts/fim/hf_license_lookup_2026-11-21.json`). What is distributed is the builder, the selection program, and two lists of example identifiers in [`ids/`](ids/README.md). An identifier is a hash of an example's content and reveals none of its text.

## Before you start

Steps 2, 4 (the tokenizer) and 5 (the audit reads the benchmark files). Network access. No GPU.

## Commands

```bash
./08_fim/build.sh
```

It runs three programs: the builder (`scripts/fim/build_fim_v1.py --out $AEH_ROOT/data/fim/v1 --n 12000`), the selection (`08_fim/filter_by_length.py`), and the overlap audit (`scripts/fim/audit_fim_overlap.py`).

If you already hold an `fim_v1.jsonl`, put it in `$AEH_ROOT/data/fim/v1/` and run `./08_fim/build.sh select` to make the three training files from it.

## How to verify

The selection program prints whether your `fim_v1.jsonl` is the study's file, then one line for each output file, `ok` when its checksum is the study's. It ends with `All three files equal the files the reported runs used.`

**The rebuilt file may differ from the study's.** The builder streams the five source datasets at whatever revision is current; the study did not pin them, and built its file on 2026-11-21. If a publisher has changed a dataset since, the selection stops and says how many of the 8,722 listed examples are absent. With `--allow-missing` it writes the ones that are present; training on them is then a new experiment and not a reproduction of C, D or E. The trainers record the checksum of the FIM file they are given, so a run on a different file is visible as such.

`filter_by_length.py` applies the study's length rule by taking the identifiers and token counts from the recorded list in `ids/`; run on the study's own `fim_v1.jsonl`, it writes the three training files byte for byte.

## Time and space

The build streams data over the network; its duration was not recorded. The four files take about 40 MB.
