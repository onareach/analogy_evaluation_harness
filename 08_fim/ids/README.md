# FIM v1: identifier lists

The FLAN instruction mixture is not distributed, because its component datasets carry different licences. These lists identify its examples without their text, so that a rebuilt FIM can be compared with the study's and the training files selected from it.

| File | Lines | What it holds |
|---|---:|---|
| `fim_v1.ids.txt` | 12,000 | The identifier of every example of `fim_v1.jsonl`, in file order |
| `fim_v1_train_pilot.tsv` | 8,722 and a header | The examples within the length limits (source at most 512 tokens, target at most 256), in order of identifier: `id`, `source_tokens`, `target_tokens`, `held_out` |

An identifier is the first 24 hexadecimal digits of the SHA-256 of the example's content (`example_id` in `scripts/fim/build_fim_v1.py`). It reveals nothing of the text, and an example with the same content has the same identifier in any rebuild.

`held_out` is 1 for the 200 examples kept out of training and used to monitor instruction-following during training (`pilot_eval/instr_heldout.jsonl`). The other 8,522 are `fim_v1_train_pilot_exheld.jsonl`, the file Conditions C, D and E trained on.

`08_fim/filter_by_length.py` reads the second list and writes the three training files; against the study's `fim_v1.jsonl` it reproduces them byte for byte.

| File of the study | Examples | SHA-256 |
|---|---:|---|
| `fim_v1.jsonl` | 12,000 | `2d2849bb4bc6776d9ed5153c405165eb698cae654726e4cd614b0644eb158060` |
| `fim_v1_train_pilot.jsonl` | 8,722 | `e9c327500457bdc057eb247f769bd6996821db3b79fe77bd2ba1a2e2493a1f38` |
| `fim_v1_train_pilot_exheld.jsonl` | 8,522 | `31cfedacc1dc4acd7d5bfc34c820f7b7e2141a094508b7f4b419afb33937d80b` |
| `pilot_eval/instr_heldout.jsonl` | 200 | `1c44bf779f2374f0633ee71a041522c3c10868147c59288ebc15cca274f53023` |

The lists were read off the files the runs trained on, on 2026-12-07.
