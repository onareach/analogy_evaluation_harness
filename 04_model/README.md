# 04. The FLAN-T5-large model

Downloads the pretrained model from its publisher at the exact revision the study used, and checks what arrived. Condition A is this model as released; Conditions B to E are fine-tuned from it.

| | |
|---|---|
| Model | `google/flan-t5-large` on the Hugging Face Hub |
| Revision | `0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a` (pinned in `config.yaml`, `models:`) |
| Parameters | 783,150,080 |
| Weights file | `model.safetensors`, 3,132,668,804 bytes, SHA-256 `a9dd06ce490f139af36e9eb77dd3758b4fd07a08a73d5a1abe5ff2591e2d388e` |
| Licence | Apache-2.0, per the model card. **The weights are not distributed with this repository** and the repository's MIT licence does not cover them |

## Before you start

Step 2. Network access. 3 GB of free disk under `$AEH_ROOT`. No GPU.

## Commands

```bash
./04_model/download.sh             # FLAN-T5-large
```

`./04_model/download.sh small` or `base` fetches a smaller FLAN-T5 at its pinned revision. The study's conditions use only `large`; a smaller model makes the smoke tests quicker (`AEH_SMOKE_MODEL=small`).

## Outputs

The model files in the Hugging Face cache, `$AEH_ROOT/data/hf_cache/hub/models--google--flan-t5-large/snapshots/<revision>/`. Every program loads the model from there by its short name, `large`. The tracked `config.yaml` is left untouched.

## How to verify

`download.sh` ends by running `04_model/verify.py`, which can also be run alone:

```bash
python 04_model/verify.py large
```

It checks, without loading the model, that the snapshot of the pinned revision is present with its configuration, weights and tokenizer files, that the weights hold 783,150,080 parameters, and that `tokenizer.json` and `model.safetensors` have the checksums the study recorded. It ends with `ok`.

## Time and space

One to a few minutes on a fast connection; 3 GB.
