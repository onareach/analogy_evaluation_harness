# 02. Python environment

Makes the working folder `$AEH_ROOT` and a Python environment with the packages the programs need. Every later step runs in this environment and reads and writes under `$AEH_ROOT`.

## Before you start

Linux with Python 3.11 or later (the study used 3.13), and network access to PyPI. No GPU.

## Commands

Run from the repository's top folder.

```bash
export AEH_ROOT=~/aeh              # working folder; put this line in your shell profile
./02_environment/setup.sh          # a virtual environment at $AEH_ROOT/env
./02_environment/check.sh          # versions here beside the study's
```

With conda instead:

```bash
conda env create -f environment.yaml && conda activate aeh
export AEH_ROOT=~/aeh
./02_environment/setup.sh --no-venv
./02_environment/check.sh
```

`setup.sh` runs the study's setup script (`scripts/setup_env.sh`) and then installs `pytest`. It is safe to run again. The later entry points activate `$AEH_ROOT/env` by themselves unless another environment is already active; set `PYTHON` to use a particular interpreter.

## Outputs

`$AEH_ROOT/env/` (unless `--no-venv`) and the empty folders `$AEH_ROOT/data/raw`, `data/hf_cache`, `models`, `results`. Nothing is written into the repository.

## How to verify

`./02_environment/check.sh` prints one line for each package and ends with `ok` when Python, torch and transformers are within the bounds of `requirements.txt`. It also names the GPU, if there is one.

## Versions

| | The study | What `setup.sh` installs |
|---|---|---|
| Python | 3.13.13 | The Python you run it with |
| torch | 2.15.0+cu132 | The newest release that satisfies `torch>=2.4` |
| transformers | 5.22.2 | The newest release that satisfies `transformers>=5,<6` |
| huggingface_hub, datasets, safetensors, sentencepiece, accelerate, PyYAML, tqdm | 2.4.0, 5.2.0, 0.8.0, 0.2.3, 1.15.0, 6.0.3, 4.70.1 | The newest releases |

`requirements.txt` holds the loose constraints the study used. `requirements-lock.txt` is a `pip freeze` of the study's environment (Python 3.13, CUDA 13.2). To come as close to the study as your platform allows, run `pip install -r requirements-lock.txt` inside the environment.

With other versions of torch or transformers the programs are expected to run, and the numbers to be close to the reported ones but not necessarily equal.

## If a download fails with a certificate error

Some Python installations on macOS do not find the system's certificates. Point Python at them and try again:

```bash
export SSL_CERT_FILE=/etc/ssl/cert.pem
```

## Time and space

A few minutes. A CUDA build of torch with its libraries takes several gigabytes.
