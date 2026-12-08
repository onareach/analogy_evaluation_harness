#!/usr/bin/env bash
# Create the AEH working tree and Python environment.
#
#   bash scripts/setup_env.sh              # EC2 or any Linux box with a GPU
#   bash scripts/setup_env.sh --no-venv    # Colab: install into the notebook's Python
#
# Paths come from one variable, AEH_ROOT (default ~/aeh).  On Colab, run with
#   AEH_ROOT=/content/drive/MyDrive/aeh bash scripts/setup_env.sh --no-venv
#
# The venv is created WITHOUT --system-site-packages.  The first EC2 build used
# that flag and inherited Ubuntu's apt packages (built for the system Python 3.12),
# which broke `import cryptography` inside our Python 3.13 (2026-11-11 dev log).
#
# Safe to re-run: existing folders and an existing venv are reused; pip only
# installs what is missing.
set -euo pipefail

AEH_ROOT="${AEH_ROOT:-$HOME/aeh}"
BASE_PYTHON="${BASE_PYTHON:-/opt/pytorch/bin/python}"   # interpreter to copy; falls back to python3
CODE_DIR="$(cd "$(dirname "$0")/.." && pwd)"             # the folder that holds requirements.txt
MAKE_VENV=1
[[ "${1:-}" == "--no-venv" ]] && MAKE_VENV=0

echo "AEH_ROOT = $AEH_ROOT"
mkdir -p "$AEH_ROOT"/{data/raw,data/hf_cache,models,results}

if (( MAKE_VENV )); then
    [[ -x "$BASE_PYTHON" ]] || BASE_PYTHON=python3
    if [[ ! -d "$AEH_ROOT/env" ]]; then
        echo "creating venv from $BASE_PYTHON ($("$BASE_PYTHON" --version))"
        "$BASE_PYTHON" -m venv "$AEH_ROOT/env"
    fi
    # shellcheck disable=SC1091
    source "$AEH_ROOT/env/bin/activate"
fi

export HF_HOME="$AEH_ROOT/data/hf_cache"
pip install --upgrade pip
pip install -r "$CODE_DIR/requirements.txt"

python - <<'EOF'
import torch, transformers
print(f"torch {torch.__version__} | cuda: {torch.cuda.is_available()} | transformers {transformers.__version__}")
EOF
pip check

cat <<EOF

Environment ready.  Add these two lines to ~/.bashrc (not needed on Colab):
    export AEH_ROOT="$AEH_ROOT"
    export HF_HOME="\$AEH_ROOT/data/hf_cache"
Then:  python scripts/download_data.py && python scripts/download_models.py
EOF
