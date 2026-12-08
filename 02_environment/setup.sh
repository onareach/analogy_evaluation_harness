#!/usr/bin/env bash
# Step 02: make the working folder and the Python environment.
#
#   ./02_environment/setup.sh             a virtual environment at $AEH_ROOT/env (Linux with a GPU)
#   ./02_environment/setup.sh --no-venv   install into the Python that is active (conda, Colab)
#
# It runs the study's own setup script, scripts/setup_env.sh, which creates
# $AEH_ROOT/{data/raw,data/hf_cache,models,results}, installs requirements.txt, prints the
# torch and transformers versions, and runs `pip check`. Then it installs pytest for the tests.
# Safe to run again.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export AEH_ROOT="${AEH_ROOT:-$HOME/aeh}"
cd "$REPO"

if [[ "${AEH_DRY_RUN:-0}" == 1 ]]; then
  echo "+ bash scripts/setup_env.sh $*"
  echo "+ python -m pip install pytest"
  exit 0
fi

bash scripts/setup_env.sh "$@"
if [[ "${1:-}" != "--no-venv" ]]; then
  # shellcheck disable=SC1091
  source "$AEH_ROOT/env/bin/activate"
fi
python -m pip install pytest
echo
echo "Check the environment with:  ./02_environment/check.sh"
