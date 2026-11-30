#!/usr/bin/env bash
# One-time setup: create the conda env `hri` (if missing) and install the package.
set -euo pipefail
cd "$(dirname "$0")/.."
source "${CONDA_ROOT:-$HOME/miniconda3}/etc/profile.d/conda.sh"
if ! conda env list | grep -qE "^${CONDA_ENV:-hri}\s"; then
  conda env create -f environment.yml
fi
source scripts/_env.sh
pip install -q -e .
echo "setup done: conda env '${CONDA_ENV:-hri}'"
