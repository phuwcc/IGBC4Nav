# Sourced by the other scripts: go to the repo root, activate the conda env, optionally ROS 2.
#   source "$(dirname "$0")/_env.sh"        # conda env only
#   source "$(dirname "$0")/_env.sh" ros    # ROS 2 Humble + conda env
# Override with CONDA_ROOT (default ~/miniconda3) and CONDA_ENV (default hri).
cd "$(dirname "${BASH_SOURCE[0]}")/.."
set +u
if [[ "${1:-}" == ros ]]; then
  source /opt/ros/humble/setup.bash
  # UDP-only Fast DDS (shared-memory transport lost service responses here; see BLOCKERS.md B1)
  export FASTRTPS_DEFAULT_PROFILES_FILE="$PWD/config/fastdds_udp.xml"
fi
source "${CONDA_ROOT:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-hri}"
set -u
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
