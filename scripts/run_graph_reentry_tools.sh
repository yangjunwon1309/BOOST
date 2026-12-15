#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
export BOOST_ROOT="$PWD"
source configs/teleop/local.env
data_root="${BOOST_EVAL_DATA:-/home/url/data/boost}"
input_root="${BOOST_EVAL_INPUT:-$data_root/boost_eval_in_gray_combined_v3}"
extra="$input_root/runtime_deps"
analysis="$data_root/theia_sim_real_check"
cv_dir="$input_root/preflight_tools/cv411"
python="$PWD/.pixi/envs/thor/bin/python"

[[ -d "$extra" ]] || extra="$data_root/boost_eval_in/runtime_deps"
[[ -d "$cv_dir" ]] || cv_dir="$data_root/boost_eval_in/preflight_tools/cv411"
export PYTHONPATH="$cv_dir:$extra:$extra/cmeel.prefix/lib/python3.12/site-packages:$analysis/deps:$PWD/external/g1_arm_teleop:${PYTHONPATH:-}"
export PATH="$data_root/boost_eval_in/preflight_tools/local/usr/bin:$PATH"
export HF_MODULES_CACHE="$analysis/hf_modules"
export HF_HUB_CACHE="$analysis/hf_cache"
export HF_HUB_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export BOOST_EVAL_INPUT="$input_root"

memory_max=$(awk '/^MemAvailable:/ { bytes = $2 * 512; limit = 16 * 1024^3; printf "%.0f\n", bytes < limit ? bytes : limit }' /proc/meminfo)
exec systemd-run --user --scope --quiet -p "MemoryMax=$memory_max" \
  "$python" -u -m boost.teleop.path_streaming.graph_reentry "$@"
