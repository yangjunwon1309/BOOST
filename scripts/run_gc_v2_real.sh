#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
export BOOST_ROOT="$PWD"
source configs/teleop/local.env
data_root="${BOOST_EVAL_DATA:-/home/url/data/boost}"
input_root="${BOOST_EVAL_INPUT:-$data_root/boost_eval_in}"
extra="$input_root/runtime_deps"
analysis="$data_root/theia_sim_real_check"
python="$PWD/.pixi/envs/thor/bin/python"

if [[ "${1:-}" == "--bootstrap" ]]; then
  exec uv pip install --python "$python" --target "$extra" \
    'numpy==2.2.6' 'pin==4.1.0' 'scikit-learn==1.9.1' 'lcm==1.5.2'
fi
if [[ ! -x "$python" ]]; then
  echo "Thor Pixi environment is missing at $python" >&2
  exit 2
fi
cv_dir="$input_root/preflight_tools/cv411"
[[ -d "$extra" ]] || extra="$data_root/boost_eval_in/runtime_deps"
[[ -d "$cv_dir" ]] || cv_dir="$data_root/boost_eval_in/preflight_tools/cv411"
export PYTHONPATH="$cv_dir:$extra:$extra/cmeel.prefix/lib/python3.12/site-packages:$analysis/deps:$PWD/external/g1_arm_teleop:${PYTHONPATH:-}"
export HF_MODULES_CACHE="$analysis/hf_modules"
export HF_HUB_CACHE="$analysis/hf_cache"
export HF_HUB_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "$python" -u -m boost.teleop.path_streaming.gc_v2_policy_source --input "$input_root" "$@"
