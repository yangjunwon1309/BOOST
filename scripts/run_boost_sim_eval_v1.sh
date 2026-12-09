#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
export BOOST_EVAL_DATA="${BOOST_EVAL_DATA:-/home/url/data/boost}"
export BOOST_EVAL_INPUT="${BOOST_EVAL_INPUT:-$BOOST_EVAL_DATA/boost_eval_in}"
export BOOST_EVAL_OUTPUT="${BOOST_EVAL_OUTPUT:-$BOOST_EVAL_DATA/boost_sim_eval_v1}"
analysis="$BOOST_EVAL_DATA/theia_sim_real_check"
extra="$BOOST_EVAL_INPUT/runtime_deps"
python="$PWD/.pixi/envs/thor/bin/python"

if [[ "${1:-}" == "--bootstrap" ]]; then
  uv pip install --python "$python" --target "$extra" \
    'numpy==2.2.6' 'pin==4.1.0' 'scikit-learn==1.9.1' 'PyOpenGL==3.1.10'
  exit
fi

export PYTHONPATH="$BOOST_EVAL_INPUT/preflight_tools/cv411:$extra:$extra/cmeel.prefix/lib/python3.12/site-packages:$analysis/deps:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_MODULES_CACHE="$analysis/hf_modules"
export HF_HUB_CACHE="$analysis/hf_cache"
export HF_HUB_OFFLINE=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export LIBGL_ALWAYS_SOFTWARE=1
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=2
memory_max="$(awk '/^MemAvailable:/{printf "%.0f", $2*1024*.8}' /proc/meminfo)"
exec systemd-run --user --quiet --scope -p "MemoryMax=$memory_max" \
  "$python" -m boost.sim.mujoco.closed_loop_eval "$@"
