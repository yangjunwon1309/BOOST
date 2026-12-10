#!/usr/bin/env bash
set -euo pipefail

REPO="/home/yjw/BOOST"
OUTPUT="/home/yjw/data/boost/derived/prep_v1/sim_eval_v3_gc_soft"
PYTHON="${REPO}/.pixi/envs/sim/bin/python"
EXTRA_PYTHON="/home/yjw/.cache/boost-sim-eval-v3/site-packages"
PIXI_ENV="/home/yjw/.cache/boost-sim-eval-v3/.pixi/envs/default/bin"

available_kib="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)"
if [[ -z "${available_kib}" || "${available_kib}" -le 0 ]]; then
  echo "MemAvailable is unavailable" >&2
  exit 2
fi
memory_max_bytes="$((available_kib * 1024 * 70 / 100))"

mkdir -p "${OUTPUT}/logs"
cd "${REPO}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export MUJOCO_GL=egl
export PYTHONUNBUFFERED=1
export PYTHONPATH="${EXTRA_PYTHON}:${REPO}${PYTHONPATH:+:${PYTHONPATH}}"
export BOOST_SIM_EVAL_MEMORY_MAX_BYTES="${memory_max_bytes}"
export PATH="${PIXI_ENV}:${REPO}/.pixi/envs/sim/bin:${PATH}"

exec >>"${OUTPUT}/logs/run.log" 2>&1
printf '[runner] start=%s memory_max_bytes=%s CPUQuota=400%% session=%s\n' \
  "$(date --iso-8601=seconds)" "${memory_max_bytes}" "${TMUX:-none}"

systemd-run --user --scope \
  --unit="boost-sim-eval-v3-gc-soft-$(date +%s)" \
  -p "MemoryMax=${memory_max_bytes}" \
  -p "CPUQuota=400%" \
  env \
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
    MUJOCO_GL=egl PYTHONUNBUFFERED=1 \
    PYTHONPATH="${PYTHONPATH}" BOOST_SIM_EVAL_MEMORY_MAX_BYTES="${memory_max_bytes}" \
    PATH="${PATH}" \
    "${PYTHON}" -m boost.sim.mujoco.sim_eval_v3_gc_soft

printf '[runner] end=%s status=%s\n' "$(date --iso-8601=seconds)" "$?"
