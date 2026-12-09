#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

available_bytes="$(awk '/MemAvailable:/ {printf "%.0f", $2 * 1024}' /proc/meminfo)"
memory_max_bytes="$((available_bytes * 80 / 100))"

systemd-run --user --scope \
  -p "MemoryMax=${memory_max_bytes}" \
  --setenv="MUJOCO_GL=egl" \
  --setenv="OMP_NUM_THREADS=1" \
  --setenv="OPENBLAS_NUM_THREADS=1" \
  --setenv="MKL_NUM_THREADS=1" \
  "$repo_root/.pixi/envs/sim/bin/python" -m boost.sim.mujoco.sim_eval_v2_s1
