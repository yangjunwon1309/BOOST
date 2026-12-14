#!/usr/bin/env bash
set -euo pipefail

REPO="/home/yjw/BOOST"
PYTHON="${REPO}/.pixi/envs/sim/bin/python"
EXTRA_PYTHON="/home/yjw/.cache/boost-sim-eval-v3/site-packages"
PIXI_ENV="/home/yjw/.cache/boost-sim-eval-v3/.pixi/envs/default/bin"

if [[ $# -lt 1 ]]; then
  echo "usage: $0 {sim-batch --config FILE [--out DIR]|sim K [--camera-preview]|client [options]|report [--root PATH] [--out PATH]|sim-gray [--seed N] [--parcel-ref median|TRIAL] [--table-dz M] [--grasp-assist on|off] [--grasp-assist-radius M] [--grasp-assist-window S] [--camera-preview]|align-ref|align-ref-v2|align-check|table-dz-check|client-gray --policy {bc,gc_abs,bc_v3,gc_v3} [--checkpoint P] [--calib M] [--v3-bundle D] [--diag-only [--diag-kind phase|region] --label NAME --k 20] [--record-shadow]|report-gray|report-gap|shadow-report --run-dir DIR}" >&2
  exit 2
fi
action="$1"
shift

available_kib="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)"
if [[ -z "${available_kib}" || "${available_kib}" -le 0 ]]; then
  echo "MemAvailable is unavailable" >&2
  exit 2
fi

cd "${REPO}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="${EXTRA_PYTHON}:${REPO}${PYTHONPATH:+:${PYTHONPATH}}"
export PATH="${PIXI_ENV}:${REPO}/.pixi/envs/sim/bin:${PATH}"

case "${action}" in
  sim-batch)
    export BOOST_DATASET=gray
    export BOOST_SIM_EVAL_MEMORY_MAX_BYTES="$((available_kib * 1024 * 80 / 100))"
    exec "${PYTHON}" -m boost.sim.mujoco.gc_walk_batch "$@"
    ;;
  sim)
    if [[ $# -lt 1 || $# -gt 2 || ! "$1" =~ ^([0-9]|1[0-5])$ ]]; then
      echo "usage: $0 sim K [--camera-preview]  (K is 0..15)" >&2
      exit 2
    fi
    episode="$1"
    shift
    memory_max_bytes="$((available_kib * 1024 * 25 / 100))"
    sim_args=()
    if [[ $# -eq 1 ]]; then
      if [[ "$1" != "--camera-preview" ]]; then
        echo "usage: $0 sim K [--camera-preview]  (K is 0..15)" >&2
        exit 2
      fi
      sim_args+=(--camera-preview)
    fi
    if [[ "${BOOST_GC_WALK_HEADLESS:-0}" == "1" ]]; then
      sim_args+=(--headless)
    fi
    unset MUJOCO_GL
    systemd-run --user --scope \
      --unit="boost-gc-walk-sim-$(date +%s)" \
      -p "MemoryMax=${memory_max_bytes}" \
      -p "CPUQuota=200%" \
      env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
      PYTHONUNBUFFERED=1 PYTHONPATH="${PYTHONPATH}" PATH="${PATH}" \
      "${PYTHON}" -m boost.sim.mujoco.run_dds_sim \
      --controller dreamwaq --dreamwaq-device cpu --gc-eval-episode "${episode}" "${sim_args[@]}"
    ;;
  client)
    client_args=("$@")
    memory_max_bytes="$((available_kib * 1024 * 55 / 100))"
    export MUJOCO_GL=egl
    export BOOST_SIM_EVAL_MEMORY_MAX_BYTES="${memory_max_bytes}"
    client_env=()
    if [[ -n "${BOOST_GC_WALK_OUTPUT_DIR:-}" ]]; then
      client_env+=("BOOST_GC_WALK_OUTPUT_DIR=${BOOST_GC_WALK_OUTPUT_DIR}")
    fi
    systemd-run --user --scope \
      --unit="boost-gc-walk-client-$(date +%s)" \
      -p "MemoryMax=${memory_max_bytes}" \
      -p "CPUQuota=200%" \
      env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
      MUJOCO_GL=egl PYTHONUNBUFFERED=1 PYTHONPATH="${PYTHONPATH}" PATH="${PATH}" \
      BOOST_SIM_EVAL_MEMORY_MAX_BYTES="${memory_max_bytes}" \
      "${client_env[@]}" \
      "${PYTHON}" -m boost.sim.mujoco.gc_walk_client "${client_args[@]}"
    ;;
  report)
    exec "${PYTHON}" -m boost.sim.mujoco.gc_walk_client report "$@"
    ;;
  sim-gray)
    seed=0
    parcel_ref=median
    table_dz=0
    grasp_assist=on
    grasp_assist_radius=0.02
    grasp_assist_window=0.5
    sim_args=()
    while (($#)); do
      case "$1" in
        --seed)
          if [[ $# -lt 2 || ! "$2" =~ ^[0-9]+$ ]]; then
            echo "usage: $0 sim-gray [--seed N] [--parcel-ref median|TRIAL] [--table-dz M] [--camera-preview]" >&2
            exit 2
          fi
          seed="$2"
          shift 2
          ;;
        --parcel-ref)
          if [[ $# -lt 2 || -z "$2" ]]; then
            echo "usage: $0 sim-gray [--seed N] [--parcel-ref median|TRIAL] [--table-dz M] [--camera-preview]" >&2
            exit 2
          fi
          parcel_ref="$2"
          shift 2
          ;;
        --table-dz)
          if [[ $# -lt 2 || -z "$2" ]]; then
            echo "usage: $0 sim-gray [--seed N] [--parcel-ref median|TRIAL] [--table-dz M] [--camera-preview]" >&2
            exit 2
          fi
          table_dz="$2"
          shift 2
          ;;
        --grasp-assist)
          if [[ $# -lt 2 || ( "$2" != "on" && "$2" != "off" ) ]]; then
            echo "usage: $0 sim-gray [--seed N] [--parcel-ref median|TRIAL] [--table-dz M] [--grasp-assist on|off] [--grasp-assist-radius M] [--grasp-assist-window S] [--camera-preview]" >&2
            exit 2
          fi
          grasp_assist="$2"
          shift 2
          ;;
        --grasp-assist-radius)
          if [[ $# -lt 2 || -z "$2" ]]; then
            echo "usage: $0 sim-gray [--seed N] [--parcel-ref median|TRIAL] [--table-dz M] [--grasp-assist on|off] [--grasp-assist-radius M] [--grasp-assist-window S] [--camera-preview]" >&2
            exit 2
          fi
          grasp_assist_radius="$2"
          shift 2
          ;;
        --grasp-assist-window)
          if [[ $# -lt 2 || -z "$2" ]]; then
            echo "usage: $0 sim-gray [--seed N] [--parcel-ref median|TRIAL] [--table-dz M] [--grasp-assist on|off] [--grasp-assist-radius M] [--grasp-assist-window S] [--camera-preview]" >&2
            exit 2
          fi
          grasp_assist_window="$2"
          shift 2
          ;;
        --headless)
          sim_args+=(--headless)
          shift
          ;;
        --start-root-qpos7|--auto-place-after)
          if [[ $# -lt 2 ]]; then
            echo "$1 requires a value" >&2
            exit 2
          fi
          sim_args+=("$1=$2")
          shift 2
          ;;
        --camera-preview)
          sim_args+=(--camera-preview)
          shift
          ;;
        *)
          echo "usage: $0 sim-gray [--seed N] [--parcel-ref median|TRIAL] [--table-dz M] [--camera-preview]" >&2
          exit 2
          ;;
      esac
    done
    if [[ "${BOOST_GC_WALK_HEADLESS:-0}" == "1" ]]; then
      sim_args+=(--headless)
    fi
    sim_args+=(--parcel-ref "${parcel_ref}")
    sim_args+=(--table-dz "${table_dz}")
    sim_args+=(--grasp-assist "${grasp_assist}")
    sim_args+=(--grasp-assist-radius "${grasp_assist_radius}")
    sim_args+=(--grasp-assist-window "${grasp_assist_window}")
    unset MUJOCO_GL
    memory_max_bytes="$((available_kib * 1024 * 25 / 100))"
    systemd-run --user --scope \
      --unit="boost-gc-walk-gray-sim-$(date +%s)" \
      -p "MemoryMax=${memory_max_bytes}" \
      -p "CPUQuota=200%" \
      env BOOST_DATASET=gray OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
      PYTHONUNBUFFERED=1 PYTHONPATH="${PYTHONPATH}" PATH="${PATH}" \
      "${PYTHON}" -m boost.sim.mujoco.run_dds_sim \
      --controller dreamwaq --dreamwaq-device cpu \
      --gc-eval-scene gray --gc-eval-seed "${seed}" "${sim_args[@]}"
    ;;
  client-gray)
    client_args=(--scene gray "$@")
    policy_set=0
    for value in "$@"; do
      if [[ "${value}" == "--policy" ]]; then
        policy_set=1
        break
      fi
    done
    if (( ! policy_set )); then
      echo "usage: $0 client-gray --policy {bc,gc_abs,bc_v3,gc_v3} [--checkpoint P] [--calib M] [--v3-bundle D] [--diag-only [--diag-kind phase|region] --label NAME --k 20] [--record-shadow]" >&2
      exit 2
    fi
    memory_max_bytes="$((available_kib * 1024 * 55 / 100))"
    export MUJOCO_GL=egl
    export BOOST_SIM_EVAL_MEMORY_MAX_BYTES="${memory_max_bytes}"
    client_env=("BOOST_DATASET=gray")
    if [[ -n "${BOOST_GC_WALK_OUTPUT_DIR:-}" ]]; then
      client_env+=("BOOST_GC_WALK_OUTPUT_DIR=${BOOST_GC_WALK_OUTPUT_DIR}")
    fi
    systemd-run --user --scope \
      --unit="boost-gc-walk-gray-client-$(date +%s)" \
      -p "MemoryMax=${memory_max_bytes}" \
      -p "CPUQuota=200%" \
      env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
      MUJOCO_GL=egl PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${PYTHONPATH}" PATH="${PATH}" \
      BOOST_SIM_EVAL_MEMORY_MAX_BYTES="${memory_max_bytes}" \
      "${client_env[@]}" \
      "${PYTHON}" -m boost.sim.mujoco.gc_walk_client "${client_args[@]}"
    ;;
  shadow-report)
    if [[ $# -ne 2 || "$1" != "--run-dir" || -z "$2" ]]; then
      echo "usage: $0 shadow-report --run-dir DIR" >&2
      exit 2
    fi
    memory_max_bytes="$((available_kib * 1024 * 55 / 100))"
    systemd-run --user --scope \
      --unit="boost-gc-shadow-report-$(date +%s)" \
      -p "MemoryMax=${memory_max_bytes}" \
      -p "CPUQuota=200%" \
      env BOOST_DATASET=gray OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
      PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${PYTHONPATH}" PATH="${PATH}" \
      "${PYTHON}" -m boost.sim.mujoco.gc_shadow_report --run-dir "$2"
    ;;
  align-ref)
    exec env BOOST_DATASET=gray "${PYTHON}" -m boost.sim.mujoco.gray_alignment align-ref
    ;;
  align-ref-v2)
    exec env BOOST_DATASET=gray "${PYTHON}" -m boost.sim.mujoco.gray_alignment align-ref-v2
    ;;
  align-check)
    exec env BOOST_DATASET=gray MUJOCO_GL=egl "${PYTHON}" -m boost.sim.mujoco.gray_alignment align-check
    ;;
  table-dz-check)
    exec env BOOST_DATASET=gray "${PYTHON}" -m boost.sim.mujoco.gray_alignment table-dz-check
    ;;
  report-gap)
    exec env BOOST_DATASET=gray "${PYTHON}" -m boost.sim.mujoco.gc_walk_client report-gap "$@"
    ;;
  report-gray)
    exec env BOOST_DATASET=gray "${PYTHON}" -m boost.sim.mujoco.gc_walk_client report-gray "$@"
    ;;
  *)
    echo "usage: $0 {sim-batch --config FILE [--out DIR]|sim K [--camera-preview]|client [options]|report [--root PATH] [--out PATH]|sim-gray [--seed N] [--parcel-ref median|TRIAL] [--table-dz M] [--camera-preview]|align-ref|align-ref-v2|align-check|table-dz-check|client-gray --policy {bc,gc_abs,bc_v3,gc_v3} [--checkpoint P] [--calib M] [--v3-bundle D] [--diag-only [--diag-kind phase|region] --label NAME --k 20] [--record-shadow]|report-gray|report-gap|shadow-report --run-dir DIR}" >&2
    exit 2
    ;;
esac
