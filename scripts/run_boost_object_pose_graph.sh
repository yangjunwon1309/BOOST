#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -ne 0 ]]; then
  echo "usage: run_boost_object_pose_graph.sh" >&2
  exit 2
fi

if [[ "${BOOST_PREP_INHIBITED:-0}" != "1" ]]; then
  export BOOST_PREP_INHIBITED=1
  exec systemd-inhibit --what=sleep:idle --why=boost-prep "$0"
fi

ROOT="/home/yjw/BOOST"
PYTHON="$ROOT/boost/perception/object_pose_graph/.pixi/envs/prep/bin/python"
MONITOR_PYTHON="$ROOT/.pixi/envs/sim/bin/python"
MONITOR="$ROOT/scripts/boost_prep_monitor.py"
ENTRY="$ROOT/scripts/boost_object_pose_graph.py"
eval "$("$PYTHON" "$ROOT/boost/perception/dataset_config.py" --shell)"
OUTPUT_ROOT="$DERIVED_ROOT"

cd "$ROOT"
mkdir -p "$OUTPUT_ROOT/report"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

run_stage() {
  local stage="$1"
  local mounted
  mounted="$(findmnt -T "$DATA_ROOT" -n -o TARGET)"
  if [[ "$mounted" != "/media/yjw/Extreme SSD" ]] || [[ ! -r "$DATA_ROOT" ]]; then
    echo "DATA_ROOT unavailable before $stage: $DATA_ROOT" >&2
    return 2
  fi
  local available_kib memory_max
  available_kib="$(awk '$1 == "MemAvailable:" {print $2; exit}' /proc/meminfo)"
  memory_max="$((available_kib * 1024 * 80 / 100))"
  local stem record console attempt
  local -a monitor_extra=()
  if [[ "$stage" == "P7" ]]; then
    monitor_extra+=(--max-process-pss "$((1024 * 1024 * 1024))")
  fi
  stem="$OUTPUT_ROOT/report/$stage"
  record="$stem.execution.json"
  console="$stem.console.log"
  attempt=1
  while [[ -e "$record" || -e "$console" ]]; do
    attempt=$((attempt + 1))
    record="$stem-attempt${attempt}.execution.json"
    console="$stem-attempt${attempt}.console.log"
  done
  systemd-run --user --scope --quiet \
    -p "MemoryMax=${memory_max}" \
    -- "$MONITOR_PYTHON" "$MONITOR" \
       --memory-max "$memory_max" \
       "${monitor_extra[@]}" \
       --record "$record" \
       --console "$console" \
       -- "$PYTHON" "$ENTRY" "$stage"
}

run_stage P0
run_stage P1
run_stage P2
run_stage P4
if [[ "$BOOST_DATASET" == "orange" ]]; then
  run_stage P5
  run_stage P6
  run_stage P7
  run_stage report
fi
