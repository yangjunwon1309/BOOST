#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/yjw/BOOST"
ENTRY="$ROOT/scripts/boost_image_graph_theia_t.py"
EMB_PYTHON="$ROOT/boost/perception/object_pose_graph/.pixi/envs/emb/bin/python"
PREP_PYTHON="$ROOT/boost/perception/object_pose_graph/.pixi/envs/prep/bin/python"
MONITOR_PYTHON="$ROOT/.pixi/envs/sim/bin/python"
MONITOR="$ROOT/scripts/boost_prep_monitor.py"
eval "$("$PREP_PYTHON" "$ROOT/boost/perception/dataset_config.py" --shell)"
OUTPUT_ROOT="$DERIVED_ROOT/img_graph_theia_t"
RUN_LOG_ROOT="$OUTPUT_ROOT/report"
if [[ "$BOOST_DATASET" == "gray" ]]; then
  RUN_LOG_ROOT="$ANALYSIS_ROOT/report/image_graph"
fi

if [[ "${BOOST_IMAGE_GRAPH_INHIBITED:-0}" != "1" ]]; then
  export BOOST_IMAGE_GRAPH_INHIBITED=1
  exec systemd-inhibit --what=sleep:idle --why=boost-image-graph-theia-t "$0" "$@"
fi

if [[ "$#" -ne 1 ]]; then
  echo "usage: run_boost_image_graph_theia_t.sh {tests|I1|I2|I3|I3-right|GSR-common|GSR-gsr-a1.0|GSR-gsr-a1.25|GSR-gsr-a1.5|GSR-gsr-a2.0|GSR-max-a1.0|GSR-max-a1.25|GSR-max-a1.5|GSR-max-a2.0|report|all}" >&2
  exit 2
fi

cd "$ROOT"
mkdir -p "$RUN_LOG_ROOT"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

run_stage() {
  local stage="$1" python_bin="$2"
  shift 2
  local mounted available_kib memory_max stem record console attempt
  mounted="$(findmnt -T "$DATA_ROOT" -n -o TARGET)"
  if [[ "$mounted" != "/media/yjw/Extreme SSD" ]] || [[ ! -r "$DATA_ROOT" ]]; then
    echo "DATA_ROOT unavailable before $stage: $DATA_ROOT" >&2
    return 2
  fi
  available_kib="$(awk '$1 == "MemAvailable:" {print $2; exit}' /proc/meminfo)"
  memory_max="$((available_kib * 1024 * 80 / 100))"
  stem="$RUN_LOG_ROOT/$stage"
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
       --record "$record" \
       --console "$console" \
       -- "$python_bin" "$@"
}

case "$1" in
  tests)
    run_stage tests "$EMB_PYTHON" -m unittest discover -s tests -p 'test_image_*.py'
    ;;
  I1) run_stage I1 "$EMB_PYTHON" "$ENTRY" I1 ;;
  I2) run_stage I2 "$PREP_PYTHON" "$ENTRY" I2 ;;
  I3) run_stage I3 "$EMB_PYTHON" "$ENTRY" I3 ;;
  I3-right) run_stage I3-right "$EMB_PYTHON" "$ENTRY" I3-right ;;
  GSR-common) run_stage GSR-common "$EMB_PYTHON" "$ENTRY" GSR-common ;;
  GSR-gsr-a1.0|GSR-gsr-a1.25|GSR-gsr-a1.5|GSR-gsr-a2.0|GSR-max-a1.0|GSR-max-a1.25|GSR-max-a1.5|GSR-max-a2.0)
    run_stage "$1" "$EMB_PYTHON" "$ENTRY" "$1" ;;
  report) run_stage report "$EMB_PYTHON" "$ENTRY" report ;;
  all)
    run_stage I1 "$EMB_PYTHON" "$ENTRY" I1
    run_stage I2 "$PREP_PYTHON" "$ENTRY" I2
    run_stage I3 "$EMB_PYTHON" "$ENTRY" I3
    run_stage report "$EMB_PYTHON" "$ENTRY" report
    ;;
  *)
    echo "unsupported stage: $1" >&2
    exit 2
    ;;
esac
