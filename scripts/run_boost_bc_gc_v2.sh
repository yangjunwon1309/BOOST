#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/yjw/BOOST"
EMB_PYTHON="$ROOT/boost/perception/object_pose_graph/.pixi/envs/emb/bin/python"
MONITOR_PYTHON="$ROOT/.pixi/envs/sim/bin/python"
MONITOR="$ROOT/scripts/boost_prep_monitor.py"
ENTRY="$ROOT/scripts/boost_bc_gc_v2.py"
eval "$("$EMB_PYTHON" "$ROOT/boost/perception/dataset_config.py" --shell)"
OUTPUT_ROOT="$DERIVED_ROOT/policy_v2"
RUN_LOG_ROOT="$OUTPUT_ROOT/logs"
if [[ "$BOOST_DATASET" == "gray" ]]; then
  RUN_LOG_ROOT="$ANALYSIS_ROOT/report/policy_v2"
fi
if [[ "$BOOST_DATASET" == "gray" ]]; then
  STAGES=(state bc labels_abs gc_abs labels_abs_fullE gc_abs_fullE fullE_check eval_real sim_data sim_calib report \
          cmd_targets head_cache theia_base labels_cmd head_tokens bc_v3 gc_v3 check_v3 bundle_v3 \
          labels_cmd_obj gc_obj check_gc_obj bundle_gc_obj readout_pack diag_chunk_tempo \
          labels_gsr gsr_v3 labels_cmd_obj_nomap gc_obj_nomap)
else
  STAGES=(state bc labels gc eval_real sim_data sim_calib sim_eval report)
fi

if [[ "${BOOST_BC_GC_V2_INHIBITED:-0}" != "1" ]]; then
  export BOOST_BC_GC_V2_INHIBITED=1
  exec systemd-inhibit --what=sleep:idle --why=boost-bc-gc-v2 "$0" "$@"
fi

if [[ "$#" -ne 1 ]]; then
  echo "usage: run_boost_bc_gc_v2.sh {${STAGES[*]}}" >&2
  exit 2
fi
stage="$1"
if [[ "$BOOST_DATASET" == "gray" && "$stage" =~ ^(cmd_targets|head_cache|theia_base|labels_cmd|head_tokens|bc_v3|gc_v3|check_v3|bundle_v3|labels_cmd_obj|gc_obj|check_gc_obj|bundle_gc_obj|readout_pack|diag_chunk_tempo|labels_gsr|gsr_v3|labels_cmd_obj_nomap|gc_obj_nomap)$ ]]; then
  RUN_LOG_ROOT="$ANALYSIS_ROOT/report/policy_v3"
  export HF_HUB_CACHE="/home/yjw/data/boost/models/theia-base_hf_cache"
  export HF_MODULES_CACHE="/home/yjw/data/boost/models/theia-base_hf_modules"
fi
valid=0
for value in "${STAGES[@]}"; do
  if [[ "$stage" == "$value" ]]; then valid=1; break; fi
done
if [[ "$valid" -ne 1 ]]; then
  echo "usage: run_boost_bc_gc_v2.sh {${STAGES[*]}}" >&2
  exit 2
fi

cd "$ROOT"
mkdir -p "$RUN_LOG_ROOT"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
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
     -- "$EMB_PYTHON" "$ENTRY" "$stage"
