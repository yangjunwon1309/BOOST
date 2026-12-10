#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/yjw/BOOST"
EMB_PYTHON="$ROOT/boost/perception/object_pose_graph/.pixi/envs/emb/bin/python"
MONITOR_PYTHON="$ROOT/.pixi/envs/sim/bin/python"
MONITOR="$ROOT/scripts/boost_prep_monitor.py"
ENTRY="$ROOT/scripts/boost_bc_gc_v1.py"
eval "$("$EMB_PYTHON" "$ROOT/boost/perception/dataset_config.py" --shell)"
OUTPUT_ROOT="$DERIVED_ROOT/policy_v1"
RUN_LOG_ROOT="$OUTPUT_ROOT/logs"
if [[ "$BOOST_DATASET" == "gray" ]]; then
  RUN_LOG_ROOT="$ANALYSIS_ROOT/report/policy_v1"
fi

if [[ "${BOOST_BC_GC_INHIBITED:-0}" != "1" ]]; then
  export BOOST_BC_GC_INHIBITED=1
  exec systemd-inhibit --what=sleep:idle --why=boost-bc-gc-v1 "$0" "$@"
fi

if [[ "$#" -ne 1 || ( "$1" != "split" && "$1" != "tests" && "$1" != "ik" && \
      "$1" != "data" && "$1" != "graph_train" && "$1" != "labels" && \
      "$1" != "bc" && "$1" != "gc" && "$1" != "eval" && "$1" != "report" && \
      "$1" != "diag_candidates" && "$1" != "tcn_head" && "$1" != "tcn_graph" && \
      "$1" != "tcn_diag_z" && "$1" != "tcn_same_head" && \
      "$1" != "tcn_same_graph" && "$1" != "tcn_same_diag" && \
      "$1" != "tcn_align_head" && "$1" != "tcn_align_graph" && \
      "$1" != "tcn_align_diag" && "$1" != "tcn_compare_report" && \
      "$1" != "dual_graph_a1_5" && "$1" != "dual_graph_a2" && \
      "$1" != "dual_graph_a3" && "$1" != "dual_diag_a1_5" && \
      "$1" != "dual_diag_a2" && "$1" != "dual_diag_a3" && \
      "$1" != "dual_report" && "$1" != "dual_nolw_head" && \
      "$1" != "dual_nolw_pca_graph" && "$1" != "dual_nolw_align_graph" && \
      "$1" != "dual_nolw_pca_diag" && "$1" != "dual_nolw_align_diag" && \
      "$1" != "dual_nolw_graph_a1_5" && "$1" != "dual_nolw_graph_a2" && \
      "$1" != "dual_nolw_graph_a3" && "$1" != "dual_nolw_diag_a1_5" && \
      "$1" != "dual_nolw_diag_a2" && "$1" != "dual_nolw_diag_a3" && \
      "$1" != "dual_nolw_report" ) ]]; then
  echo "usage: run_boost_bc_gc_v1.sh {tests|split|ik|data|graph_train|labels|bc|gc|eval|report|diag_candidates|tcn_head|tcn_graph|tcn_diag_z|tcn_same_head|tcn_same_graph|tcn_same_diag|tcn_align_head|tcn_align_graph|tcn_align_diag|tcn_compare_report|dual_graph_a1_5|dual_graph_a2|dual_graph_a3|dual_diag_a1_5|dual_diag_a2|dual_diag_a3|dual_report|dual_nolw_head|dual_nolw_pca_graph|dual_nolw_align_graph|dual_nolw_pca_diag|dual_nolw_align_diag|dual_nolw_graph_a1_5|dual_nolw_graph_a2|dual_nolw_graph_a3|dual_nolw_diag_a1_5|dual_nolw_diag_a2|dual_nolw_diag_a3|dual_nolw_report}" >&2
  exit 2
fi

stage="$1"
cd "$ROOT"
mkdir -p "$RUN_LOG_ROOT"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

if [[ "$stage" != "diag_candidates" && "$stage" != "tcn_head" && \
      "$stage" != "tcn_graph" && "$stage" != "tcn_diag_z" && \
      "$stage" != "tcn_same_head" && "$stage" != "tcn_same_graph" && \
      "$stage" != "tcn_same_diag" && "$stage" != "tcn_align_head" && \
      "$stage" != "tcn_align_graph" && "$stage" != "tcn_align_diag" && \
      "$stage" != "tcn_compare_report" && "$stage" != "dual_graph_a1_5" && \
      "$stage" != "dual_graph_a2" && "$stage" != "dual_graph_a3" && \
      "$stage" != "dual_diag_a1_5" && "$stage" != "dual_diag_a2" && \
      "$stage" != "dual_diag_a3" && "$stage" != "dual_report" && \
      "$stage" != "dual_nolw_head" && "$stage" != "dual_nolw_pca_graph" && \
      "$stage" != "dual_nolw_align_graph" && "$stage" != "dual_nolw_pca_diag" && \
      "$stage" != "dual_nolw_align_diag" && "$stage" != "dual_nolw_graph_a1_5" && \
      "$stage" != "dual_nolw_graph_a2" && "$stage" != "dual_nolw_graph_a3" && \
      "$stage" != "dual_nolw_diag_a1_5" && "$stage" != "dual_nolw_diag_a2" && \
      "$stage" != "dual_nolw_diag_a3" && "$stage" != "dual_nolw_report" ]]; then
  mounted="$(findmnt -T "$DATA_ROOT" -n -o TARGET)"
  if [[ "$mounted" != "/media/yjw/Extreme SSD" || ! -r "$DATA_ROOT" ]]; then
    echo "DATA_ROOT unavailable: $DATA_ROOT" >&2
    exit 2
  fi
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
     -- "$EMB_PYTHON" "$ENTRY" "$stage"
