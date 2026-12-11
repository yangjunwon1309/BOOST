#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/yjw/BOOST"
SIM_PY="$ROOT/.pixi/envs/sim/bin/python"
EXTRA_PYTHON="/home/yjw/.cache/boost-sim-eval-v3/site-packages"
ENTRY="$ROOT/boost/perception/policy_learning/diag_policy_v1.py"
MONITOR="$ROOT/scripts/boost_prep_monitor.py"
OUT="/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1/policy_diag_v1"

if [[ ! -x "$SIM_PY" ]]; then
  echo "missing notebook sim Python: $SIM_PY" >&2
  exit 2
fi
if [[ ! -f "$MONITOR" || ! -f "$ENTRY" ]]; then
  echo "diagnostic entry or PSS monitor is missing" >&2
  exit 2
fi

available_kib="$(awk '$1 == "MemAvailable:" {print $2; exit}' /proc/meminfo)"
if [[ -z "$available_kib" || "$available_kib" -le 0 ]]; then
  echo "MemAvailable is unavailable" >&2
  exit 2
fi
memory_max="$((available_kib * 1024 * 80 / 100))"

cd "$ROOT"
mkdir -p "$OUT"
export BOOST_DATASET=gray
export BOOST_GRAY_ANALYSIS_ROOT="/media/yjw/Extreme SSD/boost_gray_analysis/prep_gray_v1"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export MUJOCO_GL=egl
export PYTHONPATH="$EXTRA_PYTHON:$ROOT${PYTHONPATH:+:$PYTHONPATH}"

set +e
systemd-run --user --scope --quiet \
  -p "MemoryMax=${memory_max}" \
  -- "$SIM_PY" "$MONITOR" \
     --memory-max "$memory_max" \
     --record "$OUT/execution.json" \
     --console "$OUT/console.log" \
     -- "$SIM_PY" "$ENTRY"
run_status=$?
set -e

# Preserve every monitor record, including failed attempts, for the final report.
"$SIM_PY" - "$OUT/execution.json" "$OUT/execution_attempts.json" <<'PY'
import json
import os
import sys
from pathlib import Path

current_path, history_path = map(Path, sys.argv[1:])
if current_path.is_file():
    current = json.loads(current_path.read_text(encoding="utf-8"))
    history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.is_file() else []
    if not isinstance(history, list):
        raise SystemExit(f"execution history is not a JSON array: {history_path}")
    identity = (current.get("wall_time_s"), current.get("max_pss_bytes"), current.get("exit_code"))
    if not any((item.get("wall_time_s"), item.get("max_pss_bytes"), item.get("exit_code")) == identity
               for item in history):
        history.append(current)
        temporary = history_path.with_name(f".{history_path.name}.{os.getpid()}.tmp")
        temporary.write_text(json.dumps(history, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temporary, history_path)
PY

if (( run_status != 0 )); then
  exit "$run_status"
fi

"$SIM_PY" "$ENTRY" --finalize-report
