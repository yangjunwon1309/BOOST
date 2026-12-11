#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
data_root=/home/url/data/boost
extra="$data_root/boost_eval_in/runtime_deps"
cv_dir="$data_root/boost_eval_in/preflight_tools/cv411"
analysis="$data_root/theia_sim_real_check"
export PYTHONPATH="$cv_dir:$extra:$extra/cmeel.prefix/lib/python3.12/site-packages:$analysis/deps:$PWD/external/g1_arm_teleop:$PWD:${PYTHONPATH:-}"
export HF_MODULES_CACHE="$analysis/hf_modules" HF_HUB_CACHE="$analysis/hf_cache" HF_HUB_OFFLINE=1
export BOOST_DATASET=gray BOOST_GRAY_ANALYSIS_ROOT="$data_root/boost_gray_analysis/prep_gray_v1"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec .pixi/envs/thor/bin/python -u -m boost.perception.policy_learning.build_gray_real_bundle \
  --derived-root "$data_root/derived/prep_gray_v1" \
  --source-data "$data_root/path_wrist_experiments/box_parcel_gray" \
  --theta-summary "$data_root/boost_gray_analysis/prep_gray_v1/grasp_rule/summary.json" \
  --head-source original \
  --output "$data_root/boost_eval_in_gray" "$@"
