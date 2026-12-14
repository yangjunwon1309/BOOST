#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("state", "bc", "labels", "gc", "labels_abs", "gc_abs",
                                           "labels_abs_fullE", "gc_abs_fullE", "fullE_check", "eval_real",
                                           "sim_data", "sim_calib", "sim_eval", "report",
                                           "cmd_targets", "head_cache", "theia_base", "labels_cmd",
                                           "head_tokens", "bc_v3", "gc_v3", "check_v3", "bundle_v3",
                                           "sim_views", "sim_tokens", "gc_align", "check_gc_align",
                                           "sim_views_v2", "sim_tokens_v2", "gc_align_v2", "check_gc_align_v2",
                                           "parcel_follow", "labels_cmd_obj", "gc_obj", "check_gc_obj",
                                           "readout_pack", "v4_sim_wrist", "v4_rules", "v4_phase",
                                           "v4_align", "v4_graph", "v4_labels", "v4_gc", "v4_check"))
    args = parser.parse_args()
    from boost.perception.dataset_config import BOOST_DATASET
    if BOOST_DATASET == "gray" and args.stage in ("labels", "gc", "sim_eval"):
        parser.error(f"stage {args.stage!r} is not part of the gray absolute campaign")
    if BOOST_DATASET != "gray" and args.stage in ("labels_abs_fullE", "gc_abs_fullE", "fullE_check"):
        parser.error(f"stage {args.stage!r} is only available for BOOST_DATASET=gray")
    if BOOST_DATASET != "gray" and args.stage in ("cmd_targets", "head_cache", "theia_base", "labels_cmd",
                                                  "head_tokens", "bc_v3", "gc_v3", "check_v3", "bundle_v3",
                                                  "sim_views", "sim_tokens", "gc_align", "check_gc_align",
                                                  "sim_views_v2", "sim_tokens_v2", "gc_align_v2", "check_gc_align_v2",
                                                  "parcel_follow", "labels_cmd_obj", "gc_obj", "check_gc_obj",
                                                  "readout_pack", "v4_sim_wrist", "v4_rules", "v4_phase",
                                                  "v4_align", "v4_graph", "v4_labels", "v4_gc", "v4_check"):
        parser.error(f"stage {args.stage!r} is only available for BOOST_DATASET=gray")
    if args.stage == "state":
        from boost.perception.policy_learning.v2_dataset import run_v2_state
        result = run_v2_state()
    elif args.stage == "bc":
        from boost.perception.policy_learning.v2_training import run_v2_training
        result = run_v2_training()
    elif args.stage == "gc":
        from boost.perception.policy_learning.v2_gc_training import run_v2_gc_training
        result = run_v2_gc_training()
    elif args.stage == "labels_abs":
        from boost.perception.policy_learning.v2_labels_abs import run_v2_labels_abs
        result = run_v2_labels_abs()
    elif args.stage == "gc_abs":
        from boost.perception.policy_learning.v2_gc_abs_training import run_v2_gc_abs_training
        result = run_v2_gc_abs_training()
    elif args.stage == "labels_abs_fullE":
        from boost.perception.policy_learning.v2_labels_abs_fullE import run_v2_labels_abs_fullE
        result = run_v2_labels_abs_fullE()
    elif args.stage == "gc_abs_fullE":
        from boost.perception.policy_learning.v2_gc_abs_training import run_v2_gc_abs_training
        result = run_v2_gc_abs_training(variant="fullE")
    elif args.stage == "fullE_check":
        from boost.perception.policy_learning.v2_fullE_check import run_v2_fullE_check
        result = run_v2_fullE_check()
    elif args.stage == "labels":
        from boost.perception.policy_learning.v2_labels import run_v2_labels
        result = run_v2_labels()
    elif args.stage == "eval_real":
        if BOOST_DATASET == "gray":
            from boost.perception.policy_learning.v2_evaluate_abs import run_v2_real_evaluation_abs
            result = run_v2_real_evaluation_abs()
        else:
            from boost.perception.policy_learning.v2_evaluate import run_v2_real_evaluation
            result = run_v2_real_evaluation()
    elif args.stage in ("sim_data", "sim_calib", "sim_eval"):
        if args.stage == "sim_data":
            from boost.perception.policy_learning.v2_sim_data import run_sim_data_validation
            result = run_sim_data_validation()
        elif args.stage == "sim_calib":
            from boost.perception.policy_learning.v2_sim import run_sim_calibration
            result = run_sim_calibration()
        else:
            from boost.perception.policy_learning.v2_sim_eval import run_sim_proxy_evaluation
            result = run_sim_proxy_evaluation()
    elif args.stage == "readout_pack":
        from boost.perception.policy_learning.readout_pack import run_readout_pack
        result = run_readout_pack()
    elif args.stage in ("v4_sim_wrist", "v4_rules", "v4_phase", "v4_align", "v4_graph",
                        "v4_labels", "v4_gc", "v4_check"):
        import os
        os.environ.setdefault("HF_HUB_CACHE", "/home/yjw/data/boost/models/theia-base_hf_cache")
        os.environ.setdefault("HF_MODULES_CACHE", "/home/yjw/data/boost/models/theia-base_hf_modules")
        from boost.perception.policy_learning import gray_v4_phase
        result = {
            "v4_sim_wrist": gray_v4_phase.run_v4_sim_wrist,
            "v4_rules": gray_v4_phase.run_v4_rules,
            "v4_phase": gray_v4_phase.run_v4_phase,
            "v4_align": gray_v4_phase.run_v4_align,
            "v4_graph": gray_v4_phase.run_v4_graph,
            "v4_labels": gray_v4_phase.run_v4_labels,
            "v4_gc": gray_v4_phase.run_v4_gc,
            "v4_check": gray_v4_phase.run_v4_check,
        }[args.stage]()
    elif args.stage in ("cmd_targets", "head_cache", "theia_base", "labels_cmd",
                        "head_tokens", "bc_v3", "gc_v3", "check_v3", "bundle_v3",
                        "sim_views", "sim_tokens", "gc_align", "check_gc_align",
                        "sim_views_v2", "sim_tokens_v2", "gc_align_v2", "check_gc_align_v2",
                        "parcel_follow", "labels_cmd_obj", "gc_obj", "check_gc_obj"):
        import os
        os.environ.setdefault("HF_HUB_CACHE", "/home/yjw/data/boost/models/theia-base_hf_cache")
        os.environ.setdefault("HF_MODULES_CACHE", "/home/yjw/data/boost/models/theia-base_hf_modules")
        from boost.perception.policy_learning import v3_stages
        from boost.perception.policy_learning import v3_gc_align
        from boost.perception.policy_learning import v3_gc_obj
        from boost.perception.policy_learning import parcel_follow
        result = {
            "cmd_targets": v3_stages.run_cmd_targets,
            "head_cache": v3_stages.run_head_cache,
            "theia_base": v3_stages.run_theia_base,
            "labels_cmd": v3_stages.run_labels_cmd,
            "head_tokens": v3_stages.run_head_tokens,
            "bc_v3": v3_stages.run_bc_v3,
            "gc_v3": v3_stages.run_gc_v3,
            "check_v3": v3_stages.run_check_v3,
            "bundle_v3": v3_stages.run_bundle_v3,
            "sim_views": v3_gc_align.run_sim_views,
            "sim_tokens": v3_gc_align.run_sim_tokens,
            "gc_align": v3_gc_align.run_gc_align,
            "check_gc_align": v3_gc_align.run_check_gc_align,
            "sim_views_v2": v3_gc_align.run_sim_views_v2,
            "sim_tokens_v2": v3_gc_align.run_sim_tokens_v2,
            "gc_align_v2": v3_gc_align.run_gc_align_v2,
            "check_gc_align_v2": v3_gc_align.run_check_gc_align_v2,
            "parcel_follow": parcel_follow.run_parcel_follow,
            "labels_cmd_obj": v3_gc_obj.run_labels_cmd_obj,
            "gc_obj": v3_gc_obj.run_gc_obj,
            "check_gc_obj": v3_gc_obj.run_check_gc_obj,
        }[args.stage]()
    else:
        if BOOST_DATASET == "gray":
            from boost.perception.policy_learning.v2_report_abs import run_gray_report
            result = run_gray_report()
        else:
            from boost.perception.policy_learning.v2_report import run_v2_report
            result = run_v2_report()
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
