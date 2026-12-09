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
    parser.add_argument("stage", choices=("state", "bc", "labels", "gc", "eval_real",
                                           "sim_data", "sim_calib", "sim_eval", "report"))
    args = parser.parse_args()
    if args.stage == "state":
        from boost.perception.policy_learning.v2_dataset import run_v2_state
        result = run_v2_state()
    elif args.stage == "bc":
        from boost.perception.policy_learning.v2_training import run_v2_training
        result = run_v2_training()
    elif args.stage == "gc":
        from boost.perception.policy_learning.v2_gc_training import run_v2_gc_training
        result = run_v2_gc_training()
    elif args.stage == "labels":
        from boost.perception.policy_learning.v2_labels import run_v2_labels
        result = run_v2_labels()
    elif args.stage == "eval_real":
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
    else:
        from boost.perception.policy_learning.v2_report import run_v2_report
        result = run_v2_report()
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
