#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from boost.perception.object_pose_graph.common import InputError
from boost.perception.object_pose_graph.graph import run_p7
from boost.perception.object_pose_graph.preprocess import run_p0
from boost.perception.object_pose_graph.stages import run_p1, run_p2, run_p4
from boost.perception.object_pose_graph.trajectory import run_p5
from boost.perception.object_pose_graph.validation import run_p6


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("usage: boost_object_pose_graph.py {P0|P1|P2|P4|P5|P6|P7|report}")
    stage = sys.argv[1]
    functions = {
        "P0": run_p0,
        "P1": run_p1,
        "P2": run_p2,
        "P4": run_p4,
        "P5": run_p5,
        "P6": run_p6,
        "P7": run_p7,
    }
    if stage == "report":
        from boost.perception.object_pose_graph.report import run_report
        result = run_report()
    elif stage in functions:
        result = functions[stage]()
    else:
        raise InputError(f"unsupported stage: {stage}")
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
    if stage == "P2" and not result.get("continue_to_p5", False):
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
