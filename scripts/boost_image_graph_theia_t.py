#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from boost.perception.image_graph_theia_t.common import ImageGraphError


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("usage: boost_image_graph_theia_t.py {I1|I2|I3|I3-right|GSR-common|GSR-<rule>-a<alpha>|report}")
    stage=sys.argv[1]
    if stage == "I1":
        from boost.perception.image_graph_theia_t.embedding import run_i1
        function=run_i1
    elif stage == "I2":
        from boost.perception.image_graph_theia_t.state import run_i2
        function=run_i2
    elif stage == "I3":
        from boost.perception.image_graph_theia_t.graph import run_i3
        function=run_i3
    elif stage == "I3-right":
        from boost.perception.image_graph_theia_t.graph_right import run_i3_right
        function=run_i3_right
    elif stage == "GSR-common":
        from boost.perception.image_graph_theia_t.graph_gsr import run_common
        function=run_common
    elif stage.startswith("GSR-"):
        parts=stage.split("-",2)
        if len(parts)!=3 or not parts[2].startswith("a"):
            raise ImageGraphError(f"unsupported GSR graph stage: {stage}")
        from boost.perception.image_graph_theia_t.graph_gsr import run_graph
        try:
            alpha=float(parts[2][1:])
        except ValueError as exc:
            raise ImageGraphError(f"invalid GSR alpha in stage: {stage}") from exc
        result=run_graph(parts[1],alpha)
        print(json.dumps(result,ensure_ascii=False,sort_keys=True,separators=(",",":")))
        return 0
    elif stage == "report":
        from boost.perception.image_graph_theia_t.report import run_report
        function=run_report
    else:
        raise ImageGraphError(f"unsupported stage: {stage}")
    result=function()
    print(json.dumps(result,ensure_ascii=False,sort_keys=True,separators=(",",":")))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
