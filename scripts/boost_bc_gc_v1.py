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
    parser.add_argument("stage", choices=("split", "tests", "ik", "data", "graph_train", "labels",
                                           "bc", "gc", "eval", "report", "diag_candidates",
                                           "tcn_head", "tcn_graph", "tcn_diag_z",
                                           "tcn_same_head", "tcn_same_graph", "tcn_same_diag",
                                           "tcn_align_head", "tcn_align_graph", "tcn_align_diag",
                                           "tcn_compare_report",
                                           "dual_graph_a1_5", "dual_graph_a2", "dual_graph_a3",
                                           "dual_diag_a1_5", "dual_diag_a2", "dual_diag_a3",
                                           "dual_report", "dual_nolw_head",
                                           "dual_nolw_pca_graph", "dual_nolw_align_graph",
                                           "dual_nolw_pca_diag", "dual_nolw_align_diag",
                                           "dual_nolw_graph_a1_5", "dual_nolw_graph_a2", "dual_nolw_graph_a3",
                                           "dual_nolw_diag_a1_5", "dual_nolw_diag_a2", "dual_nolw_diag_a3",
                                           "dual_nolw_report"))
    args = parser.parse_args()
    if args.stage == "tests":
        import unittest

        suite = unittest.defaultTestLoader.discover(
            str(ROOT / "tests"), pattern="test_policy_learning_*.py")
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if result.wasSuccessful() else 1
    if args.stage == "ik":
        from boost.perception.policy_learning.ik import run_ik_validation

        result = run_ik_validation()
        print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
        return 0
    if args.stage == "split":
        from boost.perception.policy_learning.split import run_split
        result = run_split()
    elif args.stage == "data":
        from boost.perception.policy_learning.dataset import run_data
        result = run_data()
    elif args.stage == "graph_train":
        from boost.perception.policy_learning.graph_train import run_graph_train
        result = run_graph_train()
    elif args.stage == "labels":
        from boost.perception.policy_learning.labels import run_labels
        result = run_labels()
    elif args.stage == "bc":
        from boost.perception.policy_learning.training import run_training
        result = run_training("bc")
    elif args.stage == "gc":
        from boost.perception.policy_learning.training import run_training
        result = run_training("gc")
    elif args.stage == "eval":
        from boost.perception.policy_learning.evaluate import run_evaluation
        result = run_evaluation()
    elif args.stage == "diag_candidates":
        from boost.perception.policy_learning.candidate_diag import run_candidate_diagnostic
        result = run_candidate_diagnostic()
    elif args.stage == "tcn_head":
        from boost.perception.policy_learning.tcn_head import run_tcn_head
        result = run_tcn_head()
    elif args.stage == "tcn_graph":
        from boost.perception.policy_learning.tcn_graph import run_tcn_graph
        result = run_tcn_graph()
    elif args.stage == "tcn_diag_z":
        from boost.perception.policy_learning.tcn_candidate_diag import run_tcn_candidate_diagnostic
        result = run_tcn_candidate_diagnostic()
    elif args.stage.startswith("tcn_same_"):
        from boost.perception.policy_learning.tcn_variants import (
            run_variant_diag, run_variant_graph, run_variant_head,
        )
        action = args.stage.removeprefix("tcn_same_")
        if action == "head":
            result = run_variant_head("tcn_same")
        elif action == "graph":
            result = run_variant_graph("tcn_same")
        else:
            result = run_variant_diag("tcn_same")
    elif args.stage.startswith("tcn_align_"):
        from boost.perception.policy_learning.tcn_variants import (
            run_variant_diag, run_variant_graph, run_variant_head,
        )
        action = args.stage.removeprefix("tcn_align_")
        if action == "head":
            result = run_variant_head("tcn_align")
        elif action == "graph":
            result = run_variant_graph("tcn_align")
        else:
            result = run_variant_diag("tcn_align")
    elif args.stage == "tcn_compare_report":
        from boost.perception.policy_learning.tcn_variant_report import run_tcn_variant_report
        result = run_tcn_variant_report()
    elif args.stage.startswith("dual_graph_"):
        from boost.perception.policy_learning.dual import run_dual_graph
        alpha = {"a1_5": 1.5, "a2": 2.0, "a3": 3.0}[args.stage.removeprefix("dual_graph_")]
        result = run_dual_graph(alpha)
    elif args.stage.startswith("dual_diag_"):
        from boost.perception.policy_learning.dual import run_dual_diag
        alpha = {"a1_5": 1.5, "a2": 2.0, "a3": 3.0}[args.stage.removeprefix("dual_diag_")]
        result = run_dual_diag(alpha)
    elif args.stage == "dual_report":
        from boost.perception.policy_learning.dual_report import run_dual_report
        result = run_dual_report()
    elif args.stage == "dual_nolw_head":
        from boost.perception.policy_learning.dual_nolw import run_dual_nolw_head
        result = run_dual_nolw_head()
    elif args.stage == "dual_nolw_pca_graph":
        from boost.perception.policy_learning.dual_nolw import run_dual_nolw_pca_graph
        result = run_dual_nolw_pca_graph()
    elif args.stage == "dual_nolw_align_graph":
        from boost.perception.policy_learning.dual_nolw import run_dual_nolw_align_graph
        result = run_dual_nolw_align_graph()
    elif args.stage == "dual_nolw_pca_diag":
        from boost.perception.policy_learning.dual_nolw import run_dual_nolw_pca_diag
        result = run_dual_nolw_pca_diag()
    elif args.stage == "dual_nolw_align_diag":
        from boost.perception.policy_learning.dual_nolw import run_dual_nolw_align_diag
        result = run_dual_nolw_align_diag()
    elif args.stage.startswith("dual_nolw_graph_"):
        from boost.perception.policy_learning.dual_nolw import run_dual_nolw_graph
        alpha = {"a1_5": 1.5, "a2": 2.0, "a3": 3.0}[args.stage.removeprefix("dual_nolw_graph_")]
        result = run_dual_nolw_graph(alpha)
    elif args.stage.startswith("dual_nolw_diag_"):
        from boost.perception.policy_learning.dual_nolw import run_dual_nolw_diag
        alpha = {"a1_5": 1.5, "a2": 2.0, "a3": 3.0}[args.stage.removeprefix("dual_nolw_diag_")]
        result = run_dual_nolw_diag(alpha)
    elif args.stage == "dual_nolw_report":
        from boost.perception.policy_learning.dual_nolw_report import run_dual_nolw_report
        result = run_dual_nolw_report()
    else:
        from boost.perception.policy_learning.report import run_report
        result = run_report()
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
