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
    parser.add_argument("stage", choices=("split", "tests", "ik"))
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
    from boost.perception.policy_learning.split import run_split

    result = run_split()
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
