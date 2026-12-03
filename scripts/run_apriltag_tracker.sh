#!/usr/bin/env bash
set -euo pipefail

BOOST_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$BOOST_ROOT"
exec python -u -m boost.perception.apriltag.tracker \
  --config configs/perception/apriltag.yaml "$@"
