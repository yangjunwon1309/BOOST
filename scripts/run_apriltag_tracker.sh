#!/usr/bin/env bash
set -euo pipefail

BOOST_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$BOOST_ROOT"
APRILTAG_CONFIG="${APRILTAG_CONFIG:-configs/perception/apriltag.yaml}"
exec python -u -m boost.perception.apriltag.tracker \
  --config "$APRILTAG_CONFIG" "$@"
