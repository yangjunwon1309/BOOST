#!/usr/bin/env bash
set -euo pipefail

BOOST_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$BOOST_ROOT"

dds_interface="${DEX1_DDS_INTERFACE:-}"
if [[ -z "$dds_interface" ]]; then
  echo "Set DEX1_DDS_INTERFACE to the G1/Thor DDS network interface (for example, eth0)." >&2
  exit 2
fi
if [[ "$dds_interface" == "lo" || "$dds_interface" == "lo0" ]]; then
  echo "The Thor live Dex1 publisher refuses loopback; use the shared robot network interface." >&2
  exit 2
fi

exec python -u -m boost.control.dex1.publisher --publish "$@"
