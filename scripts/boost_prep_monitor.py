#!/usr/bin/env python3
"""Run one BOOST preparation process with a one-second process-tree PSS watch."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import time
from pathlib import Path

import psutil


def process_tree_pss(root: int) -> int:
    try:
        parent = psutil.Process(root)
        processes = [parent, *parent.children(recursive=True)]
    except psutil.Error:
        return 0
    total = 0
    for process in processes:
        try:
            total += process.memory_full_info().pss
        except psutil.Error:
            continue
    return total


def terminate_group(proc: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--memory-max", required=True, type=int)
    ap.add_argument("--record", required=True, type=Path)
    ap.add_argument("--console", required=True, type=Path)
    ap.add_argument("command", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        ap.error("missing process command")
    args.record.parent.mkdir(parents=True, exist_ok=True)
    args.console.parent.mkdir(parents=True, exist_ok=True)
    limit = int(args.memory_max * 0.8)
    max_pss = 0
    samples = 0
    exceeded = False
    start = time.monotonic()
    with args.console.open("wb") as log:
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        while proc.poll() is None:
            sample = process_tree_pss(proc.pid)
            max_pss = max(max_pss, sample)
            samples += 1
            if sample > limit:
                exceeded = True
                terminate_group(proc)
                break
            time.sleep(1.0)
        exit_code = proc.wait()
    record = {
        "command": command,
        "memory_max_bytes": args.memory_max,
        "pss_limit_bytes": limit,
        "max_pss_bytes": max_pss,
        "pss_samples": samples,
        "wall_time_s": time.monotonic() - start,
        "exit_code": exit_code,
        "pss_limit_exceeded": exceeded,
        "console": str(args.console),
    }
    args.record.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))
    return 137 if exceeded else exit_code


if __name__ == "__main__":
    raise SystemExit(main())
