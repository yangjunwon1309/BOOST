#!/usr/bin/env python3
"""Run one BOOST preparation process with a one-second process-tree PSS watch."""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import time
from pathlib import Path

import psutil


def process_tree_pss(root: int) -> tuple[int, int]:
    try:
        parent = psutil.Process(root)
        processes = [parent, *parent.children(recursive=True)]
    except psutil.Error:
        return 0, 0
    total = 0
    maximum = 0
    for process in processes:
        try:
            current = process.memory_full_info().pss
            total += current
            maximum = max(maximum, current)
        except psutil.Error:
            continue
    return total, maximum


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
    ap.add_argument("--max-process-pss", type=int)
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
    max_process_pss = 0
    samples = 0
    exceeded = False
    start = time.monotonic()
    with args.console.open("wb") as log:
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        while proc.poll() is None:
            sample, process_sample = process_tree_pss(proc.pid)
            max_pss = max(max_pss, sample)
            max_process_pss = max(max_process_pss, process_sample)
            samples += 1
            if sample > limit or (args.max_process_pss is not None and process_sample > args.max_process_pss):
                exceeded = True
                terminate_group(proc)
                break
            time.sleep(1.0)
        exit_code = proc.wait()
    try:
        console_text = args.console.read_text(encoding="utf-8", errors="replace")
    except OSError:
        console_text = ""
    worker_match = re.search(r'"worker_count"\s*:\s*(\d+)', console_text)
    overlay_match = re.search(r'"overlay_worker_count"\s*:\s*(\d+)', console_text)
    record = {
        "command": command,
        "memory_max_bytes": args.memory_max,
        "pss_limit_bytes": limit,
        "max_pss_bytes": max_pss,
        "max_individual_process_pss_bytes": max_process_pss,
        "max_process_pss_limit_bytes": args.max_process_pss,
        "worker_count": int(worker_match.group(1)) if worker_match else 1,
        "overlay_worker_count": int(overlay_match.group(1)) if overlay_match else None,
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
