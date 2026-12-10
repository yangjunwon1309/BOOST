"""Process-local health monitoring and atomic outputs for sim evaluation v3."""

from __future__ import annotations

import csv
from collections import Counter
import json
import os
import re
import subprocess
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any


GPU_QUERY = (
    "nvidia-smi", "--query-gpu=temperature.gpu,utilization.gpu,memory.used",
    "--format=csv,noheader,nounits",
)
KERNEL_ERROR = re.compile(
    r"(?:NVRM:.*(?:\bXid\b|\b(?:error|failed|timeout)\b|fallen off the bus|API mismatch)"
    r"|nvidia-modeset:\s*ERROR)",
    re.IGNORECASE,
)
HEALTH_FIELDS = (
    "timestamp", "nvidia_smi_status", "gpu_temperature_c", "gpu_utilization_pct",
    "gpu_memory_used_mib", "rss_bytes", "kernel_log_source", "kernel_error_lines",
    "auto_stop", "stop_reason",
)


def gpu_sample(timeout_s: float = 10.0) -> dict[str, int]:
    result = subprocess.run(GPU_QUERY, capture_output=True, text=True, timeout=timeout_s, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"nvidia-smi exited {result.returncode}: {result.stderr.strip()}")
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if len(lines) != 1:
        raise RuntimeError(f"nvidia-smi returned {len(lines)} GPU rows; expected one")
    values = [int(float(part.strip())) for part in lines[0].split(",")]
    if len(values) != 3:
        raise RuntimeError(f"unexpected nvidia-smi row: {lines[0]}")
    return dict(zip(("gpu_temperature_c", "gpu_utilization_pct", "gpu_memory_used_mib"), values))


def _since_string(value: datetime) -> str:
    return value.astimezone().strftime("%Y-%m-%d %H:%M:%S")


def read_kernel_lines(since: datetime) -> tuple[str, list[str]]:
    since_arg = _since_string(since)
    dmesg = subprocess.run(
        ("dmesg", "--color=never", "--since", since_arg),
        capture_output=True, text=True, timeout=10, check=False,
    )
    if dmesg.returncode == 0:
        return "dmesg", [line for line in dmesg.stdout.splitlines() if line.strip()]
    journal = subprocess.run(
        ("journalctl", "-k", "--since", since_arg, "--no-pager", "-o", "cat"),
        capture_output=True, text=True, timeout=10, check=False,
    )
    if journal.returncode != 0:
        raise RuntimeError(
            "kernel log is unreadable with both dmesg and journalctl: "
            f"dmesg={dmesg.stderr.strip()}; journalctl={journal.stderr.strip()}"
        )
    return "journalctl", [line for line in journal.stdout.splitlines() if line.strip()]


def preflight_gpu_and_kernel() -> dict[str, Any]:
    sample = gpu_sample(timeout_s=10.0)
    source, lines = read_kernel_lines(datetime.now().astimezone() - timedelta(minutes=30))
    errors = [line for line in lines if KERNEL_ERROR.search(line)]
    if errors:
        raise RuntimeError(f"recent GPU kernel error found via {source}: {errors[-3:]}")
    return {
        "nvidia_smi": "pass", **sample,
        "kernel_log_source": source, "recent_kernel_error_count": 0,
        "recent_window_minutes": 30, "baseline_kernel_lines": lines,
    }


def process_rss_bytes(pid: int | None = None) -> int:
    status_path = Path(f"/proc/{pid or os.getpid()}/status")
    for line in status_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError(f"VmRSS is missing from {status_path}")


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        if path.exists():
            raise FileExistsError(f"refusing to overwrite completed output: {path}")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class GpuHealthMonitor:
    def __init__(self, csv_path: Path, memory_max_bytes: int,
                 baseline_kernel_lines: list[str], *, interval_s: float = 30.0):
        if memory_max_bytes <= 0:
            raise ValueError("MemoryMax must be a positive byte count")
        self.csv_path = csv_path
        self.memory_max_bytes = int(memory_max_bytes)
        self.interval_s = float(interval_s)
        self.started_wall = datetime.now().astimezone()
        self.stop_episode = threading.Event()
        self._stop_monitor = threading.Event()
        self._thread: threading.Thread | None = None
        self._seen_kernel_line_counts = Counter(baseline_kernel_lines)
        self._hot_samples = 0
        self._reason: str | None = None
        self._lock = threading.Lock()
        self._ensure_header()

    @property
    def stop_reason(self) -> str | None:
        with self._lock:
            return self._reason

    def _ensure_header(self) -> None:
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        if self.csv_path.exists() and self.csv_path.stat().st_size:
            return
        with self.csv_path.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=HEALTH_FIELDS)
            writer.writeheader()
            stream.flush()
            os.fsync(stream.fileno())

    def _set_stop(self, reason: str) -> None:
        with self._lock:
            if self._reason is None:
                self._reason = reason
        self.stop_episode.set()

    def request_stop(self, reason: str) -> None:
        """Request a normal stop while discarding the currently running episode."""
        self._set_stop(reason)

    def _append(self, row: dict[str, Any]) -> None:
        with self.csv_path.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=HEALTH_FIELDS)
            writer.writerow(row)
            stream.flush()
            os.fsync(stream.fileno())

    def _kernel_errors(self) -> tuple[str, list[str]]:
        source, lines = read_kernel_lines(self.started_wall)
        counts = Counter(lines)
        fresh = []
        for line, count in counts.items():
            new_count = count - self._seen_kernel_line_counts[line]
            if new_count > 0 and KERNEL_ERROR.search(line):
                fresh.extend([line] * new_count)
        self._seen_kernel_line_counts = counts
        return source, fresh

    def poll_once(self) -> dict[str, Any]:
        row: dict[str, Any] = {
            "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
            "nvidia_smi_status": "ok",
            "gpu_temperature_c": "", "gpu_utilization_pct": "", "gpu_memory_used_mib": "",
            "rss_bytes": "", "kernel_log_source": "", "kernel_error_lines": "",
            "auto_stop": "0", "stop_reason": "",
        }
        try:
            row.update(gpu_sample(timeout_s=10.0))
        except (subprocess.TimeoutExpired, OSError, RuntimeError) as exc:
            row["nvidia_smi_status"] = f"failed: {type(exc).__name__}: {exc}"
            self._set_stop("nvidia_smi_timeout_or_failure")
        try:
            row["rss_bytes"] = process_rss_bytes()
            if int(row["rss_bytes"]) > int(self.memory_max_bytes * 0.90):
                self._set_stop("rss_over_90_percent_of_MemoryMax")
        except (OSError, RuntimeError, ValueError) as exc:
            self._set_stop(f"rss_unavailable: {type(exc).__name__}")
        try:
            source, errors = self._kernel_errors()
            row["kernel_log_source"] = source
            row["kernel_error_lines"] = json.dumps(errors, ensure_ascii=False)
            if errors:
                self._set_stop("nvidia_kernel_error")
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
            row["kernel_log_source"] = f"failed: {type(exc).__name__}: {exc}"
            self._set_stop("kernel_log_unavailable")
        temperature = row["gpu_temperature_c"]
        if isinstance(temperature, int) and temperature >= 87:
            self._hot_samples += 1
        else:
            self._hot_samples = 0
        if self._hot_samples >= 2:
            self._set_stop("gpu_temperature_at_least_87C_twice")
        reason = self.stop_reason
        row["auto_stop"] = "1" if reason else "0"
        row["stop_reason"] = reason or ""
        self._append(row)
        return row

    def _run(self) -> None:
        while not self._stop_monitor.is_set():
            try:
                self.poll_once()
            except Exception as exc:
                self._set_stop(f"health_monitor_exception: {type(exc).__name__}: {exc}")
                return
            if self.stop_episode.is_set():
                return
            if self._stop_monitor.wait(self.interval_s):
                return

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("GPU health monitor was already started")
        self._thread = threading.Thread(target=self._run, name="sim-eval-v3-health", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop_monitor.set()
        if self._thread is not None:
            self._thread.join(timeout=15.0)

