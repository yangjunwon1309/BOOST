from __future__ import annotations

import json

import numpy as np


def row_times(table) -> np.ndarray:
    recorded = table["recorded_monotonic_ns"].to_numpy(dtype=np.int64)
    age = table["robot_state_age_ms"].to_numpy(dtype=np.float64)
    return recorded - np.rint(age * 1e6).astype(np.int64)


def stable_close_phase(command_q: np.ndarray, threshold: float = 2.7) -> tuple[np.ndarray, list[dict]]:
    close = np.asarray(command_q, dtype=np.float64) < float(threshold)
    state = np.zeros(len(close), dtype=bool)
    transitions: list[dict] = []
    current = None
    for i in range(4, len(close)):
        window = close[i - 4 : i + 1]
        if not np.all(window == window[0]):
            state[i] = bool(current) if current is not None else False
            continue
        confirmed = bool(window[0])
        if current is None:
            current = confirmed
            state[i] = current
        elif confirmed != current:
            current = confirmed
            transitions.append({"index": i, "closed": current})
            state[i] = current
        else:
            state[i] = current
    if len(close):
        state[: min(4, len(close))] = state[min(4, len(close) - 1)]
    return state, transitions


def _median_filter_five(command_q: np.ndarray) -> np.ndarray:
    values = np.asarray(command_q, dtype=np.float64)
    if values.ndim != 1 or not np.all(np.isfinite(values)):
        raise ValueError("gripper command must be a finite float64 vector")
    smoothed = np.empty_like(values)
    for index in range(len(values)):
        smoothed[index] = np.median(values[max(0, index - 2):min(len(values), index + 3)])
    return smoothed


def segment_grasps(table, threshold_rule: str = "fixed_2p7") -> dict:
    if threshold_rule not in ("fixed_2p7", "trial_relative_mid"):
        raise ValueError(f"unsupported grasp threshold rule: {threshold_rule}")
    times = row_times(table)
    out = {}
    for side in ("left", "right"):
        cmd = table[f"dex1_{side}_cmd_q"].to_numpy(dtype=np.float64)
        measured = table[f"dex1_{side}_q"].to_numpy(dtype=np.float64)
        if threshold_rule == "fixed_2p7":
            open_level = closed_level = separation = None
            threshold = 2.7
            status = "ok"
            close, transitions = stable_close_phase(cmd, threshold=threshold)
        else:
            filtered = _median_filter_five(cmd)
            open_level = float(np.max(filtered)) if len(filtered) else None
            closed_level = float(np.min(filtered)) if len(filtered) else None
            separation = float(open_level - closed_level) if len(filtered) else None
            if separation is not None and separation < 1.0:
                threshold = None
                status = "no_grasp_small_separation"
                close = np.zeros(len(cmd), dtype=bool)
                transitions = []
            else:
                threshold = float((open_level + closed_level) / 2.0)
                status = "ok"
                close, transitions = stable_close_phase(cmd, threshold=threshold)
        events = []
        active = None
        initial_closed = bool(close[0]) if len(close) else False
        if initial_closed and len(close):
            active = {"arm": side, "t_c_ns": int(times[0]), "t_c_row": 0}
        for change in transitions:
            i, is_closed = int(change["index"]), bool(change["closed"])
            if is_closed:
                active = {"arm": side, "t_c_ns": int(times[i]), "t_c_row": i}
            elif active is not None:
                active["t_r_ns"] = int(times[i])
                active["t_r_row"] = i
                active["t_s_ns"] = int(times[i] + 500_000_000)
                active["t_s_row"] = int(np.searchsorted(times, active["t_s_ns"], side="left"))
                events.append(active)
                active = None
        if active is not None:
            active["t_r_ns"] = int(times[-1])
            active["t_r_row"] = len(times) - 1
            active["t_s_ns"] = int(times[-1] + 500_000_000)
            active["t_s_row"] = len(times)
            events.append(active)

        error = measured - cmd
        held_raw = close & (error > 0.12)
        held_starts = []
        begin = None
        for i, yes in enumerate(held_raw):
            if yes and begin is None:
                begin = i
            if begin is not None and (not yes or i == len(held_raw) - 1):
                end = i - 1 if not yes else i
                if end >= begin and int(times[end] - times[begin]) >= 100_000_000:
                    held_starts.append((begin, end))
                begin = None
        for event in events:
            t_r = event["t_r_ns"]
            candidates = [(a, b) for a, b in held_starts if int(times[a]) >= event["t_c_ns"] and int(times[a]) < t_r]
            if candidates:
                a, _ = candidates[0]
                t_e = int(times[a] + 200_000_000)
                if t_e <= t_r:
                    event["held_start_ns"] = int(times[a])
                    event["t_e_ns"] = t_e
                    event["t_e_row"] = int(np.searchsorted(times, t_e, side="left"))
                else:
                    event["t_e_ns"] = None
                    event["t_e_row"] = None
            else:
                event["t_e_ns"] = None
                event["t_e_row"] = None

        contacts = []
        for raw in table[f"{side}_hand_json"].to_numpy():
            try:
                parsed = json.loads(raw) if isinstance(raw, str) else {}
                values = parsed.get("contact", [])
                contacts.append(bool(any(values)))
            except (TypeError, json.JSONDecodeError):
                contacts.append(False)
        contact = np.asarray(contacts, dtype=bool)
        q_contact = held_raw
        out[side] = {
            "events": events,
            "phase": close.astype(np.uint8),
            "held": held_raw,
            "rule": threshold_rule,
            "o": open_level,
            "m": closed_level,
            "s": separation,
            "theta": threshold,
            "status": status,
            "contact_agreement_fraction": float(np.mean(contact == q_contact)) if len(contact) else None,
            "contact_samples": int(len(contact)),
        }
    return out
