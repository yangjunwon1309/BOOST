import pytest

from boost.teleop.path_streaming.real_policy_metrics import (
    NS,
    closed_intervals,
    evaluate_trials,
    policy_windows,
    read_trials,
    session_metrics,
    summarize,
)


def test_windows_require_healthy_path_and_preserve_fault_transition():
    def path(ns, mode, session=None, fault=None):
        return {"type": "path_status", "time_ns": ns, "mode": mode, "session": session, "fault": fault}

    rows = [path(1, "policy", "old", "stale"), path(2, "idle"), path(3, "policy", "new"),
            path(4, "policy", "new", "fault"), path(5, "idle"), path(6, "policy", "last"),
            {"type": "decision", "obs_ns": 7}]
    assert list(policy_windows(rows)) == [("new", 3, 5, False), ("last", 6, 8, True)]


def test_closed_intervals_reject_unknown_edges_and_long_gaps():
    samples_ms = [(0, True), (50, False), (100, True), (1000, True), (1050, False),
                  (1100, True), (1150, False), (1200, True)]
    samples = [(ms * 1_000_000, closed) for ms, closed in samples_ms]
    assert list(closed_intervals(samples)) == [(1_100_000_000, 1_150_000_000)]


def test_recovery_reopening_cannot_count_as_transport_proxy():
    def sample(ms, closed, z, proposal=False):
        return {"type": "decision" if proposal else "grasp_guard", "obs_ns": ms * 1_000_000,
                "applied_grip_rad": 3.5 if closed else 5.4, "z": z,
                "published": proposal, "right_grip": False if proposal else closed}

    rows = [sample(0, False, 0), sample(100, True, 0),
            {"type": "grasp_guard_classify", "obs_ns": 200_000_000, "t_close": 80_000_000,
             "classification": "held", "held": True},
            sample(200, True, 0), sample(300, True, .06), sample(400, True, .07, proposal=True),
            sample(500, False, .07)]
    _, _, attempts = session_metrics(rows, 4.6, 50, lambda row: row["z"], True)
    assert attempts[0]["held_lift_policy_open_proxy"]
    assert attempts[0]["close_to_open_s"] == pytest.approx(.4)

    rows.insert(-1, {"type": "grasp_guard_transition", "obs_ns": 450_000_000,
                     "state": "OPEN", "reason": "drop"})
    metrics, _, attempts = session_metrics(rows, 4.6, 50, lambda row: row["z"], True)
    assert not attempts[0]["held_lift_policy_open_proxy"]
    assert metrics["guard_drop_flags"] == 1


def test_formal_metrics_require_adjudication_and_use_success_times_only(tmp_path):
    runs = [{"run": "r", "sessions": [{"session": "s", "start_ns": 0, "end_ns": 30 * NS}]}]
    path = tmp_path / "episodes.csv"
    header = "run,session,episode_id,start_ns,end_ns,outcome\n"
    completed = f"r,s,a,0,{4 * NS},success\nr,s,b,{5 * NS},{15 * NS},failure\n"
    path.write_text(header + completed, encoding="utf-8")
    result = evaluate_trials(read_trials(path, runs)["r"], (2., 10.))
    assert result["success_rate"] == .5
    assert result["success_time_mean_s"] == 4.
    assert result["normalized_efficiency_gsr"] == .75

    path.write_text(header + completed + f"r,s,c,{20 * NS},{25 * NS},unknown\n", encoding="utf-8")
    result = evaluate_trials(read_trials(path, runs)["r"], (2., 10.))
    assert result["success_rate"] is None
    assert result["success_rate_bounds"] == [1 / 3, 2 / 3]
    assert result["normalized_efficiency_gsr"] is None

    path.write_text(header + completed + f"r,s,c,{14 * NS},{25 * NS},unknown\n", encoding="utf-8")
    with pytest.raises(ValueError, match="overlapping"):
        read_trials(path, runs)


def test_drag_checks_count_independently_from_held_grasps():
    rows = [
        {"type": "grasp_guard_drag", "accepted": True, "reason": "parcel_motion_confirmed"},
        {"type": "grasp_guard_drag", "accepted": False, "reason": "parcel_motion_unconfirmed"},
        {"type": "grasp_guard_transition", "from": "REGRASP_OPEN", "state": "RUN"},
    ]
    metrics, series, attempts = session_metrics(rows, 4.6, 50, None, True)
    result = summarize([(metrics, series)], attempts, None, False)
    assert result["drag_checks"] == 2
    assert result["drag_motion_confirmed"] == result["drag_regrasp_resumed"] == 1
    assert result["guard_held"] == 0
