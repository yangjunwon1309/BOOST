import json
import time
from types import SimpleNamespace

import numpy as np
import pytest

from boost.teleop.path_streaming.graph_reentry import GraphReentry, ReentryCandidate
from boost.teleop.path_streaming.graph_reentry_diag import (
    consensus_curve, extract_retries, rank_rule, replay_input, summarize_retries,
)


def test_retry_events_match_close_open_resume_and_next_attempt(tmp_path):
    path = tmp_path / "decisions.jsonl"
    rows = []

    def record(kind, stamp, session="one", **fields):
        rows.append({"type": kind, "obs_ns": stamp, "session": session, **fields})

    def transition(stamp, origin, state, session="one"):
        record("grasp_guard_transition", stamp, session, state=state, **{"from": origin}, reason="test")

    q29 = [0.] * 29
    record("decision", 10, a=[.2] * 128, right_grip=False, grip_q_dq=[5.4, 0.], g1_q=q29)
    record("decision", 19, a=[.4] * 128, right_grip=False, grip_q_dq=[4.8, 0.], g1_q=q29)
    transition(20, "RUN", "CLOSE")
    record("grasp_guard", 25, q=.2, g1_q=q29)
    transition(35, "CLOSE", "OPEN")
    transition(42, "OPEN", "PLAN")
    record("grasp_guard", 48, q=5.3, g1_q=q29)
    record("grasp_guard_reentry", 50, reason="graph_target", trial="demo", row_j=2, row_target=2, a=[.6] * 128)
    record("grasp_guard", 50, q=5.4, g1_q=q29)
    transition(50, "PLAN", "BACK")
    transition(60, "BACK", "RUN")
    record("decision", 61, vision_obs_ns=59, a=[.8] * 128, grip_q_dq=[5.4, 0.], g1_q=q29)
    record("decision", 64, vision_obs_ns=62, a=[.9] * 128, grip_q_dq=[5.4, 0.], g1_q=q29)
    transition(75, "RUN", "CLOSE")
    transition(84, "CLOSE", "OPEN")
    transition(99, "OPEN", "STOP")
    transition(10, "RUN", "CLOSE", "two")
    transition(20, "DRAG_MOVE", "REGRASP_OPEN", "two")
    transition(35, "REGRASP_OPEN", "RUN", "two")
    path.write_text("".join(json.dumps(row) + "\n" for row in reversed(rows)) + '{"type":')
    attempts = [{"session": "one", "close_proposal_ns": stamp, "guard_held": held, "held_lift_policy_open_proxy": proxy}
                for stamp, held, proxy in [(20, False, False), (75, True, False), (95, True, True)]]

    retried, counted = extract_retries(path, "graph", 5., attempts)
    assert len(retried) == 1
    assert counted == {"close": 3, "stop": 1, "stop_after_open": 1, "open_without_resume": 0, "drag_regrasp_excluded": 1}
    event = retried[0]
    assert event["method"] == "graph_inplace" and event["pre"]["obs_ns"] == 10
    assert event["close_guard"]["obs_ns"] == 25 and event["resume"]["vision_ns"] == 62
    assert event["outcome"] == "held_other" and event["next_close_ns"] == 75
    assert event["later_success"] and event["closes_to_success"] == 2
    a_q_pose, _ = replay_input(event)
    np.testing.assert_array_equal(a_q_pose[0], [.6] * 128)
    assert a_q_pose[1:] == (5.3, q29)
    assert event["guard_at"]["q"] == 5.4


def candidate(node, target, match, motion, unstable):
    return ReentryCandidate(node, target, f"demo{node}", node * 5, target * 5, abs(node - target) * .2,
                            match, motion, motion, 0., unstable, match + motion + unstable)


def test_consensus_uses_exact_rows_required_support_and_shorter_tie():
    graph = SimpleNamespace(trial=np.repeat(np.arange(3), 3), row=np.tile(np.arange(3) * 5, 3),
                            closed=np.zeros((9, 5), dtype=bool))
    graph.closed[[0, 3], 0] = True
    u = np.array([0., 2., 4., 0., 6., 6., 100., 10., 8.])
    index = {(trial, row): node for node, (trial, row) in enumerate(zip(graph.trial, graph.row, strict=True))}
    matched = np.array([2, 5, 8])
    curve = consensus_curve(graph, u, matched, index)
    values, counts, pairs = curve
    assert counts == [3, 3, 1] + [0] * 8
    assert values == [6., 6.] + [None] * 9
    assert pairs[:3] == [{2: 2, 5: 5, 8: 8}, {2: 1, 5: 4, 8: 7}, {8: 6}]
    candidates = [candidate(2, 1, 0., 1., 2.), candidate(2, 2, 3., 0., 4.),
                  candidate(5, 5, 1., 0., 6.), candidate(8, 8, 2., 0., 8.)]
    planner = SimpleNamespace(candidates=lambda *_: candidates)
    ranked, reason = rank_rule("consensus", planner, np.zeros(128), matched, curve)
    assert reason is None and [(c.node, c.target_node) for c in ranked] == [(5, 5), (8, 8), (2, 2)]
    assert [c.score_rows for c in ranked] == [1., 2., 3.]
    assert rank_rule("consensus", planner, np.zeros(128), matched, ([None] * 11, counts, pairs)) == ([], "no_consensus")


def test_no_inplace_selects_next_candidate_with_same_ik_solver():
    planner = GraphReentry.__new__(GraphReentry)
    planner.lo, planner.hi = -np.ones(7), np.ones(7)
    planner.kin = SimpleNamespace(ik_right_arm=lambda *_: SimpleNamespace(q_arm7=np.zeros(7), failed=False))
    planner.graph = SimpleNamespace(rotation=np.repeat(np.eye(3)[None], 11, axis=0), pad=np.zeros((11, 3)))
    planner.offset = np.zeros(3)
    first = candidate(10, 10, 1., 0., 2.)
    second = candidate(10, 9, 1., 2., 3.)
    planner.candidates = lambda *_: [first, second]
    ranked, reason = rank_rule("no_inplace", planner, np.zeros(128), [10])
    plan, info = planner.solve_ranked(ranked, np.zeros(29), np.eye(4), time.perf_counter() - 10., timeout_s=None)
    assert reason is None and info["reason"] == "graph_target"
    assert plan.candidate == second and plan.elapsed_ms >= 10_000.


def test_tertles_are_pooled_and_empty_bins_remain_visible():
    rows = [{"standard": True, "mode": "history" if i % 2 else "graph",
             "method": "history_back" if i % 2 else "graph_inplace", "outcome": "success" if i % 2 else "not_held",
             "later_success": i % 3 == 0, "U_res": float(i), "delta_U": 0.} for i in range(9)]
    rows += [{"standard": False, "mode": "history", "method": "history_none", "outcome": "success",
              "later_success": True, "U_res": 100.}]
    r1, r2 = summarize_retries(rows)
    assert r1["standard"]["history_none"]["n"] == 0 and r1["all"]["history_none"]["n"] == 1
    u = r2["tertiles"]["U_res"]
    assert u["edges"] == pytest.approx([8. / 3., 16. / 3.])
    assert [b["n"] for b in u["all"]["bins"]] == [3, 3, 3]
    assert [b["counts"]["success"] for b in u["all"]["bins"]] == [1, 2, 1]
    assert [b["n"] for b in u["history"]["bins"]] == [1, 2, 1]
    assert [b["later_success"] for b in u["graph"]["bins"]] == [1, 0, 1]
    assert [b["n"] for b in r2["tertiles"]["delta_U"]["all"]["bins"]] == [9, 0, 0]
    assert r2["tertiles"]["d_mm"]["all"]["missing"] == 9
