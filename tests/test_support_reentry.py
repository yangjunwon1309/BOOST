from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from boost.teleop.path_streaming import gc_v2_policy_source as source
from boost.teleop.path_streaming import support_reentry as sr
from boost.teleop.path_streaming.empty_grasp_recovery import EmptyGraspRecovery, HoldBand, RecoveryConfig, Sample


def test_reconstruct_raw_tolerance_and_cross_trial_bridges():
    groups = {i: np.arange(i * 6, (i + 1) * 6) for i in range(3)}
    features = np.arange(18, dtype=np.float32)[:, None]
    raw, smooth = sr.node_tolerances(features, groups)
    np.testing.assert_array_equal(raw, np.ones(18))
    np.testing.assert_array_equal(smooth, np.ones(18))
    features[2, 0] = 1.5
    raw, _ = sr.node_tolerances(features, groups)
    np.testing.assert_array_equal(raw[:6], [1., 1., 1.5, 1.5, 1., 1.])

    trial = np.repeat(np.arange(3), 6)
    graph = SimpleNamespace(trial=trial, by_trial=groups)
    temporal = [(i, i - 1) for nodes in groups.values() for i in nodes[1:]]

    def matrix(pairs):
        row, col = np.asarray(pairs).T
        return csr_matrix((np.ones(len(row)), (row, col)), shape=(18, 18))

    left, right = sr.bridge_pairs(matrix(temporal), graph)
    np.testing.assert_array_equal(sr.cross_trial_support(trial, left, right), np.zeros(18))
    bridges = [(0, 2), (0, 6), (0, 7), (0, 12)]
    left, right = sr.bridge_pairs(matrix(temporal + bridges + [(b, a) for a, b in bridges]), graph)
    assert list(zip(left, right, strict=True)) == bridges
    support = sr.cross_trial_support(trial, left, right)
    assert support[0] == 2 and support[2] == 0 and support[6] == support[7] == support[12] == 1
    with pytest.raises(ValueError, match="temporal neighbor"):
        sr.bridge_pairs(matrix(temporal + [(0, 1)]), graph)


def support_planner():
    planner = sr.SupportReentry.__new__(sr.SupportReentry)
    trial = np.repeat(np.arange(3), 6)
    graph = SimpleNamespace(a=np.zeros((18, 128)), q=np.full(18, 5.4), names=np.array(["A", "B", "C"]),
                            trial=trial, row=np.tile(np.arange(6) * 5, 3), pad=np.zeros((18, 3)),
                            rotation=np.tile(np.eye(3), (18, 1, 1)), kappa=2., v_p=2., v_r=1., row_dt_s=.04)
    graph.pad[:3, 0] = [.030, .010, 0.]
    graph.a[:, 0] = np.r_[.1, .2, .9, np.full(15, 5.)]
    graph.q[2] = 5.
    graph.preceding_open = lambda j: np.arange(j + 1)
    graph.nearest = lambda *_: np.array([[2, -1]])
    planner.graph = graph
    planner.p = np.zeros_like(graph.a)
    planner.p[:, 0] = np.r_[.2, .3, .1, np.full(15, 5.)]
    planner.da, planner.dp = np.full(18, .5), np.full(18, .7)
    planner.alpha = 1.5
    planner.support = np.r_[12, 4, 2, np.zeros(15)].astype(np.int32)
    planner.saved = {"D_raw_a": np.full(18, .6), "D_raw_p": np.full(18, .4)}
    planner.offset = np.zeros(3)
    planner.lo, planner.hi = -np.ones(7), np.ones(7)
    return planner


def test_live_support_tolerances_bridge_count_and_ratios():
    planner = support_planner()
    planner.graph.trial[1] = 1
    state = {"a": np.zeros(128), "p": np.zeros(128), "q": 5.4}
    live = planner.live_support(state)
    assert live["Da"] == pytest.approx(.6) and live["Dp"] == pytest.approx(.4)
    assert live["bridge_count"] == 2 and live["support_live"] == 2 and live["bridge_trials"] == ["A", "B"]
    assert live["rho_a"] == pytest.approx(.2) and live["rho_p"] == pytest.approx(.25)


def test_support_ranking_requires_improvement_then_distance_and_ties():
    planner = support_planner()
    a = np.zeros(128)
    ranked, _ = planner.candidates(a, [2])
    assert [c.target_node for c in ranked] == [1, 0]
    assert ranked[0].support_target == 4 and ranked[0].score_rows == pytest.approx(6.8)
    planner.graph.pad[0, 0] = -.010
    ranked, _ = planner.candidates(a, [2])
    assert [c.target_node for c in ranked] == [0, 1]
    planner.support[0] = planner.support[1]
    ranked, _ = planner.candidates(a, [2])
    assert [c.target_node for c in ranked] == [1, 0]
    planner.support[2] = planner.support[1]
    plan, info = planner.plan({"a": a, "q": 5.4, "p": None}, np.zeros(29), np.eye(4))
    assert plan is None and info["reason"] == "no_better_support" and info["matches"][0]["max_open_support"] == 4


def test_support_ik_tries_next_preserving_relative_goal():
    planner = support_planner()
    outcomes = iter([True, False])
    planner.kin = SimpleNamespace(ik_right_arm=lambda *_: SimpleNamespace(failed=next(outcomes), q_arm7=np.full(7, .1)))
    state = {"a": np.zeros(128), "q": 5.4, "p": np.zeros(128)}
    plan, info = planner.plan(state, np.zeros(29), np.eye(4))
    assert info["reason"] == "support_target" and plan.candidate.target_node == 0
    assert plan.T_target[0, 3] == pytest.approx(.030) and plan.summary()["live"]["bridge_count"] == 2
    assert plan.summary()["dz_mm"] == 0. and "instability_rows" not in plan.summary()
    planner.kin = SimpleNamespace(ik_right_arm=lambda *_: SimpleNamespace(failed=True, q_arm7=np.zeros(7)))
    plan, info = planner.plan(state, np.zeros(29), np.eye(4))
    assert plan is None and info["reason"] == "ik_failed_all"


def sample(t, arm=.3):
    return Sample(round(t * 1e9), 5.4, 0., 0., 5.4, False, np.full(7, arm), np.zeros(3))


@pytest.mark.parametrize("outcome", ["target", "no_better_support", "timeout", "graph_fallback"])
def test_recovery_fallback_uses_current_pose_only_for_support(outcome):
    mode = "graph" if outcome == "graph_fallback" else "support"
    pack = SimpleNamespace(config={"q_open_ok": 5.})
    recovery = EmptyGraspRecovery(RecoveryConfig(reentry=mode), pack, HoldBand(5., 3.3, 3.06, 4.78))
    recovery.back_choice = {"arm_q7": np.full(7, .05), "decision_index": 1, "t": 0, "pad": np.zeros(3)}
    recovery._transition("OPEN", 1_000_000_000, "drop")
    assert recovery.step(sample(1.1)).state == "PLAN"
    if outcome == "target":
        recovery.enter_back_target(sample(1.2), np.full(7, .4), {})
        target = .4
    elif outcome == "timeout":
        recovery.step(sample(1.6))
        target = .3
    else:
        recovery.plan_failed(sample(1.2), "no_better_support")
        target = .3 if mode == "support" else .05
    assert recovery.state == "BACK"
    np.testing.assert_array_equal(recovery.back_target, np.full(7, target))
    assert recovery.step(sample(2.1, target)) is None and recovery.state == "RUN"
    event = next(r for r in recovery.drain_events() if r["type"] == "grasp_guard_reentry")
    assert event["mode"] == mode
    assert event["reason"] == {"target": "support_target", "timeout": "plan_timeout"}.get(outcome, "no_better_support")
    if outcome in ("timeout", "no_better_support"):
        assert event["in_place"] and event["move_mm"] == 0. and recovery.back_duration == pytest.approx(.2)


def test_support_cli_artifact_gates(tmp_path, monkeypatch):
    pack = tmp_path / "graph_pack"
    pack.mkdir()
    defaults = ["--dataset", "gray", "--policy", "gc_v3", "--motion-profile", "raw", "--check-artifacts",
                "--recovery-reentry", "support"]
    with pytest.raises(SystemExit):
        source.parse_args([*defaults, "--empty-grasp-recovery"])
    with pytest.raises(SystemExit):
        source.parse_args([*defaults, "--graph-pack", str(pack)])
    argv = [*defaults, "--empty-grasp-recovery", "--graph-pack", str(pack)]
    with pytest.raises(SystemExit):
        source.parse_args(argv)
    path = sr.default_support(pack)
    path.parent.mkdir()
    np.savez(path, pack_manifest_sha256="wrong")
    assert source.parse_args(argv).recovery_config.reentry == "support"
    monkeypatch.setattr(sr, "ReentryGraph", lambda path: SimpleNamespace(manifest_sha256="expected"))
    with pytest.raises(ValueError, match="manifest SHA256 mismatch"):
        sr.SupportReentry(Path(pack), path, None, np.zeros(3), -np.ones(7), np.ones(7))
