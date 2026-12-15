from concurrent.futures import Future
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from boost.perception.policy_learning.decision_readout import sha256_file
from boost.perception.policy_learning.v2_absolute import matrix_to_rotation6
from boost.teleop.path_streaming.empty_grasp_recovery import EmptyGraspRecovery, HoldBand, RecoveryConfig, Sample
from boost.teleop.path_streaming import gc_v2_policy_source as source
from boost.teleop.path_streaming.graph_reentry import GraphReentry, ReentryGraph, build_stability, load_npz
from boost.teleop.path_streaming.graph_reentry_offline import matching_runs


@pytest.fixture
def pack(tmp_path):
    pack_root = tmp_path / "graph_pack"
    pack_root.mkdir()
    offset = np.array([.10, .02, 0])
    q = np.full(12, 5.4)
    q[3] = 5.0
    a = np.zeros((12, 128))
    a[:, 0] = [.90, .20, .05, .00, 1.50, 1.6, 1.7, 1.8, 2.0, 2.1, 2.2, 2.3]
    pad = np.zeros((12, 3))
    pad[:, 0] = [-.045, .014, .020, .05, 0, 0, 0, 0, 0, 0, 0, 0]
    rotvec = np.zeros((12, 3))
    rotvec[1, 2] = np.deg2rad(20.)
    rotation = Rotation.from_rotvec(rotvec).as_matrix()
    hand = pad - rotation @ offset
    r6 = matrix_to_rotation6(rotation)
    chunk = np.repeat(np.column_stack((hand, r6, np.full(12, 5.4)))[:, None], 5, axis=1)
    chunk[2, 0, 9] = 0
    np.savez(pack_root / "graph.npz", a=a, q=q, trial=np.repeat(np.arange(3), 4), row=np.tile(np.arange(4) * 5, 3),
             trial_names=np.array(["trial0", "trial1", "trial2"]), chunk=chunk, pad=pad, hand_p=hand, hand_r6=r6)
    config = {"o_f_tip": offset.tolist(), "theta": 4.6, "kappa": 20., "v_p_mm_per_row": 4.,
              "v_r_deg_per_row": 2., "row_dt_s": .04, "grip_eps": .24, "node_count": 12}
    (pack_root / "config.json").write_text(json.dumps(config))
    for name in ("identity_ref.npz", "edges_csr.npz", "p_transform.npz"):
        np.savez(pack_root / name)
    manifest = {file.name: sha256_file(file) for file in pack_root.iterdir()}
    (pack_root / "manifest.json").write_text(json.dumps(manifest))
    stability = tmp_path / "derived/stability.npz"
    assert build_stability(pack_root, stability)
    return pack_root, stability, offset


class Kin:
    def __init__(self, failures=0):
        self.failures = failures
        self.targets = []

    def ik_right_arm(self, _q29, target):
        self.targets.append(target)
        return SimpleNamespace(q_arm7=np.full(7, len(self.targets) * .02), failed=len(self.targets) <= self.failures)


def make_planner(pack, kin=None):
    root, stability, offset = pack
    return GraphReentry(root, stability, kin or Kin(), offset, np.full(7, -1.), np.full(7, 1.))


def test_matches_rewind_cost_and_relative_pose_against_hand_calculation(pack):
    planner = make_planner(pack)
    graph = planner.graph
    current = np.eye(4)
    current[:3, :3] = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    current[:3, 3] = [.11, -.22, .30]
    a = np.zeros(128)
    neighbors = graph.nearest(a[None], [5.4])[0]
    np.testing.assert_array_equal(neighbors[neighbors >= 0], [2, 4, 8])
    np.testing.assert_array_equal(graph.preceding_open(2), [0, 1])
    np.testing.assert_array_equal(graph.nearest(graph.a[[2]], [5.4], [0])[0, :2], [4, 8])
    plan, info = planner.plan(a, 5.4, np.zeros(29), current)
    assert info["reason"] == "graph_target"
    choice = plan.candidate
    assert (choice.trial, choice.row_j, choice.row_target) == ("trial0", 10, 5)
    assert choice.rewind_s == pytest.approx(.2)
    assert choice.match_rows == pytest.approx(1.)
    assert choice.move_mm == pytest.approx(6.)
    assert choice.move_deg == pytest.approx(20.)
    assert choice.move_rows == pytest.approx(11.5)
    assert choice.instability_rows == pytest.approx(0., abs=1e-12)
    assert choice.score_rows == pytest.approx(12.5)
    expected_r = Rotation.from_euler("z", 110, degrees=True).as_matrix()
    expected_pad = current[:3, 3] + current[:3, :3] @ graph.offset + [-.006, 0., 0.]
    np.testing.assert_allclose(plan.T_target[:3, :3], expected_r, atol=1e-12)
    np.testing.assert_allclose(plan.T_target[:3, 3], expected_pad - expected_r @ graph.offset, atol=1e-12)


def test_instability_of_identical_neighbors_and_one_grip_disagreement(pack):
    graph = ReentryGraph(pack[0])
    neighbors = np.full((3, 16), -1, dtype=int)
    neighbors[0, :2] = [4, 8]
    neighbors[1, :2] = [2, 8]
    neighbors[2, 0] = 8
    np.testing.assert_allclose(graph.instability(neighbors), [0., 1., np.inf], atol=1e-12)


def test_tries_next_ik_candidate_and_reports_total_failure(pack):
    kin = Kin(failures=1)
    plan, _ = make_planner(pack, kin).plan(np.zeros(128), 5.4, np.zeros(29), np.eye(4))
    assert len(kin.targets) == 2
    assert (plan.candidate.row_j, plan.candidate.row_target) == (10, 0)
    plan, info = make_planner(pack, Kin(failures=100)).plan(np.zeros(128), 5.4, np.zeros(29), np.eye(4))
    assert plan is None and info["reason"] == "ik_failed_all"
    plan, info = make_planner(pack).plan(np.zeros(128), 0., np.zeros(29), np.eye(4))
    assert plan is None and info["reason"] == "no_q_nodes"


def sample(t, arm, q=5.4):
    return Sample(round(t * 1e9), q, 0., 0., 5.4, False, np.full(7, arm), np.zeros(3))


@pytest.mark.parametrize("outcome", ["graph", "no_q_nodes", "plan_timeout"])
def test_graph_recovery_rejoins_original_back_state(outcome):
    support = SimpleNamespace(config={"q_open_ok": 5.})
    recovery = EmptyGraspRecovery(RecoveryConfig(reentry="graph"), support, HoldBand(9., 3.3, 3.06, 4.78))
    recovery.back_choice = {"arm_q7": np.full(7, .25), "decision_index": 1, "t": 0, "pad": np.zeros(3)}
    recovery._transition("OPEN", 1_000_000_000, "drop")
    command = recovery.step(sample(1.1, .13))
    assert command.state == "PLAN" and not command.close
    np.testing.assert_array_equal(command.arm, np.full(7, .13))
    if outcome == "graph":
        recovery.enter_back_target(sample(1.2, .14), np.full(7, .36), {"vision_obs_ns": 1_120_000_000})
        assert recovery.back_duration == pytest.approx(.44)
        target = .36
    else:
        if outcome == "no_q_nodes":
            recovery.plan_failed(sample(1.2, .14), outcome)
        else:
            assert recovery.step(sample(1.599, .13)).state == "PLAN"
            recovery.step(sample(1.6, .13))
        target = .25
    assert recovery.state == "BACK"
    np.testing.assert_array_equal(recovery.back_target, np.full(7, target))
    assert recovery.step(sample(2.2, target)) is None and recovery.state == "RUN"
    assert recovery.retries_used == 1 and recovery.plan_since is None
    event = next(e for e in recovery.drain_events() if e["type"] == "grasp_guard_reentry")
    assert event["reason"] == ("graph_target" if outcome == "graph" else outcome)


def test_cli_requires_recovery_and_pack():
    args = ["--dataset", "gray", "--policy", "gc_v3", "--motion-profile", "raw", "--check-artifacts"]
    with pytest.raises(SystemExit):
        source.parse_args([*args, "--recovery-reentry", "graph", "--empty-grasp-recovery"])
    with pytest.raises(SystemExit):
        source.parse_args([*args, "--recovery-reentry", "graph", "--graph-pack", "/graph"])
    assert source.parse_args(args).recovery_config.reentry == "history"
    assert source.parse_args([*args, "--recovery-reentry", "graph", "--graph-pack", "/graph",
                              "--empty-grasp-recovery"]).recovery_config.reentry == "graph"


def test_runtime_waits_for_post_open_images_and_ignores_old_session(monkeypatch, pack):
    support = SimpleNamespace(config={"q_open_ok": 5.})
    recovery = EmptyGraspRecovery(RecoveryConfig(reentry="graph"), support, HoldBand(9., 3.3, 3.06, 4.78))
    recovery._transition("OPEN", 1_000_000_000, "drop")
    recovery.step(sample(1.1, 0.))
    monkeypatch.setattr(source.time, "monotonic_ns", lambda: 1_200_000_000)
    planner = make_planner(pack)
    requests = []

    def submit(*request):
        requests.append(request)
        future = Future()
        future.set_result((np.zeros((2, 768)), np.zeros(128)))
        return future

    worker = SimpleNamespace(submit=submit)
    def tick(job=None, *, stamp=1_160_000_000, age=20., session="current"):
        history = [(stamp, None, None, None, ("head", "wrist"), [5., age])]
        return source.advance_graph_reentry(job, recovery, planner, worker, session, sample(1.2, 0.),
                                            history, np.zeros(29), np.eye(4), (180, None, None))

    assert tick(stamp=1_120_000_000, age=30.) is None and not requests
    old_job = tick(session="previous")
    assert len(requests) == 1 and recovery.state == "PLAN"
    job = tick(old_job)
    assert len(requests) == 2 and recovery.state == "PLAN"
    assert tick(job) is None and recovery.state == "BACK"
    event = next(r for r in recovery.drain_events() if r["type"] == "grasp_guard_reentry")
    assert event["vision_obs_ns"] == 1_140_000_000 and event["row_target"] == 5


def test_stability_is_cached_and_checks_manifest_and_payload(pack):
    assert not build_stability(pack[0], pack[1])
    mismatched = load_npz(pack[1])
    mismatched["pack_manifest_sha256"] = "old-pack-sha"
    np.savez(pack[1], **mismatched)
    with pytest.raises(ValueError, match="manifest SHA256 mismatch"):
        make_planner(pack)
    with (pack[0] / "config.json").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="Graph pack hash mismatch"):
        make_planner(pack)


def test_replay_filters_runs_by_checkpoint_and_readout(tmp_path):
    for label, policy, checkpoint_sha, readout_sha in [
        ("verified", "gc_v3", "checkpoint", "common"), ("oldpack", "gc_v3", "checkpoint", "other"),
        ("oldckpt", "gc_v3", "other", "common"), ("bc", "bc_v3", "checkpoint", "common"),
    ]:
        run = Path(tmp_path / label)
        run.mkdir()
        config = {"policy": policy, "checkpoint": "/model.pt", "hashes": {"/model.pt": checkpoint_sha},
                  "empty_grasp_recovery": True,
                  "grasp_support": {"config": {"q_open_ok": 5., "input_sha256": {"common.npz": readout_sha}}}}
        (run / "run.json").write_text(json.dumps(config))
        (run / "decisions.jsonl").touch()
    assert list(matching_runs(tmp_path, "checkpoint", "common")) == [(tmp_path / "verified", 5.)]
