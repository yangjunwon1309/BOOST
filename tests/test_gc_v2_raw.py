import json
from types import SimpleNamespace

import numpy as np
import pytest

from boost.perception.policy_learning import gray_real_bundle
from boost.teleop.path_streaming import gc_v2_control as control


NOW = 10_000_000_000
QUAT = np.array([1., 0., 0., 0.])


class Socket:
    incoming = None

    def send_json(self, payload, **kwargs):
        self.last = payload


@pytest.fixture
def gate(monkeypatch):
    monkeypatch.setattr(control, "socket_latest", lambda *_: Socket())
    monkeypatch.setattr(control, "receive", lambda socket: socket.incoming)
    gate = control.PolicyGate(None, control.load_config(control.CONFIG, "raw"))
    gate.ready = {"time_ns": NOW, "policy": "gc_abs", "hand_grips": [False, False]}
    q = np.zeros(29)
    q[control.RIGHT] = (gate.lo + gate.hi) / 2
    gate.arm(q, QUAT, NOW, None)
    return gate, q


def plan(gate, target, seq, obs, close=True):
    return {"session": gate.session, "policy": "gc_abs", "schema": control.PLAN_SCHEMA,
            "sequence": seq, "obs_ns": obs, "expires_ns": obs + control.RAW_TIMEOUT_NS,
            "target_q": target.tolist(), "right_grip": close, "grip_rad": 0. if close else 5.4,
            "anchor_sequence": -500, "start_q": [100.] * 7, "ik_failed": True, "ik_position_m": 1.}


def tick(gate, q, now, age=0, quat=QUAT, gyro=(0., 0., 0.)):
    result = gate.tick(q, quat, gyro, age, now)
    gate.inbox.incoming = None
    return result


def test_raw_targets_direct_grip_clipping_and_held_left(gate, caplog):
    gate, q = gate
    measured = q.copy()
    measured[control.LEFT] += .5
    for seq, (target, close) in enumerate(((gate.hi, True), (gate.lo, False), (gate.hi + 1, True)), 1):
        now = NOW + seq * 40_000_000
        gate.inbox.incoming = plan(gate, target, seq, now, close)
        command = tick(gate, measured, now)
        np.testing.assert_array_equal(command[control.RIGHT], np.clip(target, gate.lo, gate.hi))
        np.testing.assert_array_equal(command[control.LEFT], q[control.LEFT])
        assert gate.right_grip is close
        assert not gate.paused
    assert "Clipped raw right-arm target" in caplog.text


def test_raw_ignores_posture_tracking_and_expired_plan(gate):
    gate, q = gate
    gate.inbox.incoming = plan(gate, gate.hi, 1, NOW + 200_000_000)
    tick(gate, q, NOW + 200_000_000)
    measured = q.copy()
    measured[0] += .3
    measured[15] += np.deg2rad(170)
    measured[control.RIGHT] = gate.hi - .5
    gate.inbox.incoming = plan(gate, gate.lo, 2, NOW)
    angle = np.deg2rad(10) / 2
    command = tick(gate, measured, NOW + 1_100_000_000, age=900_000,
                   quat=(np.cos(angle), np.sin(angle), 0., 0.), gyro=(1., 0., 0.))
    np.testing.assert_array_equal(command[control.RIGHT], gate.hi)
    assert gate.sequence == 1 and not gate.paused
    tick(gate, measured, NOW + 1_110_000_000, age=900_000, quat=[np.nan] * 4, gyro=[np.nan] * 3)
    assert not gate.paused


@pytest.mark.parametrize("reason", ["state_age", "nonfinite", "plan_gap", "fault"])
def test_raw_hold_and_recover(gate, reason):
    gate, q = gate
    gate.inbox.incoming = plan(gate, gate.hi, 1, NOW)
    tick(gate, q, NOW)
    now = NOW + (1_100_000_000 if reason == "plan_gap" else 900_000_000)
    measured = q.copy()
    measured[control.RIGHT] -= .25
    if reason == "nonfinite":
        measured[-1] = np.nan
    elif reason == "fault":
        gate.inbox.incoming = {"session": gate.session, "fault": "camera age 1100 ms"}
    command = tick(gate, measured, now, age=1_100_000 if reason == "state_age" else 900_000)
    assert gate.paused
    if reason == "nonfinite":
        np.testing.assert_array_equal(command[control.RIGHT], q[control.RIGHT])
    else:
        np.testing.assert_array_equal(command[control.RIGHT], measured[control.RIGHT])
    gate.inbox.incoming = plan(gate, gate.lo, 2, now + 1)
    command = tick(gate, q, now + 1)
    np.testing.assert_array_equal(command[control.RIGHT], gate.lo)
    assert not gate.paused


def test_grasp_guard_fault_remains_until_fresh_plan(gate):
    gate, q = gate
    gate.inbox.incoming = plan(gate, gate.hi, 1, NOW)
    tick(gate, q, NOW)
    reason = "grasp_guard: grasp not supported after 2 retries"
    gate.inbox.incoming = {"session": gate.session, "fault": reason}
    tick(gate, q, NOW + 100_000_000)
    assert gate.paused and gate.fault == reason
    tick(gate, q, NOW + control.RAW_TIMEOUT_NS + 1)
    assert gate.paused and gate.fault == reason
    now = NOW + control.RAW_TIMEOUT_NS + 2
    gate.inbox.incoming = plan(gate, gate.lo, 2, now)
    tick(gate, q, now)
    assert not gate.paused and gate.fault is None


def test_raw_initial_watchdog(gate):
    gate, q = gate
    tick(gate, q, NOW + 900_000_000)
    assert not gate.paused
    tick(gate, q, NOW + 1_100_000_000)
    assert gate.paused


def test_raw_lpf_override_lasts_only_while_policy_target_is_active(gate):
    gate, q = gate
    gate.inbox.incoming = {**plan(gate, gate.hi, 1, NOW), "arm_smoothing_tau": 0.0}
    tick(gate, q, NOW)
    assert gate.outbox.last["arm_lpf_override_supported"] is True
    assert gate.arm_smoothing_tau == 0.0
    tick(gate, q, NOW + 200_000_000)
    assert gate.arm_smoothing_tau == 0.0
    gate.inbox.incoming = {**plan(gate, gate.lo, 2, NOW + 300_000_000), "arm_smoothing_tau": -1.0}
    tick(gate, q, NOW + 300_000_000)
    assert gate.sequence == 1 and gate.arm_smoothing_tau == 0.0
    tick(gate, q, NOW + control.RAW_TIMEOUT_NS + 1)
    assert gate.paused and gate.arm_smoothing_tau is None
    gate.inbox.incoming = {**plan(gate, gate.lo, 2, NOW + control.RAW_TIMEOUT_NS + 2), "arm_smoothing_tau": 0.02}
    tick(gate, q, NOW + control.RAW_TIMEOUT_NS + 2)
    assert gate.arm_smoothing_tau == 0.02
    now = NOW + control.RAW_TIMEOUT_NS + 3
    gate.inbox.incoming = plan(gate, gate.lo, 3, now)
    tick(gate, q, now)
    assert gate.sequence == 3 and gate.arm_smoothing_tau is None
    gate.stop("operator stop")
    assert gate.arm_smoothing_tau is None


def test_ready_return_replaces_policy_and_holds_both_arms_at_zero(gate):
    gate, q = gate
    q[:15] = .2
    q[control.LEFT] = -.4
    obsolete_plan = plan(gate, gate.hi, 1, NOW)
    zero = np.zeros(29)
    duration = gate.return_to_ready(q, zero, 0, NOW, (True, False))
    assert gate.mode == "return_ready" and gate.session is None
    assert (gate.left_grip, gate.right_grip) == (True, False)
    assert gate.arm_smoothing_tau is None
    np.testing.assert_array_equal(tick(gate, q, NOW), q)

    with pytest.raises(ValueError, match="still returning"):
        gate.arm(q, QUAT, NOW, (True, False))
    gate.inbox.incoming = obsolete_plan
    halfway = tick(gate, q, NOW + int(duration * 5e8))
    np.testing.assert_allclose(halfway[control.ARM_JOINTS], q[control.ARM_JOINTS] / 2., atol=1e-8)
    np.testing.assert_array_equal(halfway[:15], q[:15])
    assert gate.outbox.last["mode"] == "return_ready"
    ended = gate.outbox.last["last_episode_end"]
    assert ended == {"session": obsolete_plan["session"], "start_ns": NOW, "end_ns": NOW,
                     "end_key": "z", "end_reason": "return_ready"}

    reached = NOW + int(duration * 1e9) + 1
    np.testing.assert_array_equal(tick(gate, q, reached)[control.ARM_JOINTS], np.zeros(14))
    assert gate.ready_reached
    np.testing.assert_array_equal(tick(gate, q, reached + 2_000_000)[control.ARM_JOINTS], np.zeros(14))
    gate.ready["time_ns"] = reached
    gate.arm(q, QUAT, reached, (True, False))
    assert gate.mode == "policy" and gate.session != obsolete_plan["session"]
    tick(gate, q, reached)
    assert gate.outbox.last["episode_start_ns"] == reached
    assert gate.outbox.last["last_episode_end"] == ended


def test_ready_return_requires_fresh_state_and_clears_on_stop(gate):
    gate, q = gate
    with pytest.raises(ValueError, match="fresh G1"):
        gate.return_to_ready(q, np.zeros(29), control.READY_STATE_MAX_AGE_US + 1, NOW, None)
    assert gate.mode == "policy"
    gate.return_to_ready(q, np.zeros(29), 0, NOW, None)
    assert tick(gate, q, NOW + 1, age=control.READY_STATE_MAX_AGE_US + 1) is None
    assert gate.fault == "G1 joint state stale during ready return" and gate.mode == "idle"
    gate.return_to_ready(q, np.zeros(29), 0, NOW, None)
    gate.stop("operator stop")
    assert tick(gate, q, NOW + 1) is None


def test_ready_return_accepts_bridge_grip_targets_before_policy_messages(gate):
    gate, q = gate
    gate.stop("new PATH session")
    gate.ready = None
    gate.return_to_ready(q, np.zeros(29), 0, NOW, (False, True))
    np.testing.assert_array_equal(tick(gate, q, NOW), q)
    assert (gate.left_grip, gate.right_grip) == (False, True)


def test_policy_raw_fault_only_on_stale_input(monkeypatch):
    from boost.teleop.path_streaming import gc_v2_policy_source as source

    cfg = control.load_config(control.CONFIG, "raw")
    monkeypatch.setattr(source, "Workspace", lambda *_: pytest.fail("Workspace must not be created"))
    assert source.make_workspace(None, cfg, True) is None
    publisher = Socket()
    records = []
    frame = lambda sequence, stamp: SimpleNamespace(sequence=sequence, receive_monotonic_ns=stamp)
    clocks = SimpleNamespace(map=lambda _name, item, _now: (item.receive_monotonic_ns, 0))
    with pytest.raises(source.FramePairUnavailable) as skew:
        source.match_camera_frames([[frame(1, NOW)], [frame(2, NOW - 80_000_000)]], clocks, cfg, [-1, -1], NOW)
    target, eligible = source.raw_target(np.arange(7.), np.zeros(7), np.ones(7), 200, 1000)
    np.testing.assert_array_equal(target, [0., 1., 1., 1., 1., 1., 1.])
    assert eligible  # A finite IK output remains eligible even when its solver reports failure.
    _, eligible = source.raw_target(target, np.zeros(7), np.ones(7), 1001, 1000)
    assert not eligible
    for error in (skew.value, ValueError("deadline exceeded"), RuntimeError("IK exception")):
        source.report_raw_rejection(publisher, records.append, "session", NOW, error, {})
    assert not hasattr(publisher, "last")
    source.check_collector_age(NOW, NOW - 900_000_000, True)
    with pytest.raises(source.StaleInput) as stale:
        source.check_collector_age(NOW, NOW - 1_100_000_000, True)
    source.report_raw_rejection(publisher, records.append, "session", NOW, stale.value, {})
    assert publisher.last["fault"] == str(stale.value)
    assert len(records) == 4 and all(record["type"] == "reject" for record in records)


def test_gray_bundle_integrity(tmp_path):
    for name in gray_real_bundle.ARTIFACTS:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture")
    (tmp_path / "real_config.json").write_text(json.dumps({
        "dataset": "gray", "grip_close_threshold_rad": 4.6, "theta_source": "fixture",
    }))
    (tmp_path / "manifest.json").write_text(json.dumps({"sha256": gray_real_bundle.bundle_hashes(tmp_path)}))
    assert gray_real_bundle.verify_bundle(tmp_path) == 4.6
    (tmp_path / "identity.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA256 mismatch: identity.json"):
        gray_real_bundle.verify_bundle(tmp_path)


def test_gray_bundle_rebuilds_cached_state_and_actions(tmp_path, monkeypatch):
    import torch

    from boost.perception.policy_learning import build_gray_real_bundle as builder
    from boost.perception.policy_learning.flow_model import ConditionalFlowVectorField
    from boost.perception.policy_learning.ik import G1Dex1Model
    from boost.perception.policy_learning.v2_absolute import matrix_to_rotation6

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    for cache in (builder.runtime._projection_centers, builder.runtime._pca_stats, builder.runtime._load_policy):
        cache.cache_clear()
    for name in ("POLICY_ROOT", "NORM_PATH", "GRAPH_ROOT", "PCA_ROOT", "EMBED_ROOT"):
        monkeypatch.setattr(builder.runtime, name, getattr(builder.runtime, name))
    derived, source, out = (tmp_path / name for name in ("derived", "trials", "bundle"))
    pca, emb = (derived / "img_graph_theia_t" / name for name in ("graph", "emb"))
    policy = derived / "policy_v2"
    for directory in (pca, emb, policy / "data"):
        directory.mkdir(parents=True)
    trials, cameras = ("train", "held"), ("head", "right_wrist")
    for trial in trials:
        folder = source / trial
        folder.mkdir(parents=True)
        (folder / "frame.jpg").write_bytes(b"cached frame fixture")
        (folder / "images_index.csv").write_text(
            "camera,sequence,capture_monotonic_time_ns,receive_monotonic_ns,file\n"
            "head,0,100,100,frame.jpg\nright_wrist,0,100,100,frame.jpg\n")
        np.savez(emb / f"{trial}.npz", **{f"{c}_frame_sequence": [0] for c in cameras},
                 **{f"{c}_pooled": np.zeros((1, 768), dtype=np.float16) for c in cameras})
    for camera in cameras:
        np.savez(pca / f"pca_{camera}.npz", mean=np.zeros(768), std=np.ones(768), components=np.eye(64, 768))
    np.savez(pca / "nodes.npz", trial_names=trials, trial=[0, 1], head_sequence=[0, 0], right_wrist_sequence=[0, 0])
    (pca / "time_align.json").write_text(json.dumps({"per_trial": {
        trial: {camera: {"offset_ns": 0} for camera in cameras} for trial in trials}}))
    theta = tmp_path / "grasp_summary.json"
    theta.write_text(json.dumps({"per_trial": {"train": {"arms": {"right": {"theta": 4.6}}}}}))
    kin = G1Dex1Model()
    arm = (kin.arm_lower + kin.arm_upper) / 2
    q29 = np.r_[np.zeros(22), arm]
    ee = kin.forward(q29)
    stats = {"state": np.zeros(156), "action": np.r_[arm, 4.7], "z": np.zeros(7),
             "abs": np.r_[ee[:3, 3], matrix_to_rotation6(ee[:3, :3]), 4.7]}
    np.savez(policy / "norm.npz", **{f"{k}_mean": v.astype(np.float32) for k, v in stats.items()},
             **{f"{k}_std": np.ones_like(v, dtype=np.float32) for k, v in stats.items()})
    np.savez(policy / "data/rows.npz", states=np.zeros((8, 156), np.float32), state_raw=np.zeros((8, 156), np.float32),
             train_mask=np.arange(8) < 4, row_trial=np.repeat([0, 1], 4), row_ids=np.tile(np.arange(4), 2),
             row_times_ns=np.arange(100, 108), trial_names=trials, q29=np.tile(q29, (8, 1)),
             arm_command=np.tile(arm, (8, 1)), zhat_raw=np.zeros((8, 7), np.float32), mprev=np.arange(8) % 2)
    for name, condition, output in (("bc", 156, 8), ("gc_abs", 164, 10)):
        (policy / name).mkdir()
        model = ConditionalFlowVectorField(condition, output)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
        for step in gray_real_bundle.CHECKPOINT_STEPS:
            torch.save(model.state_dict(), policy / name / f"ema_{step}.pt")
    try:
        builder.make_bundle(SimpleNamespace(derived_root=derived, source_data=source, theta_summary=theta), out)
        assert gray_real_bundle.verify_bundle(out) == 4.6
        identity = json.loads((out / "identity.json").read_text())
        assert [row["global_row"] for row in identity["rows"]] == [4, 5, 6, 7]
        assert all(row["trial"] == "held" for row in identity["rows"])
    finally:
        for cache in (builder.runtime._projection_centers, builder.runtime._pca_stats, builder.runtime._load_policy):
            cache.cache_clear()
