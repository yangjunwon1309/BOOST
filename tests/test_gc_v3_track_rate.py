import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from boost.teleop.path_streaming import gc_v2_policy_source as source
from boost.teleop.path_streaming.empty_grasp_recovery import HoldBand, RecoveryConfig


@pytest.mark.parametrize(("preemption", "flow_hz"), [(None, None), (None, 5.), (None, 8.33), ("session", None),
                                                      ("grasp", None), ("ik", None), ("drag", None),
                                                      ("selection", None), ("selection_ik", None),
                                                      ("state_log", None), ("state_log_no_pack", None)])
def test_waypoint_control_continues_while_flow_is_busy(monkeypatch, tmp_path, preemption, flow_hz):
    frames = [SimpleNamespace(sequence=1, capture_monotonic_time_ns=1, bgr=None)] * 2
    blocked = threading.Event()
    release = threading.Event()
    records, packets = [], []
    session = "first"
    began = None
    calls = 0
    sent_close = False
    guard_fault = None
    began_test = time.monotonic()
    lpf_enabled = preemption in ("grasp", "drag") or flow_hz == 5.
    continuity = preemption in ("selection", "selection_ik")
    state_log = preemption in ("state_log", "state_log_no_pack")
    snapshots, selected_samples, executor_chunks = [], [], []

    def robot(x=0.):
        q = np.zeros(29)
        q[22] = x
        return SimpleNamespace(q=q, dq=np.zeros(29), lowstate_sequence=time.monotonic_ns(),
                               arm_lpf_override_supported=lpf_enabled)

    def observation(*_):
        now = time.monotonic_ns()
        # The vision collector sees an unchanged wrist pose at 25 Hz.
        stamp = now - now % source.TICK_NS
        latest = (stamp, robot(), (5.3, 0.), 5.4, frames, [10., 10.], 0., {})
        history = tuple((stamp - i * source.TICK_NS, *latest[1:]) for i in reversed(range(6)))
        return history, None, 0

    def measured(*_):
        # A subsequent hardware state reaches k1 while another chunk is computing.
        ages = {"right Dex1": 0.}
        if preemption == "drag":
            ages.update({"G1": 0., "G1 bridge": 0., "right Dex1 command": 0.})
            q = float(packets[-1]["target_q"][0]) if packets else 0.
            return time.monotonic_ns(), robot(q), (.62 if sent_close else 5.3, 0.), (
                0. if sent_close else 5.4), ages, None
        x = .03 if blocked.is_set() else 0.
        if preemption == "ik" and any(r["type"] == "executor_hold" for r in records):
            x = .06
        return time.monotonic_ns(), robot(x), (5.3, 0.), 5.4, ages, None

    class FakeVision:
        def __init__(self, *_):
            pass

        def predict(self, *inputs):
            nonlocal calls
            calls += 1
            if continuity:
                select_input = inputs[-1]
                snapshots.append(select_input)
                batch = np.tile([0., 0., 0., 1., 0., 0., 0., 1., 0., 5.4], (3, 5, 1))
                batch[:, :, 0] = np.arange(5) * .02 + np.array([0., .005, .035])[:, None]
                if preemption == "selection_ik" and calls == 2:
                    batch[:, :, 0] += .25
                inference = SimpleNamespace(sample_v3=lambda *_, **__: batch)
                state = np.zeros(220)
                action, info = source.predict_continuous_chunk(
                    inference, state, np.zeros(7), False, select_input, 1.,
                )
                selected_samples.append(batch[1 + info["index"]].copy())
                return state, action, 0., None, None, None, 0., info
            if preemption == "drag":
                chunk = np.tile([0., 0., 0., 1., 0., 0., 0., 1., 0., .62], (5, 1))
                chunk[:, 0] = np.arange(5) * .015
                return np.zeros(156), chunk, 0., None, None, None, 0., None
            if calls == 2:
                blocked.set()
                assert release.wait(1.0), "control loop stopped polling during Flow"
            chunk = np.tile([0., 0., 0., 1., 0., 0., 0., 1., 0., 5.4], (5, 1))
            chunk[:, 0] = np.arange(5) * .03
            if calls == 2 and preemption is not None and not state_log:
                chunk[:, 0] += .12
            if preemption == "grasp":
                chunk[2:, 9] = 0.
            if state_log and calls == 1:
                return np.zeros(156), chunk, 0., np.ones((2, 768)), np.ones(128), None, 0., None
            return np.zeros(156), chunk, 0., None, None, None, 0., None

    class Kin:
        def forward(self, q):
            pose = np.eye(4)
            pose[0, 3] = q[22]
            return pose

        def ik_right_arm(self, q, goal):
            target = q[22:29].copy()
            target[0] = goal[0, 3]
            failed = preemption in ("ik", "selection_ik") and target[0] > .12
            return SimpleNamespace(q_arm7=target, failed=failed, position_error_m=0., rotation_error_rad=0.)

    def receive(_):
        nonlocal session, began
        if preemption == "drag":
            assert time.monotonic() - began_test < 5., "parcel regrasp did not complete"
            if any(row.get("from") == "REGRASP_OPEN" and row.get("state") == "RUN" for row in records):
                raise StopIteration
        if guard_fault is not None:
            raise StopIteration
        now = time.monotonic_ns()
        if began is None:
            began = now
        if preemption == "session" and blocked.is_set() and not release.is_set():
            session = "second"
            began = now
            release.set()
        if preemption == "selection" and session == "first" and sum(r["type"] == "decision" for r in records) == 2:
            session = "second"
            began = now
        return {"session": session, "mode": "policy", "fault": None, "time_ns": now,
                "episode_start_ns": began, "policy": "gc_v3", "grip": [False, sent_close],
                "arm_lpf_override_supported": lpf_enabled}

    def send(_, packet):
        nonlocal sent_close, guard_fault
        if packet.get("fault"):
            guard_fault = packet["fault"]
        if "target_q" in packet:
            packets.append(packet)
            sent_close = packet["right_grip"]
            if preemption != "session" and blocked.is_set() and packet.get("executor_k") == 2:
                release.set()

    class Resource:
        def __init__(self, *_, **__):
            pass

        def close(self):
            pass

        def map(self, _name, frame, _now):
            return frame.capture_monotonic_time_ns, 0

    monkeypatch.setitem(sys.modules, "teleop.utils.recording_image_client",
                        SimpleNamespace(RecordingImageClient=Resource))
    for name in ("CameraClocks", "Measurements"):
        monkeypatch.setattr(source, name, Resource)
    monkeypatch.setattr(source, "ObservationFeed", lambda *_: SimpleNamespace(latest=observation, close=lambda: None))
    monkeypatch.setattr(source, "load_teleimager_config", lambda *_: (
        {cam: {"enable_recording_zmq": True} for cam in source.CAMERAS}, {}, None, None,
    ))
    monkeypatch.setattr(source, "measured_snapshot", measured)
    monkeypatch.setattr(source, "LivePolicyVision", FakeVision)
    monkeypatch.setattr(source, "socket_latest", Resource)
    monkeypatch.setattr(source, "receive", receive)
    monkeypatch.setattr(source, "send", send)
    if continuity:
        class ObservedExecutor(source.ChunkExecutor):
            def new_plan(self, chunk, *args, **kwargs):
                executor_chunks.append(chunk.copy())
                return super().new_plan(chunk, *args, **kwargs)

        monkeypatch.setattr(source, "ChunkExecutor", ObservedExecutor)
    args = SimpleNamespace(grasp_support=None, publish=True, relay_config=None, lcm_url=None, state_channel=None,
                           dds_interface=None, arm_smoothing_tau=.12 if preemption in ("grasp", "drag") else None,
                           approach_arm_smoothing_tau=.18 if lpf_enabled else None,
                           head_rotation=0, readout_every=0,
                           executor="track", pad_offset=np.zeros(3), reach_mm=17.,
                           max_decisions=3 if preemption == "ik" or continuity else 2,
                           grip_threshold=4.6, motion_profile="raw", track_hz=50, flow_hz=flow_hz,
                           chunk_select="continuity" if continuity else "off", chunk_select_noise=1.,
                           chunk_select_n=2, chunk_select_seed=4)
    model = SimpleNamespace(policy="gc_v3", checkpoint="mock", is_v3=True, encode_v3=lambda *_: None,
                            state=lambda *_: None, predict=lambda *_: None)
    if preemption == "state_log":
        args.ptransform = SimpleNamespace(project=lambda _: np.full(128, .1))
    cfg = source.load_config(source.CONFIG, "raw")
    if preemption in ("grasp", "drag"):
        args.grasp_support = SimpleNamespace(
            config={"q_open_ok": 5.}, evaluate=lambda *_: {"rows": 0},
        )
        args.recovery_config = RecoveryConfig(parcel_drag=preemption == "drag")
        args.hold_band = HoldBand(5., 3.37, 3.13, 4.47)
        if preemption == "drag":
            class Observer:
                reference = object()

                def __init__(self, _):
                    pass

                def poll(self, _key, state, _head_sample, stamp):
                    if state == "DRAG_MOVE":
                        return {"confirmed": True, "capture_ns": stamp - 20_000_000, "sequence": stamp}

                def close(self):
                    pass

            monkeypatch.setattr(source, "HeadProjection", lambda *args: None)
            monkeypatch.setattr(source, "ParcelDragObserver", Observer)
        with pytest.raises(StopIteration):
            source.run_live(args, cfg, model, Kin(), None, records.append, tmp_path)
    else:
        source.run_live(args, cfg, model, Kin(), None, records.append, tmp_path)

    if continuity:
        assert calls == 3
        np.testing.assert_array_equal(executor_chunks, selected_samples)
        expected_rng = np.random.default_rng(4)
        for eps, _, _, _ in snapshots:
            np.testing.assert_array_equal(eps, expected_rng.standard_normal((2, 50)).astype(np.float32))
        assert snapshots[0][1] is None
        previous_chunk, previous_ns = snapshots[1][1]
        np.testing.assert_array_equal(previous_chunk, selected_samples[0])
        assert previous_ns == snapshots[0][2]
        logged = [r for r in records if r["type"] in {"decision", "executor_hold"}]
        assert logged[0]["chunk_select"]["mode"] == "first"
        assert logged[1]["chunk_select"]["mode"] == "continuity"
        np.testing.assert_array_equal([r["chunk"] for r in logged], selected_samples)
        if preemption == "selection":
            assert [r["session"] for r in logged] == ["first", "first", "second"]
            assert snapshots[2][1] is None and logged[2]["chunk_select"]["mode"] == "first"
        else:
            assert logged[1]["type"] == "executor_hold" and logged[1]["ik_failed"]
            assert logged[2]["chunk_select"]["mode"] == "continuity"
            assert logged[2]["chunk_select"]["dt_ms"] == 320
            retained_chunk, retained_ns = snapshots[2][1]
            np.testing.assert_array_equal(retained_chunk, selected_samples[0])
            assert retained_ns == snapshots[0][2]
        return

    if preemption == "drag":
        result = next(r for r in records if r["type"] == "grasp_guard_drag")
        assert result["accepted"] and result["retries_used"] == 0
        close = [p for p in packets if p.get("guard_state") == "DRAG_MOVE"]
        assert close and all(p["right_grip"] for p in close)
        assert all(p["arm_smoothing_tau"] == .12 for p in close)
        assert any(p.get("guard_state") == "REGRASP_OPEN" and not p["right_grip"] for p in packets)
        return
    assert blocked.is_set() and release.is_set()
    assert [p["sequence"] for p in packets] == list(range(1, len(packets) + 1))
    decisions = [r for r in records if r["type"] == "decision"]
    assert all("chunk_select" not in r for r in records)
    if state_log:
        recorded = decisions[0]["graph_state"]
        assert set(recorded) == {"a", "p", "q", "dq", "g1_q", "pad", "hand_r6", "capture_ns", "pooled_rec"}
        assert recorded["p"] == ([.1] * 128 if preemption == "state_log" else None)
        assert recorded["capture_ns"] == decisions[0]["vision_obs_ns"] - 10_000_000
        assert "graph_state" not in decisions[1]
    if preemption == "grasp":
        assert calls == 2 and len(decisions) == 1
        assert guard_fault == "grasp_guard: close not delivered"
        assert max(p["target_q"][0] for p in packets) <= .06
        assert any(not p["right_grip"] and p["arm_smoothing_tau"] == .18 for p in packets)
        assert all(p["arm_smoothing_tau"] == .12 for p in packets if p["right_grip"])
    elif preemption == "session":
        assert len(decisions) == 2
        assert calls == 3
        assert [p["session"] for p in packets] == ["first", "second"]
        assert max(p["target_q"][0] for p in packets) <= .06
    elif preemption == "ik":
        assert len(decisions) == 2
        held = next(r for r in records if r["type"] == "executor_hold")
        assert held["retained_executor_k"] == 2 and held["reason"] == "ik_failed"
        following = next(r for r in records if r["type"] == "executor_tick" and r["executor_k"] == 3)
        assert following["decision_index"] == decisions[0]["decision_index"]
    else:
        assert len(decisions) == 2
        assert calls == 2
        assert [p["executor_k"] for p in packets] == [1, 2, 2]
        assert any(r["type"] == "executor_tick" for r in records)
        expected_period_ns = {None: 160_000_000, 5.: 200_000_000, 8.33: 120_000_000}[flow_hz]
        assert decisions[1]["vision_obs_ns"] - decisions[0]["vision_obs_ns"] == expected_period_ns
        if flow_hz == 5.:
            assert all(p["arm_smoothing_tau"] == .18 for p in packets)
            assert all(r["arm_lpf_phase"] == "approach" for r in decisions)


def test_approach_lpf_returns_to_base_for_carry_and_release():
    lpf = source.PolicyArmSmoothing(.12, .18)
    assert lpf.select(closing=False, hand_open=True) == ("approach", .18)
    assert lpf.select(closing=True, hand_open=True) == ("base", .12)
    assert lpf.select(closing=True, hand_open=False) == ("base", .12)
    assert lpf.select(closing=False, hand_open=True) == ("base", .12)
    assert lpf.select(closing=False, hand_open=True, close_ahead=True, recovery=True) == ("base", .12)
    assert lpf.select(closing=False, hand_open=True, close_ahead=True) == ("approach", .18)
    assert lpf.select(closing=False, hand_open=True, grip_override=False) == ("base", .12)


def test_approach_lpf_can_fall_back_to_the_g1_setting_after_grasp():
    lpf = source.PolicyArmSmoothing(None, .18)
    assert lpf.select(closing=False, hand_open=True) == ("approach", .18)
    assert lpf.select(closing=True, hand_open=True) == ("base", None)
    assert lpf.select(closing=False, hand_open=True) == ("base", None)


def test_thor_track_rate_leaves_other_modes_at_25_hz():
    assert source.waypoint_poll_ns("gc_v3", "track", "raw") == 20_000_000
    assert source.waypoint_poll_ns("gc_v3", "track", "raw", 25) == 40_000_000
    assert source.waypoint_poll_ns("gc_v3", "wp0", "raw") == 40_000_000
    assert source.waypoint_poll_ns("gc_v3", "track", "direct") == 40_000_000
    assert source.waypoint_poll_ns("bc_v3", "track", "raw") == 40_000_000


def test_flow_rate_defaults_for_other_policies_are_unchanged():
    assert source.policy_flow_hz("gc_v3", "track", "raw") == 6.25
    assert source.policy_flow_hz("gc_v3", "track", "raw", 5.) == 5.
    assert source.policy_flow_hz("gc_v3", "track", "raw", 8.33) == 25. / 3.
    assert source.policy_flow_hz("gc_v3", "wp0", "raw") == 5.
    assert source.policy_flow_hz("gc_v3", "track", "direct") == 5.
    assert source.policy_flow_hz("bc_v3", "track", "raw") == 25.
