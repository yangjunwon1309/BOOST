from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from boost.teleop.path_streaming.empty_grasp_recovery import DragPlan, EmptyGraspRecovery, HoldBand, RecoveryConfig, Sample
from boost.teleop.path_streaming.grasp_guard_capture import GraspGuardCapture


BAND = HoldBand(5., 3.37, 3.13, 4.47)


class FakeSupport:
    config = {"q_open_ok": 5., "tau": .21, "tau_hold": .30}

    def evaluate(self, a, q, kind, neighbors=None):
        matched = kind == "approach" or q < .24
        return {"q_rows": int(matched), "q_trials": int(matched), "rows": int(matched),
                "trials": int(matched), "d_min": .1 if matched else None}


def sample(ms, q=3.6, dq=0., applied=None, close=True, arm=0., age=0.):
    return Sample(ms * 1_000_000, q, dq, age, q - .18 if applied is None else applied, close,
                  np.full(7, arm), np.array([arm, 0., 0.]), ms * 1_000_000)


def start(rec, ms=4000, arm=.3):
    rec.on_published(ms * 1_000_000, False, np.full(7, arm), {"q": 5.3})
    rec.on_published(ms * 1_000_000, True, np.full(7, arm), {"q": 5.3, "decision_index": 123})
    assert rec.state == "CLOSE"


def finish_close(rec, q, ms=4000):
    for delta in range(40, 281, 40):
        rec.step(sample(ms + delta, q=q), pad_error_mm=17.)
    return next(event for event in rec.events[::-1] if event["type"] == "grasp_guard_classify")


def approach(rec, ms, index, backed, arm=0.):
    rec.record_decision({"t": ms * 1_000_000, "right_grip": False, "q": 5.3,
                         "arm_q7": np.full(7, arm), "pad": np.array([arm, 0., 0.]),
                         "decision_index": index, "approach_support": backed})


@pytest.fixture
def recovery():
    return EmptyGraspRecovery(RecoveryConfig(), FakeSupport(), BAND)


def test_held_at_mid_stroke(recovery):
    start(recovery)
    event = finish_close(recovery, 3.61)
    assert not recovery.support.evaluate(np.zeros(128), 3.61, "hold")["rows"]
    assert event["response_ns"] == 4_040_000_000
    assert event["classification"] == "held"
    assert recovery.state == "RUN" and recovery.holding


def test_empty_open_back_and_replan(recovery):
    approach(recovery, 2300, 1, True)
    start(recovery)
    assert recovery.support.evaluate(np.zeros(128), .02, "hold")["rows"]
    assert finish_close(recovery, .02)["classification"] == "below_hold_band"
    assert recovery.state == "OPEN"
    assert recovery.step(sample(4320, q=2., close=False, arm=.3)).close is False
    assert recovery.step(sample(4400, q=5.3, close=False, arm=.3)).state == "BACK"
    middle = recovery.step(sample(4700, q=5.3, close=False, arm=.15))
    np.testing.assert_allclose(middle.arm, .15)
    assert recovery.step(sample(5000, q=5.3, close=False, arm=0.)) is None
    assert recovery.state == "RUN" and recovery.retries_used == 1 and recovery.resume_ns == 5_000_000_000


def test_still_closing_after_point_eight_seconds(recovery):
    start(recovery)
    for delta in range(40, 841, 40):
        q = 5.3 - delta * .0056
        command = recovery.step(sample(4000 + delta, q=q, dq=-5.6))
        assert command.state == "CLOSE"
    assert recovery.settle_ns is None and recovery.fault is None


def test_no_response_stops(recovery):
    start(recovery)
    held = recovery.step(sample(4520, q=5.3, applied=5.3))
    assert held.state == "STOP" and held.fault == "grasp_guard: close not delivered"


def test_held_then_drop_recovers(recovery):
    start(recovery)
    finish_close(recovery, 3.6)
    for ms in range(4320, 4521, 40):
        command = recovery.step(sample(ms, q=1.))
    assert command.state == "OPEN" and not command.close


def test_two_retries_and_fault_is_sticky(recovery):
    for i, t in enumerate((4000, 9000, 14000)):
        approach(recovery, t - 1250, i, True)
        start(recovery, t)
        finish_close(recovery, .02, t)
        if i == 2:
            break
        recovery.step(sample(t + 400, q=5.3, close=False, arm=.3))
        recovery.step(sample(t + 1040, q=5.3, close=False, arm=0.))
        assert recovery.retries_used == i + 1
    assert recovery.fault == "grasp_guard: grasp not supported after 2 retries"
    recovery.stop(16_000_000_000, "second reason")
    assert recovery.fault == "grasp_guard: grasp not supported after 2 retries"


@pytest.mark.parametrize("limit", [0, 4, None])
def test_retry_limit(limit):
    recovery = EmptyGraspRecovery(RecoveryConfig(retries=limit), FakeSupport(), BAND)
    for attempt in range(5):
        t = 4000 + attempt * 5000
        start(recovery, t)
        finish_close(recovery, .02, t)
        if attempt == limit:
            assert recovery.state == "STOP"
            assert recovery.fault == f"grasp_guard: grasp not supported after {limit} retries"
            return
        assert recovery.state == "OPEN"
        assert recovery.step(sample(t + 400, q=5.3, close=False)) is None
        assert recovery.retries_used == attempt + 1
    assert limit is None and recovery.fault is None


def test_reset_clears_session_state(recovery):
    approach(recovery, 2300, 1, True)
    start(recovery)
    recovery.retries_used = 2
    recovery.stop(4_100_000_000, "test")
    recovery.reset()
    assert recovery.state == "RUN" and recovery.retries_used == 0
    assert not recovery.decisions and recovery.last_grip is None and recovery.fault is None


def test_no_back_candidate_resumes(recovery):
    start(recovery)
    finish_close(recovery, .02)
    assert recovery.step(sample(4420, q=5.3, close=False)) is None
    assert any(e.get("back") == "none" for e in recovery.events)
    assert recovery.state == "RUN" and recovery.retries_used == 1


def test_choose_latest_supported_approach(recovery):
    approach(recovery, 2100, 1, True)
    approach(recovery, 2300, 2, True)
    approach(recovery, 2500, 3, False)
    approach(recovery, 3100, 4, True)
    start(recovery)
    assert recovery.back_choice["decision_index"] == 2


def test_stale_hand_interrupts_dwell_but_no_view_does_not_delay_classification(recovery):
    start(recovery)
    for ms in range(4040, 4241, 40):
        recovery.step(sample(ms, age=101 if ms == 4200 else 0))
    assert recovery.settle_ns is None
    for ms in range(4280, 4441, 40):
        reading = sample(ms)
        recovery.step(Sample(reading.t, reading.q, reading.dq, reading.hand_age_ms, reading.applied,
                             reading.path_close, reading.arm_q7, reading.pad))
    assert recovery.settle_ns == 4_440_000_000
    result = next(event for event in recovery.events if event["type"] == "grasp_guard_classify")
    assert result["classification"] == "held" and result["obs_ns"] == recovery.settle_ns
    assert result["view"] is None and recovery.state == "RUN"


@pytest.mark.parametrize(("q", "classification"), [(1.245, "below_hold_band"), (4.60, "above_hold_band")])
def test_outside_hold_band(recovery, q, classification):
    start(recovery)
    assert finish_close(recovery, q)["classification"] == classification
    assert recovery.state == "OPEN"


def start_drag(rec):
    approach(rec, 2300, 1, True)
    start(rec)
    finish_close(rec, .62)
    assert rec.state == "DRAG_WAIT" and rec.retries_used == 0
    plan = DragPlan(np.full(7, .3), np.full(7, .34), .04, 1.)
    rec.begin_drag(sample(4300, q=.62, arm=.30), plan)
    assert rec.state == "DRAG_MOVE"


def test_parcel_motion_regrasps_locally_without_using_a_retry():
    rec = EmptyGraspRecovery(RecoveryConfig(parcel_drag=True), FakeSupport(), BAND)
    start_drag(rec)
    rec.observe_drag({"sequence": 1, "capture_ns": 4_490_000_000, "confirmed": True})
    rec.observe_drag({"sequence": 1, "capture_ns": 4_500_000_000, "confirmed": True})
    command = rec.step(sample(4520, q=.62, arm=.320))
    assert command.state == "DRAG_MOVE" and command.close and rec.drag_votes == 1
    rec.observe_drag({"sequence": 2, "capture_ns": 4_530_000_000, "confirmed": True})
    command = rec.step(sample(4540, q=.62, arm=.325))
    assert command.state == "REGRASP_OPEN" and not command.close
    np.testing.assert_allclose(command.arm, .325)
    assert rec.retries_used == 0 and not rec.decisions and not rec.holding
    assert rec.step(sample(4800, q=5.3, close=False, arm=.326)) is None
    assert rec.resume_ns == 4_800_000_000

    start(rec, 5000, arm=.33)
    assert rec.back_choice["t"] == rec.resume_ns
    finish_close(rec, .02, 5000)
    assert rec.state == "OPEN" and rec.retries_used == 0
    rec.step(sample(5400, q=5.3, close=False, arm=.330))
    assert rec.state == "BACK"
    np.testing.assert_allclose(rec.back_target, .326)


def test_absent_or_stale_parcel_evidence_keeps_empty_grasp_recovery():
    rec = EmptyGraspRecovery(RecoveryConfig(parcel_drag=True), FakeSupport(), BAND)
    start_drag(rec)
    rec.observe_drag({"sequence": 1, "capture_ns": 4_400_000_000, "confirmed": True})
    rec.observe_drag({"sequence": 2, "capture_ns": 4_580_000_000, "confirmed": True})
    assert rec.drag_votes == 1
    assert rec.step(sample(4960, q=.62, arm=.324)).state == "OPEN"
    event = next(r for r in rec.events if r["type"] == "grasp_guard_drag")
    assert event["reason"] == "head_evidence_stale" and not event["accepted"]
    assert rec.back_choice["decision_index"] == 1


def test_release_fraction_keeps_confirmed_drag_closed_until_enough_travel():
    rec = EmptyGraspRecovery(RecoveryConfig(parcel_drag=True, drag_release_fraction=.85), FakeSupport(), BAND)
    start_drag(rec)
    rec.observe_drag({"sequence": 1, "capture_ns": 4_490_000_000, "confirmed": True})
    rec.observe_drag({"sequence": 2, "capture_ns": 4_530_000_000, "confirmed": True})
    command = rec.step(sample(4540, q=.62, arm=.325))
    assert command.close and command.state == "DRAG_MOVE"
    rec.observe_drag({"sequence": 3, "capture_ns": 4_650_000_000, "confirmed": True})
    command = rec.step(sample(4660, q=.62, arm=.336))
    assert not command.close and command.state == "REGRASP_OPEN"
    event = next(r for r in rec.events if r["type"] == "grasp_guard_drag")
    assert event["release_distance_mm"] == pytest.approx(34.)


def test_no_head_reference_leaves_existing_recovery_path():
    rec = EmptyGraspRecovery(RecoveryConfig(parcel_drag=True), FakeSupport(), BAND)
    start(rec)
    finish_close(rec, .62)
    assert rec.state == "DRAG_WAIT"
    assert rec.step(sample(5000, q=.62)).state == "OPEN"
    assert not rec.holding and rec.retries_used == 0


def test_hold_percentile_and_summary_gate():
    q = np.arange(4, dtype=float)
    p5 = np.percentile(q, 5)
    default = HoldBand.from_demo(q, RecoveryConfig(), p5)
    p10 = HoldBand.from_demo(q, RecoveryConfig(hold_q_pct=10.), p5)
    assert p10.q_lo > default.q_lo and p10.q_hi == default.q_hi
    assert p10.classify(p10.q_lo) == p10.classify(p10.q_hi) == "held"
    with pytest.raises(ValueError, match="does not match summary"):
        HoldBand.from_demo(q, RecoveryConfig(), p5 + 2e-6)


def test_capture_fills_delayed_view_and_saves_closest_held_pair(recovery, tmp_path):
    records = []
    capture = GraspGuardCapture(tmp_path, lambda frames, q, stamp: {"hold": {"d_min": .5}}, records.append)
    start(recovery)
    event = finish_close(recovery, 3.61)
    capture.add("0123456789", event)
    capture.update(())
    assert not records and recovery.state == "RUN"

    def observation(ns):
        frames = [SimpleNamespace(bgr=np.zeros((32, 64, 3), dtype=np.uint8)),
                  SimpleNamespace(bgr=np.zeros((48, 24, 3), dtype=np.uint8))]
        return (ns, None, None, None, frames, [0., 0.], None, None)

    stamp = event["obs_ns"] + 550_000_000
    capture.update([observation(stamp)])
    close_to_target = event["obs_ns"] + 980_000_000
    capture.update([observation(close_to_target)])
    past_target = event["obs_ns"] + 1_030_000_000
    capture.update([observation(past_target)])
    assert len(records) == 1
    assert records[0]["view"]["hold"]["d_min"] == .5
    assert records[0]["guard_frame_ns"] == {"classify": stamp, "held1s": close_to_target}
    for kind in ("classify", "held1s"):
        head = tmp_path / f"s01234567_d123_{kind}_head.jpg"
        wrist = tmp_path / f"s01234567_d123_{kind}_wrist.jpg"
        assert cv2.imread(str(head)).shape == (32, 64, 3)
        assert cv2.imread(str(wrist)).shape == (48, 24, 3)
