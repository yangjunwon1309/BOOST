import numpy as np
import pytest

from boost.teleop.path_streaming.empty_grasp_recovery import EmptyGraspRecovery, RecoveryConfig, Sample


class FakeSupport:
    config = {"q_open_ok": 5., "tau": .21, "tau_hold": .30}

    def evaluate(self, a, q, kind, neighbors=None):
        matched = kind == "approach" or 3.2 <= q <= 4.
        return {"q_rows": int(matched), "q_trials": int(matched), "rows": int(matched),
                "trials": int(matched), "d_min": .1 if matched else None}


def sample(ms, q=3.6, dq=0., applied=None, close=True, arm=0., age=0.):
    return Sample(ms * 1_000_000, q, dq, age, q - .18 if applied is None else applied, close,
                  np.full(7, arm), np.array([arm, 0., 0.]), ms * 1_000_000)


def start(rec, ms=4000, arm=.3):
    rec.on_published(ms * 1_000_000, False, np.full(7, arm), {"q": 5.3})
    rec.on_published(ms * 1_000_000, True, np.full(7, arm), {"q": 5.3})
    assert rec.state == "CLOSE"


def finish_close(rec, q, ms=4000):
    for delta in range(40, 281, 40):
        rec.step(sample(ms + delta, q=q), pad_error_mm=17.)
    event = rec.classify_ready(sample(ms + 280, q=q), a=np.zeros(128))
    assert event is not None
    return event


def approach(rec, ms, index, backed, arm=0.):
    rec.record_decision({"t": ms * 1_000_000, "right_grip": False, "q": 5.3,
                         "arm_q7": np.full(7, arm), "pad": np.array([arm, 0., 0.]),
                         "decision_index": index, "approach_support": backed})


@pytest.fixture
def recovery():
    return EmptyGraspRecovery(RecoveryConfig(), FakeSupport())


def test_held_at_mid_stroke(recovery):
    start(recovery)
    event = finish_close(recovery, 3.6)
    assert event["response_ns"] == 4_040_000_000
    assert event["classification"] == "held"
    assert recovery.state == "RUN" and recovery.holding


def test_empty_open_back_and_replan(recovery):
    approach(recovery, 2300, 1, True)
    start(recovery)
    assert finish_close(recovery, .02)["classification"] == "no_grip_support"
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
    recovery = EmptyGraspRecovery(RecoveryConfig(retries=limit), FakeSupport())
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


def test_stale_hand_interrupts_dwell_and_view_fallback_is_delayed(recovery):
    start(recovery)
    for ms in range(4040, 4241, 40):
        recovery.step(sample(ms, age=101 if ms == 4200 else 0))
    assert recovery.settle_ns is None
    for ms in range(4280, 4441, 40):
        recovery.step(sample(ms))
    assert recovery.settle_ns == 4_440_000_000
    assert recovery.classify_ready(sample(4800)) is None
    result = recovery.classify_ready(sample(4840))
    assert result["classification"] == "view_unavailable" and result["held"]
