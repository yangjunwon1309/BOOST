import numpy as np
import pytest

from boost.teleop.path_streaming.empty_grasp_recovery import (
    EmptyGraspRecovery, MAX_RETREAT_VELOCITY,
)


def observe(recovery, ms, x, jaw, *, dq=0., closed=True, fresh=True, override=False, camera_ms=None):
    arm = np.array([x, 0., 0., 0., 0., 0., 0.])
    position = np.array([x * .4, 0., 0.])
    return recovery.observe(
        ms * 1_000_000, arm, position, (jaw, dq), 0. if closed else 5.4, closed,
        fresh=fresh, override=override, camera_ns=(ms if camera_ms is None else camera_ms) * 1_000_000,
    )


def begin(recovery, ms):
    arm = np.zeros(7)
    position = np.zeros(3)
    recovery.begin_close(ms * 1_000_000, arm, position, arm, position, False)
    for i in range(6):
        observe(recovery, ms + i * 40, .02 * i, 5.35, closed=False)
    arm, goal = np.zeros(7), np.zeros(7)
    arm[0], goal[0] = .10, .12
    recovery.begin_close((ms + 200) * 1_000_000, arm, np.array([.04, 0., 0.]),
                         goal, np.array([.048, 0., 0.]), True)
    assert recovery.phase == "verify"


def test_empty_closure_reverses_open_approach_once():
    recovery = EmptyGraspRecovery(.015)
    begin(recovery, 0)
    for ms in range(240, 440, 40):
        command = observe(recovery, ms, .12, .015)
        assert command.phase == "verify" and command.close
    command = observe(recovery, 440, .12, .015)
    assert command.phase == "retreat" and command.close
    arm = .12
    previous_target = command.arm[0]
    for ms in range(480, 2_000, 40):
        command = observe(recovery, ms, arm, .015)
        assert abs(command.arm[0] - previous_target) <= .04 * MAX_RETREAT_VELOCITY + 1e-12
        if command.phase == "reopen":
            assert not command.close
            assert arm <= .065
            break
        assert command.phase == "retreat" and command.close
        arm = previous_target = command.arm[0]
    else:
        pytest.fail("Did not reach the pre-grasp position")
    command = observe(recovery, ms + 40, arm, 5.35, closed=False, camera_ms=ms)
    assert command.phase == "reopen" and not command.close
    assert observe(recovery, ms + 80, arm, 5.35, closed=False, camera_ms=ms + 55) is None
    assert recovery.resume_ns == (ms + 80) * 1_000_000
    assert recovery.phase == "policy" and recovery.retry_used

    begin(recovery, ms + 80)
    for t in range(ms + 320, ms + 521, 40):
        observe(recovery, t, .12, .015)
    assert recovery.phase == "blocked"
    assert recovery.fault == "empty grasp after the one retry"
    assert observe(recovery, ms + 560, .12, .015) is None
    recovery.reset()
    assert not recovery.fault and not recovery.retry_used


def test_nonempty_and_ambiguous_closure_do_not_trigger_retry():
    recovery = EmptyGraspRecovery(.015)
    begin(recovery, 0)
    for ms in range(240, 481, 40):
        observe(recovery, ms, .12, .16)
    assert recovery.phase == "policy"
    assert not recovery.retry_used

    begin(recovery, 600)
    for ms in range(840, 1601, 40):
        observe(recovery, ms, .12, .05)
    assert recovery.phase == "policy"
    assert not recovery.retry_used


@pytest.mark.parametrize("failure", ["stale", "override", "gap", "lost_command"])
def test_recovery_faults_instead_of_releasing_on_bad_input(failure):
    recovery = EmptyGraspRecovery(.015)
    begin(recovery, 0)
    observe(recovery, 240, .12, .015)
    kwargs = {"fresh": False} if failure == "stale" else {"override": True} if failure == "override" else {}
    if failure == "lost_command":
        kwargs["closed"] = False
    assert observe(recovery, 400 if failure == "gap" else 280, .12, .015, **kwargs) is None
    assert recovery.phase == "blocked"
    assert not recovery.retry_used


def test_duplicate_or_moving_samples_do_not_prove_empty():
    recovery = EmptyGraspRecovery(.015)
    begin(recovery, 0)
    for ms in range(240, 961, 40):
        observe(recovery, ms, .12, .015, dq=.4)
        observe(recovery, ms, .12, .015)
    observe(recovery, 1000, .12, .015, dq=.4)
    assert recovery.phase == "policy"
    assert not recovery.retry_used


def test_empty_retry_without_second_approach_does_not_bypass_verification():
    recovery = EmptyGraspRecovery(.015)
    recovery.retry_used = True
    arm = np.zeros(7)
    position = np.zeros(3)
    recovery.begin_close(0, arm, position, arm, position, True)
    assert recovery.phase == "verify"
    for ms in range(40, 241, 40):
        observe(recovery, ms, 0., .015)
    assert recovery.phase == "blocked"
