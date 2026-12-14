from types import SimpleNamespace

import numpy as np

from boost.perception.policy_learning.chunk_executor import ChunkExecutor, TrackTuning


def test_track_reach_and_skip_failed_ik():
    chunk = np.tile([0., 0, 0, 1, 0, 0, 0, 1, 0, 0], (5, 1))
    chunk[:, 0] = np.arange(5) * .03
    chunk[:, 9] = np.arange(5)
    q = np.zeros(29)
    offset = np.array([.1, .02, 0.])
    executor = ChunkExecutor("track", offset)

    def solve(_q, target):
        return SimpleNamespace(failed=np.isclose(target[0, 3], .06))

    pose = np.eye(4)
    assert executor.new_plan(chunk, q, solve, T_hand_now=pose).k == 1
    pose[0, 3] = .014
    assert executor.tick(q, pose, solve) is None
    pose[0, 3] = .016
    target = executor.tick(q, pose, solve)
    assert (target.k, target.skipped_ks, target.grip_rad) == (3, (2,), 3)
    assert executor.tick(q, pose, solve) is None
    pose[0, 3] = .09
    assert executor.tick(q, pose, solve).k == 4
    assert executor.tick(q, pose, solve) is None

    def fail(_q, _target):
        return SimpleNamespace(failed=True)

    assert executor.new_plan(chunk, q, fail, T_hand_now=np.eye(4)) is None
    assert executor.skipped_ks == (1, 2, 3, 4)
    baseline = ChunkExecutor("wp0", offset).new_plan(chunk, q, fail)
    assert baseline.k == 0 and baseline.ik_solution.failed and not baseline.skipped_ks
    assert ChunkExecutor("lead", offset).new_plan(chunk, q, solve).k == 1


def test_fast_track_allows_17_mm_for_motion_and_keeps_15_mm_for_grip_changes():
    chunk = np.tile([0., 0., 0., 1., 0., 0., 0., 1., 0., 5.4], (5, 1))
    chunk[:, 0] = np.arange(5) * .03
    chunk[3:, 9] = 0.
    q = np.zeros(29)
    pose = np.eye(4)
    executor = ChunkExecutor("track", np.zeros(3), .017, track_tuning=TrackTuning(4.6))

    def solve(_q, _target):
        return SimpleNamespace(failed=False)

    assert executor.new_plan(chunk, q, solve, T_hand_now=pose).k == 1
    pose[0, 3] = .0135  # 16.5 mm from k1.
    assert executor.tick(q, pose, solve).k == 2
    pose[0, 3] = .0435  # 16.5 mm from k2, but k3 closes the gripper.
    assert executor.tick(q, pose, solve) is None
    pose[0, 3] = .0455
    assert executor.tick(q, pose, solve).grip_rad == 0.

    pose[0, 3] = 0.
    assert executor.new_plan(chunk, q, solve, T_hand_now=pose).k == 1
    pose[0, 3] = .0135
    # A failed k2 must not let the solver skip into the closing segment early.
    assert executor.tick(q, pose, lambda *_: SimpleNamespace(failed=True)) is None
    assert executor.k == 1 and executor.skipped_ks == (2,)


def test_fast_track_defers_one_reverse_replan():
    chunk = np.tile([0., 0., 0., 1., 0., 0., 0., 1., 0., 5.4], (5, 1))
    chunk[:, 0] = np.arange(5) * .03
    reverse = chunk.copy()
    reverse[:, 0] = -.02 - np.arange(5) * .03
    q = np.zeros(29)
    pose = np.eye(4)
    executor = ChunkExecutor("track", np.zeros(3), .017, track_tuning=TrackTuning(4.6))

    def solve(_q, _target):
        return SimpleNamespace(failed=False)

    assert executor.new_plan(chunk, q, solve, T_hand_now=pose).k == 1
    pose[0, 3] = .006  # More than 5 mm of progress, with 24 mm still to go.
    assert executor.new_plan(reverse, q, solve, T_hand_now=pose) is None
    assert executor.replan_status == "deferred_reverse"
    np.testing.assert_array_equal(executor.chunk, chunk)
    assert executor.new_plan(reverse, q, solve, T_hand_now=pose).T_goal[0, 3] < 0.


def test_fast_track_keeps_active_chunk_on_ik_failure():
    chunk = np.tile([0., 0., 0., 1., 0., 0., 0., 1., 0., 5.4], (5, 1))
    chunk[:, 0] = np.arange(5) * .03
    reverse = chunk.copy()
    reverse[:, 0] = -.02 - np.arange(5) * .03
    q = np.zeros(29)
    pose = np.eye(4)
    executor = ChunkExecutor("track", np.zeros(3), .017, track_tuning=TrackTuning(4.6))

    def solve(_q, _target):
        return SimpleNamespace(failed=False)

    assert executor.new_plan(chunk, q, solve, T_hand_now=pose).k == 1
    assert executor.new_plan(reverse, q, lambda *_: SimpleNamespace(failed=True), T_hand_now=pose) is None
    assert executor.replan_status == "ik_failed" and executor.k == 1
    pose[0, 3] = .016
    assert executor.tick(q, pose, solve).k == 2


def test_fast_track_accepts_reversal_when_grip_changes_or_old_waypoint_has_not_progressed():
    chunk = np.tile([0., 0., 0., 1., 0., 0., 0., 1., 0., 5.4], (5, 1))
    chunk[:, 0] = np.arange(5) * .03
    reverse = chunk.copy()
    reverse[:, 0] = -.02 - np.arange(5) * .03
    q = np.zeros(29)
    pose = np.eye(4)
    executor = ChunkExecutor("track", np.zeros(3), .017, track_tuning=TrackTuning(4.6))

    def solve(_q, _target):
        return SimpleNamespace(failed=False)

    assert executor.new_plan(chunk, q, solve, T_hand_now=pose).k == 1
    pose[0, 3] = .004
    assert executor.new_plan(reverse, q, solve, T_hand_now=pose).T_goal[0, 3] < 0.
    pose[0, 3] = 0.
    assert executor.new_plan(chunk, q, solve, T_hand_now=pose).k == 1
    pose[0, 3] = .006
    reverse[:, 9] = 0.
    assert executor.new_plan(reverse, q, solve, T_hand_now=pose).grip_rad == 0.
