from types import SimpleNamespace

import numpy as np

from boost.perception.policy_learning.chunk_executor import ChunkExecutor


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
