from concurrent.futures import ThreadPoolExecutor, Future
import json
from types import SimpleNamespace

import numpy as np
import pytest

from boost.perception.policy_learning.decision_readout import sha256_file
from boost.teleop.path_streaming import gc_v2_policy_source as source
from boost.teleop.path_streaming.empty_grasp_recovery import EmptyGraspRecovery, HoldBand, RecoveryConfig, Sample
from boost.teleop.path_streaming.graph_state import PTransform, PooledLog, read_pooled, RECORD_BYTES, state_record


def test_p_projection_camera_order_scaling_center_and_sha(tmp_path):
    arrays = {}
    for index, camera in enumerate(("head", "right_wrist")):
        arrays[f"{camera}_mean"] = np.full(768, index + 1.)
        arrays[f"{camera}_std"] = np.full(768, 2.)
        arrays[f"{camera}_center"] = np.full(64, .5)
        arrays[f"{camera}_components"] = np.eye(64, 768) * (index + 1)
    path = tmp_path / "p_transform.npz"
    np.savez(path, **arrays)
    (tmp_path / "manifest.json").write_text(json.dumps({path.name: sha256_file(path)}))
    transform = PTransform(tmp_path)
    pooled = np.stack((np.full(768, 5.), np.full(768, 6.))).astype(np.float16)
    projected = transform.project(pooled)
    assert projected.dtype == np.float32
    np.testing.assert_array_equal(projected, [1.5] * 64 + [3.5] * 64)
    with path.open("ab") as stream:
        stream.write(b"modified")
    with pytest.raises(ValueError, match="hash mismatch"):
        PTransform(tmp_path)


def test_pooled_log_concurrent_append_and_resume(tmp_path):
    def write(binary, start):
        return [(binary.append(np.full((2, 768), value / 17.)), value) for value in range(start, start + 100)]

    with PooledLog(tmp_path) as binary, ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(write, binary, offset) for offset in (0, 100)]
        records = [record for job in jobs for record in job.result()]
    assert {key for key, _ in records} == set(range(200))
    assert (tmp_path / "pooled_f16.bin").stat().st_size == 200 * RECORD_BYTES
    for key, value in records:
        j = read_pooled(tmp_path, key)
        assert j.dtype == np.float32
        np.testing.assert_array_equal(j, np.full((2, 768), np.float16(value / 17.)))
    with PooledLog(tmp_path) as binary:
        assert binary.append(np.zeros((2, 768))) == 200
    with pytest.raises(IndexError):
        read_pooled(tmp_path, 201)


def test_state_record_pelvis_pose_order_precision_and_guard_nulls(tmp_path):
    ee = np.eye(4)
    ee[:3, :3] = [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]
    ee[:3, 3] = [.1234567, .2, .3]
    pooled = np.zeros((2, 768))
    a = np.full(128, .1234567)
    offset = np.array([.1, 0., 0.])
    with PooledLog(tmp_path) as binary:
        record = state_record(pooled, a, None, binary, 5., .1, np.zeros(29), ee, offset, 123)
        guard = state_record(pooled, a, None, binary, 2., None, None, None, offset, 124)
    assert record["pad"] == [.12346, .3, .3]
    assert record["hand_r6"] == [0., 1., 0., -1., 0., 0.]
    assert record["a"] == [.12346] * 128 and record["p"] is None
    assert record["pooled_rec"] == 0 and guard["pooled_rec"] == 1
    assert all(guard[name] is None for name in ("dq", "g1_q", "pad", "hand_r6"))


@pytest.mark.parametrize("mode", ["history", "graph", "support"])
def test_open_state_uses_post_open_pair_once(monkeypatch, tmp_path, mode):
    events = []
    support = SimpleNamespace(config={"q_open_ok": 5.})
    recovery = EmptyGraspRecovery(RecoveryConfig(reentry=mode), support, HoldBand(9., 3.3, 3.06, 4.78))
    recovery.back_choice = {"arm_q7": np.zeros(7), "decision_index": 0, "t": 0, "pad": np.zeros(3)}
    recovery._transition("CLOSE", 900_000_000, "test")
    recovery._failure(1_000_000_000, "test")
    sample = Sample(1_100_000_000, 5.4, 0., 0., 5.4, False, np.zeros(7), np.zeros(3))
    recovery.step(sample)
    monkeypatch.setattr(source.time, "monotonic_ns", lambda: 1_200_000_000)
    packets = []

    def submit(_fn, frames, *_):
        packets.append(frames)
        future = Future()
        future.set_result((np.full((2, 768), 1.5), np.zeros(128)))
        return future

    worker = SimpleNamespace(submit=submit)
    good = (1_150_000_000, None, None, None, ["fresh"], [30., 20.])
    stale = (1_120_000_000, None, None, None, ["stale"], [20., 30.])
    with PooledLog(tmp_path) as binary:
        transform = SimpleNamespace(project=lambda _: np.ones(128)) if mode == "support" else None
        capture = source.OpenStateCapture(mode, transform, binary, np.zeros(3), events.append)
        capture.opened("session", sample.t)
        planned = []

        def plan(*args):
            planned.append(args)
            return None, {"reason": "mock graph fallback"}

        planner = SimpleNamespace(plan=plan)
        job = None
        for history in ([stale], [stale, good], [good], [good]):
            if mode in ("graph", "support"):
                job = source.advance_graph_reentry(job, recovery, planner, worker, "session", sample,
                                                   history, np.zeros(29), np.eye(4), (), capture)
            capture.tick("session", sample, history, np.zeros(29), np.eye(4), worker, (),
                         planning=recovery.state == "PLAN" or job is not None)
    assert packets == [["fresh"]]
    assert len(events) == 1 and events[0]["mode"] == mode
    assert events[0]["graph_state"]["capture_ns"] == 1_120_000_000 > events[0]["t_open_done"]
    if mode == "support":
        assert planned[0][0] is events[0]["graph_state"]
        assert planned[0][0]["p"] == [1.] * 128 and planned[0][0]["pooled_rec"] == 0
