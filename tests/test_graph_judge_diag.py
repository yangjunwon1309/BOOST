import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from boost.teleop.path_streaming.graph_judge_diag import (
    BridgeJudge, ee_feature, labels_and_frames, quantiles, verify_tolerances,
)
from boost.teleop.path_streaming.real_policy_metrics import run_metrics
from boost.teleop.path_streaming.support_reentry import node_tolerances


def test_trial_ratios_and_grip_gate():
    # Three nine-node trials with disjoint ranges in feature space.
    trial = np.repeat(np.arange(3), 9)
    groups = {t: np.flatnonzero(trial == t) for t in range(3)}
    a = (20. * trial + np.tile(np.arange(9), 3))[:, None]
    # Different trial spacing and different raw D in the last trial.
    e = (np.repeat((0., 50., 70.), 9) + np.tile(np.arange(9), 3) *
         np.repeat((1., 1., 2.), 9))[:, None]
    features = {"a": a, "p": 2. * a, "pw": 3. * a, "e": e}
    raw, smooth = {}, {}
    for key, value in features.items():
        raw[key], smooth[key] = node_tolerances(value, groups)
    np.testing.assert_array_equal(raw["a"], np.ones(27))
    np.testing.assert_array_equal(smooth["p"], np.full(27, 2.))
    np.testing.assert_array_equal(raw["e"], np.repeat((1., 1., 2.), 9))
    # For node 0 the nearest 16 nonself nodes comprise 8 from trial 0 and 8 from trial 1.
    assert smooth["e"][0] == 1.
    q = np.zeros(27)
    q[9] = .24
    judge = BridgeJudge(features, raw, smooth, trial, np.arange(27), q, 1.5)
    query = {"a": [[5.]], "p": [[10.]], "pw": [[15.]], "e": [[55.]]}
    nq, ranks = judge.rank(query, [0.], exclude_trial=[0])
    assert nq.tolist() == [2]
    assert ranks["aPq"][1].tolist() == [10]
    np.testing.assert_allclose(ranks["aPq"][0][0], [16., 35., np.inf, np.inf])
    np.testing.assert_allclose(ranks["Pwq"][0][0], [16. / 1.5, 35. / 1.5, np.inf, np.inf])
    np.testing.assert_allclose(ranks["aPq+E"][0][0], [16., 35., np.inf, np.inf])

    # Only the last trial meets q. The query's 16 neighbors comprise nine
    # nodes from trial 1 and seven from trial 2. Node 18 has eight from each.
    q[trial == 1] = 1.
    judge = BridgeJudge(features, raw, smooth, trial, np.arange(27), q, 1.5)
    # Move a to make e the binding term. Nearest eligible node: row 18.
    query = {"a": [[40.]], "e": [[55.]]}
    nq, ranks = judge.rank(query, [0.], exclude_trial=[0], variants=("aq+E",))
    assert nq.tolist() == [1]
    assert smooth["e"][18] == 1.5
    np.testing.assert_allclose(ranks["aq+E"][0][0], [15. / (23. / 16.), np.inf, np.inf, np.inf])
    assert ranks["aq+E"][1].tolist() == [18]


def test_ee_distance_translation_and_rotation():
    v_p, v_r = 3.05, .717
    a = ee_feature(np.zeros(3), np.eye(3), v_p, v_r)
    b = ee_feature(np.array([0, 0, .01]), np.eye(3), v_p, v_r)
    c = ee_feature(np.zeros(3), Rotation.from_euler("y", 2, degrees=True).as_matrix(), v_p, v_r)
    assert np.linalg.norm(a - b) == pytest.approx(10 / v_p)
    assert np.linalg.norm(a - c) == pytest.approx(2 / v_r, rel=.01)


def test_saved_tolerances_and_extended_percentiles():
    groups = {t: np.arange(t * 9, (t + 1) * 9) for t in range(3)}
    for step in (1.25, 3.):
        f = np.arange(27, dtype=float)[:, None] * step
        raw, smooth = (np.full(27, step, dtype=np.float32) for _ in range(2))
        assert verify_tolerances(f, groups, raw, smooth) == {"raw": 0., "smooth": 0.}
        with pytest.raises(ValueError, match="smooth"):
            verify_tolerances(f, groups, raw, smooth + .1)
    assert quantiles([1., 2., np.inf], (0., .5, .9, 1.)) == [1., 2., np.inf, np.inf]
    assert quantiles([1., 2., 3.]) == [1.2, 2., 2.8]


def test_recorded_labels_and_close_window(tmp_path):
    # Exercise the real metrics join with a lift followed by a policy open
    # and a separate lift interrupted by the guard.
    rows = []
    unit = 20_000_000

    def add(i, type, **fields):
        rows.append({"type": type, "obs_ns": i * unit, "session": "s", **fields})

    add(0, "path_status", mode="policy")
    for start, held, classification in ((20, True, "held"), (70, True, "held"),
                                        (120, True, "held"), (170, False, "below_hold_band"),
                                        (220, False, "above_hold_band")):
        add(start - 1, "grasp_guard", applied_grip_rad=5., g1_q=[0.])
        add(start, "grasp_guard_transition", state="CLOSE", reason="close published")
        for index in range(start, start + 31):
            add(index, "grasp_guard", applied_grip_rad=0. if index < start + 24 else 5.,
                g1_q=[float(index >= start + 22) * .06], state="CLOSE")
        for delta, state, published in ((8, "CLOSE", False), (10, "CLOSE", False), (14, "CLOSE", False),
                                        (15, "CLOSE", True), (16, "RUN", False), (21, "CLOSE", False)):
            add(start + delta, "decision", published=published, guard_state=state,
                a=[1.], g1_q=[0.], grip_q_dq=[0., 0.])
        add(start + 20, "grasp_guard_classify", t_close=start * unit, settle_ns=(start + 20) * unit,
            held=held, classification=classification, q_s=1., guard_frame_ns={"classify": (start + 18) * unit},
            guard_frames={"classify": {"head": "/old/run/head.jpg", "wrist": "/old/run/wrist.jpg"}})
    add(43, "executor_tick", published=True, right_grip=False)
    add(93, "grasp_guard_transition", state="OPEN", reason="drop")
    add(192, "grasp_guard_drag", t_close=170 * unit, accepted=True, reason="parcel moved")
    (tmp_path / "run.json").write_text(json.dumps({"grip_close_threshold_rad": 4.59, "empty_grasp_recovery": True}))
    log = tmp_path / "decisions.jsonl"
    log.write_text("".join(json.dumps(r) + "\n" for r in reversed(rows)))
    _, attempts = run_metrics(tmp_path, lambda row: row["g1_q"][0], 50., None)

    events = labels_and_frames((json.loads(line) for line in log.read_text().splitlines()), attempts, tmp_path)
    assert [event["label"] for event in events] == ["success", "drop", "held_other", "band_low", "band_high"]
    assert [event["drag_confirmed"] for event in events] == [False, False, False, True, False]
    assert all(event["metrics_match"] for event in events)
    assert [r["obs_ns"] for r in events[0]["decisions"]] == [30 * unit, 34 * unit]
    assert events[0]["guard"]["obs_ns"] == 37 * unit
    assert events[0]["paths"] == (tmp_path / "guard_frames/head.jpg", tmp_path / "guard_frames/wrist.jpg")
