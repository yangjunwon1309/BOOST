from types import SimpleNamespace

import cv2
import numpy as np

from boost.teleop.path_streaming.empty_grasp_recovery import RecoveryConfig
from boost.teleop.path_streaming.gc_v2_policy_source import planar_drag_plan
from boost.teleop.path_streaming.parcel_drag_vision import HeadView, parcel_motion, parcel_reference


def table_view(sequence, pad_dx, object_dx, camera_dx=0, *, gripper_sticker=False):
    image = np.full((480, 640, 3), 28, np.uint8)
    rng = np.random.default_rng(6)
    for x, y in rng.integers([20, 15], [615, 255], (160, 2)):
        value = int(rng.integers(48, 116))
        cv2.circle(image, (int(x + camera_dx), int(y)), 2, (value,) * 3, -1)
    x = 374 + object_dx + camera_dx
    width, height = (17, 22) if gripper_sticker else (56, 36)
    cv2.rectangle(image, (x, 288), (x + width, 288 + height), (215,) * 3, -1)
    marks = ((5, 4), (9, 10)) if gripper_sticker else ((6, 4), (27, 6), (37, 19), (12, 23))
    for xy in marks:
        cv2.rectangle(image, (x + xy[0], 288 + xy[1]), (x + xy[0] + 5, 294 + xy[1]), (32,) * 3, -1)
    pad = np.array([360 + pad_dx + camera_dx, 307], dtype=float)
    wrist = pad + [-32, 30]
    return HeadView(sequence, sequence * 40_000_000, image, pad, wrist)


def test_tracks_textured_parcel_and_rejects_static_or_wrong_direction():
    before = parcel_reference(table_view(1, 0, 0))
    assert before is not None
    followed = parcel_motion(before, table_view(2, 13, 12, camera_dx=5))
    assert followed["confirmed"] and followed["matching_features"] >= 4
    assert not parcel_motion(before, table_view(2, 13, 0, camera_dx=5))["confirmed"]
    assert not parcel_motion(before, table_view(2, 13, -11))["confirmed"]
    assert not parcel_motion(before, table_view(1, 13, 12))["confirmed"]
    assert parcel_reference(table_view(1, 0, 0, gripper_sticker=True)) is None


def test_plan_uses_bounded_horizontal_closed_waypoint():
    targets = np.tile([0., 0., 0., 1., 0., 0., 0., 1., 0., .6], (5, 1))
    targets[:, 0] = [0., .02, .035, .09, .11]

    def solve(_q, target):
        np.testing.assert_allclose(target[2, 3], 0.)
        return SimpleNamespace(failed=False, q_arm7=np.full(7, target[0, 3]))

    q = np.zeros(29)
    kin = SimpleNamespace(ik_right_arm=solve)
    args = (4.6, kin, q, np.eye(4), np.zeros(3), np.full(7, -1.), np.ones(7))
    plan, reason = planar_drag_plan(targets, *args, RecoveryConfig())
    assert reason is None
    assert plan.distance_m == .035 and plan.duration_s >= .035 / .06

    targets[2:, 0] = .09
    assert planar_drag_plan(targets, *args, RecoveryConfig())[0].distance_m == .04
    targets[1:, 2] = .035
    assert planar_drag_plan(targets, *args, RecoveryConfig()) == (None, "plan_lifts_over_28_mm")
    targets[1:, 2] = 0.
    targets[1:, 9] = 5.4
    assert planar_drag_plan(targets, *args, RecoveryConfig()) == (None, "plan_opens_before_planar_travel")
    targets[:, 9] = .62
    targets[:, 0] = [0., .01, .02, .022, .023]
    assert planar_drag_plan(targets, *args, RecoveryConfig()) == (None, "insufficient_planar_travel")
    plan, reason = planar_drag_plan(targets, *args, RecoveryConfig(
        drag_min_plan_m=.02, drag_release_fraction=.85,
    ))
    assert reason is None and plan.distance_m == .023
