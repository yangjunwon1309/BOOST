"""Head-camera evidence for a short gray-parcel drag."""

from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import yaml


MAX_HEAD_AGE_NS = 150_000_000


@dataclass(frozen=True)
class HeadView:
    sequence: int
    capture_ns: int
    bgr: np.ndarray
    pad: np.ndarray
    wrist: np.ndarray
    eye: str = "head_camera"


class HeadProjection:
    def __init__(self, kin, config_dir, rotation, pad_offset, eye="head_camera"):
        self.kin = kin
        self.data = kin.model.createData()
        self.rotation = rotation
        self.pad_offset = np.asarray(pad_offset)
        self.eye = eye
        extr = yaml.safe_load((config_dir / "camera_extrinsics.yaml").read_text())[eye]
        intr = yaml.safe_load((config_dir / "head_camera_upright.yaml").read_text())[f"{eye}_upright"]
        self.parent_id = kin.model.getFrameId(extr["parent_link"])
        if self.parent_id >= len(kin.model.frames):
            raise ValueError(f"Missing head camera parent frame {extr['parent_link']}")
        self.crop = tuple(extr["image_crop"])
        _, _, width, height = self.crop
        self.shape = (height, 2 * width)
        self.matrix = np.array([[intr["fx"], 0, intr["cx"]], [0, intr["fy"], intr["cy"]], [0, 0, 1.]])
        self.dist = np.asarray(intr["dist"], dtype=float)
        self.parent_cam = np.eye(4)
        pose = extr["T_parent_cam"]
        quat = np.asarray(pose["quat_wxyz"], dtype=float)
        self.parent_cam[:3, :3] = Rotation.from_quat(quat[[1, 2, 3, 0]]).as_matrix()
        self.parent_cam[:3, 3] = pose["xyz_m"]

    def view(self, frame, capture_ns, q29):
        image = frame.bgr
        if image is None or image.shape[:2] != self.shape:
            return None
        kin = self.kin
        kin.pin.framesForwardKinematics(kin.model, self.data, kin.configuration(q29))
        hand = self.data.oMf[kin.frame_id].homogeneous
        head = self.data.oMf[self.parent_id].homogeneous @ self.parent_cam
        wrist = hand[:3, 3]
        pad = wrist + hand[:3, :3] @ self.pad_offset
        in_cam = (np.stack((pad, wrist)) - head[:3, 3]) @ head[:3, :3]
        if not np.isfinite(in_cam).all() or np.min(in_cam[:, 2]) < .15:
            return None
        projected, _ = cv2.projectPoints(in_cam, np.zeros(3), np.zeros(3), self.matrix, self.dist)
        pad_px, wrist_px = projected.reshape(2, 2)
        x, y, w, h = self.crop
        if not (np.isfinite(projected).all() and 0 <= pad_px[0] < w and 0 <= pad_px[1] < h):
            return None
        if self.rotation == 180:
            image = cv2.rotate(image, cv2.ROTATE_180)
        return HeadView(int(frame.sequence), int(capture_ns), image[y:y+h, x:x+w], pad_px, wrist_px, self.eye)


@dataclass(frozen=True)
class ParcelPatch:
    center: np.ndarray
    area: int
    extent: tuple[int, int]
    median: float
    bounds: tuple[int, int, int, int]


@dataclass(frozen=True)
class ParcelReference:
    view: HeadView
    gray: np.ndarray
    background: np.ndarray
    patch: ParcelPatch
    features: np.ndarray


def parcel_patches(view):
    """Find isolated, bright gray-parcel faces close to the projected fingertips."""
    gray = cv2.cvtColor(view.bgr, cv2.COLOR_BGR2GRAY)
    saturation = view.bgr.max(axis=2) - view.bgr.min(axis=2)
    mask = np.uint8((gray >= 150) & (saturation <= 55))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    arm = view.wrist - view.pad
    arm /= max(np.linalg.norm(arm), 1.)
    image_h, image_w = gray.shape
    candidates = []
    for idx, (x, y, w, h, area) in enumerate(stats[1:], 1):
        # Small bright stickers on the gripper move with an empty hand.
        # Require a visible parcel face rather than a small moving patch.
        if (not 650 <= area <= 5500 or min(w, h) < 22 or max(w, h) > 120
                or max(w, h) > 3 * min(w, h) or area < .35 * w * h
                or x < 3 or y < 3 or x + w > image_w - 3 or y + h > image_h - 3):
            continue
        center = centers[idx]
        delta = center - view.pad
        # The wrist and forearm are often similar in color to the parcel.
        if np.linalg.norm(delta) > 90 or np.dot(delta, arm) > 18 or np.linalg.norm(center - view.wrist) < 20:
            continue
        pixels = gray[y:y+h, x:x+w][labels[y:y+h, x:x+w] == idx]
        bounds = tuple(int(v) for v in (x, y, w, h))
        candidates.append(ParcelPatch(center, int(area), (int(w), int(h)), float(np.median(pixels)), bounds))
    return gray, candidates


def parcel_reference(view):
    gray, candidates = parcel_patches(view)
    ranked = sorted(candidates, key=lambda p: np.linalg.norm(p.center - view.pad))
    if not ranked:
        return None
    if len(ranked) > 1:
        distances = [np.linalg.norm(p.center - view.pad) for p in ranked[:2]]
        if distances[1] - distances[0] < 13:
            return None
    mask = np.full(gray.shape, 255, np.uint8)
    cv2.circle(mask, tuple(np.rint(view.pad).astype(int)), 140, 0, -1)
    mask[int(.75 * len(mask)):] = 0
    points = cv2.goodFeaturesToTrack(gray, maxCorners=90, qualityLevel=.015, minDistance=9, mask=mask)
    if points is None or len(points) < 10:
        return None
    obj = ranked[0]
    x, y, w, h = obj.bounds
    obj_mask = np.zeros(gray.shape, np.uint8)
    obj_mask[y:y+h, x:x+w] = 255
    features = cv2.goodFeaturesToTrack(gray, maxCorners=26, qualityLevel=.014, minDistance=4, mask=obj_mask)
    if features is None or len(features) < 4:
        return None
    return ParcelReference(view, gray, points, obj, features)


def matched_points(before, after, points):
    moved, ok, _ = cv2.calcOpticalFlowPyrLK(before, after, points, None)
    if moved is None:
        return np.empty((0, 2)), np.empty((0, 2))
    returned, back_ok, _ = cv2.calcOpticalFlowPyrLK(after, before, moved, None)
    if returned is None:
        return np.empty((0, 2)), np.empty((0, 2))
    valid = (ok[:, 0] == 1) & (back_ok[:, 0] == 1) & (np.linalg.norm(returned[:, 0] - points[:, 0], axis=1) < 1.2)
    return points[valid, 0], moved[valid, 0]


def background_transform(reference, gray):
    source, dest = matched_points(reference.gray, gray, reference.background)
    if len(source) < 8:
        return None
    matrix, inliers = cv2.estimateAffinePartial2D(source, dest, method=cv2.RANSAC, ransacReprojThreshold=2.0)
    if matrix is None or np.count_nonzero(inliers) < max(7, .60 * len(source)):
        return None
    rotation_scale = matrix[:, :2]
    scale = np.linalg.norm(rotation_scale[0])
    if not .95 <= scale <= 1.05 or abs(rotation_scale[1, 0]) > .09:
        return None
    return matrix


def parcel_motion(reference, view):
    """Return auditable positive evidence only for a parcel moving with the wrist."""
    result = {"eye": view.eye, "sequence": view.sequence, "capture_ns": view.capture_ns, "confirmed": False}
    if view.sequence <= reference.view.sequence or view.capture_ns <= reference.view.capture_ns:
        return {**result, "reason": "stale_frame"}
    gray, candidates = parcel_patches(view)
    transform = background_transform(reference, gray)
    if transform is None:
        return {**result, "reason": "background_unstable"}
    def align(point):
        return np.asarray(point) @ transform[:, :2].T + transform[:, 2]

    bg = align(reference.patch.center) - reference.patch.center
    if np.linalg.norm(bg) > 32.:
        return {**result, "reason": "background_motion_too_large"}
    d = view.pad - align(reference.view.pad)
    length = float(np.linalg.norm(d))
    result["pad_px"] = d.tolist()
    result["background_px"] = bg.tolist()
    if length < 6.:
        return {**result, "reason": "pad_motion_too_small"}
    base = reference.patch
    matches = []
    for patch in candidates:
        if (not .58 <= patch.area / base.area <= 1.65
                or any(not .53 <= a / b <= 1.8 for a, b in zip(patch.extent, base.extent, strict=True))
                or abs(patch.median - base.median) > 28.):
            continue
        delta = patch.center - align(base.center)
        error = np.linalg.norm(delta - d)
        matches.append((float(error), delta))
    matches.sort(key=lambda item: item[0])
    if not matches:
        return {**result, "reason": "parcel_lost"}
    error, delta = matches[0]
    result["parcel_px"] = delta.tolist()
    if len(matches) > 1 and matches[1][0] - error < 5.:
        return {**result, "reason": "parcel_ambiguous"}
    if np.linalg.norm(delta) < 5. or np.dot(delta, d) < .80 * np.linalg.norm(delta) * length:
        return {**result, "reason": "parcel_did_not_follow"}
    if error > max(4., .48 * length):
        return {**result, "reason": "parcel_motion_mismatch"}
    src, dst = matched_points(reference.gray, gray, reference.features)
    feature_errors = np.linalg.norm(dst - align(src) - delta, axis=1)
    support = int(np.count_nonzero(feature_errors < max(3.5, .40 * length)))
    result["matching_features"] = support
    if support < max(4, .45 * len(src)):
        return {**result, "reason": "parcel_texture_mismatch"}
    return {**result, "reason": "parcel_followed", "confirmed": True}


class ParcelDragObserver:
    """A bounded, latest-frame CPU job independent of the policy GPU worker."""

    def __init__(self, projections):
        self.projections = {p.eye: p for p in projections}
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="parcel-drag")
        self.key = self.sequence = self.job = self.reference = None

    def poll(self, key, state, head_sample, now_ns):
        if key != self.key:
            self.key, self.sequence, self.reference = key, None, None
        evidence = None
        if self.job is not None and self.job[1].done():
            job_key, future = self.job
            self.job = None
            try:
                reference, evidence = future.result()
            except (cv2.error, ValueError) as exc:
                print(f"[GUARD] parcel image check: {exc}", flush=True)
                reference = None
            if key == job_key and reference is not None:
                self.reference = reference
            if key != job_key:
                evidence = None
        if state == "DRAG_WAIT" and self.reference is not None:
            if now_ns - self.reference.view.capture_ns > 300_000_000:
                self.reference = None
        needs_frame = state == "DRAG_MOVE" or (state == "DRAG_WAIT" and self.reference is None)
        if needs_frame and self.job is None and head_sample is not None:
            frame, stamp, q = head_sample
            if 0 <= now_ns - stamp <= MAX_HEAD_AGE_NS and frame.sequence != self.sequence:
                self.sequence = frame.sequence
                future = self.worker.submit(self._evaluate, self.reference, frame, stamp, q.copy())
                self.job = key, future
        return evidence

    def _evaluate(self, reference, frame, stamp, q):
        if reference is None:
            for projection in self.projections.values():
                view = projection.view(frame, stamp, q)
                if view is not None and (candidate := parcel_reference(view)) is not None:
                    return candidate, None
            return None, None
        view = self.projections[reference.view.eye].view(frame, stamp, q)
        if view is None:
            return None, {"sequence": int(frame.sequence), "capture_ns": stamp,
                          "confirmed": False, "reason": "head_projection_unavailable"}
        return None, parcel_motion(reference, view)

    def close(self):
        self.worker.shutdown(wait=True, cancel_futures=True)
