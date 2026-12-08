from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def skew(v: np.ndarray) -> np.ndarray:
    x, y, z = np.asarray(v, dtype=np.float64)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def quat_wxyz_to_matrix(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n == 0:
        raise ValueError("zero quaternion")
    w, x, y, z = q / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def matrix_to_quat_wxyz(r: np.ndarray) -> np.ndarray:
    xyzw = Rotation.from_matrix(np.asarray(r, dtype=np.float64)).as_quat()
    q = np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float64)
    if q[0] < 0:
        q = -q
    return q / np.linalg.norm(q)


def transform(p: np.ndarray | None = None, r: np.ndarray | None = None) -> np.ndarray:
    out = np.eye(4, dtype=np.float64)
    if r is not None:
        out[:3, :3] = np.asarray(r, dtype=np.float64)
    if p is not None:
        out[:3, 3] = np.asarray(p, dtype=np.float64)
    return out


def transform_from_quat(p: np.ndarray, q_wxyz: np.ndarray) -> np.ndarray:
    return transform(p, quat_wxyz_to_matrix(q_wxyz))


def inverse(t: np.ndarray) -> np.ndarray:
    r = t[:3, :3]
    p = t[:3, 3]
    return transform(-r.T @ p, r.T)


def se3_exp(xi: np.ndarray) -> np.ndarray:
    xi = np.asarray(xi, dtype=np.float64)
    v, w = xi[:3], xi[3:]
    theta = float(np.linalg.norm(w))
    wx = skew(w)
    if theta < 1e-10:
        r = np.eye(3) + wx + 0.5 * wx @ wx
        vmat = np.eye(3) + 0.5 * wx + (1.0 / 6.0) * wx @ wx
    else:
        r = Rotation.from_rotvec(w).as_matrix()
        vmat = np.eye(3) + ((1 - math.cos(theta)) / theta**2) * wx + ((theta - math.sin(theta)) / theta**3) * wx @ wx
    return transform(vmat @ v, r)


def se3_log(t: np.ndarray) -> np.ndarray:
    """Logarithm coordinates matching se3_exp's [translation, rotation] order."""
    t = np.asarray(t, dtype=np.float64)
    w = Rotation.from_matrix(t[:3, :3]).as_rotvec()
    theta = float(np.linalg.norm(w))
    wx = skew(w)
    if theta < 1e-10:
        vinv = np.eye(3) - 0.5 * wx + (1.0 / 12.0) * wx @ wx
    else:
        coefficient = (1.0 / theta**2) - (1.0 + math.cos(theta)) / (2.0 * theta * math.sin(theta))
        vinv = np.eye(3) - 0.5 * wx + coefficient * wx @ wx
    return np.r_[vinv @ t[:3, 3], w]


def perturb_right(t0: np.ndarray, xi: np.ndarray) -> np.ndarray:
    return np.asarray(t0, dtype=np.float64) @ se3_exp(xi)


def rotation_distance(r0: np.ndarray, r1: np.ndarray) -> float:
    rel = np.asarray(r0, dtype=np.float64).T @ np.asarray(r1, dtype=np.float64)
    return math.acos(float(np.clip((np.trace(rel) - 1) * 0.5, -1, 1)))


def interpolate_transform(t0: np.ndarray, t1: np.ndarray, u: float) -> np.ndarray:
    u = float(np.clip(u, 0, 1))
    r = Slerp([0.0, 1.0], Rotation.from_matrix([t0[:3, :3], t1[:3, :3]]))([u]).as_matrix()[0]
    return transform((1 - u) * t0[:3, 3] + u * t1[:3, 3], r)


def hermite(q0: np.ndarray, dq0: np.ndarray, q1: np.ndarray, dq1: np.ndarray, dt: float, u: float) -> np.ndarray:
    u = float(u)
    h00, h10 = 2 * u**3 - 3 * u**2 + 1, u**3 - 2 * u**2 + u
    h01, h11 = -2 * u**3 + 3 * u**2, u**3 - u**2
    return h00 * q0 + h10 * dt * dq0 + h01 * q1 + h11 * dt * dq1


def robust_transform_mean(transforms: list[np.ndarray]) -> np.ndarray:
    if not transforms:
        raise ValueError("no transforms to average")
    p = np.median(np.stack([t[:3, 3] for t in transforms]), axis=0)
    rotations = [t[:3, :3] for t in transforms]
    quaternions = np.stack([matrix_to_quat_wxyz(r) for r in rotations])
    reference = quaternions[0]
    quaternions[np.einsum("ij,j->i", quaternions, reference) < 0] *= -1
    estimate = np.median(quaternions, axis=0)
    estimate /= max(1e-12, float(np.linalg.norm(estimate)))
    for _ in range(100):
        differences = np.linalg.norm(quaternions - estimate, axis=1)
        weights = 1.0 / np.maximum(differences, 1e-12)
        updated = np.sum(quaternions * weights[:, None], axis=0)
        updated /= max(1e-12, float(np.linalg.norm(updated)))
        if float(updated @ estimate) < 0:
            updated = -updated
        if np.linalg.norm(updated - estimate) < 1e-12:
            estimate = updated
            break
        estimate = updated
    r0 = quat_wxyz_to_matrix(estimate)
    return transform(p, r0)


def axial_normalize(p: np.ndarray, r: np.ndarray, axis: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    e1 = np.eye(3)[int(np.argmin(np.abs(axis)))]
    e1 = e1 - axis * float(e1 @ axis)
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    p = np.asarray(p, dtype=np.float64)
    phi = math.atan2(float(e2 @ p), float(e1 @ p))
    turn = Rotation.from_rotvec(-phi * axis).as_matrix()
    return turn @ p, turn @ np.asarray(r, dtype=np.float64), phi


def axial_rotation_distance(r0: np.ndarray, r1: np.ndarray, axis: np.ndarray) -> float:
    axis = np.asarray(axis, dtype=np.float64)
    axis /= np.linalg.norm(axis)
    a = np.asarray(r0, dtype=np.float64) @ axis
    b = np.asarray(r1, dtype=np.float64) @ axis
    return math.acos(float(np.clip(a @ b, -1, 1)))
