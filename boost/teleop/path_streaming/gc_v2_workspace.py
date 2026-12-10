"""Sample arm paths against robot geometry and optional scene constraints."""

import numpy as np

from .gc_v2_control import LEFT, RIGHT, URDF


class Workspace:
    def __init__(self, kin, profile=None):
        import coal

        self.kin = kin
        self.coal = coal
        profile = {} if profile is None else profile
        self.ee_bounds = profile.get("ee_bounds_m")
        if self.ee_bounds is not None:
            lo, hi = np.asarray(self.ee_bounds, dtype=float)
            if lo.shape != (3,) or not np.isfinite([lo, hi]).all() or np.any(lo >= hi):
                raise ValueError("invalid pelvis-frame EE bounds")
            self.ee_bounds = (lo, hi)
        self.clearance = float(profile.get("clearance_m", .005))
        if not .005 <= self.clearance <= .05:
            raise ValueError("workspace clearance must be between 5 and 50 mm")
        self.obstacles = []
        for name, bounds in profile.get("keepouts", {}).items():
            lo, hi = np.asarray(bounds, dtype=float)
            if lo.shape != (3,) or not np.isfinite([lo, hi]).all() or np.any(lo >= hi):
                raise ValueError(f"invalid keepout bounds: {name}")
            transform = coal.Transform3s(np.eye(3), (lo + hi) / 2)
            shape = coal.Box(*(hi - lo))
            self.obstacles.append((name, shape, transform))

        pin = kin.pin
        self.geometry = pin.buildGeomFromUrdf(
            kin.model, str(URDF), pin.GeometryType.COLLISION, package_dirs=[str(URDF.parent)]
        )
        links = [kin.model.frames[obj.parentFrame].name for obj in self.geometry.geometryObjects]
        moving = ("right_shoulder", "right_elbow", "right_wrist", "right_dex1")
        self.moving = [i for i, name in enumerate(links) if name.startswith(moving)]
        fixed = [i for i, name in enumerate(links) if name.startswith(
            ("head_", "torso_", "pelvis_", "left_shoulder", "left_elbow", "left_wrist", "left_dex1",
             "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle")
        )]
        self.pairs = []
        for i in self.moving:
            for j in fixed:
                # Shoulder and torso meshes meet at the joint by construction.
                if links[i].startswith("right_shoulder") and links[j] == "torso_link":
                    continue
                self.pairs.append((i, j))
            if links[i].startswith(("right_wrist", "right_dex1")):
                self.pairs.extend((i, j) for j in self.moving if links[j].startswith("right_shoulder"))
        self.data = pin.GeometryData(self.geometry)
        self.request = coal.DistanceRequest()
        self.shapes = []
        for obj in self.geometry.geometryObjects:
            shape, center = obj.geometry, np.zeros(3)
            if "_dex1_finger_link_" in obj.name:
                shape.computeLocalAABB()
                lo = np.asarray(shape.aabb_local.min_).copy()
                hi = np.asarray(shape.aabb_local.max_).copy()
                sign = -1 if "_link_1_" in obj.name else 1
                shifts = [sign * -.020, sign * .0245]
                lo[1] += min(shifts)
                hi[1] += max(shifts)
                shape, center = coal.Box(*(hi - lo)), (lo + hi) / 2
            elif isinstance(shape, coal.BVHModelBase):
                # Conservative outer hulls keep clearance queries inside the
                # 5 Hz decision budget. Triangle mesh distance is too slow.
                shape.buildConvexHull(True, "Qt")
                shape = shape.convex
                if shape is None:
                    raise ValueError(f"cannot construct collision hull for {obj.name}")
            self.shapes.append((shape, center))

    def _distance(self, first, first_pose, second, second_pose):
        return self.coal.distance(first, first_pose, second, second_pose,
                                  self.request, self.coal.DistanceResult())

    def check(self, q, left, start, end):
        q = q.copy()
        q[LEFT] = left
        model, data, pin = self.kin.model, self.kin.data, self.kin.pin
        collision_objects = self.geometry.geometryObjects
        for fraction in np.linspace(0, 1, 7):
            q[RIGHT] = start + fraction * (end - start)
            ee = self.kin.forward(q)[:3, 3]
            if self.ee_bounds is not None:
                lo, hi = self.ee_bounds
                if np.any(ee < lo) or np.any(ee > hi):
                    raise ValueError("right EE outside configured workspace")
            pin.updateGeometryPlacements(model, data, self.geometry, self.data)
            transforms = [self.coal.Transform3s(pose.rotation, pose.translation + pose.rotation @ center)
                          for pose, (_, center) in zip(self.data.oMg, self.shapes, strict=True)]
            for i, j in self.pairs:
                if self._distance(self.shapes[i][0], transforms[i],
                                  self.shapes[j][0], transforms[j]) < self.clearance:
                    raise ValueError(f"self-collision clearance: {collision_objects[i].name} / {collision_objects[j].name}")
            for i in self.moving:
                for name, shape, transform in self.obstacles:
                    if self._distance(self.shapes[i][0], transforms[i],
                                      shape, transform) < self.clearance:
                        raise ValueError(f"keepout clearance: {collision_objects[i].name} / {name}")
