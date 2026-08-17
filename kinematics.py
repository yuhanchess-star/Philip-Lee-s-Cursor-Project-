"""Inverse kinematics, trajectory generation, and dual-arm collision checking.

Planar 3-DOF arms (shoulder, elbow, wrist) share a table-top workspace.
Collision geometry is a chain of capsules; paths that clip the other arm are
rerouted with a potential-field via-point.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

Vec2 = np.ndarray
Joints = np.ndarray


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    yaw: float

    def xy(self) -> np.ndarray:
        return np.array([self.x, self.y], dtype=float)


@dataclass(frozen=True)
class Capsule:
    p0: np.ndarray
    p1: np.ndarray
    radius: float


@dataclass(frozen=True)
class ArmGeometry:
    """Kinematic and collision parameters for one planar arm."""

    name: str
    base: tuple[float, float]
    lengths: tuple[float, float, float]
    link_radius: float
    joint_limits: tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
    max_joint_vel: float
    preferred_elbow_up: bool

    @property
    def max_reach(self) -> float:
        return float(sum(self.lengths)) - 1e-4


def wrap_angle(angle: float) -> float:
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


def unwrap_joints(q: Joints, q_ref: Joints) -> Joints:
    delta = np.arctan2(np.sin(q - q_ref), np.cos(q - q_ref))
    return q_ref + delta


def rotate2(points: np.ndarray, yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s], [s, c]])
    return points @ rot.T


def segment_distance(a0: Vec2, a1: Vec2, b0: Vec2, b1: Vec2) -> float:
    """Minimum distance between two finite 2D segments."""
    a = a1 - a0
    b = b1 - b0
    denom = float(np.dot(a, a) * np.dot(b, b) - np.dot(a, b) ** 2)
    if denom < 1e-12:
        return _point_segment_distance(a0, b0, b1)
    t = float(np.dot(a0 - b0, b) * np.dot(a, b) - np.dot(a0 - b0, a) * np.dot(b, b)) / denom
    u = float(np.dot(a0 - b0, b) + t * np.dot(a, b)) / float(np.dot(b, b) + 1e-12)
    t = float(np.clip(t, 0.0, 1.0))
    u = float(np.clip(u, 0.0, 1.0))
    pa = a0 + t * a
    pb = b0 + u * b
    return float(np.linalg.norm(pa - pb))


def _point_segment_distance(p: Vec2, a: Vec2, b: Vec2) -> float:
    ab = b - a
    t = float(np.clip(np.dot(p - a, ab) / (np.dot(ab, ab) + 1e-12), 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def closest_point_on_segment(p: Vec2, a: Vec2, b: Vec2) -> tuple[float, np.ndarray]:
    ab = b - a
    t = float(np.clip(np.dot(p - a, ab) / (np.dot(ab, ab) + 1e-12), 0.0, 1.0))
    q = a + t * ab
    return float(np.linalg.norm(p - q)), q


def capsules_collide(a: Capsule, b: Capsule, clearance: float = 0.0) -> bool:
    return segment_distance(a.p0, a.p1, b.p0, b.p1) < (a.radius + b.radius + clearance)


def min_clearance(a: Sequence[Capsule], b: Sequence[Capsule]) -> float:
    if not a or not b:
        return float("inf")
    best = float("inf")
    for ca in a:
        for cb in b:
            gap = segment_distance(ca.p0, ca.p1, cb.p0, cb.p1) - ca.radius - cb.radius
            if gap < best:
                best = gap
    return best


def repulsive_offset(
    point: Sequence[float],
    capsules: Iterable[Capsule],
    influence: float = 0.14,
    gain: float = 0.05,
) -> np.ndarray:
    """Potential-field repulsion from foreign capsules (other arm)."""
    p = np.asarray(point, dtype=float)
    offset = np.zeros(2)
    for cap in capsules:
        dist, closest = closest_point_on_segment(p, cap.p0, cap.p1)
        gap = dist - cap.radius
        if 1e-6 < gap < influence:
            away = p - closest
            normal = away / (np.linalg.norm(away) + 1e-9)
            offset += gain * (1.0 / gap - 1.0 / influence) * normal
    return offset


class PlanarArm:
    """Forward / inverse kinematics for a 3-revolute planar manipulator."""

    def __init__(self, geom: ArmGeometry) -> None:
        self.geom = geom
        self.base = np.array(geom.base, dtype=float)
        self.L = np.array(geom.lengths, dtype=float)

    def joints_in_limits(self, q: Joints) -> bool:
        for qi, (lo, hi) in zip(q, self.geom.joint_limits):
            if qi < lo - 1e-6 or qi > hi + 1e-6:
                return False
        return True

    def fk(self, q: Joints) -> Pose:
        q = np.asarray(q, dtype=float)
        ang = np.cumsum(q)
        xy = self.base.copy()
        for length, a in zip(self.L, ang):
            xy = xy + length * np.array([np.cos(a), np.sin(a)])
        return Pose(float(xy[0]), float(xy[1]), wrap_angle(float(ang[-1])))

    def joint_positions(self, q: Joints) -> np.ndarray:
        """Return (4, 2) points: base, j2, j3, tcp."""
        q = np.asarray(q, dtype=float)
        pts = [self.base.copy()]
        ang = 0.0
        xy = self.base.copy()
        for length, qi in zip(self.L, q):
            ang += qi
            xy = xy + length * np.array([np.cos(ang), np.sin(ang)])
            pts.append(xy.copy())
        return np.vstack(pts)

    def capsules(self, q: Joints, skip_gripper: bool = False) -> list[Capsule]:
        pts = self.joint_positions(q)
        last = 2 if skip_gripper else 3
        return [
            Capsule(pts[i], pts[i + 1], self.geom.link_radius)
            for i in range(last)
        ]

    def ik(
        self,
        x: float,
        y: float,
        yaw: float,
        q_seed: Joints | None = None,
        other_capsules: Sequence[Capsule] | None = None,
    ) -> Joints | None:
        """Geometric IK. Returns the best reachable solution, or None."""
        x, y = self._clamp_to_reach(x, y)
        yaw = wrap_angle(yaw)
        l1, l2, l3 = self.L
        wrist = np.array([x, y]) - l3 * np.array([np.cos(yaw), np.sin(yaw)])
        dx, dy = wrist - self.base
        dist = float(np.hypot(dx, dy))
        reach = l1 + l2
        if dist > reach - 1e-6:
            dist = reach - 1e-6
            scale = dist / (np.hypot(dx, dy) + 1e-12)
            dx, dy = dx * scale, dy * scale
            wrist = self.base + np.array([dx, dy])
        if dist < 1e-6:
            return None

        cos_q2 = (dx * dx + dy * dy - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)
        cos_q2 = float(np.clip(cos_q2, -1.0, 1.0))
        sin_q2_abs = float(np.sqrt(max(0.0, 1.0 - cos_q2 * cos_q2)))

        candidates: list[Joints] = []
        for elbow_up in (True, False):
            sin_q2 = sin_q2_abs if elbow_up else -sin_q2_abs
            q2 = float(np.arctan2(sin_q2, cos_q2))
            k1 = l1 + l2 * cos_q2
            k2 = l2 * sin_q2
            q1 = float(np.arctan2(dy, dx) - np.arctan2(k2, k1))
            q3 = wrap_angle(yaw - q1 - q2)
            q = np.array([q1, q2, q3], dtype=float)
            if self.joints_in_limits(q):
                candidates.append(q)

        if not candidates:
            # Last resort: ignore joint limits so the controller can still command a pose.
            q1 = float(np.arctan2(dy, dx) - np.arctan2(l2 * sin_q2_abs, l1 + l2 * cos_q2))
            q2 = float(np.arctan2(sin_q2_abs, cos_q2))
            q3 = wrap_angle(yaw - q1 - q2)
            candidates.append(np.array([q1, q2, q3], dtype=float))
        if q_seed is not None:
            q_seed = np.asarray(q_seed, dtype=float)
            candidates = [unwrap_joints(q, q_seed) for q in candidates]

        def score(q: Joints) -> float:
            s = 0.0
            # Prefer the arm's natural elbow and continuity with the seed.
            elbow_up = q[1] > 0
            if elbow_up == self.geom.preferred_elbow_up:
                s += 0.35
            if q_seed is not None:
                s -= 0.55 * float(np.linalg.norm(q - q_seed))
            if other_capsules:
                s += 2.4 * min(min_clearance(self.capsules(q), other_capsules), 0.25)
            return s

        return max(candidates, key=score)

    def _clamp_to_reach(self, x: float, y: float) -> tuple[float, float]:
        delta = np.array([x, y]) - self.base
        dist = float(np.linalg.norm(delta))
        max_r = self.geom.max_reach
        if dist > max_r:
            delta = delta * (max_r / (dist + 1e-12))
            p = self.base + delta
            return float(p[0]), float(p[1])
        return x, y

    def approach_pose(self, pose: Pose, standoff: float) -> Pose:
        return Pose(
            pose.x - standoff * np.cos(pose.yaw),
            pose.y - standoff * np.sin(pose.yaw),
            pose.yaw,
        )


def sample_joint_path(q0: Joints, q1: Joints, n: int = 18) -> list[Joints]:
    q0 = np.asarray(q0, dtype=float)
    q1 = np.asarray(q1, dtype=float)
    return [q0 * (1 - t) + q1 * t for t in np.linspace(0.0, 1.0, n)]


def path_collision_free(
    arm: PlanarArm,
    q0: Joints,
    q1: Joints,
    other: Sequence[Capsule],
    clearance: float = 0.008,
    skip_gripper: bool = False,
) -> bool:
    if not other:
        return True
    for q in sample_joint_path(q0, q1):
        caps = arm.capsules(q, skip_gripper=skip_gripper)
        if min_clearance(caps, other) < clearance:
            return False
    return True


def cosine_interpolate(q0: Joints, q1: Joints, s: float) -> Joints:
    s = float(np.clip(s, 0.0, 1.0))
    w = 0.5 - 0.5 * np.cos(np.pi * s)
    return q0 * (1.0 - w) + q1 * w


def motion_duration(q0: Joints, q1: Joints, max_vel: float) -> float:
    delta = np.abs(np.asarray(q1) - np.asarray(q0))
    return float(np.max(delta) / max(max_vel, 1e-3)) + 0.08


def plan_avoiding_path(
    arm: PlanarArm,
    q_start: Joints,
    target: Pose,
    other_capsules: Sequence[Capsule],
    skip_gripper: bool = False,
) -> list[Joints]:
    """Joint-space path from q_start to target, with a via-point if needed."""
    q_start = np.asarray(q_start, dtype=float)
    q_goal = arm.ik(target.x, target.y, target.yaw, q_start, other_capsules)
    if q_goal is None:
        q_goal = arm.ik(target.x, target.y, target.yaw, q_start)
    if q_goal is None:
        return [q_start]

    q_goal = unwrap_joints(q_goal, q_start)
    if path_collision_free(arm, q_start, q_goal, other_capsules, skip_gripper=skip_gripper):
        return [q_start, q_goal]

    start_ee = arm.fk(q_start)
    mid = np.array([(start_ee.x + target.x) * 0.5, (start_ee.y + target.y) * 0.5])
    mid = mid + repulsive_offset(mid, other_capsules)
    yaw_mid = wrap_angle(0.5 * (start_ee.yaw + target.yaw))

    offsets = [(0.0, 0.18), (0.0, -0.18), (0.0, 0.28), (0.0, -0.28), (0.10, 0.12), (-0.10, 0.12)]
    for dx, dy in offsets:
        via_xy = mid + np.array([dx, dy])
        via_xy = via_xy + repulsive_offset(via_xy, other_capsules)
        q_via = arm.ik(float(via_xy[0]), float(via_xy[1]), yaw_mid, q_start, other_capsules)
        if q_via is None:
            continue
        q_via = unwrap_joints(q_via, q_start)
        if path_collision_free(
            arm, q_start, q_via, other_capsules, skip_gripper=skip_gripper
        ) and path_collision_free(
            arm, q_via, q_goal, other_capsules, skip_gripper=skip_gripper
        ):
            return [q_start, q_via, q_goal]

    return [q_start, q_goal]
