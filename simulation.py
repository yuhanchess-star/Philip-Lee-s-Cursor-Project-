"""Shared workspace, asymmetric pieces, dual arms, and board state tracking."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Deque, Literal

import numpy as np

from kinematics import (
    ArmGeometry,
    Capsule,
    Joints,
    PlanarArm,
    Pose,
    cosine_interpolate,
    min_clearance,
    motion_duration,
    plan_avoiding_path,
    rotate2,
    wrap_angle,
)

ArmName = Literal["A", "B"]


class PieceShape(str, Enum):
    SQUARE = "square"
    RECT = "rect"
    BAR = "bar"
    L_SHAPE = "l_shape"
    TRIANGLE = "triangle"
    DIAMOND = "diamond"


SHAPE_COLORS = {
    PieceShape.SQUARE: "#6ea8fe",
    PieceShape.RECT: "#7bdff2",
    PieceShape.BAR: "#b388ff",
    PieceShape.L_SHAPE: "#ff8fab",
    PieceShape.TRIANGLE: "#ffd166",
    PieceShape.DIAMOND: "#80ed99",
}


def local_polygon(shape: PieceShape, width: float, height: float) -> np.ndarray:
    """Closed-ish polygon in the piece frame, centered at the origin."""
    w, h = width * 0.5, height * 0.5
    if shape is PieceShape.SQUARE:
        return np.array([[-w, -h], [w, -h], [w, h], [-w, h]])
    if shape is PieceShape.RECT or shape is PieceShape.BAR:
        return np.array([[-w, -h], [w, -h], [w, h], [-w, h]])
    if shape is PieceShape.DIAMOND:
        return np.array([[0, -h], [w, 0], [0, h], [-w, 0]])
    if shape is PieceShape.TRIANGLE:
        return np.array([[-w, -h], [w, -h], [0, h]])
    # L-shape: wide base + tall back, COM slightly off-center.
    return np.array(
        [
            [-w, -h],
            [w, -h],
            [w, -h * 0.15],
            [w * 0.15, -h * 0.15],
            [w * 0.15, h],
            [-w, h],
        ]
    )


@dataclass
class Piece:
    piece_id: int
    shape: PieceShape
    width: float
    height: float
    mass: float
    com_offset: tuple[float, float]
    color: str
    x: float
    y: float
    yaw: float
    target_slot: int
    held_by: ArmName | None = None
    grasp_offset: float = 0.0
    placed: bool = False

    @property
    def polygon(self) -> np.ndarray:
        pts = local_polygon(self.shape, self.width, self.height)
        pts = pts + np.array(self.com_offset)
        return rotate2(pts, self.yaw) + np.array([self.x, self.y])

    @property
    def aabb(self) -> tuple[float, float, float, float]:
        poly = self.polygon
        return (
            float(poly[:, 0].min()),
            float(poly[:, 1].min()),
            float(poly[:, 0].max()),
            float(poly[:, 1].max()),
        )


@dataclass
class Slot:
    index: int
    row: int
    col: int
    x: float
    y: float
    required_yaw: float
    occupant: int | None = None


@dataclass
class PlacementResult:
    piece_id: int
    slot: int
    position_error: float
    yaw_error: float
    shape_ok: bool
    success: bool


class Command:
    def step(self, dt: float, arm: "SimArm", world: "Simulation") -> bool:
        raise NotImplementedError


@dataclass
class MoveJoints(Command):
    waypoints: list[Joints]
    max_vel: float
    _i: int = 0
    _t: float = 0.0
    _duration: float = 0.0
    _q0: Joints | None = None

    def step(self, dt: float, arm: "SimArm", world: "Simulation") -> bool:
        if self._q0 is None:
            self._q0 = arm.q.copy()
            self._duration = motion_duration(self._q0, self.waypoints[self._i], self.max_vel)
        self._t += dt
        s = 1.0 if self._duration <= 1e-6 else min(1.0, self._t / self._duration)
        arm.q = cosine_interpolate(self._q0, self.waypoints[self._i], s)
        if s < 1.0:
            return False
        self._i += 1
        self._t = 0.0
        self._q0 = None
        return self._i >= len(self.waypoints)


@dataclass
class Wait(Command):
    remaining: float

    def step(self, dt: float, arm: "SimArm", world: "Simulation") -> bool:
        self.remaining -= dt
        return self.remaining <= 0.0


@dataclass
class Grasp(Command):
    piece_id: int
    dwell: float = 0.28
    _elapsed: float = 0.0

    def step(self, dt: float, arm: "SimArm", world: "Simulation") -> bool:
        self._elapsed += dt
        if self._elapsed < self.dwell:
            return False
        piece = world.piece_by_id(self.piece_id)
        ee = arm.tcp()
        piece.held_by = arm.name
        piece.placed = False
        piece.grasp_offset = wrap_angle(ee.yaw - piece.yaw)
        arm.holding_id = piece.piece_id
        slot = world.board.slot_holding(piece.piece_id)
        if slot is not None:
            slot.occupant = None
        return True


@dataclass
class Release(Command):
    dwell: float = 0.22
    _elapsed: float = 0.0

    def step(self, dt: float, arm: "SimArm", world: "Simulation") -> bool:
        self._elapsed += dt
        if self._elapsed < self.dwell:
            return False
        if arm.holding_id is not None:
            piece = world.piece_by_id(arm.holding_id)
            if piece.held_by == arm.name:
                piece.held_by = None
            arm.holding_id = None
        return True


class SimArm:
    def __init__(self, name: ArmName, geom: ArmGeometry, home_pose: Pose) -> None:
        self.name = name
        self.geom = geom
        self.model = PlanarArm(geom)
        self.home_pose = home_pose
        home_q = self.model.ik(home_pose.x, home_pose.y, home_pose.yaw)
        if home_q is None:
            raise RuntimeError(f"Home pose unreachable for arm {name}")
        self.q = home_q
        self.holding_id: int | None = None
        self.commands: Deque[Command] = deque()
        self.max_payload = 0.5 if name == "A" else 2.0

    @property
    def busy(self) -> bool:
        return bool(self.commands)

    def tcp(self) -> Pose:
        return self.model.fk(self.q)

    def capsules(self, skip_gripper: bool = False) -> list[Capsule]:
        return self.model.capsules(self.q, skip_gripper=skip_gripper)

    def enqueue(self, cmd: Command) -> None:
        self.commands.append(cmd)

    def move_to(
        self,
        pose: Pose,
        other_capsules: list[Capsule],
        skip_gripper: bool = False,
    ) -> None:
        path = plan_avoiding_path(
            self.model, self._last_queued_q(), pose, other_capsules, skip_gripper
        )
        # First waypoint is the current/last configuration.
        goals = path[1:] if len(path) > 1 else path
        if goals:
            self.enqueue(MoveJoints(waypoints=goals, max_vel=self.geom.max_joint_vel))

    def _last_queued_q(self) -> Joints:
        q = self.q.copy()
        for cmd in self.commands:
            if isinstance(cmd, MoveJoints) and cmd.waypoints:
                q = cmd.waypoints[-1]
        return q

    def step(self, dt: float, world: "Simulation") -> None:
        if not self.commands:
            return
        if self.commands[0].step(dt, self, world):
            self.commands.popleft()


class Board:
    def __init__(self, origin: tuple[float, float], rows: int, cols: int, pitch: float) -> None:
        self.origin = origin
        self.rows = rows
        self.cols = cols
        self.pitch = pitch
        self.slots: list[Slot] = []
        idx = 0
        for r in range(rows):
            for c in range(cols):
                self.slots.append(
                    Slot(
                        index=idx,
                        row=r,
                        col=c,
                        x=origin[0] + c * pitch,
                        y=origin[1] + r * pitch,
                        required_yaw=0.0,
                    )
                )
                idx += 1

    def slot_holding(self, piece_id: int) -> Slot | None:
        for slot in self.slots:
            if slot.occupant == piece_id:
                return slot
        return None

    def bounds(self) -> tuple[float, float, float, float]:
        pad = self.pitch * 0.45
        xs = [s.x for s in self.slots]
        ys = [s.y for s in self.slots]
        return (min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad)


@dataclass
class WorkspaceConfig:
    width: float = 1.20
    height: float = 0.80
    bin_rect: tuple[float, float, float, float] = (0.14, 0.07, 0.32, 0.30)
    handoff: tuple[float, float] = (0.56, 0.40)
    board_origin: tuple[float, float] = (0.74, 0.48)
    board_rows: int = 3
    board_cols: int = 3
    slot_pitch: float = 0.09
    position_tol: float = 0.018
    yaw_tol: float = np.deg2rad(12.0)


def default_arm_geometries() -> tuple[ArmGeometry, ArmGeometry]:
    limits = ((-2.5, 2.5), (-2.7, 2.7), (-2.9, 2.9))
    arm_a = ArmGeometry(
        name="A",
        base=(0.05, 0.40),
        lengths=(0.25, 0.22, 0.06),
        link_radius=0.015,
        joint_limits=limits,
        max_joint_vel=1.85,
        preferred_elbow_up=True,
    )
    arm_b = ArmGeometry(
        name="B",
        base=(1.15, 0.40),
        lengths=(0.32, 0.28, 0.07),
        link_radius=0.023,
        joint_limits=limits,
        max_joint_vel=2.15,
        preferred_elbow_up=False,
    )
    return arm_a, arm_b


class Simulation:
    """Table-top dual-arm world: bin, handoff zone, and target board."""

    def __init__(self, n_pieces: int = 6, seed: int = 7, config: WorkspaceConfig | None = None) -> None:
        self.config = config or WorkspaceConfig()
        self.rng = np.random.default_rng(seed)
        self.time = 0.0
        self.collision_events = 0
        self._was_colliding = False
        self._in_handoff = False
        self.log: list[str] = []

        geom_a, geom_b = default_arm_geometries()
        self.arm_a = SimArm("A", geom_a, Pose(0.20, 0.42, 0.0))
        self.arm_b = SimArm("B", geom_b, Pose(0.98, 0.42, np.pi))
        self.board = Board(
            self.config.board_origin,
            self.config.board_rows,
            self.config.board_cols,
            self.config.slot_pitch,
        )
        self.pieces: list[Piece] = []
        self._spawn_pieces(n_pieces)

    def log_event(self, message: str) -> None:
        line = f"[{self.time:6.2f}s] {message}"
        self.log.append(line)

    def piece_by_id(self, piece_id: int) -> Piece:
        return next(p for p in self.pieces if p.piece_id == piece_id)

    def arm(self, name: ArmName) -> SimArm:
        return self.arm_a if name == "A" else self.arm_b

    def other_capsules(self, name: ArmName, skip_gripper: bool | None = None) -> list[Capsule]:
        skip = self._in_handoff if skip_gripper is None else skip_gripper
        other = self.arm_b if name == "A" else self.arm_a
        return other.capsules(skip_gripper=skip)

    def set_handoff_mode(self, active: bool) -> None:
        self._in_handoff = active

    def _spawn_pieces(self, n_pieces: int) -> None:
        n_slots = len(self.board.slots)
        n_pieces = int(np.clip(n_pieces, 1, n_slots))
        slot_order = self.rng.permutation(n_slots)[:n_pieces]
        yaws = self.rng.choice([0.0, np.pi / 2, np.pi, 3 * np.pi / 2], size=n_pieces)

        catalogs = [
            (PieceShape.SQUARE, 0.036, 0.036, 0.10, 0.18),
            (PieceShape.RECT, 0.048, 0.030, 0.14, 0.26),
            (PieceShape.BAR, 0.062, 0.018, 0.16, 0.32),
            (PieceShape.L_SHAPE, 0.046, 0.046, 0.18, 0.38),
            (PieceShape.TRIANGLE, 0.042, 0.040, 0.09, 0.20),
            (PieceShape.DIAMOND, 0.040, 0.040, 0.12, 0.24),
        ]

        bx, by, bw, bh = self.config.bin_rect
        placed_aabbs: list[tuple[float, float, float, float]] = []

        for i, slot_idx in enumerate(slot_order):
            shape, w, h, m0, m1 = catalogs[i % len(catalogs)]
            # Jitter dimensions and mass so the bin is genuinely mixed.
            width = float(w * self.rng.uniform(0.88, 1.12))
            height = float(h * self.rng.uniform(0.88, 1.12))
            mass = float(self.rng.uniform(m0, m1))
            com = (
                float(self.rng.uniform(-0.004, 0.004)),
                float(self.rng.uniform(-0.004, 0.004)),
            )
            x, y, yaw = self._sample_bin_pose(bx, by, bw, bh, width, height, placed_aabbs)
            slot = self.board.slots[int(slot_idx)]
            slot.required_yaw = float(yaws[i])
            piece = Piece(
                piece_id=i,
                shape=shape,
                width=width,
                height=height,
                mass=mass,
                com_offset=com,
                color=SHAPE_COLORS[shape],
                x=x,
                y=y,
                yaw=yaw,
                target_slot=slot.index,
            )
            placed_aabbs.append(piece.aabb)
            self.pieces.append(piece)

        self.log_event(
            f"Spawned {len(self.pieces)} mixed pieces in the input bin "
            f"(board {self.board.rows}x{self.board.cols})."
        )

    def _sample_bin_pose(
        self,
        bx: float,
        by: float,
        bw: float,
        bh: float,
        width: float,
        height: float,
        occupied: list[tuple[float, float, float, float]],
    ) -> tuple[float, float, float]:
        pad = max(width, height) * 0.65
        for _ in range(80):
            yaw = float(self.rng.uniform(-np.pi, np.pi))
            x = float(self.rng.uniform(bx + pad, bx + bw - pad))
            y = float(self.rng.uniform(by + pad, by + bh - pad))
            probe = Piece(
                piece_id=-1,
                shape=PieceShape.SQUARE,
                width=width,
                height=height,
                mass=0.0,
                com_offset=(0.0, 0.0),
                color="#000",
                x=x,
                y=y,
                yaw=yaw,
                target_slot=-1,
            )
            a = probe.aabb
            if any(_aabb_overlap(a, b, gap=0.012) for b in occupied):
                continue
            return x, y, yaw
        return bx + bw * 0.5, by + bh * 0.5, 0.0

    def step(self, dt: float) -> None:
        self.arm_a.step(dt, self)
        self.arm_b.step(dt, self)
        self._attach_held_pieces()
        colliding = self._arms_colliding()
        if colliding and not self._was_colliding:
            self.collision_events += 1
            self.log_event("Collision warning: arm capsules overlapped")
        self._was_colliding = colliding
        self.time += dt

    def _attach_held_pieces(self) -> None:
        for arm in (self.arm_a, self.arm_b):
            if arm.holding_id is None:
                continue
            piece = self.piece_by_id(arm.holding_id)
            if piece.held_by != arm.name:
                continue
            ee = arm.tcp()
            piece.x, piece.y = ee.x, ee.y
            piece.yaw = wrap_angle(ee.yaw - piece.grasp_offset)

    def _arms_colliding(self) -> bool:
        skip = self._in_handoff
        gap = min_clearance(
            self.arm_a.capsules(skip_gripper=skip),
            self.arm_b.capsules(skip_gripper=skip),
        )
        return gap < 0.004

    def verify_piece(self, piece: Piece) -> PlacementResult:
        slot = self.board.slots[piece.target_slot]
        pos_err = float(np.hypot(piece.x - slot.x, piece.y - slot.y))
        yaw_err = abs(wrap_angle(piece.yaw - slot.required_yaw))
        held = piece.held_by is not None
        success = (
            (not held)
            and pos_err <= self.config.position_tol
            and yaw_err <= self.config.yaw_tol
            and slot.occupant == piece.piece_id
        )
        return PlacementResult(
            piece_id=piece.piece_id,
            slot=slot.index,
            position_error=pos_err,
            yaw_error=yaw_err,
            shape_ok=True,
            success=success,
        )

    def seat_on_slot(self, piece: Piece) -> PlacementResult:
        slot = self.board.slots[piece.target_slot]
        slot.occupant = piece.piece_id
        piece.placed = True
        result = self.verify_piece(piece)
        status = "OK" if result.success else "MISALIGNED"
        self.log_event(
            f"Piece {piece.piece_id} ({piece.shape.value}, {piece.mass:.2f} kg) "
            f"-> slot ({slot.row},{slot.col}) {status}  "
            f"pos_err={result.position_error*1000:.1f} mm  "
            f"yaw_err={np.degrees(result.yaw_error):.1f} deg"
        )
        return result

    def board_accuracy(self) -> tuple[int, int, float, float]:
        placed = [p for p in self.pieces if p.placed and p.held_by is None]
        results = [self.verify_piece(p) for p in placed]
        ok = sum(1 for r in results if r.success)
        if not results:
            return 0, len(self.pieces), 0.0, 0.0
        rmse_p = float(np.sqrt(np.mean([r.position_error**2 for r in results])))
        rmse_y = float(np.sqrt(np.mean([r.yaw_error**2 for r in results])))
        return ok, len(self.pieces), rmse_p, rmse_y


def _aabb_overlap(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    gap: float = 0.0,
) -> bool:
    return not (
        a[2] + gap < b[0] or b[2] + gap < a[0] or a[3] + gap < b[1] or b[3] + gap < a[1]
    )
