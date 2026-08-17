"""Task allocation, pick -> handoff -> place sequencing, and arm synchronization."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto

import numpy as np

from kinematics import Pose, wrap_angle
from simulation import ArmName, Grasp, PlacementResult, Release, Simulation, Wait


class Phase(Enum):
    IDLE = auto()
    PREPOSITION = auto()
    PICK = auto()
    TO_HANDOFF = auto()
    HANDOFF = auto()
    PLACE = auto()
    RETRACT = auto()
    COMPLETE = auto()


PHASE_LABEL = {
    Phase.IDLE: "idle",
    Phase.PREPOSITION: "pre-position",
    Phase.PICK: "pick",
    Phase.TO_HANDOFF: "carry to handoff",
    Phase.HANDOFF: "synchronized handoff",
    Phase.PLACE: "place on board",
    Phase.RETRACT: "retract",
    Phase.COMPLETE: "complete",
}


@dataclass
class Job:
    piece_id: int
    slot_index: int


@dataclass
class ControllerStats:
    handoffs: int = 0
    placements: list[PlacementResult] = field(default_factory=list)

    @property
    def successes(self) -> int:
        return sum(1 for r in self.placements if r.success)


class DualArmController:
    """Coordinates Arm A (precision picker) and Arm B (heavy-lifter / placer).

    Workspace is asymmetric: A reaches the input bin but not the board; B
    reaches the board but not the bin. Every piece therefore travels through
    a center handoff zone. B pre-positions while A is still picking so both
    arms stay busy without crossing into each other.
    """

    STANDOFF = 0.055

    def __init__(self, world: Simulation) -> None:
        self.world = world
        self.phase = Phase.IDLE
        self.jobs = [
            Job(piece_id=p.piece_id, slot_index=p.target_slot)
            for p in sorted(world.pieces, key=lambda p: (p.mass, p.piece_id))
        ]
        self.job_index = -1
        self.current: Job | None = None
        self.stats = ControllerStats()
        self._place_pending = False

    @property
    def label(self) -> str:
        return PHASE_LABEL[self.phase]

    @property
    def done(self) -> bool:
        return self.phase is Phase.COMPLETE

    def tick(self) -> None:
        if self.phase is Phase.COMPLETE:
            return

        a_busy = self.world.arm_a.busy
        b_busy = self.world.arm_b.busy

        if self.phase is Phase.IDLE:
            self._start_next_job()
            return

        if self.phase is Phase.PREPOSITION:
            if not a_busy:
                self._queue_pick()
                self.phase = Phase.PICK
            return

        if self.phase is Phase.PICK:
            if not a_busy:
                self.world.log_event(
                    f"Arm A grasped piece {self.current.piece_id} "
                    f"({self._piece().shape.value}, {self._piece().mass:.2f} kg)"
                )
                self._queue_carry_to_handoff()
                self.phase = Phase.TO_HANDOFF
            return

        if self.phase is Phase.TO_HANDOFF:
            if not a_busy:
                self._queue_handoff()
                self.phase = Phase.HANDOFF
            return

        if self.phase is Phase.HANDOFF:
            if not a_busy and not b_busy:
                self.stats.handoffs += 1
                self.world.set_handoff_mode(False)
                self.world.log_event(
                    f"Handoff complete: piece {self.current.piece_id} now held by Arm B"
                )
                self._queue_place()
                self.phase = Phase.PLACE
            return

        if self.phase is Phase.PLACE:
            if self._place_pending and not b_busy:
                result = self.world.seat_on_slot(self._piece())
                self.stats.placements.append(result)
                self._place_pending = False
                self._queue_retract()
                self.phase = Phase.RETRACT
            return

        if self.phase is Phase.RETRACT:
            if not a_busy and not b_busy:
                self.phase = Phase.IDLE
                self.tick()

    def _start_next_job(self) -> None:
        self.job_index += 1
        if self.job_index >= len(self.jobs):
            self.phase = Phase.COMPLETE
            ok, total, rmse_p, rmse_y = self.world.board_accuracy()
            self.world.log_event(
                f"Board complete: {ok}/{total} correct  "
                f"RMSE pos={rmse_p*1000:.1f} mm  yaw={np.degrees(rmse_y):.1f} deg  "
                f"handoffs={self.stats.handoffs}  collisions={self.world.collision_events}"
            )
            return

        self.current = self.jobs[self.job_index]
        piece = self._piece()
        self.world.log_event(
            f"Job {self.job_index + 1}/{len(self.jobs)}: "
            f"Arm A picks {piece.shape.value} P{piece.piece_id} "
            f"({piece.mass:.2f} kg, {piece.width*1000:.0f}x{piece.height*1000:.0f} mm) "
            f"for slot {piece.target_slot}"
        )
        self._queue_preposition()
        self.phase = Phase.PREPOSITION

    def _piece(self):
        assert self.current is not None
        return self.world.piece_by_id(self.current.piece_id)

    def _handoff_pose(self, arm: ArmName) -> Pose:
        hx, hy = self.world.config.handoff
        yaw = 0.0 if arm == "A" else np.pi
        return Pose(hx, hy, yaw)

    def _queue_preposition(self) -> None:
        """A approaches the piece; B parks just east of the handoff zone."""
        world = self.world
        piece = self._piece()
        grasp_yaw = self._grasp_yaw_a(piece.yaw)
        pick_pose = Pose(piece.x, piece.y, grasp_yaw)
        approach = world.arm_a.model.approach_pose(pick_pose, self.STANDOFF)
        world.arm_a.move_to(approach, world.other_capsules("A"))

        wait_pose = Pose(self.world.config.handoff[0] + 0.13, self.world.config.handoff[1], np.pi)
        world.arm_b.move_to(wait_pose, world.other_capsules("B"))

    def _queue_pick(self) -> None:
        world = self.world
        piece = self._piece()
        grasp_yaw = self._grasp_yaw_a(piece.yaw)
        pick_pose = Pose(piece.x, piece.y, grasp_yaw)
        lift = Pose(piece.x, piece.y + 0.04, grasp_yaw)
        world.arm_a.move_to(pick_pose, world.other_capsules("A"))
        world.arm_a.enqueue(Grasp(piece_id=piece.piece_id))
        world.arm_a.move_to(lift, world.other_capsules("A"))
        world.arm_a.enqueue(Wait(0.08))

    def _queue_carry_to_handoff(self) -> None:
        world = self.world
        pose = self._handoff_pose("A")
        approach = world.arm_a.model.approach_pose(pose, 0.04)
        world.arm_a.move_to(approach, world.other_capsules("A"))
        world.arm_a.move_to(pose, world.other_capsules("A"))

    def _queue_handoff(self) -> None:
        world = self.world
        piece = self._piece()
        world.set_handoff_mode(True)
        b_pose = self._handoff_pose("B")
        b_approach = world.arm_b.model.approach_pose(b_pose, self.STANDOFF)
        world.arm_b.move_to(b_approach, world.other_capsules("B", skip_gripper=True), skip_gripper=True)
        world.arm_b.move_to(b_pose, world.other_capsules("B", skip_gripper=True), skip_gripper=True)
        world.arm_b.enqueue(Grasp(piece_id=piece.piece_id, dwell=0.32))
        world.arm_a.enqueue(Wait(0.36))
        world.arm_a.enqueue(Release(dwell=0.20))

    def _queue_place(self) -> None:
        world = self.world
        piece = self._piece()
        slot = world.board.slots[piece.target_slot]
        # Keep the grasp offset so seating matches the slot's required heading.
        place_yaw = wrap_angle(slot.required_yaw + piece.grasp_offset)
        above = Pose(slot.x, slot.y + 0.045, place_yaw)
        down = Pose(slot.x, slot.y, place_yaw)
        world.arm_b.move_to(above, world.other_capsules("B"))
        world.arm_b.move_to(down, world.other_capsules("B"))
        world.arm_b.enqueue(Wait(0.10))
        world.arm_b.enqueue(Release())
        self._place_pending = True

        park_a = world.arm_a.home_pose
        world.arm_a.move_to(park_a, world.other_capsules("A"))

    def _queue_retract(self) -> None:
        world = self.world
        above = Pose(
            world.board.slots[self.current.slot_index].x,
            world.board.slots[self.current.slot_index].y + 0.05,
            world.arm_b.tcp().yaw,
        )
        world.arm_b.move_to(above, world.other_capsules("B"))
        world.arm_b.move_to(world.arm_b.home_pose, world.other_capsules("B"))

    @staticmethod
    def _grasp_yaw_a(piece_yaw: float) -> float:
        """Align Arm A's gripper with the piece while keeping the wrist reachable."""
        # Snap to the nearest axis-aligned heading so IK stays well-conditioned.
        candidates = [0.0, np.pi / 2, np.pi, -np.pi / 2]
        return min(candidates, key=lambda y: abs(wrap_angle(y - piece_yaw)))
