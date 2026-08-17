"""Run the dual-arm sorting loop, log placement accuracy, and visualize."""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from controller import DualArmController
from simulation import Simulation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Asymmetric dual-arm piece sorting and board-setup simulator."
    )
    parser.add_argument("--seed", type=int, default=7, help="RNG seed for the input bin")
    parser.add_argument("--pieces", type=int, default=6, help="How many pieces to sort (1-9)")
    parser.add_argument("--dt", type=float, default=1 / 40, help="Integrator step in seconds")
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed (visual mode)")
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Skip the live window and print a text report only",
    )
    parser.add_argument(
        "--max-time",
        type=float,
        default=180.0,
        help="Safety timeout in simulated seconds",
    )
    return parser.parse_args()


def run_headless(world: Simulation, controller: DualArmController, dt: float, max_time: float) -> None:
    log_i = 0
    while not controller.done and world.time < max_time:
        controller.tick()
        world.step(dt)
        while log_i < len(world.log):
            print(world.log[log_i])
            log_i += 1
    if not controller.done:
        print(f"[warn] Timed out at t={world.time:.2f}s before the board was complete.")
    _print_report(world, controller)


def run_visual(
    world: Simulation,
    controller: DualArmController,
    dt: float,
    speed: float,
    max_time: float,
) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.facecolor": "#1c2230",
            "figure.facecolor": "#12151c",
            "text.color": "#e8edf7",
            "axes.labelcolor": "#e8edf7",
            "xtick.color": "#9aa4b8",
            "ytick.color": "#9aa4b8",
        }
    )

    fig, ax = plt.subplots(figsize=(11.5, 7.6))
    try:
        fig.canvas.manager.set_window_title("Dual-Arm Piece Sorting Simulator")
    except Exception:
        pass
    log_i = 0
    last_draw = -1.0

    def draw() -> None:
        ax.clear()
        cfg = world.config
        ax.set_xlim(-0.04, cfg.width + 0.04)
        ax.set_ylim(-0.08, cfg.height + 0.10)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

        table = FancyBboxPatch(
            (0.0, 0.0),
            cfg.width,
            cfg.height,
            boxstyle="round,pad=0.01,rounding_size=0.02",
            facecolor="#252c3b",
            edgecolor="#3d4860",
            linewidth=1.4,
            zorder=0,
        )
        ax.add_patch(table)

        bx, by, bw, bh = cfg.bin_rect
        ax.add_patch(
            Rectangle(
                (bx, by),
                bw,
                bh,
                facecolor="#2a1f1a",
                edgecolor="#c4784a",
                linewidth=1.2,
                linestyle="--",
                zorder=1,
            )
        )
        ax.text(bx + 0.01, by + bh + 0.012, "INPUT BIN", color="#c4784a", fontsize=8, fontweight="bold")

        hx, hy = cfg.handoff
        ax.add_patch(
            Circle(
                (hx, hy),
                0.07,
                facecolor="#1f2a28",
                edgecolor="#5ee0c5",
                linewidth=1.1,
                linestyle="--",
                zorder=1,
            )
        )
        ax.text(hx, hy + 0.082, "HANDOFF", color="#5ee0c5", fontsize=8, fontweight="bold", ha="center")

        x0, y0, x1, y1 = world.board.bounds()
        ax.add_patch(
            Rectangle(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                facecolor="#1b2433",
                edgecolor="#7aa2ff",
                linewidth=1.2,
                zorder=1,
            )
        )
        ax.text(x0 + 0.01, y1 + 0.012, "TARGET BOARD", color="#7aa2ff", fontsize=8, fontweight="bold")

        for slot in world.board.slots:
            occupied = slot.occupant is not None
            ax.add_patch(
                Rectangle(
                    (slot.x - 0.032, slot.y - 0.032),
                    0.064,
                    0.064,
                    facecolor="#31405c" if occupied else "#223049",
                    edgecolor="#8fb0ff" if occupied else "#4a5c7a",
                    linewidth=0.9,
                    zorder=2,
                )
            )
            ax.plot(
                [slot.x, slot.x + 0.022 * np.cos(slot.required_yaw)],
                [slot.y, slot.y + 0.022 * np.sin(slot.required_yaw)],
                color="#d7e3ff",
                lw=1.0,
                zorder=3,
            )
            ax.text(
                slot.x,
                slot.y - 0.042,
                f"{slot.row},{slot.col}",
                color="#8b97ad",
                fontsize=6,
                ha="center",
                va="top",
                zorder=3,
            )

        for piece in world.pieces:
            poly = Polygon(
                piece.polygon,
                closed=True,
                facecolor=piece.color,
                edgecolor="#0d1117",
                linewidth=0.8,
                alpha=0.95,
                zorder=5,
            )
            ax.add_patch(poly)
            ax.plot(
                [piece.x, piece.x + 0.018 * np.cos(piece.yaw)],
                [piece.y, piece.y + 0.018 * np.sin(piece.yaw)],
                color="#111318",
                lw=1.2,
                zorder=6,
            )
            ax.text(
                piece.x,
                piece.y,
                str(piece.piece_id),
                color="#111318",
                fontsize=7,
                ha="center",
                va="center",
                fontweight="bold",
                zorder=7,
            )

        _draw_arm(ax, world.arm_a, "#3dccc7", "A  precision picker")
        _draw_arm(ax, world.arm_b, "#f0a202", "B  heavy lifter")

        ok, total, rmse_p, rmse_y = world.board_accuracy()
        job = controller.current
        job_txt = f"P{job.piece_id} → slot {job.slot_index}" if job and not controller.done else "—"
        hud = (
            f"t = {world.time:6.2f}s     phase: {controller.label:<22}     job: {job_txt}\n"
            f"placed {ok}/{total}     pos RMSE {rmse_p*1000:5.1f} mm     "
            f"yaw RMSE {np.degrees(rmse_y):4.1f}°     "
            f"handoffs {controller.stats.handoffs}     collisions {world.collision_events}"
        )
        ax.text(
            0.0,
            cfg.height + 0.072,
            "Asymmetric Dual-Arm Piece Sorting",
            fontsize=13,
            fontweight="bold",
            color="#f2f5ff",
        )
        ax.text(0.0, -0.055, hud, fontsize=8.5, color="#c5cedf", family="DejaVu Sans Mono")
        fig.canvas.draw_idle()
        plt.pause(0.001)

    try:
        while plt.fignum_exists(fig.number) and not controller.done and world.time < max_time:
            controller.tick()
            world.step(dt)
            while log_i < len(world.log):
                print(world.log[log_i])
                log_i += 1
            if world.time - last_draw >= dt * 0.99:
                draw()
                last_draw = world.time
            if speed > 0:
                time.sleep(max(0.0, dt / speed))
    except KeyboardInterrupt:
        print("\nStopped by user.")

    while log_i < len(world.log):
        print(world.log[log_i])
        log_i += 1
    _print_report(world, controller)
    if plt.fignum_exists(fig.number):
        draw()
        ax.text(
            world.config.width * 0.5,
            world.config.height * 0.5,
            "DONE  —  close the window to exit",
            color="#f2f5ff",
            fontsize=11,
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#12151c", edgecolor="#5ee0c5"),
            zorder=20,
        )
        plt.show()


def _draw_arm(ax, arm, color: str, label: str) -> None:
    pts = arm.model.joint_positions(arm.q)
    ax.plot(pts[:, 0], pts[:, 1], color=color, lw=7.5, solid_capstyle="round", zorder=8, alpha=0.95)
    ax.plot(pts[:, 0], pts[:, 1], color="#111318", lw=2.2, zorder=9)
    ax.scatter(pts[:-1, 0], pts[:-1, 1], s=36, color=color, edgecolors="#111318", zorder=10)
    tcp = pts[-1]
    yaw = arm.tcp().yaw
    fx, fy = np.cos(yaw), np.sin(yaw)
    px, py = -fy, fx
    finger = 0.018
    jaw = 0.011
    for sign in (-1.0, 1.0):
        a = tcp + jaw * sign * np.array([px, py])
        b = a + finger * np.array([fx, fy])
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=2.4, zorder=11)
    ax.plot(arm.geom.base[0], arm.geom.base[1], "s", color=color, markersize=9, zorder=11)
    ax.text(arm.geom.base[0], arm.geom.base[1] - 0.045, label, color=color, fontsize=8, ha="center")


def _print_report(world: Simulation, controller: DualArmController) -> None:
    ok, total, rmse_p, rmse_y = world.board_accuracy()
    print()
    print("=" * 64)
    print("BOARD SETUP REPORT")
    print("=" * 64)
    print(f"  Correct placements : {ok}/{total}")
    print(f"  Position RMSE      : {rmse_p*1000:.2f} mm")
    print(f"  Orientation RMSE   : {np.degrees(rmse_y):.2f} deg")
    print(f"  Handoffs           : {controller.stats.handoffs}")
    print(f"  Collision events   : {world.collision_events}")
    print(f"  Simulated time     : {world.time:.2f} s")
    print("=" * 64)
    for result in controller.stats.placements:
        flag = "PASS" if result.success else "FAIL"
        print(
            f"  [{flag}] piece {result.piece_id:>2}  slot {result.slot:>2}  "
            f"Δxy={result.position_error*1000:5.1f} mm  "
            f"Δyaw={np.degrees(result.yaw_error):5.1f} deg"
        )


def main() -> int:
    args = parse_args()
    world = Simulation(n_pieces=args.pieces, seed=args.seed)
    controller = DualArmController(world)
    print("Dual-arm sorting simulator")
    print(f"  seed={args.seed}  pieces={len(world.pieces)}  dt={args.dt:.4f}s")
    print(f"  Arm A reach={world.arm_a.geom.max_reach:.2f} m (bin side)")
    print(f"  Arm B reach={world.arm_b.geom.max_reach:.2f} m (board side)")
    print()
    if args.headless:
        run_headless(world, controller, args.dt, args.max_time)
    else:
        run_visual(world, controller, args.dt, args.speed, args.max_time)
    return 0 if controller.done else 1


if __name__ == "__main__":
    sys.exit(main())
