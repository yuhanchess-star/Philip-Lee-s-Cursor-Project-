# Asymmetric Dual-Arm Piece Sorting & Board Setup Simulator

Python framework for a collaborative dual-arm task: **Arm A** (high-precision picker) and **Arm B** (heavy-lifter / placer) sort mixed pieces from a randomized input bin, hand them off in a shared zone, and seat them on a target board with required orientations.

The kickoff uses a lightweight planar kinematic simulator (NumPy + Matplotlib) so it runs without a GPU or a full physics engine. Joint limits, capsule collision checks, potential-field via-points, mass/bounding-box properties, and board verification are all in place so you can later swap the backend for PyBullet or MuJoCo.

## Layout

| File | Role |
|------|------|
| `simulation.py` | Workspace, bin, board, piece models, and the two robotic agents |
| `kinematics.py` | Inverse kinematics, cosine trajectories, capsule collision, potential-field avoidance |
| `controller.py` | Task allocation and the pick → handoff → place protocol |
| `main.py` | Simulation loop, accuracy log, live visualization |

## Setup

Python 3.10+ recommended.

```bash
python -m venv .venv
```

Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

macOS / Linux:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

Live window (Arm A teal, Arm B amber):

```bash
python main.py
```

Headless run with a text report (good for CI or a quick sanity check):

```bash
python main.py --headless
```

Useful flags:

```bash
python main.py --pieces 9 --seed 21 --speed 2.0
python main.py --headless --pieces 6 --seed 7
```

| Flag | Default | Meaning |
|------|---------|---------|
| `--pieces` | 6 | How many mixed pieces to spawn (1–9) |
| `--seed` | 7 | Reproducible bin / slot layout |
| `--speed` | 1.0 | Playback speed of the window |
| `--headless` | off | Skip Matplotlib and print the report |
| `--dt` | 0.025 | Integrator step (seconds) |
| `--max-time` | 180 | Simulated-time timeout |

Close the window to exit after the board is complete. `Ctrl+C` also stops a run.

## What you should see

1. Mixed pieces spawn in the **input bin** (left). Each has a distinct shape, size, mass, and off-center COM.
2. **Arm A** picks a piece; **Arm B** parks beside the **handoff** circle at the same time.
3. A carries the piece to the handoff zone. B re-grips; A releases (synchronized handoff).
4. B rotates the piece to the slot’s required heading and seats it on the **target board**.
5. The footer tracks placement count, position/yaw RMSE, handoffs, and collisions.

A cannot reach the board and B cannot reach the bin, so every piece must go through the handoff. That is the point of the asymmetric workspace.

## Next extensions

- Replace the planar backend with PyBullet bodies while keeping `controller.py` unchanged
- Overlap the next pick with the current place (deeper pipeline parallelism)
- Add force-limited seating and slip on high-COM L-pieces
