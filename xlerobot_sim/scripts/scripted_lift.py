#!/usr/bin/env python3
"""Scripted two-handed hold-and-place in the MuJoCo twin

Physics check for model (can both grippers hold, lift and set down tray?)
    and starting point for scripted demonstrations

Runs headless and prints tray height per phase, or live in viewer:
    python scripts/scripted_lift.py
    python scripts/scripted_lift.py --view
    python scripts/scripted_lift.py --write-ready   # re-solve scene's `ready` keyframe (after model changes)
"""

import argparse
import math
import re
import time
from pathlib import Path

import mujoco
import numpy as np

SCENE = Path(__file__).resolve().parents[1] / "mjcf" / "scene.xml"

ARM_JOINTS = ("Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll")
# URDF chain -> (fixed-jaw body, side): chain _L is on the robot's left (+y), _R on its right (-y)
CHAINS = {"L": ("Fixed_Jaw", 1.0), "R": ("Fixed_Jaw_2", -1.0)}
FIXED_TIP = np.array([0.0095, -0.1067, -0.0048])  # fixed fingertip in the Fixed_Jaw frame:
                                                  #   midpoint of soft_fin_finger tip edge (URDF fin_fixed origin)
FINGER_DIR = np.array([0.0, 0.0, -1.0])       # IK default: fingers straight down
OPEN_DIR = np.array([1.0, 0.0, 0.0])          # IK default: moving finger opens toward +x
JAW_OPEN, JAW_CLOSED = 1.3, -0.37             # rad -0.37 is joint limit (fully closed),
                                              # open: the moving fin clears the tray's 5 mm lip on the way down

# Tray grasp: each gripper pinches middle of one end wall, 
#   fixed fin inside tray TIP_WALL_GAP from the wall's inner face, 
#   moving fin opening outward (along tray) so it closes under the lip.
# Fingers tilt FINGER_TILT_DEG forward (away from robot) in the end wall's plane, so the pinch is unchanged:
#   with vertical fingers arms reach only 4.5-7.5 cm of fingertip height at the pad's distance (x 0.20-0.22 m),
#   30 deg reaches 15 cm+ from x 0.16 to 0.25 m.
TIP_WALL_GAP = 0.003
CLEAR_GAP = 0.015         # after releasing, fixed fins step this far inside the walls before retracting: otherwise
                          #   they still press outward on both end walls and lift the tray by friction
TIP_ABOVE_TABLE = 0.025   # fingertips ~2.4 cm above the tray floor, pinching the top 2.5 cm of the 5 cm wall
FINGER_TILT_DEG = 30.0
LIFT = 0.08


class TwinArms:
    """Position servos for both arms plus a small damped least-squares IK on the fixed fingertip."""

    def __init__(self, model: mujoco.MjModel):
        self.m = model
        self.ik = mujoco.MjData(model)
        self.joints = {c: np.array([model.joint(f"{j}_{c}").id for j in ARM_JOINTS]) for c in CHAINS}
        self.qadr = {c: model.jnt_qposadr[self.joints[c]] for c in CHAINS}
        self.acts = {c: [model.actuator(f"{j}_{c}").id for j in ARM_JOINTS + ("Jaw",)] for c in CHAINS}
        self.bodies = {c: model.body(body).id for c, (body, _) in CHAINS.items()}

    def fixed_tip(self, data: mujoco.MjData, chain: str) -> np.ndarray:
        b = self.bodies[chain]
        return data.xpos[b] + data.xmat[b].reshape(3, 3) @ FIXED_TIP

    def solve(self, chain: str, target: np.ndarray, q: np.ndarray, iters: int = 200,
              open_dir: np.ndarray = OPEN_DIR, finger_dir: np.ndarray = FINGER_DIR) -> tuple[np.ndarray, float]:
        """Joint angles that put fixed fingertip at target, fingers along finger_dir, jaw opening toward open_dir"""
        lo, hi = self.m.jnt_range[self.joints[chain]].T
        b = self.bodies[chain]

        def residual(q):
            self.ik.qpos[self.qadr[chain]] = q
            mujoco.mj_kinematics(self.m, self.ik)
            rot = self.ik.xmat[b].reshape(3, 3)
            finger, hinge = -rot[:, 1], rot[:, 2]
            return np.concatenate([10 * (self.fixed_tip(self.ik, chain) - target),
                                   0.5 * (finger - finger_dir), 0.5 * (-np.cross(hinge, finger) - open_dir)])

        for _ in range(iters):
            r = residual(q)
            jac = np.stack([(residual(q + 1e-5 * e) - r) / 1e-5 for e in np.eye(len(q))], axis=1)
            step = np.linalg.solve(jac.T @ jac + 1e-2 * np.eye(len(q)), jac.T @ r)
            q = np.clip(q - step * min(1.0, 0.1 / np.abs(step).max()), lo, hi)  # small steps: stays on one branch
        return q, float(np.linalg.norm(residual(q)[:3]) / 10)


def table_top(m: mujoco.MjModel, d: mujoco.MjData) -> float:
    table = m.geom("table_top")
    return float(d.geom_xpos[table.id][2] + table.size[2])


def tray_grasp(m: mujoco.MjModel, center: np.ndarray, yaw: float, z: float,
               gap: float = TIP_WALL_GAP) -> dict[str, tuple]:
    """Per chain: (fixed-fingertip target gap inside the end wall, open_dir, finger_dir) for tray at center (xy), yaw"""
    end = m.geom("tray_end_L").id
    inner = float(m.geom_pos[end][1] - m.geom_size[end][1])  # end wall's inner face, from tray center
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    tilt = math.radians(FINGER_TILT_DEG)
    finger = rot @ np.array([math.sin(tilt), 0.0, -math.cos(tilt)])
    out = {}
    for chain, (_, side) in CHAINS.items():
        xy = np.asarray(center[:2]) + (rot @ np.array([0.0, side * (inner - gap), 0.0]))[:2]
        out[chain] = (np.array([xy[0], xy[1], z]), rot @ np.array([0.0, side, 0.0]), finger)
    return out


def tray_center(m: mujoco.MjModel, d: mujoco.MjData) -> tuple[np.ndarray, float]:
    """Tray centre (xy) and yaw."""
    b = m.body("tray").id
    rot = d.xmat[b].reshape(3, 3)
    return d.xpos[b][:2].copy(), math.atan2(rot[1, 0], rot[0, 0])


def write_ready_keyframe(seed: int = 0) -> None:
    """Solve the `ready` pose (jaws open, fingertips LIFT above the grasp) and write it into scene.xml by name."""
    spec = mujoco.MjSpec.from_file(str(SCENE))
    for key in list(spec.keys):  # old keyframe no longer fits after the model's joints change
        spec.delete(key)
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    arms = TwinArms(m)
    arms.ik.qpos[:] = d.qpos
    center, yaw = tray_center(m, d)
    grasp = tray_grasp(m, center, yaw, table_top(m, d) + TIP_ABOVE_TABLE + LIFT)
    rng = np.random.default_rng(seed)
    qpos, ctrl = m.qpos0.copy(), np.zeros(m.nu)
    for c in CHAINS:
        lo, hi = m.jnt_range[arms.joints[c]].T
        target, open_dir, finger_dir = grasp[c]
        sols = [arms.solve(c, target, rng.uniform(lo, hi), open_dir=open_dir, finger_dir=finger_dir) for _ in range(30)]
        good = [s for s in sols if s[1] < 0.002]
        if not good:
            raise RuntimeError(f"no IK solution for chain {c}; move the tray closer")
        q = min(good, key=lambda s: abs(s[0][0]) + abs(s[0][4]))[0]  # pan and roll nearest the middle
        qpos[arms.qadr[c]] = np.round(q, 3)
        qpos[m.jnt_qposadr[m.joint(f"Jaw_{c}").id]] = JAW_OPEN
        ctrl[arms.acts[c]] = np.append(np.round(q, 3), JAW_OPEN)
    fmt = lambda v: " ".join(f"{x:.4g}" for x in v)
    text = SCENE.read_text()
    text, n1 = re.subn(r'qpos="[^"]*"', f'qpos="{fmt(qpos)}"', text, count=1)
    text, n2 = re.subn(r'ctrl="[^"]*"', f'ctrl="{fmt(ctrl)}"', text, count=1)
    assert n1 == n2 == 1, "keyframe not found in scene.xml"
    SCENE.write_text(text)
    print("ready:", {c: fmt(ctrl[arms.acts[c]]) for c in CHAINS})


def run(view: bool = False, verbose: bool = True) -> dict[str, float]:
    """Run script; returns tray height (m) at the end of each phase"""
    m = mujoco.MjModel.from_xml_path(str(SCENE))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("ready").id)
    mujoco.mj_forward(m, d)
    arms = TwinArms(m)
    arms.ik.qpos[:] = d.qpos
    q = {c: d.ctrl[arms.acts[c][:5]].copy() for c in CHAINS}

    tray = m.body("tray").id
    tray_z0 = float(d.xpos[tray][2])
    center, yaw = tray_center(m, d)
    low = table_top(m, d) + TIP_ABOVE_TABLE
    high = low + LIFT

    viewer = mujoco.viewer.launch_passive(m, d) if view else None

    def move(z: float, jaw: float, secs: float, gap: float) -> float:
        targets = {}
        grasp = tray_grasp(m, center, yaw, z, gap)
        for c in CHAINS:
            target, open_dir, finger_dir = grasp[c]
            targets[c], err = arms.solve(c, target, q[c], open_dir=open_dir, finger_dir=finger_dir)
            if err > 0.02:
                raise RuntimeError(f"IK for chain {c} misses its target by {err * 1000:.0f} mm")
        start = {c: d.ctrl[arms.acts[c]].copy() for c in CHAINS}
        steps = int(secs / m.opt.timestep)
        for k in range(steps):
            a = min(1.0, (k + 1) / (0.7 * steps))  # ramp over 70% of the phase, then settle
            for c in CHAINS:
                d.ctrl[arms.acts[c]] = start[c] + a * (np.append(targets[c], jaw) - start[c])
            mujoco.mj_step(m, d)
            if viewer is not None:
                if not viewer.is_running():
                    raise SystemExit
                viewer.sync()
                time.sleep(m.opt.timestep)
        q.update(targets)
        return float(d.xpos[tray][2])

    phases = {"start": tray_z0}
    g, c = TIP_WALL_GAP, CLEAR_GAP
    for name, z, jaw, secs, gap in (("above", high, JAW_OPEN, 1.0, g), ("lower", low, JAW_OPEN, 1.5, g),
                                    ("close", low, JAW_CLOSED, 1.0, g), ("lift", high, JAW_CLOSED, 2.0, g),
                                    ("hold", high, JAW_CLOSED, 2.0, g), ("set_down", low, JAW_CLOSED, 2.0, g),
                                    ("release", low, JAW_OPEN, 1.0, g), ("clear", low, JAW_OPEN, 0.6, c),
                                    ("retract", high, JAW_OPEN, 1.0, c)):
        phases[name] = move(z, jaw, secs, gap)
        if verbose:
            jaws = [d.qpos[m.jnt_qposadr[m.joint(f"Jaw_{c}").id]] for c in CHAINS]
            print(f"{name:9s} tray z {phases[name]:.3f} m ({(phases[name] - phases['start']) * 100:+.1f} cm)"
                  f"   jaws {jaws[0]:+.2f} {jaws[1]:+.2f} rad")
    if viewer is not None:
        viewer.close()
    return phases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--view", action="store_true", help="show the run in the MuJoCo viewer")
    parser.add_argument("--write-ready", action="store_true", help="re-solve and write the `ready` keyframe")
    args = parser.parse_args()
    if args.write_ready:
        write_ready_keyframe()
        raise SystemExit
    if args.view:
        import mujoco.viewer  # noqa: F401  (imported here: needs a display)
    run(view=args.view)
