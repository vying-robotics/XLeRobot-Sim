#!/usr/bin/env python3
"""Scripted two-handed hold-and-place in the MuJoCo twin.

Physics check for the model (can both grippers hold, lift and set down the box?)
    and a starting point for scripted demonstrations.

Runs headless and prints the box height per phase, or live in the viewer:
    python scripts/scripted_lift.py
    python scripts/scripted_lift.py --view
    python scripts/scripted_lift.py --write-ready   # re-solve scene's `ready` keyframe (after model changes)
"""

import argparse
import re
import time
from pathlib import Path

import mujoco
import numpy as np

SCENE = Path(__file__).resolve().parents[1] / "mjcf" / "scene.xml"

ARM_JOINTS = ("Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll")
# URDF chain -> (fixed-jaw body, side): chain _L is on the robot's left (+y), _R on its right (-y)
CHAINS = {"L": ("Fixed_Jaw", 1.0), "R": ("Fixed_Jaw_2", -1.0)}
FIXED_TIP = np.array([0.0108, -0.1064, 0.0])  # fixed fingertip in the Fixed_Jaw frame (from the jaw mesh)
FINGER_DIR = np.array([0.0, 0.0, -1.0])       # fingers straight down
OPEN_DIR = np.array([1.0, 0.0, 0.0])          # the moving finger opens toward the box's far face (+x)
JAW_OPEN, JAW_CLOSED = 1.3, -0.37             # rad -0.37 is joint limit (fully closed),
                                              # Open wide enough for the fins to clear box width of 6 cm box

# Grasp geometry relative to box (m): fixed fingertip in front of the near face, inset from the end
TIP_FRONT_GAP = 0.012
TIP_END_INSET = 0.016
TIP_ABOVE_TABLE = 0.011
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
              open_dir: np.ndarray = OPEN_DIR) -> tuple[np.ndarray, float]:
        """Joint angles that put the fixed fingertip at target, fingers down, jaw opening toward open_dir."""
        lo, hi = self.m.jnt_range[self.joints[chain]].T
        b = self.bodies[chain]

        def residual(q):
            self.ik.qpos[self.qadr[chain]] = q
            mujoco.mj_kinematics(self.m, self.ik)
            rot = self.ik.xmat[b].reshape(3, 3)
            finger, hinge = -rot[:, 1], rot[:, 2]
            return np.concatenate([10 * (self.fixed_tip(self.ik, chain) - target),
                                   0.5 * (finger - FINGER_DIR), 0.5 * (-np.cross(hinge, finger) - open_dir)])

        for _ in range(iters):
            r = residual(q)
            jac = np.stack([(residual(q + 1e-5 * e) - r) / 1e-5 for e in np.eye(len(q))], axis=1)
            step = np.linalg.solve(jac.T @ jac + 1e-2 * np.eye(len(q)), jac.T @ r)
            q = np.clip(q - step * min(1.0, 0.1 / np.abs(step).max()), lo, hi)  # small steps: stays on one branch
        return q, float(np.linalg.norm(residual(q)[:3]) / 10)


def grasp_geometry(m: mujoco.MjModel, d: mujoco.MjData) -> tuple[float, float, float, float]:
    """Fixed-fingertip x, the box half-length, and the low / lifted fingertip heights."""
    box = m.geom("box")
    table = m.geom("table_top")
    top = d.geom_xpos[table.id][2] + table.size[2]
    x = d.geom_xpos[box.id][0] - box.size[0] - TIP_FRONT_GAP
    low = top + TIP_ABOVE_TABLE
    return x, float(box.size[1]), low, low + LIFT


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
    x, half_len, _, high = grasp_geometry(m, d)
    rng = np.random.default_rng(seed)
    qpos, ctrl = m.qpos0.copy(), np.zeros(m.nu)
    for c, (_, side) in CHAINS.items():
        lo, hi = m.jnt_range[arms.joints[c]].T
        target = np.array([x, side * (half_len - TIP_END_INSET), high])
        sols = [arms.solve(c, target, rng.uniform(lo, hi)) for _ in range(30)]
        good = [s for s in sols if s[1] < 0.002]
        if not good:
            raise RuntimeError(f"no IK solution for chain {c}; move the box closer")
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
    """Run the script; returns the box height (m) at the end of each phase."""
    m = mujoco.MjModel.from_xml_path(str(SCENE))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("ready").id)
    mujoco.mj_forward(m, d)
    arms = TwinArms(m)
    arms.ik.qpos[:] = d.qpos
    q = {c: d.ctrl[arms.acts[c][:5]].copy() for c in CHAINS}

    box = m.geom("box")
    box_z0 = float(d.geom_xpos[box.id][2])
    x, hy, low, high = grasp_geometry(m, d)

    viewer = mujoco.viewer.launch_passive(m, d) if view else None

    def move(z: float, jaw: float, secs: float) -> float:
        targets = {}
        for c, (_, side) in CHAINS.items():
            targets[c], err = arms.solve(c, np.array([x, side * (hy - TIP_END_INSET), z]), q[c])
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
        return float(d.geom_xpos[box.id][2])

    phases = {"start": box_z0}
    for name, z, jaw, secs in (("above", high, JAW_OPEN, 1.0), ("lower", low, JAW_OPEN, 1.5),
                               ("close", low, JAW_CLOSED, 1.0), ("lift", high, JAW_CLOSED, 2.0),
                               ("hold", high, JAW_CLOSED, 2.0), ("set_down", low, JAW_CLOSED, 2.0),
                               ("release", low, JAW_OPEN, 1.0), ("retract", high, JAW_OPEN, 1.0)):
        phases[name] = move(z, jaw, secs)
        if verbose:
            jaws = [d.qpos[m.jnt_qposadr[m.joint(f"Jaw_{c}").id]] for c in CHAINS]
            print(f"{name:9s} box z {phases[name]:.3f} m ({(phases[name] - phases['start']) * 100:+.1f} cm)"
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
