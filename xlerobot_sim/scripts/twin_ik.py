"""Inverse kinematics on twin's fixed fingertips, for scripted demonstrations."""

import mujoco
import numpy as np

ARM_JOINTS = ("Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll")
# URDF chain -> (fixed-jaw body, side): chain _L is on robot's left (+y), _R on its right (-y)
CHAINS = {"L": ("Fixed_Jaw", 1.0), "R": ("Fixed_Jaw_2", -1.0)}
FIXED_TIP = np.array([0.0095, -0.1067, -0.0048])  # fixed fingertip in Fixed_Jaw frame:
                                                  #   midpoint of soft_fin_finger tip edge (URDF fin_fixed origin)
FINGER_DIR = np.array([0.0, 0.0, -1.0])       # IK default: fingers straight down
OPEN_DIR = np.array([1.0, 0.0, 0.0])          # IK default: moving finger opens toward +x


class TwinArms:
    """Position servos for both arms plus a small damped least-squares IK on fixed fingertip."""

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
        """Joint angles that put fixed fingertip at target, fingers along finger_dir, jaw opening toward open_dir."""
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
