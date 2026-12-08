"""MuJoCo twin of real robot in LeRobot's units: shared by task environments, record_scripted.py and eval_policy.py.

Features match real robot's LeRobot recording (xlerobot_2wheels, use_degrees=true, no head):
    - 12 arm joints in degrees (gripper 0-100) plus x.vel (m/s) / theta.vel (deg/s)
    - head / left_wrist / right_wrist cameras at 640x480
Twin radians map to LeRobot units through config/twin_bridge.yaml, same mapping as the ROS bridge
"""

import math
from pathlib import Path

import mujoco
import numpy as np
import paths
import yaml

PKG = Path(__file__).resolve().parents[1]
BRIDGE_CONFIG = paths.package_dir("xlerobot_hardware") / "config" / "twin_bridge.yaml"

FPS = 30
CAMERAS = ("head", "left_wrist", "right_wrist")
WIDTH, HEIGHT = 640, 480
ROBOT_TYPE = "xlerobot_2wheels"

MOTORS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
URDF_JOINTS = ("Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw")
TWIN_JOINTS = [f"{u}_{c}" for c in ("L", "R") for u in URDF_JOINTS]       # arms_controller order
ARM_KEYS = [f"{side}_arm_{m}.pos" for side in ("left", "right") for m in MOTORS]
BASE_KEYS = ["x.vel", "theta.vel"]

# Real table's near edge at x = TABLE_EDGE_X (robot docked against it)
TABLE_EDGE_X = 0.03
# Episodes start from real robot's rest pose:
#   arms folded, fingertips ~5 cm above the table and 8.25 cm in from its edge (measured, notes/sim.md),
#   grippers nearly closed (0.75 cm)
# Mapped through twin_bridge.yaml like every action; shoulder lift reads ~3 deg past twin's joint limit -> clamped
REST_POSE = (-5.4, -104.4, 96.5, 72.6, -2.4, 2.7,
             -3.8, -102.6, 96.9, 72.9, -0.3, 2.0)
# Appearance randomization around scene's colors (matched to real head camera):
#   each surface's brightness x COLOR_GAIN plus a small per-channel tint,
#   overhead light tilted up to LIGHT_TILT_DEG in any direction, light / headlight intensities
# Drawn from a generator seeded by episode's layout, so a seed always gives the same scenes
RANDOMIZE_APPEARANCE = True
COLOR_GAIN, COLOR_TINT = (0.75, 1.3), 0.04
LIGHT_TILT_DEG, LIGHT_DIFFUSE = 20.0, (0.35, 0.9)  # > ~20 deg gives shadow-acne speckles on the far table
HEADLIGHT_DIFFUSE, HEADLIGHT_AMBIENT = (0.35, 0.8), (0.15, 0.45)


def hw_features() -> tuple[dict, dict]:
    """Feal robot's observation / action features (as XLerobot2Wheels reports them)."""
    obs = {k: float for k in ARM_KEYS + BASE_KEYS} | {c: (HEIGHT, WIDTH, 3) for c in CAMERAS}
    act = {k: float for k in ARM_KEYS + BASE_KEYS}
    return obs, act


def dataset_features() -> dict:
    from lerobot.utils.feature_utils import hw_to_dataset_features
    obs, act = hw_features()
    return {**hw_to_dataset_features(act, "action", True), **hw_to_dataset_features(obs, "observation", True)}


class LeRobotMapping:
    """Twin joint radians <-> LeRobot units (degrees, gripper 0-100), from config/twin_bridge.yaml."""

    def __init__(self, path: Path = BRIDGE_CONFIG):
        p = yaml.safe_load(path.read_text())["twin_bridge"]["ros__parameters"]
        self.signs = np.array(p["signs"], dtype=float)
        self.offsets = np.array(p["offsets"], dtype=float)
        self.closed, self.open = float(p["gripper_closed"]), float(p["gripper_open"])
        # Twin joint index for each LeRobot arm value (ARM_KEYS order)
        swap = bool(p.get("swap_sides", False))
        self.index = [(i + 6) % 12 if swap else i for i in range(12)]
        self.is_jaw = np.array([j.startswith("Jaw") for j in TWIN_JOINTS])

    def to_lerobot(self, twin: np.ndarray) -> np.ndarray:
        """12 twin joint values (TWIN_JOINTS order) -> 12 LeRobot values (ARM_KEYS order)."""
        twin = np.asarray(twin, dtype=float)[self.index]
        jaw = self.is_jaw[self.index]
        out = np.degrees((twin - self.offsets[self.index]) / self.signs[self.index])
        out[jaw] = (twin[jaw] - self.closed) / (self.open - self.closed) * 100.0
        return out

    def to_twin(self, lerobot: np.ndarray) -> np.ndarray:
        """12 LeRobot values (ARM_KEYS order) -> 12 twin joint values (TWIN_JOINTS order)."""
        twin = np.zeros(12)
        for k, i in enumerate(self.index):
            v = float(lerobot[k])
            twin[i] = (self.closed + np.clip(v, 0, 100) / 100.0 * (self.open - self.closed) if self.is_jaw[i]
                       else self.signs[i] * math.radians(v) + self.offsets[i])
        return twin


class TwinEnv:
    """Robot at the table in a task scene: physics stepping, LeRobot-unit I/O, cameras, appearance randomization.
    A task subclass adds reset(rng) -> layout dict, success() -> (ok, info) and its objects' appearance"""

    def __init__(self, scene: Path, render: bool = True):
        paths.ensure_meshes_link()
        self.m = mujoco.MjModel.from_xml_path(str(scene))
        self.d = mujoco.MjData(self.m)
        self.map = LeRobotMapping()
        self.renderer = mujoco.Renderer(self.m, HEIGHT, WIDTH) if render else None

        self.qadr = np.array([self.m.jnt_qposadr[self.m.joint(j).id] for j in TWIN_JOINTS])
        self.act = np.array([self.m.actuator(j).id for j in TWIN_JOINTS])
        lo, hi = self.m.jnt_range[[self.m.joint(j).id for j in TWIN_JOINTS]].T
        self.rest = np.clip(self.map.to_twin(np.array(REST_POSE)), lo, hi)  # twin joint targets, TWIN_JOINTS order

        mujoco.mj_forward(self.m, self.d)
        table = self.m.geom("table_top")
        self.table_top = float(self.d.geom_xpos[table.id][2] + table.size[2])

        # Scene appearance defaults, randomized around per episode
        self.table_mat = self.m.material("wood").id
        self.base_table = self.m.mat_rgba[self.table_mat].copy()
        self.base_light = (self.m.light_dir.copy(), self.m.light_diffuse.copy())
        self.base_headlight = (self.m.vis.headlight.diffuse.copy(), self.m.vis.headlight.ambient.copy())

    # --- episode helpers --------------------------------------------------------------------------------------------
    def reset_robot(self) -> None:
        """Fresh physics state witharms at the real rest pose."""
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[self.qadr] = self.rest
        self.d.ctrl[self.act] = self.rest

    def settle(self, seconds: float = 0.3) -> None:
        mujoco.mj_forward(self.m, self.d)
        for _ in range(int(seconds / self.m.opt.timestep)):
            mujoco.mj_step(self.m, self.d)

    @staticmethod
    def vary(rgba: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Return a color with randomized brightness and slight tint."""
        rgb = rgba[:3] * rng.uniform(*COLOR_GAIN) * (1.0 + rng.normal(0.0, COLOR_TINT, 3))
        return np.r_[np.clip(rgb, 0.0, 1.0), rgba[3]]

    def randomize_table_and_lights(self, rng: np.random.Generator) -> None:
        self.m.mat_rgba[self.table_mat] = self.vary(self.base_table, rng)
        for i in range(self.m.nlight):
            tilt, az = math.radians(rng.uniform(0.0, LIGHT_TILT_DEG)), rng.uniform(0.0, 2 * math.pi)
            self.m.light_dir[i] = [math.sin(tilt) * math.cos(az), math.sin(tilt) * math.sin(az), -math.cos(tilt)]
            self.m.light_diffuse[i] = rng.uniform(*LIGHT_DIFFUSE)

        self.m.vis.headlight.diffuse[:] = rng.uniform(*HEADLIGHT_DIFFUSE)
        self.m.vis.headlight.ambient[:] = rng.uniform(*HEADLIGHT_AMBIENT)

    def step_frame(self) -> None:
        """Advance physics by one frame (1/FPS s)."""
        end = self.d.time + 1.0 / FPS
        while self.d.time < end - 1e-9:
            mujoco.mj_step(self.m, self.d)

    # --- I/O in LeRobot units -----------------------------------------------------------------------------------------
    def set_twin_targets(self, q12: np.ndarray) -> None:
        self.d.ctrl[self.act] = q12

    def twin_targets(self) -> np.ndarray:
        return self.d.ctrl[self.act].copy()

    def set_action(self, action: np.ndarray) -> None:
        """Set arm targets from a LeRobot action vector (ARM_KEYS + BASE_KEYS order); base part is ignored (docked)."""
        self.set_twin_targets(self.map.to_twin(np.asarray(action)[:12]))

    def action(self) -> np.ndarray:
        """Return current arm targets as a LeRobot action vector (base velocities 0)."""
        return np.concatenate([self.map.to_lerobot(self.twin_targets()), [0.0, 0.0]])

    def state(self) -> np.ndarray:
        """Measured joints and base velocity as a LeRobot state vector (ARM_KEYS + BASE_KEYS order)."""
        rot = self.d.xmat[self.m.body("base_footprint").id].reshape(3, 3)
        x_vel = float((rot.T @ self.d.qvel[:3])[0])
        theta_vel = math.degrees(float(self.d.qvel[5]))
        return np.concatenate([self.map.to_lerobot(self.d.qpos[self.qadr]), [x_vel, theta_vel]])

    def images(self) -> dict[str, np.ndarray]:
        out = {}
        for cam in CAMERAS:
            self.renderer.update_scene(self.d, camera=cam)
            out[cam] = self.renderer.render().copy()
        return out

    def observation(self) -> dict:
        """Return raw observation keyed like real robot's get_observation output."""
        return dict(zip(ARM_KEYS + BASE_KEYS, self.state().tolist())) | self.images()
