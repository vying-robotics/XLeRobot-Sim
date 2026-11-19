"""Two-handed hold-and-place in the MuJoCo twin, in LeRobot's units

Shared by record_scripted.py (scripted demos -> LeRobot dataset) and eval_policy.py.
Features match real robot's LeRobot recording (xlerobot_2wheels, use_degrees=true, no head): 
    - 12 arm joints in degrees (gripper 0-100) plus x.vel (m/s) / theta.vel (deg/s)
    - head / left_wrist / right_wrist cameras at 640x480. 
    
Twin radians map to LeRobot units through config/twin_bridge.yaml, same mapping as the ROS bridge.
"""

import math
from pathlib import Path

import mujoco
import numpy as np
import yaml

PKG = Path(__file__).resolve().parents[1]
SCENE = PKG / "mjcf" / "scene.xml"
BRIDGE_CONFIG = PKG / "config" / "twin_bridge.yaml"

FPS = 30
CAMERAS = ("head", "left_wrist", "right_wrist")
WIDTH, HEIGHT = 640, 480
TASK = "Lift the box with both hands and place it on the green pad"
ROBOT_TYPE = "xlerobot_2wheels"

MOTORS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
URDF_JOINTS = ("Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw")
TWIN_JOINTS = [f"{u}_{c}" for c in ("L", "R") for u in URDF_JOINTS]       # arms_controller order
ARM_KEYS = [f"{side}_arm_{m}.pos" for side in ("left", "right") for m in MOTORS]
BASE_KEYS = ["x.vel", "theta.vel"]

# Episode randomization (m, rad): box center and yaw; target pad offset from the box
BOX_X, BOX_Y, BOX_YAW = (0.17, 0.21), (-0.03, 0.03), (-0.12, 0.12)
TARGET_DY, TARGET_DX, TARGET_Y_LIMIT = (0.05, 0.08), (-0.02, 0.02), 0.08
# Success: box on the pad (center within this distance), upright, resting on the table, both grippers open
SUCCESS_DIST, SUCCESS_TILT_DEG, SUCCESS_JAW_OPEN = 0.025, 10.0, 0.4


def hw_features() -> tuple[dict, dict]:
    """The real robot's observation / action features (as XLerobot2Wheels reports them)."""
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


class HoldPlaceEnv:
    def __init__(self, render: bool = True):
        self.m = mujoco.MjModel.from_xml_path(str(SCENE))
        self.d = mujoco.MjData(self.m)
        self.map = LeRobotMapping()
        self.renderer = mujoco.Renderer(self.m, HEIGHT, WIDTH) if render else None

        self.qadr = np.array([self.m.jnt_qposadr[self.m.joint(j).id] for j in TWIN_JOINTS])
        self.act = np.array([self.m.actuator(j).id for j in TWIN_JOINTS])

        self.box_qadr = self.m.jnt_qposadr[self.m.joint("box").id]
        self.box_geom = self.m.geom("box").id
        self.target_geom = self.m.geom("place_target").id
        self.ready = self.m.key("ready").id

        mujoco.mj_forward(self.m, self.d)
        table = self.m.geom("table_top")
        self.table_top = float(self.d.geom_xpos[table.id][2] + table.size[2])
        self.box_half = self.m.geom_size[self.box_geom].copy()
        self.target = np.zeros(2)

    # --- episode ---------------------------------------------------------------------------------------------------
    def reset(self, rng: np.random.Generator) -> dict:
        """Ready pose, random box pose and place target. Returns the layout (box xy/yaw, target xy)."""
        mujoco.mj_resetDataKeyframe(self.m, self.d, self.ready)
        x, y, yaw = rng.uniform(*BOX_X), rng.uniform(*BOX_Y), rng.uniform(*BOX_YAW)
        side = rng.choice([-1.0, 1.0])
        ty = float(np.clip(y + side * rng.uniform(*TARGET_DY), -TARGET_Y_LIMIT, TARGET_Y_LIMIT))
        tx = x + rng.uniform(*TARGET_DX)
        z = self.table_top + self.box_half[2]

        self.d.qpos[self.box_qadr:self.box_qadr + 7] = [x, y, z, math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        self.target = np.array([tx, ty])
        self.m.geom_pos[self.target_geom][:2] = self.target

        mujoco.mj_forward(self.m, self.d)
        for _ in range(int(0.3 / self.m.opt.timestep)):  # settle
            mujoco.mj_step(self.m, self.d)
        return {"box": (x, y, yaw), "target": (tx, ty)}

    def step_frame(self) -> None:
        """Advance the physics by one frame (1/FPS s)."""
        end = self.d.time + 1.0 / FPS
        while self.d.time < end - 1e-9:
            mujoco.mj_step(self.m, self.d)

    # --- I/O in LeRobot units ----------------------------------------------------------------------------------------
    def set_twin_targets(self, q12: np.ndarray) -> None:
        self.d.ctrl[self.act] = q12

    def twin_targets(self) -> np.ndarray:
        return self.d.ctrl[self.act].copy()

    def set_action(self, action: np.ndarray) -> None:
        """A LeRobot action vector (ARM_KEYS + BASE_KEYS order); base part is ignored (robot is docked)"""
        self.set_twin_targets(self.map.to_twin(np.asarray(action)[:12]))

    def action(self) -> np.ndarray:
        """Current arm targets as a LeRobot action vector (base velocities 0)."""
        return np.concatenate([self.map.to_lerobot(self.twin_targets()), [0.0, 0.0]])

    def state(self) -> np.ndarray:
        """Measured joints and base velocity as LeRobot state vector (ARM_KEYS + BASE_KEYS order)"""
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
        """Raw observation keyed like real robot's get_observation()"""
        return dict(zip(ARM_KEYS + BASE_KEYS, self.state().tolist())) | self.images()

    # --- task ----------------------------------------------------------------------------------------------------------
    def box_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return self.d.geom_xpos[self.box_geom].copy(), self.d.geom_xmat[self.box_geom].reshape(3, 3).copy()

    def success(self) -> tuple[bool, dict]:
        pos, rot = self.box_pose()
        dist = float(np.linalg.norm(pos[:2] - self.target))
        tilt = math.degrees(math.acos(min(1.0, float(rot[2, 2]))))
        resting = abs(pos[2] - (self.table_top + self.box_half[2])) < 0.01
        jaws = self.d.qpos[self.qadr][[5, 11]]

        released = bool(np.all(jaws > SUCCESS_JAW_OPEN))
        ok = dist < SUCCESS_DIST and tilt < SUCCESS_TILT_DEG and resting and released
        return ok, {"dist": dist, "tilt": tilt, "resting": resting, "released": released}
