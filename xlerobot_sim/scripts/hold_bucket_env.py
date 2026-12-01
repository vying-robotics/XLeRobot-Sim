"""Bucket into tray (sim v8): both grippers grip the bucket wall from either side, lift, carry it into the blue tray

Same interface as hold_place_env.HoldPlaceEnv (reset / step_frame / set_action / observation / success), so
record_scripted.py and eval_policy.py run either task (--task bucket). Scene: mjcf/scene_bucket.xml (build_bucket_scene.py)

Grasp, carry and place numbers come from the first 10 real demos (local/xlerobot_bucket_tray), via the twin's
kinematics on the recorded joint angles: fingers vertical, fixed fingertips ~5 cm above the table and 5.2 cm either
side of the bucket axis (fixed fin outside the wall, moving fin inside), carried with the tips ~10.5 cm up (real 13-16 cm: more than needed, and beyond the twin's reach with vertical fingers), released with
the bucket centre ~23 cm from the table edge, ~1 cm above the tray floor
"""

import math

import mujoco
import numpy as np

import hold_place_env as base
from hold_place_env import CAMERAS, FPS, HEIGHT, REST_POSE, TABLE_EDGE_X, TWIN_JOINTS, WIDTH, LeRobotMapping
from build_mjcf import forward_camera_quat
from scripted_lift import TwinArms

SCENE = base.PKG / "mjcf" / "scene_bucket.xml"
# Real demos read this too (training/record_real.sh): sim and real carry the same instruction
TASK = "Lift bucket with both hands and place it in the blue tray"

# Layout (m, rad): bucket centre 9 cm from the table edge on the centreline, placed by hand to +-2 cm, any rotation;
#   tray (fixed in the scene) placed by hand to +-1 cm
BUCKET_X, BUCKET_JITTER = TABLE_EDGE_X + 0.09, 0.02
TRAY_JITTER, TRAY_YAW = 0.01, 0.03
TRAY_Y = -0.018   # tray centre 1.8 cm to the robot's right (head-camera fit, 2026-12-01; bucket lines up on the centreline)
# Head camera: set_head.py --tilt 55 lands ~2.5 deg further down than the model's 55 (fit to the median of 28 real first
#   frames: bucket and tray image positions); v8 only, the shared robot model (build_mjcf.HEAD_TILT) stays at 55 for v1-v7
HEAD_TILT = 57.5
# Bucket and tray geometry (build_bucket_scene.py)
BUCKET_H, BUCKET_R_TOP, BUCKET_R_BOTTOM = 0.097, 0.040, 0.0335
TRAY_OPEN_HX, TRAY_OPEN_HY, TRAY_FLOOR = 0.1295, 0.0955, 0.002

# Scripted grasp (real demos)
TIP_R = 0.052                # fixed fingertips this far either side of the bucket axis
GRASP_H, CARRY_H = 0.05, 0.095  # fixed fingertip height above the table: on the wall / carrying (bucket bottom ~4.5 cm up,
                                #   over the 3 cm tray rim; the twin's arms reach ~9.5-11 cm out at the tray, real demos lifted to 13-16)
PLACE_DROP = 0.010           # released this far above resting on the tray floor
CLEAR_Z = 0.098              # fingertip height after releasing: moving fin (1 cm higher) out over the bucket rim (~10.1 cm)
PLACE_X = TABLE_EDGE_X + 0.23  # bucket centre at release (real 22.4-25.0 cm from the edge)
PLACE_JITTER_X, PLACE_JITTER_Y = (-0.01, 0.015), (-0.01, 0.02)
JAW_APPROACH, JAW_CLOSED = 0.0, -0.37   # 3.6 cm fingertip gap: moving fin enters ~1.6 cm from the axis / clamp
FINGER_DIR = np.array([0.0, 0.0, -1.0])                 # vertical at the bucket (real demos 0-17 deg)
TRAY_TILT = math.radians(15.0)                           # over the tray: tips 15 deg away from the robot (real ~15 deg at release):
FINGER_DIR_TRAY = np.array([math.sin(TRAY_TILT), 0.0, -math.cos(TRAY_TILT)])  #   vertical fingers fall 1-2 cm short of the place
PHASES = (("above", 2.2), ("lower", 1.4), ("close", 0.8), ("lift", 1.4), ("carry", 2.0), ("place", 1.4),
          ("release", 0.8), ("clear", 1.0), ("rest", 2.0))
DURATION_JITTER = 0.15
OVER_TRAY = ("carry", "place", "release", "clear")

# Success: bucket upright, its bottom inside the tray opening and resting on the floor, no gripper touching it
SUCCESS_TILT_DEG = 12.0


class HoldBucketEnv(base.HoldPlaceEnv):
    def __init__(self, render: bool = True):
        self.m = mujoco.MjModel.from_xml_path(str(SCENE))
        self.d = mujoco.MjData(self.m)
        self.map = LeRobotMapping()
        self.renderer = mujoco.Renderer(self.m, HEIGHT, WIDTH) if render else None
        self.qadr = np.array([self.m.jnt_qposadr[self.m.joint(j).id] for j in TWIN_JOINTS])
        self.act = np.array([self.m.actuator(j).id for j in TWIN_JOINTS])
        lo, hi = self.m.jnt_range[[self.m.joint(j).id for j in TWIN_JOINTS]].T
        self.rest = np.clip(self.map.to_twin(np.array(REST_POSE)), lo, hi)

        self.bucket_qadr = self.m.jnt_qposadr[self.m.joint("bucket").id]
        self.bucket_body = self.m.body("bucket").id
        self.tray_body = self.m.body("target_tray").id
        self.tray_home = self.m.body_pos[self.tray_body].copy()
        self.tray_home[1] = TRAY_Y
        self.m.cam_quat[self.m.camera("head").id] = forward_camera_quat(HEAD_TILT)
        self.bucket_geoms = [g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] == self.bucket_body]
        self.tray_geoms = [g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] == self.tray_body]
        robot_root = self.m.body("base_footprint").id
        self.robot_bodies = {b for b in range(self.m.nbody) if self.m.body_rootid[b] == self.m.body_rootid[robot_root]}

        mujoco.mj_forward(self.m, self.d)
        table = self.m.geom("table_top")
        self.table_top = float(self.d.geom_xpos[table.id][2] + table.size[2])

        self.table_mat = self.m.material("wood").id
        self.base_rgba = {g: self.m.geom_rgba[g].copy() for g in self.bucket_geoms + self.tray_geoms}
        self.base_table = self.m.mat_rgba[self.table_mat].copy()
        self.base_light = (self.m.light_dir.copy(), self.m.light_diffuse.copy())
        self.base_headlight = (self.m.vis.headlight.diffuse.copy(), self.m.vis.headlight.ambient.copy())

    def reset(self, rng: np.random.Generator) -> dict:
        """Real rest pose, bucket and tray placed at random within the hand-placement ranges. Returns the layout."""
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[self.qadr] = self.rest
        self.d.ctrl[self.act] = self.rest
        bx, by = BUCKET_X + rng.uniform(-BUCKET_JITTER, BUCKET_JITTER), rng.uniform(-BUCKET_JITTER, BUCKET_JITTER)
        byaw = rng.uniform(0.0, 2 * math.pi)
        tx, ty = self.tray_home[0] + rng.uniform(-TRAY_JITTER, TRAY_JITTER), self.tray_home[1] + rng.uniform(-TRAY_JITTER, TRAY_JITTER)
        tyaw = rng.uniform(-TRAY_YAW, TRAY_YAW)
        self.m.body_pos[self.tray_body][:2] = (tx, ty)
        self.m.body_quat[self.tray_body] = [math.cos(tyaw / 2), 0, 0, math.sin(tyaw / 2)]
        self.d.qpos[self.bucket_qadr:self.bucket_qadr + 7] = [bx, by, self.table_top, math.cos(byaw / 2), 0, 0, math.sin(byaw / 2)]
        place = (PLACE_X + rng.uniform(*PLACE_JITTER_X), ty + rng.uniform(*PLACE_JITTER_Y))
        if base.RANDOMIZE_APPEARANCE:
            seed = hash(tuple(round(float(v), 9) for v in (bx, by, byaw, tx, ty, tyaw)))
            self.randomize_appearance(np.random.default_rng(seed & 0xFFFFFFFF))
        mujoco.mj_forward(self.m, self.d)
        for _ in range(int(0.3 / self.m.opt.timestep)):  # settle
            mujoco.mj_step(self.m, self.d)
        return {"bucket": (bx, by, byaw), "tray": (tx, ty, tyaw), "place": place}

    def randomize_appearance(self, rng: np.random.Generator) -> None:
        def vary(rgba):
            rgb = rgba[:3] * rng.uniform(*base.COLOR_GAIN) * (1.0 + rng.normal(0.0, base.COLOR_TINT, 3))
            return np.r_[np.clip(rgb, 0.0, 1.0), rgba[3]]
        for group in (self.bucket_geoms, self.tray_geoms):   # one shade per object
            shade = vary(self.base_rgba[group[0]])
            for g in group:
                self.m.geom_rgba[g] = shade
        self.m.mat_rgba[self.table_mat] = vary(self.base_table)
        for i in range(self.m.nlight):
            tilt, az = math.radians(rng.uniform(0.0, base.LIGHT_TILT_DEG)), rng.uniform(0.0, 2 * math.pi)
            self.m.light_dir[i] = [math.sin(tilt) * math.cos(az), math.sin(tilt) * math.sin(az), -math.cos(tilt)]
            self.m.light_diffuse[i] = rng.uniform(*base.LIGHT_DIFFUSE)
        self.m.vis.headlight.diffuse[:] = rng.uniform(*base.HEADLIGHT_DIFFUSE)
        self.m.vis.headlight.ambient[:] = rng.uniform(*base.HEADLIGHT_AMBIENT)

    def touching_bucket(self) -> bool:
        """Any robot geom in contact with the bucket"""
        for c in self.d.contact[:self.d.ncon]:
            a, b = self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2]
            if (a == self.bucket_body and b in self.robot_bodies) or (b == self.bucket_body and a in self.robot_bodies):
                return True
        return False

    def success(self) -> tuple[bool, dict]:
        pos, rot = self.d.xpos[self.bucket_body].copy(), self.d.xmat[self.bucket_body].reshape(3, 3)
        tpos, trot = self.d.xpos[self.tray_body], self.d.xmat[self.tray_body].reshape(3, 3)
        local = trot.T @ (pos - tpos)
        tilt = math.degrees(math.acos(min(1.0, float(rot[2, 2]))))
        inside = abs(local[0]) < TRAY_OPEN_HX - BUCKET_R_BOTTOM and abs(local[1]) < TRAY_OPEN_HY - BUCKET_R_BOTTOM
        resting = abs(local[2] - TRAY_FLOOR) < 0.01
        released = not self.touching_bucket()
        ok = inside and resting and tilt < SUCCESS_TILT_DEG and released
        return ok, {"dist": float(np.linalg.norm(local[:2])), "tilt": tilt, "inside": inside, "resting": resting, "released": released}


class ScriptedHoldBucket:
    """Plans an episode's joint-space waypoints from the bucket, tray and place layout"""

    def __init__(self, env: HoldBucketEnv):
        self.env = env
        self.arms = TwinArms(env.m)

    def plan(self, layout: dict, rng: np.random.Generator) -> list[tuple[str, np.ndarray, float]] | None:
        """[(phase, 12 twin joint targets, duration)], or None if a waypoint is out of reach"""
        bucket = np.array(layout["bucket"][:2])
        place = np.array(layout["place"])
        top = self.env.table_top
        place_h = GRASP_H + TRAY_FLOOR + PLACE_DROP
        where = {"above": (bucket, CARRY_H, JAW_APPROACH), "lower": (bucket, GRASP_H, JAW_APPROACH),
                 "close": (bucket, GRASP_H, JAW_CLOSED), "lift": (bucket, CARRY_H, JAW_CLOSED),
                 "carry": (place, CARRY_H, JAW_CLOSED), "place": (place, place_h, JAW_CLOSED),
                 "release": (place, place_h, JAW_APPROACH), "clear": (place, CLEAR_Z, JAW_APPROACH)}
        self.arms.ik.qpos[:] = self.env.d.qpos
        q = {c: self.env.d.ctrl[self.arms.acts[c][:5]].copy() for c in "LR"}
        plan = []
        for name, duration in PHASES:
            duration *= rng.uniform(1 - DURATION_JITTER, 1 + DURATION_JITTER)
            if name == "rest":
                plan.append((name, self.env.rest.copy(), duration))
                continue
            center, h, jaw = where[name]
            twin = np.zeros(12)
            for k, (chain, side) in enumerate((("L", 1.0), ("R", -1.0))):
                tip = np.array([center[0], center[1] + side * TIP_R, top + h])
                open_dir = np.array([0.0, -side, 0.0])     # moving fin toward the axis: inside the bucket
                finger = FINGER_DIR_TRAY if name in OVER_TRAY else FINGER_DIR
                q[chain], err = self.arms.solve(chain, tip, q[chain], open_dir=open_dir, finger_dir=finger)
                if err > 0.005:
                    return None
                twin[6 * k:6 * k + 5], twin[6 * k + 5] = q[chain], jaw
            plan.append((name, twin, duration))
        return plan
