"""Bucket into tray: both grippers grip bucket wall from either side, lift it and carry it into the blue tray

Scene mjcf/scene.xml (scripts/build_scene.py).
BucketTrayEnv adds episode layout and success check to the twin (twin.TwinEnv)
ScriptedBucketTray plans scripted demonstrations for record_scripted.py

Grasp, carry, and place numbers come from first 10 real demos (local/xlerobot_bucket_tray),
    via twin's kinematics on the recorded joint angles: 
        fingers vertical, fixed fingertips ~5 cm above table and 5.2 cm either side of the bucket axis (fixed fin outside wall, moving fin inside),
        released with bucket center ~23 cm from the table edge, ~1 cm above tray floor
"""

import math

import mujoco
import numpy as np

import twin
from twin import TABLE_EDGE_X, TwinEnv
from twin_ik import TwinArms

SCENE = twin.PKG / "mjcf" / "scene.xml"
# Real demos read this too (training/record_real.sh): sim and real carry same instruction
TASK = "Lift bucket with both hands and place it in the blue tray"

# Layout (m, rad): bucket center 9 cm from table edge on the centerline, placed by hand to +-2 cm, any rotation.
#   Tray (fixed in scene) placed by hand to +-1 cm
BUCKET_X, BUCKET_JITTER = TABLE_EDGE_X + 0.09, 0.02
TRAY_JITTER, TRAY_YAW = 0.01, 0.03
TRAY_Y = -0.018   # Tray center 1.8 cm to robot's right (head-camera fit; bucket lines up on centerline)
# Bucket and tray geometry (build_scene.py)
BUCKET_H, BUCKET_R_TOP, BUCKET_R_BOTTOM = 0.097, 0.040, 0.0335
TRAY_OPEN_HX, TRAY_OPEN_HY, TRAY_FLOOR = 0.1295, 0.0955, 0.002

# Scripted grasp (real demos)
TIP_R = 0.052                               # fixed fingertips this far either side of bucket axis
GRASP_H, CARRY_H = 0.05, 0.095              # fixed fingertip height above table: on the wall / carrying
                                            #   (bucket bottom ~4.5 cm up, over 3 cm tray rim;
                                            #   twin's arms reach ~9.5-11 cm out at tray,
                                            #   real demos lifted to 13-16)
PLACE_DROP = 0.010                          # released this far above resting on tray floor
CLEAR_Z = 0.098                             # fingertip height after releasing: moving fin (1 cm higher) out over bucket rim (~10.1 cm)
PLACE_X = TABLE_EDGE_X + 0.23               # bucket center at release (real 22.4-25.0 cm from edge)
PLACE_JITTER_X, PLACE_JITTER_Y = (-0.01, 0.015), (-0.01, 0.02)
JAW_APPROACH, JAW_CLOSED = 0.0, -0.37       # 3.6 cm fingertip gap: moving fin enters ~1.6 cm from axis / clamp
FINGER_DIR = np.array([0.0, 0.0, -1.0])     # vertical at bucket (real demos 0-17 deg)
TRAY_TILT = math.radians(15.0)              # over tray: tips 15 deg away from robot (real ~15 deg at release):
FINGER_DIR_TRAY = np.array([math.sin(TRAY_TILT), 0.0, -math.cos(TRAY_TILT)])  #   vertical fingers fall 1-2 cm short of place
PHASES = (("above", 2.2), ("lower", 1.4), ("close", 0.8), ("lift", 1.4), ("carry", 2.0), ("place", 1.4),
          ("release", 0.8), ("clear", 1.0), ("rest", 2.0))
DURATION_JITTER = 0.15
OVER_TRAY = ("carry", "place", "release", "clear")

# Success: bucket upright, its bottom inside tray opening and resting on the floor, no gripper touching it
SUCCESS_TILT_DEG = 12.0


class BucketTrayEnv(TwinEnv):
    def __init__(self, render: bool = True):
        super().__init__(SCENE, render)
        self.bucket_qadr = self.m.jnt_qposadr[self.m.joint("bucket").id]
        self.bucket_body = self.m.body("bucket").id
        self.tray_body = self.m.body("target_tray").id
        self.tray_home = self.m.body_pos[self.tray_body].copy()
        self.tray_home[1] = TRAY_Y

        self.bucket_geoms = [g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] == self.bucket_body]
        self.tray_geoms = [g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] == self.tray_body]
        robot_root = self.m.body_rootid[self.m.body("base_footprint").id]
        self.robot_bodies = {b for b in range(self.m.nbody) if self.m.body_rootid[b] == robot_root}
        self.base_rgba = {g: self.m.geom_rgba[g].copy() for g in self.bucket_geoms + self.tray_geoms}

    def reset(self, rng: np.random.Generator) -> dict:
        """Real rest pose, bucket and tray placed at random within the hand-placement ranges. Returns the layout"""
        self.reset_robot()
        bx, by = BUCKET_X + rng.uniform(-BUCKET_JITTER, BUCKET_JITTER), rng.uniform(-BUCKET_JITTER, BUCKET_JITTER)
        byaw = rng.uniform(0.0, 2 * math.pi)
        tx = self.tray_home[0] + rng.uniform(-TRAY_JITTER, TRAY_JITTER)
        ty = self.tray_home[1] + rng.uniform(-TRAY_JITTER, TRAY_JITTER)
        tyaw = rng.uniform(-TRAY_YAW, TRAY_YAW)

        self.m.body_pos[self.tray_body][:2] = (tx, ty)
        self.m.body_quat[self.tray_body] = [math.cos(tyaw / 2), 0, 0, math.sin(tyaw / 2)]
        self.d.qpos[self.bucket_qadr:self.bucket_qadr + 7] = [bx, by, self.table_top, math.cos(byaw / 2), 0, 0, math.sin(byaw / 2)]
        place = (PLACE_X + rng.uniform(*PLACE_JITTER_X), ty + rng.uniform(*PLACE_JITTER_Y))

        if twin.RANDOMIZE_APPEARANCE:
            seed = hash(tuple(round(float(v), 9) for v in (bx, by, byaw, tx, ty, tyaw)))
            self.randomize_appearance(np.random.default_rng(seed & 0xFFFFFFFF))
        self.settle()
        return {"bucket": (bx, by, byaw), "tray": (tx, ty, tyaw), "place": place}

    def randomize_appearance(self, rng: np.random.Generator) -> None:
        for group in (self.bucket_geoms, self.tray_geoms):   # one shade per object
            shade = self.vary(self.base_rgba[group[0]], rng)
            for g in group:
                self.m.geom_rgba[g] = shade
        self.randomize_table_and_lights(rng)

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
        return ok, {"dist": float(np.linalg.norm(local[:2])), "tilt": tilt, "inside": inside, "resting": resting,
                    "released": released}


class ScriptedBucketTray:
    """Plans an episode's joint-space waypoints from the bucket, tray and place layout"""

    def __init__(self, env: BucketTrayEnv):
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
                open_dir = np.array([0.0, -side, 0.0])     # moving fin toward axis: inside the bucket
                finger = FINGER_DIR_TRAY if name in OVER_TRAY else FINGER_DIR

                q[chain], err = self.arms.solve(chain, tip, q[chain], open_dir=open_dir, finger_dir=finger)
                if err > 0.005:
                    return None
                
                twin[6 * k:6 * k + 5], twin[6 * k + 5] = q[chain], jaw
            plan.append((name, twin, duration))
        return plan
