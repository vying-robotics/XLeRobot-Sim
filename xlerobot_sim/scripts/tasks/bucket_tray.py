"""Bucket into tray: both grippers grip bucket wall from either side, lift it, and carry it into blue tray.

Scene mjcf/scene_bucket_tray.xml (scripts/build_scene.py --task bucket_tray), objects defined here.
BucketTrayEnv adds episode layout and success check to twin (twin.TwinEnv)
ScriptedBucketTray plans scripted demonstrations for record_scripted.py

Twin v9 variants (Spec: V9_LARGE, V9_SMALL; tasks/bucket_tray_v9.py, tasks/bucket_smalltray.py)
    add bucket's hinged wire handle, logos and measured 43 g, and small blue tray.
    Default V8 builds the v8 scene unchanged

Grasp, carry, and place numbers come from first 10 real demos (local/xlerobot_bucket_tray),
    via twin's kinematics on recorded joint angles:
        fingers vertical, fixed fingertips ~5 cm above table and 5.2 cm either side of bucket axis
            (fixed fin outside wall, moving fin inside),
        released with bucket center ~23 cm from table edge, ~1 cm above tray floor
"""

from dataclasses import dataclass
from itertools import pairwise
import math

import mujoco
import numpy as np
import twin
from twin import TABLE_EDGE_X, TwinEnv
from twin_ik import TwinArms

NAME = "bucket_tray"
SCENE = twin.PKG / "mjcf" / f"scene_{NAME}.xml"
# Real demos read this too (training/record_real.sh): sim and real carry same instruction
INSTRUCTION = "Lift bucket with both hands and place it in the blue tray"

# --- Scene objects
#   ------------------------------------------------------------------------------------------------------
TABLE_TOP_Z = 0.7277
# Bucket: 9.7 cm tall, 8.4 cm across top including a 2 mm lip each side, 6.7 cm across bottom, weighs 43 g.
#   Model 32 g (BUCKET_MASS 0.030 + segment overlap) kept for the v8 data: 43 g twin gives same results
#   (scripted 38/40 vs 37/40, ACT real+sim 49/50 vs 47/50)
BUCKET_H, BUCKET_TOP_D, BUCKET_BOTTOM_D, BUCKET_LIP = 0.097, 0.080, 0.067, 0.002
BUCKET_WALL, BUCKET_MASS, BUCKET_SEGMENTS = 0.0015, 0.030, 24
BUCKET_RGBA = "0.634 0.165 0.123 1"  # matched to real head camera (median of demos' first frames)
BUCKET_X = TABLE_EDGE_X + 0.09   # center 9 cm from table edge, on centerline

# Blue art tray: 27.9 x 21.1 x 3.0 cm outside, 1 cm flat lip all round -> opening 25.9 x 19.1 cm;
#   long side along x (away from robot), lip's near edge 18 cm from table edge, centered
TRAY_OPEN_X, TRAY_OPEN_Y, TRAY_H, TRAY_LIP, TRAY_WALL = 0.259, 0.191, 0.030, 0.010, 0.002
TRAY_X = TABLE_EDGE_X + 0.18 + (TRAY_OPEN_X + 2 * TRAY_LIP) / 2
TRAY_RGBA = "0.042 0.236 0.484 1"  # matched to real head camera

# --- Twin v9: bucket's wire handle and logos, measured 43 g; small blue tray ---------------------------------
# Wire bail handle, aluminium (silver) 2 mm: wire ends sit in round holes in wall 7.9 cm above bucket bottom
#   and leave wall at 90 deg for 0.4 cm, then wire turns 90 deg and runs straight 3.5 cm, then an arch between leg ends.
#   Upright, top of wire 13.85 cm above bucket bottom (measured):
#       a half circle as wide as the pivots would stand 15.7 cm, so arch is a half ellipse rising to measured top.
#   Held out at 90 deg, widest wire-to-wall gap measured 2.35 cm (twin: ~1.9 cm with measured top).
#   Hinged at pivots, falls to either side; folded completely, wire touches bucket wall
HANDLE_Z, HANDLE_JUT, HANDLE_LEG, HANDLE_TOP, HANDLE_WIRE_R = 0.079, 0.004, 0.035, 0.1385, 0.001
HANDLE_RGBA = "0.72 0.72 0.74 1"   # silver aluminium
ALUMINIUM_DENSITY = 2700.0
BUCKET_MASS_V9 = 0.043             # measured, handle included
# Two logos, 5.1 x 5.4 cm, white print, front and back (90 deg from the pivots, which are on the sides);
#   handle attaches above plane of logos' top edges: top edge assumed 0.6 cm below pivot height
LOGO_W, LOGO_H, LOGO_Z = 0.051, 0.054, 0.0345   # center height: top edge 6.15 cm, under 7.9 cm pivots
LOGO_RGBA = "0.92 0.90 0.86 1"
# Small blue tray: 24.4 x 18.2 x 2.4 cm outside, 1 cm flat lip all round -> opening 22.4 x 16.2 cm, 60 g
#   (fixed in scene);
#   placed like large tray (short side toward robot, lip's near edge 18 cm from table edge)
SMALL_TRAY_OPEN_X, SMALL_TRAY_OPEN_Y, SMALL_TRAY_H = 0.224, 0.162, 0.024
SMALL_TRAY_RGBA = "0.043 0.192 0.422 1"   # TRAY_RGBA scaled by head-camera ratio, small / large tray
                                          #   (median sRGB 0.100 0.294 0.622 vs 0.098 0.361 0.714,
                                          #    first frames of real demos)


@dataclass(frozen=True)
class Spec:
    """Scene variant: v8 (default) or v9 bucket (handle, logos, 43 g, placed as in real demos), large or small tray."""

    v9_bucket: bool = False
    bucket_x: float = BUCKET_X
    tray_open: tuple[float, float, float] = (TRAY_OPEN_X, TRAY_OPEN_Y, TRAY_H)
    tray_rgba: str = TRAY_RGBA
    tray_label: str = "Blue art tray"

    @property
    def tray_x(self) -> float:
        """Tray center: lip's near edge 18 cm from table edge."""
        return TABLE_EDGE_X + 0.18 + (self.tray_open[0] + 2 * TRAY_LIP) / 2


V8 = Spec()
BUCKET_X_V9 = TABLE_EDGE_X + 0.105   # real demos: bucket center 10.5 +- 0.6 cm from table edge (head camera)
V9_LARGE = Spec(v9_bucket=True, bucket_x=BUCKET_X_V9)
V9_SMALL = Spec(v9_bucket=True, bucket_x=BUCKET_X_V9, tray_open=(SMALL_TRAY_OPEN_X, SMALL_TRAY_OPEN_Y, SMALL_TRAY_H),
                tray_rgba=SMALL_TRAY_RGBA, tray_label="Small blue tray")


def quat_zy(yaw: float, tilt: float) -> str:
    """Quaternion (w x y z) of Rz(yaw) * Ry(tilt)."""
    cz, sz, cy, sy = math.cos(yaw / 2), math.sin(yaw / 2), math.cos(tilt / 2), math.sin(tilt / 2)
    return f"{cz * cy:.6f} {-sz * sy:.6f} {cz * sy:.6f} {sz * cy:.6f}"


def bucket_geoms() -> tuple[list[str], float]:
    """Wall segments (tilted outward by the taper), bottom disc and rim lip; returns geoms and their total volume."""
    r_top, r_bot = BUCKET_TOP_D / 2, BUCKET_BOTTOM_D / 2
    taper = math.atan2(r_top - r_bot, BUCKET_H)
    slant = math.hypot(r_top - r_bot, BUCKET_H)
    r_mid = (r_top + r_bot) / 2 - BUCKET_WALL / 2
    chord = 2 * r_top * math.sin(math.pi / BUCKET_SEGMENTS) * 1.05   # slight overlap: no gaps between segments
    geoms, volume = [], 0.0

    for k in range(BUCKET_SEGMENTS):
        a = 2 * math.pi * k / BUCKET_SEGMENTS
        geoms.append(f'<geom name="bucket_wall_{k}" type="box" '
                     f'size="{BUCKET_WALL / 2:.4f} {chord / 2:.4f} {slant / 2:.4f}" '
                     f'pos="{r_mid * math.cos(a):.5f} {r_mid * math.sin(a):.5f} {BUCKET_H / 2:.5f}" '
                     f'quat="{quat_zy(a, taper)}"/>')
        volume += BUCKET_WALL * chord * slant

    geoms.append(f'<geom name="bucket_bottom" type="cylinder" size="{r_bot:.4f} {BUCKET_WALL / 2:.4f}" '
                 f'pos="0 0 {BUCKET_WALL / 2:.4f}"/>')
    volume += math.pi * r_bot ** 2 * BUCKET_WALL
    lip_chord = 2 * (r_top + BUCKET_LIP) * math.sin(math.pi / BUCKET_SEGMENTS) * 1.05

    for k in range(BUCKET_SEGMENTS):
        a = 2 * math.pi * k / BUCKET_SEGMENTS
        r = r_top + BUCKET_LIP / 2
        geoms.append(f'<geom name="bucket_lip_{k}" type="box" size="{BUCKET_LIP / 2:.4f} {lip_chord / 2:.4f} 0.0012" '
                     f'pos="{r * math.cos(a):.5f} {r * math.sin(a):.5f} {BUCKET_H - 0.0012:.5f}" '
                     f'quat="{quat_zy(a, 0.0)}"/>')
        volume += BUCKET_LIP * lip_chord * 0.0024
    return geoms, volume


def tray_geoms(open_x: float = TRAY_OPEN_X, open_y: float = TRAY_OPEN_Y, tray_h: float = TRAY_H) -> list[str]:
    hx, hy, t = open_x / 2, open_y / 2, TRAY_WALL
    g = [f'<geom name="tray_floor" type="box" size="{hx:.4f} {hy:.4f} {t / 2:.4f}" pos="0 0 {t / 2:.4f}"/>']

    for name, size, pos in (("near", (t / 2, hy + t, tray_h / 2), (-hx - t / 2, 0)),
                            ("far", (t / 2, hy + t, tray_h / 2), (hx + t / 2, 0)),
                            ("left", (hx, t / 2, tray_h / 2), (0, hy + t / 2)),
                            ("right", (hx, t / 2, tray_h / 2), (0, -hy - t / 2))):
        g.append(f'<geom name="tray_wall_{name}" type="box" size="{size[0]:.4f} {size[1]:.4f} {size[2]:.4f}" '
                 f'pos="{pos[0]:.4f} {pos[1]:.4f} {tray_h / 2:.4f}"/>')
    lx, ly = hx + TRAY_LIP / 2 + t, hy + TRAY_LIP / 2 + t   # flat 1 cm lip around top

    for name, size, pos in (("near", (TRAY_LIP / 2, hy + TRAY_LIP + t, t / 2), (-lx, 0)),
                            ("far", (TRAY_LIP / 2, hy + TRAY_LIP + t, t / 2), (lx, 0)),
                            ("left", (hx + t, TRAY_LIP / 2, t / 2), (0, ly)),
                            ("right", (hx + t, TRAY_LIP / 2, t / 2), (0, -ly))):
        g.append(f'<geom name="tray_lip_{name}" type="box" size="{size[0]:.4f} {size[1]:.4f} {size[2]:.4f}" '
                 f'pos="{pos[0]:.4f} {pos[1]:.4f} {tray_h - t / 2:.4f}"/>')
    return g


def bucket_radius(z: float) -> float:
    """Outer wall radius at height z above bucket bottom."""
    return BUCKET_BOTTOM_D / 2 + (BUCKET_TOP_D - BUCKET_BOTTOM_D) / 2 * z / BUCKET_H


def handle_path(arc_points: int = 16, pins: bool = False) -> list[tuple[float, float, float]]:
    """Handle wire as (x, y, z) polyline in handle frame (upright: legs on z, pivots on y, origin midway between them).

    Straight legs from hinges, then a half-ellipse arch between leg ends rising to measured top, all in x = 0 plane
    (pins: include wire ends through bucket wall).
    """
    rp = bucket_radius(HANDLE_Z) + HANDLE_JUT
    rise = HANDLE_TOP - HANDLE_WIRE_R - HANDLE_Z - HANDLE_LEG   # arch height above leg ends (wire centerline)
    arc = [(0.0, rp * math.cos(t), HANDLE_LEG + rise * math.sin(t)) for t in np.linspace(0.0, math.pi, arc_points + 1)]
    path = [(0.0, rp, 0.0), *arc, (0.0, -rp, 0.0)]
    if pins:
        r_in = bucket_radius(HANDLE_Z) - 2 * BUCKET_WALL   # wire end just inside the wall
        path = [(0.0, r_in, 0.0), *path, (0.0, -r_in, 0.0)]
    return path


def wire_gaps(path: list[tuple[float, float, float]], phi: float) -> list[float]:
    """Wire-to-wall gaps (m) of points along wire, handle turned phi (rad) from upright about pivot axis."""
    gaps = []
    for (x0, y0, z0), (x1, y1, z1) in pairwise(path):
        for f in np.linspace(0, 1, 12):
            x, y, z = x0 + (x1 - x0) * f, y0 + (y1 - y0) * f, z0 + (z1 - z0) * f
            wx, h = x * math.cos(phi) + z * math.sin(phi), HANDLE_Z - x * math.sin(phi) + z * math.cos(phi)
            if 0.0 <= h <= BUCKET_H:
                gaps.append(math.hypot(wx, y) - bucket_radius(h) - HANDLE_WIRE_R)
    return gaps


def handle_fold(step_deg: float = 0.25) -> tuple[float, float]:
    """Fold limits (rad, negative and positive side) where folded wire first meets wall.
    Joint range, since MuJoCo filters contacts between a body and its parent (bucket)"""
    path, limits = handle_path(), []
    for sign in (-1.0, 1.0):
        last = sign * math.pi / 2
        for deg in np.arange(90.0, 180.0, step_deg):
            gaps = wire_gaps(path, sign * math.radians(deg))
            if gaps and min(gaps) < 0.0:
                break
            last = sign * math.radians(deg)
        limits.append(last)
    return limits[0], limits[1]


def handle_body(lower: float, upper: float) -> list[str]:
    """Hinged handle, child body of bucket: lines for inside the bucket body."""
    path, geoms = handle_path(pins=True), []
    for k, (p0, p1) in enumerate(pairwise(path)):
        geoms.append(f'<geom name="bucket_handle_{k}" type="capsule" size="{HANDLE_WIRE_R:.4f}" '
                     f'fromto="{p0[0]:.5f} {p0[1]:.5f} {p0[2]:.5f} {p1[0]:.5f} {p1[1]:.5f} {p1[2]:.5f}"/>')
    volume = math.pi * HANDLE_WIRE_R ** 2 * sum(math.dist(p0, p1) for p0, p1 in pairwise(path))
    # Capsule ends overlap
    density = ALUMINIUM_DENSITY * volume / (volume + len(geoms) * 4 / 3 * math.pi * HANDLE_WIRE_R ** 3)
    return [f'<body name="bucket_handle" pos="0 0 {HANDLE_Z:.4f}">',
            (f'  <joint name="bucket_handle" type="hinge" axis="0 1 0" limited="true" range="{lower:.4f} {upper:.4f}" '
             'damping="0.0005" frictionloss="0.0002" armature="0.00001"/>'),
            *[f'  {g[:-2]} density="{density:.1f}" rgba="{HANDLE_RGBA}"/>' for g in geoms],
            "</body>"]


def handle_mass() -> float:
    length = sum(math.dist(a, b) for a, b in pairwise(handle_path(pins=True)))
    return ALUMINIUM_DENSITY * math.pi * HANDLE_WIRE_R ** 2 * length


def logo_geoms(segments: int = 5) -> list[str]:
    """Logos as thin visual-only panels following tapered wall, front and back (90 deg from the pivots)."""
    r = bucket_radius(LOGO_Z) + 0.0004
    taper = math.atan2((BUCKET_TOP_D - BUCKET_BOTTOM_D) / 2, BUCKET_H)
    span = LOGO_W / r                                        # angle the logo covers
    chord = 2 * r * math.sin(span / segments / 2) * 1.02
    geoms = []
    for side, center in (("front", 0.0), ("back", math.pi)):
        for k in range(segments):
            a = center - span / 2 + span * (k + 0.5) / segments
            geoms.append(f'<geom name="bucket_logo_{side}_{k}" type="box" '
                         f'size="0.0002 {chord / 2:.4f} {LOGO_H / 2:.4f}" '
                         f'pos="{r * math.cos(a):.5f} {r * math.sin(a):.5f} {LOGO_Z:.4f}" quat="{quat_zy(a, taper)}" '
                         f'contype="0" conaffinity="0" density="0" rgba="{LOGO_RGBA}"/>')
    return geoms


def compiled_volume(geoms: list[str]) -> float:
    """Volume of geoms as MuJoCo compiles them (mass at density 1)."""
    body = "".join(f'{g[:-2]} density="1"/>' for g in geoms)
    m = mujoco.MjModel.from_xml_string(f'<mujoco><compiler angle="radian"/><worldbody><body><freejoint/>{body}'
                                       "</body></worldbody></mujoco>")
    return float(m.body_mass[1])


def objects_xml(spec: Spec = V8) -> str:
    """Return the bucket (free body) and the tray (fixed; Env moves it per episode), for the worldbody."""
    bucket, volume = bucket_geoms()
    open_x, open_y, tray_h = spec.tray_open
    extra = []
    if spec.v9_bucket:
        volume = compiled_volume(bucket)   # sizes as written (1.5 mm wall rounds to 1.6), so 43 g is what MuJoCo weighs
        mass = BUCKET_MASS_V9 - handle_mass()
        extra = [*logo_geoms(), *handle_body(*handle_fold())]
    else:
        mass = BUCKET_MASS
    density = mass / volume
    v9_note = (f", wire handle ({HANDLE_WIRE_R * 2000:.0f} mm, pivots {HANDLE_Z * 100:.1f} cm up, hinged) and "
               f"{LOGO_W * 100:.1f} x {LOGO_H * 100:.1f} cm logos" if spec.v9_bucket else "")
    return "\n".join([
        f"    <!-- {spec.tray_label}, fixed; opening {open_x * 100:.1f} x {open_y * 100:.1f} cm, "
        f"{tray_h * 100:.0f} cm deep, "
        f"{TRAY_LIP * 100:.0f} cm flat lip. Origin at floor underside -->",
        f'    <body name="target_tray" pos="{spec.tray_x:.4f} 0 {TABLE_TOP_Z}">',
        *[f'      {g[:-2]} rgba="{spec.tray_rgba}"/>' for g in tray_geoms(open_x, open_y, tray_h)],
        "    </body>",
        "",
        f"    <!-- Orange bucket: {BUCKET_H * 100:.1f} cm tall, "
        f"{BUCKET_TOP_D * 100:.1f} cm across the top (+{BUCKET_LIP * 1000:.0f} mm lip), "
        f"{BUCKET_BOTTOM_D * 100:.1f} cm across the bottom, "
        f"{(BUCKET_MASS_V9 if spec.v9_bucket else BUCKET_MASS) * 1000:.0f} g{v9_note}. Origin at bottom centre -->",
        f'    <body name="bucket" pos="{spec.bucket_x:.4f} 0 {TABLE_TOP_Z}">',
        '      <freejoint name="bucket"/>',
        *[f'      {g[:-2]} density="{density:.1f}" rgba="{BUCKET_RGBA}"/>' for g in bucket],
        *[f"      {g}" for g in extra],
        "    </body>",
    ])


# --- Episodes, success, scripted demos -----------------------------------------------------------------------------
# Layout (m, rad): bucket center 9 cm from table edge on the centerline, placed by hand to +-2 cm, any rotation.
#   Tray (fixed in scene) placed by hand to +-1 cm
BUCKET_JITTER = 0.02
TRAY_JITTER, TRAY_YAW = 0.01, 0.03
TRAY_Y = -0.018   # Tray center 1.8 cm to robot's right (head-camera fit, bucket lines up on centerline)
# Bucket and tray geometry (scene objects above)
BUCKET_R_TOP, BUCKET_R_BOTTOM = BUCKET_TOP_D / 2, BUCKET_BOTTOM_D / 2
TRAY_OPEN_HX, TRAY_OPEN_HY, TRAY_FLOOR = TRAY_OPEN_X / 2, TRAY_OPEN_Y / 2, TRAY_WALL

# Scripted grasp (real demos)
TIP_R = 0.052                               # fixed fingertips this far either side of bucket axis
GRASP_H, CARRY_H = 0.05, 0.095              # fixed fingertip height above table: on the wall / carrying
                                            #   (bucket bottom ~4.5 cm up, over 3 cm tray rim;
                                            #   twin's arms reach ~9.5-11 cm out at tray,
                                            #   real demos lifted to 13-16)
PLACE_DROP = 0.010                          # released this far above resting on tray floor
CLEAR_Z = 0.098                             # fingertip height after releasing: moving fin (1 cm higher)
                                            #   out over bucket rim (~10.1 cm)
PLACE_X = TABLE_EDGE_X + 0.23               # bucket center at release (real 22.4-25.0 cm from edge)
PLACE_JITTER_X, PLACE_JITTER_Y = (-0.01, 0.015), (-0.01, 0.02)
JAW_APPROACH, JAW_CLOSED = 0.0, -0.37       # 3.6 cm fingertip gap: moving fin enters ~1.6 cm from axis / clamp
FINGER_DIR = np.array([0.0, 0.0, -1.0])     # vertical at bucket (real demos 0-17 deg)
TRAY_TILT = math.radians(15.0)              # over tray: tips 15 deg away from robot (real ~15 deg at release):
# Vertical fingers fall 1-2 cm short of place
FINGER_DIR_TRAY = np.array([math.sin(TRAY_TILT), 0.0, -math.cos(TRAY_TILT)])
PHASES = (("above", 2.2), ("lower", 1.4), ("close", 0.8), ("lift", 1.4), ("carry", 2.0), ("place", 1.4),
          ("release", 0.8), ("clear", 1.0), ("rest", 2.0))
DURATION_JITTER = 0.15
OVER_TRAY = ("carry", "place", "release", "clear")

# Success: bucket upright, its bottom inside tray opening and resting on floor, no gripper touching it
SUCCESS_TILT_DEG = 12.0


class BucketTrayEnv(TwinEnv):
    scene, spec = SCENE, V8   # v9 tasks override both

    def __init__(self, render: bool = True):
        super().__init__(self.scene, render)
        self.bucket_qadr = self.m.jnt_qposadr[self.m.joint("bucket").id]
        self.bucket_body = self.m.body("bucket").id
        self.tray_body = self.m.body("target_tray").id
        self.tray_home = self.m.body_pos[self.tray_body].copy()
        self.tray_home[1] = TRAY_Y
        self.tray_open_hx, self.tray_open_hy = self.spec.tray_open[0] / 2, self.spec.tray_open[1] / 2

        names = {g: self.m.geom(g).name for g in range(self.m.ngeom)}
        self.bucket_geoms = [g for g in range(self.m.ngeom)
                             if self.m.geom_bodyid[g] == self.bucket_body and not names[g].startswith("bucket_logo")]
        self.tray_geoms = [g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] == self.tray_body]
        # v9: handle (own body, hinged) and logos, each recolored as its own group
        self.handle_qadr, self.handle_limit, self.object_bodies = None, None, {self.bucket_body}
        self.extra_groups = []
        if self.spec.v9_bucket:
            handle = self.m.joint("bucket_handle")
            self.handle_qadr, self.handle_limit = self.m.jnt_qposadr[handle.id], self.m.jnt_range[handle.id].copy()
            self.object_bodies.add(self.m.body("bucket_handle").id)
            self.extra_groups = [[g for g in names if names[g].startswith("bucket_logo")],
                                 [g for g in names if names[g].startswith("bucket_handle")]]
        robot_root = self.m.body_rootid[self.m.body("base_footprint").id]
        self.robot_bodies = {b for b in range(self.m.nbody) if self.m.body_rootid[b] == robot_root}
        extra = [g for group in self.extra_groups for g in group]
        self.base_rgba = {g: self.m.geom_rgba[g].copy() for g in self.bucket_geoms + self.tray_geoms + extra}

    def reset(self, rng: np.random.Generator) -> dict:
        """Real rest pose, bucket, and tray placed at random within hand-placement ranges. Returns layout."""
        self.reset_robot()
        # Draw order matters (seeded layouts): bx, then by
        bx = self.spec.bucket_x + rng.uniform(-BUCKET_JITTER, BUCKET_JITTER)
        by = rng.uniform(-BUCKET_JITTER, BUCKET_JITTER)
        byaw = rng.uniform(0.0, 2 * math.pi)
        tx = self.tray_home[0] + rng.uniform(-TRAY_JITTER, TRAY_JITTER)
        ty = self.tray_home[1] + rng.uniform(-TRAY_JITTER, TRAY_JITTER)
        tyaw = rng.uniform(-TRAY_YAW, TRAY_YAW)

        self.m.body_pos[self.tray_body][:2] = (tx, ty)
        self.m.body_quat[self.tray_body] = [math.cos(tyaw / 2), 0, 0, math.sin(tyaw / 2)]
        q = self.bucket_qadr
        self.d.qpos[q:q + 7] = [bx, by, self.table_top, math.cos(byaw / 2), 0, 0, math.sin(byaw / 2)]
        place = (PLACE_X + rng.uniform(*PLACE_JITTER_X), ty + rng.uniform(*PLACE_JITTER_Y))
        layout = {"bucket": (bx, by, byaw), "tray": (tx, ty, tyaw), "place": place}
        if self.handle_qadr is not None:   # v9: handle folded down to either side (drawn last: v8 layouts unchanged)
            side = float(rng.choice((-1.0, 1.0)))
            self.d.qpos[self.handle_qadr] = self.handle_limit[1] if side > 0 else self.handle_limit[0]
            layout["handle"] = side

        if twin.RANDOMIZE_APPEARANCE:
            seed = hash(tuple(round(float(v), 9) for v in (bx, by, byaw, tx, ty, tyaw)))
            self.randomize_appearance(np.random.default_rng(seed & 0xFFFFFFFF))
        self.settle()
        return layout

    def randomize_appearance(self, rng: np.random.Generator) -> None:
        for group in (self.bucket_geoms, self.tray_geoms, *self.extra_groups):   # one shade per object
            shade = self.vary(self.base_rgba[group[0]], rng)
            for g in group:
                self.m.geom_rgba[g] = shade
        self.randomize_table_and_lights(rng)

    def touching_bucket(self) -> bool:
        """Any robot geom in contact with bucket (or its handle)."""
        for c in self.d.contact[:self.d.ncon]:
            a, b = self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2]
            if ((a in self.object_bodies and b in self.robot_bodies)
                    or (b in self.object_bodies and a in self.robot_bodies)):
                return True
        return False

    def success(self) -> tuple[bool, dict]:
        pos, rot = self.d.xpos[self.bucket_body].copy(), self.d.xmat[self.bucket_body].reshape(3, 3)
        tpos, trot = self.d.xpos[self.tray_body], self.d.xmat[self.tray_body].reshape(3, 3)
        local = trot.T @ (pos - tpos)

        tilt = math.degrees(math.acos(min(1.0, float(rot[2, 2]))))
        inside = (abs(local[0]) < self.tray_open_hx - BUCKET_R_BOTTOM
                  and abs(local[1]) < self.tray_open_hy - BUCKET_R_BOTTOM)
        resting = abs(local[2] - TRAY_FLOOR) < 0.01
        released = not self.touching_bucket()

        ok = inside and resting and tilt < SUCCESS_TILT_DEG and released
        return ok, {"dist": float(np.linalg.norm(local[:2])), "tilt": tilt, "inside": inside, "resting": resting,
                    "released": released}


class ScriptedBucketTray:
    """Plans an episode's joint-space waypoints from the bucket, tray, and place layout."""

    def __init__(self, env: BucketTrayEnv):
        self.env = env
        self.arms = TwinArms(env.m)

    def plan(self, layout: dict, rng: np.random.Generator) -> list[tuple[str, np.ndarray, float]] | None:
        """[(phase, 12 twin joint targets, duration)], or None if a waypoint is out of reach."""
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
                open_dir = np.array([0.0, -side, 0.0])     # moving fin toward axis: inside bucket
                finger = FINGER_DIR_TRAY if name in OVER_TRAY else FINGER_DIR

                q[chain], err = self.arms.solve(chain, tip, q[chain], open_dir=open_dir, finger_dir=finger)
                if err > 0.005:
                    return None

                twin[6 * k:6 * k + 5], twin[6 * k + 5] = q[chain], jaw
            plan.append((name, twin, duration))
        return plan


Env, Script = BucketTrayEnv, ScriptedBucketTray   # names task registry uses
