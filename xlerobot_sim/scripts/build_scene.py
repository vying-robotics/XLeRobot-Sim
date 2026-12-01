"""Build mjcf/scene.xml: the bucket-into-tray task scene
    Floor, table, lights, and robot come from mjcf/scene_base.xml.
    This adds orange bucket (free body) and blue art tray (fixed; bucket_tray_env.py moves it per episode) as measured

    python scripts/build_scene.py
"""
import math
import sys
from pathlib import Path

MJCF = Path(__file__).resolve().parents[1] / "mjcf"
sys.path.insert(0, str(Path(__file__).resolve().parent))   # twin.py
TABLE_EDGE_X, TABLE_TOP_Z = 0.03, 0.7277

# Bucket: 9.7 cm tall, 8.4 cm across top including a 2 mm lip each side, 6.7 cm across bottom, ~30 g (to weigh)
BUCKET_H, BUCKET_TOP_D, BUCKET_BOTTOM_D, BUCKET_LIP = 0.097, 0.080, 0.067, 0.002
BUCKET_WALL, BUCKET_MASS, BUCKET_SEGMENTS = 0.0015, 0.030, 24
BUCKET_RGBA = "0.634 0.165 0.123 1"  # matched to the real head camera (median of the demos' first frames)
BUCKET_X = TABLE_EDGE_X + 0.09   # centre 9 cm from table edge, on the centreline

# Blue art tray: 27.9 x 21.1 x 3.0 cm outside, 1 cm flat lip all round -> opening 25.9 x 19.1 cm;
#   long side along x (away from robot), lip's near edge 18 cm from table edge, centered
TRAY_OPEN_X, TRAY_OPEN_Y, TRAY_H, TRAY_LIP, TRAY_WALL = 0.259, 0.191, 0.030, 0.010, 0.002
TRAY_X = TABLE_EDGE_X + 0.18 + (TRAY_OPEN_X + 2 * TRAY_LIP) / 2
TRAY_RGBA = "0.042 0.236 0.484 1"  # matched to real head camera


def quat_zy(yaw: float, tilt: float) -> str:
    """Quaternion (w x y z) of Rz(yaw) * Ry(tilt)"""
    cz, sz, cy, sy = math.cos(yaw / 2), math.sin(yaw / 2), math.cos(tilt / 2), math.sin(tilt / 2)
    return f"{cz * cy:.6f} {-sz * sy:.6f} {cz * sy:.6f} {sz * cy:.6f}"


def bucket_geoms() -> tuple[list[str], float]:
    """Wall segments (tilted outward by the taper), bottom disc and rim lip; returns geoms and their total volume"""
    r_top, r_bot = BUCKET_TOP_D / 2, BUCKET_BOTTOM_D / 2
    taper = math.atan2(r_top - r_bot, BUCKET_H)
    slant = math.hypot(r_top - r_bot, BUCKET_H)
    r_mid = (r_top + r_bot) / 2 - BUCKET_WALL / 2
    chord = 2 * r_top * math.sin(math.pi / BUCKET_SEGMENTS) * 1.05   # slight overlap: no gaps between segments
    geoms, volume = [], 0.0

    for k in range(BUCKET_SEGMENTS):
        a = 2 * math.pi * k / BUCKET_SEGMENTS
        geoms.append(f'<geom name="bucket_wall_{k}" type="box" size="{BUCKET_WALL / 2:.4f} {chord / 2:.4f} {slant / 2:.4f}" '
                     f'pos="{r_mid * math.cos(a):.5f} {r_mid * math.sin(a):.5f} {BUCKET_H / 2:.5f}" quat="{quat_zy(a, taper)}"/>')
        volume += BUCKET_WALL * chord * slant
    
    geoms.append(f'<geom name="bucket_bottom" type="cylinder" size="{r_bot:.4f} {BUCKET_WALL / 2:.4f}" pos="0 0 {BUCKET_WALL / 2:.4f}"/>')
    volume += math.pi * r_bot ** 2 * BUCKET_WALL
    lip_chord = 2 * (r_top + BUCKET_LIP) * math.sin(math.pi / BUCKET_SEGMENTS) * 1.05
    
    for k in range(BUCKET_SEGMENTS):
        a = 2 * math.pi * k / BUCKET_SEGMENTS
        r = r_top + BUCKET_LIP / 2
        geoms.append(f'<geom name="bucket_lip_{k}" type="box" size="{BUCKET_LIP / 2:.4f} {lip_chord / 2:.4f} 0.0012" '
                     f'pos="{r * math.cos(a):.5f} {r * math.sin(a):.5f} {BUCKET_H - 0.0012:.5f}" quat="{quat_zy(a, 0.0)}"/>')
        volume += BUCKET_LIP * lip_chord * 0.0024
    return geoms, volume


def tray_geoms() -> list[str]:
    hx, hy, t = TRAY_OPEN_X / 2, TRAY_OPEN_Y / 2, TRAY_WALL
    g = [f'<geom name="tray_floor" type="box" size="{hx:.4f} {hy:.4f} {t / 2:.4f}" pos="0 0 {t / 2:.4f}"/>']
    
    for name, size, pos in (("near", (t / 2, hy + t, TRAY_H / 2), (-hx - t / 2, 0)), ("far", (t / 2, hy + t, TRAY_H / 2), (hx + t / 2, 0)),
                            ("left", (hx, t / 2, TRAY_H / 2), (0, hy + t / 2)), ("right", (hx, t / 2, TRAY_H / 2), (0, -hy - t / 2))):
        g.append(f'<geom name="tray_wall_{name}" type="box" size="{size[0]:.4f} {size[1]:.4f} {size[2]:.4f}" '
                 f'pos="{pos[0]:.4f} {pos[1]:.4f} {TRAY_H / 2:.4f}"/>')
    lx, ly = hx + TRAY_LIP / 2 + t, hy + TRAY_LIP / 2 + t   # flat 1 cm lip around the top
    
    for name, size, pos in (("near", (TRAY_LIP / 2, hy + TRAY_LIP + t, t / 2), (-lx, 0)), ("far", (TRAY_LIP / 2, hy + TRAY_LIP + t, t / 2), (lx, 0)),
                            ("left", (hx + t, TRAY_LIP / 2, t / 2), (0, ly)), ("right", (hx + t, TRAY_LIP / 2, t / 2), (0, -ly))):
        g.append(f'<geom name="tray_lip_{name}" type="box" size="{size[0]:.4f} {size[1]:.4f} {size[2]:.4f}" '
                 f'pos="{pos[0]:.4f} {pos[1]:.4f} {TRAY_H - t / 2:.4f}"/>')
    return g


def build() -> tuple[str, float]:
    """scene.xml text and bucket's density"""
    base = (MJCF / "scene_base.xml").read_text()
    head = base[: base.index("  </worldbody>")]
    head = head.replace("<!-- XLeRobot docked at work table: floor, table, lights and robot, without task objects.\n"
                        "     scripts/build_scene.py adds bucket and tray and writes mjcf/scene.xml (scene to load).",
                        "<!-- XLeRobot docked at work table: lift bucket with both hands and set it in blue tray.\n"
                        "     Generated by scripts/build_scene.py from scene_base.xml: edit those, not this file.\n"
                        "     Run: python -m mujoco.viewer --mjcf=scene.xml")
    bucket, volume = bucket_geoms()
    density = BUCKET_MASS / volume
    body = "\n".join([
        f"    <!-- Blue art tray, fixed; opening {TRAY_OPEN_X * 100:.1f} x {TRAY_OPEN_Y * 100:.1f} cm, {TRAY_H * 100:.0f} cm deep, "
        f"{TRAY_LIP * 100:.0f} cm flat lip. Origin at floor underside -->",
        f'    <body name="target_tray" pos="{TRAY_X:.4f} 0 {TABLE_TOP_Z}">',
        *[f"      {g[:-2]} rgba=\"{TRAY_RGBA}\"/>" for g in tray_geoms()],
        "    </body>",
        "",
        f"    <!-- Orange bucket: {BUCKET_H * 100:.1f} cm tall, {BUCKET_TOP_D * 100:.1f} cm across the top (+{BUCKET_LIP * 1000:.0f} mm lip), "
        f"{BUCKET_BOTTOM_D * 100:.1f} cm across the bottom, {BUCKET_MASS * 1000:.0f} g. Origin at bottom centre -->",
        f'    <body name="bucket" pos="{BUCKET_X:.4f} 0 {TABLE_TOP_Z}">',
        '      <freejoint name="bucket"/>',
        *[f"      {g[:-2]} density=\"{density:.1f}\" rgba=\"{BUCKET_RGBA}\"/>" for g in bucket],
        "    </body>",
        "  </worldbody>",
        "</mujoco>",
        "",
    ])
    return add_rest_keyframe(head + body), density


def add_rest_keyframe(xml: str) -> str:
    """Append a `rest` keyframe: arms at real rest pose (twin.REST_POSE), bucket at its nominal spot, wheels still.
    ROS 2 sim (mujoco_ros2_control, urdf/xlerobot_mujoco.urdf.xacro) starts from it"""
    import mujoco
    import numpy as np
    from twin import TWIN_JOINTS, LeRobotMapping, REST_POSE
    tmp = MJCF / ".build_scene.xml"   # compiled next to xlerobot.xml so include resolves
    tmp.write_text(xml)

    try:
        m = mujoco.MjModel.from_xml_path(str(tmp))
    finally:
        tmp.unlink()

    d = mujoco.MjData(m)
    lo, hi = m.jnt_range[[m.joint(j).id for j in TWIN_JOINTS]].T

    for name, v in zip(TWIN_JOINTS, np.clip(LeRobotMapping().to_twin(np.array(REST_POSE)), lo, hi)):
        d.qpos[m.jnt_qposadr[m.joint(name).id]] = v

    ctrl = [0.0 if "wheel" in m.actuator(i).name else float(d.qpos[m.jnt_qposadr[m.actuator(i).trnid[0]]]) for i in range(m.nu)]
    key = (f'  <keyframe>\n    <key name="rest" qpos="{" ".join(f"{v:.6g}" for v in d.qpos)}"\n'
           f'         ctrl="{" ".join(f"{v:.6g}" for v in ctrl)}"/>\n  </keyframe>\n')
    return xml.replace("</mujoco>\n", key + "</mujoco>\n")


def main():
    xml, density = build()
    (MJCF / "scene.xml").write_text(xml)
    print(f"wrote {MJCF / 'scene.xml'}: bucket density {density:.0f} kg/m3; tray center x {TRAY_X:.4f}")


if __name__ == "__main__":
    main()
