#!/usr/bin/env python3
"""Generate mjcf/xlerobot.xml (MuJoCo model) from xlerobot_description's URDF.

The URDF stays the single source of truth: rerun this after changing the xacro.
Needs only `mujoco` and `xacro` from pip (e.g. the lerobot conda env), no ROS:

    python scripts/build_mjcf.py           # write mjcf/xlerobot.xml
    python scripts/build_mjcf.py --check   # exit 1 if mjcf/xlerobot.xml is out of date with the URDF

On top of MuJoCo's URDF import, this adds what a URDF can't express or gets wrong for simulation:
a free-floating base, motors, cameras, collision groups, caster contact, a realistic chassis inertia, and the soft
gripper's Fin Ray compliance (the URDF's rigid moving finger becomes a sprung, coupled chain).
"""

import argparse
import math
import os
from pathlib import Path
import re
import sys

import mujoco
import numpy as np
import paths
import xacro

PKG = Path(__file__).resolve().parents[1]
XACRO_FILE = paths.package_dir("xlerobot_description") / "urdf" / "xlerobot.urdf.xacro"
DESCRIPTION_MESHES = paths.package_dir("xlerobot_description") / "meshes"
CALIBRATION = PKG / "config" / "cameras"   # the real cameras' intrinsics (tools: calibrate_camera.py)
OUT_FILE = PKG / "mjcf" / "xlerobot.xml"
# Relative to mjcf/: the package's meshes link points to xlerobot_description's meshes, in the source tree and
# when installed
MESHDIR = "../meshes"

ARM_JOINTS = [f"{j}_{side}" for side in ("L", "R")
              for j in ("Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw")]
HEAD_JOINTS = ["head_pan_joint", "head_tilt_joint"]
WHEEL_JOINTS = {"left": "left_wheel_joint", "right": "right_wheel_joint"}

# STS3215 servo, position mode. Gains and joint friction/armature follow XLeRobot's and MuJoCo Menagerie's
# SO-ARM100 model; the torque limit is the URDF's 3.35 N*m (Menagerie/XLeRobot allow 35)
SERVO_KP = 50.0
SERVO_TORQUE = 3.35
SERVO_FRICTIONLOSS = 0.1
SERVO_ARMATURE = 0.1

# Base speed limits match xlerobot_driver (max_linear_speed, max_angular_speed)
MAX_LINEAR = 0.30   # m/s
# Wheel speed servo gain, N*m per rad/s. Stiff: the STS3215 closes its own speed loop in wheel mode
WHEEL_KV = 3.0

# Cameras, named by role to match LeRobot's camera keys (head, left_wrist, right_wrist). RGB_FOVY is the measured
# vertical field of view at 640x480 (focal length ~349 px; no visible distortion over the central image).
# The head camera is fixed (head servos disconnected) at HEAD_TILT degrees down in the URDF's head_camera_link,
# which faces forward; 55 deg centers the grippers at the table.
RGB_FOVY = 69.0
HEAD_TILT = 57.5  # set_head.py --tilt 55 lands ~2.5 deg further down than nominal: fitted to real head camera
                  #   (median of 28 bucket-demo first frames; 55 until tag sim-v7-tray)

# Robot geoms collide with the world (floor, table, objects) but not with each other: the URDF's
# collision shapes overlap at the arm mounts. contype 1 / conaffinity 0 vs. world geoms 1 / 1
ROBOT_CONTYPE, ROBOT_CONAFFINITY = 1, 0
VISUAL_GROUP, COLLISION_GROUP = 2, 3


def load_urdf_spec() -> mujoco.MjSpec:
    # sensors:=false keeps navigation sensor frames (lidar, ZEDs) out of the twin
    urdf = xacro.process_file(str(XACRO_FILE), mappings={"sensors": "false"}).toxml()
    urdf = urdf.replace("package://xlerobot_description/meshes/", "")
    compiler = (f'<mujoco><compiler meshdir="{MESHDIR}" discardvisual="false" fusestatic="false" '
                f'balanceinertia="true"/></mujoco>')
    urdf, n = re.subn(r'(<robot name="xlerobot"[^>]*>)', r"\1" + compiler, urdf, count=1)
    assert n == 1, "robot tag not found"
    return mujoco.MjSpec.from_string(urdf)


def forward_camera_quat(tilt_deg: float) -> list[float]:
    """Quaternion for a MuJoCo camera (looks along -z, +y up) facing +x, pitched down by tilt_deg."""
    t = math.radians(tilt_deg)
    look, up = np.array([math.cos(t), 0, -math.sin(t)]), np.array([math.sin(t), 0, math.cos(t)])
    rot = np.column_stack([np.cross(up, -look), up, -look])
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, rot.flatten())
    return quat.tolist()


def portable_actuators(xml: str, model: mujoco.MjModel) -> str:
    """Rewrite the actuators as <position> / <velocity> with explicit gains.

    MuJoCo 4 writes them as <general input=...>, which MuJoCo 3 (bundled with mujoco_ros2_control) rejects.
    """
    lines = []
    for i in range(model.nu):
        joint = model.joint(model.actuator_trnid[i, 0]).name
        (lo, hi), (flo, fhi) = model.actuator_ctrlrange[i], model.actuator_forcerange[i]
        common = (f'name="{model.actuator(i).name}" joint="{joint}" ctrlrange="{lo:.6g} {hi:.6g}" '
                  f'forcerange="{flo:.6g} {fhi:.6g}"')
        gain, bias = model.actuator_gainprm[i, 0], model.actuator_biasprm[i]
        if bias[1] != 0:  # position servo: force = kp * (ctrl - q) - kv * qdot
            lines.append(f'    <position {common} kp="{gain:.6g}" kv="{-bias[2]:.6g}"/>')
        else:             # velocity servo: force = kv * (ctrl - qdot)
            lines.append(f'    <velocity {common} kv="{gain:.6g}"/>')
    block = "  <actuator>\n" + "\n".join(lines) + "\n  </actuator>"
    xml, n = re.subn(r"  <actuator>.*?</actuator>", lambda _: block, xml, count=1, flags=re.S)
    assert n == 1, "actuator block not found"
    return xml


def body_and_world(spec):
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def build() -> tuple[str, str]:
    paths.ensure_meshes_link()
    """Return the generated MJCF text and a one-line summary."""
    cwd = os.getcwd()
    os.chdir(OUT_FILE.parent)  # MESHDIR is relative to the output directory
    try:
        return _build()
    finally:
        os.chdir(cwd)


def _build() -> tuple[str, str]:
    spec = load_urdf_spec()
    spec.modelname = "xlerobot"
    model, data = body_and_world(spec)

    # Wheel geometry from the URDF: radius from the wheel cylinder, separation from the axle positions.
    wheel_geom = next(g for g in range(model.ngeom)
                      if model.geom_bodyid[g] == model.body("left_wheel").id
                      and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER)
    radius = float(model.geom_size[wheel_geom][0])
    separation = float(abs(data.xpos[model.body("left_wheel").id][1] - data.xpos[model.body("right_wheel").id][1]))
    # Sign that makes a positive joint velocity roll the wheel forward (+x): forward when axis . +y > 0.
    sign = {side: float(np.sign(data.xaxis[model.joint(j).id][1])) for side, j in WHEEL_JOINTS.items()}

    # Geoms: visual vs. collision groups, robot collision filter, casters.
    chassis_id = model.body("chassis").id
    for g, geom in enumerate(spec.geoms):
        if geom.contype == 0 and geom.conaffinity == 0:
            geom.group = VISUAL_GROUP
            continue
        geom.group = COLLISION_GROUP
        geom.contype, geom.conaffinity = ROBOT_CONTYPE, ROBOT_CONAFFINITY
        geom.rgba = [0.5, 0.5, 0.5, 0.4]
        if model.geom_bodyid[g] == chassis_id and geom.type == mujoco.mjtGeom.mjGEOM_SPHERE:
            # Casters: frictionless, since a swivel caster rolls freely in any direction.
            geom.condim = 1
            geom.priority = 1  # otherwise the floor's condim 3 (with friction) wins the contact
            geom.name = "caster_left" if data.geom_xpos[g][1] > 0 else "caster_right"
        if model.body(model.geom_bodyid[g]).name in ("left_wheel", "right_wheel") and \
                geom.type == mujoco.mjtGeom.mjGEOM_CYLINDER:
            # Wheels: one contact point, like a tire's contact patch. A 4 cm cylinder touches the floor at both
            # edges, which scrub against each other when turning and slow the turn by 5-15%
            geom.type = mujoco.mjtGeom.mjGEOM_SPHERE
            geom.size = [radius, 0, 0]

    # Free-floating base. base_footprint is massless in the URDF; give it a token mass so it can carry
    # the free joint (MuJoCo needs mass on moving bodies).
    footprint = spec.body("base_footprint")
    footprint.add_freejoint(name="base")
    footprint.mass = 0.01
    footprint.inertia = [1e-5, 1e-5, 1e-5]
    footprint.explicitinertial = True

    # Chassis: the URDF's 10 kg with 0.001 kg*m^2 is far too small; use a 0.40 x 0.46 x 0.70 m box
    chassis = spec.body("chassis")
    m, (x, y, z) = chassis.mass, (0.40, 0.46, 0.70)
    chassis.fullinertia = [m / 12 * (y**2 + z**2), m / 12 * (x**2 + z**2), m / 12 * (x**2 + y**2), 0, 0, 0]
    chassis.explicitinertial = True

    # Joints and position servos for the arms and the head.
    for name in ARM_JOINTS + HEAD_JOINTS:
        joint = spec.joint(name)
        joint.frictionloss, joint.armature = SERVO_FRICTIONLOSS, SERVO_ARMATURE
        joint.damping = [0.0, 0.0, 0.0]  # the position servo supplies the damping (dampratio)
        act = spec.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        act.set_to_position(kp=SERVO_KP, dampratio=1.0, inheritrange=1.0)
        act.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        act.forcerange = [-SERVO_TORQUE, SERVO_TORQUE]

    for name in WHEEL_JOINTS.values():
        joint = spec.joint(name)
        joint.frictionloss, joint.armature = 0.0, 0.01
        joint.damping = [0.01, 0.0, 0.0]

    # Base: one velocity servo per wheel, named after its joint, as ros2_control's diff_drive_controller expects.
    # It assumes a positive wheel speed drives forward on both sides
    if sign != {"left": 1.0, "right": 1.0}:
        raise RuntimeError(f"wheel joint axes must point +y so positive speed drives forward: {sign}")
    for name in WHEEL_JOINTS.values():
        act = spec.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        act.set_to_velocity(kv=WHEEL_KV)
        act.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
        act.ctrlrange = [-MAX_LINEAR / radius, MAX_LINEAR / radius]
        act.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        act.forcerange = [-SERVO_TORQUE, SERVO_TORQUE]

    # Cameras. MuJoCo cameras look along -z with +y up
    # 3 cm forward of head_camera_link: the lens sits at the front of the camera housing mesh.
    head = spec.body("head_camera_link").add_camera(name="head", pos=[0.03, 0, 0], quat=forward_camera_quat(HEAD_TILT),
                                                    fovy=RGB_FOVY)
    camera_intrinsics(head, "head")
    for body, cam in (("Left_Arm_Camera", "left_wrist"), ("Right_Arm_Camera", "right_wrist")):
        camera = spec.body(body).add_camera(name=cam, pos=WRIST_CAMERA_POS, quat=WRIST_CAMERA_QUAT, fovy=RGB_FOVY)
        camera_intrinsics(camera, cam)

    # Grasp point between the fingertips (2 cm back from the tips), named after the URDF chain
    for body, site in (("Fixed_Jaw", "gripper_L"), ("Fixed_Jaw_2", "gripper_R")):
        spec.body(body).add_site(name=site, pos=GRIPPER_SITE_POS, size=[0.008, 0, 0], rgba=[1, 0.2, 0.2, 0.8],
                                 group=COLLISION_GROUP)

    add_fin_ray_chain(spec)

    model = spec.compile()
    xml = portable_actuators(spec.to_xml(), model)
    header = (f"<!-- Generated by xlerobot_sim/scripts/build_mjcf.py from xlerobot_description/urdf/"
              f"xlerobot.urdf.xacro. Do not edit; rerun the script.\n"
              f"     Wheel radius {radius:.3f} m, separation {separation:.3f} m (from the URDF). -->\n")
    summary = f"wheel radius {radius:.3f} m, separation {separation:.3f} m, wheel signs {sign}"
    return header + xml, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate mjcf/xlerobot.xml from the URDF.")
    parser.add_argument("--check", action="store_true", help="only check that the file is up to date")
    args = parser.parse_args()
    xml, summary = build()
    rel = OUT_FILE.relative_to(PKG.parent.parent)
    if args.check:
        current = OUT_FILE.read_text() if OUT_FILE.exists() else ""
        if current != xml:
            sys.exit(f"{rel} is out of date with the URDF: run scripts/build_mjcf.py")
        print(f"{rel} is up to date")
        return
    OUT_FILE.write_text(xml)
    print(f"wrote {rel}: {summary}")


# Fin Ray moving finger (XLeRobot soft gripper).
#   A rigid finger only touches a box's top edge and wedges it down,
#   real TPU finger curls around the box
# Twin: moving finger (soft_fin_finger.stl as the URDF places it on the moving jaw)
#   is cut into FIN_SEGMENTS piece on hinges along its contact face
#   (segment meshes are built here and embedded in the MJCF)
#   The base hinge yields away from the object against a spring,
#       outer hinges curl toward it, coupled to the base (angle = -FIN_CURL * base angle):
#       the Fin Ray effect
# Tuned on scripted lift of the real box (42.6 x 6 x 6 cm):
#   stable for curl 0.6-0.85 and stiffness 0.25-0.4 (creep 0.05-0.2 cm, tilt < 3 deg),
#   a plain sprung chain or a single hinge lets the box go
FIN_BASE_STIFFNESS = 0.4   # N*m/rad
FIN_BASE_RANGE = 1.6       # rad, how far the base hinge can yield
FIN_PRELOAD = 0.1          # rad, spring pre-bend against the stop so the finger rests straight
FIN_CURL = 0.7
FIN_SEGMENT_MASS = 0.004   # kg (TPU finger ~12 g)
FIN_SEGMENTS = 3
FINGER_MESH = "soft_fin_finger"


def load_stl(path: Path) -> np.ndarray:
    """Triangles (n, 3, 3) of a binary or ASCII STL."""
    data = path.read_bytes()
    if data[:5] == b"solid" and b"facet" in data[:400]:
        v = [list(map(float, line.split()[1:4])) for line in data.decode(errors="ignore").splitlines()
             if line.strip().startswith("vertex")]
        return np.array(v).reshape(-1, 3, 3)
    n = int.from_bytes(data[80:84], "little")
    rec = np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")])
    return np.frombuffer(data[84:84 + n * 50], dtype=rec)["v"].reshape(-1, 3, 3).astype(float)


def moving_fin_chain(tri: np.ndarray, n: int = FIN_SEGMENTS) -> tuple[list[tuple[np.ndarray, np.ndarray]], float]:
    """Cut moving finger (Moving_Jaw frame) into n pieces along its length.

    Returns [(triangles, pivot)] from base to tip,
        where pivot is the piece's base end on the flat contact face (z = 0),
        and hinge axis sign (along the jaw's z) for which a positive angle bends the piece away from a grasped object
    """
    v = tri.reshape(-1, 3)
    r = np.linalg.norm(v[:, :2], axis=1)                                   # distance from the jaw hinge
    base, tip = v[r < r.min() + 0.004].mean(0), v[r > r.max() - 0.003].mean(0)
    u = (tip - base)[:2]
    length = float(np.linalg.norm(u))
    u /= length
    perp = np.array([-u[1], u[0]])                                         # z x u
    w = (v[:, :2] - base[:2]) @ perp
    s = (v[:, :2] - base[:2]) @ u
    face_sign = 1.0 if w[s > length - 0.004].mean() > w.mean() else -1.0  # the thin tip lies on the flat contact face
    w_face = w.max() if face_sign > 0 else w.min()
    sc = (tri.mean(1)[:, :2] - base[:2]) @ u
    cuts = np.linspace(0.0, length, n + 1)
    pieces = []
    for k in range(n):
        lo = -np.inf if k == 0 else cuts[k]
        hi = np.inf if k == n - 1 else cuts[k + 1]
        pivot = np.r_[base[:2] + cuts[k] * u + w_face * perp, 0.0]
        pieces.append((tri[(sc >= lo) & (sc < hi)], pivot))
    return pieces, face_sign


def add_fin_ray_chain(spec: mujoco.MjSpec) -> None:
    """Replace each moving finger's rigid geoms by the sprung, coupled segment chain."""
    finger = load_stl(DESCRIPTION_MESHES / f"{FINGER_MESH}.stl")
    pieces = None
    for jaw in ("Moving_Jaw", "Moving_Jaw_2"):
        body = spec.body(jaw)
        rigid = [g for g in body.geoms if g.meshname == FINGER_MESH]
        if len(rigid) != 2:
            raise RuntimeError(f"{jaw}: expected the {FINGER_MESH} visual + collision geoms, found {len(rigid)}")
        if pieces is None:  # finger in the jaw frame, as the URDF origin places it (same on both arms)
            rot = np.zeros(9)
            mujoco.mju_quat2Mat(rot, np.asarray(rigid[0].quat, dtype=float))
            placed = finger @ rot.reshape(3, 3).T + np.asarray(rigid[0].pos, dtype=float)
            pieces, axis_sign = moving_fin_chain(placed)
            for k, (t, _) in enumerate(pieces):
                mesh = spec.add_mesh(name=f"Fin_Ray_moving_seg{k}")
                mesh.uservert = t.reshape(-1).tolist()
                mesh.userface = list(range(t.shape[0] * 3))
        parent, prev = body, np.zeros(3)
        for k, (_, pivot) in enumerate(pieces):
            seg = parent.add_body(name=f"{jaw}_fin{k}", pos=pivot - prev, mass=FIN_SEGMENT_MASS,
                                  inertia=[5e-7, 5e-7, 5e-7], explicitinertial=True)
            joint = seg.add_joint(name=f"{jaw}_fin{k}", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, axis_sign],
                                  limited=mujoco.mjtLimited.mjLIMITED_TRUE, damping=[0.02, 0.0, 0.0], armature=0.0005)
            if k == 0:
                joint.range = [0.0, FIN_BASE_RANGE]
                joint.stiffness, joint.springref = [FIN_BASE_STIFFNESS, 0.0, 0.0], -FIN_PRELOAD
            else:
                joint.range = [-FIN_CURL * FIN_BASE_RANGE, 0.05]
                eq = spec.add_equality(name=f"{jaw}_fin{k}_curl", type=mujoco.mjtEq.mjEQ_JOINT,
                                       objtype=mujoco.mjtObj.mjOBJ_JOINT, name1=f"{jaw}_fin{k}", name2=f"{jaw}_fin0")
                eq.data[0:5] = [0.0, -FIN_CURL, 0.0, 0.0, 0.0]
            for src in rigid:  # same visual / collision settings as the rigid finger
                g = seg.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"Fin_Ray_moving_seg{k}", pos=-pivot)
                g.group, g.rgba, g.contype, g.conaffinity = src.group, src.rgba, src.contype, src.conaffinity
                g.condim, g.friction, g.material = src.condim, src.friction, src.material
            parent, prev = seg, pivot
        for g in rigid:
            spec.delete(g)


# Wrist camera pose in URDF's *_Arm_Camera frames, same for both arms (identical grippers and screwed mounts)
# Fitted with calibrated intrinsics to real closed-gripper wrist images:
#   fin silhouette IoU 0.65 / 0.69 (rest is the fins' inner walls, dark in real images)
WRIST_CAMERA_POS = [0.0027, 0.01476, 0.00722]
WRIST_CAMERA_QUAT = [0.629597, -0.215208, -0.736814, -0.119997]


def camera_intrinsics(cam, name: str) -> None:
    """Calibrated pinhole intrinsics (config/cameras/<name>.yaml, ChArUco, 640x480) on a MuJoCo camera.
    MuJoCo renders optical axis at the image centre minus principal, so principal = centre - (cx, cy) (OpenCV)"""
    import yaml
    calib = yaml.safe_load((CALIBRATION / f"{name}.yaml").read_text())
    k = calib["camera_matrix"]["data"]
    w, h = calib["image_width"], calib["image_height"]
    cam.resolution = [w, h]
    cam.sensor_size = [w * 6e-6, h * 6e-6]  # nominal pixel pitch: only ratios matter for rendering
    cam.focal_pixel = [k[0], k[4]]
    cam.principal_pixel = [w / 2 - k[2], h / 2 - k[5]]


# Between fingertips in the Fixed_Jaw frames (from jaw meshes at zero pose)
GRIPPER_SITE_POS = [-0.007, -0.087, 0.0]

if __name__ == "__main__":
    main()
