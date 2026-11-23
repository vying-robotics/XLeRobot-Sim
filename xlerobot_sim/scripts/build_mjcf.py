#!/usr/bin/env python3
"""Generate mjcf/xlerobot.xml (MuJoCo model) from xlerobot_description's URDF.

The URDF stays the single source of truth: rerun this after changing the xacro.
Needs only `mujoco` and `xacro` from pip (e.g. the lerobot conda env), no ROS:

    python scripts/build_mjcf.py           # write mjcf/xlerobot.xml
    python scripts/build_mjcf.py --check   # exit 1 if mjcf/xlerobot.xml is out of date with the URDF

On top of MuJoCo's URDF import, this adds what a URDF can't express or gets wrong for simulation:
a free-floating base, motors, cameras, collision groups, caster contact and a realistic chassis inertia.
"""

import argparse
import math
import os
import re
import sys
from pathlib import Path

import mujoco
import numpy as np
import xacro

PKG = Path(__file__).resolve().parents[1]
XACRO_FILE = PKG.parent / "xlerobot_description" / "urdf" / "xlerobot.urdf.xacro"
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
# vertical field of view at 640x480 (focal length ~349 px; no visible distortion over the central image). The head camera is fixed (head servos disconnected) at HEAD_TILT
# degrees down in the URDF's head_camera_link, which faces forward; 55 deg centers the grippers at the table.
RGB_FOVY = 69.0
HEAD_TILT = 55.0

# Robot geoms collide with the world (floor, table, objects) but not with each other: the URDF's
# collision shapes overlap at the arm mounts. contype 1 / conaffinity 0 vs. world geoms 1 / 1
ROBOT_CONTYPE, ROBOT_CONAFFINITY = 1, 0
VISUAL_GROUP, COLLISION_GROUP = 2, 3


def load_urdf_spec() -> mujoco.MjSpec:
    urdf = xacro.process_file(str(XACRO_FILE)).toxml()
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
    spec.body("head_camera_link").add_camera(name="head", pos=[0.03, 0, 0], quat=forward_camera_quat(HEAD_TILT),
                                             fovy=RGB_FOVY)
    for body, cam in (("Left_Arm_Camera", "left_wrist"), ("Right_Arm_Camera", "right_wrist")):
        spec.body(body).add_camera(name=cam, quat=WRIST_CAMERA_QUAT, fovy=RGB_FOVY)

    # Grasp point between the fingertips (2 cm back from the tips), named after the URDF chain
    for body, site in (("Fixed_Jaw", "gripper_L"), ("Fixed_Jaw_2", "gripper_R")):
        spec.body(body).add_site(name=site, pos=GRIPPER_SITE_POS, size=[0.008, 0, 0], rgba=[1, 0.2, 0.2, 0.8],
                                 group=COLLISION_GROUP)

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


# Wrist camera orientation in the URDF's *_Arm_Camera frames: 
#   looks along the fingers (frame +x), 
#   image up away from jaw (the side camera is mounted on), 
#   then pitched WRIST_CAMERA_TILT degrees toward the jaws.
# Tilt is matched to real wrist cameras (fixed mounts): with twin at the real arm pose,
#   closed jaws' tip sits ~2/3 down the image in both (0 deg put it at the bottom edge). 
# Same for both arms
WRIST_CAMERA_TILT = 20.0
_t = math.radians(-WRIST_CAMERA_TILT) / 2
WRIST_CAMERA_QUAT = (lambda q: (q / np.linalg.norm(q)).tolist())(np.array([
    math.sqrt(0.5) * math.cos(_t), math.sqrt(0.5) * math.sin(_t), -math.sqrt(0.5) * math.cos(_t), math.sqrt(0.5) * math.sin(_t)]))
# Between the fingertips in the Fixed_Jaw frames (from the jaw meshes at zero pose).
GRIPPER_SITE_POS = [-0.007, -0.087, 0.0]

if __name__ == "__main__":
    main()
