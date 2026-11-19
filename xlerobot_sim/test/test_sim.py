"""Checks for the MuJoCo twin. Needs mujoco + xacro (pip), not ROS:

    MUJOCO_GL=egl python -m pytest -q test/
"""

import importlib.util
import os
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

PKG = Path(__file__).resolve().parents[1]
MJCF = PKG / "mjcf"
ARM_JOINTS = [f"{j}_{s}" for s in "LR" for j in ("Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw")]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, PKG / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def floor_model() -> mujoco.MjModel:
    """The robot alone on a floor (no table), for driving."""
    path = MJCF / ".test_floor.xml"
    path.write_text('<mujoco><include file="xlerobot.xml"/><option timestep="0.002" integrator="implicitfast"/>'
                    '<worldbody><geom name="floor" type="plane" size="0 0 0.05"/></worldbody></mujoco>')
    try:
        return mujoco.MjModel.from_xml_path(str(path))
    finally:
        path.unlink()


def test_generated_model_matches_urdf():
    xml, _ = load_script("build_mjcf").build()
    assert (MJCF / "xlerobot.xml").read_text() == xml, "run scripts/build_mjcf.py"


def test_model_structure():
    m = mujoco.MjModel.from_xml_path(str(MJCF / "scene.xml"))
    actuators = {m.actuator(i).name for i in range(m.nu)}
    assert set(ARM_JOINTS) <= actuators
    assert {"left_wheel_joint", "right_wheel_joint", "head_pan_joint", "head_tilt_joint"} <= actuators
    assert {m.camera(i).name for i in range(m.ncam)} == {"head", "left_wrist", "right_wrist"}
    assert m.joint("base").type == mujoco.mjtJoint.mjJNT_FREE
    assert 12.0 < m.body_subtreemass[m.body("base_footprint").id] < 16.0


def test_ready_pose_is_at_rest():
    m = mujoco.MjModel.from_xml_path(str(MJCF / "scene.xml"))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("ready").id)
    box0 = d.qpos[-7:-4].copy()
    for _ in range(1000):  # 2 s
        mujoco.mj_step(m, d)
    assert np.abs(d.qpos[:3]).max() < 1e-3, "base drifted"
    assert np.linalg.norm(d.qpos[-7:-4] - box0) < 2e-3, "box moved"
    for name in ARM_JOINTS:
        a = m.actuator(name)
        assert abs(d.qpos[m.jnt_qposadr[a.trnid[0]]] - d.ctrl[a.id]) < 0.03, f"{name} does not track"


# Commands the real base can drive: STS3215 wheel speed tops out near 0.3 m/s, so arcs keep the outer wheel there
@pytest.mark.parametrize("forward, turn", [(0.2, 0.0), (-0.3, 0.0), (0.0, 1.0), (0.15, 0.6)])
def test_base_follows_velocity_commands(forward, turn):
    m = floor_model()
    d = mujoco.MjData(m)
    # Wheel speeds the way diff_drive_controller mixes them (measured radius and separation)
    radius, separation = 0.062, 0.505
    d.ctrl[m.actuator("left_wheel_joint").id] = (forward - turn * separation / 2) / radius
    d.ctrl[m.actuator("right_wheel_joint").id] = (forward + turn * separation / 2) / radius
    for _ in range(1500):  # 3 s
        mujoco.mj_step(m, d)
    rot = d.xmat[m.body("base_footprint").id].reshape(3, 3)
    v_body = rot.T @ d.qvel[:3]
    assert v_body[0] == pytest.approx(forward, abs=0.02)
    assert d.qvel[5] == pytest.approx(turn, abs=0.05)
    assert rot[2, 2] > 0.999, "base tipped"


@pytest.mark.skipif(os.environ.get("MUJOCO_GL") not in ("egl", "osmesa") and not os.environ.get("DISPLAY"),
                    reason="needs an OpenGL context (set MUJOCO_GL=egl)")
def test_cameras_render():
    m = mujoco.MjModel.from_xml_path(str(MJCF / "scene.xml"))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("ready").id)
    mujoco.mj_forward(m, d)
    with mujoco.Renderer(m, 240, 320) as renderer:
        for cam in ("head", "left_wrist", "right_wrist"):
            renderer.update_scene(d, camera=cam)
            assert renderer.render().std() > 10, f"{cam} image is blank"


def test_two_handed_lift():
    phases = load_script("scripted_lift").run(verbose=False)
    assert phases["lift"] - phases["start"] > 0.04, "box was not lifted"
    assert abs(phases["hold"] - phases["lift"]) < 0.005, "box slipped while held"
    assert abs(phases["retract"] - phases["start"]) < 0.01, "box not set back down"
