"""Checks for MuJoCo twin. Needs mujoco + xacro (pip), not ROS:.

    MUJOCO_GL=egl python -m pytest -q test/
"""

import importlib.util
import os
from pathlib import Path
import sys

import mujoco
import numpy as np
import pytest

PKG = Path(__file__).resolve().parents[1]
MJCF = PKG / "mjcf"
sys.path.insert(0, str(PKG / "scripts"))   # scripts import each other by name
ARM_JOINTS = [f"{j}_{s}" for s in "LR" for j in ("Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw")]

import tasks  # noqa: E402  (scripts/tasks)

TASKS = tasks.NAMES
SCRIPTED = [n for n in TASKS if hasattr(tasks.load(n), "Script")]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, PKG / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


load_script("paths").ensure_meshes_link()   # MJCF loads ../meshes (link to xlerobot_description's)


def floor_model() -> mujoco.MjModel:
    """Build robot alone on a floor (no table), for driving."""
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


@pytest.mark.parametrize("name", TASKS)
def test_scene_matches_builder(name):
    built = load_script("build_scene").build(name)
    assert tasks.load(name).SCENE.read_text() == built, f"run scripts/build_scene.py --task {name}"


@pytest.mark.parametrize("name", TASKS)
def test_model_structure(name):
    m = mujoco.MjModel.from_xml_path(str(tasks.load(name).SCENE))
    actuators = {m.actuator(i).name for i in range(m.nu)}
    assert set(ARM_JOINTS) <= actuators
    assert {"left_wheel_joint", "right_wheel_joint", "head_pan_joint", "head_tilt_joint"} <= actuators
    assert {m.camera(i).name for i in range(m.ncam)} == {"head", "left_wrist", "right_wrist"}
    assert m.joint("base").type == mujoco.mjtJoint.mjJNT_FREE
    assert 12.0 < m.body_subtreemass[m.body("base_footprint").id] < 16.0


def test_bucket_tray_objects():
    m = mujoco.MjModel.from_xml_path(str(tasks.load("bucket_tray").SCENE))
    assert 0.02 < m.body_mass[m.body("bucket").id] < 0.05
    assert m.body("target_tray").jntnum == 0, "tray is fixed in scene"


@pytest.mark.parametrize("name", TASKS)
def test_rest_pose_holds(name):
    env = tasks.load(name).Env(render=False)
    env.reset(np.random.default_rng(0))
    m, d = env.m, env.d
    free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE and m.joint(j).name != "base"]
    objects0 = {j: d.qpos[m.jnt_qposadr[j]:m.jnt_qposadr[j] + 3].copy() for j in free}

    for _ in range(1000):  # 2 s
        mujoco.mj_step(m, d)
    assert np.abs(d.qpos[:3]).max() < 1e-3, "base drifted"

    for j, p0 in objects0.items():
        assert np.linalg.norm(d.qpos[m.jnt_qposadr[j]:m.jnt_qposadr[j] + 3] - p0) < 2e-3, f"{m.joint(j).name} moved"

    for name in ARM_JOINTS:
        a = env.m.actuator(name)
        assert abs(env.d.qpos[env.m.jnt_qposadr[a.trnid[0]]] - env.d.ctrl[a.id]) < 0.03, f"{name} does not track"


# Commands real base can drive: STS3215 wheel speed tops out near 0.3 m/s, so arcs keep outer wheel there
@pytest.mark.parametrize("forward, turn", [(0.2, 0.0), (-0.3, 0.0), (0.0, 1.0), (0.15, 0.6)])
def test_base_follows_velocity_commands(forward, turn):
    m = floor_model()
    d = mujoco.MjData(m)
    # Wheel speeds the way diff_drive_controller mixes them (measured radius and separation)
    radius, separation = 0.062, 0.51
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
@pytest.mark.parametrize("name", TASKS)
def test_cameras_render(name):
    env = tasks.load(name).Env(render=True)
    env.reset(np.random.default_rng(0))
    for cam, image in env.images().items():
        assert image.std() > 10, f"{cam} image is blank"


@pytest.mark.parametrize("name", SCRIPTED)
def test_scripted_demos(name):
    """A task's scripted demo succeeds (bucket_tray ~90 % overall; this seed's 4 episodes all do)."""
    task, rec = tasks.load(name), load_script("record_scripted")
    env = task.Env(render=False)
    script, rng = task.Script(env), np.random.default_rng(11)
    results = [rec.run_episode(env, script, rng, lambda: None)[0] for _ in range(4)]
    assert sum(results) >= 3, f"scripted episodes: {results}"
