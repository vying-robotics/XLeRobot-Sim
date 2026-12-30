# xlerobot-sim

MuJoCo twin of the 2-wheel XLeRobot, generated from [xlerobot-ros2](https://github.com/vying-robotics/xlerobot-ros2)'s URDF.
It has table scenes per task, with head and wrist cameras matched to the real ones (`config/cameras/`). It records
scripted two-handed demos as LeRobot datasets and evaluates trained policies. It runs standalone in Python, or under
ros2_control (`mujoco_ros2_control`) with the same controllers as the real robot.

**Needs xlerobot-ros2:**
- `xlerobot_description`, for the URDF and meshes;
- `xlerobot_hardware`, for the controllers, the joint map and the twin bridge.

The scripts find these packages in this order (`scripts/paths.py`):
1. a `<NAME>_DIR` environment variable, such as `XLEROBOT_DESCRIPTION_DIR`;
2. the workspace around this repo;
3. the ament index.

| Path (in `xlerobot_sim/`) | Contents |
| --- | --- |
| `scripts/build_mjcf.py` | URDF → MJCF (`mjcf/xlerobot.xml`), cameras placed as on the robot |
| `scripts/tasks/` | Task registry: `bucket_tray` (v8), `bucket_tray_v9` (handle, logos, 43 g), `bucket_smalltray`. Each task has scene objects, an environment, a scripted demo and its `INSTRUCTION` |
| `scripts/build_scene.py` | Task scene → `mjcf/scene_<task>.xml` |
| `scripts/record_scripted.py`, `scripts/eval_policy.py` | Scripted demos → LeRobot dataset; a policy's success rate in the twin |
| `scripts/twin.py`, `scripts/twin_ik.py` | The twin as a Python environment; IK for scripted motions |
| `launch/sim.launch.py` | Twin under ros2_control |
| `test/test_sim.py` | Scene and environment tests (`pytest`) |

The bucket tasks belong to the butler project, but they stay here: their scenes include the base scene and meshes by
relative path.

Commands and details: [`xlerobot_sim/README.md`](xlerobot_sim/README.md).

## Build

In a colcon workspace with xlerobot-ros2 (or xlerobot-butler's `butler.repos`, which brings both):

```bash
cd ~/xlerobot_ws/src
git clone https://github.com/vying-robotics/xlerobot-ros2.git
git clone https://github.com/vying-robotics/xlerobot-sim.git
cd ~/xlerobot_ws && colcon build --symlink-install
```

Standalone scripts run in a Python environment with LeRobot 0.7 and MuJoCo, such as the `lerobot` conda env. They
don't need ROS when the platform repo is checked out next to this one.
