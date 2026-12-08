# xlerobot_sim

MuJoCo twin of 2-wheel XLeRobot, generated from `xlerobot_description`'s URDF. Front is wheel side, with arms facing out over the wheels. The scene docks robot at a work table with orange bucket and blue tray for bimanual bucket-into-tray task. Runs standalone in Python, or under ROS 2 through `ros2_control` (`mujoco_ros2_control`)

## Run

Uses the `lerobot` conda env (MuJoCo 4.0.1 and `xacro` from pip; no ROS needed):

```bash
source ~/anaconda3/etc/profile.d/conda.sh && conda activate lerobot
cd src/xlerobot_sim
python -m mujoco.viewer --mjcf=mjcf/scene_bucket_tray.xml   # interactive
python scripts/record_scripted.py --view                    # watch scripted episodes
```

In the viewer:
- **Rest pose:** left panel, **Simulation → Key**, then **Load key** (`rest`)
- **Drive and move:** right panel, **Control**, one slider per actuator
- **Collision shapes:** key `3` toggles them

## Run with ROS 2 (ros2_control)

Runs in the Jazzy dev container (`docker/`). From the repo root:

```bash
xhost +local:docker                                   # once per login, for MuJoCo and RViz
docker compose -f docker/compose.yaml run --rm dev    # shell in the container, at /ws

# In the container
colcon build --symlink-install
source install/setup.bash
ros2 launch xlerobot_sim sim.launch.py                # MuJoCo window
ros2 launch xlerobot_sim sim.launch.py headless:=true rviz:=true
ros2 launch xlerobot_sim sim.launch.py task:=bucket_tray   # task scene (default bucket_tray)
```

Launch file starts `robot_state_publisher`, MuJoCo with `MujocoSystemInterface` hardware plugin (starting from the `rest` keyframe, on simulated `/clock`), and three controllers:

| Controller | Interface |
| --- | --- |
| `joint_state_broadcaster` | `/joint_states` (arms, wheels) |
| `arms_controller` | Position targets for the 12 arm joints on `/arms_controller/commands` (`std_msgs/Float64MultiArray`, in the order of `xlerobot_hardware/config/controllers.yaml`) |
| `diff_drive_controller` | `/diff_drive_controller/cmd_vel` (`geometry_msgs/TwistStamped`), odometry on `/diff_drive_controller/odom` and the `odom` → `base_footprint` transform. Measured wheel radius and separation |

The head isn't under ros2_control: its servos are disconnected on the robot, and the sim holds it at 0.

```bash
# Second shell in the same container (from the host)
docker exec -it $(docker ps -q --filter name=dev-run | head -1) bash   # newest dev container
source install/setup.bash

# Drive with the keyboard
ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args -p stamped:=true -r cmd_vel:=/diff_drive_controller/cmd_vel

# Arms: both at a pose (Rotation, Pitch, Elbow, Wrist_Pitch, Wrist_Roll, Jaw; left then right)
ros2 topic pub --once /arms_controller/commands std_msgs/msg/Float64MultiArray "{data: [0, 1, 1, 1.2, 0, 0.3, 0, 1, 1, 1.2, 0, 0.3]}"
```

### Drive twin with the robot's topics

`twin_bridge` (started by `sim.launch.py`; `bridge:=false` turns it off) feeds twin the same topics as the real driver: `joint_commands` (`sensor_msgs/JointState`, LeRobot names `left_arm_shoulder_pan` …, radians, grippers 0–1), and `cmd_vel` (`geometry_msgs/Twist`). So leader arms, Foxglove's Teleop panel, or a policy drive the twin unchanged. In a second shell:

```bash
# Leader arms through usual relay, without the real driver (mock_hardware:=true for sine-wave mock leaders)
ros2 launch xlerobot_bringup leader_follower.launch.py use_driver:=false
```

`xlerobot_hardware/config/twin_bridge.yaml` maps LeRobot's joints onto twin: per joint, twin angle = sign × LeRobot angle + offset, and gripper's 0–1 opening onto the jaw angle. The defaults (sign 1, offset 0) assume LeRobot's calibrated zero is the twin's zero pose (arms straight forward); measure the real offsets once the arms are calibrated. `swap_sides: true` if LeRobot's `left_arm` is the robot's right arm. The base stops 0.25 s after the last `cmd_vel`, like the driver.

`urdf/xlerobot_mujoco.urdf.xacro` is the description plus the `<ros2_control>` block; the plugin drives each listed joint through the MJCF actuator with the same name. The plugin bundles MuJoCo 3.12, so the generator writes actuators that MuJoCo 3 can read.

## Sim data pipeline (LeRobot)

Scripted demos -> LeRobot dataset -> policy training -> evaluation in twin, for bucket-into-tray task:

Bucket center 9 cm from table edge (±2 cm, any rotation), blue tray beyond it (lip's near edge 18 cm out, ±1 cm), and bucket has to end up in tray, upright, resting and released. Grippers grip the bucket wall from either side (fixed fin outside, moving fin inside), lift, carry with fingers tilted 15 degrees over tray, release, back to rest.

Numbers from real demos (`scripts/tasks/bucket_tray.py`). The tray-onto-pad task (sims v1–v7) is in git tag `sim-v7-tray`.

**Twin v9 (Dec 3):** two more tasks with the same instruction; `bucket_tray` stays the v8 twin (E2 sim demos, E3 scores and offset sweep used it):

| Task | Bucket | Tray | Scripted success (40 layouts) |
| --- | --- | --- | --- |
| `bucket_tray` (v8) | No handle, 32 g, center 9 cm from table edge | Blue art tray, opening 25.9 × 19.1 × 3 cm | 40/40 |
| `bucket_tray_v9` | Hinged 2 mm wire handle (wire ends in round holes 7.9 cm up, no lug: the wire leaves the wall at 90° for 0.4 cm, turns 90°, straight 3.5 cm, then a half circle bent 53° out of the legs' plane so the widest wire-to-wall gap is 2.35 cm with the handle out at 90°; folds against the wall to 178° on one side, 120° on the other, side at random), two 5.1 × 5.4 cm white logos front and back (pivots on the sides, above the logos' top edges), 43 g, center 10.5 cm from table edge (real demos) | Same | 39/40 |
| `bucket_smalltray` | Same as v9 | Small blue tray, 24.4 × 18.2 × 2.4 cm outside (opening 22.4 × 16.2 cm), color from real head camera | 40/40 |

With the bucket at 9 cm (and a first, flat handle model), 37/40 and 36/40: tilted placements.

In `lerobot` conda env (`--task <name>` picks another task; default `bucket_tray`):

```bash
cd src/xlerobot_sim
python scripts/record_scripted.py --episodes 200 --repo-id local/xlerobot_sim_bucket_tray # --view to watch instead
lerobot-train --dataset.repo_id=local/xlerobot_sim_bucket_tray --policy.type=act ...      # flags: training/README.md
python scripts/eval_policy.py --policy <run>/checkpoints/last/pretrained_model --episodes 20 [--video <folder>] [--view] [--temporal-ensemble 0.01] [--n-action-steps N] [--rename-map JSON]
```

Dataset has real robot's LeRobot features (`xlerobot_2wheels`, degrees, no head): `observation.state` / `action` with 12 arm joints plus `x.vel` / `theta.vel`, and `head`, `left_wrist`, `right_wrist` images at 640 × 480, 30 fps.

So sim and real recordings train together. Twin angles map to LeRobot units through `xlerobot_hardware/config/twin_bridge.yaml`, same mapping as `twin_bridge`. Only episodes where script succeeds are saved. Evaluation uses a different seed range than recording, and only layouts script can reach.

Arguments:
- `--video` saves an MP4 per episode (head camera, with both wrist cameras on the right), named by result
- `--temporal-ensemble 0.01` runs ACT with temporal ensembling: a new chunk every frame, blended with earlier overlapping predictions
- `--n-action-steps N` runs N actions of each chunk before predicting again (default: the checkpoint's, the whole chunk)
- `--rename-map JSON` applies the observation renaming a policy was trained with (`lerobot-train --rename_map`, e.g. SmolVLA's `camera1`–`camera3`)

## Files

| File | Contents |
| --- | --- |
| `mjcf/xlerobot.xml` | Robot model. **Automatically Generated, edits not saved** |
| `mjcf/scene_base.xml` | Floor, work table (1.40 × 0.60 × 0.029 m top, surface at 0.728 m, near edge at x = 0.03 m against cart's top shelf front), lights, robot |
| `mjcf/scene_<task>.xml` | Task scene: `scene_base.xml` + the task's objects + `rest` keyframe. `scene_bucket_tray.xml`: orange bucket (9.7 cm tall, Ø 8.0 → 6.7 cm, 2 mm lip, 32 g until weighed) + blue art tray (opening 25.9 × 19.1 × 3 cm, 1 cm lip), colors matched to real head camera. **Automatically Generated, edits not saved** |
| `scripts/build_mjcf.py` | URDF (xacro) → `mjcf/xlerobot.xml`. Rerun after any URDF change; `--check` reports whether the file is out of date |
| `scripts/build_scene.py` | `scene_base.xml` + a task's objects → `mjcf/scene_<task>.xml` with a `rest` keyframe (`--task`; default every task) |
| `scripts/twin.py` | Twin in LeRobot units: joint mapping, real robot's features, rest pose, appearance randomization, base environment |
| `scripts/twin_ik.py` | IK on the fixed fingertips, for scripted demos |
| `scripts/tasks/` | One module per task, picked by name (`--task`): `INSTRUCTION` (real demos read it too), `objects_xml()`, `Env` (random layouts, success), `Script` (scripted demos, optional). New task: add `tasks/<name>.py`, list it in `tasks/__init__.py`, run `build_scene.py --task <name>` |
| `scripts/tasks/bucket_tray.py` | Bucket into tray: bucket and tray, layouts, success check, scripted two-handed grasp; `Spec` variants V8 (default), V9_LARGE, V9_SMALL |
| `scripts/tasks/bucket_tray_v9.py`, `bucket_smalltray.py` | Twin v9 tasks: v9 bucket into large or small tray (`bucket_tray.py` with V9_LARGE / V9_SMALL) |
| `scripts/record_scripted.py` | Scripted demos → LeRobot dataset |
| `scripts/eval_policy.py` | Runs a trained LeRobot policy in the twin; success rate, optional videos |
| `test/test_sim.py` | Model checks: up to date with URDF and `build_scene.py`; per task: at rest, cameras, scripted demos; driving |
| `urdf/xlerobot_mujoco.urdf.xacro` | Description + `<ros2_control>` block for `mujoco_ros2_control` |
| `launch/sim.launch.py` | The twin under ros2_control |
| `meshes` | Link to `xlerobot_description`'s meshes (the MJCF's mesh folder); made on demand by `scripts/paths.py`, git-ignored |
| `scripts/paths.py` | Finds `xlerobot_description` and `xlerobot_hardware` (`<NAME>_DIR` variable, the workspace around this package, or the ament index) |
| `config/cameras/<camera>.yaml` | Real cameras' intrinsics (ChArUco, `camera/calibrate_camera.py`), used for the twin's cameras |

## What the generator adds to the URDF import

| | |
| --- | --- |
| Base | Free joint (the URDF import bolts the robot to the world) |
| Drive | A velocity servo per wheel, named after its joint (`left_wheel_joint`, `right_wheel_joint`; rad/s, ±4.84 = 0.30 m/s, the `xlerobot_driver` limit; gain 3 N·m per rad/s, torque capped at 3.35 N·m), as `diff_drive_controller` expects. Positive speed drives forward on both sides |
| Arm and head servos | Position control: stiffness 50, critically damped, torque capped at the URDF's 3.35 N·m. Joint friction 0.1 and armature 0.1 come from MuJoCo Menagerie's SO-ARM100 model, via XLeRobot |
| Casters | Made frictionless: a swivel caster rolls freely in any direction |
| Wheel contact | A sphere of the wheel radius instead of the 4 cm cylinder: one contact point, like a tire. The cylinder's two edge contacts scrub when turning (5–15% slower turns) |
| Chassis inertia | The URDF's 0.001 kg·m² for 10 kg is replaced by a 0.40 × 0.46 × 0.70 m box |
| Collisions | Robot geoms collide with the world (floor, table, objects) but not with each other: the URDF's collision shapes overlap at the arm mounts. They're in group 3 (hidden by default) |
| Sites | `gripper_L` / `gripper_R` between the fingertips |

| Camera | Where | Vertical FOV |
| --- | --- | --- |
| `head` | RGB head camera in URDF's `head_camera_link` (3 cm forward, at the lens), fixed 57.5° down (`set_head.py --tilt 55` lands there: fitted to real camera) | 69° |
| `left_wrist`, `right_wrist` | RGB wrist cameras in the URDF's `Left_Arm_Camera` (`_L` arm) / `Right_Arm_Camera` (`_R` arm) frames, looking along the fingers | 69° |

Names match LeRobot's camera keys, so sim and real images line up. Field of view is the real cameras' measured 69° vertical (`RGB_FOVY` in `build_mjcf.py`, measurement in `docs/hardware.md`)

## Joints and units

- **Names:** the URDF's (`Rotation_L` … `Jaw_R`); `_L` is robot's left arm. The `rest` keyframe lists values in model joint order, so regenerate it with `build_scene.py` after model changes
- **Units:** radians. Jaw: −0.37 is closed, positive opens; 0.9 is about 10 cm
- **Zero pose:** at 0 both arms stretch straight forward (pan 0 = facing out over the wheels, which should match LeRobot's calibrated middle). Shoulder, elbow and wrist still need a per-joint offset from LeRobot's calibrated degrees; measure those with the real arms

## Tests

```bash
MUJOCO_GL=egl python -m pytest -q test/
```

Scripts read the URDF and meshes from `xlerobot_description` and the joint map from `xlerobot_hardware` (platform repo): checked out in the same workspace they're found by themselves; elsewhere set `XLEROBOT_DESCRIPTION_DIR` / `XLEROBOT_HARDWARE_DIR` or source ROS

## Installed copy

`colcon build` installs `mjcf/`, `urdf/` and `launch/` to `share/xlerobot_sim`, and links `share/xlerobot_sim/meshes` to installed `xlerobot_description` meshes, so the installed model loads with or without `--merge-install`
