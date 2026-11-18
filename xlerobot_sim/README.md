# xlerobot_sim

MuJoCo twin of the 2-wheel XLeRobot, generated from `xlerobot_description`'s URDF. The front is the wheel side, with the arms facing out over the wheels. The scene docks the robot at a work table with a box for the two-handed hold-and-place task.

## Run

Uses the `lerobot` conda env (MuJoCo 4.0.1 and `xacro` from pip; no ROS needed):

```bash
source ~/anaconda3/etc/profile.d/conda.sh && conda activate lerobot
cd src/xlerobot_sim
python -m mujoco.viewer --mjcf=mjcf/scene.xml   # interactive
python scripts/scripted_lift.py --view          # watch the scripted two-handed lift
```

In the viewer:
- **Ready pose:** left panel, **Simulation → Key**, then **Load key** (`ready`)
- **Drive and move:** right panel, **Control**, one slider per actuator
- **Collision shapes:** key `3` toggles them

## Files

| File | Contents |
| --- | --- |
| `mjcf/xlerobot.xml` | Robot model. **Generated; don't edit.** |
| `mjcf/scene.xml` | Floor, work table (1.40 × 0.60 m top, surface at 0.732 m, near edge at x = 0.03 m against the cart's top-tray front), 24 × 4 × 6 cm box at x = 0.19 m, `ready` keyframe |
| `scripts/build_mjcf.py` | URDF (xacro) → `mjcf/xlerobot.xml`. Rerun after any URDF change; `--check` reports whether the file is out of date |
| `scripts/scripted_lift.py` | Scripted two-handed grasp, lift, hold and set-down (IK on the fixed fingertips). `--write-ready` re-solves the scene's `ready` keyframe, by joint name, after model or scene changes |
| `test/test_sim.py` | Model checks: up to date with the URDF, at rest, driving, cameras, lift |

## What the generator adds to the URDF import

| | |
| --- | --- |
| Base | Free joint (the URDF import bolts the robot to the world) |
| Drive | `base_forward` (m/s, ±0.30) and `base_turn` (rad/s, ±1.57): velocity servos on two wheel tendons, so commands are in `cmd_vel` units. Limits match `xlerobot_driver`. LeRobot's `theta.vel` is in deg/s |
| Arm and head servos | Position control: stiffness 50, critically damped, torque capped at the URDF's 3.35 N·m. Joint friction 0.1 and armature 0.1 come from MuJoCo Menagerie's SO-ARM100 model, via XLeRobot |
| Casters | Made frictionless: a swivel caster rolls freely in any direction |
| Chassis inertia | The URDF's 0.001 kg·m² for 10 kg is replaced by a 0.40 × 0.46 × 0.70 m box |
| Collisions | Robot geoms collide with the world (floor, table, objects) but not with each other: the URDF's collision shapes overlap at the arm mounts. They're in group 3 (hidden by default) |
| Sites | `gripper_L` / `gripper_R` between the fingertips |
| Cameras | See below |

| Camera | Where | Vertical FOV |
| --- | --- | --- |
| `head` | RGB head camera in the URDF's `head_camera_link` (3 cm forward, at the lens), fixed 55° down | 70° (placeholder) |
| `left_wrist`, `right_wrist` | RGB wrist cameras in the URDF's `Left_Arm_Camera` (`_L` arm) / `Right_Arm_Camera` (`_R` arm) frames, looking along the fingers | 70° (placeholder) |

The names match LeRobot's camera keys, so sim and real images line up. The field of view is a placeholder: set `RGB_FOVY` in `build_mjcf.py` once it's measured (`docs/hardware.md`).

## Joints and units

- **Names:** the URDF's (`Rotation_L` … `Jaw_R`); `_L` is the robot's left arm. The keyframe lists values in model joint order, so regenerate it with `scripted_lift.py --write-ready` after model changes
- **Units:** radians. Jaw: −0.37 is closed, positive opens; 0.9 is about 10 cm
- **Zero pose:** at 0 both arms stretch straight forward (pan 0 = facing out over the wheels, which should match LeRobot's calibrated middle). Shoulder, elbow and wrist still need a per-joint offset from LeRobot's calibrated degrees; measure those with the real arms

## Tests

```bash
MUJOCO_GL=egl python -m pytest -q test/
```

## Installed copy

`colcon build` installs `mjcf/` to `share/xlerobot_sim`. Its mesh path (`../../xlerobot_description/meshes`) resolves only with `--merge-install`; otherwise load the model from the source tree.

## Next

- Drive the twin from the leader arms (LeRobot degrees → twin radians, with offsets measured on hardware)
- `mujoco_ros2_control`, so the ROS 2 stack runs unchanged against the twin
- Lidar and IMU once they're in the URDF
