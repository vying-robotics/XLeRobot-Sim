# Bimanual XLeRobot

2-wheel XLeRobot project that drives to a work table with Nav2. Then, one arm holds a container open while the other places an object inside, using vision-language-action (VLA) policies (ACT, SmolVLA, GR00T N1.7, π0.5, MolmoAct2) on a ROS2 stack

## Layout

This repository is also the colcon workspace. Packages live in `src/`.

| Path | Contents |
| --- | --- |
| `src/xlerobot_description` | URDF/xacro with cameras; **ros2_control** |
| `src/xlerobot_bringup` | Launch files and configs: `leader_follower.launch.py`, `joy_teleop.launch.py` (driver + teleop) |
| `src/xlerobot_driver` | ROS 2 driver owning both servo boards through LeRobot: `joint_states`, `joint_commands`, `joint_trajectory`, `cmd_vel` (adapted from [XLeRobot-ROS2](https://github.com/Raibek885/XLeRobot-ROS2)) |
| `src/xlerobot_navigation` | Odometry, mapping, Nav2 configuration |
| `src/xlerobot_ui` | Operator UI: Foxglove bridge launch + layout (map, cameras, teleop, skill buttons) |
| `src/xlerobot_sim` | MuJoCo twin generated from the URDF: work table with a box, head and wrist cameras, scripted two-handed lift. Runs standalone in Python or under **ros2_control** (`mujoco_ros2_control`: `sim.launch.py`, arm and diff-drive controllers) |
| `src/xlerobot_teleop` | `leader_arms_publisher` (SO-101 leaders → `leader/joint_states`), `leader_follower` relay, `joy_teleop` gamepad control, `trajectory_macro` |
| `src/xlerobot_policy` | Policy node: runs trained models, sends joint commands |
| `src/xlerobot_tasks` | Task sequencer: navigate, dock, hold and place |
| `training/` | LeRobot training, twin evaluation, real-robot rollout, and policy serving scripts (not ROS package) |
| `tools/` | Robot setup tools (LeRobot, not ROS): `read_joints.py` (live joint angles, twin offsets), `calibrate_head.py`, `set_head.py`, `focus_camera.py`, `power_check.py` (servo current and voltage per board) |
| `hardware/` | This robot's udev rules and LeRobot calibration (see its README before using them on another robot) |
| `docs/` | Hardware notes and setup guides |
| `docker/` | Jazzy dev container for the workstation |

## Software

Both machines run **ROS 2 Jazzy**, so packages and messages match everywhere.

| Machine | OS | ROS 2 | How |
| --- | --- | --- | --- |
| Jetson AGX (robot) | JetPack 7.2 (Ubuntu 24.04) | Jazzy | Native apt packages |
| Workstation (RTX 5090) | Ubuntu 26.04 | Jazzy | Docker dev container (`docker/`) |

Jazzy is the version with ready-built packages for this project's stack (Nav2, slam_toolbox, robot_localization, ros2_control, foxglove_bridge) on the Jetson's Ubuntu 24.04. Training GR00T runs natively on the workstation and does not depend on ROS.

## Build

### Robot software (Jetson)

Installed outside this repo (rosdep can't install these):

| Piece | Version | Used for |
| --- | --- | --- |
| JetPack | 7.2.0 (L4T 39.2.0), apt-pinned: 7.2.x upgrades pull in a newer CUDA / TensorRT | OS, CUDA 13.2 |
| PyTorch | 2.14.1 + torchvision 0.29.1, `cu132` wheel index | policies on the GPU |
| LeRobot | 0.7.0 (`dataset,feetech,smolvla,deepdiff-dep` extras) in system Python, + XLeRobot plugins (fork branch `bimanual-fixes`, see `training/README.md`) installed editable (`pip install --user --break-system-packages -e`), so a `git pull` of fork takes effect. 2-wheel driver needs the fork's command hold (commit `cdbfcd4`) for `INFERENCE=remote` | arms, recording, policies |
| ZED Link Duo driver | 1.5.0 for L4T 39.2.0 | GMSL2 capture card |
| ZED SDK | 5.6.0 for L4T 39.2 (skip its Python packages: keeps numpy 2.2.6) | ZED X Mini cameras |
| zed-ros2-wrapper | commit `37ec24d`, own workspace, Release build | ZED ROS 2 topics |
| sllidar_ros2 | commit `3430009`, own workspace | RPLIDAR A2M12 |
| foxglove-sdk | 0.25 (`pip`) | live view while recording (`record_real.sh --display_mode=foxglove`) |
| eclipse-zenoh, msgpack | 1.10.2, 1.2.4 (`pip`; LeRobot's `remote` extra) | policies served from workstation GPU (`rollout_real.sh` with `INFERENCE=remote`) |

Everything else (Nav2, docking, AprilTag, twist_mux, foxglove_bridge, ...) comes from the packages' `package.xml` through rosdep.
Source order: `/opt/ros/jazzy`, the sllidar and ZED workspaces, then this repo.

```bash
source /opt/ros/jazzy/setup.bash
cd xlerobot-bimanual
rosdep install --from-paths src --ignore-src -y
colcon build --symlink-install
source install/setup.bash
```

On the workstation (Jazzy in Docker). Inside the container, this repo folder appears as `/ws`. It is the same folder, not a copy: edits and build output show up on both sides.

```bash
cd xlerobot-bimanual
xhost +local:docker                                   # once per login, for RViz
docker compose -f docker/compose.yaml run --rm dev    # builds image on first run
colcon build --symlink-install                        # inside container
```

## Hardware

- XLeRobot with 2-wheel differential-drive base and two SO-101 follower arms
- Cameras: RGB head camera and two RGB wrist cameras
- Compute: Jetson AGX on the robot; RTX 5090 workstation for training

Hardware notes: [`docs/hardware.md`](docs/hardware.md).
