#!/usr/bin/env python3
"""Drive the MuJoCo twin with the real robot's command topics.

    joint_commands (sensor_msgs/JointState; xlerobot_driver names and units) -> /arms_controller/commands
    cmd_vel (geometry_msgs/Twist, as the driver takes it)                     -> /diff_drive_controller/cmd_vel

So leader arms (leader_arms_publisher -> leader_follower), Foxglove teleop, or a policy drive the twin unchanged.
On real robot with ros2_control plugin it is the driver adapter
    (hardware:=ros2_control in robot.launch.py and leader_follower.launch.py):
        bridge_base:=false (twist_mux's cmd_vel already reaches diff_drive_controller through
xlerobot_hardware's twist_stamper), and driver_state:=true publishes driver's state topics back at state_rate
    (30 Hz, as skill runner's driver), so policy process sees exactly driver's topics and rates:
    urdf_joint_states_topic (URDF names, ros2_control) -> joint_states (xlerobot_driver names and units)
    odom_topic (diff_drive_controller)                 -> base_velocity (geometry_msgs/TwistStamped in base_link)
Per-joint signs and offsets map LeRobot's calibrated zero onto the URDF zero; set them from the real arms
(config/twin_bridge.yaml).
"""

import time

import rclpy
from geometry_msgs.msg import Twist, TwistStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

MOTORS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
URDF_JOINTS = ("Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw")
CHAINS = (("left", "L"), ("right", "R"))  # LeRobot arm -> URDF chain (_L is the robot's left arm)


class TwinBridge(Node):
    def __init__(self) -> None:
        super().__init__("twin_bridge")
        self.declare_parameter("joint_command_topic", "joint_commands")
        self.declare_parameter("cmd_vel_topic", "cmd_vel")
        self.declare_parameter("arms_command_topic", "/arms_controller/commands")
        self.declare_parameter("base_command_topic", "/diff_drive_controller/cmd_vel")
        self.declare_parameter("base_frame", "base_footprint")
        self.declare_parameter("swap_sides", False)
        self.declare_parameter("bridge_base", True)  # false: arms only (real robot, ros2_control)
        self.declare_parameter("driver_state", False)  # true: publish driver-style joint_states + base_velocity
        self.declare_parameter("odom_topic", "/odom")
        self.declare_parameter("base_velocity_topic", "base_velocity")
        self.declare_parameter("urdf_joint_states_topic", "joint_states")  # twin's (or ros2_control's) URDF-named states
        self.declare_parameter("state_rate", 30.0)  # driver_state publish rate (Hz)
        # driver_state: republish only samples younger than this, so states stop when ros2_control stops publishing
        #     (as driver stops on a failed read): xlerobot_ros then sees them go stale
        self.declare_parameter("max_age_s", 0.2)
        # Per URDF joint, in arms_controller order (Rotation_L ... Jaw_L, Rotation_R ... Jaw_R); grippers ignored
        self.declare_parameter("signs", [1.0] * 12)
        self.declare_parameter("offsets", [0.0] * 12)
        self.declare_parameter("gripper_closed", -0.37)  # Jaw angle (rad) for a fully closed gripper (0.0)
        self.declare_parameter("gripper_open", 1.33)     # Jaw angle (rad) for a fully open gripper (1.0)

        swap = bool(self.get_parameter("swap_sides").value)
        self._signs = [float(v) for v in self.get_parameter("signs").value]
        self._offsets = [float(v) for v in self.get_parameter("offsets").value]
        if len(self._signs) != 12 or len(self._offsets) != 12:
            raise ValueError("signs and offsets need 12 values each")
        self._closed = float(self.get_parameter("gripper_closed").value)
        self._open = float(self.get_parameter("gripper_open").value)
        self._frame = str(self.get_parameter("base_frame").value)

        # Twin joint order (arms_controller) and the LeRobot name that drives each joint
        self._joints, self._sources = [], []
        for side, chain in CHAINS:
            source_side = {"left": "right", "right": "left"}[side] if swap else side
            for motor, urdf in zip(MOTORS, URDF_JOINTS):
                self._joints.append(f"{urdf}_{chain}")
                self._sources.append(f"{source_side}_arm_{motor}")
        self._targets: dict[str, float] = {}

        self._arms_pub = self.create_publisher(
            Float64MultiArray, self.get_parameter("arms_command_topic").value, 10)
        self._driver_state = bool(self.get_parameter("driver_state").value)
        self._latest_state: JointState | None = None
        self._latest_twist: TwistStamped | None = None
        self._state_time = self._twist_time = 0.0
        self._max_age = float(self.get_parameter("max_age_s").value)
        if self._driver_state:
            self._state_pub = self.create_publisher(JointState, "joint_states", 10)
            self._velocity_pub = self.create_publisher(
                TwistStamped, self.get_parameter("base_velocity_topic").value, 10)
            self.create_subscription(Odometry, self.get_parameter("odom_topic").value, self._on_odom, 10)
            self.create_timer(1.0 / float(self.get_parameter("state_rate").value), self._publish_driver_state)
        self.create_subscription(
            JointState, self.get_parameter("urdf_joint_states_topic").value, self._on_joint_states, 10)
        self.create_subscription(
            JointState, self.get_parameter("joint_command_topic").value, self._on_joint_command, 10)
        base = bool(self.get_parameter("bridge_base").value)
        if base:
            self._base_pub = self.create_publisher(
                TwistStamped, self.get_parameter("base_command_topic").value, 10)
            self.create_subscription(Twist, self.get_parameter("cmd_vel_topic").value, self._on_cmd_vel, 10)
        extras = (" and cmd_vel" if base else "") + (", publishing driver-style state" if self._driver_state else "")
        self.get_logger().info(f"Bridging joint commands{extras} (swap_sides={swap})")

    def to_twin(self, index: int, value: float) -> float:
        if self._joints[index].startswith("Jaw"):
            opening = min(1.0, max(0.0, value))
            return self._closed + opening * (self._open - self._closed)
        return self._signs[index] * value + self._offsets[index]

    def from_twin(self, index: int, value: float) -> float:
        """Inverse of to_twin: URDF angle -> driver units (radians, gripper opening 0-1, clamped like driver)."""
        if self._joints[index].startswith("Jaw"):
            return min(1.0, max(0.0, (value - self._closed) / (self._open - self._closed)))
        return (value - self._offsets[index]) / self._signs[index]

    def _on_joint_states(self, msg: JointState) -> None:
        # Start from the twin's current pose, so a command for only some joints leaves the others in place
        current = dict(zip(msg.name, msg.position))
        if not all(j in current for j in self._joints):
            return  # e.g. this node's own driver-style state on same topic
        if not self._targets:
            self._targets = {j: current[j] for j in self._joints}
        if self._driver_state:
            out = JointState()
            out.header.stamp = msg.header.stamp
            out.name = list(self._sources)
            out.position = [self.from_twin(i, current[j]) for i, j in enumerate(self._joints)]
            self._latest_state, self._state_time = out, time.monotonic()

    def _on_odom(self, msg: Odometry) -> None:
        out = TwistStamped()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = "base_link"
        out.twist = msg.twist.twist
        self._latest_twist, self._twist_time = out, time.monotonic()

    def _publish_driver_state(self) -> None:
        # Latest sample at state_rate, like driver's state timer (not once per ros2_control cycle). Stale ones dropped
        now = time.monotonic()
        if self._latest_state is not None and now - self._state_time <= self._max_age:
            self._state_pub.publish(self._latest_state)
        if self._latest_twist is not None and now - self._twist_time <= self._max_age:
            self._velocity_pub.publish(self._latest_twist)

    def _on_joint_command(self, msg: JointState) -> None:
        if not self._targets:
            return  # twin pose not known yet
        command = dict(zip(msg.name, msg.position))
        for i, (joint, source) in enumerate(zip(self._joints, self._sources)):
            if source in command:
                self._targets[joint] = self.to_twin(i, command[source])
        self._arms_pub.publish(Float64MultiArray(data=[self._targets[j] for j in self._joints]))

    def _on_cmd_vel(self, msg: Twist) -> None:
        out = TwistStamped()
        out.header.stamp = self.get_clock().now().to_msg()
        out.header.frame_id = self._frame
        out.twist = msg
        self._base_pub.publish(out)


def main() -> None:
    rclpy.init()
    node = TwinBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
