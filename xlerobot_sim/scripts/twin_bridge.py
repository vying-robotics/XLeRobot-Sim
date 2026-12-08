#!/usr/bin/env python3
"""Drive the MuJoCo twin with the real robot's command topics.

    joint_commands (sensor_msgs/JointState; xlerobot_driver names and units) -> /arms_controller/commands
    cmd_vel (geometry_msgs/Twist, as the driver takes it)                     -> /diff_drive_controller/cmd_vel

So leader arms (leader_arms_publisher -> leader_follower), Foxglove teleop, or a policy drive the twin unchanged.
Per-joint signs and offsets map LeRobot's calibrated zero onto the URDF zero; set them from the real arms
(config/twin_bridge.yaml).
"""

import rclpy
from geometry_msgs.msg import Twist, TwistStamped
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
        self._base_pub = self.create_publisher(
            TwistStamped, self.get_parameter("base_command_topic").value, 10)
        self.create_subscription(JointState, "joint_states", self._on_joint_states, 10)
        self.create_subscription(
            JointState, self.get_parameter("joint_command_topic").value, self._on_joint_command, 10)
        self.create_subscription(Twist, self.get_parameter("cmd_vel_topic").value, self._on_cmd_vel, 10)
        self.get_logger().info(f"Bridging joint commands and cmd_vel to the twin (swap_sides={swap})")

    def to_twin(self, index: int, value: float) -> float:
        if self._joints[index].startswith("Jaw"):
            opening = min(1.0, max(0.0, value))
            return self._closed + opening * (self._open - self._closed)
        return self._signs[index] * value + self._offsets[index]

    def _on_joint_states(self, msg: JointState) -> None:
        # Start from the twin's current pose, so a command for only some joints leaves the others in place
        if not self._targets:
            current = dict(zip(msg.name, msg.position))
            if all(j in current for j in self._joints):
                self._targets = {j: current[j] for j in self._joints}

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
