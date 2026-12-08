"""XLeRobot in MuJoCo through ros2_control: the robot at the work table, with the arm and base controllers.

    ros2 launch xlerobot_sim sim.launch.py              # MuJoCo window
    ros2 launch xlerobot_sim sim.launch.py headless:=true rviz:=true

twin_bridge (bridge:=true, the default) also lets the real robot's command topics drive the twin: joint_commands
(e.g. from the leader arms) and cmd_vel.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, Shutdown
from launch.conditions import IfCondition
from launch.substitutions import Command, FindExecutable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterFile, ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    headless = LaunchConfiguration("headless")
    sim_share = FindPackageShare("xlerobot_sim")
    hardware_share = FindPackageShare("xlerobot_hardware")
    controllers_file = PathJoinSubstitution([hardware_share, "config", "controllers.yaml"])
    controllers = ParameterFile(controllers_file)

    robot_description = ParameterValue(
        Command([
            FindExecutable(name="xacro"), " ",
            PathJoinSubstitution([sim_share, "urdf", "xlerobot_mujoco.urdf.xacro"]),
            " headless:=", headless,
            " task:=", LaunchConfiguration("task"),
        ]),
        value_type=str,
    )

    spawners = [
        # --param-file hands each controller its parameters (type, joints, ...)
        Node(package="controller_manager", executable="spawner", arguments=[name, "--param-file", controllers_file],
             output="screen")
        for name in ("joint_state_broadcaster", "arms_controller", "diff_drive_controller")
    ]

    return LaunchDescription([
        DeclareLaunchArgument("headless", default_value="false", description="Run without the MuJoCo window"),
        DeclareLaunchArgument("task", default_value="bucket_tray", description="Task scene: mjcf/scene_<task>.xml"),
        DeclareLaunchArgument("rviz", default_value="false", description="Open RViz"),
        DeclareLaunchArgument("bridge", default_value="true",
                              description="Bridge joint_commands and cmd_vel to the twin (twin_bridge)"),
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            parameters=[{"robot_description": robot_description, "use_sim_time": True}],
            output="screen",
        ),
        Node(
            package="mujoco_ros2_control",
            executable="ros2_control_node",
            parameters=[{"use_sim_time": True}, controllers],
            output="screen",
            emulate_tty=True,
            on_exit=Shutdown(),
        ),
        *spawners,
        Node(
            package="xlerobot_hardware",
            executable="twin_bridge.py",
            parameters=[PathJoinSubstitution([hardware_share, "config", "twin_bridge.yaml"]), {"use_sim_time": True}],
            output="screen",
            condition=IfCondition(LaunchConfiguration("bridge")),
        ),
        Node(
            package="rviz2",
            executable="rviz2",
            arguments=["-d", PathJoinSubstitution([FindPackageShare("xlerobot_description"), "rviz", "display.rviz"])],
            parameters=[{"use_sim_time": True}],
            condition=IfCondition(LaunchConfiguration("rviz")),
        ),
    ])
