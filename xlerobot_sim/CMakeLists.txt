cmake_minimum_required(VERSION 3.20)
project(xlerobot_sim)

find_package(ament_cmake REQUIRED)

# The MJCF loads meshes from ../../xlerobot_description/meshes, which also resolves in share/.
install(
  DIRECTORY mjcf
  DESTINATION share/${PROJECT_NAME}
)

# scripts/ run from the source tree (build_mjcf.py writes mjcf/xlerobot.xml there). test/test_sim.py runs with
# pytest in an environment that has mujoco (see README), not through colcon: the ROS container has no MuJoCo.

ament_package()
