cmake_minimum_required(VERSION 3.20)
project(xlerobot_sim)

find_package(ament_cmake REQUIRED)
find_package(xlerobot_description REQUIRED)

install(
  DIRECTORY mjcf urdf config launch
  DESTINATION share/${PROJECT_NAME}
)
install(
  PROGRAMS scripts/twin_bridge.py
  DESTINATION lib/${PROJECT_NAME}
)
# The MJCF loads meshes from ../meshes. In the source tree that is a link to ../xlerobot_description/meshes; when
# installed, link share/xlerobot_sim/meshes to the installed description meshes (works with or without --merge-install)
install(CODE "execute_process(COMMAND \${CMAKE_COMMAND} -E create_symlink
  \"${xlerobot_description_DIR}/../meshes\" \"\$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/share/${PROJECT_NAME}/meshes\")")

# scripts/ run from the source tree (build_mjcf.py writes mjcf/xlerobot.xml there). test/test_sim.py runs with
# pytest in an environment with the mujoco Python package (see README), not through colcon: the ROS container only
# has the MuJoCo C++ library that mujoco_ros2_control bundles

ament_package()
