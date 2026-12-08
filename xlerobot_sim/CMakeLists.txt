cmake_minimum_required(VERSION 3.20)
project(xlerobot_sim)

find_package(ament_cmake REQUIRED)
find_package(xlerobot_description REQUIRED)

install(
  DIRECTORY mjcf urdf launch
  DESTINATION share/${PROJECT_NAME}
)
# The MJCF loads meshes from ../meshes. In the source tree that is a link to ../xlerobot_description/meshes; when
# installed, link share/xlerobot_sim/meshes to the installed description meshes (works with or without --merge-install)
install(CODE "execute_process(COMMAND \${CMAKE_COMMAND} -E create_symlink
  \"${xlerobot_description_DIR}/../meshes\" \"\$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/share/${PROJECT_NAME}/meshes\")")

# scripts/ run from the source tree (build_mjcf.py writes mjcf/xlerobot.xml there). test/test_sim.py runs with
# pytest in an environment with the mujoco Python package (see README), not through colcon: the ROS container only
# has the MuJoCo C++ library that mujoco_ros2_control bundles

if(BUILD_TESTING)
  # Python lint (scripts, launch files)
  find_package(ament_cmake_flake8 REQUIRED)
  find_package(ament_cmake_pep257 REQUIRED)
  # Shared lint settings: ament_flake8.ini at the repository root; pep257 with the same docstring exceptions
  find_file(XLEROBOT_FLAKE8_CONFIG ament_flake8.ini
    PATHS "${CMAKE_CURRENT_SOURCE_DIR}/.." "${CMAKE_CURRENT_SOURCE_DIR}/../.." NO_DEFAULT_PATH)
  if(XLEROBOT_FLAKE8_CONFIG)   # else ament defaults (package outside its repo): flake8 test reports it
    ament_flake8(CONFIG_FILE "${XLEROBOT_FLAKE8_CONFIG}")
  else()
    ament_flake8()
  endif()
  ament_pep257(--add-ignore D205 D208 D209 D213)
endif()

ament_package()
