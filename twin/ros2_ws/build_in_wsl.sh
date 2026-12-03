#!/bin/bash
# Build the ROS 2 workspace inside WSL (Ubuntu 24.04, ROS 2 Jazzy). The sources stay on D:, the build goes to ~/ros2_ws.
set -e
source /opt/ros/jazzy/setup.bash
mkdir -p ~/ros2_ws
ln -sfn /mnt/d/Projects/maritime-dataset/twin/ros2_ws/src ~/ros2_ws/src
cd ~/ros2_ws
colcon build --symlink-install --packages-select maritime_msgs maritime_autonomy
echo BUILD_DONE
