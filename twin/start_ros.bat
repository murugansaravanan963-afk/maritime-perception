@echo off
rem Start the ROS 2 side of the twin in WSL: rosbridge + obstacle_ranger + obstacle_tracker + avoidance_planner.
rem Then, in the twin: Autonomy tab -> Connect -> "ROS 2 planner (/cmd_vel)".
wsl -d Ubuntu-24.04 -u root -- bash -lc "source /opt/ros/jazzy/setup.bash && source ~/ros2_ws/install/setup.bash && ros2 launch maritime_autonomy autonomy.launch.py"
pause
