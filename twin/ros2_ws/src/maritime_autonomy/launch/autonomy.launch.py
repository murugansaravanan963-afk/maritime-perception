"""Start the autonomy stack: rosbridge (link to the digital twin or the robot), ranger, tracker, planner.

  ros2 launch maritime_autonomy autonomy.launch.py                 # with the digital twin (simulated clock)
  ros2 launch maritime_autonomy autonomy.launch.py use_sim_time:=false rosbridge:=false   # on the real robot
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import AnyLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    sim = LaunchConfiguration('use_sim_time')
    params = PathJoinSubstitution([FindPackageShare('maritime_autonomy'), 'config', 'autonomy.yaml'])
    nodes = [Node(package='maritime_autonomy', executable=e, name=e, output='screen',
                  parameters=[params, {'use_sim_time': sim}])
             for e in ('obstacle_ranger', 'obstacle_tracker', 'avoidance_planner')]
    bridge = IncludeLaunchDescription(
        AnyLaunchDescriptionSource(PathJoinSubstitution([FindPackageShare('rosbridge_server'), 'launch',
                                                         'rosbridge_websocket_launch.xml'])),
        launch_arguments={'port': LaunchConfiguration('port')}.items(),
        condition=IfCondition(LaunchConfiguration('rosbridge')))
    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('rosbridge', default_value='true'),
        DeclareLaunchArgument('port', default_value='9090'),
        bridge, *nodes])
