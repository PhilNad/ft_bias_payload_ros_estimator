"""The estimator node with a user parameter file.

    ros2 launch ft_bias_payload_ros_estimator estimator.launch.py config:=/path/to/config.yaml

Arguments: `config` (a ROS 2 parameter file; default: none, every parameter at its default),
`use_sim_time` (true to follow /clock, e.g. when replaying a bag).
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _node(context):
    config = LaunchConfiguration("config").perform(context)
    use_sim_time = LaunchConfiguration("use_sim_time").perform(context).lower() == "true"
    parameters = ([config] if config else []) + [{"use_sim_time": use_sim_time}]
    return [Node(package="ft_bias_payload_ros_estimator", executable="estimator_node",
                 name="ft_bias_payload_estimator", parameters=parameters, output="screen")]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("config", default_value="",
                              description="ROS 2 parameter file of the estimator"),
        DeclareLaunchArgument("use_sim_time", default_value="false",
                              description="use the /clock topic (bag replay)"),
        OpaqueFunction(function=_node),
    ])
