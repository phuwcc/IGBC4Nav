"""TurtleBot 4 Ignition simulator + Nav2 + AMCL localization on a known map + clarify_nav node.

source /opt/ros/humble/setup.bash
ros2 launch clarify_nav/ros/launch/sim.launch.py [map:=/path/map.yaml] [world:=warehouse]
    [rviz:=true] [start_clarify:=true]
"""

import os
import sys
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

REPO = Path(__file__).resolve().parents[3]


def generate_launch_description() -> LaunchDescription:
    tb4 = get_package_share_directory("turtlebot4_ignition_bringup")
    nav = get_package_share_directory("turtlebot4_navigation")
    args = [
        DeclareLaunchArgument("world", default_value="maze"),
        DeclareLaunchArgument("map", default_value=os.path.join(nav, "maps", "maze.yaml")),
        DeclareLaunchArgument("rviz", default_value="true"),
        DeclareLaunchArgument("start_clarify", default_value="true"),
        DeclareLaunchArgument("poses", default_value=str(REPO / "data" / "sim_poses.yaml")),
    ]
    sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(tb4, "launch", "turtlebot4_ignition.launch.py")),
        launch_arguments={
            "world": LaunchConfiguration("world"),
            "map": LaunchConfiguration("map"),
            "rviz": LaunchConfiguration("rviz"),
            "nav2": "true",
            "localization": "true",
            "slam": "false",
        }.items(),
    )
    node = ExecuteProcess(
        cmd=[
            sys.executable,
            "-m",
            "clarify_nav.ros.clarify_node",
            "--ros-args",
            "-p",
            "use_sim_time:=true",
            "-p",
            f"executor_config:={REPO / 'config' / 'executor_sim.yaml'}",
            "-p",
            ["poses:=", LaunchConfiguration("poses")],
        ],
        cwd=str(REPO),
        output="screen",
        condition=IfCondition(LaunchConfiguration("start_clarify")),
    )
    return LaunchDescription([*args, sim, node])
