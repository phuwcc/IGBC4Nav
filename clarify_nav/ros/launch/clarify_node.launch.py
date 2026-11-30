"""Only the clarify_nav node (attach to an already running sim or robot stack).

ros2 launch clarify_nav/ros/launch/clarify_node.launch.py executor_config:=config/executor_real.yaml
"""

import sys
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration

REPO = Path(__file__).resolve().parents[3]


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "executor_config", default_value=str(REPO / "config" / "executor_sim.yaml")
            ),
            DeclareLaunchArgument("poses", default_value=str(REPO / "data" / "sim_poses.yaml")),
            DeclareLaunchArgument("use_sim_time", default_value="true"),
            ExecuteProcess(
                cmd=[
                    sys.executable,
                    "-m",
                    "clarify_nav.ros.clarify_node",
                    "--ros-args",
                    "-p",
                    ["use_sim_time:=", LaunchConfiguration("use_sim_time")],
                    "-p",
                    ["executor_config:=", LaunchConfiguration("executor_config")],
                    "-p",
                    ["poses:=", LaunchConfiguration("poses")],
                ],
                cwd=str(REPO),
                output="screen",
            ),
        ]
    )
