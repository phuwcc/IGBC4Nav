"""TurtleBot 4 Ignition simulator + AMCL on a known map + Nav2 + (optional) clarify_nav node.

    source /opt/ros/humble/setup.bash
    ros2 launch clarify_nav/ros/launch/sim.launch.py [world:=maze] [map:=/path/map.yaml]
        [gui:=false] [rviz:=false] [nav2_delay:=45.0] [start_clarify:=false]

Differences from the stock turtlebot4_ignition.launch.py (both found necessary on this machine):
* gui:=false (default) runs the Gazebo SERVER only with --headless-rendering; with the GUI the
  server stalled after "libEGL warning: egl: failed to create dri2 screen" (no /clock, no /scan).
* Nav2 starts `nav2_delay` seconds after the simulator; launching it together with Ignition made
  the Nav2 lifecycle manager time out while configuring controller_server.
"""

import os
import sys
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    IncludeLaunchDescription,
    SetEnvironmentVariable,
    TimerAction,
)
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node

REPO = Path(__file__).resolve().parents[3]


def generate_launch_description() -> LaunchDescription:
    tb4 = get_package_share_directory("turtlebot4_ignition_bringup")
    nav = get_package_share_directory("turtlebot4_navigation")
    create_bringup = get_package_share_directory("irobot_create_ignition_bringup")
    tb4_desc = get_package_share_directory("turtlebot4_description")
    create_desc = get_package_share_directory("irobot_create_description")
    world = LaunchConfiguration("world")
    args = [
        DeclareLaunchArgument("world", default_value="maze"),
        DeclareLaunchArgument("map", default_value=os.path.join(nav, "maps", "maze.yaml")),
        DeclareLaunchArgument("gui", default_value="false"),
        DeclareLaunchArgument("headless_rendering", default_value="false"),
        DeclareLaunchArgument("render_engine", default_value="ogre2"),
        DeclareLaunchArgument("rviz", default_value="false"),
        DeclareLaunchArgument("start_clarify", default_value="false"),
        DeclareLaunchArgument("poses", default_value=str(REPO / "data" / "sim_poses.yaml")),
        DeclareLaunchArgument("nav2_delay", default_value="45.0"),
    ]
    env = [
        # as in ros_gz_sim/gz_sim.launch.py: lets the server find libign_ros2_control-system.so
        SetEnvironmentVariable(
            "IGN_GAZEBO_SYSTEM_PLUGIN_PATH",
            os.pathsep.join(
                p
                for p in (
                    os.environ.get("IGN_GAZEBO_SYSTEM_PLUGIN_PATH", ""),
                    os.environ.get("LD_LIBRARY_PATH", ""),
                )
                if p
            ),
        ),
        SetEnvironmentVariable(
            "IGN_GAZEBO_RESOURCE_PATH",
            ":".join(
                [
                    os.path.join(tb4, "worlds"),
                    os.path.join(create_bringup, "worlds"),
                    str(Path(tb4_desc).parent),
                    str(Path(create_desc).parent),
                ]
            ),
        ),
    ]
    gui, headless = LaunchConfiguration("gui"), LaunchConfiguration("headless_rendering")
    server_egl = ExecuteProcess(  # server only, sensors rendered off-screen through EGL
        cmd=[
            "ign",
            "gazebo",
            [world, ".sdf"],
            "-r",
            "-s",
            "--headless-rendering",
            "-v",
            "2",
            "--render-engine-server",
            LaunchConfiguration("render_engine"),
        ],
        output="screen",
        condition=IfCondition(
            PythonExpression(["'", gui, "' != 'true' and '", headless, "' == 'true'"])
        ),
    )
    headless_server = ExecuteProcess(  # server only, sensors rendered through GLX on $DISPLAY
        cmd=[
            "ign",
            "gazebo",
            [world, ".sdf"],
            "-r",
            "-s",
            "-v",
            "2",
            "--render-engine-server",
            LaunchConfiguration("render_engine"),
        ],
        output="screen",
        condition=IfCondition(
            PythonExpression(["'", gui, "' != 'true' and '", headless, "' != 'true'"])
        ),
    )
    stock_with_gui = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(tb4, "launch", "ignition.launch.py")),
        launch_arguments={"world": world}.items(),
        condition=IfCondition(LaunchConfiguration("gui")),
    )
    clock_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        name="clock_bridge",
        arguments=["/clock@rosgraph_msgs/msg/Clock[ignition.msgs.Clock"],
        output="screen",
        condition=UnlessCondition(LaunchConfiguration("gui")),
    )
    spawn = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(tb4, "launch", "turtlebot4_spawn.launch.py")),
        launch_arguments={
            "rviz": LaunchConfiguration("rviz"),
            "localization": "true",
            "slam": "false",
            "nav2": "false",
            "map": LaunchConfiguration("map"),
        }.items(),
    )
    nav2 = TimerAction(
        period=LaunchConfiguration("nav2_delay"),
        actions=[
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(os.path.join(nav, "launch", "nav2.launch.py")),
                launch_arguments={"use_sim_time": "true"}.items(),
            )
        ],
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
    return LaunchDescription(
        [*args, *env, server_egl, headless_server, stock_with_gui, clock_bridge, spawn, nav2, node]
    )
