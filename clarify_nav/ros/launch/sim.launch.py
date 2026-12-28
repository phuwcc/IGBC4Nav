"""TurtleBot 4 Ignition simulator + AMCL on a known map + Nav2 (use via scripts/sim_up.sh).

    ros2 launch clarify_nav/ros/launch/sim.launch.py [world:=office] [map:=/path/map.yaml]
        [gui:=true] [rviz:=false] [nav2_delay:=45.0] [render_engine:=ogre2]
        [headless_rendering:=false] [mode:=localization|slam] [nav2_params:=<stock>]

mode:=localization (default, used by scripts/sim_up.sh): AMCL on a known map.
mode:=slam (scripts/field_up.sh scan): slam_toolbox builds the map while Nav2 drives; no map file.

Differences from the stock turtlebot4_ignition.launch.py, all needed on this machine
(see BLOCKERS.md B1):
* The Gazebo SERVER runs as its own process (`ign gazebo -s`); the GUI (gui:=true, default) is a
  separate client window (`ign gazebo -g`). With the stock combined server+GUI the server stalled
  after "libEGL warning: egl: failed to create dri2 screen"; a separate GUI cannot stall it.
* Sensors render through GLX on $DISPLAY (headless_rendering:=false); headless EGL gave a constant
  0.164 m lidar (Mesa) or a segfault (NVIDIA). scripts/sim_up.sh sets the NVIDIA variables.
* Nav2 starts `nav2_delay` seconds after the simulator; launched together, its lifecycle
  manager timed out.
"""

import os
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
from launch.conditions import IfCondition, LaunchConfigurationEquals, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

REPO = Path(__file__).resolve().parents[3]
# furniture of the office world (scripts/build_office.py --models)
MODELS = Path(os.environ.get("SIM_MODELS", Path.home() / ".cache/igbc4nav/gazebo_models"))


def generate_launch_description() -> LaunchDescription:
    tb4 = get_package_share_directory("turtlebot4_ignition_bringup")
    tb4_gui_plugins = get_package_share_directory("turtlebot4_ignition_gui_plugins")
    nav = get_package_share_directory("turtlebot4_navigation")
    create_bringup = get_package_share_directory("irobot_create_ignition_bringup")
    create_plugins = get_package_share_directory("irobot_create_ignition_plugins")
    tb4_desc = get_package_share_directory("turtlebot4_description")
    create_desc = get_package_share_directory("irobot_create_description")
    world = LaunchConfiguration("world")
    engine = LaunchConfiguration("render_engine")

    args = [
        DeclareLaunchArgument("world", default_value="office"),
        DeclareLaunchArgument("map", default_value=str(REPO / "sim_world" / "office.yaml")),
        DeclareLaunchArgument("gui", default_value="true", description="open the Gazebo window"),
        DeclareLaunchArgument("rviz", default_value="false"),
        DeclareLaunchArgument("nav2_delay", default_value="45.0"),
        DeclareLaunchArgument("render_engine", default_value="ogre2"),
        DeclareLaunchArgument("headless_rendering", default_value="false"),
        DeclareLaunchArgument(
            "mode", default_value="localization", choices=["localization", "slam"]
        ),
        DeclareLaunchArgument(
            "nav2_params",
            default_value=os.path.join(nav, "config", "nav2.yaml"),
            description="Nav2 parameter file (default: stock TurtleBot 4)",
        ),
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
            os.pathsep.join(
                [
                    str(REPO / "sim_world"),
                    str(MODELS),
                    os.path.join(tb4, "worlds"),
                    os.path.join(create_bringup, "worlds"),
                    str(Path(tb4_desc).parent),
                    str(Path(create_desc).parent),
                ]
            ),
        ),
        # as in turtlebot4_ignition_bringup/ignition.launch.py: TurtleBot 4 GUI panels
        SetEnvironmentVariable(
            "IGN_GUI_PLUGIN_PATH",
            os.pathsep.join(
                [os.path.join(tb4_gui_plugins, "lib"), os.path.join(create_plugins, "lib")]
            ),
        ),
    ]
    server = ExecuteProcess(
        cmd=[
            "ign",
            "gazebo",
            [world, ".sdf"],
            "-r",
            "-s",
            "-v",
            "2",
            "--render-engine-server",
            engine,
        ],
        output="screen",
        condition=UnlessCondition(LaunchConfiguration("headless_rendering")),
    )
    server_egl = ExecuteProcess(  # off-screen EGL rendering (broken on this laptop, kept as option)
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
            engine,
        ],
        output="screen",
        condition=IfCondition(LaunchConfiguration("headless_rendering")),
    )
    gui_client = ExecuteProcess(
        cmd=[
            "ign",
            "gazebo",
            "-g",
            "-v",
            "2",
            "--gui-config",
            os.path.join(tb4, "gui", "standard", "gui.config"),
        ],
        output="screen",
        condition=IfCondition(LaunchConfiguration("gui")),
    )
    clock_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        name="clock_bridge",
        arguments=["/clock@rosgraph_msgs/msg/Clock[ignition.msgs.Clock"],
        output="screen",
    )
    spawn = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(tb4, "launch", "turtlebot4_spawn.launch.py")),
        launch_arguments={
            "rviz": "false",  # started below with our own display config
            "localization": "false",  # started below with our own AMCL parameters
            "slam": "false",
            "nav2": "false",
        }.items(),
    )
    # listed before `spawn`, whose rviz:=false would otherwise also switch this one off
    rviz = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        # top view of the map with the place names of scripts/sim_labels.py
        arguments=["-d", str(REPO / "config" / "sim.rviz")],
        parameters=[{"use_sim_time": True}],
        output="screen",
        condition=IfCondition(LaunchConfiguration("rviz")),
    )
    localization = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(nav, "launch", "localization.launch.py")),
        launch_arguments={
            "use_sim_time": "true",
            "map": LaunchConfiguration("map"),
            "params": str(REPO / "config" / "localization_sim.yaml"),
        }.items(),
        condition=LaunchConfigurationEquals("mode", "localization"),
    )
    # stock TurtleBot 4 SLAM, as on the robot (`ros2 launch turtlebot4_navigation slam.launch.py`)
    slam = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(nav, "launch", "slam.launch.py")),
        launch_arguments={"use_sim_time": "true"}.items(),
        condition=LaunchConfigurationEquals("mode", "slam"),
    )
    nav2 = TimerAction(
        period=LaunchConfiguration("nav2_delay"),
        actions=[
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(os.path.join(nav, "launch", "nav2.launch.py")),
                launch_arguments={
                    "use_sim_time": "true",
                    "params_file": LaunchConfiguration("nav2_params"),
                }.items(),
            )
        ],
    )
    return LaunchDescription(
        [*args, *env, server, server_egl, gui_client, clock_bridge, rviz, localization, slam]
        + [spawn, nav2]
    )
