"""Shared parts of the "field" simulator run (scripts/field.sh): a robot handle and the tour route.

The field run repeats the steps of a real TurtleBot 4 deployment in the simulated office:
  1. scan   SLAM + Nav2; the robot leaves the dock, drives through the floor, stops in every room
            and tags its own (SLAM) pose with the room id; the map is saved with map_saver.
  2. semantic   tags + room attributes (data/places.yaml) -> data/field_poses.yaml, checked on the
            scanned map (free, clearance, reachable from the dock).
  3. nav    AMCL on the scanned map, initial pose = dock pose recorded in step 1 (no ground truth),
            the clarify_nav ROS node with live LLM calls, five typed commands, free-text answers.

What stands in for a person: in step 1 the tour is a list of Nav2 goals taken from the building plan
(on the robot the operator drives with the joystick or clicks "Nav2 Goal" in RViz); in step 3 a
scripted operator types the commands and answers. The Gazebo ground truth is read ONLY to score the
result (pose error of the tags, which room the robot ended in); no step uses it to decide anything.
"""

from __future__ import annotations

import math
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from clarify_nav.config import REPO_ROOT
from clarify_nav.nav_client import action_topic

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import build_office  # noqa: E402  (building plan: rooms, doors)

#: Order in which the operator visits the rooms: around the ring corridor, starting at reception.
TOUR = (
    "reception_desk",
    "mail_room",
    "meeting_room_a",
    "cafeteria",
    "meeting_room_b",
    "staff_lounge",
    "meeting_room_c",
    "printer_room_2",
    "printer_room_1",
    "restroom_1",
    "it_helpdesk",
    "vision_lab",
    "phone_booth",
    "quiet_room",
    "meeting_room_d",
    "robotics_lab",
    "electronics_lab",
    "restroom_2",
    "library",
    "finance_office",
    "director_office",
    "restroom_3",
    "hr_office",
    "first_aid_room",
)
#: lifecycle nodes of turtlebot4_navigation/nav2.launch.py, in its start-up order
NAV2_NODES = (
    "controller_server",
    "smoother_server",
    "planner_server",
    "behavior_server",
    "bt_navigator",
    "waypoint_follower",
    "velocity_smoother",
)
#: Corridor corners (plan coordinates) to pass before a room whose door is around the corner:
#: so from the previous room the robot has not seen it yet and Nav2 has no map there. An operator
#: would simply drive round the corner first.
VIA = {
    "quiet_room": ((29.4, 15.9),),  # north-east corner of the ring corridor
    "finance_office": ((29.4, 6.1),),  # south-east corner
}
OUTSIDE = 0.9  # corridor stop in front of a door, metres outside the wall


@dataclass(frozen=True)
class Stop:
    """A tour leg: drive to (x, y, yaw) relative to the dock; tag it if ``place`` is set."""

    x: float
    y: float
    yaw: float
    place: str | None = None
    via: tuple[tuple[float, float], ...] = ()  # corridor corners to pass first


def tour_stops(order: tuple[str, ...] = TOUR) -> list[Stop]:
    """For every room: a corridor stop in front of its door, then a stop 1.05 m inside (tagged).

    Coordinates are relative to the dock (the robot's start), from the building plan.
    """
    inside = build_office.goal_poses()
    doors = {r: (side, c) for r, side, c, _, _ in build_office.OPENINGS}
    ox, oy = build_office.ORIGIN
    stops = []
    for room in order:
        side, c = doors[room]
        axis, line = build_office.opening_line(room, side)
        out = {"W": -1, "E": 1, "S": -1, "N": 1}[side]
        x, y, yaw = inside[room]
        via = tuple((vx - ox, vy - oy) for vx, vy in VIA.get(room, ()))
        if axis == "x":
            stops.append(Stop(line + out * OUTSIDE - ox, c - oy, yaw, via=via))
        else:
            stops.append(Stop(c - ox, line + out * OUTSIDE - oy, yaw, via=via))
        stops.append(Stop(x - ox, y - oy, yaw, room))
    return stops


def alternatives(stop: Stop) -> list[Stop]:
    """Nearby stops in the same room, tried when the robot cannot reach the planned one (as an
    operator would stop a little to the side, e.g. when the open door leaf is in the way)."""
    ix, iy = math.cos(stop.yaw), math.sin(stop.yaw)  # into the room
    ax, ay = -iy, ix  # along the door wall
    return [
        Stop(stop.x + d * ax + e * ix, stop.y + d * ay + e * iy, stop.yaw, stop.place)
        for d, e in ((-0.4, 0.0), (0.4, 0.0), (0.0, 0.35))
    ]


def leg(robot: Robot, dock, stop: Stop, rows, tags, timeout: float, sim: bool, rnd: int) -> None:  # noqa: PLR0913
    """Drive one stop (one retry; for a room, then the alternative stops) and tag the room."""
    for vx, vy in stop.via:  # round a corridor corner first (heading: towards the stop)
        heading = math.atan2(stop.y - vy, stop.x - vx)
        st = robot.navigate(*compose(dock, Stop(vx, vy, heading)), timeout=timeout)
        robot.log(f"via ({vx:.1f}, {vy:.1f}): {st}")
    tries = [stop, stop] + (alternatives(stop) if stop.place else [])
    status, attempt, dt = "?", 0, 0.0
    for attempt, s in enumerate(tries, 1):
        goal = compose(dock, s)
        t0 = time.monotonic()
        status = robot.navigate(*goal, timeout=timeout)
        dt = time.monotonic() - t0
        if status == "succeeded":
            break
        robot.log(f"{stop.place or 'corridor'} attempt {attempt}: {status}")
    p = robot.pose() if status == "succeeded" else None
    gt = ground_truth() if sim else None
    rows.append(
        {
            "leg": len(rows),
            "round": rnd,
            "place": stop.place or "",
            "goal_x": goal[0],
            "goal_y": goal[1],
            "status": status,
            "duration_s": round(dt, 1),
            "attempts": attempt,
            "x": p[0] if p else None,
            "y": p[1] if p else None,
            "yaw": p[2] if p else None,
            "gt_x": gt[0] if gt else None,
            "gt_y": gt[1] if gt else None,
            "gt_yaw": gt[2] if gt else None,
        }
    )
    if stop.place:
        msg = f"{stop.place}: {status}"
        if p:
            tags[stop.place] = {"x": round(p[0], 3), "y": round(p[1], 3), "yaw": round(p[2], 3)}
            msg += f", tagged at ({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f})"
        robot.log(msg)


def compose(base: tuple[float, float, float], rel: Stop) -> tuple[float, float, float]:
    """Pose ``rel`` (relative to ``base``) in the frame of ``base``."""
    bx, by, byaw = base
    c, s = math.cos(byaw), math.sin(byaw)
    return bx + c * rel.x - s * rel.y, by + s * rel.x + c * rel.y, wrap(byaw + rel.yaw)


def wrap(a: float) -> float:
    """Angle in (-pi, pi]."""
    return math.atan2(math.sin(a), math.cos(a))


def room_at(x: float, y: float) -> str:
    """Room of the building plan containing a point given relative to the dock ("" = corridor)."""
    px, py = x + build_office.ORIGIN[0], y + build_office.ORIGIN[1]
    for room, (x0, y0, x1, y1, _) in build_office.ROOMS.items():
        if x0 <= px <= x1 and y0 <= py <= y1:
            return room
    return ""


def check_real_network() -> None:
    """Refuse to talk to a real robot while the simulator's loopback-only DDS profile is set."""
    prof = os.environ.get("FASTRTPS_DEFAULT_PROFILES_FILE", "")
    if prof.endswith("fastdds_udp.xml"):
        raise SystemExit(
            "refusing real-robot mode: FASTRTPS_DEFAULT_PROFILES_FILE points to "
            f"{prof} (loopback-only simulator DDS). Run 'export SIM_NET=0; "
            "unset FASTRTPS_DEFAULT_PROFILES_FILE' before connecting to a real robot."
        )


class Robot:
    """rclpy handle: TF pose in the map frame, Nav2 goals, undock / dock. Spins in a thread."""

    def __init__(
        self, use_sim_time: bool = True, name: str = "field_robot", namespace: str = ""
    ) -> None:
        import rclpy
        import tf2_ros
        from rclpy.executors import MultiThreadedExecutor
        from rclpy.parameter import Parameter

        if not rclpy.ok():
            rclpy.init()
        self.rclpy = rclpy
        self.sim = use_sim_time
        self.ns = namespace.strip("/")
        cli_args = (
            ["--ros-args", "-r", f"/tf:=/{self.ns}/tf", "-r", f"/tf_static:=/{self.ns}/tf_static"]
            if self.ns
            else None
        )
        self.node = rclpy.create_node(
            name,
            namespace=f"/{self.ns}" if self.ns else "",
            cli_args=cli_args,
            parameter_overrides=[Parameter("use_sim_time", value=use_sim_time)],
        )
        self._clients: dict = {}
        self.tf = tf2_ros.Buffer()
        self._tfl = tf2_ros.TransformListener(self.tf, self.node, spin_thread=False)
        self._ex = MultiThreadedExecutor(num_threads=2)
        self._ex.add_node(self.node)
        threading.Thread(target=self._ex.spin, daemon=True).start()

    def log(self, msg: str) -> None:
        print(f"[field] {msg}", flush=True)

    # ------------------------------------------------------------- pose
    def pose(self, timeout: float = 5.0) -> tuple[float, float, float] | None:
        """Robot pose (x, y, yaw) in the map frame from TF (SLAM or AMCL), or None."""
        from rclpy.time import Time

        end = time.monotonic() + timeout
        while time.monotonic() < end:
            try:
                t = self.tf.lookup_transform("map", "base_link", Time())
                q = t.transform.rotation
                yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
                return t.transform.translation.x, t.transform.translation.y, yaw
            except Exception:  # noqa: BLE001  (tf2 raises several lookup errors)
                time.sleep(0.2)
        return None

    def wait_for(self, what: str, check, timeout: float) -> bool:
        """Poll ``check()`` until true or timeout; log once."""
        self.log(f"waiting for {what} ...")
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if check():
                return True
            time.sleep(1.0)
        self.log(f"gave up waiting for {what}")
        return False

    def nodes(self) -> list[str]:
        return self.node.get_node_names()

    def _ns_path(self, rel: str) -> str:
        rel = rel.lstrip("/")
        return f"/{self.ns}/{rel}" if self.ns else f"/{rel}"

    def lifecycle_state(self, name: str) -> str:
        """Lifecycle state label of node ``name`` ("" if it does not answer)."""
        from lifecycle_msgs.srv import GetState

        cli = self.node.create_client(GetState, self._ns_path(f"{name}/get_state"))
        try:
            if not cli.wait_for_service(timeout_sec=2.0):
                return ""
            r = self._wait(cli.call_async(GetState.Request()), 5.0)
            return r.current_state.label if r is not None else ""
        finally:
            self.node.destroy_client(cli)

    def lifecycle_active(self, name: str) -> bool:
        return self.lifecycle_state(name) == "active"

    def _bring_up(self, name: str) -> None:
        """configure / activate one lifecycle node, checking the state rather than the response."""
        from lifecycle_msgs.msg import Transition
        from lifecycle_msgs.srv import ChangeState

        steps = {
            "unconfigured": Transition.TRANSITION_CONFIGURE,
            "inactive": Transition.TRANSITION_ACTIVATE,
        }
        cli = self.node.create_client(ChangeState, self._ns_path(f"{name}/change_state"))
        try:
            for _ in range(6):
                state = self.lifecycle_state(name)
                if state == "active" or state not in steps:
                    return
                req = ChangeState.Request()
                req.transition.id = steps[state]
                self._wait(cli.call_async(req), 5.0)  # the response may be lost: re-read the state
        finally:
            self.node.destroy_client(cli)

    def wait_sim_clock(self, timeout: float = 240.0) -> None:
        """Simulator only: wait until simulation time advances. Exit code 3 if it does not:
        Gazebo sometimes stalls at start-up when gz_ros2_control loses the reply carrying the robot
        description (BLOCKERS.md B1); scripts/field.sh then restarts the simulator once."""
        clock = self.node.get_clock()
        end = time.monotonic() + timeout
        self.log("waiting for simulation time ...")
        first = clock.now().nanoseconds
        while time.monotonic() < end:
            now = clock.now().nanoseconds
            if first > 0 and now > first + 2e9:  # 2 s of simulation time
                return
            first = first or now
            time.sleep(1.0)
        self.log("simulation time does not advance (Gazebo stalled)")
        self.close()
        raise SystemExit(3)

    def wait_nav2(self, timeout: float = 600.0, stall: float = 120.0) -> None:
        """Wait until Nav2 is active.

        Lost DDS service responses (BLOCKERS.md B1, B0b 7) can leave Nav2's lifecycle manager stuck
        after a node has in fact changed state. After ``stall`` seconds the remaining
        transitions are made here, node by node, as `ros2 lifecycle set` would. Exit code 3 if Nav2
        is still not active; scripts/field.sh then restarts the simulator once.
        """
        end = time.monotonic() + timeout
        self.wait_for("Nav2 nodes", lambda: "bt_navigator" in self.nodes(), timeout)
        if not self.wait_for("Nav2 active", lambda: self.lifecycle_active("bt_navigator"), stall):
            self.log("Nav2 lifecycle stalled; activating its nodes directly")
            for name in NAV2_NODES:
                self._bring_up(name)
                self.log(f"  {name}: {self.lifecycle_state(name)}")
        rest = max(10.0, end - time.monotonic())
        if not self.wait_for("Nav2 active", lambda: self.lifecycle_active("bt_navigator"), rest):
            self.close()
            raise SystemExit(3)

    # ------------------------------------------------------------- actions
    def _action(self, kind, name: str, goal, timeout: float):
        """Send one goal and wait for its result.

        One client per action, kept for the whole run: with a new client per goal the server
        sometimes had not discovered the client yet when it answered, the reply was lost and the
        goal looked rejected although Nav2 executed it (BLOCKERS.md B0b 10)."""
        from rclpy.action import ActionClient

        cli = self._clients.get(name)
        if cli is None:
            cli = self._clients[name] = ActionClient(self.node, kind, name)
            if cli.wait_for_server(timeout_sec=30.0):
                time.sleep(2.0)  # let discovery finish on the server side too
        if not cli.wait_for_server(timeout_sec=30.0):
            return "unavailable", None
        h = self._wait(cli.send_goal_async(goal), 30.0)
        if h is None:
            return "no_reply", None
        if not h.accepted:
            return "rejected", None
        r = self._wait(h.get_result_async(), timeout)
        if r is None:
            self._wait(h.cancel_goal_async(), 5.0)
            return "timeout", None
        return {4: "succeeded", 5: "canceled", 6: "aborted"}.get(r.status, str(r.status)), r

    @staticmethod
    def _wait(future, timeout: float):
        end = time.monotonic() + timeout
        while not future.done():
            if time.monotonic() > end:
                return None
            time.sleep(0.05)
        return future.result()

    def navigate(self, x: float, y: float, yaw: float, timeout: float = 300.0) -> str:
        """NavigateToPose in the map frame; returns the status string."""
        from nav2_msgs.action import NavigateToPose

        g = NavigateToPose.Goal()
        g.pose.header.frame_id = "map"
        g.pose.pose.position.x, g.pose.pose.position.y = float(x), float(y)
        g.pose.pose.orientation.z, g.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        return self._action(NavigateToPose, action_topic(self.ns, "navigate_to_pose"), g, timeout)[
            0
        ]

    def undock(self) -> str:
        from irobot_create_msgs.action import Undock

        return self._action(Undock, action_topic(self.ns, "undock"), Undock.Goal(), 60.0)[0]

    def dock(self) -> str:
        from irobot_create_msgs.action import Dock

        status, r = self._action(Dock, action_topic(self.ns, "dock"), Dock.Goal(), 120.0)
        return f"{status} (is_docked={r.result.is_docked})" if r is not None else status

    def set_initial_pose(self, pose: tuple[float, float, float], cov_xy: float = 0.05) -> None:
        """Publish /initialpose (what "2D Pose Estimate" in RViz does) and settle AMCL."""
        from geometry_msgs.msg import PoseWithCovarianceStamped
        from std_srvs.srv import Empty

        pub = self.node.create_publisher(
            PoseWithCovarianceStamped, self._ns_path("initialpose"), 10
        )
        m = PoseWithCovarianceStamped()
        m.header.frame_id = "map"
        m.pose.pose.position.x, m.pose.pose.position.y = pose[0], pose[1]
        m.pose.pose.orientation.z = math.sin(pose[2] / 2)
        m.pose.pose.orientation.w = math.cos(pose[2] / 2)
        m.pose.covariance[0] = m.pose.covariance[7] = cov_xy
        m.pose.covariance[35] = 0.02
        for _ in range(5):
            pub.publish(m)
            time.sleep(0.5)
        cli = self.node.create_client(Empty, self._ns_path("request_nomotion_update"))
        if cli.wait_for_service(timeout_sec=5.0):
            for _ in range(15):
                self._wait(cli.call_async(Empty.Request()), 2.0)
                time.sleep(0.2)

    def close(self) -> None:
        for cli in self._clients.values():
            cli.destroy()
        self._ex.shutdown()
        self.node.destroy_node()
        self.rclpy.try_shutdown()


def ground_truth(world: str = "office") -> tuple[float, float, float] | None:
    """Gazebo pose of the robot (SCORING ONLY; relative to the dock = world origin)."""
    from experiments.run_sim import gazebo_pose

    try:
        return gazebo_pose(world)
    except Exception:  # noqa: BLE001
        return None


def rel_to(base: tuple[float, float, float], p: tuple[float, float, float]) -> tuple[float, ...]:
    """Pose ``p`` (map frame) expressed relative to ``base`` (inverse of :func:`compose`)."""
    dx, dy = p[0] - base[0], p[1] - base[1]
    c, s = math.cos(base[2]), math.sin(base[2])
    return c * dx + s * dy, -s * dx + c * dy, wrap(p[2] - base[2])


def start_from_dock(robot: Robot, dock: tuple[float, float, float]) -> str:
    """Localization on a saved map, robot on its dock: set the initial pose to the dock pose
    recorded during the scan (what the operator does with "2D Pose Estimate"), wait for Nav2 and
    undock. Returns the undock status."""
    if robot.sim:
        robot.wait_sim_clock()
    robot.wait_for("AMCL active", lambda: robot.lifecycle_active("amcl"), 600)
    robot.log(f"initial pose = dock pose from the scan {dock}")
    robot.set_initial_pose(dock)
    robot.wait_nav2()  # Nav2 finishes activating once AMCL publishes map -> odom
    status = robot.undock()
    robot.log(f"undock: {status}")
    return status


TAGS = "results/field/tags.yaml"  # scan: map, dock, pre_dock; teach: tags (one pose per place)


def load_tags(path: str | Path = TAGS) -> dict:
    """The scan / teach record (see :data:`TAGS`)."""
    import yaml

    from clarify_nav.config import resolve

    return yaml.safe_load(resolve(path).read_text())


def save_tags(doc: dict, path: str | Path = TAGS) -> None:
    import yaml

    from clarify_nav.config import resolve

    ensure_dir(resolve(path).parent)
    resolve(path).write_text(yaml.safe_dump(doc, sort_keys=False))


def as_pose(d: dict) -> tuple[float, float, float]:
    return d["x"], d["y"], d["yaw"]


def pose_dict(p) -> dict:
    return {"x": round(p[0], 3), "y": round(p[1], 3), "yaw": round(p[2], 3)}


def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p
