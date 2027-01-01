"""Goal executors: ``fake`` (tests/experiments) and Nav2 (``sim`` and ``real`` share one class).

``Nav2Executor`` imports rclpy lazily so the package works without ROS 2. The ``real`` profile is
configuration only and has NOT been tested on a robot.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Protocol

from .config import ExecutorParams
from .semantic_map import Pose2D


@dataclass(frozen=True)
class NavResult:
    """Result of one navigation goal."""

    status: str  # succeeded | aborted | canceled | timeout | rejected | unavailable | error
    duration_s: float
    error: str = ""

    @property
    def success(self) -> bool:
        """True if Nav2 reported success."""
        return self.status == "succeeded"


class GoalExecutor(Protocol):
    """Anything that can drive the robot to a pose."""

    def execute(self, place_id: str, pose: Pose2D) -> NavResult:
        """Send a goal and block until it finishes (or times out)."""
        ...

    def cancel(self) -> bool:
        """Cancel an in-flight goal, if any."""
        ...

    def close(self) -> None:
        """Release resources."""
        ...


class FakeExecutor:
    """Deterministic executor: always succeeds instantly and records the goals."""

    def __init__(self, params: ExecutorParams | None = None) -> None:
        self.params = params or ExecutorParams()
        self.sent: list[tuple[str, Pose2D]] = []
        self.canceled: int = 0

    def execute(self, place_id: str, pose: Pose2D) -> NavResult:
        """Record the goal and report success."""
        self.sent.append((place_id, pose))
        return NavResult("succeeded", 0.0)

    def cancel(self) -> bool:
        """Record a cancel request."""
        self.canceled += 1
        return False

    def close(self) -> None:
        """Nothing to release."""


def yaw_to_quaternion(yaw: float) -> tuple[float, float, float, float]:
    """(x, y, z, w) quaternion for a rotation about z."""
    return 0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)


def action_topic(namespace: str, action_name: str) -> str:
    """Resolve ``action_name`` under ``namespace`` when ``action_name`` is relative."""
    ns = namespace.strip("/")
    if not ns or action_name.startswith("/"):
        return action_name
    return f"/{ns}/{action_name}"


#: action_msgs/GoalStatus codes -> our status strings
_STATUS = {4: "succeeded", 5: "canceled", 6: "aborted"}


class Nav2Executor:
    """rclpy action client for ``nav2_msgs/action/NavigateToPose`` (lazy import).

    Used for both ``sim`` and ``real``; they differ only in :class:`ExecutorParams`.
    """

    def __init__(self, params: ExecutorParams, node: object | None = None) -> None:
        import rclpy  # noqa: PLC0415  (lazy: ROS 2 optional)
        from nav2_msgs.action import NavigateToPose  # noqa: PLC0415
        from rclpy.action import ActionClient  # noqa: PLC0415
        from rclpy.parameter import Parameter  # noqa: PLC0415

        self.params = params
        self._rclpy = rclpy
        self._msg = NavigateToPose
        self._own_node = node is None
        ns = params.namespace.strip("/")
        if self._own_node:
            if not rclpy.ok():
                rclpy.init()
            node = rclpy.create_node(
                "clarify_nav_executor",
                namespace=f"/{ns}" if ns else "",
                parameter_overrides=[Parameter("use_sim_time", value=params.use_sim_time)],
            )
        self.node = node
        self.action_name = action_topic(params.namespace, params.action_name)
        self._client = ActionClient(node, NavigateToPose, self.action_name)
        self._lock = threading.Lock()
        self._active_handle: object | None = None
        self._cancel_event = threading.Event()

    def _spin_until(self, future: object, timeout: float, abort_on_cancel: bool = False) -> bool:
        end = time.monotonic() + timeout
        while not future.done():  # type: ignore[attr-defined]
            if abort_on_cancel and self._cancel_event.is_set():
                return False
            remaining = end - time.monotonic()
            if remaining <= 0:
                return False
            if self._own_node:
                self._rclpy.spin_once(self.node, timeout_sec=min(0.1, remaining))
            else:
                time.sleep(0.05)
        return True

    def execute(self, place_id: str, pose: Pose2D) -> NavResult:
        """Send a NavigateToPose goal; cancel it on timeout or operator cancel."""
        t0 = time.monotonic()
        self._cancel_event.clear()
        if not self._client.wait_for_server(timeout_sec=self.params.server_wait_s):
            return NavResult("unavailable", 0.0, "NavigateToPose server not available")
        goal = self._msg.Goal()
        goal.pose.header.frame_id = self.params.map_frame
        goal.pose.header.stamp = self.node.get_clock().now().to_msg()
        goal.pose.pose.position.x = float(pose.x)
        goal.pose.pose.position.y = float(pose.y)
        qx, qy, qz, qw = yaw_to_quaternion(pose.yaw)
        o = goal.pose.pose.orientation
        o.x, o.y, o.z, o.w = qx, qy, qz, qw
        send = self._client.send_goal_async(goal)
        if not self._spin_until(send, self.params.server_wait_s):
            return NavResult("error", time.monotonic() - t0, "send_goal timed out")
        handle = send.result()
        if handle is None or not handle.accepted:
            return NavResult("rejected", time.monotonic() - t0, "goal rejected")
        with self._lock:
            self._active_handle = handle
        try:
            res_f = handle.get_result_async()
            if not self._spin_until(res_f, self.params.timeout_s, abort_on_cancel=True):
                cancel_f = handle.cancel_goal_async()
                self._spin_until(cancel_f, 5.0)
                if self._cancel_event.is_set():
                    return NavResult("canceled", time.monotonic() - t0, "canceled by operator")
                return NavResult(
                    "timeout", time.monotonic() - t0, f"timeout {self.params.timeout_s}s"
                )
            res = res_f.result()
            status = _STATUS.get(int(res.status), f"status_{int(res.status)}")
            err = "" if status == "succeeded" else f"nav2 status {int(res.status)}"
            return NavResult(status, time.monotonic() - t0, err)
        finally:
            with self._lock:
                if self._active_handle is handle:
                    self._active_handle = None

    def cancel(self) -> bool:
        """Request cancellation of the active Nav2 goal, if one is in flight."""
        self._cancel_event.set()
        with self._lock:
            handle = self._active_handle
        if handle is None:
            return False
        cancel_f = handle.cancel_goal_async()  # type: ignore[attr-defined]
        self._spin_until(cancel_f, 3.0)
        return True

    def close(self) -> None:
        """Cancel any active goal, then destroy the client (and the node if we own it)."""
        self.cancel()
        self._client.destroy()
        if self._own_node:
            self.node.destroy_node()


def make_executor(params: ExecutorParams, node: object | None = None) -> GoalExecutor:
    """Factory for the ``executor: fake | sim | real`` config switch."""
    if params.kind == "fake":
        return FakeExecutor(params)
    if params.kind in ("sim", "real"):
        return Nav2Executor(params, node=node)
    raise ValueError(f"unknown executor kind {params.kind!r}")
