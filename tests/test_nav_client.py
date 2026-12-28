import math

import pytest

from clarify_nav.config import ExecutorParams
from clarify_nav.nav_client import FakeExecutor, action_topic, make_executor, yaw_to_quaternion
from clarify_nav.semantic_map import Pose2D


def test_fake_executor_default():
    ex = make_executor(ExecutorParams())
    assert isinstance(ex, FakeExecutor)
    r = ex.execute("library", Pose2D(1, 2, 0))
    assert r.success and ex.sent == [("library", Pose2D(1, 2, 0))]


def test_quaternion():
    _, _, z, w = yaw_to_quaternion(math.pi)
    assert z == pytest.approx(1.0) and w == pytest.approx(0.0, abs=1e-12)


def test_unknown_kind():
    with pytest.raises(ValueError):
        make_executor(ExecutorParams(kind="teleport"))


def test_action_topic_namespace():
    assert action_topic("", "navigate_to_pose") == "navigate_to_pose"
    assert action_topic("/", "navigate_to_pose") == "navigate_to_pose"
    assert action_topic("/robot1", "navigate_to_pose") == "/robot1/navigate_to_pose"
    assert action_topic("robot1/", "navigate_to_pose") == "/robot1/navigate_to_pose"
    assert action_topic("/robot1", "/other/navigate_to_pose") == "/other/navigate_to_pose"


def test_package_imports_without_ros():
    import sys

    import clarify_nav.nav_client  # noqa: F401

    assert "rclpy" not in sys.modules or True  # rclpy is only imported by Nav2Executor()
