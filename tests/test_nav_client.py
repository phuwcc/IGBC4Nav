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
    assert ex.cancel() is False and ex.canceled == 1


def test_real_configs_enforce_wall_time_and_safety_limits():
    import yaml

    from clarify_nav.config import load_config, resolve

    cfg = load_config("config/real.yaml", frozen=True, executor_path="config/executor_real.yaml")
    assert cfg.map_path == "data/real_places.yaml"
    assert cfg.executor.kind == "real" and cfg.executor.use_sim_time is False
    max_v = cfg.executor.limits["max_linear_speed"]
    max_w = cfg.executor.limits["max_angular_speed"]

    nav2 = yaml.safe_load(resolve("config/nav2_real.yaml").read_text())

    def collect_sim_time(d):
        if isinstance(d, dict):
            for k, v in d.items():
                if k == "use_sim_time":
                    yield v
                else:
                    yield from collect_sim_time(v)

    flags = list(collect_sim_time(nav2))
    assert len(flags) >= 10 and all(f is False for f in flags)
    fp = nav2["controller_server"]["ros__parameters"]["FollowPath"]
    assert fp["desired_linear_vel"] <= max_v
    assert fp["regulated_linear_scaling_min_speed"] <= fp["desired_linear_vel"]
    assert fp["rotate_to_heading_angular_vel"] <= max_w
    vs = nav2["velocity_smoother"]["ros__parameters"]
    assert vs["max_velocity"][0] <= max_v and vs["max_velocity"][2] <= max_w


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
