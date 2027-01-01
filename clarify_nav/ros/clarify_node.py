"""ROS 2 node: text command in, clarifying questions out, answers in, goal to Nav2.

Topics (std_msgs/String):
    ~ /clarify/command   in   English command, e.g. "take me to the meeting room"
    ~ /clarify/question  out  JSON {"text", "attr", "options": [{"value", "label"}], "unknown"}
    ~ /clarify/answer    in   free text or an option value / label; "I don't know" allowed
    ~ /clarify/cancel    in   cancel an in-flight Nav2 goal immediately
    ~ /clarify/status    out  JSON status events (grounding, goal, nav result, unresolved, ...)

It runs the same dialogue code as the experiments (condition E by default; if the LLM server is
not reachable, the scores come from TF-IDF and the "understood" event says so). Goals go through
the configured executor (fake | sim | real); sim and real both use ``Nav2Executor``.

Run:  python -m clarify_nav.ros.clarify_node --ros-args -p executor_config:=config/executor_sim.yaml
"""

from __future__ import annotations

import json
import queue
import signal
import threading
import time

import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import String

from clarify_nav.config import FROZEN_PARAMS, load_config, resolve
from clarify_nav.nav_client import make_executor
from clarify_nav.policy import condition_by_name
from clarify_nav.question import INVALID, UNKNOWN_LABEL, Question
from clarify_nav.semantic_map import load_map, load_pose_overlay
from clarify_nav.session import Session


class ClarifyNode(Node):
    """Dialogue manager node."""

    def __init__(self) -> None:
        super().__init__("clarify_nav")
        p = {
            "config": "",
            "executor_config": "config/executor_fake.yaml",
            "poses": "",
            "condition": "E",
            "lang": "en",
            "answer_timeout_s": 60.0,
            "llm_cache": "",  # own response cache file, e.g. for the field run
        }
        for k, v in p.items():
            self.declare_parameter(k, v)
        g = lambda k: self.get_parameter(k).value  # noqa: E731
        self.cfg = load_config(
            g("config") or None,
            frozen=FROZEN_PARAMS.exists(),
            executor_path=g("executor_config") or None,
        )
        smap = load_map(self.cfg.map_path)
        poses_arg = g("poses")
        if not poses_arg and self.cfg.executor.kind == "real":
            if resolve("data/real_poses.yaml").exists():
                poses_arg = "data/real_poses.yaml"
            elif self.cfg.map_path == "data/places.yaml":
                raise SystemExit(
                    "refusing real executor with placeholder poses in data/places.yaml: "
                    "pass -p poses:=data/real_poses.yaml or -p config:=config/real.yaml"
                )
        if poses_arg:
            smap = smap.with_poses(load_pose_overlay(poses_arg))
        self.smap = smap
        self.cond = condition_by_name(g("condition"))
        cache = g("llm_cache") or (
            "data/llm_cache/real_live.jsonl" if self.cfg.executor.kind == "real" else None
        )
        self.session = Session(self.cfg, smap, self.cond, llm_cache=cache)
        self.lang = g("lang")
        self.timeout = float(g("answer_timeout_s"))
        self.executor_ = make_executor(self.cfg.executor, node=self)
        cb = ReentrantCallbackGroup()
        self.pub_q = self.create_publisher(String, "/clarify/question", 10)
        self.pub_s = self.create_publisher(String, "/clarify/status", 10)
        self.create_subscription(String, "/clarify/command", self.on_command, 10, callback_group=cb)
        self.create_subscription(String, "/clarify/answer", self.on_answer, 10, callback_group=cb)
        self.create_subscription(String, "/clarify/cancel", self.on_cancel, 10, callback_group=cb)
        self._answers: queue.Queue[str] = queue.Queue()
        self._busy = threading.Lock()
        self.get_logger().info(
            f"clarify_nav ready: condition={self.cond.name} executor={self.cfg.executor.kind}"
        )

    # ------------------------------------------------------------------ io
    def status(self, **kw: object) -> None:
        self.pub_s.publish(String(data=json.dumps(kw)))
        self.get_logger().info(f"status {kw}")

    def on_answer(self, msg: String) -> None:
        self._answers.put(msg.data)

    def on_cancel(self, _msg: String) -> None:
        if self.executor_.cancel():
            self.status(event="cancel_requested")

    def on_command(self, msg: String) -> None:
        if not self._busy.acquire(blocking=False):
            self.status(event="busy", command=msg.data)
            return
        threading.Thread(target=self._dialogue, args=(msg.data,), daemon=True).start()

    def _ask(self, q: Question) -> str | None:
        payload = {
            "text": q.text,
            "attr": q.attr,
            "options": [
                {"value": o, "label": self.smap.label(q.attr, o, self.lang)} for o in q.options
            ],
            "unknown": UNKNOWN_LABEL[self.lang],
        }
        for _attempt in range(2):  # re-ask once on an unrecognised answer
            while not self._answers.empty():
                self._answers.get_nowait()
            self.pub_q.publish(String(data=json.dumps(payload)))
            try:
                text = self._answers.get(timeout=self.timeout)
            except queue.Empty:
                return None
            ans = self.session.parse(text, q)
            if ans != INVALID:
                return ans
            self.status(event="unrecognised_answer", answer=text)
        return None

    def _dialogue(self, command: str) -> None:
        try:
            res = self.session.run(command, self._ask)
            self.status(
                event="understood",
                command=command,
                source=res.info.get("source"),
                candidates=list(res.candidate_ids),
                errors=list(res.info.get("errors") or []),  # e.g. why the LLM was not used
            )
            if res.status != "goal":
                self.status(event=res.status, turns=res.turns)
                return
            place = self.smap.get(res.goal_id)
            self.status(
                event="goal",
                goal=res.goal_id,
                turns=res.turns,
                p_max=round(res.p_max_final, 3),
                pose=[place.pose.x, place.pose.y, place.pose.yaw],
            )
            nav = self.executor_.execute(place.id, place.pose)
            self.status(
                event="nav_result",
                goal=place.id,
                nav_status=nav.status,
                duration_s=round(nav.duration_s, 2),
                error=nav.error,
            )
        finally:
            self._busy.release()


def main() -> None:
    rclpy.init()
    node = ClarifyNode()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    stop = threading.Event()

    def _handle_sig(_signum: int, _frame: object) -> None:
        stop.set()
        node.executor_.cancel()
        ex.wake()

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)
    try:
        while rclpy.ok() and not stop.is_set():
            ex.spin_once(timeout_sec=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        if node.executor_.cancel():
            end = time.monotonic() + 2.0
            while time.monotonic() < end:
                ex.spin_once(timeout_sec=0.1)
        node.executor_.close()
        ex.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
