"""Run a fixed subset of TEST cases through condition E (cached LLM responses) and send each
resolved goal to Nav2 in the TurtleBot 4 SIMULATOR. Every row is labelled
"simulation" (never a real-robot result).

Prerequisite (separate terminal):  scripts/sim_up.sh false     # simulator + Nav2 + AMCL
Then:  source /opt/ros/humble/setup.bash && python -m experiments.run_sim
Nav2 baseline (week 1 of the proposal: three fixed goals, no dialogue):  ... --baseline
Dry run without ROS (fake executor):  python -m experiments.run_sim --dry-run

Output: results/sim/runs_sim.csv (same trace columns as runs.csv + nav columns) and manifest.json.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import replace

import numpy as np
import pandas as pd

from clarify_nav.cases import load_cases
from clarify_nav.config import load_config, resolve
from clarify_nav.llm import LLMClient
from clarify_nav.metrics import outcome
from clarify_nav.nav_client import FakeExecutor, make_executor, yaw_to_quaternion
from clarify_nav.policy import condition_by_name
from clarify_nav.runner import Grounders, case_rng, run_case
from clarify_nav.semantic_map import load_map, load_pose_overlay
from clarify_nav.user_sim import SimulatedUser
from experiments.field_common import check_real_network
from experiments.run_grid import git_commit, verify_frozen

# fixed before running: 6 ambiguous (one per place group + one cross-type), 3 clear, 1 no match
SUBSET = ("t01", "t12", "t14", "t20", "t23", "t25", "t31", "t36", "t38", "t41")
BASELINE = ("meeting_room_a", "library", "it_helpdesk")


def gazebo_pose(world: str, model: str = "turtlebot4") -> tuple[float, float, float]:
    """Ground-truth (x, y, yaw) of a model from Ignition (SIMULATION ONLY: used to initialise
    AMCL, since a wrong (0, 0, 0) guess left AMCL ~1 m off and every trajectory in collision)."""
    import re
    import subprocess

    out = subprocess.run(
        ["ign", "topic", "-e", "-t", f"/world/{world}/pose/info", "-n", "1"],
        capture_output=True,
        text=True,
        timeout=20,
    ).stdout
    block = out.split(f'name: "{model}"', 1)[1].split("name:", 1)[0]

    def num(key: str, section: str) -> float:
        sec = block.split(section, 1)[1] if section in block else ""
        m = re.search(rf"\b{key}: (-?[0-9.e+-]+)", sec)
        return float(m.group(1)) if m else 0.0

    x, y = num("x", "position"), num("y", "position")
    qz, qw = num("z", "orientation"), num("w", "orientation") or 1.0
    return x, y, 2.0 * math.atan2(qz, qw)


def prepare_sim(
    initial: tuple[float, float, float] | None, world: str, undock_timeout: float = 60.0
) -> list[str]:
    """Undock, then publish the AMCL initial pose (ground truth from Gazebo unless given) and
    request no-motion updates so AMCL converges (simulation setup only)."""
    import rclpy
    from geometry_msgs.msg import PoseWithCovarianceStamped
    from rclpy.action import ActionClient
    from std_srvs.srv import Empty

    notes = []
    if not rclpy.ok():
        rclpy.init()
    node = rclpy.create_node("run_sim_setup")
    try:
        from irobot_create_msgs.action import Undock

        cli = ActionClient(node, Undock, "undock")
        if cli.wait_for_server(timeout_sec=10.0):
            f = cli.send_goal_async(Undock.Goal())
            rclpy.spin_until_future_complete(node, f, timeout_sec=10.0)
            if f.result() is not None and f.result().accepted:
                r = f.result().get_result_async()
                rclpy.spin_until_future_complete(node, r, timeout_sec=undock_timeout)
                notes.append("undock: done")
        else:
            notes.append("undock: server not available")
    except ImportError:
        notes.append("undock: irobot_create_msgs not available")
    if initial is None:
        initial = gazebo_pose(world)
        notes.append(
            f"initial pose from Gazebo ground truth: {tuple(round(v, 3) for v in initial)}"
        )
    pub = node.create_publisher(PoseWithCovarianceStamped, "/initialpose", 10)
    msg = PoseWithCovarianceStamped()
    msg.header.frame_id = "map"
    msg.pose.pose.position.x, msg.pose.pose.position.y = initial[0], initial[1]
    _, _, z, w = yaw_to_quaternion(initial[2])
    msg.pose.pose.orientation.z, msg.pose.pose.orientation.w = z, w
    msg.pose.covariance[0] = msg.pose.covariance[7] = 0.05
    msg.pose.covariance[35] = 0.02
    for _ in range(5):  # zero stamp = "latest": the setup node runs on wall time, AMCL on sim time
        pub.publish(msg)
        rclpy.spin_once(node, timeout_sec=0.5)
    notes.append(f"initial pose published at {tuple(round(v, 3) for v in initial)}")
    nomo = node.create_client(Empty, "request_nomotion_update")
    if nomo.wait_for_service(timeout_sec=5.0):
        for _ in range(15):
            f = nomo.call_async(Empty.Request())
            rclpy.spin_until_future_complete(node, f, timeout_sec=2.0)
            time.sleep(0.2)
        notes.append("amcl: 15 no-motion updates requested")
    time.sleep(2.0)
    node.destroy_node()
    return notes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--cases", nargs="*", default=list(SUBSET))
    ap.add_argument("--cases-file", default="data/test.json")
    ap.add_argument("--config", default=None, help="model config YAML (e.g. config/real.yaml)")
    ap.add_argument("--eps-true", type=float, default=0.0)
    ap.add_argument("--p-unknown", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--executor", default=None)
    ap.add_argument("--poses", default=None)
    ap.add_argument(
        "--initial",
        type=float,
        nargs=3,
        default=None,
        help="AMCL initial pose x y yaw (default: Gazebo ground truth in sim; skipped with --real)",
    )
    ap.add_argument("--world", default="office")
    ap.add_argument("--out", default=None)
    ap.add_argument("--condition", default=None, help="default: E, or C without LLM responses")
    ap.add_argument("--repeats", type=int, default=1, help="run the case list this many times")
    ap.add_argument("--baseline", action="store_true", help="three goals, no dialogue")
    ap.add_argument("--real", action="store_true", help="real robot: no Gazebo setup, label 'real'")
    ap.add_argument("--dry-run", action="store_true", help="fake executor, no ROS")
    args = ap.parse_args()

    exec_path = args.executor or (
        "config/executor_real.yaml" if args.real else "config/executor_sim.yaml"
    )
    poses_path = args.poses or ("data/real_poses.yaml" if args.real else "data/sim_poses.yaml")
    out_path = args.out or ("results/real" if args.real else "results/sim")
    cfg_path = args.config
    if cfg_path is None and args.real and resolve("data/real_places.yaml").exists():
        cfg_path = "config/real.yaml"

    if not args.real and cfg_path is None and args.cases_file == "data/test.json":
        fz = verify_frozen(resolve("data/frozen_params.yaml"), "test")
    else:
        import yaml

        fz = yaml.safe_load(resolve("data/frozen_params.yaml").read_text())
    cfg = load_config(cfg_path, frozen=True, executor_path=exec_path)
    if cfg.executor.kind == "real" and not args.real and not args.dry_run:
        raise SystemExit("pass --real explicitly when using a real-robot executor config")
    if args.real and cfg.executor.kind != "real" and not args.dry_run:
        raise SystemExit(f"--real requires executor.kind == 'real', got {cfg.executor.kind!r}")
    smap = load_map(cfg.map_path).with_poses(load_pose_overlay(poses_path))
    grounders = Grounders(smap, cfg, LLMClient(cfg.llm, cache_only=not args.real))
    cond = condition_by_name(args.condition or ("E" if fz["llm_recorded"] else "C"))
    by_id = {c.id: c for c in load_cases(args.cases_file)}
    cases = [by_id[i] for i in args.cases]
    notes: list[str] = []
    if args.dry_run:
        executor = FakeExecutor(replace(cfg.executor, kind="fake"))
        label = "real-dryrun(fake executor)" if args.real else "simulation-dryrun(fake executor)"
    elif args.real:
        check_real_network()
        notes.append("real robot: operator localized in RViz and undocked beforehand")
        executor = make_executor(cfg.executor)
        label = "real"
    else:
        notes += prepare_sim(tuple(args.initial) if args.initial else None, args.world)
        executor = make_executor(cfg.executor)
        label = "simulation"
    out = resolve(out_path)
    out.mkdir(parents=True, exist_ok=True)
    if args.baseline:
        rows = []
        for pid in BASELINE:
            nav = executor.execute(pid, smap.get(pid).pose)
            rows.append({"label": label, "goal_id": pid, **nav.__dict__})
            print(f"[{label}] baseline {pid}: {nav.status} {nav.duration_s:.1f}s", flush=True)
        executor.close()
        stem = "baseline_dryrun" if args.dry_run else "baseline"
        pd.DataFrame(rows).to_csv(out / f"{stem}.csv", index=False)
        return
    rows = []
    for k, case in [(k, c) for _ in range(args.repeats) for k, c in enumerate(cases)]:
        target = smap.get(case.target) if case.target else None
        user = SimulatedUser(
            target, args.eps_true, args.p_unknown, case_rng(args.seed, (0,), k), case.unknown_attrs
        )
        t0 = time.perf_counter()
        res = run_case(case.command, cond, cfg, smap, grounders, user)
        dt = (time.perf_counter() - t0) * 1e3
        row = {
            "label": label,
            "condition": cond.name,
            "run": len(rows) // len(cases) + 1,
            "eps_true": args.eps_true,
            "p_unknown": args.p_unknown,
            "seed": args.seed,
            **outcome(case, res),
            "policy_ms": round(dt, 3),
        }
        if res.status == "goal":
            pose = smap.get(res.goal_id).pose
            nav = executor.execute(res.goal_id, pose)
            row.update(
                goal_x=pose.x,
                goal_y=pose.y,
                nav_status=nav.status,
                nav_success=int(nav.success),
                nav_duration_s=round(nav.duration_s, 2),
                nav_error=nav.error,
            )
        else:
            row.update(
                goal_x=math.nan,
                goal_y=math.nan,
                nav_status="not_sent",
                nav_success=0,
                nav_duration_s=0.0,
                nav_error="",
            )
        print(
            f"[{label}] {case.id} '{case.command}' -> {res.status} {res.goal_id} "
            f"turns={res.turns} nav={row['nav_status']} {row['nav_duration_s']}s",
            flush=True,
        )
        rows.append(row)
    executor.close()
    base_stem = "runs_real" if args.real else "runs_sim"
    stem = f"{base_stem}_dryrun" if args.dry_run else base_stem
    df = pd.DataFrame(rows)
    df.to_csv(out / f"{stem}.csv", index=False)
    sent = df[df.nav_status != "not_sent"]
    summary = {
        "label": label,
        "n_cases": len(df),
        "goal_accuracy_target_cases": float(df[df.case_type != "no_match"].correct.mean()),
        "n_goals_sent": len(sent),
        "nav_success_rate": float(sent.nav_success.mean()) if len(sent) else math.nan,
        "nav_duration_s_mean": float(sent.nav_duration_s.mean()) if len(sent) else math.nan,
        "nav_duration_s_median": float(np.median(sent.nav_duration_s)) if len(sent) else math.nan,
    }
    manifest = {
        "label": label,
        "cases": args.cases,
        "executor": cfg.executor.__dict__,
        "poses": poses_path,
        "condition": cond.name,
        "repeats": args.repeats,
        "frozen_policy": fz["policy"],
        "notes": notes,
        "git_commit": git_commit(),
        "summary": summary,
        "disclaimer": (
            "Real TurtleBot 4 run."
            if args.real and not args.dry_run
            else "Simulator / dry-run results only. No real-robot run was performed."
        ),
    }
    (out / f"manifest_{stem}.json").write_text(json.dumps(manifest, indent=1, default=str) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
