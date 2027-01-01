"""Field step 4: five typed commands on the scanned map (needs `scripts/field_up.sh nav`).

As on the robot: the robot is on its dock; the initial pose is the dock pose recorded during the
scan (what the operator sets with "2D Pose Estimate"), then it undocks. The clarify_nav ROS node
runs with live LLM calls (condition E) and the semantic map of step 2. A scripted operator types
each command and answers the robot's questions in free text, as a person who knows the target would.
After the five commands the robot drives back and docks.

    python -m experiments.field_nav

Output: results/field/runs_field.csv, results/field/manifest_field.json,
results/field/clarify_node.log. Ground-truth columns (gt_*, room_reached) are for scoring only.
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import subprocess
import sys
import time

import pandas as pd
import yaml

from clarify_nav.config import load_config, resolve
from clarify_nav.semantic_map import load_map
from experiments.field_common import (
    Robot,
    check_real_network,
    ensure_dir,
    ground_truth,
    rel_to,
    room_at,
    start_from_dock,
)
from experiments.run_grid import git_commit

#: Fixed before the run. Four commands are new; the first reuses the wording of t01 for a different
#: target room. Order = the robot's route through the floor.
COMMANDS = (
    ("take me to the meeting room", "meeting_room_d"),
    ("I need to find a restroom", "restroom_2"),
    ("can you bring me to the library", "library"),
    ("I have to print some documents", "printer_room_1"),
    ("go to the lab please", "vision_lab"),
)
END = {"nav_result", "no_match", "unresolved", "busy"}


def answer_text(attr: str, place, smap) -> str:
    """What a person who knows the target says (free text, parsed by the LLM in the node)."""
    if attr == "name":
        return place.name
    label = smap.label(attr, getattr(place, attr))
    return {
        "type": f"{label}",
        "area": f"it's in {label}",
        "landmark": f"the one near {label}",
    }.get(attr, label)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default=None, help="model config YAML (e.g. config/real.yaml)")
    ap.add_argument("--poses", default=None)
    ap.add_argument("--executor", default=None)
    ap.add_argument("--namespace", default="", help="robot namespace (e.g. /robot1)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--condition", default="E")
    ap.add_argument("--command-timeout", type=float, default=900.0, help="wall s per command")
    ap.add_argument("--real", action="store_true", help="real robot: wall time, no ground truth")
    ap.add_argument(
        "--skip-dock-init",
        action="store_true",
        help="skip automatic /initialpose + undock (operator already localized and undocked)",
    )
    ap.add_argument("--no-dock", action="store_true")
    args = ap.parse_args()

    if args.real:
        check_real_network()
    poses_path = args.poses or ("data/real_poses.yaml" if args.real else "data/field_poses.yaml")
    exec_path = args.executor or (
        "config/executor_real.yaml" if args.real else "config/executor_field.yaml"
    )
    out_path = args.out or ("results/real_field" if args.real else "results/field")
    cfg_path = args.config
    if cfg_path is None and args.real and resolve("data/real_places.yaml").exists():
        cfg_path = "config/real.yaml"
    llm_cache = (
        "data/llm_cache/real_field_gemini.jsonl"
        if args.real
        else "data/llm_cache/field_gemini.jsonl"
    )

    from std_msgs.msg import String

    out = ensure_dir(resolve(out_path))
    sem = yaml.safe_load(resolve(poses_path).read_text())
    cfg = load_config(cfg_path, executor_path=exec_path)
    ns = args.namespace or cfg.executor.namespace
    smap = load_map(cfg.map_path)
    missing = [t for _, t in COMMANDS if t not in sem["poses"]]
    if missing:
        raise SystemExit(f"refusing: no scanned pose for {missing}; rerun the scan")
    sim = not args.real
    robot = Robot(use_sim_time=sim, name="field_operator", namespace=ns)
    node_log = (out / "clarify_node.log").open("w")
    proc = None
    rows, notes = [], []
    try:
        dock = tuple(sem["dock"][k] for k in ("x", "y", "yaw")) if "dock" in sem else None
        gt_dock = ground_truth() if sim else None
        if args.skip_dock_init:
            notes.append("initial pose + undock skipped (--skip-dock-init)")
        elif dock is not None:
            notes.append(f"initial pose {dock}; undock {start_from_dock(robot, dock)}")
        else:
            raise SystemExit("no 'dock' entry in poses YAML; pass --skip-dock-init if ready")
        # the dialogue node, as started on the robot laptop (scripts/sim_chat.sh does the same)
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "clarify_nav.ros.clarify_node",
                "--ros-args",
                "-p",
                f"use_sim_time:={str(sim).lower()}",
                "-p",
                f"config:={cfg_path or ''}",
                "-p",
                f"executor_config:={exec_path}",
                "-p",
                f"poses:={poses_path}",
                "-p",
                f"condition:={args.condition}",
                "-p",
                "answer_timeout_s:=120.0",
                "-p",
                f"llm_cache:={llm_cache}",
            ],
            stdout=node_log,
            stderr=subprocess.STDOUT,
        )
        events: queue.Queue = queue.Queue()
        n = robot.node
        n.create_subscription(
            String, "/clarify/question", lambda m: events.put(("q", json.loads(m.data))), 10
        )
        n.create_subscription(
            String, "/clarify/status", lambda m: events.put(("s", json.loads(m.data))), 10
        )
        pub_cmd = n.create_publisher(String, "/clarify/command", 10)
        pub_ans = n.create_publisher(String, "/clarify/answer", 10)
        robot.wait_for("clarify_nav node", lambda: pub_cmd.get_subscription_count() > 0, 120)
        time.sleep(2.0)
        for k, (command, target_id) in enumerate(COMMANDS, 1):
            target = smap.get(target_id)
            robot.log(f"[{k}] YOU  : {command}   (target: {target.name})")
            t0 = time.monotonic()
            pub_cmd.publish(String(data=command))
            dialog, ev_final, goal_ev, understood = [], {}, {}, {}
            while True:
                try:
                    kind, ev = events.get(
                        timeout=max(1.0, args.command_timeout - (time.monotonic() - t0))
                    )
                except queue.Empty:
                    ev_final = {"event": "operator_timeout"}
                    break
                if kind == "q":
                    reply = answer_text(ev["attr"], target, smap)
                    opts = ", ".join(o["label"] for o in ev["options"])
                    robot.log(f"[{k}] ROBOT: {ev['text']}  [{opts}]")
                    robot.log(f"[{k}] YOU  : {reply}")
                    dialog.append(f"Q({ev['attr']}): {ev['text']} -> A: {reply}")
                    time.sleep(1.0)  # a person needs a moment to answer
                    pub_ans.publish(String(data=reply))
                    continue
                e = ev.get("event")
                if e == "understood":
                    understood = ev
                elif e == "goal":
                    goal_ev = ev
                    robot.log(f"[{k}] ROBOT: going to {ev['goal']} (p_max {ev['p_max']})")
                elif e == "unrecognised_answer":
                    dialog.append(f"unrecognised: {ev.get('answer')}")
                if e in END:
                    ev_final = ev
                    break
            dt = time.monotonic() - t0
            time.sleep(2.0)  # let AMCL settle after the stop
            est = robot.pose()
            gt = ground_truth() if sim else None
            goal_id = goal_ev.get("goal", "")
            row = {
                "label": "real" if args.real else "simulation (field: scanned map)",
                "k": k,
                "command": command,
                "target": target_id,
                "source": understood.get("source", ""),
                "llm_errors": " | ".join(understood.get("errors", [])),
                "candidates": "|".join(understood.get("candidates", [])),
                "turns": len(dialog),
                "dialog": " || ".join(dialog),
                "status": ev_final.get("event", ""),
                "goal_id": goal_id,
                "correct": int(goal_id == target_id),
                "p_max": goal_ev.get("p_max"),
                "nav_status": ev_final.get("nav_status", "not_sent"),
                "nav_duration_s": ev_final.get("duration_s"),
                "command_wall_s": round(dt, 1),
                "goal_x": (goal_ev.get("pose") or [None])[0],
                "goal_y": (goal_ev.get("pose") or [None, None])[1],
                "amcl_x": est[0] if est else None,
                "amcl_y": est[1] if est else None,
            }
            if est and goal_ev.get("pose"):
                row["amcl_to_goal_m"] = round(
                    math.hypot(est[0] - row["goal_x"], est[1] - row["goal_y"]), 3
                )
            if gt is not None and gt_dock is not None:
                row.update(
                    gt_x=round(gt[0], 3), gt_y=round(gt[1], 3), room_reached=room_at(gt[0], gt[1])
                )
                row["in_target_room"] = int(row["room_reached"] == target_id)
                if est:  # localization error: both poses relative to the dock
                    e_rel, g_rel = rel_to(dock, est), rel_to(gt_dock, gt)
                    row["loc_err_m"] = round(
                        math.hypot(e_rel[0] - g_rel[0], e_rel[1] - g_rel[1]), 3
                    )
            rows.append(row)
            robot.log(
                f"[{k}] -> {row['status']} {goal_id or '-'} nav={row['nav_status']} "
                f"{row['nav_duration_s']}s room={row.get('room_reached', '?')}"
            )
            pd.DataFrame(rows).to_csv(out / "runs_field.csv", index=False)
        back = "skipped"
        if not args.no_dock and "pre_dock" in sem:
            pre = sem["pre_dock"]
            back = robot.navigate(pre["x"], pre["y"], pre["yaw"], timeout=600)
            back = f"pre-dock {back}, dock {robot.dock()}"
            robot.log(back)
        df = pd.DataFrame(rows)
        summary = {
            "n_commands": len(df),
            "dialogue_correct": int(df.correct.sum()),
            "nav_succeeded": int((df.nav_status == "succeeded").sum()),
            "in_target_room": int(df.get("in_target_room", pd.Series(dtype=int)).sum()),
            "turns_mean": float(df.turns.mean()),
            "nav_duration_s_mean": float(pd.to_numeric(df.nav_duration_s).mean()),
            "loc_err_m_max": float(df["loc_err_m"].max()) if "loc_err_m" in df else None,
        }
        manifest = {
            "label": rows[0]["label"] if rows else "",
            "map": sem.get("map"),
            "poses": poses_path,
            "executor": exec_path,
            "condition": args.condition,
            "llm_model": cfg.llm.model,
            "commands": [list(c) for c in COMMANDS],
            "notes": notes,
            "return": back,
            "git_commit": git_commit(),
            "summary": summary,
            "disclaimer": (
                "Real TurtleBot 4 run."
                if args.real
                else "Simulator run following the real-robot steps. No real robot was used."
            ),
        }
        (out / "manifest_field.json").write_text(json.dumps(manifest, indent=1, default=str) + "\n")
        print(json.dumps(summary, indent=1))
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                proc.kill()
        node_log.close()
        robot.close()


if __name__ == "__main__":
    main()
