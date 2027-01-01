"""Terminal client for the clarify_nav ROS node (run via scripts/sim_chat.sh).

Type a command; the robot's questions appear with their options; type an answer (or
"I don't know"). The final goal and the Nav2 result are printed. Empty line or Ctrl+C quits.
"""

from __future__ import annotations

import json
import queue
import threading

import rclpy
from rclpy.executors import SingleThreadedExecutor
from std_msgs.msg import String

END_EVENTS = {"nav_result", "no_match", "unresolved", "busy"}


def main() -> None:
    rclpy.init()
    node = rclpy.create_node("clarify_chat")
    events: queue.Queue[tuple[str, dict]] = queue.Queue()
    for topic, kind in (("/clarify/question", "q"), ("/clarify/status", "s")):
        node.create_subscription(
            String, topic, lambda m, k=kind: events.put((k, json.loads(m.data))), 10
        )
    pub_cmd = node.create_publisher(String, "/clarify/command", 10)
    pub_ans = node.create_publisher(String, "/clarify/answer", 10)
    pub_cancel = node.create_publisher(String, "/clarify/cancel", 10)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    spinner = threading.Thread(target=executor.spin, daemon=True)
    spinner.start()
    print("Waiting for the clarify_nav node ...")
    while pub_cmd.get_subscription_count() == 0:
        threading.Event().wait(0.5)
    print("Ready. Type a command, e.g. 'take me to the meeting room' (empty line quits).")
    try:
        while True:
            cmd = input("\nYOU  : ").strip()
            if not cmd:
                break
            pub_cmd.publish(String(data=cmd))
            navigating = False
            try:
                while True:
                    kind, ev = events.get()
                    if kind == "q":
                        opts = ", ".join(o["label"] for o in ev["options"])
                        print(f"ROBOT: {ev['text']}  [{opts}, {ev['unknown']}]")
                        pub_ans.publish(String(data=input("YOU  : ")))
                        continue
                    e = ev.get("event")
                    if e == "understood":
                        names = ", ".join(ev["candidates"]) or "-"
                        print(f"       (scores from {ev['source']}; candidates: {names})")
                    elif e == "unrecognised_answer":
                        print("ROBOT: Sorry, I did not understand. Please pick one of the options.")
                    elif e == "goal":
                        navigating = True
                        print(
                            f"ROBOT: Going to {ev['goal']} (p_max {ev['p_max']}) ... "
                            "navigating (Ctrl+C cancels)"
                        )
                    elif e == "nav_result":
                        navigating = False
                        print(
                            f"ROBOT: Navigation {ev['nav_status']} in {ev['duration_s']} s "
                            f"{ev['error']}".rstrip()
                        )
                    elif e == "no_match":
                        print("ROBOT: Sorry, I could not find a matching place on my map.")
                    elif e == "unresolved":
                        print("ROBOT: Sorry, I am still not sure where you want to go.")
                    elif e == "busy":
                        print("ROBOT: I am still busy with the previous command.")
                    if e in END_EVENTS:
                        break
            except KeyboardInterrupt:
                if navigating:
                    print("\nCanceling active navigation goal ...")
                    pub_cancel.publish(String(data="cancel"))
                    threading.Event().wait(0.5)
                break
    except (KeyboardInterrupt, EOFError):
        pass
    # stop spinning before destroying the node (otherwise the process aborts on exit)
    executor.shutdown()
    spinner.join(timeout=2.0)
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
