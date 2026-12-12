"""One operator-authorized production recovery after a confirmed clean exit."""
from __future__ import annotations

import argparse
import json
import socket
import subprocess
import threading

from . import cluster, lab, model_watch


def available():
    if lab.read_hold() is not None or any(p.exists() for p in (lab.REQUEST, lab.LEGACY_REQUEST)):
        raise RuntimeError("hold or pending request on head")


def confirm_exit(config, nodes, expected_id=None):
    """Require the same retained, stopped production container at both checks."""
    head = cluster.head_node(nodes)
    if socket.gethostname().split(".")[0] != head["name"]:
        raise RuntimeError("run recovery on the configured head")
    for node in nodes["nodes"]:
        if node["head"]:
            continue
        result = cluster.run_ssh(nodes, node, "sh", "-c",
                                 'test ! -e "$HOME/spark-hold.json" && test ! -e "$HOME/spark3-hold.json"')
        if result.returncode:
            raise RuntimeError(f"unable to confirm an unreserved node on {node['name']}")
    output = subprocess.check_output(
        ["docker", "inspect", config["container"]["name"]], text=True, timeout=15)
    item, = json.loads(output)
    state, spec = item["State"], item["Config"]
    problems = []
    if (state.get("Status") != "exited" or state.get("ExitCode") != 0
            or state["Running"] or state.get("OOMKilled")):
        problems.append(f"state={state.get('Status')} exit={state.get('ExitCode')} "
                        f"running={state['Running']} oom={state.get('OOMKilled', False)}")
    if spec["Image"] != config["container"]["image"]:
        problems.append("image differs")
    if (spec.get("Labels") or {}).get(cluster.PROFILE_LABEL) != cluster.DEFAULT_CLUSTER_CONFIG:
        problems.append("production profile label missing or different")
    planned = cluster.engine_shape(cluster.expected_command(config, head))
    changed = cluster.shape_changes({"shape": cluster.engine_shape(spec["Cmd"])}, planned)
    if changed:
        problems.append("shape differs in " + ", ".join(changed))
    if expected_id is not None and item["Id"] != expected_id:
        problems.append("container replaced during preflight")
    if problems:
        raise RuntimeError("recovery refused on head: " + "; ".join(problems)
                           + ". Check bin/spark status and the memguard journal.")
    if model_watch.failure("http://127.0.0.1:" + lab.serving_port(config),
                           "deepseek-v4.1-flash", 5) is None:
        raise RuntimeError("service already responding")
    return item["Id"]


def start_once(hold, command):
    stop = threading.Event()

    def heartbeat():
        while not stop.wait(60):
            if lab.read_hold() != hold:
                return
            hold["heartbeat"] = lab.now()
            lab.write_json_atomic(lab.HOLD, hold)

    # The caller holds hold_lock across the operation. Leave the reservation
    # intact for the operator if launch or live verification fails.
    lab.write_json_atomic(lab.HOLD, hold)
    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    try:
        status = lab.spark_cli(*command, "--apply")
        if status or not lab.production_live():
            reason = f"cluster start exit={status}" if status else "doctor --live failed"
            raise RuntimeError(f"recovery failed ({reason}), check all ranks before releasing the recovery hold")
    finally:
        stop.set()
        thread.join()
    if lab.read_hold() != hold:
        raise RuntimeError("reservation changed during recovery")
    lab.HOLD.unlink()


def recover(apply=False):
    with lab.hold_lock():
        available()
        config, nodes, _ = lab.production_configuration()
        container_id = confirm_exit(config, nodes)
        if lab.published_problems() or cluster.repository_dirty():
            raise RuntimeError("need a clean published production checkout on every node")
        args = ("--cluster-config", cluster.DEFAULT_CLUSTER_CONFIG, "cluster", "start", "--replace")
        plan = []
        if lab.spark_cli(*args, capture=plan) or not (
            any(line.startswith("live:") and "stopped:" in line for line in plan)
            and any(line.split() == ["shape:", "unchanged"] for line in plan)
            and "preflight: clean" in plan
            and not any("would refuse" in line for line in plan)
        ):
            raise RuntimeError("unsafe or incomplete recovery plan")
        if apply:
            confirm_exit(config, nodes, expected_id=container_id)
            available()
            hold = lab.new_hold(0, "operator recovery")
            hold["holder"] = "operator recovery " + hold["window"]
            start_once(hold, args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cluster-config", choices=[cluster.DEFAULT_CLUSTER_CONFIG], required=True)
    parser.add_argument("--apply", action="store_true")
    recover(parser.parse_args().apply)
