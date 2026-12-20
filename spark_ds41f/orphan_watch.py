"""Foreground observation of one explicitly authorized serving launch."""
from __future__ import annotations

import math
import re
import subprocess
import sys
import time

import spark_ds41f as spark
from . import lab, model_watch, orphan_workers


def local(*command):
    result = subprocess.run(command, capture_output=True, text=True, timeout=10)
    if result.returncode:
        raise RuntimeError(f"cannot verify head via {command[0]}")
    return result.stdout.strip()


def guard_invocation(name, container_id):
    if local("docker", "inspect", "--type", "container", "--format", "{{.Id}}", name) != container_id:
        raise RuntimeError("local Docker does not match the configured head")
    unit = name + "-memguard.service"
    # Read the invocation and phase together, so the watch cannot authorize the
    # startup guard that a completed start replaces with the steady guard.
    properties = local("systemctl", "show", "--property=InvocationID",
                       "--property=ActiveState", "--property=Environment", unit)
    values = dict(line.split("=", 1) for line in properties.splitlines() if "=" in line)
    invocation = values.get("InvocationID", "")
    if (values.get("ActiveState") != "active"
            or not re.fullmatch("[0-9a-f]{32}", invocation) or invocation == "0" * 32):
        raise RuntimeError("missing head guard invocation ID")
    environment = dict(item.split("=", 1) for item in values.get("Environment", "").split() if "=" in item)
    if environment.get("MEMGUARD_PHASE") != "steady":
        raise RuntimeError("head guard is not the steady guard")
    try:
        interval = float(environment["INTERVAL"])
    except (KeyError, ValueError):
        raise RuntimeError("missing head guard interval") from None
    if not math.isfinite(interval) or interval <= 0:
        raise RuntimeError("invalid head guard interval")
    return invocation, interval


def unavailable(config, nodes, armed):
    """Health signals are advisory. A lost management link cannot authorize a stop."""
    port = lab.serving_port(config)
    if model_watch.failure("http://127.0.0.1:" + port, "deepseek-v4.1-flash", 5):
        yield "head API"
    for node in nodes["nodes"]:
        if node["head"]:
            continue
        rank = armed[node["rank"]]
        try:
            probe = spark.run_ssh(nodes, node, "docker", "inspect", "--type", "container", "--format",
                                  "{{.Id}} {{.State.Running}} {{.State.StartedAt}}",
                                  config["container"]["name"], timeout=5)
            if probe.returncode == 0 and probe.stdout.strip() == f"{rank.container_id} true {rank.started}":
                continue
        except (OSError, subprocess.TimeoutExpired):
            pass
        yield f"rank {node['rank']}"


def wait_for_exit(container_id, health):
    # A failed model probe is an alert only. Docker must observe the exact
    # container exit. Closing the watcher only cancels the local wait client.
    with subprocess.Popen(["docker", "wait", container_id], stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, text=True) as child:
        missing = set()
        try:
            while True:
                try:
                    output, _ = child.communicate(timeout=10)
                    break
                except subprocess.TimeoutExpired:
                    current = set(health())
                    for target in sorted(current - missing):
                        print(f"WARN: cannot confirm {target}; still waiting for head exit", file=sys.stderr)
                    for target in sorted(missing - current):
                        print(f"{target} responding again", flush=True)
                    missing = current
        finally:
            if child.poll() is None:
                child.kill()
    if child.returncode or not re.fullmatch(r"[0-9]{1,3}", output.strip()):
        raise RuntimeError("docker wait failed or returned an unknown exit code")
    return int(output.strip())


def confirm_guard(name, invocation, head, interval):
    # A coordinated stop disarms the steady guard first. Match the guard
    # invocation that saw this launch, not merely a name or an exit code.
    # The guard polls every interval, so allow its next sample plus a margin.
    if not head.finished or head.finished.startswith("0001-"):
        raise RuntimeError("missing head finish time")
    expected = (f"unexpected exit of {name} during steady serving (container exit={head.exit_code})"
                f" oom={str(head.oom).lower()} finished={head.finished} image_id={head.image}")
    for attempt in range(6 + math.ceil(interval)):
        if attempt:
            time.sleep(1)
        lines = local("journalctl", "-q", "-b", "--no-pager", "-n", "50", "-o", "cat",
                      "_SYSTEMD_INVOCATION_ID=" + invocation)
        if expected in lines.splitlines():
            return
    raise RuntimeError("no matching unexpected exit from the armed steady guard; check status manually")


def watch(args, config, nodes, profile, shape):
    armed = orphan_workers.survey(config, nodes, profile, arming=True)
    name = config["container"]["name"]
    head_id = armed[0].container_id
    invocation, interval = guard_invocation(name, head_id)
    print(f"live:    running: {spark.engine_text(shape)}, launch {armed[0].launch}")
    print("shape:   unchanged")
    if not args.apply:
        print("plan only; --apply watches this launch and stops surviving workers on a confirmed head crash")
        return None
    print("watching this launch only; Ctrl-C cancels the wait", flush=True)
    try:
        code = wait_for_exit(head_id, lambda: unavailable(config, nodes, armed))
    except KeyboardInterrupt:
        print("watch cancelled; leaving workers untouched")
        return None
    if code == 0:
        print("head exited cleanly; leaving workers untouched")
        return None

    # No lab lock or reservation is held during the wait. Do not follow
    # replacements or allow a later crash to inherit this authorization.
    current = orphan_workers.survey(config, nodes, profile)
    head = current[0]
    if head.exit_code != code or current.keys() != armed.keys():
        raise RuntimeError("head exit or rank set differs from the watch")
    for rank, before in armed.items():
        after = current[rank]
        if not after.running:
            before = before._replace(running=False, exit_code=after.exit_code,
                                     finished=after.finished, oom=after.oom)
        if after != before:
            raise RuntimeError(f"watched rank {rank} changed; cleanup cancelled")
    confirm_guard(name, invocation, head, interval)
    return current
