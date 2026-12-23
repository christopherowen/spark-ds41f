"""One operator-requested stop of the surviving workers of a failed launch."""
from __future__ import annotations

import concurrent.futures
import contextlib
import json
import os
import re
import socket
import subprocess
import sys
from typing import NamedTuple

import spark_ds41f as spark
from . import lab, model_watch


class Rank(NamedTuple):
    container_id: str
    launch: str
    image: str
    started: str
    running: bool
    exit_code: int
    left_out: str
    finished: str
    oom: bool


# `docker stop` allows the engine 60 s, then kills it; freeing its memory takes longer still.
STOP_TIMEOUT_SECONDS = 180


def left_out(config, node, command):
    """Which optional parts (the GLP vector, the LoRA adapter) the rank was started without,
    as `cluster start` does when their files are missing; None if ``command`` is not ours."""
    recipe = spark.cluster_recipe
    without_glp = recipe.without_glp(config)
    for parts, started in (("", config), ("GLP", without_glp), ("LoRA", recipe.without_lora(config)),
                           ("GLP and LoRA", recipe.without_lora(without_glp))):
        if command == spark.expected_command(started, node):
            return parts
    return None


def inspect_rank(config, nodes, node, profile):
    name = node["name"]
    result = spark.run_ssh(nodes, node, "docker", "inspect", "--type", "container",
                           config["container"]["name"], timeout=15)
    if result.returncode:
        raise RuntimeError(f"{name}: cannot inspect retained container")
    try:
        item, = json.loads(result.stdout)
        spec, state = item["Config"], item["State"]
        labels = spec.get("Labels") or {}
        parts = left_out(config, node, spec["Cmd"])
        if parts is None:
            raise RuntimeError(f"{name}: rank command differs")
        rank = Rank(item["Id"], labels.get(spark.LAUNCH_LABEL, ""), item["Image"],
                    state["StartedAt"], state["Running"], state["ExitCode"], parts,
                    state["FinishedAt"], state["OOMKilled"])
        if not re.fullmatch("[0-9a-f]{32}", rank.launch):
            raise RuntimeError(f"{name}: no valid launch ID, inspect the group manually")
        if (not re.fullmatch("[0-9a-f]{64}", rank.container_id)
                or not re.fullmatch("sha256:[0-9a-f]{64}", rank.image)
                or not rank.started or type(rank.running) is not bool or type(rank.exit_code) is not int
                or type(rank.oom) is not bool or not isinstance(rank.finished, str)
                or state["Status"] != ("running" if rank.running else "exited")
                or state.get("Restarting") or state.get("Paused")):
            raise RuntimeError(f"{name}: ambiguous container state")
        if item["HostConfig"]["RestartPolicy"]["Name"] not in ("", "no"):
            raise RuntimeError(f"{name}: automatic restart enabled")
        if labels.get(spark.PROFILE_LABEL) != profile or spec["Image"] != config["container"]["image"]:
            raise RuntimeError(f"{name}: profile or image differs")
    except (AttributeError, KeyError, TypeError, ValueError):
        raise RuntimeError(f"{name}: invalid Docker inspection") from None
    return rank


def check_head(owned=None):
    # Even an empty or malformed reservation belongs to someone else.
    for path in (lab.HOLD, lab.LEGACY_HOLD, lab.REQUEST, lab.LEGACY_REQUEST):
        if path == lab.HOLD and owned is not None:
            if path.is_symlink() or lab.read_hold(path) != owned:
                raise RuntimeError("cleanup hold changed")
            continue
        try:
            path.lstat()
        except FileNotFoundError:
            continue
        raise RuntimeError("hold or pending request on head")


def check_worker(nodes, node):
    result = spark.run_ssh(nodes, node, "sh", "-c",
                           'test -x "$HOME" && test ! -e "$HOME/spark-hold.json" && '
                           'test ! -e "$HOME/spark3-hold.json" && test ! -L "$HOME/spark-hold.json" && '
                           'test ! -L "$HOME/spark3-hold.json"', timeout=15)
    if result.returncode:
        raise RuntimeError(f"{node['name']}: cannot confirm an unreserved worker")


def require_closed_port(config):
    # Even a 503 from an unfamiliar service means the port has an owner.
    try:
        with socket.create_connection(("127.0.0.1", int(lab.serving_port(config))), timeout=3):
            raise RuntimeError("a local service still owns the serving port")
    except ConnectionRefusedError:
        return


def survey(config, nodes, profile, *, arming=False):
    check_head()
    # Inspect the head last, as close to the stop decision as possible.
    ranks = {}
    for node in spark.deployment_order(nodes):
        if not node["head"]:
            check_worker(nodes, node)
        ranks[node["rank"]] = inspect_rank(config, nodes, node, profile)
    if len({(r.launch, r.image, r.left_out) for r in ranks.values()}) != 1:
        raise RuntimeError("ranks belong to different launches, images, or GLP or LoRA configurations")
    if arming:
        if not all(r.running and r.exit_code == 0 and not r.oom for r in ranks.values()):
            raise RuntimeError("arm only while every rank is running")
        url = "http://127.0.0.1:" + lab.serving_port(config)
        if model_watch.failure(url, "deepseek-v4.1-flash", 5) is not None:
            raise RuntimeError("cannot arm while the model is unavailable")
    else:
        if ranks[0].running or ranks[0].exit_code <= 0:
            raise RuntimeError("need a retained head that exited nonzero")
        require_closed_port(config)
    return ranks


def require_head(config, nodes):
    group = nodes["nodes"]
    if (len(group) < 2 or sorted(n["rank"] for n in group) != list(range(len(group)))
            or any(n["head"] != (n["rank"] == 0) for n in group)):
        raise RuntimeError("need a complete multi-node group with rank zero as head")
    head = spark.head_node(nodes)
    # SSH aliases need not match the kernel hostname. The hold must also
    # live in the same user's home as the configured SSH account.
    boot = spark.local_boot_id()
    remote = spark.run_ssh(nodes, head, "cat", "/proc/sys/kernel/random/boot_id", timeout=15)
    user = spark.run_ssh(nodes, head, "id", "-u", timeout=15)
    if (not boot or remote.returncode or remote.stdout.strip() != boot
            or user.returncode or user.stdout.strip() != str(os.getuid())):
        raise RuntimeError("run as the configured user on the configured head")
    shape = spark.engine_shape(spark.expected_command(config, head))
    if shape["nodes"] != str(len(group)):
        raise RuntimeError("node map does not cover the configured shape")
    return shape


def stop_workers(args, config, nodes, profile, shape, confirmed=None):
    group = nodes["nodes"]
    head = spark.head_node(nodes)
    ranks = survey(config, nodes, profile)
    if confirmed is not None and ranks != confirmed:
        raise RuntimeError("watched group changed before cleanup")
    workers = [n for n in group if ranks[n["rank"]].running]
    print(f"live:    head exit={ranks[0].exit_code}, {len(workers)} running workers, {spark.engine_text(shape)}")
    print("shape:   unchanged")
    for node in workers:
        print(f"{node['name']}: stop and retain orphaned rank {node['rank']}")
    if not workers:
        print("no surviving workers")
        return
    if not args.apply:
        print("plan only; pass --apply to stop these workers")
        return

    if survey(config, nodes, profile) != ranks:
        raise RuntimeError("group changed during preflight")
    check_head()
    hold = lab.new_hold(0, "orphan cleanup")
    hold["holder"] = "operator cleanup " + hold["window"]
    hold["production_config"] = profile
    lab.write_json_atomic(lab.HOLD, hold)

    def stop(node):
        # Never disarm a name-based guard or stop a replacement by name.
        rank = ranks[node["rank"]]
        try:
            check_worker(nodes, node)
            if (inspect_rank(config, nodes, node, profile) != rank
                    or inspect_rank(config, nodes, head, profile) != ranks[0]):
                return f"{node['name']}: group changed"
            require_closed_port(config)
            check_head(hold)
            result = spark.run_ssh(nodes, node, "docker", "stop", "--time", "60", rank.container_id,
                                   timeout=STOP_TIMEOUT_SECONDS)
            if result.returncode:
                return f"{node['name']}: stop failed"
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
            return str(error)
        return None

    # Keep the hold on failure so the operator can inspect partial progress.
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(workers) if args.parallel else 1) as pool:
        failures = [error for error in pool.map(stop, workers) if error]
    if failures:
        raise RuntimeError("; ".join(failures) + "; check all ranks under the cleanup hold")
    for node in group:
        current = inspect_rank(config, nodes, node, profile)
        before = ranks[node["rank"]]
        if before.running:
            before = before._replace(running=False, exit_code=current.exit_code,
                                     finished=current.finished, oom=current.oom)
        if current != before:
            raise RuntimeError("group changed or still running; inspect under the cleanup hold")
    if lab.HOLD.is_symlink() or lab.read_hold(lab.HOLD) != hold:
        raise RuntimeError("reservation changed during cleanup")
    lab.HOLD.unlink()
    print("all ranks stopped; containers retained")


def cleanup(args, config, nodes):
    _, profile = spark.cluster_config_path(args)
    try:
        shape = require_head(config, nodes)
        confirmed = None
        if getattr(args, "watch_orphans", False):
            from .orphan_watch import watch
            confirmed = watch(args, config, nodes, profile, shape)
            if confirmed is None:
                return 0
        with lab.hold_lock() if args.apply else contextlib.nullcontext():
            stop_workers(args, config, nodes, profile, shape, confirmed)
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
        print(f"ERROR: orphan cleanup: {error}", file=sys.stderr)
        return 1
    return 0
