"""Cluster lifecycle, SSH execution, container start/stop and memguard for spark-ds41f."""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import getpass
import json
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path, PurePosixPath


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CLUSTER_CONFIG = "config/cluster.json"
sys.path.insert(0, str(ROOT / "scripts"))
import kernel_readiness
import recipe as cluster_recipe

from .config import *  # noqa: F401,F403
from .doctor import *  # noqa: F401,F403

class NodeUnreachable(RuntimeError):
    """A node, or the service asked on it, did not answer: what runs there is unknown."""


class SignalsHandled:
    """Give these signals to ``handler`` inside the block. One that is already ignored
    (SIGHUP under nohup) stays ignored, and only the main thread can set handlers."""

    def __init__(self, handler, *numbers: int) -> None:
        self.handler, self.numbers, self.previous = handler, numbers, {}

    def __enter__(self) -> None:
        if threading.current_thread() is not threading.main_thread():
            return
        for number in self.numbers:
            old = signal.getsignal(number)
            if old is not signal.SIG_IGN:
                self.previous[number] = old
                signal.signal(number, self.handler)

    def __exit__(self, *_error) -> None:
        for number, old in self.previous.items():
            signal.signal(number, old or signal.SIG_DFL)


def interrupt_operation(number: int, _frame) -> None:
    raise KeyboardInterrupt(f"stopped by {signal.Signals(number).name}")


class LastingStream:
    """A text stream whose writes never fail: its terminal may be gone."""

    def __init__(self, stream) -> None:
        self.stream = stream

    def write(self, text: str) -> int:
        with contextlib.suppress(OSError, ValueError):
            self.stream.write(text)
        return len(text)

    def flush(self) -> None:
        with contextlib.suppress(OSError, ValueError):
            self.stream.flush()


CLUSTER_LOCK = ".spark-cluster.lock"
LOCK_LEASE_SECONDS = 120
LOCK_HELD = 75


def cluster_lock_script(holder: str) -> str:
    """Hold a node's lock while lines keep arriving on stdin. It is let go when the
    connection closes, and when no line comes for a lease: the holder's machine may have
    gone to sleep without closing anything."""
    lock = f'"$HOME/{CLUSTER_LOCK}"'
    return (
        f"command -v flock >/dev/null && exec 9>>{lock} || exit 1\n"
        f"flock --nonblock 9 || {{ cat {lock}; exit {LOCK_HELD}; }}\n"
        f": >{lock}; printf '%s\\n' {shlex.quote(holder)} >&9\n"
        "echo held\n"
        f"while read -r -t {LOCK_LEASE_SECONDS} _; do :; done\n"
        f": >{lock}\n"
    )


class ClusterLock:
    """Holds every node of a profile for one operation that changes them.

    Two starts at once, or a sync or reboot under a start, leave the nodes on different
    engines. The lock is on the nodes, so it holds between machines, and profiles on
    different nodes do not wait for each other. ``problems`` says which nodes could not
    be locked, and who holds them."""

    def __init__(self, nodes: dict, operation: str, *, reboots: bool = False) -> None:
        self.nodes, self.reboots = nodes, reboots
        self.holder = (f"{operation} by {getpass.getuser()} on {socket.gethostname()} (pid {os.getpid()}), "
                       f"since {time.strftime('%Y-%m-%d %H:%M:%SZ', time.gmtime())}")
        self.held: dict[str, subprocess.Popen] = {}
        self.problems: list[str] = []
        self.done = threading.Event()
        self.beat = threading.Thread(target=self.keep, daemon=True)

    def take(self, node: dict) -> None:
        # A session of its own: Ctrl-C and a closed terminal reach this process, which
        # still has to roll back under the lock.
        process = subprocess.Popen(
            ["ssh", *ssh_options(), ssh_target(self.nodes, node),
             shlex.join(["bash", "-c", cluster_lock_script(self.holder)])],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True,
        )
        first = process.stdout.readline()
        if first == "held\n":
            self.held[node["name"]] = process
            return
        rest, errors = process.communicate()
        if process.returncode == LOCK_HELD:
            self.problems.append(f"{node['name']}: in use: {(first + rest).strip() or 'another operation'}")
        else:
            detail = errors.strip() or f"exit {process.returncode}"
            self.problems.append(f"{node['name']}: cannot take the cluster lock: {detail}")

    def keep(self) -> None:
        while not self.done.wait(LOCK_LEASE_SECONDS / 4):
            for name, process in list(self.held.items()):
                try:
                    process.stdin.write("\n")
                    process.stdin.flush()
                except (OSError, ValueError):
                    self.let_go(name)
                    if self.reboots:
                        continue
                    print(f"WARN: {name}: lost the cluster lock; another operation can start there",
                          file=sys.stderr, flush=True)

    def let_go(self, name: str) -> None:
        process = self.held.pop(name)
        with contextlib.suppress(OSError, ValueError):
            process.stdin.close()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        process.stdout.close()
        process.stderr.close()

    def __enter__(self) -> "ClusterLock":
        try:
            on_nodes(self.nodes["nodes"], self.take)
        except BaseException:
            self.__exit__()
            raise
        self.beat.start()
        return self

    def __exit__(self, *_error) -> None:
        self.done.set()
        if self.beat.is_alive():
            self.beat.join()
        for name in list(self.held):
            self.let_go(name)


def alone(nodes: dict, operation: str, action, *, reboots: bool = False) -> int:
    """``action()`` while no other operation changes these nodes, or 1 and the reason."""
    with ClusterLock(nodes, operation, reboots=reboots) as lock:
        if lock.problems:
            for problem in lock.problems:
                print(f"ERROR: {problem}", file=sys.stderr)
            return 1
        return action()


def on_nodes(targets: list[dict], action) -> list:
    """``action(node)`` on every target at once. Waits for all of them, then raises one
    RuntimeError naming every failure, so none hides behind the first."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(targets))) as pool:
        futures = [pool.submit(action, node) for node in targets]
        # Wait inside the block: an interrupt here still lets the running calls finish
        # before anything is rolled back.
        concurrent.futures.wait(futures)
    errors = []
    for node, future in zip(targets, futures):
        error = future.exception()
        if error is not None:
            errors.append(str(error) if isinstance(error, RuntimeError)
                          else f"{node['name']}: {type(error).__name__}: {error}")
    if errors:
        raise RuntimeError("; ".join(errors))
    return [future.result() for future in futures]


def deployment_order(nodes: dict) -> list[dict]:
    workers = sorted(
        (node for node in nodes["nodes"] if not node["head"]),
        key=lambda node: node["rank"],
    )
    heads = [node for node in nodes["nodes"] if node["head"]]
    return workers + heads


class Drift(str):
    """A start problem that `cluster sync --apply` repairs: a node's checkout, profile or
    image is not the one this checkout deploys."""


def sync_command(cluster_config: str) -> str:
    return f"bin/spark --cluster-config {cluster_config} cluster sync --apply"


def local_deployment_problems(cluster: dict, nodes: dict, upstreams: dict) -> list[str]:
    """This checkout's findings for a deployment: its doctor's, and any uncommitted file."""
    findings = list(local_doctor(cluster, nodes, upstreams))
    if repository_dirty():
        findings.append("deployment requires a clean local repository")
    return findings


def require_local_deployment_state(cluster: dict, nodes: dict, upstreams: dict) -> str:
    problems, warnings = split_findings(local_deployment_problems(cluster, nodes, upstreams))
    for warning in warnings:
        print(f"WARN: {warning}", file=sys.stderr)
    if problems:
        for problem in problems:
            print(f"ERROR: {problem}", file=sys.stderr)
        raise SystemExit(1)
    return repository_revision()


def profile_committed(revision: str, cluster_config: str) -> bool:
    result = subprocess.run(["git", "cat-file", "-e", f"{revision}:{cluster_config}"], cwd=ROOT,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    return result.returncode == 0


def missing_profile(node: dict, cluster_config: str) -> str:
    """A node lacks a profile the deployed commit does not carry: an ignored *.local.json
    profile stays on its host."""
    return (f"{node['name']}: has no {cluster_config}, and the deployed commit does not carry it; a node "
            "receives only committed files and the site map, so commit the profile, publish it and sync")


def inspected_image(output: str, context: str) -> tuple[dict, dict]:
    """Decode exactly one inspected image and validate its store-independent content."""
    try:
        images = json.loads(output)
        if not isinstance(images, list) or len(images) != 1 or not isinstance(images[0], dict):
            raise ValueError("inspection must contain exactly one image")
        image = images[0]
        identity = image_content_identity(image)
    except (ValueError, TypeError) as error:
        raise SystemExit(f"{context}: invalid image inspection: {error}") from error
    return image, identity


def image_identity(nodes: dict, node: dict, tag: str) -> dict | None:
    """The selected tag's content, or None only when Docker reports it missing.

    Ordered layers and runtime Config survive faithful copies between Docker stores;
    Docker image IDs may differ. An inspection error is not a missing image to repair.
    """
    result = run_ssh(nodes, node, "docker", "image", "inspect", tag)
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        if result.returncode == 1 and "no such image" in detail.lower():
            return None
        raise SystemExit(f"{node['name']}: cannot inspect {tag}: {detail}")
    _, identity = inspected_image(result.stdout, f"{node['name']}: {tag}")
    return identity


def local_image(cluster: dict, tag: str, cluster_config: str) -> tuple[dict | None, str | None]:
    """This host's content of the tag, and why it must not be copied to the nodes (None
    when they may): the host lacks the tag, or holds another build than the profile expects."""
    result = subprocess.run(["docker", "image", "inspect", tag], text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if result.returncode:
        detail = result.stderr.strip()
        if result.returncode == 1 and "no such image" in detail.lower():
            return None, (f"{tag} is not built on this host: "
                        f"bin/spark --cluster-config {cluster_config} build image --apply")
        raise SystemExit(f"cannot inspect {tag} on this host: {detail}")
    image, identity = inspected_image(result.stdout, f"this host's {tag}")
    if tag == cluster["container"]["image"]:
        labels = image["Config"].get("Labels") or {}
        for key, wanted in cluster["container"].get("expected_labels", {}).items():
            if labels.get(key) != wanted:
                return None, (
                    f"this host's {tag} is another build (label {key}={labels.get(key)!r}, "
                    f"the profile expects {wanted!r}): provide the profile's exact qualified "
                    "image or give a patched build its own upstreams_config lock and "
                    f"source_manifest (then run bin/spark --cluster-config {cluster_config} "
                    "build prepare --lock); do not replace an immutable tag"
                )
    return identity, None


def image_copies(cluster: dict, nodes: dict, cluster_config: str,
                 tag: str | None = None) -> tuple[dict | None, str | None, list[dict]]:
    """The selected image on this host: its content, why it must not be copied (or None),
    and the nodes whose copy differs, inspected concurrently."""
    tag = tag or cluster["container"]["image"]
    identity, problem = local_image(cluster, tag, cluster_config)
    if problem:
        return identity, problem, []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(nodes["nodes"])) as pool:
        found = list(pool.map(lambda node: image_identity(nodes, node, tag), nodes["nodes"]))
    return identity, None, [node for node, held in zip(nodes["nodes"], found) if held != identity]


def image_relay(nodes: dict, node: dict) -> dict | None:
    """A transfer_host names a link from the head, not a cluster-wide address.

    When the build host is a mapped worker across the ring from this
    destination, originate that transfer on the directly connected head.
    """
    if not node.get("transfer_host") or node.get("head"):
        return None
    hosts = local_host_aliases()
    sources = [n for n in nodes["nodes"] if n["name"].lower() in hosts]
    if len(sources) != 1 or sources[0].get("head") or sources[0] == node:
        return None
    peers = sources[0].get("roce_peer_hcas")
    target = str(node.get("rank"))
    if not peers or target in peers:
        return None
    head = head_node(nodes)
    return head if target in head.get("roce_peer_hcas", {}) else None


def image_transfer_order(nodes: dict, differ: list[dict]) -> list[dict]:
    """Stage a missing relay image before loading workers, even on unsorted maps."""
    if any(image_relay(nodes, node) for node in differ):
        return sorted(differ, key=lambda node: not node.get("head"))
    return differ


def load_image(nodes: dict, node: dict, tag: str, identity: dict) -> str | None:
    """Copy the selected image and verify the full content on the destination."""
    target = transfer_target(nodes, node)
    relay = image_relay(nodes, node)
    # A head that already had the image may have changed since inspection.
    if relay and image_identity(nodes, relay, tag) != identity:
        return (f"{node['name']}: refusing to load {tag} via {relay['name']}: "
                "head image content differs from the selected build")
    # The controller's multiplexing directory is local to the controller.
    options = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=10"] if relay else ssh_options()
    pipeline = (
        f"docker save {shlex.quote(tag)} | "
        f"ssh {shlex.join(options)} {shlex.quote(target)} docker load"
    )
    command = ["bash", "-o", "pipefail", "-c", pipeline]
    if relay:
        result = run_ssh(nodes, relay, *command)
    else:
        result = subprocess.run(command, text=True, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, check=False)
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        hint = ""
        if "Could not resolve hostname" in detail or "Temporary failure in name resolution" in detail:
            hint = (f" Check the node map's transfer_host from {relay['name']}." if relay else
                    " Check the node map's transfer_host from this host. If the head already "
                    "has this image, review the same sync plan there before retrying.")
        via = f" via {relay['name']}" if relay else ""
        return f"{node['name']}: failed to load {tag}{via} (exit={result.returncode}): {detail}{hint}"
    if image_identity(nodes, node, tag) != identity:
        return f"{node['name']}: image content for {tag} does not match after load"
    return None


# The repository was renamed from spark3-vllm-ds41f on 2026-10-05. Configurations
# recorded before then name the former URL, which now holds a pointer repository.
FORMER_REPOSITORY_URLS = {
    "https://github.com/christopherowen/spark3-vllm-ds41f": "https://github.com/christopherowen/spark-ds41f",
}


def normalized_repository_url(url: str) -> str:
    url = url.rstrip("/").removesuffix(".git")
    return FORMER_REPOSITORY_URLS.get(url, url)


def remote_status_command(cluster: dict) -> str:
    repo = Path(repository_path(cluster))
    pathspecs = ["."]
    for source, _, mode in cluster["container"]["mounts"]:
        if mode != "rw":
            continue
        source_path = Path(host_path(cluster, source))
        try:
            relative = source_path.relative_to(repo)
        except ValueError:
            continue
        pathspecs.append(f":(exclude){relative.as_posix()}")
    return shlex.join(
        ["git", "status", "--porcelain", "--untracked-files=all", "--", *pathspecs]
    )


def remote_repository_state(
    cluster: dict, nodes: dict, node: dict
) -> tuple[str, str, str]:
    path = shlex.quote(repository_path(cluster))
    result = remote_shell(
        nodes,
        node,
        f"cd {path} && printf '%s\\n' \"$(git rev-parse HEAD)\" && "
        "git remote get-url origin && "
        f"{remote_status_command(cluster)}",
    )
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"{node['name']}: cannot inspect checkout: {detail}")
    lines = result.stdout.splitlines()
    if len(lines) < 2:
        raise RuntimeError(f"{node['name']}: checkout returned incomplete identity")
    return lines[0], lines[1], "\n".join(lines[2:]).strip()


def unrecorded_subnet_problems(nodes: dict, node: dict, hcas: list[str]) -> list[str]:
    """A multi-node start checks every RoCE interface against its cable's subnet; an
    interface without a recorded subnet would skip that check, so it blocks the start."""
    if len(nodes["nodes"]) < 2:
        return []
    missing = [hca for hca in hcas if hca not in node.get("roce_subnets", {})]
    if not missing:
        return []
    return [f"{node['name']}: the node map records no cable subnet for {', '.join(missing)}, so a start "
            "cannot check that the cabling is the one this profile was written for; add roce_subnets "
            "(docs/switchless-topology.md)"]


def remote_runtime_problems(
    cluster: dict,
    nodes: dict,
    revision: str,
    *,
    allow_existing: bool,
    cluster_config: str,
) -> list[str]:
    """Pre-launch checks of every node, the nodes concurrently; findings keep node order."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(nodes["nodes"])) as pool:
        findings = pool.map(
            lambda node: node_runtime_problems(
                cluster, nodes, node, revision,
                allow_existing=allow_existing, cluster_config=cluster_config,
            ),
            nodes["nodes"],
        )
        return [problem for node_problems in findings for problem in node_problems]


def inspect_container(nodes: dict, node: dict, name: str, template: str | None = None) -> str | None:
    """``docker inspect``'s output, or None when Docker says there is no such container.

    Every other failure raises: with SSH, the daemon or its socket out of reach, the
    container may well be running."""
    formatted = ["--format", template] if template else []
    result = run_probe(nodes, node, "docker", "inspect", *formatted, name)
    if result.returncode == 0:
        return result.stdout
    detail = docker_error_detail(node["name"], result.stderr)
    if result.returncode != 255 and "no such" in detail.lower():
        return None
    raise NodeUnreachable(f"{node['name']}: cannot tell whether {name} is there: "
                          f"{detail or f'exit {result.returncode}'}")


def existing_container_message(name: str, inspection: str) -> str:
    """Why a start refuses a container that is already there, and what to do about it.

    A running one is an engine that serves or is still starting (a first start compiles
    every kernel and is quiet for a long time); a stopped one is what an earlier start or
    stop left for inspection."""
    try:
        state = json.loads(inspection)[0]["State"]
    except (ValueError, LookupError, TypeError):
        state = {}
    if state.get("Running"):
        return (
            f"container {name} is already running (since {state.get('StartedAt', 'an unknown time')}): "
            "it is serving, or an earlier start is still compiling kernels. Check it with "
            "`doctor --live`; to stop it and start again, pass --replace"
        )
    return (
        f"a stopped container {name} is left from an earlier start or stop; "
        "pass --replace to remove it and start again"
    )


def checkout_mount_sources(cluster: dict, checkout: str) -> list[str]:
    """The read-write mount sources the profile keeps inside the deployment checkout (the
    JIT cache). They are git-ignored, so a fresh clone lacks them; `cluster sync` creates
    them with the checkout. A source anywhere else is the site's to provide."""
    inside = []
    for source, _, mode in cluster["container"]["mounts"]:
        directory = PurePosixPath(host_path(cluster, source))
        if mode == "rw" and ".." not in directory.parts and PurePosixPath(checkout) in directory.parents:
            inside.append(str(directory))
    return inside


def mount_test_script(cluster: dict) -> str:
    """One remote script testing every mount source (writable for rw, readable for ro)."""
    lines = []
    for source, _, mode in cluster["container"]["mounts"]:
        source = host_path(cluster, source)
        test = "-w" if mode == "rw" else "-r"
        lines.append(
            f"test {test} {shlex.quote(source)} || printf '%s %s\\n' {mode} {shlex.quote(source)}"
        )
    return "\n".join(lines) + "\ntrue\n"


def node_doctor_problems(
    nodes: dict, node: dict, repo: str, revision: str, cluster_config: str
) -> list[str]:
    """What the node's own doctor finds in the profile."""
    if run_ssh(nodes, node, "test", "-f", f"{repo}/{cluster_config}").returncode:
        # The node's doctor would only fail on the missing file.
        return [
            Drift(f"{node['name']}: has no {cluster_config}")
            if profile_committed(revision, cluster_config)
            else missing_profile(node, cluster_config)
        ]
    doctor = run_ssh(
        nodes,
        node,
        f"{repo}/bin/spark",
        "--cluster-config",
        cluster_config,
        "doctor",
    )
    if doctor.returncode:
        detail = doctor.stdout.strip() or doctor.stderr.strip()
        return [f"{node['name']}: repository doctor failed: {detail}"]
    return []


def node_runtime_problems(
    cluster: dict,
    nodes: dict,
    node: dict,
    revision: str,
    *,
    allow_existing: bool,
    cluster_config: str,
) -> list[str]:
    problems: list[str] = []
    repo = repository_path(cluster)
    name = cluster["container"]["name"]
    try:
        remote_revision, remote_origin, dirty = remote_repository_state(cluster, nodes, node)
    except RuntimeError as error:
        return [str(error)]
    # The doctor takes seconds: the other questions are asked meanwhile.
    background = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    doctor = background.submit(node_doctor_problems, nodes, node, repo, revision, cluster_config)
    background.shutdown(wait=False)
    if remote_revision != revision:
        problems.append(Drift(
            f"{node['name']}: checkout {remote_revision} differs from deployment {revision}"
        ))
    if normalized_repository_url(remote_origin) != normalized_repository_url(
        cluster["deployment"]["repository"]
    ):
        problems.append(
            f"{node['name']}: origin {remote_origin!r} differs from deployment repository"
        )
    if dirty:
        problems.append(f"{node['name']}: checkout has uncommitted files")
    if cluster["host"].get("kernel"):
        policy = json.loads(kernel_policy_path(cluster).read_text())
        inventory = node_kernel_inventory(nodes, node, policy)
        problems.extend(
            Warn(problem)
            for problem in kernel_readiness.profile_problems(
                node["name"], inventory, cluster["host"]["kernel"], policy
            )
        )
    _, hcas = roce_gid_setting(cluster, node)
    gids = remote_shell(nodes, node, roce_gid_query(hcas))
    problems.extend(roce_gid_findings(cluster, node, gids.stdout, hcas=hcas))
    problems.extend(unrecorded_subnet_problems(nodes, node, hcas))
    problems.extend(doctor.result())
    mounts = run_ssh(nodes, node, "sh", "-c", mount_test_script(cluster))
    for line in mounts.stdout.splitlines():
        mode, _, source = line.partition(" ")
        hint = (
            f" (`cluster sync --apply` creates it, or run `mkdir -p {source}` on the node)"
            if source in checkout_mount_sources(cluster, repository_path(cluster)) else ""
        )
        problems.append(f"{node['name']}: {mode} mount source is unavailable: {source}{hint}")
    problems.extend(node_model_problems(cluster, nodes, node))
    problems.extend(node_glp_problems(cluster, nodes, node))
    problems.extend(node_lora_problems(cluster, nodes, node))
    image = run_ssh(
        nodes,
        node,
        "docker",
        "image",
        "inspect",
        cluster["container"]["image"],
    )
    # Sync copies the image from the head (where start and sync run) to the other nodes;
    # a head without the right build needs a build instead.
    if image.returncode:
        if "permission denied" in image.stderr.lower() and "docker.sock" in image.stderr:
            problems.append(
                f"{node['name']}: cannot inspect Docker image {cluster['container']['image']}: "
                f"{docker_error_detail(node['name'], image.stderr)}"
            )
        elif node["head"]:
            problems.append(
                f"{node['name']}: image is unavailable: {cluster['container']['image']}; build it: "
                f"bin/spark --cluster-config {cluster_config} build image --apply"
            )
        else:
            problems.append(Drift(
                f"{node['name']}: image is unavailable: {cluster['container']['image']}"
            ))
    else:
        labels = json.loads(image.stdout)[0]["Config"].get("Labels") or {}
        for key, wanted in cluster["container"]["expected_labels"].items():
            if labels.get(key) != wanted:
                finding = f"{node['name']}: image label {key}={labels.get(key)!r}, expected {wanted!r}"
                problems.append(finding if node["head"] else Drift(finding))
    try:
        existing = inspect_container(nodes, node, name)
        if existing is not None and not allow_existing:
            problems.append(f"{node['name']}: {existing_container_message(name, existing)}")
    except NodeUnreachable as error:
        problems.append(str(error))
    # --replace replaces only a container of this profile's name: an engine serving under
    # another (an arm from before the rename to spark-ds41f, or after it) would keep the GPU.
    others = run_ssh(nodes, node, "docker", "ps", *serving_filters(cluster),
                     "--format", f'{{{{.Names}}}}\t{{{{.Label "{PROFILE_LABEL}"}}}}')
    for line in others.stdout.splitlines():
        other, _, profile = line.partition("\t")
        if other and other != name:
            problems.append(
                f"{node['name']}: {other} is serving; stop it with its own profile before starting {name}: "
                f"{stop_own_profile({'profile': profile or None})}"
            )
    sudo = run_ssh(nodes, node, "sudo", "-n", "true")
    if sudo.returncode:
        problems.append(f"{node['name']}: passwordless sudo is unavailable for memguard")
    return problems


def kernel_agreement_problems(nodes: dict) -> list[str]:
    """Every rank on one kernel and one page size.

    The recipe is qualified on one kernel; a node on another is a warning, because a newer
    kernel is unqualified rather than known bad. Ranks that differ from each other are a
    problem whatever they run: mixed rank state is what makes a cluster slow or wrong
    without saying why. A node that cannot be read is another check's to report."""
    if len(nodes["nodes"]) < 2:
        return []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(nodes["nodes"])) as pool:
        results = list(pool.map(
            lambda node: run_ssh(nodes, node, "sh", "-c", "uname -r; getconf PAGESIZE"), nodes["nodes"]))
    running = {}
    for node, result in zip(nodes["nodes"], results):
        lines = result.stdout.split()
        if result.returncode == 0 and len(lines) == 2:
            running[node["name"]] = f"{lines[0]} with {lines[1]}-byte pages"
    if len(set(running.values())) < 2:
        return []
    return ["the nodes run different kernels: "
            + ", ".join(f"{name} {kernel}" for name, kernel in running.items())
            + "; boot every node into the same kernel before starting"]


def start_findings(
    cluster: dict, nodes: dict, upstreams: dict, *, allow_existing: bool, cluster_config: str
) -> list[str]:
    """Every check a start makes before it touches a node: this checkout's, then each node's
    against this checkout's commit. They only read, so the plan makes them too, and they
    run beside each other."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        checks = [
            pool.submit(local_deployment_problems, cluster, nodes, upstreams),
            pool.submit(kernel_agreement_problems, nodes),
            pool.submit(remote_runtime_problems, cluster, nodes, repository_revision(),
                        allow_existing=allow_existing, cluster_config=cluster_config),
        ]
        return [finding for check in checks for finding in check.result()]


def report_start_findings(findings: list[str], cluster_config: str, file) -> bool:
    """Print a start's warnings and problems, then the command that repairs node drift;
    True when nothing blocks the start."""
    problems, warnings = split_findings(findings)
    for warning in warnings:
        print(f"WARN: {warning}", file=file)
    for problem in problems:
        print(f"ERROR: {problem}", file=file)
    if any(isinstance(problem, Drift) for problem in problems):
        print(f"fix: {sync_command(cluster_config)} gives every node this commit and its image", file=file)
    return not problems


def image_plan(tag: str, problem: str | None, differ: list[dict], nodes: dict | None = None) -> str:
    if problem:
        return f"image: not copied: {problem}"
    if not differ:
        return f"image: every node has this host's {tag}"
    targets = []
    for node in image_transfer_order(nodes, differ) if nodes else differ:
        relay = image_relay(nodes, node) if nodes else None
        targets.append(node["name"] + (f" via {relay['name']}" if relay else ""))
    return f"image: copy {tag} from this host to {', '.join(targets)}"


def record_operation_failure(args, stage, detail="", node=None):
    """Keep only fixed signatures for the report. Raw stderr can include URLs and hostnames."""
    args._failure_stage = stage
    args._failure_rank = node.get("rank") if node else None
    for signature in (
        "Could not resolve hostname", "Temporary failure in name resolution",
        "No space left on device", "Permission denied", "Connection refused",
        "Connection timed out", "does not match after load", "stopped before readiness",
        "API did not become ready", "memguard is no longer active",
    ):
        if signature in detail:
            args._failure_signal = signature
            break


def sync_image(args: argparse.Namespace, revision: str, cluster_config: str) -> int:
    """Copy the image the deployed profile names to every node whose copy differs from this
    host's. A host without a copy to give only warns: a build may follow the sync."""
    if repository_revision() != revision:
        print(f"WARN: this checkout is not at {revision}, so the image its profile names is not "
              "copied; sync again from a checkout at that commit", file=sys.stderr)
        return 0
    # Read again: the checkout can be ROOT, and the deployed profile may name another image.
    cluster, nodes, _ = configuration(args)
    tag = cluster["container"]["image"]
    identity, problem, differ = image_copies(cluster, nodes, cluster_config)
    if problem:
        print(f"WARN: image not copied: {problem}", file=sys.stderr)
        return 0
    for node in image_transfer_order(nodes, differ):
        started = time.monotonic()
        failure = load_image(nodes, node, tag, identity)
        if failure:
            record_operation_failure(args, "image transfer", failure, node)
            print(f"ERROR: {failure}", file=sys.stderr)
            return 1
        print(f"{node['name']}: loaded {tag} in {time.monotonic() - started:.0f} s", flush=True)
    print(f"every node holds {tag}")
    return 0


def command_cluster_sync(args: argparse.Namespace) -> int:
    require_named_profile(args)
    cluster, nodes, upstreams = configuration(args)
    if not args.apply:
        return sync_cluster(args, cluster, nodes, upstreams)
    return alone(nodes, f"cluster sync of {args.cluster_config}",
                 lambda: sync_cluster(args, cluster, nodes, upstreams))


def sync_cluster(args: argparse.Namespace, cluster: dict, nodes: dict, upstreams: dict) -> int:
    _, config_relative = cluster_config_path(args)
    if args.revision:
        # A named commit or ref may be newer than this checkout's last fetch (a hash just
        # merged, or origin/main): fetch before resolving it.
        checked(["git", "fetch", "--quiet", "--prune", "origin"], cwd=ROOT)
    revision = repository_revision(args.revision or "HEAD")
    path = repository_path(cluster)
    for node in nodes["nodes"]:
        print(f"{node['name']}: fetch origin and detach {path} at {revision}")
    if not args.apply:
        if revision == repository_revision():
            _, problem, differ = image_copies(cluster, nodes, config_relative)
            print(image_plan(cluster["container"]["image"], problem, differ, nodes))
        else:
            print(f"image: then copy the one {config_relative} names at {revision} from this host "
                  "to every node whose copy differs")
        print("plan only; pass --apply to synchronize")
        return 0

    local_revision = require_local_deployment_state(cluster, nodes, upstreams)
    if revision != local_revision and args.revision is None:
        raise SystemExit("resolved deployment revision changed unexpectedly")
    # Only published commits deploy. A configured branch (the promoted config
    # uses main) restricts deployment to that branch; without one, any commit
    # reachable from a branch on origin qualifies, so experiment configs keep
    # working after their branch is merged and deleted.
    branch = cluster["deployment"].get("branch")
    checked(["git", "fetch", "--quiet", "--prune", "origin"], cwd=ROOT)
    containing = [
        ref.removeprefix("origin/")
        for ref in subprocess.run(
            ["git", "branch", "--remotes", "--contains", revision,
             "--format=%(refname:short)"],
            cwd=ROOT,
            check=True,
            text=True,
            stdout=subprocess.PIPE,
        ).stdout.split()
        if ref.startswith("origin/") and ref != "origin/HEAD"
    ]
    if branch is not None and branch not in containing:
        raise SystemExit(
            f"refusing to deploy {revision}: it is not published on origin/{branch}"
        )
    if not containing:
        raise SystemExit(
            f"refusing to deploy {revision}: it is not published on any origin branch"
        )

    previous: dict[str, str] = {}
    committed = profile_committed(revision, config_relative)
    for node in nodes["nodes"]:
        try:
            old_revision, remote_origin, dirty = remote_repository_state(
                cluster, nodes, node
            )
        except RuntimeError as error:
            raise SystemExit(str(error)) from error
        # Each node's doctor runs this profile after the checkout.
        if not committed and run_ssh(nodes, node, "test", "-f", f"{path}/{config_relative}").returncode:
            raise SystemExit(missing_profile(node, config_relative))
        if dirty:
            raise SystemExit(
                f"{node['name']}: checkout is dirty; preserve or remove its changes explicitly"
            )
        if normalized_repository_url(remote_origin) != normalized_repository_url(
            cluster["deployment"]["repository"]
        ):
            raise SystemExit(f"{node['name']}: origin is not the configured repository")
        previous[node["name"]] = old_revision

    # Read before any checkout: on the head node the checkout can be ROOT, and
    # moving it off a commit that still tracked the file removes it.
    site_paths = {cluster.get("nodes_config", NODES_FILE)}
    for optional in (NODES_FILE, cluster_recipe.SITE_FILE):
        if (ROOT / optional).is_file():
            site_paths.add(optional)
    site_texts = {relative: repository_config_path(relative).read_text(encoding="utf-8") for relative in site_paths}
    quoted_path = shlex.quote(path)
    fetch_script = (
        f"cd {quoted_path} && git fetch --quiet --prune origin && "
        f"git cat-file -e {shlex.quote(revision)}^{{commit}}"
    )
    for node in nodes["nodes"]:
        result = remote_shell(nodes, node, fetch_script)
        if result.returncode:
            detail = result.stderr.strip() or result.stdout.strip()
            record_operation_failure(args, "fetch", detail, node)
            raise SystemExit(f"{node['name']}: fetch failed: {detail}")

    changed: list[dict] = []
    try:
        for node in nodes["nodes"]:
            checkout = remote_shell(
                nodes,
                node,
                f"cd {quoted_path} && git checkout --quiet --detach {shlex.quote(revision)}",
            )
            if checkout.returncode:
                detail = checkout.stderr.strip() or checkout.stdout.strip()
                raise RuntimeError(f"{node['name']}: checkout failed: {detail}")
            changed.append(node)
            for relative, site_text in site_texts.items():
                copied = write_remote_file(nodes, node, f"{path}/{relative}", site_text,
                                           private=relative == cluster_recipe.SITE_FILE)
                if copied.returncode:
                    detail = copied.stderr.strip() or copied.stdout.strip()
                    raise RuntimeError(f"{node['name']}: cannot copy {relative}: {detail}")
            for directory in checkout_mount_sources(cluster, path):
                made = run_ssh(nodes, node, "mkdir", "-p", directory)
                if made.returncode:
                    detail = made.stderr.strip() or made.stdout.strip()
                    raise RuntimeError(f"{node['name']}: cannot create {directory}: {detail}")
            doctor = run_ssh(
                nodes,
                node,
                f"{path}/bin/spark",
                "--cluster-config",
                config_relative,
                "doctor",
            )
            if doctor.returncode:
                detail = doctor.stdout.strip() or doctor.stderr.strip()
                raise RuntimeError(f"{node['name']}: doctor failed after checkout: {detail}")
    except RuntimeError as error:
        record_operation_failure(args, "checkout", str(error), node)
        print(f"ERROR: {error}", file=sys.stderr)
        print("rolling changed checkouts back", file=sys.stderr)
        for node in reversed(changed):
            remote_shell(
                nodes,
                node,
                f"cd {quoted_path} && git checkout --quiet --detach "
                f"{shlex.quote(previous[node['name']])}",
            )
        return 1

    print(f"all nodes now use deployment commit {revision}")
    return sync_image(args, revision, config_relative)


def stop_memguard(cluster: dict, nodes: dict, node: dict) -> subprocess.CompletedProcess[str]:
    unit = f"{cluster['container']['name']}-memguard.service"
    return run_ssh(nodes, node, "sudo", "-n", "systemctl", "stop", unit)


def memguard_is_active(cluster: dict, nodes: dict, node: dict) -> bool:
    """Raises NodeUnreachable when the node or its systemd does not answer: that is not an
    inactive guard."""
    unit = f"{cluster['container']['name']}-memguard.service"
    result = run_probe(nodes, node, "systemctl", "is-active", "--quiet", unit)
    # systemctl: 0 active, 3 not active, 4 no such unit.
    if result.returncode not in (0, 3, 4):
        raise NodeUnreachable(
            f"{node['name']}: cannot tell whether its memguard is active: "
            f"{result.stderr.strip() or f'exit {result.returncode}'}"
        )
    return result.returncode == 0


MEMORY_SETTLE_INTERVAL_SECONDS = 5
MEMORY_SETTLE_GIB = 0.5
MEMORY_RECOVERY_TIMEOUT_SECONDS = 180


def available_gib(nodes: dict, node: dict) -> float:
    result = run_probe(nodes, node, "awk", "/^MemAvailable:/{print $2}", "/proc/meminfo")
    try:
        return int(result.stdout.strip()) / 1048576
    except ValueError:
        detail = result.stderr.strip() or result.stdout.strip() or "no output"
        raise RuntimeError(f"{node['name']}: cannot read MemAvailable: {detail}") from None


def wait_for_memory_recovery(
    cluster: dict,
    nodes: dict,
    stopped: list[dict],
    *,
    sleep=time.sleep,
    clock=time.monotonic,
) -> None:
    """Wait until each node's MemAvailable stops rising after its old engine stopped.

    A stopped engine returns its memory over seconds, not at `docker stop`'s exit: a rank
    launched before then meets a startup memguard armed against memory still being
    returned, and the guard kills a healthy boot (2026-10-25, a TP3 triangle at 1M, twice).
    """
    line = cluster["host"]["startup_memguard_gib"]
    previous: dict[str, float] = {}
    pending = list(stopped)
    deadline = clock() + MEMORY_RECOVERY_TIMEOUT_SECONDS
    while pending:
        waiting = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(pending)) as pool:
            readings = list(pool.map(lambda node: available_gib(nodes, node), pending))
        for node, now in zip(pending, readings):
            before = previous.get(node["name"])
            if before is None or now - before >= MEMORY_SETTLE_GIB:
                previous[node["name"]] = now
                waiting.append(node)
                continue
            if now <= line:
                raise RuntimeError(
                    f"{node['name']}: MemAvailable settled at {now:.2f} GiB after the old engine "
                    f"stopped, at or below the {line} GiB startup memguard; a launch would be killed"
                )
            print(f"{node['name']}: MemAvailable {now:.1f} GiB after the old engine stopped", flush=True)
        pending = waiting
        if not pending:
            return
        if clock() >= deadline:
            still = ", ".join(f"{node['name']} {previous[node['name']]:.1f} GiB" for node in pending)
            raise RuntimeError(
                f"MemAvailable still rising {MEMORY_RECOVERY_TIMEOUT_SECONDS}s after the old engine "
                f"stopped ({still}); refusing to arm the startup memguard"
            )
        sleep(MEMORY_SETTLE_INTERVAL_SECONDS)


DEFRAGMENT_TIMEOUT_SECONDS = 60
ORDER_FREE_MEMORY_TAG = "--spark-order-free-memory"
RELEASE_HELD_HUGEPAGES_SCRIPT = (
    "pkill -TERM -f 'python3 - --spark-order-free-memory' 2>/dev/null || true; "
    "for _w in 1 2 3 4; do "
    "pgrep -f 'python3 - --spark-order-free-memory' >/dev/null 2>&1 || break; "
    "sleep 0.5; "
    "done; "
    "pkill -KILL -f 'python3 - --spark-order-free-memory' 2>/dev/null || true; "
    "for _k in 524288 32768 2048; do "
    "p=/sys/kernel/mm/hugepages/hugepages-${_k}kB/nr_hugepages; "
    "if [ -w \"$p\" ]; then echo 0 > \"$p\" 2>/dev/null || true; fi; "
    "done; "
    "for _w in $(seq 1 20); do "
    "held=$(awk '/^HugePages_Total:/{print $2}' /proc/meminfo 2>/dev/null || echo 1); "
    "if [ \"${held:-1}\" = \"0\" ]; then echo RELEASED; exit 0; fi; "
    "for _k in 524288 32768 2048; do "
    "p=/sys/kernel/mm/hugepages/hugepages-${_k}kB/nr_hugepages; "
    "if [ -w \"$p\" ]; then echo 0 > \"$p\" 2>/dev/null || true; fi; "
    "done; "
    "sleep 0.5; "
    "done; "
    "awk '/^HugePages_/{print}' /proc/meminfo 2>/dev/null; "
    "exit 1"
)


def release_held_defragment_memory(nodes: dict, node: dict) -> tuple[bool, str]:
    """Stop any lingering memory-ordering worker on ``node`` and confirm huge pages are 0."""
    try:
        res = run_ssh(
            nodes,
            node,
            "sudo",
            "-n",
            "sh",
            "-c",
            RELEASE_HELD_HUGEPAGES_SCRIPT,
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        return False, "cleanup timed out after 30 s"
    except OSError as error:
        return False, str(error)
    lines = [line.strip() for line in (res.stdout or "").splitlines() if line.strip()]
    if res.returncode == 0 and "RELEASED" in lines:
        return True, ""
    detail = (res.stderr or res.stdout).strip() or f"exit {res.returncode}"
    return False, detail


def defragment_before_start(cluster: dict) -> bool:
    """Whether cluster start defragments buddy memory before launch
    (host.defragment_before_start, default true; a profile sets it false to skip)."""
    return cluster.get("host", {}).get("defragment_before_start", True) is not False


def defragment_buddy_memory(
    nodes: dict,
    target_nodes: list[dict],
    *,
    require_released: bool = True,
) -> None:
    """Drop reclaimable VFS page/slab caches and compact buddy memory on stopped nodes.

    On GB10 UMA, clean VFS page-cache and dentry pages scattered across 2 MiB
    pageblocks consume ``MemFree`` and block ``kcompactd`` from coalescing
    ``>= 2 MiB`` contiguous physical blocks before ``cuMemCreate`` weight loading.
    A 2 MiB hugepage sweep runs first to flip ``MIGRATE_UNMOVABLE`` 512 MiB
    pageblocks left behind by ``cuMemCreate`` back to ``MIGRATE_MOVABLE`` before
    compaction and the 512 MiB hugepage sweep; without that flip, SLUB sprays
    unreclaimable slabs across the empty ``Unmovable`` pageblocks and collapses
    ``O13`` to 0 across restarts.
    Last, the free blocks are put in order, one half of the DRAM after the other
    (``free_memory.py``): the sweeps leave them shuffled, and the GPU reads a weight
    pool that mixes the halves more slowly.
    Runs only after any existing serving container has stopped and before rank launch.
    """
    if not target_nodes:
        return

    def fail_or_warn(node: dict, action: str, reason: str) -> str:
        released, cleanup_detail = release_held_defragment_memory(nodes, node)
        if released:
            return f"{node['name']}: {action} ({reason}; held huge pages released)"
        message = (
            f"{node['name']}: {action} ({reason}) and held huge pages could not be "
            f"confirmed released ({cleanup_detail})"
        )
        if require_released:
            raise RuntimeError(f"{message}; refusing start while memory may still be held")
        return message

    def compact_one(node: dict) -> str | None:
        try:
            res = run_ssh(
                nodes,
                node,
                "sudo",
                "-n",
                "sh",
                "-c",
                "sync; echo 3 > /proc/sys/vm/drop_caches; "
                "if [ -w /sys/kernel/mm/hugepages/hugepages-2048kB/nr_hugepages ]; then "
                "hp2m=$(awk '/^MemFree:/{v=int(($2-4194304)/2048); if (v>0) print v}' /proc/meminfo 2>/dev/null); "
                "if [ -n \"$hp2m\" ] && [ \"$hp2m\" -gt 0 ] 2>/dev/null; then "
                "echo \"$hp2m\" > /sys/kernel/mm/hugepages/hugepages-2048kB/nr_hugepages 2>/dev/null || true; "
                "echo 0 > /sys/kernel/mm/hugepages/hugepages-2048kB/nr_hugepages 2>/dev/null || true; "
                "fi; fi; "
                "echo 1 > /proc/sys/vm/compact_memory; "
                "if [ -w /sys/kernel/mm/hugepages/hugepages-524288kB/nr_hugepages ]; then "
                "for _pass in 1 2; do "
                "hp512=$(awk '/^MemFree:/{v=int(($2-4194304)/524288); if (v>0) print v}' /proc/meminfo 2>/dev/null); "
                "if [ -n \"$hp512\" ] && [ \"$hp512\" -gt 0 ] 2>/dev/null; then "
                "echo \"$hp512\" > /sys/kernel/mm/hugepages/hugepages-524288kB/nr_hugepages 2>/dev/null || true; "
                "echo 0 > /sys/kernel/mm/hugepages/hugepages-524288kB/nr_hugepages 2>/dev/null || true; "
                "fi; "
                "if [ \"$_pass\" -eq 1 ]; then echo 1 > /proc/sys/vm/compact_memory 2>/dev/null || true; fi; "
                "done; "
                "elif [ -w /sys/kernel/mm/hugepages/hugepages-32768kB/nr_hugepages ]; then "
                "for _pass in 1 2; do "
                "hp32=$(awk '/^MemFree:/{v=int(($2-4194304)/32768); if (v>0) print v}' /proc/meminfo 2>/dev/null); "
                "if [ -n \"$hp32\" ] && [ \"$hp32\" -gt 0 ] 2>/dev/null; then "
                "echo \"$hp32\" > /sys/kernel/mm/hugepages/hugepages-32768kB/nr_hugepages 2>/dev/null || true; "
                "echo 0 > /sys/kernel/mm/hugepages/hugepages-32768kB/nr_hugepages 2>/dev/null || true; "
                "fi; "
                "if [ \"$_pass\" -eq 1 ]; then echo 1 > /proc/sys/vm/compact_memory 2>/dev/null || true; fi; "
                "done; fi",
                timeout=DEFRAGMENT_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired:
            return fail_or_warn(
                node,
                "buddy memory defragmentation did not finish",
                f"no answer in {DEFRAGMENT_TIMEOUT_SECONDS} s",
            )
        if res.returncode:
            detail = (res.stderr or res.stdout).strip() or f"exit {res.returncode}"
            if "password is required" in detail or "sudo:" in detail:
                return f"{node['name']}: buddy memory defragmentation skipped ({detail})"
            return fail_or_warn(node, "buddy memory defragmentation skipped", detail)
        try:
            res = run_ssh(
                nodes,
                node,
                "sudo",
                "-n",
                "python3",
                "-",
                ORDER_FREE_MEMORY_TAG,
                stdin=order_script,
                timeout=DEFRAGMENT_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired:
            return fail_or_warn(
                node,
                "free memory not put in order",
                f"no answer in {DEFRAGMENT_TIMEOUT_SECONDS} s",
            )
        if res.returncode:
            detail = (res.stderr or res.stdout).strip() or f"exit {res.returncode}"
            if "are in use" in detail:
                return f"{node['name']}: free memory not put in order ({detail})"
            return fail_or_warn(node, "free memory not put in order", detail)
        return None

    order_script = Path(__file__).with_name("free_memory.py").read_text(encoding="utf-8")
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(target_nodes)) as pool:
        warnings = [w for w in pool.map(compact_one, target_nodes) if w]
    for warning in warnings:
        print(f"WARN: {warning}", file=sys.stderr, flush=True)


STARTUP_REPORT_SECONDS = 60


def startup_progress(nodes: dict, head: dict, name: str, elapsed: int) -> str:
    """One line for a start that is still running: the time so far, optional live host
    MemAvailable (so silent NVMe slot packing shows live progress), and the head rank's
    latest log line, so a long kernel compilation does not read as a hang."""
    logs = run_probe(nodes, head, "docker", "logs", "--tail", "1", name)
    lines = (logs.stdout or logs.stderr).strip().splitlines()
    latest = lines[-1].strip()[:160] if lines else "no log line yet"
    mem_note = ""
    if nodes.get("nodes"):
        mem = run_probe(nodes, head, "awk", "/^MemAvailable:/{printf \"%.1f GiB\", $2/1048576}", "/proc/meminfo")
        if mem.returncode == 0 and mem.stdout.strip():
            mem_note = f" (MemAvailable {mem.stdout.strip()})"
    return f"still starting after {elapsed // 60}m{elapsed % 60:02d}s; {head['name']}{mem_note}: {latest}"


def wait_for_api(cluster: dict, nodes: dict) -> None:
    head = next(node for node in nodes["nodes"] if node["head"])
    name = cluster["container"]["name"]
    url = cluster["deployment"]["ready_url"]
    timeout = int(cluster["deployment"]["ready_timeout_seconds"])
    deadline = time.monotonic() + timeout
    unreachable_since: dict[str, float] = {}

    def unreachable(node: dict, detail: str) -> None:
        if node["name"] not in unreachable_since:
            unreachable_since[node["name"]] = time.monotonic()
            print(
                f"WARN: {node['name']} temporarily unreachable during "
                f"startup ({detail}); waiting for an inspectable state",
                file=sys.stderr,
                flush=True,
            )

    print(
        f"waiting up to {timeout}s for {head['name']} API readiness. A first start compiles "
        "every kernel into the JIT cache and can take 45 minutes; later starts take about "
        "two minutes. Leave it running: a second `cluster start` does not speed it up",
        flush=True,
    )
    started = time.monotonic()
    next_report = started + STARTUP_REPORT_SECONDS
    last_curl = None
    while time.monotonic() < deadline:
        if time.monotonic() >= next_report:
            next_report += STARTUP_REPORT_SECONDS
            print(startup_progress(nodes, head, name, int(time.monotonic() - started)), flush=True)
        unavailable = False
        for node in nodes["nodes"]:
            try:
                state = inspect_container(
                    nodes, node, name, "{{.State.Running}} exit={{.State.ExitCode}} oom={{.State.OOMKilled}}"
                )
            except NodeUnreachable as error:
                unavailable = True
                unreachable(node, str(error))
                continue
            if state is None or not state.startswith("true "):
                state_detail = "absent" if state is None else state.strip()
                raise RuntimeError(
                    f"{node['name']} rank={node['rank']}: {name} stopped before readiness "
                    f"after {int(time.monotonic() - started)}s ({state_detail}). "
                    "Check the rank report and the spark-memguard journal."
                )
            try:
                guarded = memguard_is_active(cluster, nodes, node)
            except NodeUnreachable as error:
                unavailable = True
                unreachable(node, str(error))
                continue
            if not guarded:
                raise RuntimeError(
                    f"{node['name']}: startup memguard is no longer active; "
                    "refusing to continue an unguarded launch"
                )
            if node["name"] in unreachable_since:
                elapsed = int(time.monotonic() - unreachable_since.pop(node["name"]))
                print(
                    f"{node['name']}: control path recovered after {elapsed}s",
                    flush=True,
                )
        if unavailable:
            time.sleep(10)
            continue
        result = run_probe(
            nodes,
            head,
            "curl",
            "--fail",
            "--silent",
            "--show-error",
            "--max-time",
            "3",
            url,
        )
        if api_answered(result):
            print("API ready; JIT/autotuning startup has completed", flush=True)
            return
        last_curl = result.returncode
        time.sleep(1)
    names = ", ".join(sorted(unreachable_since))
    suffix = f"; unreachable nodes: {names}" if names else ""
    probe = "no API probe completed" if last_curl is None else f"last curl exit={last_curl}"
    raise RuntimeError(
        f"{head['name']} rank={head['rank']}: API did not become ready within "
        f"{timeout}s ({probe}){suffix}. Check the rank reports for startup failures."
    )


def memguard_settings(cluster: dict, phase: str, mode: str = "running") -> list[str]:
    """The guard's container, phase, threshold (GiB), interval, container wait
    (seconds), mode and warn line (GiB, 0 for none), from the resolved configuration:
    an arm overlay or a recipe has no such fields of its own, so the guard never reads
    the file. The warn line belongs to the steady guard: the startup guard runs at the
    launch line, above it."""
    host = cluster["host"]
    if phase == "startup":
        values = (host["startup_memguard_gib"], host["startup_memguard_interval_seconds"],
                  host["startup_memguard_wait_seconds"])
    elif phase == "steady":
        values = (host["memguard_gib"], host["memguard_interval_seconds"], 0)
    else:
        raise ValueError(f"memguard phase must be startup or steady, not {phase!r}")
    warn_gib = host.get("memguard_warn_gib", 0) if phase == "steady" else 0
    return [cluster["container"]["name"], phase, *(str(value) for value in values), mode, str(warn_gib)]


GUARD_ATTEMPTS = 3
GUARD_RETRY_SECONDS = 5


def start_memguard(
    cluster: dict,
    nodes: dict,
    node: dict,
    phase: str,
    *,
    prelaunch: bool = False,
) -> None:
    script = f"{repository_path(cluster)}/scripts/memguard-start.sh"
    arguments = [script, *memguard_settings(cluster, phase, "prelaunch" if prelaunch else "running")]
    # The script replaces a guard that is already there, so a dropped connection is safe to
    # repeat. Failing at the first one would roll back an engine that is ready to serve.
    for attempt in range(1, GUARD_ATTEMPTS + 1):
        result = run_probe(nodes, node, *arguments)
        if result.returncode != 255 or attempt == GUARD_ATTEMPTS:
            break
        time.sleep(GUARD_RETRY_SECONDS)
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(
            f"{node['name']}: cannot arm {phase} memguard: {detail}"
        )
    print(f"{node['name']}: {result.stdout.strip()}", flush=True)


def start_memguards(cluster: dict, nodes: dict, phase: str) -> None:
    on_nodes(nodes["nodes"], lambda node: start_memguard(cluster, nodes, node, phase))


def preserve_failed_start_logs(
    cluster: dict,
    nodes: dict,
    started: list[dict],
) -> Path | None:
    """Keep raw logs private. Print only bounded rank details before rollback."""
    if not started:
        return None

    from .failure_report import rank_report

    base = ROOT / "results" / "private" / "failed-starts"
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    base.mkdir(parents=True, exist_ok=True)
    destination = Path(tempfile.mkdtemp(prefix=stamp + "-", dir=base))

    name = cluster["container"]["name"]
    for node in started:
        state = run_probe(nodes, node, "docker", "inspect", "--format", EXIT_STATE_FORMAT, name)
        logs = remote_shell(
            nodes,
            node,
            f"docker logs --timestamps {shlex.quote(name)} 2>&1",
        )
        content = (
            f"node: {node['name']}\n"
            f"container: {name}\n"
            f"inspect_returncode: {state.returncode}\n"
            "\n[docker inspect]\n"
            f"{state.stdout}{state.stderr}"
            "\n[docker logs]\n"
            f"{logs.stdout}{logs.stderr}"
        )
        rank = int(node["rank"])
        rank_report(rank, state, logs)
        (destination / f"rank-{rank}.log").write_text(content, encoding="utf-8")
    return destination


def remove_launched_script(launch_id: str) -> str:
    """Remove the containers of one start. The second pass finds a container whose launch
    outlived the connection it was sent over."""
    label = shlex.quote(f"label={LAUNCH_LABEL}={launch_id}")
    return (
        "for pass in 1 2; do "
        f"ids=$(docker ps --all --quiet --no-trunc --filter {label}) || exit 1; "
        "if [ -n \"$ids\" ]; then docker rm --force $ids >/dev/null || exit 1; fi; "
        "[ \"$pass\" = 2 ] || sleep 2; "
        "done"
    )


def restore_containers(
    cluster: dict,
    nodes: dict,
    backups: dict[str, str],
    attempted: list[dict],
    launch_id: str,
) -> None:
    """Undo a start: remove what it launched, then bring the old containers back.

    ``attempted`` and ``backups`` name every node the start may have changed. What is there
    is read from the node: a container belongs to this start by its launch ID, not by its
    name, which an old container keeps until it is renamed."""
    name = cluster["container"]["name"]
    for node in nodes["nodes"]:
        stop_memguard(cluster, nodes, node)

    def remove_launched(node: dict) -> str | None:
        removed = remote_shell(nodes, node, remove_launched_script(launch_id))
        if removed.returncode:
            return f"{node['name']}: could not remove this start's container: {removed.stderr.strip()}"
        return None

    still_there = set()
    for node, warning in zip(attempted, on_nodes(attempted, remove_launched)):
        if warning:
            print(f"WARN: {warning}", file=sys.stderr)
            still_there.add(node["name"])
    restored = []
    for node in deployment_order(nodes):
        backup = backups.get(node["name"])
        if not backup or node["name"] in still_there:
            continue
        renamed = run_ssh(nodes, node, "docker", "rename", backup, name)
        if renamed.returncode:
            try:
                kept_its_name = (inspect_container(nodes, node, backup) is None
                                 and inspect_container(nodes, node, name) is not None)
            except NodeUnreachable:
                kept_its_name = False
            if not kept_its_name:
                print(f"WARN: {node['name']}: could not restore container name", file=sys.stderr)
                continue
        restored.append(node)
    # The engine just removed gives its memory back over seconds. Until then the old one
    # would start against the startup guard, which kills it.
    try:
        on_nodes(restored, lambda node: wait_for_memory_recovery(cluster, nodes, [node]))
    except RuntimeError as error:
        print(f"WARN: {error}", file=sys.stderr)
    for node in restored:
        try:
            start_memguard(cluster, nodes, node, "startup", prelaunch=True)
        except RuntimeError as error:
            print(
                f"WARN: {error}; did not start restored container unguarded",
                file=sys.stderr,
            )
            continue
        start_result = run_ssh(nodes, node, "docker", "start", name)
        if start_result.returncode:
            # After a lost connection it may be running, so it keeps its guard.
            if start_result.returncode != 255:
                stop_memguard(cluster, nodes, node)
            print(f"WARN: {node['name']}: could not restart previous container", file=sys.stderr)


def guard_running_engines(cluster: dict, nodes: dict) -> None:
    """Arm the steady guard on each node whose engine runs without one."""
    name = cluster["container"]["name"]

    def guard(node: dict) -> None:
        running = inspect_container(nodes, node, name, "{{.State.Running}}")
        if running and running.startswith("true") and not memguard_is_active(cluster, nodes, node):
            start_memguard(cluster, nodes, node, "steady")

    try:
        on_nodes(nodes["nodes"], guard)
    except RuntimeError as error:
        print(f"WARN: an engine may be running without its memory guard: {error}", file=sys.stderr)


def roll_back_start(
    cluster: dict,
    nodes: dict,
    backups: dict[str, str],
    attempted: list[dict],
    launch_id: str,
) -> None:
    """Keep a failed start's logs, undo it, and wait until the old engine serves again.

    Undoing it takes minutes at most and ignores Ctrl-C, SIGTERM and a closed terminal:
    half undone, it would leave the nodes on different engines. The wait can be left."""
    with SignalsHandled(signal.SIG_IGN, signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        try:
            log_directory = preserve_failed_start_logs(cluster, nodes, attempted)
            if log_directory is not None:
                print(
                    f"Private logs in {log_directory.relative_to(ROOT)}. "
                    "Share only the spark report lines and a redacted description.",
                    file=sys.stderr,
                )
        except Exception as capture_error:
            print(
                f"WARN: failed-start evidence incomplete ({type(capture_error).__name__})",
                file=sys.stderr,
            )
        print("rolling back containers started by this command (Ctrl-C does not stop this)", file=sys.stderr)
        restore_containers(cluster, nodes, backups, attempted, launch_id)
        if not backups:
            # Nothing was replaced, but every guard was stopped before the start failed.
            guard_running_engines(cluster, nodes)
            return
    try:
        wait_for_api(cluster, nodes)
        start_memguards(cluster, nodes, "steady")
    except RuntimeError as error:
        print(f"WARN: rollback health check failed: {error}", file=sys.stderr)
        guard_running_engines(cluster, nodes)


# The label naming the profile a container was started from, so a later plan can show
# the live engine's own profile and the command that stops it.
PROFILE_LABEL = "spark.cluster-config"
LAUNCH_LABEL = "spark.launch-id"
# The code the start put into it: ``planned_code``'s record, as JSON.
CODE_LABEL = "spark.code"
# What "the engine's shape" means: a start that changes any of these is a different
# deployment, not a restart.
SHAPE_FLAGS = (("nodes", "--nnodes"), ("tp", "--tensor-parallel-size"),
               ("pp", "--pipeline-parallel-size"),  # an engine of an older release may run stages
               ("context", "--max-model-len"), ("kv", "--kv-cache-memory-bytes"))


def require_named_profile(args: argparse.Namespace) -> None:
    """Every --apply acts on a profile named on the command line, never on the default."""
    if getattr(args, "apply", False) and getattr(args, "cluster_config", None) is None:
        raise SystemExit(
            "--apply changes the nodes, so name the profile: bin/spark --cluster-config PATH ... --apply "
            f"({DEFAULT_CLUSTER_CONFIG} is the default only for read-only commands)"
        )


def engine_shape(command: list[str]) -> dict[str, str | None]:
    """Node count, tensor/pipeline parallelism, context and KV bytes of a vLLM command."""
    def value(flag: str) -> str | None:
        return command[command.index(flag) + 1] if flag in command[:-1] else None

    shape = {key: value(flag) for key, flag in SHAPE_FLAGS}
    shape["nodes"] = shape["nodes"] or "1"
    shape["tp"] = shape["tp"] or "1"
    shape["pp"] = shape["pp"] or "1"
    return shape


def engine_text(shape: dict[str, str | None]) -> str:
    context, kv = shape.get("context"), shape.get("kv")
    context_text = f"{int(context):,}" if context and context.isdigit() else context or "default"
    kv_text = f"{int(kv) / 2**30:.1f} GiB" if kv and kv.isdigit() else kv or "default"
    pp = shape.get("pp")
    pp_text = f"PP{pp} " if pp and pp != "1" else ""
    return f"{shape['nodes']} nodes, {pp_text}TP{shape['tp']}, context {context_text}, KV {kv_text}"


def head_node(nodes: dict) -> dict:
    return next(node for node in nodes["nodes"] if node["head"])


def live_engine(cluster: dict, nodes: dict) -> dict | None:
    """The engine container on the profile's head node, running or stopped; None if absent.

    Raises NodeUnreachable when the head node or its Docker does not answer."""
    head = head_node(nodes)
    found = inspect_container(nodes, head, cluster["container"]["name"])
    if found is None:
        return None
    inspection = json.loads(found)[0]
    return {
        "shape": engine_shape(inspection["Config"]["Cmd"] or []),
        "image": inspection["Config"]["Image"],
        "running": bool(inspection["State"]["Running"]),
        "profile": (inspection["Config"].get("Labels") or {}).get(PROFILE_LABEL),
    }


def describe_live(live: dict | None) -> str:
    if live is None:
        return "no engine container on the head node"
    state = "running" if live["running"] else "stopped"
    return (f"{state}: {engine_text(live['shape'])}, image {live['image']}, "
            f"started from {live['profile'] or 'an unrecorded profile'}")


def shape_changes(live: dict | None, planned: dict[str, str | None]) -> list[str]:
    if live is None:
        return []
    return [key for key, _ in SHAPE_FLAGS if live["shape"].get(key) != planned.get(key)]


def stop_own_profile(live: dict) -> str:
    return f"bin/spark --cluster-config {live['profile'] or 'PATH'} cluster stop --apply"


def start_refusal(live: dict | None, planned: dict[str, str | None], change_shape: bool) -> str | None:
    """Why --apply must not start this profile over the live engine, or None."""
    if live is None:
        return None
    if live["running"] and live["shape"]["nodes"] != planned["nodes"]:
        return (f"a {live['shape']['nodes']}-node engine is running and this profile has {planned['nodes']} "
                "nodes; replacing it here would leave its other nodes on a broken engine. Stop it with its "
                f"own profile first: {stop_own_profile(live)}")
    changes = shape_changes(live, planned)
    if changes and not change_shape:
        return (f"this start changes the engine's {', '.join(changes)} ({engine_text(live['shape'])} -> "
                f"{engine_text(planned)}); pass --change-shape if that is intended")
    return None


def launch_command(cluster: dict, node: dict, config_relative: str, launch_id: str = "LAUNCH_ID",
                   with_api_key: bool = False, code: dict | None = None) -> list[str]:
    """All ranks in one coordinated start share a launch ID, including the head."""
    command = rendered_docker_command(cluster, node, with_api_key)
    recorded = ["--label", f"{CODE_LABEL}={json.dumps(code, separators=(',', ':'))}"] if code else []
    return [*command[:5], "--label", f"{PROFILE_LABEL}={config_relative}",
            "--label", f"{LAUNCH_LABEL}={launch_id}", *recorded, *command[5:]]


def command_cluster_start(args: argparse.Namespace) -> int:
    require_named_profile(args)
    cluster, nodes, upstreams = configuration(args)
    if not args.apply:
        return start_cluster(args, cluster, nodes, upstreams)
    return alone(nodes, f"cluster start of {args.cluster_config}",
                 lambda: start_cluster(args, cluster, nodes, upstreams))


def forget_saved_kv(cluster: dict, nodes: dict) -> None:
    """Remove the head's list of the conversations on NVMe while no engine runs
    (packages/spark_ds41/spark_ds41/kv_offload/saved_slots.py). The blocks themselves stay
    and are overwritten."""
    settings = cluster_recipe.validated_kv_offload(cluster)
    if settings is None:
        return
    head = head_node(nodes)
    try:
        path = cache_host_directory(cluster, f"{settings['ring_dir']}/kv_slots.bin")
    except ValueError as error:
        raise RuntimeError(f"cannot find the list of saved conversations: {error}") from None
    # The container writes it as root.
    result = run_ssh(nodes, head, "sh", "-c", 'rm -f -- "$1" 2>/dev/null || sudo -n rm -f -- "$1"', "sh", path)
    if result.returncode:
        raise RuntimeError(f"{head['name']}: could not remove {path}: {result.stderr.strip()}")
    print(f"{head['name']}: forgot the conversations saved on NVMe ({path})")


def start_cluster(args: argparse.Namespace, cluster: dict, nodes: dict, upstreams: dict) -> int:
    _, config_relative = cluster_config_path(args)
    if args.apply and "shape" in cluster and "benchmark_reference" not in cluster and not args.unqualified_shape:
        raise SystemExit(
            f"no release benchmark qualifies this recipe's image on {cluster['shape']}: bench it in a lab "
            "window first (experiments/2026-10-14-one-recipe/README.md), or pass --unqualified-shape"
        )
    if args.apply and not cluster["deployment"]["launch_enabled"]:
        print(
            "ERROR: this cluster configuration is not authorized for launch",
            file=sys.stderr,
        )
        return 1
    name = cluster["container"]["name"]
    api_key = cluster_recipe.site_api_key(ROOT)
    order = deployment_order(nodes)
    planned = engine_shape(expected_command(cluster, head_node(nodes)))
    try:
        live, unreachable = live_engine(cluster, nodes), None
    except RuntimeError as error:
        live, unreachable = None, str(error)
    changes = shape_changes(live, planned)
    print(f"profile: {config_relative} on {', '.join(node['name'] for node in nodes['nodes'])}")
    print(f"live:    {unreachable or describe_live(live)}")
    print(f"plan:    {engine_text(planned)}, image {cluster['container']['image']}")
    code = planned_code(cluster, nodes, upstreams, config_relative, reach_nodes=unreachable is None)
    for line in code.lines:
        print(f"code:    {line}")
    print("shape:   " + (f"CHANGES {', '.join(changes)}" if changes else "new engine" if live is None else "unchanged"))
    print("start plan (fail-closed startup memory guards):")
    if defragment_before_start(cluster):
        print("  every node: drop clean caches, compact memory and put it in order by DRAM half (host.defragment_before_start)")
    else:
        print("  no defragmentation before launch (host.defragment_before_start is false)")
    for node in order:
        print(f"  {node['name']}: pre-arm startup memguard, launch rank {node['rank']}")
        if getattr(args, "verbose", False):
            print(f"    {shlex.join(launch_command(cluster, node, config_relative, with_api_key=bool(api_key), code=code.record))}")
    print("  API key: " + (f"clients must send the one in {cluster_recipe.SITE_FILE}" if api_key else
                           f"none, any is accepted (set.server.api_key of {cluster_recipe.SITE_FILE})"))
    print("  wait for API/JIT readiness, then switch every node to steady memguard")
    if cluster_recipe.validated_kv_offload(cluster) is not None:
        print("  conversations saved on NVMe: " + (
            "forgotten (--empty-kv-cache)" if getattr(args, "empty_kv_cache", False)
            else "kept if this image, model and settings wrote them"))
    refusal = unreachable or start_refusal(live, planned, getattr(args, "change_shape", False))
    if not args.apply:
        if refusal:
            print(f"--apply would refuse: {refusal}")
        if unreachable is None:
            cluster, glp_warnings = without_missing_glp(cluster, nodes)
            cluster, lora_warnings = without_missing_lora(cluster, nodes)
            findings = [*glp_warnings, *lora_warnings, *code.findings,
                        *start_findings(cluster, nodes, upstreams, allow_existing=args.replace,
                                        cluster_config=config_relative)]
            print("preflight: " + ("--apply would refuse:" if split_findings(findings)[0] else "clean"))
            report_start_findings(findings, config_relative, sys.stdout)
        print("plan only; pass --apply to start the cluster (--verbose prints each docker command)")
        return 0
    if refusal:
        print(f"ERROR: {refusal}", file=sys.stderr)
        return 1

    # From here the profile is the one this site can serve: without its glp or lora
    # block when a node lacks that optional artifact.
    cluster, glp_warnings = without_missing_glp(cluster, nodes)
    cluster, lora_warnings = without_missing_lora(cluster, nodes)
    findings = [*glp_warnings, *lora_warnings, *code.findings,
                *start_findings(cluster, nodes, upstreams, allow_existing=args.replace,
                                cluster_config=config_relative)]
    if not report_start_findings(findings, config_relative, sys.stderr):
        record_operation_failure(args, "preflight")
        return 1

    backup = f"{name}-pre-{int(time.time())}"
    launch_id = uuid.uuid4().hex
    # What a rollback has to look at. A node is recorded before the first command that
    # changes it: a lost connection leaves that command's outcome unknown, not undone.
    backups: dict[str, str] = {}
    attempted: list[dict] = []
    launch_began = time.monotonic()

    def elapsed() -> str:
        return f"+{time.monotonic() - launch_began:.1f}s"

    stage = "disarm"
    try:
        with SignalsHandled(interrupt_operation, signal.SIGTERM, signal.SIGHUP):
            def stop_stale_memguard(node: dict) -> None:
                stop_memguard(cluster, nodes, node)
                if memguard_is_active(cluster, nodes, node):
                    raise RuntimeError(f"{node['name']}: stale memguard is still active; refusing startup")

            on_nodes(nodes["nodes"], stop_stale_memguard)
            if args.replace:
                stage = "replace"
                def replace(node: dict) -> None:
                    """Stop and keep one node's old container."""
                    if inspect_container(nodes, node, name) is None:
                        return
                    backups[node["name"]] = backup
                    stopped = run_ssh(nodes, node, "docker", "stop", "--time", "60", name)
                    if stopped.returncode:
                        raise RuntimeError(f"{node['name']}: could not stop {name}")
                    renamed = run_ssh(nodes, node, "docker", "rename", name, backup)
                    if renamed.returncode:
                        # The rollback starts it again, with a guard.
                        raise RuntimeError(f"{node['name']}: could not preserve {name}")

                # The nodes stop their old containers concurrently (a vLLM shutdown takes
                # several seconds per node); any failure rolls back every node.
                on_nodes(nodes["nodes"], replace)
                wait_for_memory_recovery(
                    cluster, nodes, [node for node in nodes["nodes"] if node["name"] in backups]
                )
            stage = "launch"
            if getattr(args, "empty_kv_cache", False):
                forget_saved_kv(cluster, nodes)
            if defragment_before_start(cluster):
                defragment_buddy_memory(nodes, order)

            def launch_node(node: dict) -> None:
                start_memguard(cluster, nodes, node, "startup", prelaunch=True)
                if not memguard_is_active(cluster, nodes, node):
                    raise RuntimeError(
                        f"{node['name']}: pre-armed startup memguard is not active; "
                        "refusing launch"
                    )
                attempted.append(node)
                command = launch_command(cluster, node, config_relative, launch_id, bool(api_key), code.record)
                if api_key and node["head"]:
                    result = run_ssh(nodes, node, *API_KEY_FROM_STDIN, *command, stdin=api_key + "\n")
                else:
                    result = run_ssh(nodes, node, *command)
                if result.returncode:
                    detail = result.stderr.strip() or result.stdout.strip()
                    raise RuntimeError(
                        f"{node['name']} rank={node['rank']}: launch failed "
                        f"(exit={result.returncode} {elapsed()}): {detail}"
                    )
                print(f"{node['name']}: launched {result.stdout.strip()} ({elapsed()})", flush=True)

            for batch in (order[:-1], order[-1:]):
                on_nodes(batch, launch_node)
            stage = "readiness"
            wait_for_api(cluster, nodes)
            print(f"API ready at {elapsed()}", flush=True)
            stage = "steady guard"
            start_memguards(cluster, nodes, "steady")
    except BaseException as error:
        with contextlib.redirect_stdout(LastingStream(sys.stdout)), \
                contextlib.redirect_stderr(LastingStream(sys.stderr)):
            interrupted = isinstance(error, KeyboardInterrupt)
            detail = str(error) or ("cluster start interrupted" if interrupted else type(error).__name__)
            record_operation_failure(args, stage, detail)
            print(f"ERROR: {detail}", file=sys.stderr)
            roll_back_start(cluster, nodes, backups, attempted, launch_id)
        if interrupted:
            return 130
        if isinstance(error, (RuntimeError, OSError, subprocess.SubprocessError)):
            return 1
        raise

    def remove_backup(node: dict) -> str | None:
        if node["name"] in backups and run_ssh(nodes, node, "docker", "rm", backup).returncode:
            return f"WARN: {node['name']}: retained backup container {backup}"
        return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(nodes["nodes"])) as pool:
        for warning in pool.map(remove_backup, nodes["nodes"]):
            if warning:
                print(warning)
    print(f"cluster ready; memory guards are active on all nodes ({elapsed()})")
    return 0


def stop_engine(cluster: dict, nodes: dict, node: dict, *, remove: bool) -> tuple[list[str], list[str]]:
    """Stop one node's memguard and container; return (messages, errors)."""
    name = cluster["container"]["name"]
    guard = stop_memguard(cluster, nodes, node)
    try:
        if memguard_is_active(cluster, nodes, node):
            detail = guard.stderr.strip() or "unit remains active"
            return [], [f"{node['name']}: could not stop memguard: {detail}"]
        if inspect_container(nodes, node, name) is None:
            return [f"{node['name']}: {name} is already absent"], []
    except NodeUnreachable as error:
        return [], [str(error)]
    stopped = run_ssh(nodes, node, "docker", "stop", "--time", "60", name)
    if stopped.returncode:
        return [], [f"{node['name']}: {stopped.stderr.strip() or f'could not stop {name}'}"]
    if remove:
        removed = run_ssh(nodes, node, "docker", "rm", name)
        if removed.returncode:
            return [], [f"{node['name']}: {removed.stderr.strip() or f'could not remove {name}'}"]
    return [], []


def command_cluster_stop(args: argparse.Namespace) -> int:
    require_named_profile(args)
    cluster, nodes, _ = configuration(args)
    if getattr(args, "orphaned", False) or getattr(args, "watch_orphans", False):
        from .orphan_workers import cleanup
        return cleanup(args, cluster, nodes)
    if not args.apply:
        return stop_cluster(args, cluster, nodes)
    with ClusterLock(nodes, f"cluster stop of {args.cluster_config}") as lock:
        # Stopping is the safe direction: it says who else is at work and goes ahead.
        for problem in lock.problems:
            print(f"WARN: {problem}; stopping anyway", file=sys.stderr)
        return stop_cluster(args, cluster, nodes)


def stop_cluster(args: argparse.Namespace, cluster: dict, nodes: dict) -> int:
    name = cluster["container"]["name"]
    action = "stop and remove" if args.remove else "stop"
    covered = engine_shape(expected_command(cluster, head_node(nodes)))["nodes"]
    refusal = None
    try:
        live = live_engine(cluster, nodes)
        print(f"live: {describe_live(live)}")
        if live and live["running"] and live["shape"]["nodes"] != covered:
            refusal = (f"the running engine spans {live['shape']['nodes']} nodes and this profile covers "
                       f"{covered}; stopping only these would leave the rest on a broken engine. Stop it with "
                       f"its own profile: {stop_own_profile(live)}")
    except RuntimeError as error:
        # Stopping is the safe direction: an unreachable head does not block it.
        print(f"WARN: {error}")
    for node in nodes["nodes"]:
        print(f"{node['name']}: {action} exact container {name} and stop its memguard")
    if not args.apply:
        if refusal:
            print(f"--apply would refuse: {refusal}")
        print("plan only; pass --apply to stop the cluster")
        return 0
    if refusal:
        print(f"ERROR: {refusal}", file=sys.stderr)
        return 1

    def stop_node(node: dict) -> tuple[list[str], list[str]]:
        return stop_engine(cluster, nodes, node, remove=args.remove)

    if getattr(args, "parallel", False):
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(nodes["nodes"])) as pool:
            outcomes = list(pool.map(stop_node, nodes["nodes"]))
    else:
        outcomes = [stop_node(node) for node in nodes["nodes"]]
    failed = False
    for messages, errors in outcomes:
        for message in messages:
            print(message)
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
            failed = True
    if not failed and defragment_before_start(cluster):
        defragment_buddy_memory(nodes, nodes["nodes"], require_released=False)
    return int(failed)


def local_boot_id() -> str | None:
    path = Path("/proc/sys/kernel/random/boot_id")
    try:
        value = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return value or None


def local_host_aliases() -> set[str]:
    aliases = set()
    for raw in (socket.gethostname(), socket.getfqdn()):
        cleaned = raw.strip().lower()
        if cleaned:
            aliases.add(cleaned)
            aliases.add(cleaned.split(".", 1)[0])
    return aliases


def reboot_node_survey_script(cluster: dict) -> str:
    return "\n".join([
        'printf "boot_id=%s\\n" "$(cat /proc/sys/kernel/random/boot_id 2>/dev/null)"',
        f"names=$({serving_containers_command(cluster)} 2>&1); status=$?",
        'printf "containers_rc=%s\\ncontainers=%s\\n" "$status" "$(printf \'%s\' "$names" | tr \'\\n\' \' \')"',
        REBOOT_THERMAL_FAN_QUERY,
    ]) + "\n"


def parse_reboot_node_survey(text: str) -> dict:
    fields: dict[str, str] = {}
    for raw_line in text.splitlines():
        key, sep, value = raw_line.strip().partition("=")
        if sep:
            fields[key] = value.strip()
    boot_id = fields.get("boot_id") or None
    rc_raw = fields.get("containers_rc", "")
    running: list[tuple[str, str | None]] | None = None
    docker_error: str | None = None
    if rc_raw == "0":
        raw_containers = fields.get("containers", "")
        running = [
            (cname, profile or None)
            for cname, _, profile in (item.partition("=") for item in raw_containers.split())
            if cname
        ]
    else:
        docker_error = fields.get("containers") or f"docker ps exited {rc_raw or '?'}"
    return {
        "boot_id": boot_id,
        "running": running,
        "docker_error": docker_error,
        "thermal_fan": parse_reboot_thermal_fan(text),
    }


def survey_reboot_nodes(cluster: dict, nodes: dict) -> list[tuple[dict | None, str | None]]:
    script = reboot_node_survey_script(cluster)

    def one(node: dict) -> tuple[dict | None, str | None]:
        result = remote_shell(nodes, node, script)
        if result.returncode == 255:
            return None, f"unreachable: {result.stderr.strip() or 'SSH failed'}"
        if result.returncode:
            detail = result.stderr.strip() or result.stdout.strip() or f"exit {result.returncode}"
            return None, f"cannot inspect node: {detail}"
        return parse_reboot_node_survey(result.stdout), None

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(nodes["nodes"])) as pool:
        return list(pool.map(one, nodes["nodes"]))


def wait_for_rebooted_nodes(
    nodes: dict,
    targets: list[dict],
    previous_boot_ids: dict[str, str],
    timeout_s: float,
    *,
    poll_s: float = 5.0,
) -> dict[str, str]:
    """Wait until every target reports a new boot_id, Docker readiness and GPU visibility."""
    began = time.monotonic()
    deadline = began + timeout_s
    probe = (
        'bid=$(cat /proc/sys/kernel/random/boot_id 2>/dev/null) || exit 1; '
        '[ -n "$bid" ] || exit 1; '
        'docker info >/dev/null 2>&1 || exit 2; '
        'nvidia-smi -L >/dev/null 2>&1 || exit 3; '
        'printf "%s\\n" "$bid"'
    )
    recovered: dict[str, str] = {}
    pending = list(targets)
    while pending:
        still: list[dict] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(pending)) as pool:
            results = list(pool.map(lambda node: run_probe(nodes, node, "sh", "-c", probe), pending))
        for node, result in zip(pending, results):
            new_id = result.stdout.strip() if result.returncode == 0 else ""
            if new_id and new_id != previous_boot_ids[node["name"]]:
                recovered[node["name"]] = new_id
                elapsed = round(time.monotonic() - began, 1)
                print(f"{node['name']}: booted ({new_id[:8]}, Docker and GPU ready in {elapsed:g} s)", flush=True)
            else:
                still.append(node)
        pending = still
        if not pending:
            return recovered
        if time.monotonic() >= deadline:
            waiting = ", ".join(node["name"] for node in pending)
            raise RuntimeError(f"timed out after {timeout_s:g} s waiting for rebooted nodes: {waiting}")
        time.sleep(poll_s)
    return recovered


def command_cluster_reboot(args: argparse.Namespace) -> int:
    require_named_profile(args)
    cluster, nodes, _ = configuration(args)
    if not args.apply:
        return reboot_cluster(args, cluster, nodes)
    return alone(nodes, f"cluster reboot of {args.cluster_config}",
                 lambda: reboot_cluster(args, cluster, nodes), reboots=True)


def reboot_cluster(args: argparse.Namespace, cluster: dict, nodes: dict) -> int:
    _, config_relative = cluster_config_path(args)
    fan_control = fan_control_enabled(cluster)
    name = cluster["container"]["name"]
    order = deployment_order(nodes)
    covered = engine_shape(expected_command(cluster, head_node(nodes)))["nodes"]

    refusals: list[str] = []
    try:
        live = live_engine(cluster, nodes)
        live_text = describe_live(live)
        if live and live["running"] and live["shape"]["nodes"] != covered:
            refusals.append(
                f"the running engine spans {live['shape']['nodes']} nodes and this profile covers "
                f"{covered}; stopping or rebooting only these would leave the rest on a broken engine. "
                f"Stop it with its own profile first: {stop_own_profile(live)}"
            )
    except RuntimeError as error:
        live = None
        live_text = str(error)
        refusals.append(str(error))

    surveys = survey_reboot_nodes(cluster, nodes)
    host_boot_id = local_boot_id()
    host_names = local_host_aliases()
    thermal_summaries: list[str] = []
    engines: dict[tuple[str, str | None], list[str]] = {}
    boot_ids: dict[str, str] = {}

    for node, (found, problem) in zip(nodes["nodes"], surveys):
        if node["name"].lower() in host_names:
            refusals.append(
                f"this command runs from an off-cluster host (such as the laptop), not on target node {node['name']}"
            )
        if problem or found is None:
            thermal_summaries.append(f"{node['name']} unreachable")
            refusals.append(f"{node['name']}: {problem or 'unreachable'}; a reboot covers every configured node or none")
            continue
        if host_boot_id and found["boot_id"] == host_boot_id:
            refusals.append(
                f"this command runs from an off-cluster host (such as the laptop), not on target node {node['name']}"
            )
        if not found["boot_id"]:
            refusals.append(f"{node['name']}: cannot read /proc/sys/kernel/random/boot_id")
        else:
            boot_ids[node["name"]] = found["boot_id"]
        if found["thermal_fan"] is None:
            thermal_summaries.append(f"{node['name']} thermal zones unreadable")
            refusals.append(f"{node['name']}: cannot read thermal zones")
        else:
            thermal_summaries.append(
                describe_reboot_thermal_fan(node["name"], found["thermal_fan"], fan_control=fan_control)
            )
        if found["running"] is None:
            detail = docker_error_detail(node["name"], found["docker_error"] or "no container listing")
            refusals.append(f"{node['name']}: cannot tell whether an engine is running: {detail}")
        for engine in found["running"] or []:
            engines.setdefault(engine, []).append(node["name"])

    for (container, profile), where in engines.items():
        if container != name:
            refusals.append(
                f"{container} is serving on {', '.join(where)}; stop it with its own profile before rebooting: "
                f"{stop_own_profile({'profile': profile})}"
            )
        elif not args.stop:
            refusals.append(
                f"{container} is running on {', '.join(where)}; pass --stop to stop it before cooling and rebooting"
            )

    refusals = list(dict.fromkeys(refusals))
    print(f"profile: {config_relative} on {', '.join(node['name'] for node in nodes['nodes'])}")
    print(f"live:    {live_text}")
    print(f"thermal: {', '.join(thermal_summaries)}")
    print("reboot plan:")
    if args.stop:
        stop_verb = "stop and remove" if args.remove else "stop"
        print(f"  every node: {stop_verb} exact container {name} and stop its memguard")
    print(
        f"  every node: cool below {args.cool_below:g} C, settle >= {args.cool_dwell:g} s, "
        "and verify fans are in the low automatic state"
    )
    print(
        f"  reboot in order ({', '.join(node['name'] for node in order)}) and wait up to "
        f"{args.boot_timeout:g} s for a new boot_id, Docker and GPU readiness"
    )
    if not args.apply:
        for refusal in refusals:
            print(f"--apply would refuse: {refusal}")
        print("plan only; pass --apply to cool and reboot the cluster")
        return 0
    if refusals:
        for refusal in refusals:
            print(f"ERROR: {refusal}", file=sys.stderr)
        return 1

    if args.stop:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(nodes["nodes"])) as pool:
            stops = pool.map(lambda node: stop_engine(cluster, nodes, node, remove=args.remove), nodes["nodes"])
            stop_errors = [error for _, errors in stops for error in errors]
        if stop_errors:
            for err in stop_errors:
                print(f"ERROR: {err}", file=sys.stderr)
            return 1
        post_stop = survey_reboot_nodes(cluster, nodes)
        still_serving = [
            f"{node['name']} ({', '.join(c for c, _ in (found['running'] or []))})"
            for node, (found, problem) in zip(nodes["nodes"], post_stop)
            if problem or found is None or found["running"] is None or found["running"]
        ]
        if still_serving:
            print(
                f"ERROR: containers remain active or unverified after --stop: {', '.join(still_serving)}",
                file=sys.stderr,
            )
            return 1

    try:
        cool_for_reboot(
            nodes,
            nodes["nodes"],
            args.cool_below,
            args.cool_timeout,
            min_cool_s=args.cool_dwell,
            fan_control=fan_control,
        )
    except RuntimeError as error:
        print(f"ERROR: reboot cooling failed: {error}", file=sys.stderr)
        return 1

    for node in order:
        triggered = run_ssh(nodes, node, "sh", "-c", "sync && sudo -n systemctl reboot")
        if triggered.returncode not in (0, 255):
            detail = (triggered.stderr or triggered.stdout).strip() or f"exit {triggered.returncode}"
            print(f"ERROR: {node['name']}: reboot failed: {detail}", file=sys.stderr)
            return 1
        print(f"{node['name']}: reboot triggered (previous boot {boot_ids[node['name']][:8]})", flush=True)

    try:
        wait_for_rebooted_nodes(nodes, nodes["nodes"], boot_ids, args.boot_timeout)
    except RuntimeError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(f"all {len(nodes['nodes'])} nodes rebooted cleanly after cooldown")
    return 0


# The nodes' long-lived JIT caches: the directories the profile's environment names under
# the container's cache mount. They outlive the image that filled them, so `cache status`
# shows what each node holds and `cache clear` empties them on every node.
CACHE_MOUNT = "/cache"
JIT_CACHES = {
    "tilelang": ("TILELANG_CACHE_DIR",),
    "nv-compute": ("CUDA_CACHE_PATH",),
    "triton": ("TRITON_CACHE_DIR",),
    "vllm": ("VLLM_CACHE_ROOT", "VLLM_CACHE_DIR"),
}
# Shown by `cache status` only: it holds the caches above and whatever else the engine
# keeps beside them, so `cache clear` never takes it whole.
JIT_CACHE_PARENT = {"xdg": ("XDG_CACHE_HOME",)}
# The files below the current directory as "files, bytes, oldest, newest" (modification
# times in epoch seconds), tab-separated: one line of size and time a file, summed by awk.
CACHE_SUMMARY_AWK = (
    "{ files += 1; bytes += $1; if (files == 1 || $2 < oldest) oldest = $2; "
    "if (files == 1 || $2 > newest) newest = $2 } "
    'END { printf "%d\\t%.0f\\t%.0f\\t%.0f", files, bytes, oldest, newest }'
)
CACHE_SUMMARY = f"find . -type f -printf '%s %T@\\n' 2>/dev/null | awk {shlex.quote(CACHE_SUMMARY_AWK)}"


def cache_host_directory(cluster: dict, container_path: str) -> str:
    """The node directory behind a container path strictly inside the cache mount.

    Every path `cache clear` empties passes through here. The path must be absolute, name
    no `..`, and lie at least two directories below the mount: never the mount itself, nor
    a directory right under it, which other state shares. No other mount may cover it,
    because its files would then live elsewhere. Anything else raises ValueError."""
    return cache_submount_directory(cluster, container_path, min_depth=2)


MULTI_ROOT_CACHE_VARIABLES = frozenset({"TILELANG_CACHE_DIR"})


def profile_caches(
    cluster: dict,
    caches: dict[str, tuple[str, ...]],
    *,
    include_read_only: bool = True,
) -> tuple[list[dict], list[str], list[str]]:
    """The node directories of the named caches, as the profile's environment sets them:
    the directories, a note for each cache the profile does not set, and each value the
    path guard refuses.

    Variables in ``MULTI_ROOT_CACHE_VARIABLES`` (such as TileLang's ``TILELANG_CACHE_DIR``,
    TileLang #3807) accept colon-separated roots where the first root is writable and
    subsequent roots are read-only lookup directories. ``cache status`` inspects all roots;
    ``cache clear`` passes ``include_read_only=False`` so read-only roots are never emptied."""
    environment = cluster.get("environment", {})
    directories, unset, refused = [], [], []
    for name, variables in caches.items():
        # Preserve insertion order of (path, read_only) -> list of variable names
        values: dict[str, tuple[list[str], bool]] = {}
        any_set = False
        for variable in variables:
            raw = environment.get(variable)
            if not raw:
                continue
            any_set = True
            raw_str = str(raw)
            if variable in MULTI_ROOT_CACHE_VARIABLES and ":" in raw_str:
                parts = raw_str.split(":")
                if any(not part for part in parts):
                    refused.append(
                        f"{name}: {variable}={raw_str}: multi-root cache path must not contain empty segments"
                    )
                    continue
                entries = [(part, idx > 0) for idx, part in enumerate(parts)]
            else:
                entries = [(raw_str, False)]
            for part, read_only in entries:
                if read_only and not include_read_only:
                    continue
                if part in values:
                    named, prev_ro = values[part]
                    if variable not in named:
                        named.append(variable)
                    values[part] = (named, prev_ro and read_only)
                else:
                    values[part] = ([variable], read_only)
        if not any_set:
            unset.append(f"{name}: the profile sets no {' or '.join(variables)}; skipped")
        for value, (named, read_only) in values.items():
            try:
                host = cache_host_directory(cluster, value)
            except ValueError as error:
                refused.append(f"{name}: {', '.join(named)}={value}: {error}")
                continue
            entry = {"name": name, "variables": named, "container": value, "host": host}
            if read_only:
                entry["read_only"] = True
            directories.append(entry)
    return directories, unset, refused


def serving_containers_command(cluster: dict) -> str:
    """List a node's running serving containers, each with the profile it was started from."""
    return shlex.join(["docker", "ps", *serving_filters(cluster), "--format",
                       f'{{{{.Names}}}}={{{{.Label "{PROFILE_LABEL}"}}}}'])


def cache_survey_script(cluster: dict, directories: list[dict], *, containers: bool) -> str:
    """One read-only remote script: each directory's presence, files, bytes and oldest and
    newest file time, TileLang's kernel and binary entries, and (for a clear) the running
    serving containers."""
    # The container writes the caches as root, and some (nv-compute) are closed to everyone
    # else: such a directory is read through `sudo -n`, and reported unreadable without it.
    as_root = shlex.quote(f'cd -- "$1" && {CACHE_SUMMARY}')
    lines = ["summary() { if [ -r \"$1\" ] && [ -x \"$1\" ]; then "
             f"(cd -- \"$1\" && {CACHE_SUMMARY}); else "
             f"sudo -n sh -c {as_root} sh \"$1\" 2>/dev/null || printf unreadable; fi; }}"]
    if containers:
        lines.append(f"names=$({serving_containers_command(cluster)} 2>&1); status=$?")
        lines.append("printf 'containers\\t%s\\t%s\\n' \"$status\" \"$(printf '%s' \"$names\" | tr '\\n' ' ')\"")
    for index, directory in enumerate(directories):
        lines.append(f"d={shlex.quote(directory['host'])}")
        lines.append(f"if [ -d \"$d\" ]; then printf 'cache\\t{index}\\tpresent\\t%s\\n' \"$(summary \"$d\")\"; "
                     f"else printf 'cache\\t{index}\\tabsent\\n'; fi")
        if directory["name"] == "tilelang":
            lines.append(
                'for sub in "$d"/*/linux-*/kernels "$d"/*/cuda-binaries; do [ -d "$sub" ] || continue; '
                f"printf 'entries\\t{index}\\t%s\\t%s\\n' \"${{sub#\"$d\"/}}\" "
                '"$(find "$sub" -mindepth 1 -maxdepth 1 | wc -l)"; done')
    return "\n".join(lines) + "\n"


def parse_cache_survey(text: str, count: int) -> dict:
    """A survey's output: `caches` (one record per directory, in order), and `running`
    ((container, profile) pairs) or `docker_error` when the script listed containers."""
    caches: list[dict | None] = [None] * count
    found: dict = {"caches": caches, "running": None, "docker_error": None}
    for line in text.splitlines():
        fields = line.split("\t")
        try:
            if fields[0] == "containers":
                if fields[1] == "0":
                    found["running"] = [(name, profile or None) for name, _, profile in
                                        (item.partition("=") for item in fields[2].split())]
                else:
                    found["docker_error"] = fields[2].strip() or f"docker ps exited {fields[1]}"
            elif fields[0] == "cache" and fields[2] == "absent":
                caches[int(fields[1])] = {"present": False, "entries": []}
            elif fields[0] == "cache" and fields[3:] == ["unreadable"]:
                caches[int(fields[1])] = {"present": True, "unreadable": True, "entries": []}
            elif fields[0] == "cache":
                files, size, oldest, newest = (int(value) for value in fields[3:7])
                caches[int(fields[1])] = {"present": True, "files": files, "bytes": size,
                                          "oldest": oldest, "newest": newest, "entries": []}
            elif fields[0] == "entries":
                caches[int(fields[1])]["entries"].append((fields[2], int(fields[3])))
        except (IndexError, ValueError, TypeError) as error:
            raise ValueError(f"unreadable line {line!r}") from error
    if None in caches:
        raise ValueError("the node did not report every cache directory")
    return found


def survey_caches(cluster: dict, nodes: dict, directories: list[dict], *,
                  containers: bool) -> list[tuple[dict | None, str | None]]:
    """Every node's survey, the nodes concurrently and in node order: one remote call a
    node, and (None, why) for a node that cannot be reached or read."""
    script = cache_survey_script(cluster, directories, containers=containers)

    def one(node: dict) -> tuple[dict | None, str | None]:
        result = remote_shell(nodes, node, script)
        if result.returncode == 255:
            return None, f"unreachable: {result.stderr.strip() or 'SSH failed'}"
        if result.returncode:
            detail = result.stderr.strip() or result.stdout.strip() or f"exit {result.returncode}"
            return None, f"cannot inspect the caches: {detail}"
        try:
            return parse_cache_survey(result.stdout, len(directories)), None
        except ValueError as error:
            return None, f"cannot inspect the caches: {error}"

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(nodes["nodes"])) as pool:
        return list(pool.map(one, nodes["nodes"]))


def cache_text(cache: dict) -> str:
    if not cache["present"]:
        return "absent"
    if cache.get("unreadable"):
        return "present, closed to the SSH user and sudo -n"
    if not cache["files"]:
        return "present, no files"
    oldest, newest = (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(cache[key])) for key in ("oldest", "newest"))
    return (f"{cache_size_text(cache['bytes'])} in {cache['files']:,} files, "
            f"modified {oldest} to {newest}")


def command_cache_status(args: argparse.Namespace) -> int:
    cluster, nodes, _ = configuration(args)
    _, config_relative = cluster_config_path(args)
    directories, unset, refused = profile_caches(cluster, {**JIT_CACHES, **JIT_CACHE_PARENT})
    print(f"profile: {config_relative} on {', '.join(node['name'] for node in nodes['nodes'])}")
    for directory in directories:
        if directory["name"] in JIT_CACHE_PARENT:
            note = " (shown only; cache clear does not empty it)"
        elif directory.get("read_only"):
            note = " (read-only lookup root; cache clear does not empty it)"
        else:
            note = ""
        print(f"{directory['name']}: {', '.join(directory['variables'])}={directory['container']}{note}")
    for note in unset:
        print(note)
    for problem in refused:
        print(f"ERROR: {problem}", file=sys.stderr)
    failed = bool(refused)
    if not directories:
        return int(failed)
    surveys = survey_caches(cluster, nodes, directories, containers=False)
    for node, (found, problem) in zip(nodes["nodes"], surveys):
        if problem:
            print(f"ERROR: {node['name']}: {problem}", file=sys.stderr)
            failed = True
            continue
        print(f"{node['name']}:")
        for directory, cache in zip(directories, found["caches"]):
            print(f"  {directory['name']}: {directory['host']}: {cache_text(cache)}")
            for relative, count in cache["entries"]:
                print(f"    {relative}: {count:,} entries")
    return int(failed)


def cache_clear_script(cluster: dict, directory: dict) -> str:
    """Empty one cache directory on a node and keep the directory itself: the engine expects
    it, and it may be a mount point.

    The script deletes only below the directory's resolved path, and only when that path
    lies at least two levels inside the cache mount's own directory, so no empty variable,
    missing directory or symbolic link can point it anywhere else. It refuses while a
    serving container runs on the node. The container writes the caches as root, and
    closes some to everyone else: what the SSH user cannot enter or remove goes through
    `sudo -n`."""
    return "\n".join([
        "set -u",
        f"dir={shlex.quote(directory['host'])}",
        f"root={shlex.quote(cache_mount_source(cluster))}",
        f"running=$({serving_containers_command(cluster)}) || "
        "{ echo 'cannot list the running containers' >&2; exit 3; }",
        "[ -z \"$running\" ] || { echo \"a serving container is running: $running\" >&2; exit 3; }",
        "[ -e \"$dir\" ] || { echo absent; exit 0; }",
        "root=$(cd -- \"$root\" && pwd -P) || exit 4",
        "if [ -r \"$dir\" ] && [ -x \"$dir\" ]; then as_root=; else as_root='sudo -n'; fi",
        "real=$($as_root sh -c 'cd -- \"$1\" && pwd -P' sh \"$dir\") || "
        "{ echo \"cannot enter $dir\" >&2; exit 4; }",
        "case \"$real\" in \"$root\"/*/*) ;; "
        "*) echo \"$dir resolves to $real, not a cache directory of $root\" >&2; exit 4 ;; esac",
        f"summary=$($as_root sh -c {shlex.quote(f'cd -- "$1" && {CACHE_SUMMARY}')} sh \"$real\")",
        "$as_root find \"$real\" -mindepth 1 -delete 2>/dev/null",
        "if [ -n \"$($as_root find \"$real\" -mindepth 1 -print -quit 2>/dev/null)\" ]; then "
        "sudo -n find \"$real\" -mindepth 1 -delete || "
        "{ echo 'sudo -n could not remove the files the SSH user cannot' >&2; exit 5; }; fi",
        "[ -z \"$(sudo -n find \"$real\" -mindepth 1 -print -quit 2>/dev/null || "
        "find \"$real\" -mindepth 1 -print -quit)\" ] || { echo 'files remain' >&2; exit 5; }",
        "printf 'removed\\t%s\\n' \"$summary\"",
    ]) + "\n"


def command_cache_clear(args: argparse.Namespace) -> int:
    require_named_profile(args)
    cluster, nodes, _ = configuration(args)
    _, config_relative = cluster_config_path(args)
    selected = list(dict.fromkeys(getattr(args, "only", None) or JIT_CACHES))
    directories, unset, refused = profile_caches(
        cluster, {name: JIT_CACHES[name] for name in selected}, include_read_only=False
    )
    print(f"profile: {config_relative} on {', '.join(node['name'] for node in nodes['nodes'])}")
    for note in unset:
        print(note)
    if refused:
        for problem in refused:
            print(f"ERROR: {problem}", file=sys.stderr)
        return 1
    if not directories:
        print("nothing to clear: the profile names none of the selected caches")
        return 0

    # A clear covers every configured node or none, so every node is read before any is changed.
    surveys = survey_caches(cluster, nodes, directories, containers=True)
    refusals: list[str] = []
    engines: dict[tuple[str, str | None], list[str]] = {}
    for node, (found, problem) in zip(nodes["nodes"], surveys):
        if problem:
            refusals.append(f"{node['name']}: {problem}; a clear covers every configured node or none")
            continue
        for directory, cache in zip(directories, found["caches"]):
            print(f"{node['name']}: empty {directory['host']} ({directory['name']}: {cache_text(cache)})")
        if found["running"] is None:
            detail = docker_error_detail(node["name"], found["docker_error"] or "no container listing")
            refusals.append(f"{node['name']}: cannot tell whether an engine is running: {detail}")
        for engine in found["running"] or []:
            engines.setdefault(engine, []).append(node["name"])
    for (container, profile), where in engines.items():
        refusals.append(
            f"{container} is running on {', '.join(where)}, and a running engine has frozen its kernel set "
            f"against these caches; cluster stop comes first: {stop_own_profile({'profile': profile})}")
    if not args.apply:
        for refusal in refusals:
            print(f"--apply would refuse: {refusal}")
        print("plan only; pass --apply to clear the caches")
        return 0
    if refusals:
        for refusal in refusals:
            print(f"ERROR: {refusal}", file=sys.stderr)
        print("nothing was cleared on any node", file=sys.stderr)
        return 1

    def clear_node(node: dict) -> tuple[list[str], list[str]]:
        """Empty one node's directories; return (messages, errors)."""
        messages, errors = [], []
        for directory in directories:
            where = f"{node['name']}: {directory['host']} ({directory['name']})"
            result = remote_shell(nodes, node, cache_clear_script(cluster, directory))
            removed = re.search(r"^removed\t(\d+)\t(\d+)\t", result.stdout, re.MULTILINE)
            if result.returncode == 0 and removed:
                files, size = int(removed.group(1)), int(removed.group(2))
                messages.append(f"{where}: removed {files:,} files, {cache_size_text(size)}")
            elif result.returncode == 0 and "absent" in result.stdout.split():
                messages.append(f"{where}: absent, nothing to remove")
            else:
                detail = result.stderr.strip() or result.stdout.strip() or f"exit {result.returncode}"
                errors.append(f"{where}: not cleared: {detail}")
        return messages, errors

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(nodes["nodes"])) as pool:
        outcomes = list(pool.map(clear_node, nodes["nodes"]))
    failed = False
    for messages, errors in outcomes:
        for message in messages:
            print(message)
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
            failed = True
    return int(failed)


_PRUNE_STATS_PY = """
import os, sys
p = sys.argv[1]
st = os.lstat(p)
if os.path.islink(p):
    sys.exit(4)
if os.path.isfile(p):
    print("1\\t%d" % int(st.st_size))
elif os.path.isdir(p):
    files, total, stack = 0, 0, [p]
    while stack:
        cur = stack.pop()
        with os.scandir(cur) as it:
            for e in it:
                if e.is_symlink():
                    continue
                if e.is_dir(follow_symlinks=False):
                    stack.append(e.path)
                elif e.is_file(follow_symlinks=False):
                    files += 1
                    total += int(e.stat(follow_symlinks=False).st_size)
    print("%d\\t%d" % (files, total))
else:
    sys.exit(4)
"""


def stale_cache_survey_script(cluster: dict, paths: dict, *, containers: bool) -> str:
    """Read-only remote script listing stale model cache entries under ``/cache`` and
    (when ``containers`` is True) running serving containers."""
    lines: list[str] = []
    if containers:
        lines.append(f"names=$({serving_containers_command(cluster)} 2>&1); status=$?")
        lines.append("printf 'containers\\t%s\\t%s\\n' \"$status\" \"$(printf '%s' \"$names\" | tr '\\n' ' ')\"")
    lines.append(stale_cache_probe_command(paths))
    lines.append("printf 'stale\\t%s\\n' \"$probe\"")
    return "\n".join(lines) + "\n"


def parse_stale_cache_survey(text: str) -> dict:
    """Parse ``stale_cache_survey_script`` output into ``items``, ``free_bytes``,
    ``unreadable``, ``running`` and ``docker_error``."""
    found: dict = {"items": None, "free_bytes": None, "unreadable": False, "running": None, "docker_error": None}
    for line in text.splitlines():
        fields = line.split("\t", 2)
        if fields[0] == "containers" and len(fields) == 3:
            if fields[1] == "0":
                found["running"] = [(name, profile or None) for name, _, profile in
                                    (item.partition("=") for item in fields[2].split())]
            else:
                found["docker_error"] = fields[2].strip() or f"docker ps exited {fields[1]}"
        elif fields[0] == "stale" and len(fields) >= 2:
            raw = fields[1].strip()
            if not raw:
                raise ValueError("empty stale-cache probe output")
            try:
                payload = json.loads(raw)
            except ValueError as error:
                raise ValueError(f"invalid stale-cache JSON {raw!r}") from error
            if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
                raise ValueError(f"malformed stale-cache report {raw!r}")
            found["items"] = payload["items"]
            found["free_bytes"] = payload.get("free_bytes")
            found["unreadable"] = bool(payload.get("unreadable"))
    if found["items"] is None:
        raise ValueError("the node did not report stale-cache inventory")
    return found


def survey_stale_caches(
    cluster: dict,
    nodes: dict,
    paths: dict,
    *,
    containers: bool,
) -> list[tuple[dict | None, str | None]]:
    """Survey stale model caches on every configured node concurrently."""
    script = stale_cache_survey_script(cluster, paths, containers=containers)

    def one(node: dict) -> tuple[dict | None, str | None]:
        result = remote_shell(nodes, node, script)
        if result.returncode == 255:
            return None, f"unreachable: {result.stderr.strip() or 'SSH failed'}"
        if result.returncode:
            detail = result.stderr.strip() or result.stdout.strip() or f"exit {result.returncode}"
            return None, f"cannot inspect stale caches: {detail}"
        try:
            return parse_stale_cache_survey(result.stdout), None
        except ValueError as error:
            return None, f"cannot inspect stale caches: {error}"

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(nodes["nodes"])) as pool:
        return list(pool.map(one, nodes["nodes"]))


def validate_prune_item(cluster: dict, item: dict) -> tuple[str, str, str]:
    """Validate a surveyed stale cache entry against the profile's ``/cache`` mount and
    entry-name whitelist. Returns ``(host_root, target_path, entry_type)``."""
    root = PurePosixPath(cache_mount_source(cluster))
    raw_path = str(item.get("path") or "")
    entry_type = str(item.get("entry_type") or "")
    kind = str(item.get("kind") or "")
    if entry_type not in ("dir", "file"):
        raise ValueError(f"unsupported prune entry_type {entry_type!r} for {raw_path!r}")
    target = PurePosixPath(raw_path)
    if not target.is_absolute() or ".." in target.parts:
        raise ValueError(f"{raw_path!r} is not an absolute path without '..'")
    if not SAFE_CACHE_ENTRY_RE.fullmatch(target.name):
        raise ValueError(f"{raw_path!r} basename {target.name!r} contains disallowed characters")
    try:
        below = target.relative_to(root)
    except ValueError:
        raise ValueError(f"{raw_path!r} is not under the cache mount {str(root)!r}") from None
    if kind == "kv-test":
        if len(below.parts) != 1 or entry_type != "dir" or not KV_TEST_DIR_RE.fullmatch(target.name):
            raise ValueError(f"{raw_path!r} is not a valid kv-test directory under {str(root)!r}")
    elif len(below.parts) < 2:
        raise ValueError(f"{raw_path!r} is not at least two levels below {str(root)!r}")
    container_equiv = PurePosixPath(CACHE_MOUNT) / below
    for _, mount_target, _ in cluster.get("container", {}).get("mounts", ()):
        other = PurePosixPath(str(mount_target))
        if other != PurePosixPath(CACHE_MOUNT) and (other == container_equiv or other in container_equiv.parents):
            raise ValueError(f"{raw_path!r} is covered by another mount, {mount_target}")
    return str(root), str(target), entry_type


def cache_prune_script(cluster: dict, item: dict) -> str:
    """Remove one validated stale model cache directory or file under ``/cache`` without ``rm``.

    Refuses when any serving container is running, when the target or its parent resolves
    outside the cache mount, or when the target itself is a symbolic link."""
    root, target, entry_type = validate_prune_item(cluster, item)
    kind = str(item.get("kind") or "")
    depth_guard = (
        '"$root"/ds41_kv_nvme*_test*)'
        if kind == "kv-test"
        else '"$root"/*/*)'
    )
    stats_cmd = f"python3 -c {shlex.quote(_PRUNE_STATS_PY)}"
    lines = [
        "set -u",
        f"target={shlex.quote(target)}",
        f"root={shlex.quote(root)}",
        f"running=$({serving_containers_command(cluster)}) || "
        "{ echo 'cannot list the running containers' >&2; exit 3; }",
        "[ -z \"$running\" ] || { echo \"a serving container is running: $running\" >&2; exit 3; }",
        "parent_dir=$(dirname -- \"$target\")",
        "base=$(basename -- \"$target\")",
        "[ -e \"$parent_dir\" ] || { echo absent; exit 0; }",
        "if [ -r \"$parent_dir\" ] && [ -x \"$parent_dir\" ]; then as_root=; else as_root='sudo -n'; fi",
        "if $as_root test -L \"$target\" 2>/dev/null; then echo \"$target is a symbolic link\" >&2; exit 4; fi",
        "$as_root test -e \"$target\" 2>/dev/null || { echo absent; exit 0; }",
        "root=$(cd -- \"$root\" && pwd -P) || exit 4",
        "parent=$($as_root sh -c 'cd -- \"$1\" && pwd -P' sh \"$parent_dir\") || "
        "{ echo \"cannot enter $parent_dir\" >&2; exit 4; }",
        "real=\"$parent/$base\"",
        f"case \"$real\" in {depth_guard} ;; "
        "*) echo \"$target resolves to $real, not an allowed cache path of $root\" >&2; exit 4 ;; esac",
        "if $as_root test -L \"$real\" 2>/dev/null; then echo \"$real is a symbolic link\" >&2; exit 4; fi",
        f"summary=$($as_root {stats_cmd} \"$real\" 2>/dev/null) || "
        f"summary=$(sudo -n {stats_cmd} \"$real\" 2>/dev/null) || "
        "{ echo \"cannot stat $real\" >&2; exit 4; }",
    ]
    if entry_type == "dir":
        lines.extend([
            "$as_root test -d \"$real\" || { echo \"$real is not a directory\" >&2; exit 4; }",
            "$as_root find \"$real\" -mindepth 1 -delete 2>/dev/null",
            "$as_root rmdir \"$real\" 2>/dev/null || { "
            "sudo -n find \"$real\" -mindepth 1 -delete && sudo -n rmdir \"$real\" || "
            "{ echo 'sudo -n could not remove the directory the SSH user cannot' >&2; exit 5; }; }",
        ])
    else:
        lines.extend([
            "$as_root test -f \"$real\" || { echo \"$real is not a regular file\" >&2; exit 4; }",
            "$as_root find \"$parent\" -mindepth 1 -maxdepth 1 -type f -name \"$base\" -delete 2>/dev/null",
            "if [ -n \"$as_root\" ]; then left=$(sudo -n find \"$parent\" -mindepth 1 -maxdepth 1 -name \"$base\" -print -quit 2>/dev/null); "
            "else left=$(find \"$parent\" -mindepth 1 -maxdepth 1 -name \"$base\" -print -quit 2>/dev/null); fi",
            "if [ -n \"$left\" ]; then "
            "sudo -n find \"$parent\" -mindepth 1 -maxdepth 1 -type f -name \"$base\" -delete || "
            "{ echo 'sudo -n could not remove the file the SSH user cannot' >&2; exit 5; }; fi",
        ])
    lines.extend([
        "if [ -n \"$as_root\" ]; then remain=$(sudo -n find \"$parent\" -mindepth 1 -maxdepth 1 -name \"$base\" -print -quit 2>/dev/null); "
        "else remain=$(find \"$parent\" -mindepth 1 -maxdepth 1 -name \"$base\" -print -quit 2>/dev/null); fi",
        "[ -z \"$remain\" ] || { echo 'files remain' >&2; exit 5; }",
        "printf 'removed\\t%s\\n' \"$summary\"",
    ])
    return "\n".join(lines) + "\n"


def stale_item_text(item: dict) -> str:
    size = cache_size_text(int(item.get("bytes") or 0))
    if item.get("entry_type") == "dir":
        files = int(item.get("files") or 0)
        noun = "file" if files == 1 else "files"
        return f"{item.get('kind', 'cache')}: {size} in {files:,} {noun}"
    return f"{item.get('kind', 'cache')}: {size}"


def command_cache_prune(args: argparse.Namespace) -> int:
    require_named_profile(args)
    cluster, nodes, _ = configuration(args)
    _, config_relative = cluster_config_path(args)
    paths, refused = profile_model_cache_paths(cluster)
    print(f"profile: {config_relative} on {', '.join(node['name'] for node in nodes['nodes'])}")
    if refused or paths is None:
        for problem in refused:
            print(f"ERROR: {problem}", file=sys.stderr)
        return 1

    surveys = survey_stale_caches(cluster, nodes, paths, containers=True)
    refusals: list[str] = []
    engines: dict[tuple[str, str | None], list[str]] = {}
    planned_by_node: dict[str, list[dict]] = {}
    total_items = 0
    for node, (found, problem) in zip(nodes["nodes"], surveys):
        if problem:
            refusals.append(f"{node['name']}: {problem}; a prune covers every configured node or none")
            continue
        if found.get("unreadable"):
            refusals.append(
                f"{node['name']}: some cache directories under {paths['root']} are closed to the SSH user and sudo -n"
            )
        items = list(found["items"])
        valid_items: list[dict] = []
        for item in items:
            try:
                validate_prune_item(cluster, item)
            except ValueError as error:
                refusals.append(f"{node['name']}: refused stale path {item.get('path')!r}: {error}")
                continue
            valid_items.append(item)
            print(f"{node['name']}: remove {item['path']} ({stale_item_text(item)})")
        planned_by_node[node["name"]] = valid_items
        total_items += len(valid_items)
        if found["running"] is None:
            detail = docker_error_detail(node["name"], found["docker_error"] or "no container listing")
            refusals.append(f"{node['name']}: cannot tell whether an engine is running: {detail}")
        for engine in found["running"] or []:
            engines.setdefault(engine, []).append(node["name"])
    for (container, profile), where in engines.items():
        refusals.append(
            f"{container} is running on {', '.join(where)}; "
            f"cluster stop comes first: {stop_own_profile({'profile': profile})}"
        )
    if total_items == 0 and not refusals:
        print(f"nothing to prune: no stale model caches under {paths['root']}")
        return 0
    if not args.apply:
        if total_items == 0:
            print(f"no stale model caches visible under {paths['root']}")
        for refusal in refusals:
            print(f"--apply would refuse: {refusal}")
        print("plan only; pass --apply to prune the stale caches")
        return 0
    if refusals:
        for refusal in refusals:
            print(f"ERROR: {refusal}", file=sys.stderr)
        print("nothing was pruned on any node", file=sys.stderr)
        return 1

    def prune_node(node: dict) -> tuple[list[str], list[str]]:
        messages, errors = [], []
        for item in planned_by_node.get(node["name"], ()):
            where = f"{node['name']}: {item['path']} ({item.get('kind', 'cache')})"
            result = remote_shell(nodes, node, cache_prune_script(cluster, item))
            removed = re.search(r"^removed\t(\d+)\t(\d+)\s*$", result.stdout, re.MULTILINE)
            if result.returncode == 0 and removed:
                files, size = int(removed.group(1)), int(removed.group(2))
                noun = "file" if files == 1 else "files"
                messages.append(f"{where}: removed {files:,} {noun}, {cache_size_text(size)}")
            elif result.returncode == 0 and "absent" in result.stdout.split():
                messages.append(f"{where}: absent, nothing to remove")
            else:
                detail = result.stderr.strip() or result.stdout.strip() or f"exit {result.returncode}"
                errors.append(f"{where}: not pruned: {detail}")
        return messages, errors

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(nodes["nodes"])) as pool:
        outcomes = list(pool.map(prune_node, nodes["nodes"]))
    failed = False
    for messages, errors in outcomes:
        for message in messages:
            print(message)
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
            failed = True
    return int(failed)


def command_render(args: argparse.Namespace) -> int:
    cluster, nodes, _ = configuration(args)
    node = node_by_name(nodes, args.node)
    print(shlex.join(rendered_docker_command(cluster, node, bool(cluster_recipe.site_api_key(ROOT)))))
    return 0
