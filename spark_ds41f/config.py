"""Configuration loading, merging, validation and command rendering for spark-ds41f."""

from __future__ import annotations

import argparse
import ast
import base64
import concurrent.futures
import fcntl
import functools
import hashlib
import json
import os
import posixpath
import random
import re
import shlex
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import uuid
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CLUSTER_CONFIG = "config/cluster.json"
sys.path.insert(0, str(ROOT / "scripts"))
import source_labels
import kernel_backend
import kernel_readiness
import topology
import recipe as cluster_recipe

def read_json(relative: str) -> dict:
    path = ROOT / relative
    if not path.is_file():
        raise SystemExit(f"configuration file does not exist: {relative}")
    try:
        with path.open(encoding="utf-8") as handle:
            return json.load(handle)
    except json.JSONDecodeError as error:
        raise SystemExit(f"invalid JSON in {relative}: {error}") from error


def cluster_config_path(args: argparse.Namespace | None = None) -> tuple[Path, str]:
    raw = getattr(args, "cluster_config", None) or DEFAULT_CLUSTER_CONFIG
    relative = Path(raw)
    if relative.is_absolute():
        raise SystemExit("--cluster-config must be relative to the repository root")
    resolved = (ROOT / relative).resolve()
    try:
        canonical = resolved.relative_to(ROOT.resolve()).as_posix()
    except ValueError as error:
        raise SystemExit("--cluster-config must remain inside the repository") from error
    if not resolved.is_file():
        raise SystemExit(f"cluster configuration does not exist: {canonical}")
    return resolved, canonical


# The site's nodes: names, ranks, management IPs and RoCE cabling. Each site
# keeps its own copy (git-ignored), started from config/nodes.example.json;
# cluster sync copies the head node's file to every node.
NODES_FILE = cluster_recipe.NODES_FILE
NODE_MAP_EXAMPLES = cluster_recipe.NODE_MAP_EXAMPLES


def missing_nodes_message(relative: str | None = None) -> str:
    if relative is None:
        return (
            "no site node map is configured: copy one of the site templates and edit it for your nodes "
            "(docs/setup.md, Site configuration):\n"
            "  4-node switched: cp config/examples/nodes-switched.json config/nodes-switched.local.json\n"
            "  4-node ring:     cp config/examples/nodes-ring4.json config/nodes-ring4.local.json\n"
            "  3-node triangle: cp config/nodes.example.json config/nodes.json"
        )
    example = NODE_MAP_EXAMPLES.get(relative)
    hint = (
        f"run `cp {example} {relative}` and edit it for your site "
        if example
        else "create the node map for your site "
    )
    return f"{relative} is missing: {hint}(docs/setup.md, Site configuration)"


def site_nodes() -> dict:
    if not (ROOT / NODES_FILE).is_file():
        raise SystemExit(missing_nodes_message(NODES_FILE))
    return read_json(NODES_FILE)


def configuration(
    args: argparse.Namespace | None = None,
) -> tuple[dict, dict, dict]:
    """The concrete cluster configuration, its node map and its upstream lock.

    A recipe (``config/cluster.json``) resolves to the shape the site is cabled
    as (``config/site.json``), or to ``--shape``.
    """
    cluster_path, canonical = cluster_config_path(args)
    try:
        cluster = json.loads(cluster_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise SystemExit(f"invalid JSON in {canonical}: {error}") from error
    shape_nodes = None
    is_recipe_config = cluster_recipe.is_recipe(cluster)
    is_overlay_config = cluster_recipe.is_overlay(cluster)
    overlay_sets_master = is_overlay_config and "master_addr" in cluster.get("set", {}).get("distributed", {})
    explicit_shape = getattr(args, "shape", None) or cluster_recipe.site_shape(ROOT)
    nodes_override = getattr(args, "nodes_config", None)
    auto_switched = False
    if is_overlay_config:
        cluster = read_cluster(canonical)
    elif is_recipe_config:
        shape = cluster_recipe.chosen_shape(cluster, ROOT, getattr(args, "shape", None))
        if not explicit_shape and not nodes_override and not (ROOT / "config/nodes-ring4.local.json").is_file():
            if (ROOT / "config/nodes-switched.local.json").is_file():
                if "tp4-switched" in cluster.get("shapes", {}):
                    shape = "tp4-switched"
                else:
                    nodes_override = "config/nodes-switched.local.json"
                    auto_switched = True
            elif (ROOT / NODES_FILE).is_file() and "tp3-triangle" in cluster.get("shapes", {}):
                shape = "tp3-triangle"
            else:
                raise SystemExit(missing_nodes_message())
        if shape is None:
            raise SystemExit(
                f"{canonical} serves {', '.join(sorted(cluster['shapes']))}; name this site's cabling with "
                f"`bin/spark site shape NAME --apply` ({cluster_recipe.SITE_FILE}) or pass --shape"
            )
        shape_nodes = int(cluster_recipe.shape_entry(cluster, shape)["nodes"])
        cluster = cluster_recipe.resolve(cluster, shape)
    nodes_relative = nodes_override or cluster.get("nodes_config", NODES_FILE)
    nodes_path = repository_config_path(nodes_relative)
    upstreams_relative = cluster.get("upstreams_config", "upstreams.lock.json")
    upstreams_path = repository_config_path(upstreams_relative)
    if nodes_path == ROOT / NODES_FILE:
        nodes = site_nodes()
    else:
        try:
            nodes = json.loads(nodes_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise SystemExit(missing_nodes_message(nodes_relative)) from None
        except json.JSONDecodeError as error:
            raise SystemExit(f"invalid JSON in {nodes_relative}: {error}") from error
    if not upstreams_path.is_file():
        raise SystemExit(f"upstreams lock does not exist: {upstreams_relative}")
    if shape_nodes is not None and not nodes_override and len(nodes["nodes"]) != shape_nodes:
        raise SystemExit(
            f"shape {cluster['shape']} needs {shape_nodes} nodes and its node map "
            f"{cluster.get('nodes_config', NODES_FILE)} has {len(nodes['nodes'])}"
        )
    if auto_switched:
        launch_enabled = cluster.get("deployment", {}).get("launch_enabled", True)
        branch = cluster.get("deployment", {}).get("branch")
        try:
            cluster = topology.candidate(cluster, nodes, "config/nodes-switched.local.json")
        except (ValueError, StopIteration) as error:
            raise SystemExit(f"invalid topology: {error}") from error
        cluster["deployment"]["launch_enabled"] = launch_enabled
        if branch is not None:
            cluster["deployment"]["branch"] = branch
    cluster = cluster_recipe.with_site_settings(cluster, cluster_recipe.site_settings(ROOT))
    if "host" in cluster:
        cluster["host"]["home"] = node_home(cluster["host"].get("home"), nodes.get("ssh_user"))
    if (is_recipe_config or (is_overlay_config and not overlay_sets_master)) and cluster.get("distributed", {}).get("master_addr") == "10.0.1.71":
        heads = [n for n in nodes.get("nodes", []) if n.get("head") and (n.get("control_ip") or n.get("management_ip"))]
        if len(heads) == 1:
            cluster["distributed"]["master_addr"] = heads[0].get("control_ip") or heads[0]["management_ip"]
    return cluster, nodes, json.loads(upstreams_path.read_text(encoding="utf-8"))


def read_cluster(relative: str, shape: str | None = None) -> dict:
    """A cluster configuration file as concrete settings: a recipe resolves to
    ``shape``, else to the site's; an arm overlay resolves its base first."""
    cluster = read_json(relative)
    if cluster_recipe.is_overlay(cluster):
        base = cluster["extends"]
        if cluster_recipe.is_recipe(read_json(base["config"])) and not base.get("shape"):
            raise SystemExit(f"{relative} extends the recipe {base['config']}: name its shape, an arm must not "
                             "follow the site's cabling")
        return cluster_recipe.overlay(cluster, read_cluster(base["config"], base.get("shape")))
    if not cluster_recipe.is_recipe(cluster):
        return cluster
    name = cluster_recipe.chosen_shape(cluster, ROOT, shape)
    if name is None:
        raise SystemExit(f"{relative} is a recipe: name a shape (this site names none in {cluster_recipe.SITE_FILE})")
    return cluster_recipe.resolve(cluster, name)


def repository_config_path(raw: str) -> Path:
    path = Path(raw)
    resolved = (ROOT / path).resolve()
    if path.is_absolute() or not resolved.is_relative_to(ROOT.resolve()):
        raise SystemExit("configuration paths must remain relative to the repository root")
    return resolved


def node_by_name(nodes: dict, name: str) -> dict:
    for node in nodes["nodes"]:
        if node["name"] == name:
            return node
    raise SystemExit(f"unknown node {name!r}")


def expected_environment(cluster: dict, node: dict) -> dict[str, str]:
    return topology.node_environment(cluster, node)


def expected_command(cluster: dict, node: dict) -> list[str]:
    command = list(cluster["serve_args"])
    command.extend(
        [
            "--node-rank",
            str(node["rank"]),
            "--master-addr",
            cluster["distributed"]["master_addr"],
            "--master-port",
            cluster["distributed"]["master_port"],
        ]
    )
    if not node["head"]:
        command.append("--headless")
    return command


def expected_binds(cluster: dict) -> list[str]:
    """The --volume values; docker inspect keeps them verbatim in HostConfig.Binds."""
    return [
        f"{host_path(cluster, source)}:{destination}:{mode}"
        for source, destination, mode in cluster["container"]["mounts"]
    ]


def mount_problems(node_name: str, wanted: list[str], actual: list[str] | None) -> list[str]:
    """Extra, missing or different bind mounts, matched by container path."""
    # Docker's Linux bind syntax is source:destination[:mode], with no colons in either path.
    wanted_by_path = {bind.split(":")[1]: bind for bind in wanted}
    actual_by_path = {bind.split(":")[1]: bind for bind in actual or []}
    problems = []
    for path, bind in actual_by_path.items():
        if path not in wanted_by_path:
            problems.append(f"{node_name}: extra mount {bind!r}")
        elif bind != wanted_by_path[path]:
            problems.append(f"{node_name}: mount {bind!r}, expected {wanted_by_path[path]!r}")
    for path, bind in wanted_by_path.items():
        if path not in actual_by_path:
            problems.append(f"{node_name}: missing mount {bind!r}")
    return problems


def environment_problems(
    node_name: str, wanted: dict[str, str], actual: list[str], image: list[str] | None
) -> list[str]:
    """Changed, missing or extra variables in Config.Env.

    docker run adds the --env values to the image's Config.Env, so an entry the
    profile does not set must be the image's own, with the image's value.
    """
    actual_env = dict(item.partition("=")[::2] for item in actual)
    image_env = dict(item.partition("=")[::2] for item in image or [])
    problems = [
        f"{node_name}: {key}={actual_env.get(key)!r}, expected {value!r}"
        for key, value in wanted.items()
        if actual_env.get(key) != value
    ]
    for key, value in actual_env.items():
        if key in wanted or image_env.get(key) == value:
            continue
        if key in image_env:
            problems.append(f"{node_name}: {key}={value!r}, expected the image's {image_env[key]!r}")
        else:
            problems.append(f"{node_name}: extra variable {key}={value!r}")
    return problems


def configured_cpuset(cluster: dict) -> str | None:
    """The CPUs a profile pins serving to (``--cpuset-cpus=`` in docker_run_args), if any."""
    for argument in cluster["container"]["docker_run_args"]:
        if argument.startswith("--cpuset-cpus="):
            return argument.split("=", 1)[1]
    return None


def cpu_list(text: str) -> set[int]:
    """'5-9,15-19' as a set of CPU numbers; empty text is the empty set."""
    cpus: set[int] = set()
    for part in filter(None, (piece.strip() for piece in text.split(","))):
        low, _, high = part.partition("-")
        cpus.update(range(int(low), int(high or low) + 1))
    return cpus


def fast_cpus(capacities: dict[int, int]) -> set[int]:
    """CPUs whose cpu_capacity is above the midpoint of the smallest and largest: GB10's
    ten Cortex-X925 (sparknet's "big" rule)."""
    if not capacities:
        return set()
    middle = (min(capacities.values()) + max(capacities.values())) / 2
    return {cpu for cpu, capacity in capacities.items() if capacity > middle}


def cpu_capacities(text: str) -> dict[int, int]:
    """``grep -H . /sys/devices/system/cpu/cpu*/cpu_capacity`` output as {cpu: capacity}."""
    out = {}
    for line in text.splitlines():
        match = re.search(r"cpu(\d+)/cpu_capacity:(\d+)$", line.strip())
        if match:
            out[int(match.group(1))] = int(match.group(2))
    return out


def cpuset_problems(
    node_name: str,
    configured: str | None,
    live: str,
    capacities: dict[int, int],
    extra_cpus: str | None = None,
) -> list[str]:
    """A pinned profile must run pinned on the node's fast cores (plus any
    explicitly configured NCCL proxy efficiency cores)."""
    if configured is None:
        return []
    problems = []
    if cpu_list(live) != cpu_list(configured):
        problems.append(f"{node_name}: container runs on CPUs {live or 'all'}, the profile pins {configured}")
    fast = fast_cpus(capacities)
    expected = fast | cpu_list(extra_cpus) if (fast and extra_cpus) else fast
    if expected and cpu_list(configured) != expected:
        label = "fast + proxy cores" if extra_cpus else "fast cores"
        problems.append(f"{node_name}: --cpuset-cpus={configured} is not this node's {label} "
                        f"({','.join(map(str, sorted(expected)))})")
    return problems


def rendered_docker_command(cluster: dict, node: dict) -> list[str]:
    container = cluster["container"]
    command = ["docker", "run", "-d", "--name", container["name"]]
    command.extend(container["docker_run_args"])
    for key, value in sorted(expected_environment(cluster, node).items()):
        command.extend(["--env", f"{key}={value}"])
    for bind in expected_binds(cluster):
        command.extend(["--volume", bind])
    command.append(container["image"])
    command.extend(expected_command(cluster, node))
    return command


def ssh_target(nodes: dict, node: dict) -> str:
    return f"{nodes['ssh_user']}@{node['name']}"


def transfer_target(nodes: dict, node: dict) -> str:
    """Where bulk copies to and from a node go: the node map's ``transfer_host`` (the
    node's name on a CX7 link to the head, such as ``dgxN-internal``, so large copies
    stay off the LAN switch) when it names one, else the node's ``name``."""
    host = node.get("transfer_host") or node["name"]
    return f"{nodes['ssh_user']}@{host}"


_TMP_BASE = Path(tempfile.gettempdir())
if len(str(_TMP_BASE)) > 24 and Path("/tmp").is_dir():
    _TMP_BASE = Path("/tmp")
SSH_CONTROL_DIR = _TMP_BASE / f"spark-ssh-{os.getuid()}"


def ssh_options() -> list[str]:
    """Batch-mode SSH options that reuse one connection per node.

    A fresh connection between the Sparks takes about 0.3 s and a
    multiplexed call about 6 ms; a cluster start makes dozens of calls.
    """
    SSH_CONTROL_DIR.mkdir(mode=0o700, exist_ok=True)
    return [
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=10",
        "-o", "ControlMaster=auto",
        "-o", f"ControlPath={SSH_CONTROL_DIR}/%C",
        "-o", "ControlPersist=120",
    ]


def run_ssh(nodes: dict, node: dict, *command: str, timeout: float | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            "ssh",
            *ssh_options(),
            ssh_target(nodes, node),
            shlex.join(command),
        ],
        timeout=timeout,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )


def remote_shell(nodes: dict, node: dict, script: str) -> subprocess.CompletedProcess[str]:
    return run_ssh(nodes, node, "bash", "-lc", script)


def write_remote_file(nodes: dict, node: dict, path: str, text: str) -> subprocess.CompletedProcess[str]:
    """Replace a file on a node atomically with the given text."""
    quoted = shlex.quote(path)
    script = f"cat > {quoted}.tmp && mv {quoted}.tmp {quoted}"
    return subprocess.run(
        ["ssh", *ssh_options(), ssh_target(nodes, node), shlex.join(["bash", "-c", script])],
        input=text,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )


HOME_VARIABLE = "$HOME"


def node_home(home: str | None, ssh_user: str | None) -> str:
    """``host.home`` as a path on the nodes. ``$HOME``, the recipe's value, is the home
    directory of the user the nodes run as: this shell's ``HOME`` when this is a node and
    that user (or the node map names none), else ``/home/<ssh_user>``, because a controller
    elsewhere cannot read the nodes' variable. A site whose nodes keep their home somewhere
    else writes the path itself."""
    home = home or HOME_VARIABLE
    if HOME_VARIABLE not in home:
        return home
    here = os.environ.get("HOME") or str(Path.home())
    on_node = sys.platform == "linux" and ssh_user in (None, "", os.environ.get("USER"))
    return home.replace(HOME_VARIABLE, here if on_node or not ssh_user else f"/home/{ssh_user}")


def host_home(cluster: dict) -> str:
    """The profile's ``host.home`` on the nodes; a profile read without its node map
    (``read_cluster``) takes the user from the map it names."""
    home = cluster["host"].get("home")
    if home and HOME_VARIABLE not in home:
        return home
    nodes_path = ROOT / cluster.get("nodes_config", NODES_FILE)
    try:
        ssh_user = json.loads(nodes_path.read_text(encoding="utf-8")).get("ssh_user")
    except (OSError, json.JSONDecodeError):
        ssh_user = None
    return node_home(home, ssh_user)


def repository_path(cluster: dict) -> str:
    path = cluster["deployment"]["path"]
    if "{checkout}" in path:
        raise SystemExit("deployment.path is the checkout itself: it may name {home}, not {checkout}")
    return path.format(home=host_home(cluster))


def host_path(cluster: dict, template: str) -> str:
    """A node path from the profile: ``{home}`` is ``host.home`` and ``{checkout}`` the
    deployment checkout (``deployment.path``), so what a site keeps in its checkout, such
    as the JIT cache, follows the checkout wherever the site clones it."""
    fields = {"home": host_home(cluster)}
    if "{checkout}" in template:
        fields["checkout"] = repository_path(cluster)
    return template.format(**fields)


# GLP steering: the recipe's ``glp`` block (scripts/recipe.py renders it), the steered model
# name and the GLP file vLLM reads at startup, which every node needs in its own hub cache.
GLP_FIELDS = {
    "repo": re.compile(r"[\w.-]+/[\w.-]+"),
    "revision": re.compile(r"[0-9a-f]{40}"),
    "file": re.compile(r"[\w.-]+\.gguf"),
    "sha256": re.compile(r"[0-9a-f]{64}"),
}


def served_model_names(cluster: dict) -> list[str]:
    arguments = cluster["serve_args"]
    if "--served-model-name" not in arguments:
        return []
    names = []
    for argument in arguments[arguments.index("--served-model-name") + 1:]:
        if argument.startswith("--"):
            break
        names.append(argument)
    return names


def glp_problems(cluster: dict) -> list[str]:
    """The profile's ``glp`` block: its fields well formed, and the steered name served
    after the stock one. Steering set by hand, without the block, is refused."""
    glp = cluster.get("glp")
    environment = cluster.get("environment", {})
    steer = (cluster_recipe.STEER_PATH, cluster_recipe.STEER_MODEL)
    if not glp:
        written = [key for key in steer if key in environment]
        return [f"{', '.join(written)} set without a glp block, which configures GLP steering"] if written else []
    problems = [f"glp.{key} is {glp.get(key)!r}, not a {key} (docs/setup.md, section 5)"
                for key, pattern in GLP_FIELDS.items() if not pattern.fullmatch(str(glp.get(key, "")))]
    name, names = glp.get("served_model_name"), served_model_names(cluster)
    if not name or names.count(name) != 1 or names.index(name) == 0:
        problems.append(
            f"glp.served_model_name {name!r} must be served once, after the stock name "
            f"(--served-model-name {' '.join(names)}): the first is the stock model every tool "
            "and probe uses")
    return problems


def lite_problems(cluster: dict) -> list[str]:
    """Validate the profile's ``lite`` block and its rendered ``serve_args``."""
    environment = cluster.get("environment", {})
    legacy_env = sorted(
        key for key in environment
        if isinstance(key, str) and key.startswith(cluster_recipe.LITE_FORBIDDEN_ENV_PREFIXES)
    )
    problems: list[str] = []
    if legacy_env:
        problems.append(
            f"typed feature config conflicts with legacy environment variables: {', '.join(legacy_env)}"
        )

    args = cluster.get("serve_args", [])
    raw_add = cluster_recipe._argument(args, "--additional-config")
    add_lite = None
    if raw_add:
        try:
            parsed_add = json.loads(raw_add)
        except ValueError:
            parsed_add = None
        if isinstance(parsed_add, dict) and "lite" in parsed_add:
            add_lite = parsed_add["lite"]

    if "lite" not in cluster:
        if add_lite is not None:
            problems.append(
                "--additional-config sets lite without a lite block in the cluster profile"
            )
        return problems

    try:
        cfg = cluster_recipe._validate_lite(cluster.get("lite"))
    except SystemExit as exc:
        problems.append(str(exc))
        return problems

    if cfg is None:
        if add_lite is not None:
            problems.append(
                "--additional-config sets lite while the profile's lite block is disabled"
            )
        return problems

    name = str(cfg["served_model_name"])
    names = served_model_names(cluster)
    if names.count(name) != 1 or names.index(name) == 0:
        problems.append(
            f"lite.served_model_name {name!r} must be served once, after the stock name "
            f"(--served-model-name {' '.join(names)}): the first is the stock model every tool "
            "and probe uses"
        )
    if add_lite != cfg:
        problems.append(
            "--additional-config lite payload does not match the profile's lite block"
        )
    return problems


# The profile image's own GLP reader (vllm/models/deepseek_v4_1/glp.py: "Check a GLP file
# against this runtime's reader without serving"), run against the file mounted where the
# engine reads it. The engine reads the file while it builds the model, so a vector its
# reader refuses stops the whole engine, the stock model name with it. The reader needs no
# GPU and no network; its --num-layers and --hidden-size defaults are DS4.1-Flash's (40
# layers of 5120, the checkpoint's text_config). The timeout runs in the container, so a
# stuck reader ends its own container.
GLP_READER = ["python3", "-m", "vllm.models.deepseek_v4_1.glp", cluster_recipe.GLP_TARGET]
GLP_READER_TIMEOUT = "120s"
# A GGUF file's metadata precedes its tensors; a GLP file's fits in its first 64 KiB.
GLP_HEADER_BYTES = 65536
_GGUF_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
                 10: "<Q", 11: "<q", 12: "<d"}
_GGUF_STRING, _GGUF_ARRAY = 8, 9


def glp_reader_command(cluster: dict, path: str) -> list[str]:
    """The ``docker run`` of the profile image's GLP reader on the host file ``path``: never
    pulled, without GPU or network."""
    cmd = ["docker", "run", "--rm", "--pull=never", "--network=none",
           "--entrypoint=/usr/bin/timeout"]
    alpha = (cluster.get("environment") or {}).get(cluster_recipe.STEER_ALPHA)
    if alpha is not None:
        cmd.extend(["--env", f"{cluster_recipe.STEER_ALPHA}={alpha}"])
    cmd.extend(["--volume", f"{path}:{cluster_recipe.GLP_TARGET}:ro",
                cluster["container"]["image"],
                "--signal=TERM", "--kill-after=10s", GLP_READER_TIMEOUT, *GLP_READER])
    return cmd


def gguf_metadata(data: bytes) -> dict[str, object]:
    """The metadata of a GGUF file's leading bytes (version 2 or 3), as far as they reach."""
    if data[:4] != b"GGUF":
        raise ValueError("not a GGUF file")
    offset = 16  # magic, version and tensor count

    def take(fmt: str):
        nonlocal offset
        (value,) = struct.unpack_from(fmt, data, offset)
        offset += struct.calcsize(fmt)
        return value

    def value(kind: int):
        nonlocal offset
        if kind == _GGUF_STRING:
            size = take("<Q")
            if offset + size > len(data):
                raise struct.error("truncated string")
            offset += size
            return data[offset - size:offset].decode("utf-8", "replace")
        if kind == _GGUF_ARRAY:
            item, count = take("<I"), take("<Q")
            return [value(item) for _ in range(count)]
        return take(_GGUF_SCALARS[kind])

    metadata: dict[str, object] = {}
    try:
        for _ in range(take("<Q")):
            key = value(_GGUF_STRING)
            metadata[key] = value(take("<I"))
    except (struct.error, KeyError):
        pass
    return metadata


def glp_file_fields(nodes: dict, node: dict, path: str) -> str:
    """The file's ``glp.spec_version`` and ``glp.hook_point`` (plus v2/v4 fields
    when present), as a refusal names them."""
    result = run_ssh(nodes, node, "sh", "-c",
                     f"head -c {GLP_HEADER_BYTES} {shlex.quote(path)} | base64 -w0")
    try:
        metadata = gguf_metadata(base64.b64decode(result.stdout.strip(), validate=True))
    except ValueError:
        return "its GGUF metadata is unreadable"
    fields = [
        f"{key} {metadata[key]!r}" if key in metadata else f"no {key}"
        for key in ("glp.spec_version", "glp.hook_point")
    ]
    for key in ("glp.rank", "glp.clamp", "glp.stream_convention"):
        if key in metadata:
            fields.append(f"{key} {metadata[key]!r}")
    return ", ".join(fields)


def glp_reader_problems(cluster: dict, nodes: dict, node: dict, path: str) -> list[str]:
    """The profile image's GLP reader on the node's file. An image the node lacks, or a
    Docker the node's user cannot reach, is left to the image checks that follow."""
    image = cluster["container"]["image"]
    result = run_ssh(nodes, node, *glp_reader_command(cluster, path))
    if result.returncode == 0:
        return []
    detail = result.stderr.strip() or result.stdout.strip()
    lines = detail.splitlines() or [f"exit status {result.returncode}"]
    # Docker's and SSH's own errors lead with their reason; the reader's traceback ends with it.
    first, last = lines[0], lines[-1]
    if (result.returncode == 125 and "no such image" in detail.lower()) or "docker.sock" in detail:
        return []
    if result.returncode == 255:
        return [f"{node['name']}: cannot check the GLP steering file with {image}'s reader: {first}"]
    if result.returncode in (125, 126, 127):
        return [f"{node['name']}: cannot run {image}'s GLP reader: {first}"]
    if result.returncode == 124:
        return [f"{node['name']}: {image}'s GLP reader did not finish within {GLP_READER_TIMEOUT}"]
    return [f"{node['name']}: {image} cannot read the GLP steering file {path} "
            f"({glp_file_fields(nodes, node, path)}): {last}; the engine reads the file while it "
            "builds the model, so it would not start, the stock model name included: pin a "
            "vector this image reads, or an image that reads this one"]


def node_glp_problems(cluster: dict, nodes: dict, node: dict) -> list[str]:
    """The ``glp`` file on one node: present at its pinned revision, with the block's sha256,
    and, on the head, one the profile image's own GLP reader accepts."""
    source = cluster_recipe.glp_file(cluster)
    if source is None:
        return []
    path = host_path(cluster, source)
    result = run_ssh(nodes, node, "sha256sum", path)
    if result.returncode == 255:
        return [f"{node['name']}: cannot check the GLP steering file: {result.stderr.strip()}"]
    fix = f"run {cluster_recipe.glp_download(cluster)} (docs/setup.md, section 5)"
    if result.returncode:
        return [f"{node['name']}: GLP steering file is missing or unreadable: {path}; {fix}"]
    digest = result.stdout.split()[0] if result.stdout.split() else ""
    if digest != cluster["glp"]["sha256"]:
        return [f"{node['name']}: GLP steering file {path} has sha256 {digest}, not glp.sha256 "
                f"{cluster['glp']['sha256']}; remove it and {fix}"]
    # Every rank holds the same image and file, so the head's reader speaks for all.
    return glp_reader_problems(cluster, nodes, node, path) if node.get("head") else []


# LoRA adapter serving: the recipe's optional ``lora`` block (and its ``ultra`` preset,
# which scripts/recipe.py normalizes into ``lora``), the adapter model alias and the host
# directory mounted at /lora, validated by the profile image's own LoRA reader
# (spark_ds41.model.lora) on the head node.
LORA_REPO_RE = cluster_recipe.LORA_REPO_RE
LORA_REVISION_RE = cluster_recipe.LORA_REVISION_RE
LORA_SHA256_RE = cluster_recipe.LORA_SHA256_RE
LORA_READER = ["python3", "-m", "spark_ds41.model.lora", cluster_recipe.LORA_TARGET]
LORA_READER_TIMEOUT = "120s"


def _validate_lora_entry_problems(
    cluster: dict,
    lora: object,
    *,
    label: str,
    names: list[str],
    glp_name: str | None,
    lite_name: str | None,
) -> list[str]:
    problems: list[str] = []
    if not isinstance(lora, dict):
        return [f"{label} must be an object"]
    unknown = sorted(set(lora) - cluster_recipe.LORA_ALLOWED_KEYS)
    if unknown:
        problems.append(f"{label} has unsupported keys: {', '.join(unknown)}")
    has_path = lora.get("path") is not None
    has_repo = lora.get("repo") is not None
    has_rev = lora.get("revision") is not None
    if has_path and (has_repo or has_rev):
        problems.append(f"{label} must set either path or repo+revision, not both")
    elif has_path:
        if not isinstance(lora["path"], str) or not lora["path"].strip():
            problems.append(f"{label}.path is {lora.get('path')!r}, must be a non-empty string")
    elif has_repo or has_rev:
        if not LORA_REPO_RE.fullmatch(str(lora.get("repo", ""))):
            problems.append(f"{label}.repo is {lora.get('repo')!r}, not an owner/name repository")
        if not LORA_REVISION_RE.fullmatch(str(lora.get("revision", ""))):
            problems.append(f"{label}.revision is {lora.get('revision')!r}, not a 40-hex commit SHA")
    else:
        problems.append(f"{label} must set either path or repo and revision")
    sha = lora.get("sha256")
    if sha is not None and (not isinstance(sha, str) or not LORA_SHA256_RE.fullmatch(sha)):
        problems.append(f"{label}.sha256 is {sha!r}, not a 64-hex SHA-256 digest")
    gen_defaults = lora.get("generation_defaults")
    if gen_defaults is not None:
        problems.extend(cluster_recipe.generation_defaults_problems(gen_defaults, label))
    name = lora.get("served_model_name")
    if (
        not isinstance(name, str)
        or not name.strip()
        or any(ch.isspace() for ch in name)
        or name.startswith("--")
    ):
        problems.append(
            f"{label}.served_model_name is {name!r}, must be a non-empty model identifier without whitespace or '--' prefix"
        )
    else:
        if glp_name and name == glp_name:
            problems.append(
                f"{label}.served_model_name {name!r} must be distinct from glp.served_model_name {glp_name!r}"
            )
        if lite_name and name == lite_name:
            problems.append(
                f"{label}.served_model_name {name!r} must be distinct from lite.served_model_name {lite_name!r}"
            )
        if names.count(name) != 1 or names.index(name) == 0:
            problems.append(
                f"{label}.served_model_name {name!r} must be served once, after the stock name "
                f"(--served-model-name {' '.join(names)}): the first is the stock model every tool "
                "and probe uses"
            )
        elif glp_name and glp_name in names and names.index(name) < names.index(glp_name):
            problems.append(
                f"{label}.served_model_name {name!r} must follow glp.served_model_name {glp_name!r} "
                f"(--served-model-name {' '.join(names)})"
            )
        elif lite_name and lite_name in names and names.index(name) < names.index(lite_name):
            problems.append(
                f"{label}.served_model_name {name!r} must follow lite.served_model_name {lite_name!r} "
                f"(--served-model-name {' '.join(names)})"
            )
    return problems


def _docker_run_arg_lora_mount_problems(docker_run_args: object) -> list[str]:
    """Refuse ``container.docker_run_args`` volume/mount flags that bind ``/lora`` or ``/lora/*``."""
    if not isinstance(docker_run_args, list):
        return []
    problems: list[str] = []
    i = 0
    while i < len(docker_run_args):
        arg = str(docker_run_args[i])
        vol_spec: str | None = None
        mount_spec: str | None = None
        if arg in ("-v", "--volume"):
            if i + 1 < len(docker_run_args):
                vol_spec = str(docker_run_args[i + 1])
                i += 1
        elif arg.startswith("--volume="):
            vol_spec = arg.split("=", 1)[1]
        elif arg.startswith("-v") and len(arg) > 2:
            vol_spec = arg[2:]
        elif arg == "--mount":
            if i + 1 < len(docker_run_args):
                mount_spec = str(docker_run_args[i + 1])
                i += 1
        elif arg.startswith("--mount="):
            mount_spec = arg.split("=", 1)[1]

        if vol_spec is not None:
            parts = vol_spec.split(":")
            dst = parts[1] if len(parts) >= 2 else ""
            if cluster_recipe._is_lora_mount_target(dst):
                problems.append(
                    f"container.docker_run_args cannot bind managed LoRA path {dst!r} ({vol_spec!r})"
                )
        if mount_spec is not None:
            for item in mount_spec.split(","):
                k, sep, v = item.partition("=")
                if sep and k.strip() in ("dst", "destination", "target"):
                    dst = v.strip()
                    if cluster_recipe._is_lora_mount_target(dst):
                        problems.append(
                            f"container.docker_run_args cannot mount managed LoRA path {dst!r} ({mount_spec!r})"
                        )
        i += 1
    return problems


def _lora_mount_problems(
    mounts: object,
    expected_mounts: list[tuple[str, str, str]],
    docker_run_args: object = None,
) -> list[str]:
    """Verify container ``/lora`` mount entries match ``expected_mounts`` exactly
    (canonical 3-element source/target/ro structure, no missing/swapped/extra mounts,
    and no docker_run_args overrides)."""
    problems: list[str] = _docker_run_arg_lora_mount_problems(docker_run_args)
    if not isinstance(mounts, list):
        problems.append("container.mounts must be a list")
        return problems
    actual: list[tuple[str, str, str]] = []
    for mount in mounts:
        if (
            isinstance(mount, (list, tuple))
            and len(mount) >= 2
            and cluster_recipe._is_lora_mount_target(mount[1])
        ):
            raw_target = str(mount[1])
            norm_target = posixpath.normpath(raw_target)
            if len(mount) != 3:
                problems.append(
                    f"LoRA mount {raw_target!r} must have exactly 3 elements [source, target, 'ro'], got {len(mount)}"
                )
                continue
            if raw_target != norm_target:
                problems.append(
                    f"LoRA mount target {raw_target!r} must use canonical path {norm_target!r}"
                )
            mode = str(mount[2])
            if mode != "ro":
                problems.append(
                    f"LoRA mount {norm_target!r} must be read-only ('ro'), got {mode!r}"
                )
            actual.append((str(mount[0]), norm_target, mode))
    expected_by_target = {target: (src, mode) for src, target, mode in expected_mounts}
    seen_targets: set[str] = set()
    for src, target, mode in actual:
        if target in seen_targets:
            problems.append(f"duplicate LoRA mount target {target!r}")
            continue
        seen_targets.add(target)
        if target not in expected_by_target:
            problems.append(f"unexpected LoRA mount target {target!r} (source {src!r})")
            continue
        exp_src, _ = expected_by_target[target]
        if src != exp_src:
            problems.append(
                f"LoRA mount {target!r} has source {src!r}, expected {exp_src!r}"
            )
    for src, target, _ in expected_mounts:
        if target not in seen_targets:
            problems.append(f"missing LoRA mount {target!r} (expected source {src!r})")
    return problems


def lora_problems(cluster: dict) -> list[str]:
    """The profile's ``lora`` or ``loras`` block: its fields well formed, and the
    adapter name(s) served once, after the stock name (and after ``glp`` / ``lite``
    if present). LoRA variables or mounts set by hand, without the block, are refused."""
    problems: list[str] = []
    if "ultra" in cluster:
        problems.append("ultra is a recipe/overlay preset and must resolve into a lora block")
    has_lora = "lora" in cluster and cluster.get("lora") is not None
    has_loras = "loras" in cluster and cluster.get("loras") is not None
    lora = cluster.get("lora")
    loras = cluster.get("loras")
    environment = cluster.get("environment", {})
    container = cluster.get("container", {})
    mounts = container.get("mounts", [])
    docker_run_args = container.get("docker_run_args", [])
    lora_env = (
        cluster_recipe.LORA_DIR,
        cluster_recipe.LORA_MODEL,
        cluster_recipe.LORA_GEN_DEFAULTS,
        cluster_recipe.LORAS_ENV,
    )
    if has_lora and has_loras:
        problems.append("profile cannot set both lora and loras")
        return problems
    if not has_lora and not has_loras:
        written = [key for key in lora_env if key in environment]
        if written:
            problems.append(
                f"{', '.join(written)} set without a lora block, which configures LoRA serving"
            )
        if any(
            isinstance(mount, (list, tuple)) and len(mount) >= 2 and cluster_recipe._is_lora_mount_target(mount[1])
            for mount in mounts
        ):
            problems.append(
                f"{cluster_recipe.LORA_TARGET} mount set without a lora block, which configures LoRA serving"
            )
        problems.extend(_docker_run_arg_lora_mount_problems(docker_run_args))
        return problems
    names = served_model_names(cluster)
    glp = cluster.get("glp")
    glp_name = glp.get("served_model_name") if isinstance(glp, dict) else None
    lite_name = cluster_recipe._lite_served_name(cluster.get("lite"))
    if has_loras:
        if not isinstance(loras, list) or not loras:
            problems.append("loras must be a non-empty list of LoRA objects")
            return problems
        seen_names: set[str] = set()
        expected_env_entries: list[dict] = []
        expected_mounts: list[tuple[str, str, str]] = []
        for idx, entry in enumerate(loras):
            entry_probs = _validate_lora_entry_problems(
                cluster,
                entry,
                label=f"loras[{idx}]",
                names=names,
                glp_name=glp_name,
                lite_name=lite_name,
            )
            problems.extend(entry_probs)
            if isinstance(entry, dict):
                name = entry.get("served_model_name")
                if isinstance(name, str) and name:
                    if name in seen_names:
                        problems.append(f"loras repeats served_model_name {name!r}")
                    seen_names.add(name)
                target = f"{cluster_recipe.LORA_TARGET}/{idx}"
                mount_info = cluster_recipe._lora_entry_mount(entry, target=target)
                container_dir = mount_info[1] if mount_info is not None else target
                if mount_info is not None:
                    expected_mounts.append((mount_info[0], target, "ro"))
                env_item: dict = {"model": name, "dir": container_dir}
                gen_defaults = entry.get("generation_defaults")
                if isinstance(gen_defaults, dict) and gen_defaults:
                    env_item["generation_defaults"] = gen_defaults
                expected_env_entries.append(env_item)
        if not problems:
            expected_raw = json.dumps(expected_env_entries, separators=(",", ":"))
            if environment.get(cluster_recipe.LORAS_ENV) != expected_raw:
                problems.append(
                    f"{cluster_recipe.LORAS_ENV} is {environment.get(cluster_recipe.LORAS_ENV)!r}, "
                    f"expected {expected_raw!r}"
                )
            problems.extend(
                _lora_mount_problems(mounts, expected_mounts, docker_run_args=docker_run_args)
            )
        for legacy_key in (
            cluster_recipe.LORA_DIR,
            cluster_recipe.LORA_MODEL,
            cluster_recipe.LORA_GEN_DEFAULTS,
        ):
            if legacy_key in environment:
                problems.append(f"{legacy_key} cannot be set alongside {cluster_recipe.LORAS_ENV}")
        return problems
    if not isinstance(lora, dict):
        problems.append("lora must be an object")
        return problems
    problems.extend(
        _validate_lora_entry_problems(
            cluster, lora, label="lora", names=names, glp_name=glp_name, lite_name=lite_name
        )
    )
    if cluster_recipe.LORAS_ENV in environment:
        problems.append(
            f"{cluster_recipe.LORAS_ENV} cannot be set on a single-lora profile"
        )
    name = lora.get("served_model_name")
    mount_info = cluster_recipe.lora_mount(cluster)
    expected_lora_dir = mount_info[1] if mount_info is not None else cluster_recipe.LORA_TARGET
    if environment.get(cluster_recipe.LORA_DIR) != expected_lora_dir:
        problems.append(
            f"{cluster_recipe.LORA_DIR} is {environment.get(cluster_recipe.LORA_DIR)!r}, "
            f"expected {expected_lora_dir!r}"
        )
    if isinstance(name, str) and name.strip() and environment.get(cluster_recipe.LORA_MODEL) != name:
        problems.append(
            f"{cluster_recipe.LORA_MODEL} is {environment.get(cluster_recipe.LORA_MODEL)!r}, "
            f"expected {name!r}"
        )
    gen_defaults = lora.get("generation_defaults")
    if isinstance(gen_defaults, dict) and gen_defaults:
        expected_gen = json.dumps(gen_defaults, separators=(",", ":"))
        if environment.get(cluster_recipe.LORA_GEN_DEFAULTS) != expected_gen:
            problems.append(
                f"{cluster_recipe.LORA_GEN_DEFAULTS} is {environment.get(cluster_recipe.LORA_GEN_DEFAULTS)!r}, "
                f"expected {expected_gen!r}"
            )
    elif cluster_recipe.LORA_GEN_DEFAULTS in environment:
        problems.append(
            f"{cluster_recipe.LORA_GEN_DEFAULTS} set without lora.generation_defaults"
        )
    if not problems and mount_info is not None:
        problems.extend(
            _lora_mount_problems(
                mounts,
                [(mount_info[0], cluster_recipe.LORA_TARGET, "ro")],
                docker_run_args=docker_run_args,
            )
        )
    return problems


def lora_reader_command(
    cluster: dict,
    path: str,
    *,
    mount_info: tuple[str, str] | None = None,
    mount_target: str = cluster_recipe.LORA_TARGET,
) -> list[str]:
    """The ``docker run`` of the profile image's LoRA validator on the host directory
    ``path``: never pulled, without GPU or network."""
    if mount_info is None:
        mount_info = cluster_recipe.lora_mount(cluster)
    if mount_info is not None:
        mount_src, container_dir = host_path(cluster, mount_info[0]), mount_info[1]
    else:
        mount_src, container_dir = path, mount_target
    return [
        "docker", "run", "--rm", "--pull=never", "--network=none",
        "--entrypoint=/usr/bin/timeout",
        "--volume", f"{mount_src}:{mount_target}:ro",
        cluster["container"]["image"],
        "--signal=TERM", "--kill-after=10s", LORA_READER_TIMEOUT,
        "python3", "-m", "spark_ds41.model.lora", container_dir,
    ]


def lora_reader_problems(
    cluster: dict,
    nodes: dict,
    node: dict,
    path: str,
    *,
    mount_info: tuple[str, str] | None = None,
    mount_target: str = cluster_recipe.LORA_TARGET,
) -> list[str]:
    """The profile image's LoRA validator on the node's adapter directory. An image the node
    lacks, or a Docker the node's user cannot reach, is left to the image checks that follow."""
    image = cluster["container"]["image"]
    result = run_ssh(
        nodes,
        node,
        *lora_reader_command(
            cluster, path, mount_info=mount_info, mount_target=mount_target
        ),
    )
    if result.returncode == 0:
        return []
    detail = result.stderr.strip() or result.stdout.strip()
    lines = detail.splitlines() or [f"exit status {result.returncode}"]
    first, last = lines[0], lines[-1]
    if (result.returncode == 125 and "no such image" in detail.lower()) or "docker.sock" in detail:
        return []
    if result.returncode == 255:
        return [f"{node['name']}: cannot check the LoRA adapter directory with {image}'s validator: {first}"]
    if result.returncode in (125, 126, 127):
        return [f"{node['name']}: cannot run {image}'s LoRA validator: {first}"]
    if result.returncode == 124:
        return [f"{node['name']}: {image}'s LoRA validator did not finish within {LORA_READER_TIMEOUT}"]
    return [
        f"{node['name']}: {image} cannot validate the LoRA adapter directory {path}: {last}; "
        "the engine loads the adapter at startup, so it would not start"
    ]


def _node_single_lora_problems(
    cluster: dict,
    nodes: dict,
    node: dict,
    entry: dict,
    *,
    mount_src: str,
    mount_target: str,
    container_dir: str,
) -> list[str]:
    source = cluster_recipe._lora_entry_dir(entry)
    if source is None:
        return []
    path = host_path(cluster, source)
    result = run_ssh(nodes, node, "test", "-d", path)
    if result.returncode == 255:
        return [f"{node['name']}: cannot check the LoRA adapter directory: {result.stderr.strip()}"]
    download = cluster_recipe._lora_entry_download(entry)
    fix = f"run {download}" if download else f"place the adapter directory at {path}"
    if result.returncode:
        return [f"{node['name']}: LoRA adapter directory is missing or not a directory: {path}; {fix}"]
    expected_sha = entry.get("sha256")
    if expected_sha:
        weights_path = f"{path}/{cluster_recipe.LORA_WEIGHTS_FILE}"
        sha_result = run_ssh(nodes, node, "sha256sum", weights_path)
        if sha_result.returncode == 255:
            return [f"{node['name']}: cannot check the LoRA adapter file: {sha_result.stderr.strip()}"]
        if sha_result.returncode:
            return [f"{node['name']}: LoRA adapter file is missing or unreadable: {weights_path}; {fix}"]
        digest = sha_result.stdout.split()[0] if sha_result.stdout.split() else ""
        if digest != expected_sha:
            repair = f"remove {path} and {fix}" if download else f"replace {weights_path}"
            return [
                f"{node['name']}: LoRA adapter file {weights_path} has sha256 {digest}, "
                f"not lora.sha256 {expected_sha}; {repair}"
            ]
    return (
        lora_reader_problems(
            cluster,
            nodes,
            node,
            path,
            mount_info=(mount_src, container_dir),
            mount_target=mount_target,
        )
        if node.get("head")
        else []
    )


def node_lora_problems(cluster: dict, nodes: dict, node: dict) -> list[str]:
    """Each configured LoRA adapter directory on one node: present as a directory,
    matching ``sha256`` when pinned, and, on the head, accepted by the profile image's
    own LoRA validator."""
    entries = cluster_recipe.lora_mounts(cluster)
    if not entries:
        return []
    problems: list[str] = []
    for entry, mount_src, mount_target, container_dir in entries:
        problems.extend(
            _node_single_lora_problems(
                cluster,
                nodes,
                node,
                entry,
                mount_src=mount_src,
                mount_target=mount_target,
                container_dir=container_dir,
            )
        )
    return problems


_NODE_MODEL_CHECK = """
import json, os, sys
root = sys.argv[1]
if not os.path.isdir(root):
    print(json.dumps({"missing": root})); raise SystemExit(0)
names = sorted(os.listdir(root))
full = lambda n: os.path.join(root, n)
dangling = [n for n in names if os.path.islink(full(n)) and not os.path.exists(full(n))]
shards = [n for n in names if n.endswith(".safetensors") and os.path.isfile(full(n)) and os.path.getsize(full(n)) > 0]
listed = []
if os.path.isfile(full("model.safetensors.index.json")):
    with open(full("model.safetensors.index.json"), encoding="utf-8") as handle:
        listed = sorted(set(json.load(handle).get("weight_map", {}).values()))
print(json.dumps({"config": os.path.isfile(full("config.json")), "shards": len(shards),
                  "dangling": dangling, "absent": [n for n in listed if n not in shards]}))
"""


def _some(names: list[str]) -> str:
    return ", ".join(names[:3]) + (f" and {len(names) - 3} more" if len(names) > 3 else "")


def node_model_problems(cluster: dict, nodes: dict, node: dict) -> list[str]:
    """The selected model's snapshot on one node: present, with its config and every weight
    shard. It reads names and sizes only and hashes nothing, so it costs a directory
    listing; a download cut short or an older revision shows here, not at the start."""
    if "models" not in cluster:
        return []
    path = host_path(cluster, cluster_recipe.model_snapshot(cluster))
    result = run_ssh(nodes, node, "python3", "-c", _NODE_MODEL_CHECK, path)
    if result.returncode == 255:
        return [f"{node['name']}: cannot check the model snapshot: {result.stderr.strip()}"]
    download = cluster_recipe.model_download(cluster)
    fix = (f"run `{download}` on the node" if download else f"copy the snapshot to {path}") + " (docs/setup.md, Model)"
    try:
        report = json.loads(result.stdout.strip())
    except ValueError:
        return [f"{node['name']}: cannot inspect the model snapshot at {path}: "
                f"{result.stderr.strip() or result.stdout.strip()}"]
    if "missing" in report:
        return [f"{node['name']}: the model snapshot is missing: {path}; {fix}"]
    problems = []
    if not report.get("config"):
        problems.append(f"{node['name']}: the model snapshot {path} has no config.json; {fix}")
    if report.get("dangling"):
        problems.append(f"{node['name']}: the model snapshot {path} links to files the cache does not hold "
                        f"({_some(report['dangling'])}); {fix}")
    if report.get("absent"):
        problems.append(f"{node['name']}: the model snapshot {path} lacks weight shards its index lists "
                        f"({_some(report['absent'])}); {fix}")
    elif not report.get("shards"):
        problems.append(f"{node['name']}: the model snapshot {path} holds no weight files; {fix}")
    return problems


def repository_revision(revision: str = "HEAD") -> str:
    result = subprocess.run(
        ["git", "rev-parse", "--verify", f"{revision}^{{commit}}"],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if result.returncode:
        raise SystemExit(result.stderr.strip() or f"cannot resolve {revision!r}")
    return result.stdout.strip()


def repository_dirty() -> str:
    result = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if result.returncode:
        raise SystemExit(result.stderr.strip() or "cannot inspect repository status")
    return result.stdout.strip()


_TRACKED_SECRET_CACHE: dict[Path, list[str]] = sys.__dict__.setdefault("_spark_tracked_secret_cache", {})


def tracked_secret_problems() -> list[str]:
    cacheable = getattr(subprocess.run, "__module__", None) == "subprocess"
    if cacheable and ROOT in _TRACKED_SECRET_CACHE:
        return list(_TRACKED_SECRET_CACHE[ROOT])
    result = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if result.returncode:
        return ["cannot enumerate tracked files for secret checks"]
    paths = [Path(item.decode()) for item in result.stdout.split(b"\0") if item]
    forbidden_names = {".env", "id_rsa", "id_ed25519", "credentials.json"}
    forbidden_suffixes = (".pem", ".key", ".local.env", ".local.json")
    signatures = (
        b"-----BEGIN " + b"PRIVATE KEY-----",
        b"-----BEGIN OPENSSH " + b"PRIVATE KEY-----",
    )
    token_hints = (b"github_pat_", b"ghp_", b"hf_", b"tskey-")
    token_patterns = (
        re.compile(rb"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
        re.compile(rb"\bghp_[A-Za-z0-9]{20,}\b"),
        re.compile(rb"\bhf_[A-Za-z0-9]{20,}\b"),
        re.compile(rb"\btskey-[A-Za-z0-9-]{20,}\b"),
    )
    problems: list[str] = []
    for relative in paths:
        if relative.name in forbidden_names or relative.name.endswith(forbidden_suffixes):
            problems.append(f"tracked secret-like path: {relative}")
            continue
        candidate = ROOT / relative
        if not candidate.is_file() or candidate.stat().st_size > 2 * 1024 * 1024:
            continue
        contents = candidate.read_bytes()
        if any(signature in contents for signature in signatures) or (
            any(hint in contents for hint in token_hints)
            and any(pattern.search(contents) for pattern in token_patterns)
        ):
            problems.append(f"tracked file contains a secret-like signature: {relative}")
    if cacheable:
        _TRACKED_SECRET_CACHE[ROOT] = problems
    return list(problems)
