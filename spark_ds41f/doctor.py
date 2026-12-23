"""Doctor, preflight, cooling, fan control, RoCE/GID and runtime checks for spark-ds41f."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import shlex
import socket
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CLUSTER_CONFIG = "config/cluster.json"
sys.path.insert(0, str(ROOT / "scripts"))
import source_labels
import kernel_backend
import kernel_readiness
import topology
import recipe as cluster_recipe

from .config import *  # noqa: F401,F403

class Warn(str):
    """A doctor finding that does not fail doctor or block a benchmark.

    Errors are what breaks serving, safety or a required capability now: the
    display carve-out and the kept text console (modeset, fbdev, DRM master,
    console mode), RoCE GIDs, the GPU clock and any difference from
    the promoted configuration. Warnings are latent (effective at the next
    boot), cost a little, could not be read, or only matter for bench
    (fan-floor control).
    """


def without_missing_glp(cluster: dict, nodes: dict) -> tuple[dict, list[str]]:
    """The profile as it can be served here, and a warning when that is without GLP.

    The ``glp`` block serves a steered variant beside the stock model, from a small file of a
    gated repository that every node needs. A site that has not installed it still serves:
    when any node lacks the file, every rank starts without the block (ranks must not
    differ), so only the stock name is served. A file that is present but differs from the
    pinned one stays an error (node_glp_problems).
    """
    path, missing = glp_missing(cluster, nodes)
    if not missing:
        return cluster, []
    return cluster_recipe.without_glp(cluster), [glp_not_installed(cluster, path, missing)]


def glp_not_installed(cluster: dict, path: str, missing: list[str]) -> str:
    """The one finding for a site that serves without the steering file."""
    steered = cluster["glp"]["served_model_name"]
    stock = ", ".join(name for name in served_model_names(cluster) if name != steered)
    return Warn(
        f"GLP steering file is not installed on {', '.join(missing)} ({path}): the cluster serves "
        f"{stock} only, and a request for {steered} is refused as an unknown model. To serve it "
        f"too, on each of those nodes run {cluster_recipe.glp_download(cluster)} "
        "(docs/setup.md, section 5), then start again"
    )


def glp_missing(cluster: dict, nodes: dict) -> tuple[str, list[str]]:
    """The ``glp`` file's path on a node and the nodes that lack it; none without the block.
    A node that cannot be reached is left to the checks that report it."""
    source = cluster_recipe.glp_file(cluster)
    if source is None or not nodes.get("nodes"):
        return "", []
    path = host_path(cluster, source)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(nodes["nodes"])) as pool:
        results = list(pool.map(lambda node: run_ssh(nodes, node, "test", "-e", path), nodes["nodes"]))
    return path, [node["name"] for node, result in zip(nodes["nodes"], results) if result.returncode == 1]


def engine_steered(cluster: dict, nodes: dict) -> bool:
    """Whether the running engine was started with the profile's ``glp`` block: every
    running serving container carries the steering variable. Ranks that differ are not
    such an engine, and the comparison with the profile reports them."""
    def steered(node: dict) -> bool | None:
        result = run_ssh(nodes, node, "docker", "inspect", "--format",
                         "{{.State.Running}} {{json .Config.Env}}", cluster["container"]["name"])
        running, _, environment = result.stdout.strip().partition(" ")
        if result.returncode or running != "true":
            return None
        try:
            variables = json.loads(environment) or []
        except ValueError:
            return None
        return any(str(variable).startswith(cluster_recipe.STEER_PATH + "=") for variable in variables)

    found = [answer for answer in map(steered, nodes["nodes"]) if answer is not None]
    return bool(found) and all(found)


def steered_without_file(cluster: dict, path: str, missing: list[str]) -> str:
    """The one finding for a steering file that went missing under an engine that loaded it."""
    steered = cluster["glp"]["served_model_name"]
    stock = ", ".join(name for name in served_model_names(cluster) if name != steered)
    return Warn(
        f"GLP steering file is no longer on {', '.join(missing)} ({path}), and the running engine "
        f"was started with it: the vector is loaded and {steered} is still served beside {stock}, "
        f"so nothing is wrong with the engine. The next start would serve {stock} only. To keep "
        f"{steered}, on each of those nodes run {cluster_recipe.glp_download(cluster)} "
        "(docs/setup.md, section 5) before that start"
    )


def uniform_kernel_line(kernels: dict[str, tuple[str, int | None]], profile: dict | None) -> str:
    """One line for ``doctor --live``: the kernel every node runs, or which nodes run which."""
    groups: dict[tuple[str, int | None], list[str]] = {}
    for name, running in kernels.items():
        groups.setdefault(running, []).append(name)

    def text(running: tuple[str, int | None]) -> str:
        release, page = running
        return release + (f", {page}-byte pages" if page else "")

    if len(groups) != 1:
        return "kernel: " + "; ".join(f"{text(running)} on {', '.join(names)}" for running, names in groups.items())
    (running, names), = groups.items()
    release, page = running
    wanted = (profile or {}).get("release")
    note = ""
    if wanted:
        qualified = release == wanted and page in (None, profile.get("page_size"))
        note = " (the qualified kernel)" if qualified else f" (not qualified here; the profile's is {wanted})"
    return f"kernel: {text(running)} on all {len(names)} nodes{note}"


def glp_line(profile: dict, missing: list[str], verified: list[str], total: int) -> str | None:
    """One line for ``doctor --live`` on the profile's steering file where it is in place.
    None without a ``glp`` block, and where a node lacks the file: the warning for that
    names the nodes and the fix, and a line beside it would say the same again."""
    if not profile.get("glp") or missing or not verified:
        return None
    name = profile["glp"]["file"]
    where = f"all {total} nodes" if len(verified) == total else ", ".join(verified)
    return f"GLP: {name} with the pinned sha256 on {where}"


def loras_missing(cluster: dict, nodes: dict) -> list[tuple[dict, str, list[str]]]:
    """Missing ``(entry, host_path, missing_nodes)`` tuples across configured LoRA adapters."""
    entries = cluster_recipe.lora_entries(cluster)
    if not entries or not nodes.get("nodes"):
        return []
    missing_entries: list[tuple[dict, str, list[str]]] = []
    for entry in entries:
        source = cluster_recipe._lora_entry_dir(entry)
        if source is None:
            continue
        path = host_path(cluster, source)
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(nodes["nodes"])) as pool:
            results = list(pool.map(lambda node: run_ssh(nodes, node, "test", "-d", path), nodes["nodes"]))
        absent = [node["name"] for node, result in zip(nodes["nodes"], results) if result.returncode == 1]
        if absent:
            missing_entries.append((entry, path, absent))
    return missing_entries


def without_missing_lora(cluster: dict, nodes: dict) -> tuple[dict, list[str]]:
    """The profile as it can be served here, and warning(s) for missing LoRA adapter(s).

    Each configured adapter is checked across all nodes; when any node lacks an adapter
    directory, every rank starts without that adapter (ranks must not differ). An
    installed directory whose ``adapter_model.safetensors`` fails ``sha256`` stays a hard
    error (``node_lora_problems``).
    """
    if isinstance(cluster.get("loras"), list):
        missing_entries = loras_missing(cluster, nodes)
        if not missing_entries:
            return cluster, []
        drop_names = {entry["served_model_name"] for entry, _, _ in missing_entries}
        served = cluster_recipe.without_lora(cluster, drop_names=drop_names)
        surviving = served_model_names(served)
        warnings = [
            lora_not_installed(cluster, path, absent, entry=entry, remaining_names=surviving)
            for entry, path, absent in missing_entries
        ]
        return served, warnings
    path, missing = lora_missing(cluster, nodes)
    if not missing:
        return cluster, []
    return cluster_recipe.without_lora(cluster), [lora_not_installed(cluster, path, missing)]


def lora_not_installed(
    cluster: dict,
    path: str,
    missing: list[str],
    *,
    entry: dict | None = None,
    remaining_names: list[str] | None = None,
) -> str:
    """The one finding for a site that serves without a LoRA adapter directory."""
    lora = entry if entry is not None else cluster["lora"]
    adapter = lora["served_model_name"]
    surviving = (
        remaining_names
        if remaining_names is not None
        else [name for name in served_model_names(cluster) if name != adapter]
    )
    remaining = ", ".join(surviving)
    download = cluster_recipe._lora_entry_download(lora)
    install = (
        f"run `bin/spark doctor --download` (or on each of those nodes run {download})"
        if download
        else f"place the adapter directory at {path} on each of those nodes"
    )
    return Warn(
        f"LoRA adapter directory is not installed on {', '.join(missing)} ({path}): the cluster serves "
        f"{remaining} only, and a request for {adapter} is refused as an unknown model. To serve it "
        f"too, {install}, then start again"
    )


def lora_missing(cluster: dict, nodes: dict) -> tuple[str, list[str]]:
    """The ``lora`` directory's path on a node and the nodes that lack it; none without
    the block. A node that cannot be reached is left to the checks that report it."""
    source = cluster_recipe.lora_dir(cluster)
    if source is None or not nodes.get("nodes"):
        return "", []
    path = host_path(cluster, source)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(nodes["nodes"])) as pool:
        results = list(pool.map(lambda node: run_ssh(nodes, node, "test", "-d", path), nodes["nodes"]))
    return path, [node["name"] for node, result in zip(nodes["nodes"], results) if result.returncode == 1]


def _parse_loaded_lora_names(variables: list, cluster: dict) -> set[str] | None:
    """Parse loaded LoRA adapter names from a container's ``Config.Env`` list.

    Mirrors the runtime parser in ``spark_ds41.direct_io.lora_endpoint`` and
    returns ``None`` if the LoRA environment is malformed or contradictory.
    """
    env_map: dict[str, str] = {}
    for var in variables:
        k, sep, v = str(var).partition("=")
        if sep:
            env_map[k] = v
    legacy_keys = (
        cluster_recipe.LORA_DIR,
        cluster_recipe.LORA_MODEL,
        cluster_recipe.LORA_GEN_DEFAULTS,
    )
    has_legacy = any(env_map.get(k, "").strip() for k in legacy_keys)
    raw_loras = env_map.get(cluster_recipe.LORAS_ENV, "").strip()
    if raw_loras:
        if has_legacy:
            return None
        try:
            parsed = json.loads(raw_loras)
        except ValueError:
            return None
        if not isinstance(parsed, list) or not parsed:
            return None
        allowed_keys = frozenset({"model", "dir", "generation_defaults"})
        names: set[str] = set()
        for idx, item in enumerate(parsed):
            if not isinstance(item, dict) or not (set(item) <= allowed_keys):
                return None
            model = item.get("model")
            directory = item.get("dir")
            if not isinstance(model, str) or not model.strip():
                return None
            if not isinstance(directory, str) or not directory.strip():
                return None
            model = model.strip()
            if model in names:
                return None
            raw_defaults = item.get("generation_defaults")
            if raw_defaults is not None and cluster_recipe.generation_defaults_problems(
                raw_defaults, f"{cluster_recipe.LORAS_ENV}[{idx}]['generation_defaults']"
            ):
                return None
            names.add(model)
        return names
    raw_model = env_map.get(cluster_recipe.LORA_MODEL, "").strip()
    raw_dir = env_map.get(cluster_recipe.LORA_DIR, "").strip()
    raw_gen = env_map.get(cluster_recipe.LORA_GEN_DEFAULTS, "").strip()
    if isinstance(cluster.get("loras"), list):
        if has_legacy:
            configured = {
                entry["served_model_name"]
                for entry in cluster["loras"]
                if isinstance(entry, dict) and isinstance(entry.get("served_model_name"), str)
            }
            if raw_model and raw_model not in configured:
                return {raw_model}
            return None
        return set()
    if not raw_model and not raw_dir:
        return set()
    if not raw_model or not raw_dir:
        return None
    if raw_gen:
        try:
            parsed_gen = json.loads(raw_gen)
        except ValueError:
            return None
        if cluster_recipe.generation_defaults_problems(
            parsed_gen, cluster_recipe.LORA_GEN_DEFAULTS
        ):
            return None
    return {raw_model}


def _inspect_engine_loras(
    cluster: dict, nodes: dict
) -> tuple[dict[str, set[str]], list[str], list[str], list[str]]:
    """Inspect each rank's running container LoRA env once.

    Returns ``(loaded_by_node, malformed_nodes, stopped_nodes, unreachable_nodes)``.
    """
    loaded_by_node: dict[str, set[str]] = {}
    malformed_nodes: list[str] = []
    stopped_nodes: list[str] = []
    unreachable_nodes: list[str] = []
    for node in nodes["nodes"]:
        result = run_ssh(
            nodes,
            node,
            "docker",
            "inspect",
            "--format",
            "{{.State.Running}} {{json .Config.Env}}",
            cluster["container"]["name"],
        )
        running, _, environment = result.stdout.strip().partition(" ")
        if result.returncode:
            if "no such object" in result.stderr.lower():
                stopped_nodes.append(node["name"])
            else:
                unreachable_nodes.append(node["name"])
            continue
        if running != "true":
            stopped_nodes.append(node["name"])
            continue
        try:
            variables = json.loads(environment) or []
        except ValueError:
            malformed_nodes.append(node["name"])
            continue
        if not isinstance(variables, list):
            malformed_nodes.append(node["name"])
            continue
        parsed = _parse_loaded_lora_names(variables, cluster)
        if parsed is None:
            malformed_nodes.append(node["name"])
        else:
            loaded_by_node[node["name"]] = parsed
    return loaded_by_node, malformed_nodes, stopped_nodes, unreachable_nodes


def engine_loaded_lora_names(cluster: dict, nodes: dict) -> set[str] | None:
    """The LoRA served-model name set loaded across every running rank, or None if
    no serving container is running or ranks disagree."""
    loaded_by_node, malformed_nodes, stopped_nodes, unreachable_nodes = _inspect_engine_loras(
        cluster, nodes
    )
    if (
        malformed_nodes
        or stopped_nodes
        or unreachable_nodes
        or not loaded_by_node
        or len(loaded_by_node) != len(nodes["nodes"])
    ):
        return None
    unique = {frozenset(names) for names in loaded_by_node.values()}
    if len(unique) != 1:
        return None
    return set(next(iter(loaded_by_node.values())))


def engine_lora(cluster: dict, nodes: dict) -> bool:
    """Whether the running engine was started with a LoRA adapter on every reachable
    running rank."""
    loaded_by_node, malformed_nodes, _stopped_nodes, _unreachable_nodes = _inspect_engine_loras(
        cluster, nodes
    )
    if malformed_nodes or not loaded_by_node:
        return False
    unique = {frozenset(names) for names in loaded_by_node.values()}
    return len(unique) == 1 and all(bool(names) for names in loaded_by_node.values())


def lora_without_dir(
    cluster: dict,
    path: str,
    missing: list[str],
    *,
    entry: dict | None = None,
    remaining_names: list[str] | None = None,
    next_remaining_names: list[str] | None = None,
) -> str:
    """The one finding for a LoRA adapter directory that went missing under an engine that loaded it."""
    lora = entry if entry is not None else cluster["lora"]
    adapter = lora["served_model_name"]
    current_surviving = (
        remaining_names
        if remaining_names is not None
        else [name for name in served_model_names(cluster) if name != adapter]
    )
    next_surviving = (
        next_remaining_names if next_remaining_names is not None else current_surviving
    )
    remaining_now = ", ".join(current_surviving)
    remaining_next = ", ".join(next_surviving)
    download = cluster_recipe._lora_entry_download(lora)
    install = (
        f"run `bin/spark doctor --download` (or on each of those nodes run {download})"
        if download
        else f"place the adapter directory at {path} on each of those nodes"
    )
    return Warn(
        f"LoRA adapter directory is no longer on {', '.join(missing)} ({path}), and the running engine "
        f"was started with it: the adapter is loaded and {adapter} is still served beside {remaining_now}, "
        f"so nothing is wrong with the engine. The next start would serve {remaining_next} only. To keep "
        f"{adapter}, {install} before that start"
    )


def lora_line(profile: dict, missing: list[str], verified: list[str], total: int) -> str | None:
    """One line for ``doctor --live`` on the profile's LoRA adapter(s) where in place."""
    loras = profile.get("loras")
    if isinstance(loras, list) and loras:
        if missing or not verified:
            return None
        names = ", ".join(
            str(entry.get("served_model_name", ""))
            for entry in loras
            if isinstance(entry, dict)
        )
        where = f"all {total} nodes" if len(verified) == total else ", ".join(verified)
        return f"LoRA: {len(loras)} adapters ({names}) verified on {where}"
    lora = profile.get("lora")
    if not isinstance(lora, dict) or not lora or missing or not verified:
        return None
    label = (
        f"{lora['repo']}@{str(lora['revision'])[:12]}"
        if lora.get("repo") and lora.get("revision")
        else str(lora.get("path") or lora.get("served_model_name", ""))
    )
    detail = "with the pinned sha256" if lora.get("sha256") else "verified"
    where = f"all {total} nodes" if len(verified) == total else ", ".join(verified)
    return f"LoRA: {label} ({lora['served_model_name']}) {detail} on {where}"


def fan_control_enabled(cluster: dict) -> bool:
    """Whether the site runs the fan-floor control (host.fan_control, default true).

    The driver matches board P4242 and binds only where the EC answers as the
    firmware it was validated on does. A site whose units it refuses, or one on
    another GB10 board, sets host.fan_control false (config/site.json): doctor then
    says nothing about its absence, and benchmarks cool without it.
    """
    return cluster.get("host", {}).get("fan_control", True) is not False


# Every key of the container section that a command reads.
_SHAPE_TO_PROFILE_STEM = {"tp4-ring": "tp4", "tp3-triangle": "tp3"}
_L2_PREFETCH_TARGET = "/opt/spark-ds41f/candidate/vllm/vllm/models/deepseek_v4_1/l2_prefetch.py"
_L2_PREFETCH_DEFAULT_MB = (
    ("VLLM_DS41_L2_PREFETCH_WO_MB", "15"),
    ("VLLM_DS41_L2_PREFETCH_FFN_MB", "12"),
    ("VLLM_DS41_L2_PREFETCH_NEXT_MB", "12"),
)
_ROCE_MAX_COLLECTIVE_BY_SHAPE = {
    "tp4-ring": "2097152",
    "tp3-triangle": "4194304",
    "tp3-switched": "4194304",
    "tp3-triangle-4k": "4194304",
    "tp2-direct": "4194304",
    "tp2-switched": "4194304",
}
_RENDERED_ENV_KEYS = frozenset((
    "GLOO_SOCKET_IFNAME",
    "NCCL_SOCKET_IFNAME",
    "UCX_NET_DEVICES",
    "SPARKNET_ROCE_IFACES",
    "VLLM_HOST_IP",
)) | frozenset(cluster_recipe.SWITCHED_DIRECT_ENV)
_REPORTING_SERVE_ARGS = frozenset(("--enable-prompt-tokens-details", "--enable-per-request-metrics"))
# Diagnostic arguments with a value: a profiler arm (the lab's `profile` job reads its trace
# directory from --profiler-config) is its base profile plus this one argument.
_DIAGNOSTIC_SERVE_OPTIONS = frozenset(("--port", "--profiler-config"))
_L2_PREFETCH_DEFAULT_RE = {
    key: re.compile(rf'_mb\("{re.escape(key)}",\s*"(\d+)"\)')
    for key, _ in _L2_PREFETCH_DEFAULT_MB
}


def _series_patch_names(upstreams: dict, source_name: str) -> set[str]:
    source = upstreams.get("sources", {}).get(source_name, {})
    rel = source.get("patch_series") if isinstance(source, dict) else None
    if not isinstance(rel, str) or not rel:
        return set()
    series_path = ROOT / rel
    if not series_path.is_file():
        return set()
    return {Path(entry).name for entry in read_series(series_path)}


def _overlay_has_sane_l2_defaults(cluster: dict) -> bool:
    for mount in cluster.get("container", {}).get("mounts", []):
        if not isinstance(mount, (list, tuple)) or len(mount) < 2:
            continue
        if mount[1] != _L2_PREFETCH_TARGET:
            continue
        src = str(mount[0])
        path = ROOT / src[len("{checkout}/"):] if src.startswith("{checkout}/") else Path(src)
        if not path.is_file():
            return False
        text = path.read_text(encoding="utf-8")
        return all(
            (match := _L2_PREFETCH_DEFAULT_RE[key].search(text)) is not None
            and match.group(1) == expected
            for key, expected in _L2_PREFETCH_DEFAULT_MB
        )
    return False


def _expected_wo_band(shape: str | None) -> str | None:
    if not isinstance(shape, str) or not shape:
        return None
    if re.match(r"^tp[1-3](?:-|$)", shape):
        return "17-32=12"
    if re.match(r"^tp[4-8](?:-|$)", shape):
        return "17-32=10"
    return None


def _cluster_shape(cluster: dict) -> str | None:
    shape = cluster.get("shape")
    if isinstance(shape, str) and shape:
        return shape
    tp_raw = topology.argument(cluster, "--tensor-parallel-size")
    if not tp_raw or not str(tp_raw).isdigit():
        return None
    tp = int(tp_raw)
    pp = topology.pipeline_parallel_size(cluster)
    fabric = cluster.get("fabric", {})
    transport = fabric.get("transport") if isinstance(fabric, dict) else None
    topo = fabric.get("topology") if isinstance(fabric, dict) else None
    if pp > 1:
        if topo == "switched" or (isinstance(transport, str) and transport.endswith("-switched")):
            return f"pp{pp}-tp{tp}-switched"
        if transport == topology.SOCKET:
            return f"pp{pp}-tp{tp}-socket"
        if transport == topology.PP2_RING4 and pp == 2 and tp == 2:
            return "pp2-tp2-ring"
        return f"pp{pp}-tp{tp}"
    if transport == "local" or tp == 1:
        return "tp1"
    if topo == "switched" or (isinstance(transport, str) and transport.endswith("-switched")):
        return f"tp{tp}-switched"
    if tp == 4 and transport in ("oneshot-ring4", "nccl-ring"):
        return "tp4-ring"
    if tp == 2 and transport in ("oneshot-direct", "nccl-direct"):
        return "tp2-direct"
    if tp == 3 and transport in ("oneshot-direct", "nccl-direct"):
        max_len = topology.argument(cluster, "--max-model-len")
        return "tp3-triangle-4k" if str(max_len) == "262144" else "tp3-triangle"
    return None


def _qualified_reference(cluster: dict, shape: str, stem: str) -> dict | None:
    upstreams_cfg = cluster.get("upstreams_config")
    if isinstance(upstreams_cfg, str) and upstreams_cfg:
        parent = Path(upstreams_cfg).parent
        for candidate_stem in dict.fromkeys((stem, shape)):
            ref_rel = parent / f"{candidate_stem}.json"
            if (ROOT / ref_rel).is_file():
                return read_cluster(str(ref_rel))
        return None
    prod = read_json(DEFAULT_CLUSTER_CONFIG)
    if (
        shape in prod.get("shapes", {})
        and cluster.get("promoted_baseline") == prod.get("promoted_baseline")
        and cluster.get("container", {}).get("image") == prod.get("container", {}).get("image")
    ):
        return cluster_recipe.resolve(prod, shape)
    return None


def _comparable_serve_args(args: list, *, checked_l2_keys: frozenset[str] = frozenset()) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(args):
        item = args[i]
        if item in _DIAGNOSTIC_SERVE_OPTIONS:
            i += 2
            continue
        if item in _REPORTING_SERVE_ARGS:
            i += 1
            continue
        if item == "--additional-config" and i + 1 < len(args):
            try:
                payload = json.loads(str(args[i + 1]))
            except ValueError:
                payload = None
            if isinstance(payload, dict):
                payload.pop("ced", None)
                l2pf = payload.get("l2_prefetch")
                if checked_l2_keys and isinstance(l2pf, dict) and l2pf.get("enabled", True) is not False:
                    payload["l2_prefetch"] = {k: v for k, v in l2pf.items() if k not in checked_l2_keys}
                if payload:
                    out.extend(["--additional-config", json.dumps(payload, separators=(",", ":"), sort_keys=True)])
                i += 2
                continue
        out.append(str(item))
        i += 1
    return out


def qualified_recipe_problems(cluster: dict, nodes: dict, upstreams: dict) -> list[str]:
    """Warn when a cluster configuration drifts from its stack's qualified settings."""
    if len(nodes.get("nodes", [])) <= 1:
        return []

    warnings: list[str] = []
    shape_str = _cluster_shape(cluster)
    stem = _SHAPE_TO_PROFILE_STEM.get(shape_str, shape_str) if shape_str else None
    env = cluster.get("environment", {})
    checked_keys: set[str] = set()
    checked_l2_keys: set[str] = set()

    vllm_patches = _series_patch_names(upstreams, "vllm")
    sparknet_patches = _series_patch_names(upstreams, "sparknet")
    sparknet_version = (upstreams.get("sources", {}).get("sparknet") or {}).get("version") or "0"
    try:
        sparknet_ver_tuple = tuple(int(p) for p in sparknet_version.split("."))
    except ValueError:
        sparknet_ver_tuple = (0,)
    has_l2pf = any(name.startswith("0781-") for name in vllm_patches)
    has_wo_bands = any(name.startswith("0806-") for name in vllm_patches)
    has_roce_cutoff = sparknet_ver_tuple >= (0, 7, 0) or any(
        name.startswith("0002-") for name in sparknet_patches
    )
    l2pf_enabled = str(env.get("VLLM_DS41_L2_PREFETCH", "1")) != "0"

    ref = _qualified_reference(cluster, shape_str, stem) if (shape_str and stem) else None
    ref_l2 = ref.get("l2_prefetch") if isinstance(ref, dict) and isinstance(ref.get("l2_prefetch"), dict) else {}

    if "l2_prefetch" in cluster:
        l2pf = cluster["l2_prefetch"]
        if isinstance(l2pf, bool):
            typed_l2pf_enabled = l2pf
            l2pf_dict: dict = {}
        elif isinstance(l2pf, dict):
            typed_l2pf_enabled = l2pf.get("enabled", True) is not False
            l2pf_dict = l2pf
        else:
            typed_l2pf_enabled = False
            l2pf_dict = {}
        if typed_l2pf_enabled:
            overlay_sane = _overlay_has_sane_l2_defaults(cluster)
            for field, default_expected in (("wo_mb", 15), ("ffn_mb", 12), ("next_mb", 12)):
                expected = ref_l2.get(field, default_expected)
                if isinstance(expected, bool) or not isinstance(expected, int):
                    expected = default_expected
                checked_l2_keys.add(field)
                if field not in l2pf_dict:
                    if not overlay_sane:
                        warnings.append(Warn(
                            f"l2_prefetch.{field} is unset; expected qualified {expected}"
                        ))
                elif isinstance(l2pf_dict[field], bool) or l2pf_dict[field] != expected:
                    warnings.append(Warn(
                        f"l2_prefetch.{field}={l2pf_dict[field]!r}, expected qualified {expected}"
                    ))
            expected_band = ref_l2.get("wo_bands") if isinstance(ref_l2.get("wo_bands"), str) else _expected_wo_band(shape_str)
            if expected_band is not None:
                checked_l2_keys.add("wo_bands")
                actual_band = l2pf_dict.get("wo_bands")
                if actual_band != expected_band:
                    warnings.append(Warn(
                        f"l2_prefetch.wo_bands={actual_band!r}, "
                        f"expected qualified {expected_band!r} for {shape_str}"
                    ))
    else:
        if has_l2pf and l2pf_enabled:
            overlay_sane = _overlay_has_sane_l2_defaults(cluster)
            for key, expected in _L2_PREFETCH_DEFAULT_MB:
                checked_keys.add(key)
                if key not in env:
                    if not overlay_sane:
                        warnings.append(Warn(
                            f"{key} is unset without a 15/12/12 l2_prefetch.py overlay; "
                            f"expected qualified {expected!r}"
                        ))
                elif str(env[key]) != expected:
                    warnings.append(Warn(
                        f"{key}={str(env[key])!r}, expected qualified {expected!r}"
                    ))

        if has_wo_bands and l2pf_enabled:
            expected_band = _expected_wo_band(shape_str)
            if expected_band is not None:
                checked_keys.add("VLLM_DS41_L2_PREFETCH_WO_BANDS")
                actual_band = env.get("VLLM_DS41_L2_PREFETCH_WO_BANDS")
                if actual_band != expected_band:
                    warnings.append(Warn(
                        f"VLLM_DS41_L2_PREFETCH_WO_BANDS={actual_band!r}, "
                        f"expected qualified {expected_band!r} for {shape_str}"
                    ))

    ref_cutoff = (
        str(ref["environment"]["SPARKNET_ROCE_MAX_COLLECTIVE_BYTES"])
        if isinstance(ref, dict)
        and isinstance(ref.get("environment"), dict)
        and "SPARKNET_ROCE_MAX_COLLECTIVE_BYTES" in ref["environment"]
        else None
    )
    if has_roce_cutoff and (ref_cutoff is not None or shape_str in _ROCE_MAX_COLLECTIVE_BY_SHAPE):
        checked_keys.add("SPARKNET_ROCE_MAX_COLLECTIVE_BYTES")
        expected_cutoff = ref_cutoff if ref_cutoff is not None else _ROCE_MAX_COLLECTIVE_BY_SHAPE[shape_str]
        actual_cutoff = env.get("SPARKNET_ROCE_MAX_COLLECTIVE_BYTES")
        if actual_cutoff != expected_cutoff:
            warnings.append(Warn(
                f"SPARKNET_ROCE_MAX_COLLECTIVE_BYTES={actual_cutoff!r}, "
                f"expected qualified {expected_cutoff!r} for {shape_str}"
            ))

    if shape_str and stem:
        if ref is not None and ref.get("glp") and not cluster.get("glp"):
            # A site without the GLP file serves the stock name alone (without_missing_glp
            # says so once); the steered name and its variables are then not drift.
            ref = cluster_recipe.without_glp(ref)
        if ref is not None and ref.get("lora") and not cluster.get("lora") and not cluster.get("loras"):
            # Likewise for an optional LoRA adapter directory (without_missing_lora).
            ref = cluster_recipe.without_lora(ref)
        if ref is not None:
            # The socket interface names are the site's own (config/site.json), not drift.
            ignored = _RENDERED_ENV_KEYS | checked_keys | set(cluster_recipe.SITE_ENVIRONMENT_KEYS)
            actual_env = {
                str(k): str(v)
                for k, v in env.items()
                if k not in ignored and not (k == "VLLM_SERVER_DEV_MODE" and str(v) == "1")
            }
            ref_env = {
                str(k): str(v)
                for k, v in ref.get("environment", {}).items()
                if k not in ignored and not (k == "VLLM_SERVER_DEV_MODE" and str(v) == "1")
            }
            for key in sorted(set(actual_env) | set(ref_env)):
                if actual_env.get(key) != ref_env.get(key):
                    warnings.append(Warn(
                        f"qualified config drift for {shape_str}: environment[{key!r}]="
                        f"{actual_env.get(key)!r}, expected {ref_env.get(key)!r}"
                    ))
            checked_l2 = frozenset(checked_l2_keys)
            if (
                _comparable_serve_args(cluster.get("serve_args", []), checked_l2_keys=checked_l2)
                != _comparable_serve_args(ref.get("serve_args", []), checked_l2_keys=checked_l2)
            ):
                warnings.append(Warn(
                    f"qualified config drift for {shape_str}: serve_args differ from qualified profile"
                ))

    return warnings


CONTAINER_KEYS = frozenset(("name", "image", "expected_labels", "docker_run_args", "mounts"))


def site_environment_problems(cluster: dict, nodes: dict, settings: dict) -> list[str]:
    """Socket interfaces the site names (``set.environment`` of ``config/site.json``) that a
    node would not be started with.

    A node map entry's ``management_interface`` is per node, and where an entry names one
    the topology renders it in place of the profile's three ``*_SOCKET_IFNAME`` values. A
    site value that differs would be accepted, copied to every node and then do nothing.
    """
    named = {key: value for key, value in settings.get("environment", {}).items()
             if key in cluster_recipe.SITE_SOCKET_ENVIRONMENT_KEYS}
    overridden: dict[tuple, list[str]] = {}
    for node in nodes.get("nodes", []) if named else []:
        rendered = topology.node_environment(cluster, node)
        # NCCL takes an exact interface name as ``=name``.
        lost = tuple((key, value, rendered.get(key, "").lstrip("=")) for key, value in sorted(named.items())
                     if rendered.get(key, "").lstrip("=") != value)
        if lost:
            overridden.setdefault((lost, node.get("management_interface")), []).append(node["name"])
    problems = []
    for (lost, interface), names in overridden.items():
        wanted = ", ".join(f"{key}={value}" for key, value, _ in lost)
        cause = (f"the node map names management_interface {interface} there, which is per node and "
                 f"takes the place of the site value. Change management_interface in the node map, or "
                 f"remove the value from {cluster_recipe.SITE_FILE}" if interface else
                 "the shape's topology renders its own value. Remove the value from "
                 f"{cluster_recipe.SITE_FILE}")
        problems.append(
            f"{cluster_recipe.SITE_FILE} sets {wanted}, but {', '.join(names)} would start with "
            f"{', '.join(dict.fromkeys(got or 'none' for _, _, got in lost))}: {cause}")
    return problems


def local_doctor(cluster: dict, nodes: dict, upstreams: dict) -> list[str]:
    env = cluster.get("environment", {})
    topo_cluster = (
        cluster
        if "VLLM_ENABLE_PCIE_ALLREDUCE" in env
        else {**cluster, "environment": {**env, "VLLM_ENABLE_PCIE_ALLREDUCE": "0"}}
    )
    problems: list[str] = topology.problems(topo_cluster, nodes)
    if not problems:
        problems.extend(site_environment_problems(cluster, nodes, cluster_recipe.site_settings(ROOT)))
    problems.extend(kernel_backend.problems(cluster))
    capture_errors, capture_warnings = cluster_recipe.capture_problems(cluster)
    problems.extend(capture_errors)
    problems.extend(Warn(warning) for warning in capture_warnings)
    problems.extend(qualified_recipe_problems(cluster, nodes, upstreams))
    problems.extend(benchmark_reference_problems(cluster, nodes))
    replay_key = cluster_recipe.PROMPT_REPLAY_ENV
    if replay_key in cluster.get("environment", {}):
        problem = cluster_recipe.ced_replay_window_problem(cluster["environment"][replay_key])
        if problem:
            problems.append(problem)
    if cluster.get("promoted_baseline") != upstreams.get("generated_from_baseline"):
        problems.append("cluster and upstream locks name different baselines")
    # A key no command reads is a setting that silently does nothing: an arm that names
    # its overlay under container.extra_mounts boots the image unchanged.
    for key in sorted(set(cluster.get("container", {})) - CONTAINER_KEYS):
        problems.append(
            f"container.{key} is not a container setting (known: {', '.join(sorted(CONTAINER_KEYS))}); "
            "files are mounted through container.mounts, as [source, target, mode]"
        )
    host = cluster.get("host", {})
    for key in (
        "memguard_gib",
        "startup_memguard_gib",
        "startup_memguard_wait_seconds",
    ):
        value = host.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            problems.append(f"host.{key} must be a positive integer")
    warn_gib = host.get("memguard_warn_gib", 0)
    if not isinstance(warn_gib, int) or isinstance(warn_gib, bool) or warn_gib < 0:
        problems.append("host.memguard_warn_gib must be a non-negative integer")
    elif warn_gib and isinstance(host.get("memguard_gib"), int) and warn_gib <= host["memguard_gib"]:
        problems.append("host.memguard_warn_gib must exceed host.memguard_gib")
    if not isinstance(host.get("fan_control", True), bool):
        problems.append("host.fan_control must be a boolean")
    if not isinstance(host.get("defragment_before_start", True), bool):
        problems.append("host.defragment_before_start must be a boolean")
    if "display_carveout_weights" in host and not isinstance(host["display_carveout_weights"], bool):
        problems.append("host.display_carveout_weights must be a boolean")
    if "roce_aux_efficiency_cores" in host and not isinstance(host["roce_aux_efficiency_cores"], bool):
        problems.append("host.roce_aux_efficiency_cores must be a boolean")
    for key in ("memguard_interval_seconds", "startup_memguard_interval_seconds"):
        value = host.get(key)
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or value <= 0
        ):
            problems.append(f"host.{key} must be a positive number")
    if (
        isinstance(host.get("startup_memguard_gib"), int)
        and isinstance(host.get("memguard_gib"), int)
        and host["startup_memguard_gib"] <= host["memguard_gib"]
    ):
        problems.append(
            "host.startup_memguard_gib must exceed host.memguard_gib"
        )
    deployment = cluster.get("deployment", {})
    for key in ("repository", "path", "ready_url", "ready_timeout_seconds"):
        if not deployment.get(key):
            problems.append(f"deployment.{key} is not configured")
    if "branch" in deployment and not deployment["branch"]:
        problems.append("deployment.branch must be omitted or name a branch")
    if not isinstance(deployment.get("launch_enabled"), bool):
        problems.append("deployment.launch_enabled must be true or false")
    for name, source in upstreams["sources"].items():
        if not source.get("upstream"):
            problems.append(f"{name}: canonical upstream is not recorded")
        if source.get("kind") == "git":
            if len(source["revision"]) != 40:
                problems.append(f"{name}: revision is not a full commit SHA")
            if not source.get("tracking_ref"):
                problems.append(f"{name}: upstream tracking ref is not recorded")
        series = source.get("patch_series")
        if series:
            series_path = ROOT / series
            if not series_path.is_file():
                problems.append(f"{name}: missing patch series {series}")
            else:
                for patch_name in read_series(series_path):
                    if not patch_name.startswith("TODO-") and not (
                        series_path.parent / patch_name
                    ).is_file():
                        problems.append(f"{name}: missing patch {patch_name} (listed in {series})")
        lockfile = source.get("lockfile")
        if lockfile and not (ROOT / lockfile).is_file():
            problems.append(f"{name}: missing dependency lock {lockfile}")
    problems.extend(cuda_toolkit_problems(upstreams["sources"]))
    problems.extend(torch_problems(upstreams["sources"]))
    # The benchmark client (Sonar) is the checkout's tool, pinned apart from any image's lock.
    from . import sonar as sonar_client
    try:
        sonar_pin = json.loads(sonar_client.LOCK.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        problems.append(f"config/sonar.json: the benchmark client is not pinned: {error}")
    else:
        problems.extend(f"config/sonar.json: {problem}" for problem in sonar_client.lock_problems(sonar_pin))
    watchlist_path = ROOT / "docs/inspiration.md"
    watchlist = (
        watchlist_path.read_text(encoding="utf-8") if watchlist_path.is_file() else ""
    )
    if not watchlist:
        problems.append(Warn("missing improvement watchlist docs/inspiration.md"))
    for name, reference in upstreams.get("references", {}).items():
        if reference.get("kind") != "git-watch":
            problems.append(Warn(f"{name}: reference kind must be git-watch"))
        if not reference.get("url") or not reference.get("role"):
            problems.append(Warn(f"{name}: reference URL and role are required"))
        elif reference["url"] not in watchlist:
            problems.append(Warn(f"{name}: reference URL is absent from the watchlist"))
    source_manifest = read_json(
        upstreams.get("source_manifest", "manifests/sources/2026-09-20-active-source.json")
    )
    problems.extend(arm_source_problems(cluster, upstreams, source_manifest))
    listed = [name for name in OPTIONAL_BUILD_PROJECTS if name in upstreams["sources"]]
    for name in (*listed, *(n for n in INDEPENDENT_BUILD_PROJECTS if n in upstreams["sources"])):
        if not upstreams["sources"][name].get("version"):
            problems.append(f"{name}: package version is not recorded in the lock")
    # sparknet's transports run only on an image built with sparknet's collectives.
    sparknet_image = SPARKNET_CAPABILITY in source_manifest.get("vllm", {}).get("capabilities", [])
    if topology.transport(cluster) == 'nccl-switched' and sparknet_image:
        problems.append('nccl-switched has no runtime support: this image replaces NCCL with '
                        'sparknet, and a switch-aware NCCL build is separate work')
    if topology.is_sparknet(topology.transport(cluster)):
        if not sparknet_image or "sparknet" not in upstreams["sources"] or "sparknet" not in source_manifest:
            problems.append(f"{topology.transport(cluster)} requires an image with {SPARKNET_CAPABILITY} and the lock's sparknet source")
        else:
            label = source_labels.get(cluster.get("container", {}).get("expected_labels", {}), "sparknet.tree")
            expected_tree = source_manifest["sparknet"]["expected_tree"]
            if label != expected_tree:
                manifest_name = upstreams.get("source_manifest", "source.json")
                hint = (
                    ""
                    if cluster.get("upstreams_config")
                    else "; a profile for a patched image must set its own upstreams_config lock and "
                         "source_manifest (then run bin/spark --cluster-config <profile> build prepare --lock)"
                )
                problems.append(
                    f"sparknet image tree does not match its source manifest "
                    f"({manifest_name}: expected {expected_tree!r}, profile has {label!r}){hint}"
                )
            # Before 0.5.0 sparknet reads one GID slot (3 when none is set), so a
            # configuration that pins none must run one that finds GIDs by address.
            version = upstreams["sources"]["sparknet"].get("version") or "0"
            if not topology.gid_pinned(cluster) and tuple(int(p) for p in version.split(".")) < (0, 5, 0):
                problems.append(f"a configuration that pins no GID slot needs sparknet 0.5.0 or later, which finds "
                                f"each HCA's GID by address; the lock's sparknet is {version}")
    # List-based multi-LoRA (VLLM_DS41_LORAS) requires an image built with multi-LoRA
    # serving and per-adapter KV hash isolation; an older image ignores VLLM_DS41_LORAS
    # while still advertising the alias names and serving stock weights.
    if isinstance(cluster.get("loras"), list) or cluster_recipe.LORAS_ENV in cluster.get("environment", {}):
        manifest_name = upstreams.get("source_manifest", "source.json")
        multi_lora_image = MULTI_LORA_CAPABILITY in source_manifest.get("vllm", {}).get("capabilities", [])
        if not multi_lora_image:
            hint = (
                ""
                if cluster.get("upstreams_config")
                else "; a profile using loras must set its own upstreams_config lock and "
                     "source_manifest (then run bin/spark --cluster-config <profile> build prepare --lock)"
            )
            problems.append(
                f"loras requires an image with {MULTI_LORA_CAPABILITY} "
                f"({manifest_name} lacks it){hint}"
            )
        else:
            expected_labels = cluster.get("container", {}).get("expected_labels", {})
            for label_key, expected_tree, src_label in (
                ("vllm.tree", source_manifest.get("vllm", {}).get("expected_tree"), "vllm"),
                (
                    "spark_ds41.tree",
                    upstreams.get("sources", {}).get("spark_ds41", {}).get("expected_tree"),
                    "spark_ds41",
                ),
            ):
                actual_label = source_labels.get(expected_labels, label_key)
                if not expected_tree or actual_label != expected_tree:
                    problems.append(
                        f"{src_label} image tree does not match its multi-LoRA source manifest "
                        f"({manifest_name}: expected {expected_tree!r}, profile has {actual_label!r})"
                    )
    problems.extend(source_identifier_problems(upstreams, source_manifest))
    for relative, wanted in source_manifest.get("deployment_artifacts", {}).items():
        candidate = ROOT / relative
        if not candidate.is_file():
            problems.append(f"missing deployment artifact {relative}")
        elif sha256(candidate) != wanted:
            problems.append(f"deployment artifact differs from manifest: {relative}")
    problems.extend(glp_problems(cluster))
    problems.extend(lite_problems(cluster))
    problems.extend(lora_problems(cluster))
    problems.extend(tracked_secret_problems())
    return problems


DESKTOP_QUERY = "systemctl get-default; systemctl is-active display-manager.service"


def desktop_problems(node_name: str, output: str) -> list[str]:
    """Problems when a node boots to a desktop or runs its display manager.

    The display stack's processes and GPU buffers come out of the same unified
    memory as the model, and dgx1 has little to spare above its startup guard.
    """
    default_target, manager = (output.split() + ["", ""])[:2]
    problems = []
    if default_target != "multi-user.target":
        problems.append(
            Warn(
                f"{node_name}: boots to {default_target or 'an unknown target'}, "
                "expected multi-user.target (no desktop); run "
                "sudo systemctl set-default multi-user.target"
            )
        )
    if manager in ("active", "activating", "reloading"):
        problems.append(
            f"{node_name}: display manager is {manager}; run "
            "sudo systemctl disable --now display-manager.service"
        )
    return problems


def boot_order_problems(node_name: str, output: str) -> list[str]:
    """Problems when UEFI tries another boot entry before the installed OS.

    A network (PXE) entry first costs about a minute of DHCP timeouts on every
    boot; a firmware update left dgx3 that way.
    """
    order: list[str] = []
    entries: dict[str, str] = {}
    for line in output.splitlines():
        if line.startswith("BootOrder:"):
            order = [item.strip().upper() for item in line.split(":", 1)[1].split(",") if item.strip()]
        elif match := re.match(r"Boot([0-9A-Fa-f]{4})\*?\s+(.*)", line):
            entries[match.group(1).upper()] = match.group(2)
    if not order:
        return [Warn(f"{node_name}: cannot read the UEFI boot order")]
    def installed(entry: str) -> bool:
        return (
            entry.split("\t")[0].strip().lower() == "ubuntu"
            or "\\efi\\ubuntu\\" in entry.lower()
        )

    first = entries.get(order[0], "")
    label = first.split("\t")[0].strip()
    if installed(first):
        return []
    ubuntu = next((number for number in order if installed(entries.get(number, ""))), None)
    ubuntu = ubuntu or next((number for number, entry in entries.items() if installed(entry)), None)
    fix = (
        "run sudo efibootmgr --bootorder "
        + ",".join([ubuntu] + [number for number in order if number != ubuntu])
        if ubuntu
        else "no installed-OS boot entry exists; reinstall the boot loader with grub-install"
    )
    return [
        Warn(
            f"{node_name}: UEFI boots {label or 'entry ' + order[0]!r} before the "
            f"installed OS (BootOrder {','.join(order)}); {fix}"
        )
    ]


# Desktop services that serve nothing on a headless inference node:
# scripts/host-recovery disables them (the display manager has its own check).
IDLE_SERVICES = (
    "bluetooth.service",
    "cups.service",
    "cups.socket",
    "cups.path",
    "cups-browsed.service",
    "snapd.service",
    "snapd.socket",
    "snapd.seeded.service",
    "snapd.snap-repair.timer",
    "fwupd-refresh.timer",
    "dgx-dashboard.service",
    "dgx-dashboard-admin.service",
)

HOST_FACTS_QUERY = """
printf 'modeset=%s\\n' "$(sudo -n cat /sys/module/nvidia_drm/parameters/modeset 2>/dev/null)"
printf 'fbdev=%s\\n' "$(sudo -n cat /sys/module/nvidia_drm/parameters/fbdev 2>/dev/null)"
printf 'cmdline_splash=%s\\n' "$(grep -cw splash /proc/cmdline)"
printf 'grub_splash=%s\\n' "$(sudo -n grep -E '^[[:space:]]*linux[[:space:]]' /boot/grub/grub.cfg 2>/dev/null | grep -cw splash)"
card=""
for entry in /sys/class/drm/card[0-9]*; do
  [ "$(basename "$(readlink "$entry/device/driver")")" = nvidia ] && card=${entry##*/card}
done
printf 'drm_card=%s\\n' "$card"
clients=/sys/kernel/debug/dri/$card/clients
if sudo -n test -r "$clients"; then
  printf 'drm_masters=%s\\n' "$(sudo -n cat "$clients" | awk 'NR > 1 && $4 == "y" {print $1 "/" $2}' | paste -sd, -)"
else
  printf 'drm_masters=unreadable\\n'
fi
vt=$(cat /sys/class/tty/tty0/active 2>/dev/null)
printf 'console=%s:%s\\n' "$vt" "$(sudo -n python3 -c 'import fcntl, struct, sys; f = open(sys.argv[1], "rb"); print(struct.unpack("i", fcntl.ioctl(f, 0x4B3B, struct.pack("i", 0)))[0])' "/dev/$vt" 2>/dev/null)"
printf 'kernel=%s\\n' "$(uname -r)"
printf 'fan_dkms=%s\\n' "$(dkms status -m dgx-spark-fan-control -k "$(uname -r)" 2>/dev/null | head -1)"
printf 'fan_module=%s\\n' "$(grep -c '^dgx_ec_fan_control ' /proc/modules)"
printf 'fan_cooling_device=%s\\n' "$(grep -lx dgx_ec_fan_floor /sys/class/thermal/cooling_device*/type 2>/dev/null | wc -l)"
printf 'fan_service=%s\\n' "$(systemctl cat dgx-fan-control.service >/dev/null 2>&1 && echo installed || echo absent)"
printf 'lldpd=%s\\n' "$(systemctl is-active lldpd.service 2>/dev/null || true)"
printf 'gpu=%s\\n' "$(nvidia-smi --query-gpu=clocks.sm,power.draw --format=csv,noheader,nounits 2>/dev/null | head -1)"
"""
HOST_FACTS_QUERY += (
    r"""printf 'idle_services=%s\n' "$(for unit in """
    + " ".join(IDLE_SERVICES)
    + r"""; do
  state=$(systemctl is-enabled "$unit" 2>/dev/null)
  if systemctl is-active --quiet "$unit" || [ "$state" = enabled ] || [ "$state" = alias ]; then
    printf '%s\n' "$unit"
  fi
done | paste -sd, -)"
"""
)
HOST_FACTS_QUERY += r"""printf 'nvme_coalescing=%s\n' "$(for c in /dev/nvme[0-9]*; do
  [ -c "$c" ] || continue
  printf '%s:%s\n' "${c#/dev/}" "$(sudo -n nvme get-feature "$c" -f 8 2>/dev/null | awk -F'value:' 'NF > 1 {print $2}')"
done | paste -sd, -)"
printf 'nvme_coalescing_service=%s\n' "$(systemctl is-enabled nvidia-nvme-interrupt-coalescing.service 2>/dev/null)"
printf 'nvme_apst=%s\n' "$(for c in /dev/nvme[0-9]*; do
  [ -c "$c" ] || continue
  table=$(sudo -n nvme get-feature "$c" -f 0x0c -H 2>/dev/null | awk '
    /APSTE/ {enabled = ($0 ~ /Enabled/) ? 1 : 0}
    /Entry\[/ {entry = $0; gsub(/[^0-9]/, "", entry)}
    /\(ITPT\)/ {idle = $(NF - 1)}
    /\(ITPS\)/ {if (idle > 0) chain = chain entry ">" $NF "@" idle " "}
    END {printf "en=%s|%s", enabled, chain}')
  exits=$(sudo -n nvme id-ctrl "$c" 2>/dev/null | awk '
    /^ps +[0-9]+ :/ {for (f = 1; f <= NF; f++) if ($f ~ /^exlat:/) {sub("exlat:", "", $f); printf "%s:%s ", $2, $f}}')
  printf '%s|%s|%s\n' "${c#/dev/}" "$table" "$exits"
done | paste -sd, -)"
printf 'nvme_pcie_link=%s\n' "$(for d in /sys/class/nvme/nvme[0-9]*; do
  [ -d "$d/device" ] || continue
  transport=$(cat "$d/transport" 2>/dev/null)
  [ -n "$transport" ] && [ "$transport" != pcie ] && continue
  speed=$(cat "$d/device/current_link_speed" 2>/dev/null)
  width=$(cat "$d/device/current_link_width" 2>/dev/null)
  max_speed=$(cat "$d/device/max_link_speed" 2>/dev/null)
  model=$([ -r "$d/model" ] && tr '|,' '  ' < "$d/model" | awk '{$1=$1; print}')
  printf '%s|%s|%s|%s|%s\n' "${d##*/}" "$speed" "$width" "$max_speed" "$model"
done | paste -sd, -)"
printf 'wifi_radio=%s\n' "$(nmcli radio wifi 2>/dev/null)"
printf 'wireless_ifaces=%s\n' "$(for d in /sys/class/net/*; do
  [ -e "$d/wireless" -o -e "$d/phy80211" ] || continue
  ifname=${d##*/}
  ips=$(ip -4 -o addr show dev "$ifname" 2>/dev/null | awk '{sub(/\/.*/, "", $4); print $4}' | paste -sd/ -)
  printf '%s:%s\n' "$ifname" "$ips"
done | paste -sd, -)"
"""
HOST_FACTS_QUERY += r"""printf 'buddy=%s\n' "$(awk '{
  for (i = 5; i <= NF; i++) free[i - 5] += $i
  if (NF - 5 > top) top = NF - 5
} END {for (i = 0; i <= top; i++) printf "%s%s", free[i] + 0, (i < top ? "," : "")}' /proc/buddyinfo 2>/dev/null)"
printf 'page_kb=%s\n' "$(( $(getconf PAGESIZE) / 1024 ))"
printf 'gpu_apps=%s\n' "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c .)"
"""
# The kernel's NTP status word (adjtimex with no modes set only reads; STA_UNSYNC is bit 6
# of the int at byte 40 of struct timex) and the names of the hardware clock devices.
# The names are sysfs strings: nothing here reads a hardware clock.
HOST_FACTS_QUERY += r"""printf 'kernel_clock=%s|%s\n' "$(python3 -c 'import ctypes
b = ctypes.create_string_buffer(256)
print("" if ctypes.CDLL(None).adjtimex(b) < 0 else (int.from_bytes(b.raw[40:44], "little") >> 6) & 1)' 2>/dev/null)" "$(for r in /sys/class/rtc/rtc*; do
  [ -e "$r/name" ] && awk '{print $1}' "$r/name"
done | paste -sd, -)"
"""


def host_facts(output: str) -> dict[str, str]:
    facts = {}
    for line in output.splitlines():
        key, separator, value = line.partition("=")
        if separator:
            facts[key.strip()] = value.strip()
    return facts


def carveout_weights_enabled(cluster: dict) -> bool:
    flag = cluster.get("host", {}).get("display_carveout_weights")
    if isinstance(flag, bool):
        return flag
    return cluster.get("environment", {}).get("SPARK_DS41F_DISPLAY_CARVEOUT_WEIGHTS", "1") != "0"


def drm_carveout_enabled(cluster: dict) -> bool:
    """True when a legacy profile enables carve-out weights AND mounts /dev/dri/card0.

    Since spark-ds41f-1120 (vLLM patch 0821), display carve-out allocations go
    directly through NVIDIA RM on /dev/nvidiactl (exposed via --gpus=all) and
    no longer require /dev/dri/card0 or nvidia-drm dumb buffers.
    """
    if not carveout_weights_enabled(cluster):
        return False
    args = cluster.get("container", {}).get("docker_run_args", [])
    return any("/dev/dri/card0" in str(arg) for arg in args)


def modeset_problems(node_name: str, facts: dict[str, str],
                     *, carveout_weights: bool = True) -> list[str]:
    """Problems when nvidia-drm does not drive displays (kernel mode setting).

    Without it only the firmware framebuffer shows a console, and only for a
    display attached at boot: a monitor or KVM connected later stays dark.
    Legacy pre-1120 profiles that mount /dev/dri/card0 for DRM dumb-buffer
    carve-out weights also require mode setting and refuse to start without it.
    On 1120+ (RM /dev/nvidiactl carve-out) or when carve-out weights are off,
    modeset=N only affects an attached monitor after boot and is a warning.
    """
    value = facts.get("modeset", "")
    if value == "Y":
        return []
    if not value:
        return [
            Warn(
                f"{node_name}: nvidia-drm modeset is unreadable "
                "(/sys/module/nvidia_drm/parameters/modeset); doctor needs "
                "passwordless sudo -n to read it"
            )
        ]
    if not carveout_weights:
        return [
            Warn(
                f"{node_name}: nvidia-drm modeset is {value}, expected Y "
                "(a display attached after boot stays dark; serving does not use "
                "DRM dumb buffers for the display carve-out on this profile); run "
                "sudo apt purge nvidia-drm-options-modeset0 and reboot with the "
                "service stopped"
            )
        ]
    return [
        f"{node_name}: nvidia-drm modeset is {value}, expected Y "
        "(a display attached after boot stays dark and the display carve-out cannot "
        "be allocated); run sudo apt purge nvidia-drm-options-modeset0 and reboot "
        "with the service stopped"
    ]


def fbdev_problems(node_name: str, facts: dict[str, str]) -> list[str]:
    """Problems when nvidia-drm provides no framebuffer console (required).

    With fbdev off, a display attached to the node shows no text console. The
    console framebuffer takes 8 MiB of the display carve-out at 1920x1080,
    which the serving configuration leaves free.
    """
    value = facts.get("fbdev", "")
    if value == "Y":
        return []
    if not value:
        return [
            Warn(
                f"{node_name}: nvidia-drm fbdev is unreadable "
                "(/sys/module/nvidia_drm/parameters/fbdev); doctor needs "
                "passwordless sudo -n to read it"
            )
        ]
    return [
        f"{node_name}: nvidia-drm fbdev is {value}, expected Y "
        "(an attached display gets no text console); remove the nvidia-drm fbdev=0 "
        "option (grep -rn fbdev /etc/modprobe.d), run sudo update-initramfs -u, and "
        "reboot with the service stopped"
    ]


def drm_card_problems(node_name: str, facts: dict[str, str],
                      *, carveout_weights: bool = True) -> list[str]:
    """Problems when no DRM card belongs to the nvidia driver.

    Legacy pre-1120 profiles mount that card by its PCI path
    (/dev/dri/by-path/pci-000f:01:00.0-card) for DRM dumb-buffer carve-out
    allocations and fail without it. On 1120+ (RM /dev/nvidiactl carve-out) or
    when carve-out weights are off, a missing nvidia DRM card only affects an
    attached display and is a warning.
    """
    if facts.get("drm_card"):
        return []
    if not carveout_weights:
        return [
            Warn(
                f"{node_name}: no DRM card belongs to the nvidia driver "
                "(an attached display may stay dark; serving does not use "
                "/dev/dri/card0 on this profile); check that nvidia-drm is loaded "
                "with modeset=Y (ls -l /dev/dri/by-path)"
            )
        ]
    return [
        f"{node_name}: no DRM card belongs to the nvidia driver, so the display "
        "carve-out cannot be allocated; check that nvidia-drm is loaded with "
        "modeset=Y (ls -l /dev/dri/by-path)"
    ]


def drm_master_problems(node_name: str, facts: dict[str, str]) -> list[str]:
    """Problems when a userspace process holds DRM master.

    The kernel's framebuffer console stops drawing while a userspace master
    exists. The serving worker closes its DRM file right after importing the
    display carve-out, so nothing should hold master on these headless nodes.
    """
    value = facts.get("drm_masters", "unreadable")
    if not value:
        return []
    if value == "unreadable":
        return [
            Warn(
                f"{node_name}: cannot read the DRM clients "
                "(/sys/kernel/debug/dri/<card>/clients)"
            )
        ]
    return [
        f"{node_name}: {value} holds DRM master, so the text console cannot draw; stop "
        "or restart that process (the serving worker releases the device right after "
        "startup)"
    ]


def console_mode_problems(node_name: str, facts: dict[str, str]) -> list[str]:
    """Warnings when the active virtual console is in graphics mode.

    The boot splash can leave it there after Plymouth quits; the kernel then
    draws no text on an attached display although fbcon is available. Serving
    does not depend on the text console.
    """
    console, _, mode = facts.get("console", "").partition(":")
    if mode == "0":
        return []
    if mode == "1":
        return [
            Warn(
                f"{node_name}: the active console ({console}) is in graphics mode, so an "
                "attached display shows no text; run scripts/host-recovery apply on the node "
                "(it switches the console to text mode now and removes splash from later boots)"
            )
        ]
    return [Warn(f"{node_name}: cannot read the active console mode")]


def splash_problems(node_name: str, facts: dict[str, str]) -> list[str]:
    """Warnings when the kernel boots with the Plymouth splash.

    Latent until the next boot: console_mode_problems reports a console that
    is in graphics mode now.

    Plymouth leaves the active console in graphics mode after it quits, so an
    attached display shows no text console after a boot. host-recovery
    installs /etc/default/grub.d/zz-spark-console.cfg, which drops splash from
    the command line that dgxstation-grub's menu.cfg sets.
    """
    if facts.get("cmdline_splash", "0") == "0":
        return []
    if facts.get("grub_splash") == "0":
        return [
            Warn(
                f"{node_name}: booted with splash, but the boot configuration omits it "
                "now; reboot with the service stopped to apply"
            )
        ]
    return [
        Warn(
            f"{node_name}: the kernel command line has splash, which leaves the console "
            "in graphics mode after boot; run scripts/host-recovery apply on the node (it "
            "installs /etc/default/grub.d/zz-spark-console.cfg and runs update-grub), "
            "then reboot with the service stopped"
        )
    ]


def idle_service_warnings(node_name: str, facts: dict[str, str]) -> list[str]:
    """Warnings when desktop services run on a headless inference node.

    Bluetooth, CUPS, cups-browsed and snapd (every installed snap is a desktop
    application) each hold memory on every node, up to about 50 MiB, and
    cups-browsed listens on the network. fwupd's daily refresh timer keeps its
    daemon resident; fwupdmgr starts the daemon on demand without it. NVIDIA's
    DGX Dashboard runs periodic update checks (spark-ota-check) that peak near
    850 MiB and wake fwupd and PackageKit.
    host-recovery disables them. These are warnings: they cost a little memory
    and do not fail doctor or block a benchmark.
    """
    units = [unit for unit in facts.get("idle_services", "").split(",") if unit]
    if not units:
        return []
    return [
        Warn(
            f"{node_name}: {', '.join(units)} enabled or running, though unused on a "
            f"headless inference node; run sudo systemctl disable --now "
            f"{' '.join(units)} (scripts/host-recovery apply does the same)"
        )
    ]


NVME_COALESCING_FIX = (
    "sudo systemctl mask --now nvidia-nvme-interrupt-coalescing.service && "
    "sudo /usr/bin/nvidia-nvme-interrupt-coalescing.sh disable"
)


# APST may put an idle drive to sleep, but not on the Engram reader's critical path:
# no state with this exit latency (us) or more before this much idle (ms).
NVME_APST_LIMITS = ((5000, 1000), (20000, 30000))
NVME_APST_FIX = (
    "set nvme_core apst_primary_timeout_ms=2000 and apst_secondary_timeout_ms=60000: now "
    "with echo 2000 | sudo tee /sys/module/nvme_core/parameters/apst_primary_timeout_ms, "
    "echo 60000 | sudo tee /sys/module/nvme_core/parameters/apst_secondary_timeout_ms "
    "and rewriting each controller's power/pm_qos_latency_tolerance_us to re-arm APST; "
    "at boot with 'options nvme_core apst_primary_timeout_ms=2000 "
    "apst_secondary_timeout_ms=60000' in /etc/modprobe.d/nvme-apst.conf and "
    "sudo update-initramfs -u"
)


def nvme_apst_warnings(node_name: str, facts: dict[str, str]) -> list[str]:
    """NVMe autonomous power state transitions (APST, feature 0x0c) that sleep too soon.

    With the kernel's defaults (apst_primary_timeout_ms=100) the fleet's drives enter
    PS3 (11 ms exit latency) after 100 ms idle and PS4 (46 ms) 2 s later. The Engram
    reader's first read after a pause then waits for the drive to wake: on TP3 at
    eight streams, whose steps exceed 100 ms, the GPU waited 1.5 s for Engram rows
    in a 62 s run and throughput was 3% lower than with the drive kept awake
    (experiments/2026-10-16-r6p). Each controller's chain of transitions from PS0
    must reach no state of NVME_APST_LIMITS' exit latency before its idle time.
    These are warnings: a sleeping drive costs latency, not correctness.
    """
    warnings = []
    for entry in filter(None, facts.get("nvme_apst", "").split(",")):
        # controller|en=<0|1>|<state>><target>@<idle ms> ...|<state>:<exit us> ...
        controller, enabled, chain, exits = (entry.split("|") + ["", "", ""])[:4]
        enabled = enabled.removeprefix("en=")
        exit_us = {}
        for item in exits.split():
            state, _, latency = item.partition(":")
            if state.isdigit() and latency.isdigit():
                exit_us[int(state)] = int(latency)
        if enabled not in ("0", "1") or not exit_us:
            warnings.append(Warn(
                f"{node_name}: cannot read NVMe APST on {controller} (nvme get-feature -f 0x0c "
                "and nvme id-ctrl need passwordless sudo and nvme-cli)"
            ))
            continue
        if enabled == "0":
            continue
        transitions = {}
        for item in chain.split():
            source, _, rest = item.partition(">")
            target, _, idle = rest.partition("@")
            if source.isdigit() and target.isdigit() and idle.isdigit() and int(idle) > 0:
                transitions[int(source)] = (int(target), int(idle))
        state, idle, seen = 0, 0, {0}
        while state in transitions:
            target, wait = transitions[state]
            state, idle = target, idle + wait
            if state in seen:
                break
            seen.add(state)
            latency = exit_us.get(state, 0)
            for limit_us, limit_ms in NVME_APST_LIMITS:
                if latency >= limit_us and idle < limit_ms:
                    warnings.append(Warn(
                        f"{node_name}: {controller} sleeps in PS{state} ({latency / 1000:g} ms "
                        f"to wake) after {idle} ms idle, and the Engram reader's first read "
                        f"after a pause waits for it (no state of {limit_us / 1000:g} ms or "
                        f"more before {limit_ms} ms idle); {NVME_APST_FIX}"
                    ))
                    break
    return warnings


def nvme_coalescing_warnings(node_name: str, facts: dict[str, str]) -> list[str]:
    """NVMe interrupt coalescing (feature 0x08), which this site keeps off.

    DGX OS's nvidia-nvme-interrupt-coalescing.service sets it to 0x107 at every
    boot: one interrupt per 8 completions or 100 us. Engram's disk rows are
    small direct reads, and a lone read then waits for the timer. The drives
    default to 0 (off) and cannot save the feature, so masking the service and
    running its disable action keeps it off across boots. These are warnings:
    coalescing costs read latency, not correctness.
    """
    values = {}
    for entry in filter(None, facts.get("nvme_coalescing", "").split(",")):
        controller, _, value = entry.partition(":")
        values[controller] = value.strip()
    if not values:
        return []
    warnings = []
    unreadable = sorted(c for c, v in values.items() if not v)
    if unreadable:
        warnings.append(Warn(
            f"{node_name}: cannot read NVMe interrupt coalescing on {', '.join(unreadable)} "
            "(nvme get-feature -f 8 needs passwordless sudo and nvme-cli)"
        ))
    enabled = sorted(f"{c}={v}" for c, v in values.items() if v and int(v, 16) != 0)
    if enabled:
        warnings.append(Warn(
            f"{node_name}: NVMe interrupt coalescing is on ({', '.join(enabled)}), "
            f"but this site keeps it off; run {NVME_COALESCING_FIX}"
        ))
    service = facts.get("nvme_coalescing_service", "")
    if service not in ("masked", "masked-runtime", "not-found", ""):
        warnings.append(Warn(
            f"{node_name}: nvidia-nvme-interrupt-coalescing.service is {service} and turns "
            f"coalescing back on at the next boot; run {NVME_COALESCING_FIX}"
        ))
    return warnings


NVME_PCIE_EXPECTED_GTS = 32.0
NVME_PCIE_EXPECTED_WIDTH = 4
_PCIE_LINK_SPEED_RE = re.compile(r"(\d+(?:\.\d+)?)\s*GT/s", re.IGNORECASE)
_PCIE_GENERATIONS = (
    (64.0, "PCIe Gen6"),
    (32.0, "PCIe Gen5"),
    (16.0, "PCIe Gen4"),
    (8.0, "PCIe Gen3"),
    (5.0, "PCIe Gen2"),
    (2.5, "PCIe Gen1"),
)


def _parse_pcie_speed_gts(raw: str) -> float | None:
    match = _PCIE_LINK_SPEED_RE.search(raw or "")
    if not match:
        return None
    speed = float(match.group(1))
    return speed if speed > 0 else None


def _pcie_gen_label(speed_gts: float) -> str:
    for threshold, label in _PCIE_GENERATIONS:
        if speed_gts >= threshold:
            return label
    return f"PCIe {speed_gts:.1f} GT/s"


def nvme_pcie_link_warnings(node_name: str, facts: dict[str, str]) -> list[str]:
    """Warn when an NVMe controller runs below PCIe Gen5 x4 (32.0 GT/s x4).

    The GB10 M.2 NVMe slot supports PCIe Gen5 x4, while some stock drives link
    at PCIe Gen4 (16.0 GT/s) or slower. A slower PCIe link reduces throughput
    and increases tail latency for model loading, disk-resident Engram reads,
    and TP1/TP2 expert/vision offloading. This is a warning: Gen4 and slower
    drives still serve normally.
    """
    warnings: list[str] = []
    for entry in filter(None, facts.get("nvme_pcie_link", "").split(",")):
        # controller|current_link_speed|current_link_width|max_link_speed|model
        controller, raw_speed, raw_width, raw_max_speed, model = (entry.split("|") + ["", "", "", ""])[:5]
        controller = controller.strip()
        if not controller:
            continue
        speed_gts = _parse_pcie_speed_gts(raw_speed)
        if speed_gts is None:
            continue
        raw_width = raw_width.strip()
        width = int(raw_width) if raw_width.isdigit() else None
        if width in (0, 255):
            width = None
        max_speed_gts = _parse_pcie_speed_gts(raw_max_speed)
        model = model.strip()
        device = f"{controller} ({model})" if model else controller
        link_detail = f"{speed_gts:.1f} GT/s" + (f" x{width}" if width else "")
        expected = f"PCIe Gen5 ({NVME_PCIE_EXPECTED_GTS:.1f} GT/s x{NVME_PCIE_EXPECTED_WIDTH})"
        impact = (
            "model loading, disk-resident Engram reads, and TP1/TP2 expert/vision "
            "offloading will run slower (serving still works)"
        )
        if speed_gts < NVME_PCIE_EXPECTED_GTS:
            if max_speed_gts is not None and max_speed_gts < NVME_PCIE_EXPECTED_GTS:
                hint = (
                    f"drive max is {_pcie_gen_label(max_speed_gts)} ({max_speed_gts:.1f} GT/s); "
                    "upgrading to a PCIe Gen5 x4 NVMe drive restores full slot bandwidth"
                )
            elif max_speed_gts is not None and max_speed_gts >= NVME_PCIE_EXPECTED_GTS:
                hint = (
                    f"drive supports {_pcie_gen_label(max_speed_gts)} ({max_speed_gts:.1f} GT/s) "
                    "but trained down; check PCIe link negotiation, power state, and drive seating"
                )
            else:
                hint = (
                    "check whether the installed NVMe drive supports PCIe Gen5 x4 "
                    "and is properly seated"
                )
            warnings.append(Warn(
                f"{node_name}: {device} is linked at {_pcie_gen_label(speed_gts)} ({link_detail}), "
                f"below {expected}: {impact}; {hint}"
            ))
        elif width is not None and width < NVME_PCIE_EXPECTED_WIDTH:
            warnings.append(Warn(
                f"{node_name}: {device} is linked at {_pcie_gen_label(speed_gts)} ({link_detail}), "
                f"narrower than {expected}: {impact}; check PCIe lane negotiation and drive seating"
            ))
    return warnings


def model_loop_device_query(host_dir: str) -> str:
    """Return a shell command reporting the backing block source and loop DIO flag for ``host_dir``."""
    quoted = shlex.quote(host_dir)
    return (
        f"src=$(findmnt -n -o SOURCE -T {quoted} 2>/dev/null || df -P {quoted} 2>/dev/null | awk 'NR==2 {{print $1}}')\n"
        'dio=""\n'
        'case "$src" in\n'
        '  /dev/loop*) blk=${src#/dev/}; blk=${blk%%p*}; dio=$(cat "/sys/block/$blk/loop/dio" 2>/dev/null || true) ;;\n'
        'esac\n'
        'printf \'source=%s|dio=%s\\n\' "$src" "$dio"\n'
    )


def model_loop_device_warnings(node_name: str, host_dir: str, probe_stdout: str) -> list[str]:
    """Warn when ``model.host_dir`` resides on a ``/dev/loop*`` device (#1458).

    Loop-mounted ext4 images serialize or buffer ``O_DIRECT`` ``io_uring`` reads
    through the host page cache (especially without ``LO_FLAGS_DIRECT_IO``),
    raising tail latency for Disk Engram and TP1/TP2 expert offloading.
    """
    source = ""
    dio = ""
    for line in (probe_stdout or "").splitlines():
        if line.startswith("source="):
            for part in line.split("|"):
                if part.startswith("source="):
                    source = part.removeprefix("source=").strip()
                elif part.startswith("dio="):
                    dio = part.removeprefix("dio=").strip()
            break
    if not source.startswith("/dev/loop"):
        return []
    dio_note = (
        " without LO_FLAGS_DIRECT_IO"
        if dio == "0"
        else (" (LO_FLAGS_DIRECT_IO=1)" if dio == "1" else "")
    )
    return [
        Warn(
            f"{node_name}: model.host_dir ({host_dir}) is mounted on loop device "
            f"{source}{dio_note}; native ext4/XFS on NVMe is strongly recommended "
            "for O_DIRECT io_uring workloads (Disk Engram and expert/KV offloading)"
        )
    ]


HARDWARE_CLOCK_FIX = "sudo scripts/configure-time-sync"


def hardware_clock_write_warnings(node_name: str, facts: dict[str, str]) -> list[str]:
    """The kernel's periodic hardware clock write, which this site keeps off.

    While an NTP daemon reports the clock synchronised (STA_UNSYNC clear), the kernel
    copies the system time into the hardware clock (CONFIG_RTC_SYSTOHC): once just
    after the first sync of a boot, then every 11 minutes. On a GB10 that write is an
    embedded-controller command (UEFI SetTime, EC 05 02) on the same mailbox the fan
    and thermal traffic uses, with no lock between the two. A collision can stop the
    controller publishing the SoC's power limits, and the GPU then runs at about
    600 MHz until AC power is removed: the GB10 clock latch (docs/recovery.md).
    systemd-timesyncd, the DGX OS default, always arms the write; chrony without
    rtcsync keeps the time and leaves STA_UNSYNC set. A node with no hardware clock
    device has nothing to write. This is a warning: the write is a risk at every
    sync, not a fault now.
    """
    value = facts.get("kernel_clock")
    if value is None:
        return []
    unsync, _, devices = value.partition("|")
    if not devices:
        return []
    if unsync not in ("0", "1"):
        return [Warn(f"{node_name}: cannot read the kernel's NTP status (adjtimex through python3)")]
    if unsync == "1":
        return []
    return [Warn(
        f"{node_name}: the kernel writes the hardware clock ({devices}) at every NTP sync and "
        "every 11 minutes after; on a GB10 that write can collide with fan and thermal "
        "traffic in the embedded controller and latch the GPU clock until AC power is "
        f"removed (docs/recovery.md); run {HARDWARE_CLOCK_FIX}"
    )]


def wireless_warnings(
    node_name: str,
    facts: dict[str, str],
    node: dict | None = None,
    env: dict[str, str] | None = None,
) -> list[str]:
    """Warnings when the onboard Wi-Fi radio is enabled or carries control traffic."""
    warnings = []
    if facts.get("wifi_radio") == "enabled":
        warnings.append(
            Warn(
                f"{node_name}: Wi-Fi radio is enabled; run nmcli radio wifi off "
                "to keep the management port off wireless"
            )
        )
    wireless: dict[str, set[str]] = {}
    for entry in filter(None, facts.get("wireless_ifaces", "").split(",")):
        ifname, _, ips = entry.partition(":")
        if ifname:
            wireless[ifname] = {ip for ip in ips.split("/") if ip}
    if wireless and (node or env):
        ctrl_ip = (node or {}).get("control_ip") or (node or {}).get("management_ip")
        sock_ifaces = {
            iface.strip()
            for key in ("GLOO_SOCKET_IFNAME", "NCCL_SOCKET_IFNAME", "TP_SOCKET_IFNAME")
            for iface in (env or {}).get(key, "").split(",")
            if iface.strip() and not iface.strip().startswith("^")
        }
        if not sock_ifaces and (node or {}).get("management_interface"):
            sock_ifaces.add(str(node["management_interface"]))
        hit_ifaces = sorted(
            ifname
            for ifname, ips in wireless.items()
            if ifname in sock_ifaces or (ctrl_ip and ctrl_ip in ips)
        )
        if hit_ifaces:
            warnings.append(
                Warn(
                    f"{node_name}: control plane uses wireless interface {', '.join(hit_ifaces)}; "
                    "move master_addr / VLLM_HOST_IP (control_ip) and *_SOCKET_IFNAME onto wired "
                    "or ConnectX-7 links and run nmcli radio wifi off (#712)"
                )
            )
    return warnings


def lldp_cabled(cluster: dict, nodes: dict) -> bool:
    """Whether sparknet reads this profile's cables over LLDP: two or more nodes cabled
    to each other. It reads a switched fabric's rails from sysfs instead."""
    return len(nodes["nodes"]) > 1 and not topology.switched(topology.transport(cluster))


def lldpd_warnings(node_name: str, facts: dict[str, str], cabled: bool = True) -> list[str]:
    """A warning when a directly cabled node does not run lldpd.

    Nothing that serves reads LLDP. ``sparknet topology discover`` does: it asks
    each node's lldpd which port every cable ends on, and writes the node map and
    the netplan addresses from the answer. Without the daemon it finds no cables.
    """
    if not cabled or facts.get("lldpd") in (None, "active"):
        return []
    return [
        Warn(
            f"{node_name}: lldpd is not running ({facts['lldpd'] or 'not installed'}), so "
            "sparknet topology discover cannot read this node's cables: it reports every port as "
            "unresolved and cannot write the node map or the netplan addresses, which you then "
            "write by hand, and a later recabling is not detected. Serving, the launch preflight "
            "and bench do not use it. To install: sudo apt install lldpd (docs/setup.md, section 3)"
        )
    ]


FAN_CONTROL_VERSION = "0.1.5"
# The driver logs under its own name, with hyphens; the module's name has underscores.
FAN_CONTROL_REFUSAL_LOG = "sudo dmesg | grep -i dgx-ec"
FAN_CONTROL_UPGRADE = ("https://github.com/christopherowen/dgx-spark-fan-control/blob/"
                       f"v{FAN_CONTROL_VERSION}/docs/maintenance.md")


def fan_control_problems(node_name: str, facts: dict[str, str],
                         fan_control: bool = True) -> list[str]:
    """The first missing layer of the DGX Spark additive fan-floor control.

    Each layer needs the one before it: the signed DKMS module for the running
    kernel, the loaded module and its dgx_ec_fan_floor cooling device. Those are
    what bench and kernel-lab cooling use to select the maximum floor.

    The dgx-fan-control service must be installed too: bench runs its
    performance curve while it measures, so every benchmark uses the same fan
    policy. Whether the service also runs while serving is the site's choice,
    so only its installation is checked.
    """
    if not fan_control:
        return []
    kernel = facts.get("kernel") or "the running kernel"
    if "installed" not in facts.get("fan_dkms", ""):
        return [
            Warn(
                f"{node_name}: DKMS dgx-spark-fan-control is not installed for {kernel}; "
                "serving does not need it, bench does; run "
                f"sudo dkms autoinstall -k {facts.get('kernel') or '$(uname -r)'}"
            )
        ]
    installed = facts["fan_dkms"].split(",", 1)[0].rpartition("/")[2]
    if installed != FAN_CONTROL_VERSION:
        return [
            Warn(
                f"{node_name}: DKMS dgx-spark-fan-control is {installed} for {kernel}, and this recipe "
                f"uses {FAN_CONTROL_VERSION}; upgrade with scripts/install-fan-control between jobs "
                f"({FAN_CONTROL_UPGRADE})"
            )
        ]
    if facts.get("fan_module") != "1":
        return [
            Warn(
                f"{node_name}: dgx_ec_fan_control is not loaded; serving does not need it, "
                "bench does; run sudo modprobe dgx_ec_fan_control (if it is refused, check "
                "that the fleet signing key is enrolled with mokutil --list-enrolled)"
            )
        ]
    if facts.get("fan_cooling_device") != "1":
        return [
            Warn(
                f"{node_name}: dgx_ec_fan_control is loaded, but the driver refused this unit at probe "
                "and registered no dgx_ec_fan_floor cooling device. It binds only where the EC answers "
                "as the firmware it was validated on does; the kernel log names the check that failed "
                f"({FAN_CONTROL_REFUSAL_LOG}). Installing it again does not change that. Serving does "
                "not need fan control and bench cools without it: to run this site without it, set "
                "host.fan_control to false under set in config/site.json"
            )
        ]
    if facts.get("fan_service") == "absent":
        return [
            Warn(
                f"{node_name}: dgx-fan-control.service is not installed, and bench runs its "
                "performance curve while measuring; from a dgx-spark-fan-control checkout run "
                "sudo install -D -m 0644 systemd/dgx-fan-control.service "
                "/etc/systemd/system/dgx-fan-control.service && sudo systemctl daemon-reload "
                "(enabling it for serving is optional)"
            )
        ]
    return []


def roce_hcas(cluster_or_node: dict, node: dict | None = None) -> list[str]:
    """The node's cable HCAs."""
    if node is None:
        target = cluster_or_node
        if "roce_hcas" in target and "roce_peer_hcas" not in target:
            return sorted(target["roce_hcas"])
        return sorted({hca for peers in target.get("roce_peer_hcas", {}).values() for hca in peers})
    return sorted(topology.hcas(cluster_or_node, node))


def roce_gid_setting(cluster: dict, node: dict) -> tuple[int, list[str]]:
    """The GID index sparknet and NCCL are configured to use, and the node's HCAs."""
    env = expected_environment(cluster, node)
    key = "SPARKNET_ROCE_GID_INDEX" if topology.is_sparknet(topology.transport(cluster)) else "NCCL_IB_GID_INDEX"
    index = int(env.get(key) or env.get("NCCL_IB_GID_INDEX") or 3)
    return index, sorted(topology.hcas(cluster, node))


def roce_gid_pins(cluster: dict, node: dict) -> dict[int, list[str]]:
    """GID slots a library of this configuration is fixed to, and the settings that fix each.

    Empty when the configuration finds GIDs by address (``topology.gid_pinned``):
    NCCL with NCCL_IB_GID_INDEX unset and sparknet 0.5.0. A configuration of an
    earlier sparknet pins NCCL_IB_GID_INDEX and SPARKNET_ROCE_GID_INDEX, per node
    through ``roce_gid_index``.
    """
    env = expected_environment(cluster, node)
    pins: dict[int, list[str]] = {}
    for key in ("SPARKNET_ROCE_GID_INDEX", "NCCL_IB_GID_INDEX"):
        if env.get(key):
            pins.setdefault(int(env[key]), []).append(key)
    return pins


def roce_gid_query(hcas: list[str]) -> str:
    """Every populated GID slot of each HCA as `hca index type gid ndev`."""
    return (
        f"for d in {' '.join(shlex.quote(hca) for hca in hcas)}; do "
        'p=/sys/class/infiniband/$d/ports/1; '
        '[ -d $p ] || { echo "$d missing"; continue; }; '
        'for g in $p/gids/*; do i=${g##*/}; '
        't=$(cat $p/gid_attrs/types/$i 2>/dev/null | tr -d " "); [ -n "$t" ] || continue; '
        'echo "$d $i $t $(cat $g) $(cat $p/gid_attrs/ndevs/$i 2>/dev/null)"; done; done'
    )


def roce_gid_findings(cluster: dict, node: dict, output: str,
                      hcas: list[str] | None = None) -> list[str]:
    """The node's RoCE GIDs (``roce_gid_query`` output) against what its libraries will select.

    Every cable HCA must carry exactly one IPv4 RoCE v2 GID, in its cable's
    subnet, at any index; a slot a library is still fixed to must hold it.
    """
    if hcas is None:
        hcas = roce_hcas(cluster, node)
    if not hcas:
        return []
    missing = {line.split()[0] for line in output.splitlines() if line.split()[1:] == ["missing"]}
    problems = [f"{node['name']}: RDMA device {hca} is missing" for hca in hcas if hca in missing]
    problems += topology.gid_subnet_problems(node, output)
    for index, settings in sorted(roce_gid_pins(cluster, node).items()):
        problems += roce_gid_problems(node["name"], index, [h for h in hcas if h not in missing], output, settings)
    return problems


def roce_gid_problems(node_name: str, index: int, hcas: list[str], output: str,
                      pinned_by: list[str] | None = None) -> list[str]:
    """Problems when an HCA's fixed GID slot is not its IPv4 RoCE v2 address.

    Only a library fixed to one slot needs this (``roce_gid_pins``). The kernel
    files a re-added address in the lowest free slot, so a link flap while RDMA
    resources still hold the old entry moves the IPv4 RoCE v2 GID (dgx3 moved
    from 3 to 4 when its peers rebooted under a starting service), and a
    library fixed to the old slot then fails (NCCL with an unhandled system
    error).
    """
    slots: dict[str, dict[int, tuple[str, str, str]]] = {hca: {} for hca in hcas}
    for line in output.splitlines():
        fields = line.split()
        if len(fields) == 2 and fields[1] == "missing" and fields[0] in slots:
            slots.pop(fields[0])
        elif len(fields) >= 4 and fields[0] in slots and fields[1].isdigit():
            ndev = fields[4] if len(fields) > 4 else ""
            slots[fields[0]][int(fields[1])] = (fields[2], fields[3], ndev)
    problems = []
    for hca in hcas:
        if hca not in slots:
            problems.append(f"{node_name}: RDMA device {hca} is missing")
            continue
        entries = slots[hca]
        kind, gid, _ = entries.get(index, ("", "", ""))
        if kind == "RoCEv2" and gid.startswith("0000:0000:0000:0000:0000:ffff:"):
            continue
        found = [
            (slot, ndev) for slot, (slot_kind, slot_gid, ndev) in sorted(entries.items())
            if slot_kind == "RoCEv2" and slot_gid.startswith("0000:0000:0000:0000:0000:ffff:")
        ]
        where = (
            f"its IPv4 RoCE v2 GID is at index {found[0][0]}; re-activate {found[0][1]} "
            "with nmcli while nothing uses RDMA"
            if found else "it has no IPv4 RoCE v2 GID"
        )
        pinned = f" (fixed by {', '.join(pinned_by)})" if pinned_by else ""
        problems.append(
            f"{node_name}: {hca} GID index {index}{pinned} is "
            f"{kind + ' ' + gid if kind else 'empty'}; {where}"
        )
    return problems


# Free memory by block size (/proc/buddyinfo). A freshly booted GB10 has almost all of
# its free memory in the largest blocks (dgx4, 2026-11-18: 233 of 512 MiB, 96% of 124
# GiB); after ten days of engine boots dgx1..dgx4 had none there. Memory taken from such
# a node as it comes (a kernel-lab bundle, the read probe below) read 7 to 9% slower. The
# engine is mostly spared: its loader soaks the small fragments first and places the
# weights in blocks of 2 MiB or more, and a rebooted node's rank was 2% faster in two
# kernels, at most 0.6% of a single-stream step (experiments/2026-11-17-c1-floor-now).
# The share below which this warns is between the two states measured, not a measured
# threshold, and it does not predict the read rate: two hours and an image build after
# its reboot dgx4 still had most of its free memory in 512 MiB blocks and read 238 to 245.
MEMORY_BLOCKS_MIN_SHARE = 0.5
MEMORY_BLOCKS_MIN_FREE_GIB = 32.0

# The plain read of experiments/2026-10-26-c1-100tps's expert-rate bundle: torch.sum
# over cold 220 MiB FP32 buffers, the L2 flushed before each replay. A freshly booted
# GB10 reads 249 to 254 GB/s; the nodes up ten days read 229 to 237, and dgx4 two hours
# and an image build after its reboot 238 to 245. It is the rate of memory taken now, as
# it comes: what a kernel-lab timing on this node will see, not what a running engine
# has (see above).
STREAM_RATE_MIN_GBS = 245.0
STREAM_RATE_PROBE = r"""
import json, statistics, torch
MIB, COUNT, REPEATS = 220, 8, 7
flush = torch.empty(64 << 20, dtype=torch.uint8, device="cuda")
buffers = [torch.ones((MIB << 20) // 4, dtype=torch.float32, device="cuda") for _ in range(COUNT)]
sums = [torch.empty((), dtype=torch.float32, device="cuda") for _ in buffers]
side = torch.cuda.Stream()
side.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(side):
    for buffer, out in list(zip(buffers, sums))[:2]:
        torch.sum(buffer, dim=0, out=out)
torch.cuda.current_stream().wait_stream(side)
torch.cuda.synchronize()
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    for buffer, out in zip(buffers, sums):
        torch.sum(buffer, dim=0, out=out)
samples = []
for _ in range(REPEATS):
    flush.zero_()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    graph.replay()
    end.record()
    torch.cuda.synchronize()
    samples.append(start.elapsed_time(end) * 1e3 / COUNT)
print(json.dumps({"stream_gbs": round((MIB << 20) / statistics.median(samples) / 1e3, 1)}))
"""


def free_memory_blocks(facts: dict[str, str]) -> tuple[float, float, int] | None:
    """(GiB free in the buddy allocator, the share of it in the largest block size, that
    size in MiB), from the node's free blocks by order; None when they cannot be read."""
    try:
        counts = [int(count) for count in facts.get("buddy", "").split(",")]
        page_kb = int(facts.get("page_kb", ""))
    except ValueError:
        return None
    sizes = [count * page_kb * (1 << order) for order, count in enumerate(counts)]
    if page_kb <= 0 or not sum(sizes):
        return None
    return sum(sizes) / 2**20, sizes[-1] / sum(sizes), page_kb * (1 << (len(counts) - 1)) // 1024


def memory_block_warnings(node_name: str, facts: dict[str, str]) -> list[str]:
    """Warn when an idle node's free memory is no longer in its largest blocks.

    A node whose GPU a process holds is not judged: its free memory is what the engine
    left. ``cluster start`` drops caches and compacts before a launch
    (``host.defragment_before_start``), which does not rebuild blocks that kernel
    allocations have split; a reboot does. The warning is about timings taken on the
    node, not a reason to reboot a serving node: the engine's loader places its weights
    in blocks of 2 MiB or more either way.
    """
    if facts.get("gpu_apps", "0") not in ("", "0"):
        return []
    blocks = free_memory_blocks(facts)
    if blocks is None:
        return [Warn(f"{node_name}: cannot read free memory by block size (/proc/buddyinfo)")]
    free_gib, share, block_mib = blocks
    if free_gib < MEMORY_BLOCKS_MIN_FREE_GIB or share >= MEMORY_BLOCKS_MIN_SHARE:
        return []
    return [
        Warn(
            f"{node_name}: {share:.0%} of the {free_gib:.0f} GiB free is in {block_mib} MiB blocks, "
            "the largest (a 64 KiB node after a boot: 96% in 512 MiB blocks). Kernel-lab timings "
            "on such nodes read memory 7 to 9% slower; the engine lost at most 0.6% of a step "
            "(experiments/2026-11-17-c1-floor-now). Measure the node with doctor --live "
            "--stream-rate; a reboot restores the blocks until the memory is used again"
        )
    ]


def stream_rate_script(image: str) -> str:
    """The node's command for the read probe: nothing when a process holds the GPU or the
    kernel lab's GPU lock is taken, else one container of ``image`` for about a second of
    GPU time."""
    return "\n".join((
        'if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]; then',
        "  echo '{\"skipped\": \"a process holds the GPU\"}'; exit 0",
        "fi",
        "exec 9>>/tmp/spark-lab-gpu.lock",
        "if ! flock -n 9; then echo '{\"skipped\": \"the kernel lab holds the GPU lock\"}'; exit 0; fi",
        f"docker run --rm --gpus all --ipc=host --entrypoint python3 {shlex.quote(image)} -c {shlex.quote(STREAM_RATE_PROBE)}",
    ))


def stream_rate_findings(node_name: str, output: str, stderr: str = "") -> tuple[str, list[str]]:
    """(the line to print, warnings) for one node's probe output."""
    record = None
    for line in reversed(output.splitlines()):
        if line.startswith("{"):
            try:
                record = json.loads(line)
            except ValueError:
                continue
            break
    if not isinstance(record, dict) or not ({"stream_gbs", "skipped"} & set(record)):
        lines = [line.strip() for line in (stderr or output).splitlines() if line.strip()]
        detail = next((line for line in lines if "rror" in line), lines[-1] if lines else "no output")
        return f"{node_name}: memory read not measured", [
            Warn(f"{node_name}: the memory read probe failed ({detail[:160]})")
        ]
    if "skipped" in record:
        return f"{node_name}: memory read not measured ({record['skipped']})", []
    rate = float(record["stream_gbs"])
    line = f"{node_name}: memory reads at {rate:.1f} GB/s"
    if rate >= STREAM_RATE_MIN_GBS:
        return line, []
    return line, [
        Warn(
            f"{node_name}: memory reads at {rate:.1f} GB/s, below {STREAM_RATE_MIN_GBS:.0f} "
            "(a freshly booted GB10 reads 249 to 254): kernel-lab timings here will read low "
            "against a fresh node's; the engine is mostly spared (experiments/2026-11-17-c1-floor-now)"
        )
    ]


def stream_rates(cluster: dict, nodes: dict) -> tuple[list[str], list[str]]:
    """Each node's read probe, run at once: (lines to print, warnings)."""
    script = stream_rate_script(cluster["container"]["image"])

    def probe(node: dict) -> tuple[str, list[str]]:
        result = remote_shell(nodes, node, script)
        return stream_rate_findings(node["name"], result.stdout, result.stderr)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(nodes["nodes"])) as pool:
        results = list(pool.map(probe, nodes["nodes"]))
    return [line for line, _ in results], [warning for _, warnings in results for warning in warnings]


LATCHED_CLOCK_MHZ = 1000


def clock_latch_problems(node_name: str, facts: dict[str, str], serving: bool) -> list[str]:
    """Problems when a serving GB10 GPU is held far below its normal clock.

    With the service running, a healthy GB10 stays in P0 at about 2,400 MHz
    even between requests. The known GB10 clock latch holds it at about
    500-720 MHz and 10-14 W with no throttle reason; nvidia-smi -lgc and a warm
    reboot do not clear it, removing AC power does (docs/recovery.md).
    """
    if not serving:
        return []
    clock, _, power = facts.get("gpu", "").partition(",")
    try:
        clock_mhz = float(clock)
    except ValueError:
        return [Warn(f"{node_name}: cannot read the GPU clock")]
    if clock_mhz >= LATCHED_CLOCK_MHZ:
        return []
    return [
        f"{node_name}: GPU clock is {clock_mhz:.0f} MHz at {power.strip() or '?'} W while serving; "
        "the GB10 clock latch holds it there until AC power is removed (docs/recovery.md)"
    ]


def node_kernel_inventory(nodes: dict, node: dict, policy: dict) -> dict:
    query = shlex.join(["sudo", "-n", "python3", "-c",
                        (ROOT / "scripts/kernel_readiness.py").read_text(), json.dumps(policy)])
    result = remote_shell(nodes, node, query)
    try:
        inventory = json.loads(result.stdout)
        if result.returncode or not isinstance(inventory, dict):
            raise ValueError(result.stderr.strip() or "kernel inventory failed")
        return inventory
    except (ValueError, TypeError) as error:
        return {"errors": [str(error)]}


def kernel_policy_path(cluster: dict) -> Path:
    relative = Path(cluster.get("host", {}).get("kernel_policy", "config/kernel-trial.json"))
    path = (ROOT / relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(ROOT.resolve()):
        raise ValueError("host.kernel_policy must remain inside the repository")
    return path


def docker_error_detail(node_name: str, stderr: str) -> str:
    detail = stderr.strip()
    if "permission denied" in detail.lower() and "docker.sock" in detail:
        return (
            f"{detail}; add the SSH user to the docker group on {node_name} "
            "(sudo usermod -aG docker $USER) and reconnect"
        )
    return detail


def ssh_resolution_problem(nodes: dict, node: dict) -> str | None:
    """Return an error if the node's SSH target resolves via neither SSH config nor DNS."""
    target = ssh_target(nodes, node)
    host = node["name"]
    proxy = False
    config = subprocess.run(
        ["ssh", "-G", target],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if config.returncode == 0:
        for line in config.stdout.splitlines():
            key, _, value = line.partition(" ")
            value = value.strip()
            if key == "hostname" and value:
                host = value
            elif key in ("proxycommand", "proxyjump") and value and value != "none":
                proxy = True
    if proxy:
        return None
    try:
        socket.getaddrinfo(host, None)
    except socket.gaierror:
        ip = node.get("management_ip", "<management_ip>")
        return (
            f"{node['name']}: cannot resolve SSH target {target!r} via SSH config or DNS; "
            f"add a Host {node['name']} entry (HostName {ip}) in ~/.ssh/config, add it to "
            "DNS or /etc/hosts, or set the node's name to a resolvable hostname or IP"
        )
    return None


def site_node_problems(cluster: dict, nodes: dict) -> list[str]:
    if any(str(node.get("management_ip", "")).startswith("192.0.2.") for node in nodes.get("nodes", [])):
        nodes_file = cluster.get("nodes_config", NODES_FILE)
        return [
            f"{nodes_file} still contains example placeholder addresses (192.0.2.x); "
            "edit it with your nodes' names, ssh_user, and management IPs"
        ]
    return [
        problem
        for node in nodes.get("nodes", [])
        if (problem := ssh_resolution_problem(nodes, node)) is not None
    ]


def image_content_identity(image: dict) -> dict:
    """Store-independent identity of the filesystem and runtime configuration.

    Docker's containerd and overlay2 stores can give a faithful copy different
    image IDs. The ordered layer digests and image Config survive that copy.
    """
    rootfs = image.get("RootFS")
    layers = rootfs.get("Layers") if isinstance(rootfs, dict) else None
    if not isinstance(layers, list) or not layers or any(
        not isinstance(layer, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", layer)
        for layer in layers
    ):
        raise ValueError("running image has no valid ordered layer digests")
    config = image.get("Config")
    if not isinstance(config, dict):
        raise ValueError("running image has no runtime Config")
    if config.get("Labels") is not None and not isinstance(config["Labels"], dict):
        raise ValueError("running image has invalid source labels")
    content = json.dumps({"layers": layers, "config": config}, sort_keys=True, separators=(",", ":"))
    return {
        "image_layers": layers,
        "image_content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
    }


def read_running_image(nodes: dict, node: dict, image_id: str | None) -> dict:
    """Inspect only the immutable image named by the container, never its tag."""
    if not isinstance(image_id, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", image_id):
        raise ValueError("cannot read the serving container's immutable image ID")
    result = run_ssh(nodes, node, "docker", "image", "inspect", image_id)
    if result.returncode:
        raise ValueError(f"cannot inspect running image {image_id}")
    try:
        images = json.loads(result.stdout)
    except json.JSONDecodeError as error:
        raise ValueError("cannot decode the running image inspection") from error
    if not isinstance(images, list) or len(images) != 1 or not isinstance(images[0], dict):
        raise ValueError("running image inspection must contain one image")
    image_content_identity(images[0])
    return images[0]


def running_image_problems(cluster: dict, images: dict[str, dict]) -> list[str]:
    """Validate captured running images against the profile and one another."""
    problems = []
    reference = None
    for node, image in images.items():
        content = image_content_identity(image)["image_content_sha256"]
        labels = image["Config"].get("Labels") or {}
        for key, wanted in cluster["container"]["expected_labels"].items():
            if labels.get(key) != wanted:
                problems.append(f"{node}: running image label {key}={labels.get(key)!r}, expected {wanted!r}")
        if reference is None:
            reference = (node, content)
        elif content != reference[1]:
            problems.append(f"{node}: running image layers or runtime Config differ from {reference[0]}")
    return problems


def live_doctor(cluster: dict, nodes: dict, notes: list[str] | None = None) -> list[str]:
    """Findings about the live cluster: errors, and Warn for the minor ones.

    ``notes`` collects what the checks read and found in order (the kernel the nodes run,
    the steering file): a fleet that conforms says so instead of saying nothing.
    """
    site_problems = site_node_problems(cluster, nodes)
    if site_problems:
        return site_problems
    profile = cluster
    path, missing = glp_missing(profile, nodes)
    # A node without the steering file serves the stock model alone, and so does every
    # rank. An engine that was started with the file and then lost it is still the
    # steered one: it is compared with the profile it was started from, under one warning.
    steered = bool(missing) and engine_steered(profile, nodes)
    problems: list[str] = []
    serving = profile
    if missing:
        cluster = cluster_recipe.without_glp(cluster)
        if not steered:
            serving = cluster_recipe.without_glp(serving)
        glp_warning = (steered_without_file if steered else glp_not_installed)(profile, path, missing)
        glp_repo = profile.get("glp", {}).get("repo")
        if glp_repo and nodes.get("nodes"):
            probe_node = next((n for n in nodes["nodes"] if n.get("head")), nodes["nodes"][0])
            gate_probe = probe_hf_repo_gate(profile, nodes, probe_node, glp_repo)
            if gate_probe.get("status") == "authorized":
                glp_warning = Warn(
                    f"{glp_warning} (Hugging Face gate check on {probe_node['name']}: "
                    "Responsible Use Agreement accepted; run 'bin/spark doctor --download')"
                )
            else:
                gate_msg = format_hf_gate_problem(
                    probe_node["name"], glp_repo, "GLP vector", gate_probe
                )
                if gate_msg:
                    glp_warning = Warn(f"{glp_warning} ({gate_msg})")
        problems.append(glp_warning)
    lora_serving_verified = True
    configured_lora_names: set[str] = set()
    malformed_lora_nodes: set[str] = set()
    rogue_lora_nodes: set[str] = set()
    first_pass_node_loras: dict[str, set[str]] = {}
    if isinstance(profile.get("loras"), list):
        configured_lora_names = {entry["served_model_name"] for entry in profile["loras"]}
        missing_loras_list = loras_missing(profile, nodes)
        missing_lora = sorted({n for _, _, absent in missing_loras_list for n in absent})
        all_missing_names = {entry["served_model_name"] for entry, _, _ in missing_loras_list}
        if missing_loras_list:
            cluster = cluster_recipe.without_lora(cluster, drop_names=all_missing_names)
        surviving_next = served_model_names(cluster)
        loaded_by_node, malformed_nodes, stopped_nodes, unreachable_nodes = _inspect_engine_loras(
            profile, nodes
        )
        first_pass_node_loras = {name: set(vals) for name, vals in loaded_by_node.items()}
        for node_name in malformed_nodes:
            problems.append(
                f"{node_name}: malformed {cluster_recipe.LORAS_ENV} in running container"
            )
            malformed_lora_nodes.add(node_name)
        for node_name, node_names in sorted(loaded_by_node.items()):
            if not (node_names <= configured_lora_names):
                unknown = ", ".join(sorted(node_names - configured_lora_names))
                problems.append(
                    f"{node_name}: running container loads unconfigured LoRA adapter(s): {unknown}"
                )
                rogue_lora_nodes.add(node_name)
        all_stopped = (
            not loaded_by_node
            and not malformed_nodes
            and not unreachable_nodes
            and len(stopped_nodes) == len(nodes["nodes"])
        )
        all_running_consensus = (
            not malformed_nodes
            and not stopped_nodes
            and not unreachable_nodes
            and len(loaded_by_node) == len(nodes["nodes"])
            and len({frozenset(vals) for vals in loaded_by_node.values()}) == 1
        )
        if all_running_consensus:
            loaded_names = set(next(iter(loaded_by_node.values())))
            if loaded_names <= configured_lora_names:
                unloaded_names = configured_lora_names - loaded_names
                if unloaded_names:
                    serving = cluster_recipe.without_lora(serving, drop_names=unloaded_names)
                serving_now = served_model_names(serving)
                for entry, lpath, absent in missing_loras_list:
                    adapter_name = entry["served_model_name"]
                    if adapter_name in loaded_names:
                        beside_now = [n for n in serving_now if n != adapter_name]
                        problems.append(
                            lora_without_dir(
                                serving,
                                lpath,
                                absent,
                                entry=entry,
                                remaining_names=beside_now,
                                next_remaining_names=surviving_next,
                            )
                        )
                    else:
                        problems.append(
                            lora_not_installed(
                                serving,
                                lpath,
                                absent,
                                entry=entry,
                                remaining_names=serving_now,
                            )
                        )
                restored_unloaded = sorted(unloaded_names - all_missing_names)
                if restored_unloaded:
                    problems.append(
                        Warn(
                            f"LoRA adapter(s) {', '.join(restored_unloaded)} are present on disk "
                            "but not loaded in the running engine; restart the cluster to serve them"
                        )
                    )
            else:
                lora_serving_verified = False
        elif all_stopped:
            if missing_loras_list:
                serving = cluster_recipe.without_lora(serving, drop_names=all_missing_names)
                serving_now = served_model_names(serving)
                for entry, lpath, absent in missing_loras_list:
                    problems.append(
                        lora_not_installed(
                            serving,
                            lpath,
                            absent,
                            entry=entry,
                            remaining_names=serving_now,
                        )
                    )
        else:
            lora_serving_verified = False
            if missing_loras_list or loaded_by_node or malformed_nodes or unreachable_nodes:
                problems.append(
                    Warn(
                        "cannot verify which LoRA adapters are loaded across all running ranks "
                        "(one or more ranks are unreachable or disagree on loaded LoRA adapters)"
                    )
                )
    else:
        single_lora = profile.get("lora")
        if isinstance(single_lora, dict) and isinstance(single_lora.get("served_model_name"), str):
            configured_lora_names = {single_lora["served_model_name"]}
        lora_path, missing_lora = lora_missing(profile, nodes)
        if missing_lora:
            before_lora = cluster
            cluster = cluster_recipe.without_lora(cluster)
            loaded_by_node, malformed_nodes, stopped_nodes, unreachable_nodes = _inspect_engine_loras(
                profile, nodes
            )
            first_pass_node_loras = {name: set(vals) for name, vals in loaded_by_node.items()}
            for node_name in malformed_nodes:
                problems.append(
                    f"{node_name}: malformed {cluster_recipe.LORAS_ENV} / LoRA environment in running container"
                )
                malformed_lora_nodes.add(node_name)
            for node_name, node_names in sorted(loaded_by_node.items()):
                if configured_lora_names and not (node_names <= configured_lora_names):
                    unknown = ", ".join(sorted(node_names - configured_lora_names))
                    problems.append(
                        f"{node_name}: running container loads unconfigured LoRA adapter(s): {unknown}"
                    )
                    rogue_lora_nodes.add(node_name)
            all_stopped = (
                not loaded_by_node
                and not malformed_nodes
                and not unreachable_nodes
                and len(stopped_nodes) == len(nodes["nodes"])
            )
            all_running_consensus = (
                not malformed_nodes
                and not stopped_nodes
                and not unreachable_nodes
                and len(loaded_by_node) == len(nodes["nodes"])
                and len({frozenset(vals) for vals in loaded_by_node.values()}) == 1
            )
            if all_running_consensus:
                loaded_names = set(next(iter(loaded_by_node.values())))
                if loaded_names:
                    if configured_lora_names and not (loaded_names <= configured_lora_names):
                        lora_serving_verified = False
                    else:
                        problems.append(lora_without_dir(serving, lora_path, missing_lora))
                else:
                    serving = cluster_recipe.without_lora(serving)
                    problems.append(lora_not_installed(before_lora, lora_path, missing_lora))
            elif all_stopped:
                serving = cluster_recipe.without_lora(serving)
                problems.append(lora_not_installed(before_lora, lora_path, missing_lora))
            else:
                lora_serving_verified = False
                problems.append(
                    Warn(
                        "cannot verify whether the LoRA adapter is loaded across all running ranks "
                        "(one or more ranks are unreachable or disagree on loaded LoRA adapters)"
                    )
                )
    kernels: dict[str, tuple[str, int | None]] = {}
    glp_verified: list[str] = []
    lora_verified: list[str] = []
    running_images = {}
    observed_node_loras: dict[str, set[str]] = {
        node_name: set(vals) for node_name, vals in first_pass_node_loras.items()
    }
    trial_path = kernel_policy_path(cluster)
    trial = json.loads(trial_path.read_text()) if trial_path.exists() else None
    kernel_inventories = {}
    corrections = []
    name = cluster["container"]["name"]
    kernel_profile = cluster.get("host", {}).get("kernel")
    drm_carveout = drm_carveout_enabled(cluster)
    # Read once: every fan check below, the kernel inventory's included, takes this.
    fan_control = fan_control_enabled(cluster)
    for node in nodes["nodes"]:
        desktop = remote_shell(nodes, node, DESKTOP_QUERY)
        if desktop.returncode == 255:
            detail = desktop.stderr.strip() or f"cannot connect to {ssh_target(nodes, node)}"
            problems.append(f"{node['name']}: SSH failed ({detail})")
            continue
        if trial:
            inventory = node_kernel_inventory(nodes, node, trial)
            kernel_inventories[node["name"]] = inventory
            warnings, fixes = kernel_readiness.findings(
                node["name"], inventory, trial, fan_control=fan_control
            )
            profile_warnings = kernel_readiness.profile_problems(
                node["name"], inventory, kernel_profile, trial
            )
            problems.extend(
                Warn(warning)
                for warning in dict.fromkeys([*warnings, *profile_warnings])
            )
            corrections.extend(fixes)
        problems.extend(desktop_problems(node["name"], desktop.stdout))
        boot = run_ssh(nodes, node, "efibootmgr")
        problems.extend(boot_order_problems(node["name"], boot.stdout))
        facts = host_facts(remote_shell(nodes, node, HOST_FACTS_QUERY).stdout)
        if facts.get("kernel"):
            page_kb = facts.get("page_kb", "")
            kernels[node["name"]] = (facts["kernel"], int(page_kb) * 1024 if page_kb.isdigit() else None)
        problems.extend(modeset_problems(node["name"], facts, carveout_weights=drm_carveout))
        problems.extend(fbdev_problems(node["name"], facts))
        problems.extend(drm_card_problems(node["name"], facts, carveout_weights=drm_carveout))
        problems.extend(drm_master_problems(node["name"], facts))
        problems.extend(console_mode_problems(node["name"], facts))
        problems.extend(splash_problems(node["name"], facts))
        problems.extend(idle_service_warnings(node["name"], facts))
        problems.extend(nvme_coalescing_warnings(node["name"], facts))
        problems.extend(nvme_apst_warnings(node["name"], facts))
        problems.extend(nvme_pcie_link_warnings(node["name"], facts))
        problems.extend(hardware_clock_write_warnings(node["name"], facts))
        problems.extend(wireless_warnings(node["name"], facts, node=node, env=cluster.get("environment")))
        problems.extend(lldpd_warnings(node["name"], facts, cabled=lldp_cabled(cluster, nodes)))
        problems.extend(fan_control_problems(node["name"], facts, fan_control=fan_control))
        problems.extend(memory_block_warnings(node["name"], facts))
        _, hcas = roce_gid_setting(cluster, node)
        gids = remote_shell(nodes, node, roce_gid_query(hcas))
        problems.extend(roce_gid_findings(cluster, node, gids.stdout, hcas=hcas))
        problems.extend(node_model_problems(cluster, nodes, node))
        if "models" in cluster:
            model_host_dir = host_path(cluster, cluster_recipe.model_snapshot(cluster))
            loop_probe = remote_shell(nodes, node, model_loop_device_query(model_host_dir))
            problems.extend(model_loop_device_warnings(node["name"], model_host_dir, loop_probe.stdout))
        glp_problems_here = node_glp_problems(cluster, nodes, node)
        problems.extend(glp_problems_here)
        if not glp_problems_here and not missing:
            glp_verified.append(node["name"])
        lora_problems_here = node_lora_problems(cluster, nodes, node)
        problems.extend(lora_problems_here)
        if not lora_problems_here and not missing_lora:
            lora_verified.append(node["name"])
        result = run_ssh(nodes, node, "docker", "inspect", name)
        if result.returncode:
            detail = docker_error_detail(node["name"], result.stderr)
            if "sudo usermod -aG docker" in detail:
                problems.append(Warn(f"{node['name']}: cannot inspect {name}: {detail}"))
                continue
            if "no such object" in detail.lower():
                label_result = run_ssh(
                    nodes, node, "docker", "image", "inspect", cluster["container"]["image"]
                )
                if label_result.returncode:
                    problems.append(
                        Warn(f"{node['name']}: runtime image {cluster['container']['image']} is not present")
                    )
                else:
                    labels = json.loads(label_result.stdout)[0]["Config"].get("Labels") or {}
                    for key, wanted in cluster["container"]["expected_labels"].items():
                        if labels.get(key) != wanted:
                            problems.append(
                                f"{node['name']}: image label {key}={labels.get(key)!r}, expected {wanted!r}"
                            )
                    problems.append(Warn(f"{node['name']}: serving container {name} is not running"))
                continue
            problems.append(f"{node['name']}: cannot inspect {name}: {detail}")
            continue
        inspection = json.loads(result.stdout)[0]
        if not inspection["State"]["Running"]:
            problems.append(f"{node['name']}: container is not running")
        problems.extend(
            clock_latch_problems(node["name"], facts, bool(inspection["State"]["Running"]))
        )
        if inspection["Config"]["Image"] != cluster["container"]["image"]:
            problems.append(
                f"{node['name']}: image tag {inspection['Config']['Image']!r} differs"
            )
        node_serving = serving
        compare_adapter_state = lora_serving_verified
        node_loaded = _parse_loaded_lora_names(inspection["Config"].get("Env") or [], profile)
        if node_loaded is None:
            if node["name"] not in malformed_lora_nodes:
                problems.append(
                    f"{node['name']}: malformed {cluster_recipe.LORAS_ENV} / LoRA environment in running container"
                )
                malformed_lora_nodes.add(node["name"])
            compare_adapter_state = False
        else:
            observed_node_loras[node["name"]] = node_loaded
            if not (node_loaded <= configured_lora_names):
                if node["name"] not in rogue_lora_nodes:
                    unknown = ", ".join(sorted(node_loaded - configured_lora_names))
                    problems.append(
                        f"{node['name']}: running container loads unconfigured LoRA adapter(s): {unknown}"
                    )
                    rogue_lora_nodes.add(node["name"])
                compare_adapter_state = False
            elif not lora_serving_verified:
                drop_here = configured_lora_names - node_loaded
                if drop_here:
                    node_serving = (
                        cluster_recipe.without_lora(serving, drop_names=drop_here)
                        if isinstance(profile.get("loras"), list)
                        else cluster_recipe.without_lora(serving)
                    )
                else:
                    node_serving = serving
                compare_adapter_state = True
        actual_command = inspection["Config"]["Cmd"]
        if compare_adapter_state:
            wanted_command = expected_command(node_serving, node)
            if actual_command != wanted_command:
                problems.append(f"{node['name']}: vLLM command differs from promoted config")
        try:
            image = read_running_image(nodes, node, inspection.get("Image"))
        except ValueError as error:
            problems.append(f"{node['name']}: {error}")
            continue
        running_images[node["name"]] = image
        if compare_adapter_state:
            problems.extend(
                environment_problems(
                    node["name"],
                    expected_environment(node_serving, node),
                    inspection["Config"]["Env"],
                    image["Config"].get("Env"),
                )
            )
            problems.extend(
                mount_problems(
                    node["name"], expected_binds(node_serving), inspection["HostConfig"]["Binds"]
                )
            )
        if configured_cpuset(cluster) is not None:
            capacities = cpu_capacities(run_ssh(
                nodes, node, "sh", "-c", "grep -H . /sys/devices/system/cpu/cpu[0-9]*/cpu_capacity").stdout)
            nccl_proxy_cpuset = str(cluster.get("environment", {}).get("NCCL_PROXY_CPUSET") or "").strip() or None
            problems.extend(cpuset_problems(node["name"], configured_cpuset(cluster),
                                            inspection["HostConfig"].get("CpusetCpus") or "", capacities,
                                            extra_cpus=nccl_proxy_cpuset))
    if len({frozenset(names) for names in observed_node_loras.values()}) > 1:
        detail = ", ".join(
            f"{node_name}={sorted(names)}" for node_name, names in sorted(observed_node_loras.items())
        )
        problems.append(f"running ranks disagree on loaded LoRA adapters: {detail}")
    elif len({frozenset(names) for names in first_pass_node_loras.values()}) > 1:
        detail = ", ".join(
            f"{node_name}={sorted(names)}" for node_name, names in sorted(first_pass_node_loras.items())
        )
        problems.append(f"running ranks disagree on loaded LoRA adapters: {detail}")
    problems.extend(running_image_problems(cluster, running_images))
    if trial:
        problems.extend(kernel_readiness.alignment(kernel_inventories))
        if corrections:
            problems.append(Warn("Kernel corrections (not executed):\n  " + "\n  ".join(dict.fromkeys(corrections))))
    if notes is not None:
        if kernels:
            notes.append(uniform_kernel_line(kernels, kernel_profile))
        line = glp_line(profile, missing, glp_verified, len(nodes["nodes"]))
        if line:
            notes.append(line)
        line = lora_line(profile, missing_lora, lora_verified, len(nodes["nodes"]))
        if line:
            notes.append(line)
    return problems


def split_findings(findings: list[str]) -> tuple[list[str], list[str]]:
    """Errors and warnings, each in their original order."""
    errors = [finding for finding in findings if not isinstance(finding, Warn)]
    warnings = [finding for finding in findings if isinstance(finding, Warn)]
    return errors, warnings


LIVE_RECOMMENDATION_RULES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "install 64kb page kernel",
        "sudo scripts/install-64k-kernel",
        (
            "64 KiB package versions differ",
            "missing or empty /boot/",
            "candidate headers or CONFIG_ARM64_64K_PAGES=y missing",
            "candidate cpupower tool is missing",
            "nvidia is not prepared for",
            "nvidia_uvm is not prepared for",
            "nvidia_drm is not prepared for",
            "mlx5_core is not prepared for",
            "mlx5_ib is not prepared for",
            "dgx_ec_fan_control is not prepared for",
            "fan-control DKMS is not installed for",
            "candidate fan signature",
            "driver version differs from",
            "loaded driver differs from",
            "loaded NVIDIA RM build",
            "candidate is missing from GRUB",
            "normal boot is not explicitly pinned",
            "GRUB next-boot/recovery override",
            "running kernel/page size is outside the prepared pair",
            "-byte pages; running",
            "qualified NVIDIA RM build",
            "NVIDIA system memory pool setting differs",
            "serving profile recommends NVIDIA",
        ),
    ),
    (
        "install memory-saver",
        "scripts/install-memory-saver",
        (
            "memory-saver",
            "uvm_leaf_packing",
        ),
    ),
    (
        "configure swap",
        "sudo scripts/configure-swap",
        (
            "4 KiB swap",
            "64 KiB swap",
            "64 KiB THP/reserve policy",
            "boot memory service",
        ),
    ),
    (
        "configure nvme sleep settings",
        "sudo scripts/configure-nvme-sleep",
        (
            "sleeps in PS",
            "NVMe APST",
        ),
    ),
    (
        "disable nvme interrupt coalescing",
        "sudo scripts/disable-nvme-coalescing",
        (
            "NVMe interrupt coalescing",
            "nvidia-nvme-interrupt-coalescing.service",
        ),
    ),
    (
        "stop hardware clock writes",
        HARDWARE_CLOCK_FIX,
        (
            "writes the hardware clock",
        ),
    ),
    (
        "management port off wireless",
        "sudo nmcli radio wifi off",
        (
            "Wi-Fi radio is enabled",
            "wireless",
        ),
    ),
    (
        "configure docker permissions",
        "sudo usermod -aG docker $USER",
        (
            "sudo usermod -aG docker",
            "docker.sock",
        ),
    ),
    (
        # A loaded module without its cooling device: the installer has done all it can.
        "read why the fan driver refused the unit, or set host.fan_control false in config/site.json",
        FAN_CONTROL_REFUSAL_LOG,
        (
            "the driver refused this unit at probe",
        ),
    ),
    (
        "install fan-control",
        "scripts/install-fan-control",
        (
            "dgx-spark-fan-control",
            "dgx_ec_fan_control is not loaded",
            "dgx-fan-control.service",
        ),
    ),
    (
        "set cpu governor to performance",
        "sudo systemctl restart nv-cpu-governor.service",
        (
            "CPU governors differ from performance",
            "running cpupower tool is missing",
        ),
    ),
    (
        "disable idle desktop services and boot splash",
        "scripts/host-recovery apply",
        (
            "enabled or running, though unused on a headless inference node",
            "boots to graphical.target",
            "active console",
            "splash",
        ),
    ),
    (
        "enable nvidia-drm modeset",
        "sudo apt-get purge -y nvidia-drm-options-modeset0 && sudo update-initramfs -u -k all",
        (
            "nvidia-drm modeset",
            "nvidia-drm fbdev",
            "DRM clients",
        ),
    ),
    (
        "put installed OS first in UEFI boot order",
        "efibootmgr && sudo efibootmgr --bootorder <ubuntu-entry>,<remaining-entries>",
        (
            "UEFI boots",
            "UEFI boot order",
        ),
    ),
    (
        "defragment model weight shards",
        "bin/spark doctor --fragmentation-commands",
        (
            "weight shards are not at ext4's best extent count",
        ),
    ),
    (
        "build and distribute runtime image",
        "bin/spark build prepare && bin/spark --cluster-config <profile> build image --apply && bin/spark --cluster-config <profile> build distribute --apply",
        (
            "runtime image",
        ),
    ),
    (
        "start serving container",
        "bin/spark --cluster-config <profile> cluster start --apply",
        (
            "serving container",
        ),
    ),
)


def summarize_live_warnings(
    warnings: list[str],
    cluster_config: str = DEFAULT_CLUSTER_CONFIG,
) -> list[str]:
    """Group low-level live warnings into concise user recommendations with commands."""
    grouped: dict[str, dict[str, None]] = {label: {} for label, _, _ in LIVE_RECOMMENDATION_RULES}
    matched_labels: dict[str, None] = {}
    passthrough: list[str] = []
    for warning in warnings:
        if warning.startswith(("Kernel corrections (not executed):", "weight fragmentation:")):
            continue
        node, separator, detail = warning.partition(": ")
        text = detail if separator else warning
        matched = False
        for label, _, patterns in LIVE_RECOMMENDATION_RULES:
            if any(pattern in warning or pattern in text for pattern in patterns):
                matched_labels[label] = None
                if separator and node != "weight fragmentation":
                    grouped[label][node] = None
                matched = True
                break
        if not matched:
            passthrough.append(Warn(warning))
    summary: list[str] = []
    for label, command, _ in LIVE_RECOMMENDATION_RULES:
        if label not in matched_labels:
            continue
        nodes = list(grouped[label])
        suffix = f" ({', '.join(nodes)})" if nodes else ""
        rendered_command = command.replace("<profile>", cluster_config)
        summary.append(Warn(f"recommend: {label}{suffix} -> run: {rendered_command}"))
    summary.extend(passthrough)
    return summary


def report_doctor(problems: list[str], warnings: list[str], live: bool) -> int:
    """Print warnings and problems; only problems fail."""
    for warning in warnings:
        print(f"WARN: {warning}")
    for problem in problems:
        print(f"ERROR: {problem}")
    if problems:
        return 1
    summary = "configuration OK" + ("; live cluster matches" if live else "")
    if warnings:
        summary += f" with {len(warnings)} warning" + ("s" if len(warnings) > 1 else "")
    print(summary)
    return 0


def _node_free_gib(cluster: dict, nodes: dict, node: dict) -> float | None:
    cache_root = host_path(cluster, "{home}/.cache")
    script = (
        f"mkdir -p {shlex.quote(cache_root)} && "
        f"df -PB1 {shlex.quote(cache_root)} | awk 'NR==2 {{print $4}}'"
    )
    result = remote_shell(nodes, node, script)
    if result.returncode:
        return None
    raw = result.stdout.strip().splitlines()[-1] if result.stdout.strip() else ""
    return int(raw) / float(1 << 30) if raw.isdigit() else None


_GATED_HF_MARKERS = (
    "gatedrepo",
    "gated repo",
    "401",
    "403",
    "is restricted",
    "access denied",
    "requires approval",
    "not in the authorized list",
    "please log in",
    "localtokennotfounderror",
)

_PRIORITY_HF_MARKERS = (
    "cannot access gated repo",
    "access to model",
    "access denied",
    "gatedrepoerror",
    "repositorynotfound",
    "revisionnotfound",
    "entrynotfound",
    "401 client error",
    "403 client error",
    "error:",
)


def _gated_hf_hint(text: str, repo: str | None) -> str:
    lower = text.lower()
    if not any(marker in lower for marker in _GATED_HF_MARKERS):
        return ""
    if "https://huggingface.co/" in text and "hf auth login" in lower:
        return ""
    if repo:
        cache_dir = f"~/.cache/huggingface/hub/models--{repo.replace('/', '--')}"
        return (
            f" ({repo} is a gated Hugging Face repository: accept its Responsible Use Agreement / "
            f"terms at https://huggingface.co/{repo} in a browser and run 'hf auth login' on the node, "
            f"or copy {cache_dir} from an authenticated node)"
        )
    return (
        " (gated Hugging Face repository: accept its terms on https://huggingface.co "
        "and run 'hf auth login' on the node)"
    )


def _summarize_hf_download_failure(
    stderr: str,
    stdout: str,
    returncode: int,
    *,
    repo: str | None = None,
) -> str:
    combined = "\n".join(part for part in (stderr.strip(), stdout.strip()) if part)
    lines = [line.strip() for line in combined.splitlines() if line.strip()]
    if not lines:
        return f"exit {returncode}"
    chosen = lines[-1]
    for line in lines:
        low = line.lower()
        if any(marker in low for marker in _PRIORITY_HF_MARKERS):
            chosen = line
            break
    return chosen + _gated_hf_hint(combined, repo)


def _run_node_hf_download(
    cluster: dict,
    nodes: dict,
    node: dict,
    hf_args: list[str],
    *,
    min_free_gib: float,
    label: str,
) -> str | None:
    """Run ``hf download ...`` on one node, checking free disk space first and locating
    the node's ``hf`` CLI (host PATH, ~/.venvs/hf/bin/hf, ~/.local/bin/hf, or container fallback)."""
    free_gib = _node_free_gib(cluster, nodes, node)
    if free_gib is None:
        return f"{node['name']}: cannot read free disk space before downloading {label}"
    if free_gib < min_free_gib:
        return (
            f"{node['name']}: only {free_gib:.1f} GiB free under ~/.cache, need at least "
            f"{min_free_gib:.1f} GiB before downloading {label}"
        )
    assert hf_args and hf_args[0] == "hf"
    repo = (
        hf_args[2]
        if len(hf_args) >= 3 and hf_args[1] == "download" and not hf_args[2].startswith("-")
        else None
    )
    subargs = shlex.join(hf_args[1:])
    hf_cache = host_path(cluster, "{home}/.cache/huggingface")
    image = cluster.get("container", {}).get("image", "spark-ds41f:1221")
    script = (
        "set -euo pipefail\n"
        f"mkdir -p {shlex.quote(hf_cache)}\n"
        'for cand in "$HOME/.venvs/hf/bin/hf" "$HOME/.local/bin/hf" "/usr/local/bin/hf" '
        '"$(command -v hf 2>/dev/null || true)" "$(command -v huggingface-cli 2>/dev/null || true)"; do\n'
        '  if [ -n "$cand" ] && [ -x "$cand" ]; then\n'
        f"    exec \"$cand\" {subargs}\n"
        "  fi\n"
        "done\n"
        "if python3 -c 'import huggingface_hub' >/dev/null 2>&1; then\n"
        f"  exec python3 -m huggingface_hub.commands.huggingface_cli {subargs}\n"
        "fi\n"
        f"if docker image inspect {shlex.quote(image)} >/dev/null 2>&1; then\n"
        '  tok_args=()\n'
        '  if [ -n "${HF_TOKEN:-}" ]; then tok_args=(-e "HF_TOKEN=$HF_TOKEN"); fi\n'
        '  exec docker run --rm --pull=never -u "$(id -u):$(id -g)" "${tok_args[@]}" '
        f"-e HF_HOME=/hf-cache -v {shlex.quote(hf_cache)}:/hf-cache "
        f"--entrypoint hf {shlex.quote(image)} {subargs}\n"
        "fi\n"
        "echo 'hf CLI is not installed (install huggingface_hub[cli] in ~/.venvs/hf)' >&2\n"
        "exit 127\n"
    )
    print(f"{node['name']}: downloading {label} ({shlex.join(hf_args)})...")
    result = remote_shell(nodes, node, script)
    if result.returncode:
        detail = _summarize_hf_download_failure(
            result.stderr, result.stdout, result.returncode, repo=repo
        )
        return f"{node['name']}: failed to download {label}: {detail}"
    return None


_HF_GATE_PROBE_PY = """\
import json, os, pathlib, sys, urllib.error, urllib.request

repo = sys.argv[1]
hf_cache = pathlib.Path(sys.argv[2]).expanduser()
token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
if not token:
    candidates = []
    if os.environ.get("HF_TOKEN_PATH"):
        candidates.append(pathlib.Path(os.environ["HF_TOKEN_PATH"]).expanduser())
    if os.environ.get("HF_HOME"):
        candidates.append(pathlib.Path(os.environ["HF_HOME"]).expanduser() / "token")
    candidates.append(hf_cache / "token")
    candidates.append(pathlib.Path.home() / ".cache" / "huggingface" / "token")
    for path in candidates:
        try:
            if path.is_file():
                raw = path.read_text(encoding="utf-8").strip()
                if raw:
                    token = raw
                    break
        except OSError:
            pass

has_token = bool(token)
endpoint = (os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
url = f"{endpoint}/api/models/{repo}/auth-check"
headers = {"User-Agent": "spark-ds41f-doctor/1.0"}
if has_token:
    headers["Authorization"] = f"Bearer {token}"

req = urllib.request.Request(url, method="HEAD", headers=headers)
try:
    with urllib.request.urlopen(req, timeout=5) as resp:
        code = int(getattr(resp, "status", 200))
        print(json.dumps({"status": "authorized", "http_status": code, "has_token": has_token}))
except urllib.error.HTTPError as exc:
    code = int(exc.code)
    err_code = (exc.headers.get("x-error-code") or "").strip()
    err_msg = (exc.headers.get("x-error-message") or "").strip()
    low = f"{err_code} {err_msg}".lower()
    is_gated = "gated" in low or "restricted" in low or "authorized list" in low
    if code == 403 and is_gated:
        status = "agreement_not_accepted" if has_token else "no_token"
    elif code == 401 and not has_token and is_gated:
        status = "no_token"
    elif code == 401 and has_token:
        status = "invalid_token"
    elif code == 404:
        status = "not_found"
    else:
        status = "http_error"
    print(json.dumps({
        "status": status,
        "http_status": code,
        "has_token": has_token,
        "error_code": err_code,
    }))
except Exception:
    print(json.dumps({"status": "unreachable", "has_token": has_token}))
"""


def probe_hf_repo_gate(
    cluster: dict,
    nodes: dict,
    node: dict | None,
    repo: str,
) -> dict[str, object]:
    """Probe Hugging Face ``/api/models/<repo>/auth-check`` on ``node`` (or locally when
    ``node`` is None) without ever reading or transmitting the token value off the node."""
    if not cluster_recipe.LORA_REPO_RE.match(repo):
        return {"status": "unknown"}
    hf_cache = host_path(cluster, "{home}/.cache/huggingface") if node is not None else str(
        Path.home() / ".cache" / "huggingface"
    )
    if node is not None:
        cmd = (
            f"python3 -c {shlex.quote(_HF_GATE_PROBE_PY)} "
            f"{shlex.quote(repo)} {shlex.quote(hf_cache)}"
        )
        result = remote_shell(nodes, node, cmd)
    else:
        result = subprocess.run(
            [sys.executable, "-c", _HF_GATE_PROBE_PY, repo, hf_cache],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
    if result.returncode != 0 or not result.stdout.strip():
        return {"status": "unknown"}
    last_line = result.stdout.strip().splitlines()[-1]
    try:
        parsed = json.loads(last_line)
    except ValueError:
        return {"status": "unknown"}
    return parsed if isinstance(parsed, dict) and "status" in parsed else {"status": "unknown"}


def format_hf_gate_problem(
    where: str,
    repo: str,
    label: str,
    probe: dict[str, object],
) -> str | None:
    """Format an actionable message when a Hugging Face gate check detects an unaccepted
    Responsible Use Agreement, missing token, or invalid token."""
    status = probe.get("status")
    url = f"https://huggingface.co/{repo}"
    if status == "agreement_not_accepted":
        return (
            f"{where}: Hugging Face account is logged in, but the gated agreement for {label} "
            f"({repo}) has not been accepted — open {url} in a browser, tick the Responsible Use "
            "Agreement / terms checkbox, and re-run 'bin/spark doctor --download'"
        )
    if status == "no_token":
        return (
            f"{where}: {label} ({repo}) is a gated Hugging Face repository and no Hugging Face "
            f"token is configured on {where} (~/.cache/huggingface/token or HF_TOKEN) — accept "
            f"the Responsible Use Agreement / terms at {url} in a browser and run 'hf auth login'"
        )
    if status == "invalid_token":
        return (
            f"{where}: Hugging Face token on {where} was rejected (HTTP 401) while checking "
            f"{label} ({repo}) — run 'hf auth login' with a valid token and ensure the "
            f"Responsible Use Agreement / terms are accepted at {url}"
        )
    return None


def _configured_hf_repos(cluster: dict) -> list[tuple[str, str, bool]]:
    """Return ``(label, repo, optional)`` for every Hugging Face repository in ``cluster``."""
    repos: list[tuple[str, str, bool]] = []
    if "models" in cluster:
        dl = cluster_recipe.model_download(cluster)
        if dl:
            parts = shlex.split(dl)
            if len(parts) >= 3 and parts[:2] == ["hf", "download"] and not parts[2].startswith("-"):
                repos.append((f"model ({cluster.get('model', 'default')})", parts[2], False))
    if isinstance(cluster.get("glp"), dict) and cluster["glp"].get("repo"):
        repos.append((f"GLP vector ({cluster['glp'].get('file', 'glp')})", cluster["glp"]["repo"], True))
    seen_lora_repos: set[str] = set()
    for lora, _, _, _ in cluster_recipe.lora_mounts(cluster):
        repo = lora.get("repo")
        if repo and repo not in seen_lora_repos:
            seen_lora_repos.add(repo)
            repos.append((f"LoRA adapter ({repo})", repo, True))
    return repos


def check_pinned_hf_gates(cluster: dict, nodes: dict) -> list[str]:
    """Explicit ``bin/spark doctor --check-gates`` check for every configured Hugging Face
    repository (model, GLP vector, LoRA adapter), probing the head node over SSH when site
    addresses are configured and falling back to local check otherwise."""
    target_node: dict | None = None
    where = "local"
    if nodes.get("nodes") and not site_node_problems(cluster, nodes):
        cand = next((n for n in nodes["nodes"] if n.get("head")), nodes["nodes"][0])
        ping = run_ssh(nodes, cand, "true")
        if ping.returncode == 0:
            target_node = cand
            where = cand["name"]
    findings: list[str] = []
    for label, repo, optional in _configured_hf_repos(cluster):
        probe = probe_hf_repo_gate(cluster, nodes, target_node, repo)
        status = probe.get("status")
        if status == "authorized":
            auth_note = "authenticated" if probe.get("has_token") else "public"
            print(f"{where}: Hugging Face gate OK for {label} ({repo}, {auth_note})")
            continue
        msg = format_hf_gate_problem(where, repo, label, probe)
        if msg is None:
            if status == "not_found":
                msg = (
                    f"{where}: Hugging Face repository {repo} ({label}) returned HTTP 404 "
                    "(not found or private without access)"
                )
            else:
                msg = f"{where}: could not reach Hugging Face gate check for {label} ({repo})"
        findings.append(Warn(msg) if optional else msg)
    return findings


def _copy_hf_repo_from_peer(
    cluster: dict,
    nodes: dict,
    src_node: dict,
    dst_node: dict,
    repo: str,
) -> bool:
    """Copy a small verified Hugging Face cache directory (such as a gated 603 KB GLP vector)
    from ``src_node`` to ``dst_node`` without touching credentials or tokens."""
    if not cluster_recipe.LORA_REPO_RE.match(repo):
        return False
    hub_dir = host_path(cluster, "{home}/.cache/huggingface/hub")
    repo_dir = f"models--{repo.replace('/', '--')}"
    pull_b64 = remote_shell(
        nodes,
        src_node,
        f"tar -C {shlex.quote(hub_dir)} -czf - {shlex.quote(repo_dir)} | base64",
    )
    if pull_b64.returncode or not pull_b64.stdout.strip():
        return False
    payload = pull_b64.stdout
    push_cmd = (
        f"mkdir -p {shlex.quote(hub_dir)} && "
        f"base64 -d | tar -C {shlex.quote(hub_dir)} -xzf -"
    )
    push = subprocess.run(
        ["ssh", *ssh_options(), ssh_target(nodes, dst_node), shlex.join(["bash", "-c", push_cmd])],
        input=payload,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    return push.returncode == 0


def download_pinned_artifacts(cluster: dict, nodes: dict) -> list[str]:
    """Ensure the configured model snapshot and optional GLP steering vector
    are downloaded and verified on every configured node."""
    site_problems = site_node_problems(cluster, nodes)
    if site_problems:
        return site_problems
    problems: list[str] = []
    verified_glp_node: dict | None = None
    if cluster.get("glp"):
        for candidate_node in nodes["nodes"]:
            if not node_glp_problems(cluster, nodes, candidate_node):
                verified_glp_node = candidate_node
                break
    for node in nodes["nodes"]:
        # 1. Configured model snapshot
        if "models" in cluster:
            m_probs = node_model_problems(cluster, nodes, node)
            if any("cannot check the model snapshot" in p for p in m_probs):
                problems.extend(m_probs)
                continue
            if m_probs:
                dl_cmd = cluster_recipe.model_download(cluster)
                if not dl_cmd:
                    problems.extend(m_probs)
                else:
                    err = _run_node_hf_download(
                        cluster, nodes, node, shlex.split(dl_cmd),
                        min_free_gib=220.0, label=f"model ({cluster.get('model', 'default')})",
                    )
                    if err:
                        problems.append(err)
                    else:
                        problems.extend(node_model_problems(cluster, nodes, node))
            if not any(p.startswith(f"{node['name']}:") for p in problems):
                print(f"{node['name']}: model snapshot verified ({cluster_recipe.model_snapshot(cluster)})")

        # 2. Optional GLP steering vector
        if cluster.get("glp"):
            glp = cluster["glp"]
            glp_source = cluster_recipe.glp_file(cluster)
            glp_path = host_path(cluster, glp_source) if glp_source else None

            def glp_absent() -> bool:
                if not glp_path:
                    return False
                probe = run_ssh(
                    nodes,
                    node,
                    "python3",
                    "-c",
                    (
                        "import errno, os, sys\n"
                        "try:\n"
                        "    os.stat(sys.argv[1])\n"
                        "    sys.exit(0)\n"
                        "except OSError as exc:\n"
                        "    sys.exit(2 if exc.errno in (errno.ENOENT, errno.ENOTDIR) else 3)\n"
                    ),
                    glp_path,
                )
                return probe.returncode == 2

            g_probs = node_glp_problems(cluster, nodes, node)
            is_glp_missing = bool(g_probs) and all("GLP steering file is missing" in p for p in g_probs)
            if not g_probs:
                verified_glp_node = verified_glp_node or node
                print(f"{node['name']}: GLP verified ({glp['file']}, sha256 {glp['sha256'][:12]}...)")
            elif not is_glp_missing or not glp_absent():
                # Non-missing failure, existing unreadable path, or SSH failure: fail closed to match launch preflight.
                problems.extend(g_probs)
            else:
                gate_probe = (
                    probe_hf_repo_gate(cluster, nodes, node, glp["repo"])
                    if glp.get("repo")
                    else {"status": "unknown"}
                )
                gate_err = (
                    format_hf_gate_problem(
                        node["name"], glp["repo"], f"GLP vector ({glp['file']})", gate_probe
                    )
                    if glp.get("repo")
                    else None
                )
                if gate_err is not None:
                    err = gate_err
                else:
                    if gate_probe.get("status") == "authorized":
                        print(f"{node['name']}: Hugging Face gate OK ({glp['repo']}: agreement accepted)")
                    err = _run_node_hf_download(
                        cluster, nodes, node,
                        ["hf", "download", glp["repo"], glp["file"], "--revision", glp["revision"]],
                        min_free_gib=1.0, label=f"GLP vector ({glp['file']})",
                    )
                g_probs = node_glp_problems(cluster, nodes, node)
                if (
                    g_probs
                    and verified_glp_node is not None
                    and verified_glp_node["name"] != node["name"]
                    and glp.get("repo")
                ):
                    if _copy_hf_repo_from_peer(cluster, nodes, verified_glp_node, node, glp["repo"]):
                        g_probs = node_glp_problems(cluster, nodes, node)
                        if not g_probs:
                            err = None
                            print(
                                f"{node['name']}: copied verified GLP vector ({glp['file']}) "
                                f"from {verified_glp_node['name']}"
                            )
                still_missing = bool(g_probs) and all("GLP steering file is missing" in p for p in g_probs)
                if not g_probs:
                    verified_glp_node = verified_glp_node or node
                    if err:
                        problems.append(Warn(err))
                    else:
                        print(f"{node['name']}: GLP verified ({glp['file']}, sha256 {glp['sha256'][:12]}...)")
                elif still_missing and glp_absent():
                    if err:
                        hint = _gated_hf_hint(err, glp.get("repo"))
                        problems.append(
                            Warn(
                                f"{err}{hint}; GLP steering is optional (cluster start automatically omits "
                                f"{glp.get('served_model_name', 'deepseek-v4.1-flash-weightless')} and "
                                "serves the remaining models when any node lacks the file)"
                            )
                        )
                    else:
                        problems.extend(Warn(p) for p in g_probs)
                else:
                    if err:
                        problems.append(err)
                    problems.extend(g_probs)

        # 3. Optional LoRA adapter(s) (downloaded only when pinned to a Hugging Face repo + revision)
        mounts = cluster_recipe.lora_mounts(cluster)
        single_lora_profile = not isinstance(cluster.get("loras"), list) and len(mounts) == 1
        for lora, mount_src, mount_target, container_dir in mounts:
            dl_cmd = cluster_recipe._lora_entry_download(lora)
            lora_source = cluster_recipe._lora_entry_dir(lora)
            lora_path = host_path(cluster, lora_source) if lora_source else None

            def check_lora_probs(
                entry: dict = lora,
                msrc: str = mount_src,
                mtgt: str = mount_target,
                cdir: str = container_dir,
            ) -> list[str]:
                if single_lora_profile:
                    return node_lora_problems(cluster, nodes, node)
                return _node_single_lora_problems(
                    cluster, nodes, node, entry,
                    mount_src=msrc, mount_target=mtgt, container_dir=cdir,
                )

            def lora_blocked(target_path: str | None = lora_path) -> bool:
                if not target_path:
                    return True
                probe = run_ssh(
                    nodes,
                    node,
                    "python3",
                    "-c",
                    (
                        "import errno, os, sys\n"
                        "try:\n"
                        "    os.lstat(sys.argv[1])\n"
                        "    sys.exit(0 if os.path.isdir(sys.argv[1]) else 3)\n"
                        "except OSError as exc:\n"
                        "    sys.exit(0 if exc.errno == errno.ENOENT else 3)\n"
                    ),
                    target_path,
                )
                return probe.returncode != 0

            l_probs = check_lora_probs()
            is_lora_missing = bool(l_probs) and all(
                "LoRA adapter directory is missing" in p for p in l_probs
            )
            if dl_cmd:
                if not l_probs:
                    sha_note = f", sha256 {lora['sha256'][:12]}..." if lora.get("sha256") else ""
                    print(f"{node['name']}: LoRA verified ({lora['repo']}@{lora['revision'][:12]}{sha_note})")
                elif not is_lora_missing or lora_blocked():
                    problems.extend(l_probs)
                else:
                    err = _run_node_hf_download(
                        cluster, nodes, node, shlex.split(dl_cmd),
                        min_free_gib=2.0, label=f"LoRA adapter ({lora['repo']})",
                    )
                    l_probs = check_lora_probs()
                    still_missing = bool(l_probs) and all(
                        "LoRA adapter directory is missing" in p for p in l_probs
                    )
                    if not l_probs:
                        if err:
                            problems.append(Warn(err))
                        else:
                            sha_note = f", sha256 {lora['sha256'][:12]}..." if lora.get("sha256") else ""
                            print(f"{node['name']}: LoRA verified ({lora['repo']}@{lora['revision'][:12]}{sha_note})")
                    elif still_missing and not lora_blocked():
                        if err:
                            unset_key = "loras" if isinstance(cluster.get("loras"), list) else "lora"
                            problems.append(
                                Warn(
                                    f"{err}; LoRA adapter is optional (the cluster still serves the remaining "
                                    f'models, or set "unset": ["{unset_key}"] in a site overlay)'
                                )
                            )
                        else:
                            problems.extend(Warn(p) for p in l_probs)
                    else:
                        if err:
                            problems.append(err)
                        problems.extend(l_probs)
            else:
                if not l_probs:
                    print(f"{node['name']}: LoRA verified ({lora_source})")
                elif is_lora_missing and not lora_blocked():
                    unset_key = "loras" if isinstance(cluster.get("loras"), list) else "lora"
                    problems.extend(
                        Warn(
                            f"{p}; local LoRA adapter is optional (the cluster still serves the "
                            f'remaining models, or set "unset": ["{unset_key}"] in a site overlay)'
                        )
                        for p in l_probs
                    )
                else:
                    problems.extend(l_probs)
    return problems


def command_doctor(args: argparse.Namespace) -> int:
    _, canonical = cluster_config_path(args)
    if (
        getattr(args, "cluster_config", None) is None
        and not (ROOT / "config/nodes-ring4.local.json").is_file()
        and (ROOT / "config/switched.local.json").is_file()
    ):
        canonical = "config/switched.local.json"
    cluster, nodes, upstreams = configuration(args)
    if getattr(args, "fragmentation_commands", False):
        for finding in weight_fragmentation_findings(cluster, nodes, commands=True):
            print(finding)
        return 0
    if getattr(args, "stream_rate", False) and not args.live:
        raise SystemExit("--stream-rate measures the nodes: use it with --live")
    findings = local_doctor(cluster, nodes, upstreams)
    if getattr(args, "check_gates", False) and not split_findings(findings)[0]:
        findings.extend(check_pinned_hf_gates(cluster, nodes))
    if getattr(args, "download", False) and not split_findings(findings)[0]:
        findings.extend(download_pinned_artifacts(cluster, nodes))
    if args.live and not split_findings(findings)[0]:
        notes: list[str] = []
        findings.extend(live_doctor(cluster, nodes, notes))
        for note in notes:
            print(note)
        if not split_findings(findings)[0]:
            findings.extend(weight_fragmentation_findings(cluster, nodes))
        if getattr(args, "stream_rate", False):
            lines, warnings = stream_rates(cluster, nodes)
            for line in lines:
                print(line)
            findings.extend(warnings)
    problems, warnings = split_findings(findings)
    if args.live and not getattr(args, "verbose", False):
        warnings = summarize_live_warnings(warnings, canonical)
    return report_doctor(problems, warnings, args.live)


def command_site_shape(args: argparse.Namespace) -> int:
    recipe = read_json(DEFAULT_CLUSTER_CONFIG)
    current = cluster_recipe.site_shape(ROOT)
    if args.name is None:
        default = recipe.get("default_shape")
        if current:
            print(current)
        elif default:
            print(f"{default} (the recipe's default; {cluster_recipe.SITE_FILE} is missing)")
        else:
            print(f"no shape named ({cluster_recipe.SITE_FILE} is missing)")
        return 0
    entry = cluster_recipe.shape_entry(recipe, args.name)
    if not args.apply:
        print(f"would name this site {args.name} ({entry['nodes']} nodes, {entry['fabric']['transport']}, node map "
              f"{entry.get('nodes_config', NODES_FILE)}); pass --apply, then `cluster sync` and `doctor --live`")
        return 0
    site = {**cluster_recipe.site_file(ROOT), "shape": args.name}
    (ROOT / cluster_recipe.SITE_FILE).write_text(json.dumps(site, indent=2) + "\n", encoding="utf-8")
    print(f"this site is cabled as {args.name}; run `cluster sync` to copy it and `doctor --live` to check the links")
    return 0


def command_topology_create(args: argparse.Namespace) -> int:
    cluster, _, _ = configuration(args)
    nodes_path = repository_config_path(args.nodes_config)
    output = repository_config_path(args.output)
    nodes_relative = nodes_path.relative_to(ROOT.resolve()).as_posix()
    if not nodes_path.is_file():
        raise SystemExit(missing_nodes_message(nodes_relative))
    nodes = json.loads(nodes_path.read_text(encoding="utf-8"))
    try:
        candidate = topology.candidate(cluster, nodes, nodes_relative)
    except (ValueError, StopIteration) as error:
        raise SystemExit(f"invalid topology: {error}") from error
    # A profile that names $HOME keeps it, so the candidate resolves it against its own
    # node map when it is read.
    try:
        written_home = read_json(cluster_config_path(args)[1]).get("host", {}).get("home", HOME_VARIABLE)
    except SystemExit:
        written_home = None
    if written_home and HOME_VARIABLE in written_home:
        candidate["host"]["home"] = written_home
    output.parent.mkdir(parents=True, exist_ok=True)
    # A new candidate must never overwrite the promoted config or another run.
    with output.open("x") as handle:
        json.dump(candidate, handle, indent=2)
        handle.write("\n")
    print(f"created {output.relative_to(ROOT.resolve())} ({len(nodes['nodes'])} nodes, "
          f"{topology.transport(candidate)}, launch disabled)")
    return 0


def collective_probe_command(cluster: dict, nodes: dict, node: dict, port: int) -> list[str]:
    env = expected_environment(cluster, node)
    env.update(NCCL_DEBUG="INFO", NCCL_DEBUG_SUBSYS="INIT,GRAPH,NET")
    command = ["docker", "run", "--rm", "--name=spark-collective-probe",
               "--network=host", "--gpus=all", "--memory=12g", "--memory-swap=12g",
               "--device=/dev/infiniband:/dev/infiniband:rwm", "--cap-add=IPC_LOCK",
               "--ulimit=memlock=-1:-1", "--ulimit=core=0", "--shm-size=256m",
               "--entrypoint=/usr/bin/timeout"]
    for key, value in sorted(env.items()):
        command.extend(["--env", f"{key}={value}"])
    command.extend(["--volume", f"{repository_path(cluster)}/scripts/probe_collectives.py:/probe.py:ro",
                    cluster["container"]["image"], "--signal=TERM", "--kill-after=10s", "600s",
                    "python3", "/probe.py", "--rank", str(node["rank"]),
                    "--world-size", str(len(nodes["nodes"])), "--master-addr",
                    cluster["distributed"]["master_addr"], "--master-port", str(port)])
    return command


def command_topology_probe(args: argparse.Namespace) -> int:
    cluster, nodes, upstreams = configuration(args)
    errors, warnings = split_findings(local_doctor(cluster, nodes, upstreams))
    if errors:
        return report_doctor(errors, warnings, False)
    if not 1 <= args.master_port <= 65535 or str(args.master_port) == str(cluster["distributed"]["master_port"]):
        raise SystemExit("probe port must be valid and different from the serving rendezvous port")
    node = node_by_name(nodes, args.node)
    print("# Plan only. Run on this node during a coordinated window with serving stopped.")
    print(shlex.join(collective_probe_command(cluster, nodes, node, args.master_port)))
    return 0


def report_weight_fragmentation(reports: dict, commands: bool = False) -> list[str]:
    """Report every shard above ext4's best count, regardless of severity score."""
    findings = []
    has_fragmentation = False
    for name, report in reports.items():
        if report.get("error"):
            findings.append(Warn(f"{name}: cannot check weight fragmentation: {report['error']}"))
            continue
        shards = report["shards"]
        fragmented = [shard for shard in shards if shard["current"] > shard["best"]]
        if not fragmented:
            continue
        has_fragmentation = True
        current = sum(f["current"] for f in shards)
        best = sum(f["best"] for f in shards)
        findings.append(Warn(
            f"{name}: {len(fragmented)}/{len(shards)} weight shards are not at ext4's best "
            f"extent count ({current} current / {best} best across the checkpoint)"
        ))
        if commands:
            findings.append(f"# On {name}, during a coordinated maintenance window:")
            findings.extend(shlex.join(["sudo", "e4defrag", "-v", f["path"]]) for f in fragmented)
    if has_fragmentation and not commands:
        findings.append(Warn(
            "weight fragmentation: use doctor --fragmentation-commands to print targeted "
            "correction commands; no defragmentation is performed by doctor"
        ))
    return findings


def weight_fragmentation_findings(cluster: dict, nodes: dict, commands: bool = False) -> list[str]:
    """Read extent metadata and report only non-ideal layouts or unavailable checks."""
    source = cluster_recipe.model_snapshot(cluster) if "models" in cluster else next(
        (source for source, target, _ in cluster["container"]["mounts"] if target == "/models"),
        None,
    )
    if source is None:
        return [Warn("cannot check weight fragmentation: no model mount")]
    root = host_path(cluster, source)
    code = (ROOT / "scripts/weight_fragmentation.py").read_text()

    def inspect(node: dict) -> dict:
        try:
            result = subprocess.run(
                ["ssh", *ssh_options(), ssh_target(nodes, node),
                 shlex.join(["python3", "-c", code, root])],
                capture_output=True, text=True, timeout=30, check=True,
            )
            return json.loads(result.stdout)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            # CalledProcessError/TimeoutExpired include the entire SSH script.
            return {"error": type(error).__name__}

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        reports = dict(zip(
            (node["name"] for node in nodes["nodes"]),
            pool.map(inspect, nodes["nodes"]),
        ))
    return report_weight_fragmentation(reports, commands=commands)


EXIT_STATE_FORMAT = (
    "state={{.State.Status}} exit={{.State.ExitCode}} oom={{.State.OOMKilled}} "
    "finished={{.State.FinishedAt}} image_id={{.Image}}"
)


def command_status(args: argparse.Namespace) -> int:
    cluster, nodes, _ = configuration(args)
    name = cluster["container"]["name"]
    failed = False
    for node in nodes["nodes"]:
        result = run_ssh(
            nodes,
            node,
            "docker",
            "ps",
            "--filter",
            f"name=^{name}$",
            "--format",
            "{{.Names}}|{{.Image}}|{{.Status}}",
        )
        guard = run_ssh(
            nodes,
            node,
            "systemctl",
            "is-active",
            f"{name}-memguard.service",
        )
        output = result.stdout.strip()
        if result.returncode:
            output = f"rank={node['rank']} docker ps failed (exit={result.returncode})"
        elif not output:
            state = run_ssh(nodes, node, "docker", "inspect", "--format", EXIT_STATE_FORMAT, name)
            detail = state.stdout.strip() if not state.returncode else f"inspect exit={state.returncode}"
            output = f"rank={node['rank']} not running ({detail})"
        guard_state = guard.stdout.strip() or f"unavailable(exit={guard.returncode})"
        print(f"{node['name']}\t{output or 'not running'}\tmemguard={guard_state}")
        failed |= result.returncode != 0 or not bool(result.stdout.strip())
    if failed:
        print("Check journalctl -t spark-memguard on each affected node.", file=sys.stderr)
    return int(failed)
