"""Serving rules for one GPU per Spark, over a fabric sparknet renders.

Three nodes use sparknet's direct-peer one-shot collectives
(``oneshot-direct``). Four nodes use NCCL's neighbour ring (``nccl-ring``), or
sparknet's one-shot collectives over that ring (``oneshot-ring4``) with NCCL
for larger operations. A switch carries ``oneshot-switched`` or ``nccl-switched``.

The node map, each rank's fabric environment and the live GID check come from
``sparknet.topology`` at the revision the cluster's upstream lock pins
(``scripts/sparknet_topology.py``): one renderer for the recipe and the runtime.
This module adds what serving needs on top: the vLLM settings, the node count
the kernels support, and the parallelism the transport allows.

A configuration names its transport in ``fabric.transport``. Configurations
recorded without ``fabric.transport`` ran retired legacy direct-peer collectives
(``rocenante-direct``), retired alongside ring4 and mesh4; doctor refuses them.
"""

from __future__ import annotations

import copy
import ipaddress
import json
from pathlib import Path
from types import ModuleType

import sparknet_topology

ROOT = Path(__file__).resolve().parents[1]

# vLLM's side of a neighbour ring; sparknet's RING_ENV holds NCCL's.
VLLM_RING_ENV = {
    "VLLM_ENABLE_PCIE_ALLREDUCE": "0",
    "VLLM_DISABLE_PYNCCL": "0",
}
# Node-map fields for this repository's access to a node, not the fabric.
SITE_FIELDS = ("transfer_host", "control_ip")
GID_PINS = ("NCCL_IB_GID_INDEX", "SPARKNET_ROCE_GID_INDEX")


def transport(cluster: dict) -> str | None:
    """The configured transport; None when the configuration names none."""
    return cluster.get("fabric", {}).get("transport")


# sparknet's one-shot transports and their one-shot topology. They are always
# on (no enable switch).
LOCAL = "local"
SOCKET = "nccl-socket"
CHAIN3 = "oneshot-chain3"
ONE_SHOT = {
    "oneshot-direct": "direct",
    CHAIN3: "chain3",
    "oneshot-ring4": "ring4",
    "oneshot-switched": "direct",
}
TRANSPORTS = (*ONE_SHOT, "nccl-ring", "nccl-switched", SOCKET, LOCAL)

def switched(mode: str | None) -> bool:
    return mode in ("oneshot-switched", "nccl-switched")


def chain3(mode: str | None) -> bool:
    """Three adjacent nodes of a four-node switchless ring (1 - 0 - 2, middle control node at rank 0)."""
    return mode == CHAIN3


def one_shot_topology(mode: str | None) -> str | None:
    return ONE_SHOT.get(mode)


def neighbour_ring(mode: str | None) -> bool:
    """The four-node cable loop: each rank reaches only its two neighbours."""
    return mode == "nccl-ring" or one_shot_topology(mode) == "ring4"


def is_sparknet(mode: str | None) -> bool:
    return mode in ONE_SHOT


def argument(cluster: dict, flag: str) -> str | None:
    args = cluster.get("serve_args", [])
    if flag not in args:
        return None
    i = args.index(flag) + 1
    return args[i] if i < len(args) else None


def set_argument(cluster: dict, flag: str, value: str) -> None:
    args = cluster["serve_args"]
    if flag in args:
        args[args.index(flag) + 1] = value
    else:
        args.extend([flag, value])


def fabric(cluster: dict) -> ModuleType:
    """``sparknet.topology`` at the revision the cluster's upstream lock pins."""
    path = ROOT / cluster.get("upstreams_config", "upstreams.lock.json")
    return sparknet_topology.package(json.loads(path.read_text()))


def gid_pinned(cluster: dict) -> bool:
    """Whether the configuration pins a RoCE GID slot instead of finding GIDs by address."""
    env = cluster.get("environment", {})
    return any(env.get(key) for key in GID_PINS)


def fabric_node(node: dict, *, strip_gid_index: bool = False) -> dict:
    excluded = (*SITE_FIELDS, "ssh_host", *(("roce_gid_index",) if strip_gid_index else ()))
    return {key: value for key, value in node.items() if key not in excluded}


def fabric_map(nodes: dict, *, strip_gid_index: bool = False) -> dict:
    return {**nodes, "nodes": [fabric_node(node, strip_gid_index=strip_gid_index) for node in nodes.get("nodes", [])]}


def node_environment(cluster: dict, node: dict) -> dict[str, str]:
    base = {key: str(value) for key, value in cluster["environment"].items()}
    mode = transport(cluster)
    if mode == SOCKET:
        env = {
            k: v
            for k, v in base.items()
            if not k.startswith(("SPARKNET_ROCE_", "NCCL_IB_"))
            and k != "NCCL_SWITCHLESS_BIDIRECTIONAL"
        }
        env["NCCL_IB_DISABLE"] = "1"
        env["NCCL_NET"] = "Socket"
        iface = node.get("management_interface")
        if iface:
            env.update(NCCL_SOCKET_IFNAME=iface, GLOO_SOCKET_IFNAME=iface, TP_SOCKET_IFNAME=iface)
    elif mode in TRANSPORTS and mode != LOCAL:
        sparknet = fabric(cluster)
        pinned = gid_pinned(cluster)
        clean_node = fabric_node(node, strip_gid_index=True)
        clean_base = {k: v for k, v in base.items() if k not in GID_PINS} if not pinned else base
        env = sparknet.render.node_environment({"nodes": [clean_node]}, clean_node,
                                               transport=mode, base=clean_base)
        if pinned:
            env.pop("SPARKNET_ROCE_SUBNETS", None)
            for key in GID_PINS:
                if key in base:
                    env[key] = base[key]
            if "roce_gid_index" in node:
                env["NCCL_IB_GID_INDEX"] = str(node["roce_gid_index"])
                if is_sparknet(mode):
                    env["SPARKNET_ROCE_GID_INDEX"] = str(node["roce_gid_index"])
            elif not is_sparknet(mode):
                env.pop("SPARKNET_ROCE_GID_INDEX", None)
        elif is_sparknet(mode) and "SPARKNET_ROCE_SUBNETS" not in env:
            # Each one-shot HCA's cable subnet, in which sparknet finds the HCA's GID.
            routed = sorted(hcas(cluster, node))
            declared = node.get("roce_subnets", {})
            subnets = {h: declared[h] for h in routed if h in declared}
            if subnets:
                env["SPARKNET_ROCE_SUBNETS"] = json.dumps(subnets, separators=(",", ":"))
    else:
        env = base
    env["VLLM_HOST_IP"] = control_ip(node)
    if switched(mode):
        env["SPARK_DEPLOYMENT_TRANSPORT"] = str(mode)
    return env


def control_ip(node: dict) -> str:
    """The node's control-plane IP (defaults to management_ip)."""
    return node.get("control_ip") or node["management_ip"]


def hcas(cluster: dict, node: dict) -> list[str]:
    """The node's RDMA devices for the configured transport."""
    mode = transport(cluster)
    if mode in (LOCAL, SOCKET):
        return []
    return fabric(cluster).nodes.nccl_hcas(fabric_node(node), mode)


def problems(cluster: dict, nodes: dict) -> list[str]:
    errors = []
    entries = nodes.get("nodes", [])
    mode = transport(cluster)
    pinned = gid_pinned(cluster)
    for node in entries:
        if "ssh_host" in node:
            errors.append(
                f"{node.get('name')}: ssh_host is no longer used because name is now the SSH "
                "target; either rename the node to its SSH target or add an SSH Host alias"
            )
        if "roce_gid_index" in node and mode not in (LOCAL, SOCKET):
            if not pinned:
                errors.append(
                    f"{node.get('name')}: roce_gid_index is not read by a configuration that finds GIDs by "
                    "address (NCCL and sparknet take each HCA's IPv4 RoCE v2 GID in its roce_subnets network); "
                    "delete the field"
                )
            elif type(node["roce_gid_index"]) is not int or node["roce_gid_index"] < 0:
                errors.append(f"{node.get('name')}: roce_gid_index must be a nonnegative integer")
    count = len(entries)
    if mode == LOCAL:
        if count != 1:
            errors.append(f"local deployment requires 1 node, got {count}")
    elif switched(mode) or mode == SOCKET:
        if not 2 <= count <= 8:
            errors.append(f"{mode} deployment requires 2 to 8 nodes, got {count}")
    elif count not in (2, 3, 4):
        errors.append(f"deployment requires 2, 3 or 4 nodes, got {count}")
    settings = cluster.get("environment", {})
    if mode is None:
        errors.append("fabric.transport is required; configurations without fabric.transport "
                      "use retired rocenante-direct (docs/switchless-topology.md)")
    elif mode not in TRANSPORTS:
        errors.append(f"unknown fabric transport {mode!r}")
    elif mode == LOCAL:
        if count == 1:
            head_node = entries[0]
            if not head_node.get("head"):
                errors.append("single-node deployment requires head=true on rank 0")
            if head_node.get("rank") != 0:
                errors.append("single-node deployment requires rank=0")
            if not head_node.get("name") or not head_node.get("management_ip"):
                errors.append("single-node deployment requires name and management_ip")
    elif mode == SOCKET:
        ranks = [node.get("rank") for node in entries]
        if sorted(r for r in ranks if isinstance(r, int)) != list(range(count)):
            errors.append(f"{SOCKET} requires ranks 0..{count - 1}")
        for node in entries:
            if not node.get("name") or not node.get("management_ip"):
                errors.append(f"{SOCKET} requires name and management_ip on every node")
        if "--disable-custom-all-reduce" not in cluster.get("serve_args", []):
            errors.append(f"{SOCKET} runs plain NCCL over Ethernet; it requires --disable-custom-all-reduce")
    else:
        sparknet = fabric(cluster)
        errors.extend(sparknet.nodes.problems(fabric_map(nodes, strip_gid_index=True), mode))
        check_settings = {k: v for k, v in settings.items() if k not in GID_PINS} if pinned else settings
        errors.extend(sparknet.render.environment_problems(check_settings, mode, count))
        if hasattr(sparknet.render, "base_problems"):
            errors.extend(sparknet.render.base_problems(check_settings))
    heads = [n for n in entries if n.get("head")]
    if len(heads) == 1:
        allowed_master = {heads[0].get("management_ip"), heads[0].get("control_ip")} - {None}
        if cluster.get("distributed", {}).get("master_addr") not in allowed_master:
            errors.append("distributed.master_addr must match the API head's management_ip")
    if switched(mode):
        if cluster.get("fabric", {}).get("topology") != "switched":
            errors.append(f"{mode} requires explicit fabric.topology=switched")
        for key in ("NCCL_SWITCHLESS_BIDIRECTIONAL", "NCCL_MIN_TRAFFIC_PER_CHANNEL",
                    "NCCL_THREAD_THRESHOLDS", "NCCL_ALGO", "NCCL_MIN_NCHANNELS",
                    "NCCL_P2P_NET_CHUNKSIZE",
                    "NCCL_ALGO_PLUGIN", "NCCL_TUNER_PLUGIN", "NCCL_GRAPH_FILE", "NCCL_TOPO_FILE"):
            if key in settings:
                errors.append(f"{mode} must omit stale ring/topology control {key}")
        disabled = "--disable-custom-all-reduce" in cluster.get("serve_args", [])
        if mode == "oneshot-switched" and disabled:
            errors.append(f"{mode} requires custom all-reduce enabled")
        if mode == "nccl-switched" and not disabled:
            errors.append("nccl-switched runs plain NCCL; it requires --disable-custom-all-reduce")
    elif cluster.get("fabric", {}).get("topology") == "switched":
        errors.append("fabric.topology=switched requires an explicit switched transport")
    else:
        bidirectional = settings.get("NCCL_SWITCHLESS_BIDIRECTIONAL")
        if bidirectional is not None:
            if str(bidirectional) not in ("1", "2"):
                errors.append("NCCL_SWITCHLESS_BIDIRECTIONAL must be 1 or 2")
            channels = str(settings.get("NCCL_MAX_NCHANNELS", ""))
            if str(bidirectional) == "2" and channels.isdigit() and int(channels) > 2 and int(channels) % 4 != 0:
                errors.append("NCCL_SWITCHLESS_BIDIRECTIONAL=2 needs two or a multiple of four channels")
    if mode is not None and not is_sparknet(mode) and any(k.startswith("SPARKNET_ROCE_") for k in settings):
        errors.append(f"{mode} does not run sparknet; SPARKNET_ROCE_* settings do not apply")
    if argument(cluster, "--nnodes") != str(count):
        errors.append(f"--nnodes must equal the configured node count ({count})")
    if argument(cluster, "--tensor-parallel-size") != str(count):
        errors.append(f"--tensor-parallel-size must equal the configured node count ({count})")
    if argument(cluster, "--pipeline-parallel-size") not in (None, "1"):
        errors.append("pipeline stages (--pipeline-parallel-size) are not supported; every node joins one TP group")
    try:
        spec = json.loads(argument(cluster, "--speculative-config") or "{}")
        if not isinstance(spec, dict):
            raise ValueError("expected object")
        if spec and spec.get("draft_tensor_parallel_size") != count:
            errors.append(f"draft_tensor_parallel_size must equal the tensor-parallel size ({count})")
    except (ValueError, AttributeError):
        errors.append("--speculative-config must be a JSON object")
    if neighbour_ring(mode):
        direct_mesh_mb = str(settings.get("SPARKNET_ROCE_DIRECT_MESH_MB", "0")).strip()
        roce_only = is_sparknet(mode) and (
            str(settings.get("SPARKNET_ROCE_ONLY", "0")).strip().lower() in ("1", "true", "yes", "on")
            or (direct_mesh_mb.isdigit() and int(direct_mesh_mb) > 0)
        )
        for key, value in VLLM_RING_ENV.items():
            if key == "VLLM_DISABLE_PYNCCL" and roce_only:
                continue
            actual = settings.get(key, "0") if key == "VLLM_ENABLE_PCIE_ALLREDUCE" else settings.get(key)
            if str(actual) != value:
                errors.append(f"{mode} requires {key}={value}")
        disabled = "--disable-custom-all-reduce" in cluster.get("serve_args", [])
        if mode == "nccl-ring" and not disabled:
            errors.append("nccl-ring requires --disable-custom-all-reduce")
        if is_sparknet(mode) and disabled:
            errors.append(f"{mode} requires custom all-reduce enabled")
        if "--enable-expert-parallel" in cluster.get("serve_args", []):
            errors.append(f"{mode} does not support expert-parallel all-to-all")
        for flag in ("--data-parallel-size",
                     "--decode-context-parallel-size", "--prefill-context-parallel-size"):
            if argument(cluster, flag) not in (None, "1"):
                errors.append(f"{mode} requires {flag}=1 (one TP group in cable order)")
    if mode == CHAIN3:
        head_entries = [n for n in entries if n.get("head")]
        if len(head_entries) == 1:
            head_peers = set((head_entries[0].get("roce_peer_hcas") or {}))
            if head_entries[0].get("rank") != 0 or head_peers != {"1", "2"}:
                errors.append(
                    f"{mode} requires the middle node (cabled to both end nodes) to be the control node (rank 0, head=true)"
                )
        if "NCCL_SWITCHLESS_BIDIRECTIONAL" in settings:
            errors.append(f"{mode} must omit NCCL_SWITCHLESS_BIDIRECTIONAL")
        # The chain3 PyNCCL relay covers some collectives (all-gather, rank-order
        # exchange) but not every fallback: PyNcclCommunicator.all_to_all_rows
        # still opens direct end-to-end QPs for world 3. chain3 therefore runs
        # fail-closed SparkNet RoCE-only (one-shot + DirectMesh).
        if settings.get("VLLM_DISABLE_PYNCCL") != "1":
            errors.append(
                f"{mode} currently requires VLLM_DISABLE_PYNCCL=1 "
                "(RoCE-only; the PyNCCL chain3 fallback is not complete)"
            )
        if str(settings.get("VLLM_ENABLE_PCIE_ALLREDUCE", "0")) != "0":
            errors.append(f"{mode} requires VLLM_ENABLE_PCIE_ALLREDUCE=0")
        disabled = "--disable-custom-all-reduce" in cluster.get("serve_args", [])
        if disabled:
            errors.append(f"{mode} requires custom all-reduce enabled")
        if "--enable-expert-parallel" in cluster.get("serve_args", []):
            errors.append(f"{mode} does not support expert-parallel all-to-all")
        for flag in ("--pipeline-parallel-size", "--data-parallel-size",
                     "--decode-context-parallel-size", "--prefill-context-parallel-size"):
            if argument(cluster, flag) not in (None, "1"):
                errors.append(f"{mode} requires {flag}=1 (one TP group in chain order)")
    return errors


def ipv4_roce_v2_gids(output: str) -> dict[str, list[tuple[int, ipaddress.IPv4Address]]]:
    """Each HCA's IPv4 RoCE v2 GIDs, (index, address) by index, from ``hca index type gid ndev`` lines."""
    found: dict[str, list[tuple[int, ipaddress.IPv4Address]]] = {}
    for line in output.splitlines():
        fields = line.split()
        if len(fields) < 4 or not fields[1].isdigit():
            continue
        found.setdefault(fields[0], [])
        if fields[2] != "RoCEv2":
            continue
        try:
            address = ipaddress.IPv6Address(fields[3]).ipv4_mapped
        except ipaddress.AddressValueError:
            continue
        if address is not None:
            found[fields[0]].append((int(fields[1]), address))
    return {hca: sorted(gids) for hca, gids in found.items()}


def gid_subnet_problems(*args: object) -> list[str]:
    """Each cable HCA's port must carry exactly one IPv4 RoCE v2 GID, in its cable's subnet, at any index.

    sparknet needs one in the subnet. NCCL scans without a per-port range and
    takes the lowest-index IPv4 RoCE v2 GID, so a second one on the port could
    become NCCL's source address.
    """
    if len(args) == 2:
        node, output = args  # type: ignore[misc]
    elif len(args) == 3 and isinstance(args[1], dict):
        _, node, output = args  # type: ignore[misc]
    elif len(args) == 3 and isinstance(args[0], dict):
        node, _, output = args  # type: ignore[misc]
    elif len(args) == 4:
        _, node, _, output = args  # type: ignore[misc]
    else:
        raise TypeError(f"gid_subnet_problems expects (node, output), got {len(args)} arguments")
    assert isinstance(node, dict) and isinstance(output, str)
    gids = ipv4_roce_v2_gids(output)
    missing = {line.split()[0] for line in output.splitlines() if line.split()[1:] == ["missing"]}
    errors = []
    for hca, subnet in node.get("roce_subnets", {}).items():
        if hca in missing:
            continue  # reported with the devices
        network = ipaddress.IPv4Network(subnet)
        present = gids.get(hca, [])
        inside = [(i, a) for i, a in present if a in network]
        outside = ", ".join(f"{a} at index {i}" for i, a in present if a not in network)
        label = f"{node['name']}: {hca}"
        if not inside:
            errors.append(f"{label} has no IPv4 RoCE v2 GID in its cable subnet {subnet}"
                          + (f" (it has {outside})" if outside else "") + "; check the link's address and cable")
        elif len(inside) > 1:
            errors.append(f"{label} has {len(inside)} IPv4 RoCE v2 GIDs in {subnet} (indices "
                          f"{', '.join(str(i) for i, _ in inside)}); its port needs one address there")
        elif outside:
            errors.append(f"{label} also has an IPv4 RoCE v2 GID outside {subnet} ({outside}); NCCL takes the "
                          "lowest-index one, so give the port only its cable's address")
    return errors


def chain3_node_map(ring4_nodes: dict, keep: tuple[int, int, int] = (0, 1, 2)) -> dict:
    """Derive a 3-node open-chain node map (1 - 0 - 2) from a 4-node ring map.

    ``keep`` names three adjacent ring ranks ``(left, middle, right)`` in cable
    order (default ``(0, 1, 2)``). The middle node ``keep[1]`` is always assigned
    ``rank = 0`` and ``head = True`` (the control/API head and one-shot / DirectMesh
    relay), while ``keep[0]`` and ``keep[2]`` become end ranks ``1`` and ``2`` with
    ``head = False``, dropping cables to the excluded fourth node so a 4-node ring
    can serve TP=3 with zero physical recabling.
    """
    entries = ring4_nodes.get("nodes", [])
    if len(entries) != 4:
        raise ValueError(f"chain3_node_map requires a 4-node ring map, got {len(entries)} nodes")
    if len(keep) != 3 or len(set(keep)) != 3 or any(r not in (0, 1, 2, 3) for r in keep):
        raise ValueError(f"keep must name 3 distinct ring ranks in 0..3, got {keep!r}")
    if (keep[1] - keep[0]) % 4 not in (1, 3) or (keep[2] - keep[1]) % 4 not in (1, 3):
        raise ValueError(f"keep ranks {keep!r} must be three adjacent nodes in ring order")
    by_rank = {int(entry["rank"]): entry for entry in entries}
    left_old, mid_old, right_old = keep
    ordered_old = (mid_old, left_old, right_old)
    remap = {mid_old: 0, left_old: 1, right_old: 2}
    kept_nodes = []
    for new_rank, old_rank in enumerate(ordered_old):
        node = json.loads(json.dumps(by_rank[old_rank]))
        node["rank"] = new_rank
        node["head"] = new_rank == 0
        expected_old = [left_old, right_old] if new_rank == 0 else [mid_old]
        old_peers = node.get("roce_peer_hcas") or {}
        new_peers = {
            str(remap[p]): list(old_peers[str(p)])
            for p in expected_old
            if str(p) in old_peers
        }
        node["roce_peer_hcas"] = dict(sorted(new_peers.items(), key=lambda item: int(item[0])))
        kept_hcas = {h for route in new_peers.values() for h in route}
        if "roce_subnets" in node:
            node["roce_subnets"] = {
                h: net for h, net in node["roce_subnets"].items() if h in kept_hcas
            }
        kept_nodes.append(node)
    out = {k: json.loads(json.dumps(v)) for k, v in ring4_nodes.items() if k != "nodes"}
    out["nodes"] = kept_nodes
    return out


def _is_chain3_map(nodes: dict) -> bool:
    entries = nodes.get("nodes", [])
    if len(entries) != 3:
        return False
    by_rank = {n.get("rank"): n for n in entries if isinstance(n.get("rank"), int)}
    if set(by_rank) != {0, 1, 2}:
        return False
    return (
        bool(by_rank[0].get("head"))
        and not by_rank[1].get("head")
        and not by_rank[2].get("head")
        and set((by_rank[0].get("roce_peer_hcas") or {})) == {"1", "2"}
        and set((by_rank[1].get("roce_peer_hcas") or {})) == {"0"}
        and set((by_rank[2].get("roce_peer_hcas") or {})) == {"0"}
    )


def candidate(base: dict, nodes: dict, nodes_path: str) -> dict:
    result = copy.deepcopy(base)
    count = len(nodes["nodes"])
    result["nodes_config"] = nodes_path
    result["deployment"]["launch_enabled"] = False
    result["deployment"].pop("branch", None)
    result["distributed"]["master_addr"] = next(control_ip(n) for n in nodes["nodes"] if n.get("head"))
    for flag in ("--tensor-parallel-size", "--nnodes"):
        set_argument(result, flag, str(count))
    spec = json.loads(argument(result, "--speculative-config") or "{}")
    if spec:
        spec["draft_tensor_parallel_size"] = count
        set_argument(result, "--speculative-config", json.dumps(spec, separators=(",", ":")))
    switched_map = any("roce_hcas" in n and "roce_peer_hcas" not in n for n in nodes.get("nodes", []))
    if switched_map and not switched(transport(result)):
        result["fabric"] = {"transport": "oneshot-switched", "topology": "switched"}
        result.pop("benchmark_reference", None)
        for key in ("NCCL_SWITCHLESS_BIDIRECTIONAL", "NCCL_MIN_TRAFFIC_PER_CHANNEL",
                    "NCCL_THREAD_THRESHOLDS", "NCCL_ALGO", "NCCL_MIN_NCHANNELS",
                    "NCCL_P2P_NET_CHUNKSIZE",
                    "NCCL_ALGO_PLUGIN", "NCCL_TUNER_PLUGIN", "NCCL_GRAPH_FILE", "NCCL_TOPO_FILE",
                    "NCCL_COLLNET_ENABLE", "NCCL_CUMEM_HOST_ENABLE", "NCCL_GIN_ENABLE",
                    "NCCL_IB_SUBNET_PREFIX_LEN", "NCCL_MNNVL_ENABLE", "NCCL_PAT_ENABLE",
                    "NCCL_RMA_DISABLE", "NCCL_RUNTIME_CONNECT"):
            result["environment"].pop(key, None)
        result["environment"].update({
            "NCCL_BUFFSIZE": "1048576",
            "NCCL_CUMEM_ENABLE": "0",
            "NCCL_MAX_NCHANNELS": "8",
            "SPARKNET_ROCE_ALLGATHER_MAX_BYTES": "4194304",
        })
        if "--disable-custom-all-reduce" in result["serve_args"]:
            result["serve_args"].remove("--disable-custom-all-reduce")
    elif count == 3 and _is_chain3_map(nodes) and not switched(transport(result)):
        result["fabric"] = {"transport": CHAIN3}
        result.pop("benchmark_reference", None)
        result["environment"].pop("NCCL_SWITCHLESS_BIDIRECTIONAL", None)
        result["environment"].update({
            **fabric(result).render.RING_ENV,
            "VLLM_DISABLE_PYNCCL": "1",
            "VLLM_ENABLE_PCIE_ALLREDUCE": "0",
            "NCCL_MIN_NCHANNELS": "4",
            "NCCL_MAX_NCHANNELS": "4",
        })
        if "--disable-custom-all-reduce" in result["serve_args"]:
            result["serve_args"].remove("--disable-custom-all-reduce")
    elif count == 4 and not switched(transport(result)):
        result["fabric"] = {"transport": "nccl-ring"}
        result["environment"].update({**fabric(result).render.RING_ENV, **VLLM_RING_ENV,
                                      "NCCL_MIN_NCHANNELS": "1", "NCCL_MAX_NCHANNELS": "1"})
        # The NCCL ring runs no one-shot collectives: the base's sparknet settings go.
        for key in [k for k in result["environment"] if k.startswith("SPARKNET_ROCE_")]:
            del result["environment"][key]
        if "--disable-custom-all-reduce" not in result["serve_args"]:
            result["serve_args"].append("--disable-custom-all-reduce")
    errors = problems(result, nodes)
    if errors:
        raise ValueError("\n".join(errors))
    return result
