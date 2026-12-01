#!/usr/bin/env python3
"""Write a node map from the cluster details NVIDIA Sync's Cluster Assistant saves.

A site that cables and addresses its Sparks with NVIDIA Sync has a
``cluster_details.yaml``: each device's SSH alias and the address of every cabled
interface. Two interfaces in one subnet are the two ends of a cable path, so the file
holds everything a node map (``config/nodes.json``) needs except the management
addresses, which Sync does not record: name one per device.

A node's ``name`` is the name it is reached by over SSH, from every node and from
itself. Sync's aliases (``Spark-1``) are entries Sync writes in ``~/.ssh/config``:
they point at the cable addresses, and a node has none for itself. ``--hostname``
names a device by the name it already has on the management network instead.

The first device is the head (rank 0) unless ``--head`` names another. On a
four-node ring the ranks follow the cables round the ring from the head.

Usage:
  scripts/sync_node_map.py cluster_details.yaml \\
      --management-ip Spark-1=192.0.2.71 --management-ip Spark-2=192.0.2.72 \\
      --management-ip Spark-3=192.0.2.73 \\
      [--hostname Spark-1=spark-a1b2 --hostname Spark-2=spark-c3d4 --hostname Spark-3=spark-e5f6] \\
      [--ssh-user USER] [--head ALIAS] [--out config/nodes.json]

Without ``--out`` the map is printed. An existing file is the site's own and is kept.
Check the result with ``bin/spark doctor``, then ``bin/spark doctor --live``.
"""

from __future__ import annotations

import argparse
import getpass
import ipaddress
import json
import re
import sys
from pathlib import Path

KEY = re.compile(r"^([A-Za-z_][\w.-]*):(?:\s+(.*))?$")
INTERFACE = re.compile(r"^en(.+?)np\d+$")


def _scalar(text: str):
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        return text[1:-1]
    return {"[]": [], "{}": {}, "null": None, "~": None, "true": True, "false": False}.get(text, text)


def parse_details(text: str):
    """The block mappings, block sequences and plain scalars Sync writes; nothing more of
    YAML. Anything else in the file stops with the line that holds it."""
    tokens = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith(("#", "---", "```")):
            continue
        if "\t" in line[: len(line) - len(line.lstrip())]:
            raise SystemExit(f"line {number}: tabs in the indentation")
        tokens.append([len(line) - len(line.lstrip(" ")), line.strip(), number])

    def block(at: int, indent: int):
        return sequence(at, indent) if tokens[at][1].startswith("-") else mapping(at, indent)

    def sequence(at: int, indent: int):
        items = []
        while at < len(tokens) and tokens[at][0] == indent and tokens[at][1].startswith("-"):
            rest = tokens[at][1][1:].strip()
            if not rest:
                value, at = block(at + 1, tokens[at + 1][0])
            elif KEY.match(rest):
                tokens[at][0], tokens[at][1] = indent + 2, rest
                value, at = mapping(at, indent + 2)
            else:
                value, at = _scalar(rest), at + 1
            items.append(value)
        return items, at

    def mapping(at: int, indent: int):
        entries = {}
        while at < len(tokens) and tokens[at][0] == indent and not tokens[at][1].startswith("- "):
            found = KEY.match(tokens[at][1])
            if not found:
                raise SystemExit(f"line {tokens[at][2]}: expected `key: value`, found {tokens[at][1]!r}")
            key, rest = found[1], found[2]
            at += 1
            if rest not in (None, ""):
                entries[key] = _scalar(rest)
            elif at < len(tokens) and (tokens[at][0] > indent
                                       or (tokens[at][0] == indent and tokens[at][1].startswith("-"))):
                entries[key], at = block(at, tokens[at][0])
            else:
                entries[key] = None
        return entries, at

    if not tokens:
        raise SystemExit("the cluster details file is empty")
    document, at = block(0, tokens[0][0])
    if at != len(tokens):
        raise SystemExit(f"line {tokens[at][2]}: unexpected indentation")
    return document


def roce_device(interface: str) -> str:
    """The RoCE device of a ConnectX port's network interface (``enp1s0f0np0`` is
    ``rocep1s0f0``), the name ``rdma link`` shows and the node map records."""
    found = INTERFACE.match(interface)
    if not found:
        raise SystemExit(f"cannot name the RoCE device of interface {interface!r}: expected en<port>np<N>")
    return "roce" + found[1]


def node_map(details: dict, management: dict[str, str], ssh_user: str, head: str | None = None,
             hostnames: dict[str, str] | None = None) -> dict:
    """The node map of Sync's ``details``. ``management`` and ``hostnames`` are keyed by
    Sync's alias; a device ``hostnames`` leaves out keeps its alias as its name."""
    devices = details.get("devices") if isinstance(details, dict) else None
    if not isinstance(devices, list) or not devices:
        raise SystemExit("the file lists no devices: is it Sync's cluster_details.yaml?")
    aliases = [device.get("sshAlias") for device in devices]
    if None in aliases or len(set(aliases)) != len(aliases):
        raise SystemExit("every device needs its own sshAlias")
    hostnames = hostnames or {}
    for option, named in (("--management-ip", management), ("--hostname", hostnames)):
        unknown = [alias for alias in named if alias not in aliases]
        if unknown:
            raise SystemExit(f"{option} names {', '.join(unknown)}, which the file does not list; "
                             f"its devices are {', '.join(aliases)}")
    names = {alias: hostnames.get(alias, alias) for alias in aliases}
    if len(set(names.values())) != len(names):
        raise SystemExit("every node needs its own name; --hostname gives "
                         + ", ".join(f"{alias}={name}" for alias, name in names.items()))
    # The head may be named either way: by Sync's alias or by the name it is given here.
    head = next((alias for alias, name in names.items() if name == head), head) or aliases[0]
    if head not in aliases:
        raise SystemExit(f"--head {head} is not a device; the file has {', '.join(aliases)}")
    unaddressed = [alias for alias in aliases if alias not in management]
    if unaddressed:
        raise SystemExit("Sync does not record management addresses; add "
                         + " ".join(f"--management-ip {alias}=<ip>" for alias in unaddressed))

    cables: dict[str, list[tuple[str, str]]] = {}
    for device in devices:
        for interface in device.get("interfaces") or []:
            if interface.get("ip"):
                network = str(ipaddress.ip_interface(interface["ip"]).network)
                cables.setdefault(network, []).append((device["sshAlias"], roce_device(interface["name"])))
    peers: dict[str, dict[str, list[str]]] = {alias: {} for alias in aliases}
    subnets: dict[str, dict[str, str]] = {alias: {} for alias in aliases}
    for network, ends in cables.items():
        if len(ends) != 2 or ends[0][0] == ends[1][0]:
            raise SystemExit(f"subnet {network} does not join exactly two devices: "
                             + ", ".join(f"{alias} {device}" for alias, device in ends))
        for (alias, device), (other, _) in (ends, ends[::-1]):
            peers[alias].setdefault(other, []).append(device)
            subnets[alias][device] = network

    order = [head, *(alias for alias in aliases if alias != head)]
    if len(aliases) == 4 and all(len(peers[alias]) == 2 for alias in aliases):
        # A ring's ranks follow its cables: each rank is cabled to the next.
        order = [head]
        while len(order) < 4:
            following = [alias for alias in aliases if alias in peers[order[-1]] and alias not in order]
            if not following:
                raise SystemExit("the four devices are not cabled as one ring")
            order.append(following[0])
    rank = {alias: index for index, alias in enumerate(order)}
    return {
        "schema_version": 1,
        "ssh_user": ssh_user,
        "nodes": [
            {
                "name": names[alias],
                "rank": rank[alias],
                "management_ip": management[alias],
                "head": alias == head,
                "roce_peer_hcas": {
                    str(rank[other]): sorted(found, key=str.lower)
                    for other, found in sorted(peers[alias].items(), key=lambda item: rank[item[0]])
                },
                "roce_subnets": {device: subnets[alias][device]
                                 for device in sorted(subnets[alias], key=lambda name: (name[-1], name.lower()))},
            }
            for alias in order
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("details", help="NVIDIA Sync's cluster_details.yaml")
    parser.add_argument("--management-ip", action="append", default=[], metavar="ALIAS=IP",
                        help="a device's management address; once per device")
    parser.add_argument("--hostname", action="append", default=[], metavar="ALIAS=NAME",
                        help="the name a device is reached by over SSH, in place of Sync's alias; "
                             "once per device")
    parser.add_argument("--ssh-user", default=getpass.getuser(), help="the nodes' user (default: yours)")
    parser.add_argument("--head", help="the head node, by sshAlias or --hostname name (default: the first device)")
    parser.add_argument("--out", help="write the map here instead of printing it")
    args = parser.parse_args(argv)
    management, hostnames = {}, {}
    for entry in args.management_ip:
        alias, separator, address = entry.partition("=")
        if not separator:
            parser.error(f"--management-ip takes ALIAS=IP, not {entry!r}")
        management[alias] = str(ipaddress.ip_address(address))
    for entry in args.hostname:
        alias, separator, name = entry.partition("=")
        if not separator or not name:
            parser.error(f"--hostname takes ALIAS=NAME, not {entry!r}")
        hostnames[alias] = name
    nodes = node_map(parse_details(Path(args.details).read_text(encoding="utf-8")),
                     management, args.ssh_user, args.head, hostnames)
    kept = [node["name"] for node in nodes["nodes"] if node["name"] not in hostnames.values()]
    if kept:
        # To stderr: without --out the map itself is the output.
        print(f"note: {', '.join(kept)} {'keeps' if len(kept) == 1 else 'keep'} Sync's alias as a name. A node's name is its SSH "
              "target from every node and from itself, and Sync writes no alias for a node on "
              "that node; if `bin/spark doctor --live` cannot resolve one, name the device with "
              "--hostname ALIAS=NAME", file=sys.stderr)
    text = json.dumps(nodes, indent=2) + "\n"
    if not args.out:
        sys.stdout.write(text)
        return 0
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists and is kept: it is this site's node map. Remove it first to replace it")
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out}; check it with `bin/spark doctor`, then `bin/spark doctor --live`")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
