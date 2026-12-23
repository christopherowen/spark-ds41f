"""Send this site's API key (``set.server.api_key`` of config/site.json) from our own clients.

Without a key nothing here changes a request. With one, ``install`` covers every
``urllib.request.urlopen`` of the process: Sonar, the gates and the lab's scripts all use it.
The key goes to this site's machines only, so a benchmark of another server never sends it.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import recipe as cluster_recipe  # noqa: E402

LOOPBACK = {"localhost", "127.0.0.1", "::1"}
# Has a child Python process install the key at its start (scripts/_sonar_boot).
INSTALL_ENV = "SPARK_DS41F_API_KEY_CLIENT"
BOOT_DIR = ROOT / "scripts" / "_sonar_boot"


def site_hosts() -> set[str]:
    """This machine and the nodes of the site's node maps, by every name they have there."""
    hosts = set(LOOPBACK)
    for path in (ROOT / cluster_recipe.NODES_FILE, *sorted((ROOT / "config").glob("nodes*.local.json"))):
        try:
            nodes = json.loads(path.read_text(encoding="utf-8")).get("nodes", [])
        except (OSError, ValueError, AttributeError):
            continue
        hosts.update(str(node[field]).lower() for node in nodes for field in ("name", "management_ip", "control_ip")
                     if node.get(field))
    return hosts


def for_url(url: str) -> str:
    """The key a request to ``url`` needs, or "" when it needs none."""
    key = cluster_recipe.site_api_key(ROOT)
    return key if key and (urllib.parse.urlsplit(url).hostname or "") in site_hosts() else ""


class Handler(urllib.request.BaseHandler):
    """Adds the key to a request for one of ``hosts`` that has no Authorization of its own.
    A redirect to another host does not carry it."""

    def __init__(self, key: str, hosts: set[str]) -> None:
        self.key, self.hosts = key, hosts

    def http_request(self, request: urllib.request.Request) -> urllib.request.Request:
        host = (urllib.parse.urlsplit(request.full_url).hostname or "").lower()
        if host in self.hosts and not request.has_header("Authorization"):
            request.add_unredirected_header("Authorization", f"Bearer {self.key}")
        return request

    https_request = http_request


def install() -> None:
    """Send the key with every ``urlopen`` of this process that goes to this site."""
    key = cluster_recipe.site_api_key(ROOT)
    if key:
        urllib.request.install_opener(urllib.request.build_opener(Handler(key, site_hosts())))


def script_environment() -> dict[str, str] | None:
    """The environment of a lab script that calls the server: this process's own without a
    key, else one in which the script's Python installs it."""
    if not cluster_recipe.site_api_key(ROOT):
        return None
    path = os.pathsep.join([str(BOOT_DIR), str(ROOT), *filter(None, [os.environ.get("PYTHONPATH")])])
    return {**os.environ, "PYTHONPATH": path, INSTALL_ENV: "1"}
