"""Which code a start puts into the engine: the image's, or what the profile mounts over it.

An image carries the spark_ds41 it was built from as a label, the profile names the label it
expects, and the checkout has a package of its own. ``planned_code`` compares the three before a
start: an engine must not run older code than the checkout it is started from without saying so.
The patched sources (vLLM, TileLang, SparkNet) are compared by the doctor, series against source
manifest (``source_identifier_problems``) and manifest against profile."""

from __future__ import annotations

import concurrent.futures
import json
import re
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import NamedTuple


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import source_labels

from .config import *  # noqa: F401,F403
from .doctor import *  # noqa: F401,F403
from .cluster import *  # noqa: F401,F403
from .build import *  # noqa: F401,F403

DIST_PACKAGES = "/usr/local/lib/python3.14/dist-packages"
CODE_TARGET = re.compile(r"/usr/local/lib/python3\.\d+/dist-packages/(spark_ds41|vllm|tilelang|sparknet)(?:/(.+))?")
PROMOTED_LOCK = "upstreams.lock.json"

# Git's own name of a file or folder, so that `git` finds the commit it is from. Folders that git
# cannot hold and Python's compiled files do not count.
GIT_NAMES = r'''
import hashlib, os, sys
def name(kind, body):
    return hashlib.sha1(b"%s %d\0" % (kind, len(body)) + body).digest()
def entry(path):
    if os.path.islink(path):
        return b"120000", name(b"blob", os.fsencode(os.readlink(path)))
    if not os.path.isdir(path):
        with open(path, "rb") as file:
            body = file.read()
        return (b"100755" if os.stat(path).st_mode & 0o100 else b"100644"), name(b"blob", body)
    found = []
    for item in os.listdir(path):
        if item == "__pycache__" or item.endswith(".pyc"):
            continue
        mode, digest = entry(os.path.join(path, item))
        if digest != name(b"tree", b""):
            item = os.fsencode(item)
            found.append((item + b"/" * (mode == b"40000"), mode + b" " + item + b"\0" + digest))
    return b"40000", name(b"tree", b"".join(line for _, line in sorted(found)))
for path in sys.argv[1:]:
    try:
        print(entry(os.path.realpath(path))[1].hex())
    except OSError:
        print("-")
'''


class CodeMount(NamedTuple):
    source: str  # on the node
    project: str
    inside: str  # the file or folder within the project's package; empty for all of it

    @property
    def target(self) -> str:
        return f"{self.project}/{self.inside}".rstrip("/")


class PlannedCode(NamedTuple):
    lines: list[str]  # for the plan
    findings: list[str]
    record: dict  # for the container's label, and with it for every report of the run


def code_mounts(cluster: dict) -> list[CodeMount]:
    """The profile's mounts that replace code of the image."""
    found = []
    for source, target, _ in cluster.get("container", {}).get("mounts", []):
        match = CODE_TARGET.fullmatch(target.rstrip("/"))
        if match:
            found.append(CodeMount(host_path(cluster, source), match[1], match[2] or ""))
    return found


def git_lines(*command: str, stdin: str | None = None) -> list[str]:
    result = subprocess.run(["git", *command], cwd=ROOT, text=True, input=stdin,
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False)
    return result.stdout.splitlines()


def commit_with_object(name: str, path: str) -> str | None:
    """A commit whose ``path`` is the git object ``name``: this checkout's own, else the newest
    one this repository knows."""
    if git_lines("rev-parse", "--verify", "--quiet", f"HEAD:{path}") == [name]:
        return repository_revision()
    commits = git_lines("log", "--all", "--format=%H", "--", path)
    objects = git_lines("cat-file", "--batch-check=%(objectname)",
                        stdin="".join(f"{commit}:{path}\n" for commit in commits))
    return next((commit for commit, found in zip(commits, objects) if found == name), None)


def package_digest_at(commit: str, path: str) -> str | None:
    """``tree_digest`` of the package as ``commit`` has it."""
    with tempfile.TemporaryDirectory() as folder:
        archive = Path(folder) / "package.tar"
        if subprocess.run(["git", "archive", "-o", str(archive), commit, path], cwd=ROOT,
                          stderr=subprocess.DEVNULL, check=False).returncode:
            return None
        with tarfile.open(archive) as tar:
            tar.extractall(folder, filter="data")
        return tree_digest(Path(folder) / path)


def commit_with_package(digest: str, path: str) -> str | None:
    """The commit with the package that an image's label names. A lock recorded the label
    together with the package or right after it, so its commit has it."""
    recorded = git_lines("log", "-m", "--all", "--reverse", "--format=%H", f"-S{digest}", "--", "*upstreams.lock.json")
    seen: list[str] = []
    for commit in recorded:
        if commit not in seen:
            seen.append(commit)
            if len(seen) == 5:
                break
    return next((commit for commit in seen if package_digest_at(commit, path) == digest), None)


def files_not_run(commit: str, path: str, mounts: list[CodeMount]) -> list[str]:
    """The files of the package that this checkout has otherwise than ``commit``, and that no
    mount replaces. Tests and text are not run."""
    changed = []
    for name in git_lines("diff", "--name-only", "--no-renames", commit, "--", path):
        inside = name.removeprefix(f"{path}/")
        if inside.startswith("tests/") or inside.endswith(".md"):
            continue
        if not any(f"spark_ds41/{mount.inside}" == inside or inside.startswith(f"spark_ds41/{mount.inside}/")
                   for mount in mounts if mount.project == "spark_ds41"):
            changed.append(inside)
    return changed


def released_lock(cluster: dict) -> bool:
    """Whether the profile runs a released image. Such an image never changes, and every later
    checkout starts it as it is."""
    lock = cluster.get("upstreams_config") or PROMOTED_LOCK
    return lock == PROMOTED_LOCK or lock.startswith("releases/")


def image_package(cluster: dict, upstreams: dict, cluster_config: str, mounts: list[CodeMount]) -> PlannedCode:
    """The spark_ds41 of the image against the checkout's."""
    source = upstreams.get("sources", {}).get("spark_ds41") or {}
    digest = source_labels.get(cluster.get("container", {}).get("expected_labels", {}), "spark_ds41.tree")
    path = source.get("path")
    if not digest or not path or not (ROOT / path).is_dir():
        return PlannedCode([], [], {})
    record = {"image": {"spark_ds41": digest}}
    here = tree_digest(ROOT / path)
    if here == digest:
        record["image"]["commit"] = repository_revision()
        return PlannedCode([f"spark_ds41 {digest[:12]} of the image, the same as this checkout's"], [], record)
    commit = commit_with_package(digest, path)
    record["image"]["commit"] = commit
    what = f"spark_ds41 {digest[:12]} of the image, " + (f"from commit {commit[:12]}" if commit else "from no commit known here")
    if released_lock(cluster):
        line = f"{what}: a released image, not this checkout's package {here[:12]}"
        own = cluster_config.startswith(("config/", "releases/"))
        return PlannedCode([line], [] if own else [Warn(line)], record)
    changed = files_not_run(commit, path, mounts) if commit else None
    if changed == []:
        rest = "in tests, in text or in what is mounted" if mounts else "in tests or text"
        return PlannedCode([f"{what}: this checkout's package differs only {rest}"], [], record)
    files = "" if changed is None else (
        f": {len(changed)} files differ ({', '.join(changed[:4])}{', ...' if len(changed) > 4 else ''})")
    finding = (
        f"the engine would run {what}, not this checkout's package {here[:12]}{files}. Build the image of this "
        f"checkout (bin/spark --cluster-config {cluster_config} build prepare --lock, then build image --apply), or "
        f"mount the package over the image's: container.mounts [\"{{checkout}}/{path}/spark_ds41\", "
        f"\"{DIST_PACKAGES}/spark_ds41\", \"ro\"]"
        + (f". To run the image as it is, deploy commit {commit[:12]}" if commit else "")
    )
    return PlannedCode([what], [finding], record)


def label_problems(cluster: dict, upstreams: dict, cluster_config: str, replaced: set[str]) -> list[str]:
    """The trees the profile expects in the image against those its lock names, but for what is
    ``replaced`` whole by a mount: an arm may put its package over an older image."""
    labels = cluster.get("container", {}).get("expected_labels", {})
    problems = []
    for name, source in upstreams.get("sources", {}).items():
        named, wanted = source_labels.get(labels, f"{name}.tree"), source.get("expected_tree")
        if named and wanted and named != wanted and name not in replaced:
            problems.append(
                f"the profile expects an image with {name} {named[:12]}, and its lock names {wanted[:12]}: "
                f"bin/spark --cluster-config {cluster_config} build prepare --lock"
            )
    return problems


def mounted_code(cluster: dict, nodes: dict, upstreams: dict, mounts: list[CodeMount]) -> PlannedCode:
    """What the profile mounts over the image's code, read on every node."""
    def names(node: dict) -> list[str]:
        result = run_ssh(nodes, node, "python3", "-c", GIT_NAMES, *(mount.source for mount in mounts))
        found = result.stdout.split() if result.returncode == 0 else []
        return found if len(found) == len(mounts) else ["-"] * len(mounts)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(nodes["nodes"])) as pool:
        by_node = dict(zip((node["name"] for node in nodes["nodes"]), pool.map(names, nodes["nodes"])))
    package = (upstreams.get("sources", {}).get("spark_ds41") or {}).get("path", "packages/spark_ds41")
    lines, findings, record = [], [], []
    for at, mount in enumerate(mounts):
        found = {name: objects[at] for name, objects in by_node.items()}
        if "-" in found.values():
            unread = ", ".join(name for name, value in found.items() if value == "-")
            findings.append(f"{unread}: cannot read {mount.source}, which the profile mounts over {mount.target}")
            continue
        if len(set(found.values())) > 1:
            findings.append(f"the nodes would run different code in {mount.target}: "
                            + ", ".join(f"{name} {value[:12]}" for name, value in found.items()))
            continue
        name = next(iter(found.values()))
        commit = commit_with_object(name, f"{package}/{mount.target}") if mount.project == "spark_ds41" else None
        line = f"{mount.target} {name[:12]} mounted from {mount.source}, " + (
            f"as in commit {commit[:12]}" if commit else "from no commit known here")
        lines.append(line)
        if commit is None:
            findings.append(Warn(f"{line}: the run's results cannot be traced to published code"))
        record.append({"target": mount.target, "git": name, "commit": commit})
    return PlannedCode(lines, findings, {"mounts": record} if record else {})


def planned_code(cluster: dict, nodes: dict, upstreams: dict, cluster_config: str, *,
                 reach_nodes: bool = True) -> PlannedCode:
    """The code this start would run, for the plan, the preflight and the container's label."""
    mounts = code_mounts(cluster)
    replaced = {mount.project for mount in mounts if not mount.inside}
    parts = [PlannedCode([], label_problems(cluster, upstreams, cluster_config, replaced), {})]
    if "spark_ds41" not in replaced:
        parts.append(image_package(cluster, upstreams, cluster_config, mounts))
    if mounts and reach_nodes:
        parts.append(mounted_code(cluster, nodes, upstreams, mounts))
    record = {key: value for part in parts for key, value in part.record.items()}
    return PlannedCode([line for part in parts for line in part.lines],
                       [finding for part in parts for finding in part.findings], record)


def recorded_code(label: str) -> dict | None:
    """What ``CODE_LABEL`` of a running container says; None for one started before it existed."""
    try:
        code = json.loads(label)
    except ValueError:
        return None
    return code if isinstance(code, dict) else None
