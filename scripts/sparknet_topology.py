"""sparknet's ``topology`` package at the revision (and any topology patches) a cluster's upstream lock pins.

The fabric is rendered and validated by sparknet's own code, the same version the
image builds, so the recipe and the runtime read one version. ``sparknet.topology``
needs only the standard library. The first use of a revision fetches it from the
lock's upstream into ``~/.cache/spark-ds41f/sparknet/<revision>``; later uses import
it from there without the network. When the lock's ``patch_series`` modifies
``sparknet/topology``, those hunks are applied once into a content-addressed sibling
cache directory without re-fetching from the network.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "spark-ds41f" / "sparknet"
PATHS = ("sparknet/__init__.py", "sparknet/topology")
_LOADED: dict[str, ModuleType] = {}
_LOCK = threading.Lock()


def locked_source(upstreams: dict) -> tuple[str, str]:
    """The lock's sparknet ``(upstream, revision)``."""
    entry = upstreams["sources"]["sparknet"]
    return entry["upstream"], entry["revision"]


def _series_patch_paths(series_rel: str | None) -> list[Path]:
    if not series_rel:
        return []
    series_path = (ROOT / series_rel).resolve()
    if not series_path.is_file():
        return []
    visited: set[Path] = set()
    patches: list[Path] = []

    def walk(cur: Path) -> None:
        resolved = cur.resolve()
        if resolved in visited or not resolved.is_file():
            return
        visited.add(resolved)
        for raw in resolved.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("include") and (len(line) == 7 or line[7].isspace()):
                parts = line.split(None, 1)
                if len(parts) == 2 and parts[1].strip():
                    walk(resolved.parent / parts[1].strip())
                continue
            patch_file = (resolved.parent / line).resolve()
            if patch_file.is_file():
                patches.append(patch_file)

    walk(series_path)
    return patches


def _topology_patches(upstreams: dict) -> list[Path]:
    entry = upstreams.get("sources", {}).get("sparknet", {})
    series_rel = entry.get("patch_series") if isinstance(entry, dict) else None
    relevant: list[Path] = []
    for patch_file in _series_patch_paths(series_rel):
        text = patch_file.read_text(encoding="utf-8", errors="replace")
        if "a/sparknet/topology/" in text or "b/sparknet/topology/" in text or "sparknet/__init__.py" in text:
            relevant.append(patch_file)
    return relevant


def checkout(upstream: str, revision: str) -> Path:
    """The cached tree of ``revision`` (the package and its topology modules), fetched once."""
    target = CACHE / revision
    if (target / "sparknet" / "topology" / "__init__.py").is_file():
        return target
    CACHE.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=CACHE, prefix=".fetch-") as tmp:
        repo, tree = Path(tmp) / "repo", Path(tmp) / "tree"
        git = [
            "git",
            "-c", "advice.detachedHead=false",
            "-c", "gc.auto=0",
            "-c", "maintenance.auto=false",
            "-C", str(repo),
        ]
        try:
            subprocess.run(
                ["git", "-c", "gc.auto=0", "-c", "maintenance.auto=false", "init", "-q", str(repo)],
                check=True, capture_output=True, text=True,
            )
            subprocess.run([*git, "fetch", "-q", "--depth", "1", upstream, revision],
                           check=True, capture_output=True, text=True, timeout=120)
            fetched = subprocess.run([*git, "rev-parse", "FETCH_HEAD"], check=True,
                                     capture_output=True, text=True).stdout.strip()
            if fetched != revision:
                raise SystemExit(f"sparknet fetch from {upstream} returned {fetched}, not the locked {revision}")
            archive = subprocess.run([*git, "archive", "--format=tar", "FETCH_HEAD", *PATHS],
                                     check=True, capture_output=True).stdout
            tree.mkdir()
            subprocess.run(["tar", "-x", "-C", str(tree)], input=archive, check=True, capture_output=True)
        except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            detail = getattr(error, "stderr", "") or error
            raise SystemExit(f"cannot fetch sparknet {revision} from {upstream} into {CACHE} "
                             f"(the fabric is rendered by the locked sparknet): {str(detail).strip()}") from None
        try:
            os.replace(tree, target)
        except OSError:
            if not (target / "sparknet" / "topology" / "__init__.py").is_file():
                raise
    return target


def _patched_checkout(upstream: str, revision: str, patches: list[Path], cache_key: str) -> Path:
    target = CACHE / cache_key
    if (target / "sparknet" / "topology" / "__init__.py").is_file():
        return target
    base = checkout(upstream, revision)
    CACHE.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=CACHE, prefix=".patch-") as tmp:
        tree = Path(tmp) / "tree"
        shutil.copytree(base, tree)
        try:
            subprocess.run(
                ["git", "-c", "gc.auto=0", "-c", "maintenance.auto=false", "init", "-q", str(tree)],
                check=True, capture_output=True, text=True,
            )
            for patch_file in patches:
                subprocess.run(
                    [
                        "git", "-C", str(tree), "apply",
                        "--include=sparknet/__init__.py",
                        "--include=sparknet/topology/*",
                        str(patch_file),
                    ],
                    check=True, capture_output=True, text=True,
                )
            shutil.rmtree(tree / ".git", ignore_errors=True)
        except (OSError, subprocess.CalledProcessError) as error:
            detail = getattr(error, "stderr", "") or error
            raise SystemExit(
                f"cannot apply sparknet topology patches over {revision}: {str(detail).strip()}"
            ) from None
        try:
            os.replace(tree, target)
        except OSError:
            if not (target / "sparknet" / "topology" / "__init__.py").is_file():
                raise
    return target


def package(upstreams: dict) -> ModuleType:
    """``sparknet.topology`` at the lock's revision (plus any topology patches), imported under its own name."""
    upstream, revision = locked_source(upstreams)
    patches = _topology_patches(upstreams)
    if patches:
        h = hashlib.sha256(revision.encode("utf-8"))
        for patch_file in patches:
            h.update(b"\0")
            h.update(patch_file.read_bytes())
        digest = h.hexdigest()[:12]
        cache_key = f"{revision}-{digest}"
        mod_name = f"_sparknet_topology_{revision[:12]}_{digest}"
    else:
        cache_key = revision
        mod_name = f"_sparknet_topology_{revision[:12]}"
    if cache_key in _LOADED:
        return _LOADED[cache_key]
    with _LOCK:
        if cache_key in _LOADED:
            return _LOADED[cache_key]
        tree_dir = _patched_checkout(upstream, revision, patches, cache_key) if patches else checkout(upstream, revision)
        root = tree_dir / "sparknet" / "topology"
        spec = importlib.util.spec_from_file_location(mod_name, root / "__init__.py", submodule_search_locations=[str(root)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = module
        spec.loader.exec_module(module)
        for submodule in ("nodes", "render"):
            importlib.import_module(f"{mod_name}.{submodule}")
        _LOADED[cache_key] = module
        return module
