#!/usr/bin/env python3
"""Experiment windows, runs and kernel-lab jobs on the Spark cluster.

usage (on dgx1, from the deployment checkout):
  scripts/lab.py window open [--minutes M] [--note TEXT] [--production-config PATH]   (M=0: no cap)
  scripts/lab.py window status
  scripts/lab.py window close [--production-config PATH]
  scripts/lab.py run SPEC.json [--dry-run] [--keep-open] [--production-config PATH]
  scripts/lab.py queue add SPEC.json      (queue a spec for the open or next window)
  scripts/lab.py queue run [--idle-minutes M] [--minutes M] [--production-config PATH]   (0: never)
  scripts/lab.py queue status
  scripts/lab.py report RUN               (the run's table and each step's node telemetry)
  scripts/lab.py kernel-local BUNDLE_DIR [--out DIR] [--dry-run]   (on any node, cluster stopped)
  scripts/lab.py watchdog [--max-age SECONDS] [--once]

A window holds the cluster for one experiment session. While it is open the hold file
(~/spark-hold.json on dgx1) names this runner as holder; other agents must not stop,
restart, sync or benchmark the cluster, and this runner refuses to open a window over a
hold someone else wrote. Jobs inside a window run back to back with no restore of the
promoted service in between; the window closes (production booted, doctor --live, hold
removed) when the run ends, when someone writes ~/spark-request.json, or when it is closed
(window close). It has no time cap unless one is asked for (--minutes M; the hold's
expected_end is null without one), so no job is cut short by a clock. A watchdog started
with the window closes it if the runner stops refreshing the heartbeat.

The production profile is the cluster configuration a window restores and whose node map
every cluster action uses (--production-config, default config/cluster.json). A window
opens only while that profile is the live cluster, records it in the hold file as
"production_config", and every later command in the window (close, watchdog, runs, the
queue) follows the record.

A queue runner opens one window and runs queued specs back to back (oldest first), so the
cluster keeps working while results are read and the next spec is written. An empty
queue keeps the window held for the next spec; --idle-minutes M closes it after M idle
minutes instead. Terminal lines for watchers:
"QUEUE job <name> done|failed", "QUEUE idle", "QUEUE closed". A "sync" job moves the node
checkouts to origin/main between jobs, so newly published arms can join an open window.

A run spec is JSON: {"experiment": "experiments/<dir>", "run": "rec6", "jobs": [...]} with
jobs of kind "measure" (arms booted in turn and measured; profile "lean" or "full";
"bracket" re-measures the first arm at the end; scripts/lab_sweep.py writes one for a
one-variable environment sweep), "validate" (a trace arm: boot A, scenario
traces, optional restart, per-node analysis in parallel while stopped), "kernel" (a
kernel-lab bundle per node, run concurrently on the named nodes while the cluster is
stopped) and "agentx" (SemiAnalysis AgentX's agent-trace replay at each concurrency point,
each on a fresh boot after a clean-traffic check) and "train" (one session of a LoRA
training run, or one of its gates, while the cluster is stopped; bin/spark train writes
these specs). Results keep the layout tables_arms.py reads.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import datetime as dt
import fcntl
import hashlib
import importlib.machinery
import io
import importlib.util
import json
import os
import re
import shlex
import socket
import subprocess
import sys
import threading
import traceback
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import spark_ds41f as spark
from spark_ds41f import api_key, functional_evidence, sonar, train
_agentx_loader = importlib.machinery.SourceFileLoader("agentx", str(ROOT / "scripts" / "agentx.py"))
agentx = importlib.util.module_from_spec(importlib.util.spec_from_loader("agentx", _agentx_loader))
_agentx_loader.exec_module(agentx)

HOLD = Path.home() / "spark-hold.json"
HOLD_LOCK = Path.home() / "spark-hold.lock"
_DEFAULT_HOLD = HOLD
_DEFAULT_HOLD_LOCK = HOLD_LOCK
LAB_HOME = Path.home() / "spark-lab"
REQUEST = Path.home() / "spark-request.json"
# The names before the project was renamed from spark3: a hold or request an
# agent still writes there counts the same.
LEGACY_HOLD = Path.home() / "spark3-hold.json"
LEGACY_REQUEST = Path.home() / "spark3-request.json"
HOLDER_PREFIX = "spark-lab"
# The image's source trees (vLLM) live under its candidate root: /opt/spark-ds41f/candidate
# from the release after spark-ds41f-1022, /opt/spark3/candidate in the images before it.
SOURCE_ROOTS = ("/opt/spark-ds41f/candidate", "/opt/spark3/candidate")
DEFAULT_MINUTES = 0  # no time cap: a window ends when its work is done or it is asked for
HEARTBEAT_MAX_AGE = 900
# The profile a window restores; main() sets it from --production-config or the open window's hold.
PRODUCTION_CONFIG = spark.DEFAULT_CLUSTER_CONFIG
TRACE_LOG_DIR = "/cache/spark-ds41f/moe-checksums"
# Present while a gpu_clocks job has the SM clocks locked; restoring production resets them.
GPU_CLOCKS_MARKER = LAB_HOME / "gpu-clocks-locked.json"
# Present while a train job's containers may be up; restoring production removes them first.
TRAINING_MARKER = LAB_HOME / "training.json"

# Measurement profiles: (script, extra arguments, output stem). The bench command is built apart.
# Every script is a Sonar command (spark_ds41f/sonar.py); their requests are those of the
# experiment scripts they replaced (experiments/2026-09-29-determinism, 2026-10-09's
# token_determinism.py), so earlier profile runs compare with new ones.
PROFILES = {
    "full": {
        "bench": ["--min-samples", "5", "--max-samples", "5", "--prefill-sizes", "1024,4096,16384,65536",
                  "--prefill-repeats", "3"],
        "extras": [("scripts/sonar_single.py", ["--tokens", "256"], "c1-distinct"),
                   ("scripts/distinct_streams.py", ["--streams", "8", "--samples", "3", "--tokens", "256"],
                    "c8-distinct"),
                   ("scripts/sonar_ttft.py", [], "ttft"),
                   ("scripts/sonar_mixed.py", ["--rounds", "3"], "mixed")],
    },
    "lean": {
        "bench": ["--min-samples", "3", "--max-samples", "3", "--prefill-sizes", "1024,16384",
                  "--prefill-repeats", "2"],
        "extras": [("scripts/sonar_single.py", ["--tokens", "256", "--prompts", "12"], "c1-distinct"),
                   ("scripts/distinct_streams.py", ["--streams", "8", "--samples", "2", "--tokens", "256"],
                    "c8-distinct"),
                   ("scripts/sonar_ttft.py", ["--reps", "3"], "ttft"),
                   ("scripts/sonar_mixed.py", ["--rounds", "3"], "mixed")],
    },
}
# The release comparison (docs/lab.md, "Release comparison"): the previous release and
# the candidate in one session, with the same workloads every release.
# scripts/release_table.py writes the over/under table.
_DETERMINISM = "scripts/sonar_determinism.py"
PROFILES["release"] = {
    "bench_args": ["--suites", "quality,decode,prefill", "--min-samples", "5", "--max-samples", "10",
                   "--precision", "2", "--concurrency", "1,2,4,8,16,32", "--decode-cases", "prose,code",
                   "--prefill-text", "source", "--prefill-sizes", "1024,32768,131072,262144,524288,1000000",
                   "--prefill-repeats", "3", "--compare", "none"],
    "extras": [(_DETERMINISM, ["--tokens", "192", "--long-lines", "700", "--wide"], "determinism"),
               (_DETERMINISM, ["--tokens", "192", "--long-lines", "700", "--wide", "--no-logprobs"], "greedy"),
               ("scripts/acceptance_sweep.py", ["--tokens", "256"], "sweep"),
               # One stream: twelve prompts one at a time (distinct_streams.py --streams 1 is one prompt).
               ("scripts/sonar_single.py", ["--tokens", "256", "--prompts", "12"], "c1-distinct"),
               *[("scripts/distinct_streams.py", ["--streams", str(n), "--samples", str(s), "--tokens", "256"],
                  f"c{n}-distinct") for n, s in ((4, 3), (8, 4), (16, 4), (32, 4))],
               ("scripts/sonar_ttft.py", ["--reps", "3"], "ttft"),
               ("scripts/sonar_mixed.py", ["--rounds", "3"], "mixed")],
    "table": "scripts/release_table.py",
}
# TP3's recipe limits: eight streams, 1M context (sizes below max-model-len - 64).
PROFILES["release-tp3"] = {
    **PROFILES["release"],
    "bench_args": [{"1,2,4,8,16,32": "1,2,4,8"}.get(a, a)
                   for a in PROFILES["release"]["bench_args"]],
    "extras": [extra for extra in PROFILES["release"]["extras"]
               if extra[2] not in ("c16-distinct", "c32-distinct")],
}
BENCH_BASE = ["--compare", "none", "--suites", "decode,prefill",
              "--decode-cases", "prose,json-nothink", "--concurrency", "1", "--prefill-text", "source"]
# Validation tiers: scenario sets for boot A and the restart (None = every scenario).
TIERS = {
    "full": {"scenarios": None, "restart_scenarios": None, "mixes": True},
    "quick": {"scenarios": "mixed,chunked,chunked_end,cache_long,distinct",
              "restart_scenarios": "cache_long,distinct", "mixes": False},
}


# ---------------------------------------------------------------- small helpers

def now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(message: str) -> None:
    print(f"{now()} {message}", flush=True)


def parse_time(text: str) -> float:
    return dt.datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc).timestamp()


def write_json_atomic(path: Path, data: dict) -> None:
    # One temporary per concurrent writer: a runner's foreground beat() and its background
    # heartbeat can write the hold at the same moment.
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def claim_hold(hold: dict) -> None:
    """Take the cluster if nobody has: another agent may have written its hold, by hand and
    without the lock, since this process last looked."""
    temporary = HOLD.with_name(f"{HOLD.name}.{os.getpid()}.claim")
    with hold_lock():
        temporary.write_text(json.dumps(hold, indent=2) + "\n", encoding="utf-8")
        try:
            if read_hold(LEGACY_HOLD) is not None:
                raise FileExistsError
            os.link(temporary, HOLD)  # fails if the file exists, unlike a rename
        except FileExistsError:
            holder = (read_hold() or {}).get("holder")
            raise SystemExit(f"not opening: the cluster was taken by {holder!r} during the checks") from None
        finally:
            temporary.unlink()


def production_configuration() -> tuple[dict, dict, dict]:
    return spark.configuration(argparse.Namespace(cluster_config=PRODUCTION_CONFIG))


def nodes_config() -> dict:
    return production_configuration()[1]


def serving_port(cluster: dict) -> str:
    """The port a profile serves on: its last ``--port`` serving argument, in either form,
    else vLLM's default."""
    port, args = "8000", [str(arg) for arg in cluster.get("serve_args", [])]
    for index, arg in enumerate(args):
        if arg == "--port" and index + 1 < len(args):
            port = args[index + 1]
        elif arg.startswith("--port="):
            port = arg.partition("=")[2]
    return port


def head_url(config: str | None = None) -> str:
    """The head's serving URL under ``config`` (default: the production profile)."""
    cluster, nodes, _ = (production_configuration() if config is None
                         else spark.configuration(argparse.Namespace(cluster_config=config)))
    head = next(node for node in nodes["nodes"] if node["head"])
    return f"http://{head['management_ip']}:{serving_port(cluster)}"


# A planned script's head URL: an arm may serve on another port than production (docs/lab.md),
# and its configuration may only arrive with the run's sync, so the URL is resolved when the
# step runs, from the step's "url_config".
HEAD_URL = "{head_url}"


def step_argv(step: dict) -> list[str]:
    if HEAD_URL not in step["argv"]:
        return step["argv"]
    try:
        url = head_url(step.get("url_config"))
    except SystemExit as error:  # a failed step, so the window still closes
        raise RuntimeError(f"no head URL for {step.get('url_config')}: {error}") from None
    return [url if arg == HEAD_URL else arg for arg in step["argv"]]


# ---------------------------------------------------------------- hold file and guards

def _hold_lock_path() -> Path:
    if HOLD_LOCK != _DEFAULT_HOLD_LOCK:
        return HOLD_LOCK
    if HOLD != _DEFAULT_HOLD:
        return HOLD.with_suffix(".lock")
    return HOLD_LOCK


@contextlib.contextmanager
def hold_lock():
    """Serialize hold-file updates and window_close() across runner, closer and watchdog processes."""
    lock_path = _hold_lock_path()
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def read_hold(path: Path | None = None) -> dict | None:
    for candidate in (path,) if path else (HOLD, LEGACY_HOLD):
        try:
            return json.loads(candidate.read_text(encoding="utf-8"))
        except FileNotFoundError:
            continue
        except json.JSONDecodeError:
            return {"holder": "unreadable hold file"}
    return None


def hold_is_ours(hold: dict | None) -> bool:
    return bool(hold) and str(hold.get("holder", "")).startswith(HOLDER_PREFIX)


def new_hold(minutes: int, note: str, at: float | None = None) -> dict:
    """The hold file of a new window; ``expected_end`` is null without a cap (minutes 0)."""
    at = time.time() if at is None else at
    stamp = dt.datetime.fromtimestamp(at, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    end = (dt.datetime.fromtimestamp(at + 60 * minutes, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
           if minutes > 0 else None)
    return {
        "holder": f"{HOLDER_PREFIX}: {note}" if note else HOLDER_PREFIX,
        "window": f"{socket.gethostname()}-{int(at)}",
        "since": stamp,
        "expected_end": end,
        "heartbeat": stamp,
        "rule": "no GPU experiments, restarts, cluster sync or serving changes while this file exists",
        "request": f"to ask for the cluster, write {REQUEST}; the window closes after the current job",
        "production_config": PRODUCTION_CONFIG,
    }


def resolve_production(explicit: str | None, hold: dict | None) -> str:
    """The profile to restore: our open window's record, else --production-config, else the default.

    A window keeps the profile it opened with; an explicit profile that differs is refused
    rather than silently restoring something else. Holds written before the field existed
    (and foreign holds) carry no record."""
    recorded = hold.get("production_config") if hold_is_ours(hold) else None

    def canonical(raw: str) -> str:
        return spark.cluster_config_path(argparse.Namespace(cluster_config=raw))[1]

    if recorded and explicit and canonical(explicit) != canonical(recorded):
        raise SystemExit(f"window {hold.get('window')} restores {recorded}; "
                         f"--production-config {explicit} differs")
    return canonical(recorded or explicit or spark.DEFAULT_CLUSTER_CONFIG)


def heartbeat_age(hold: dict, at: float | None = None) -> float:
    at = time.time() if at is None else at
    return at - parse_time(hold["heartbeat"])


def beat(note: str | None = None, *, expected_window: str | None = None) -> None:
    with hold_lock():
        hold = read_hold()
        if not hold_is_ours(hold):
            raise SystemExit("the hold file is not ours; refusing to continue")
        if expected_window is not None and hold.get("window") != expected_window:
            raise SystemExit("the hold file moved to another window; refusing to continue")
        if hold.get("closing"):
            raise SystemExit("the window is closing; refusing to continue")
        hold["heartbeat"] = now()
        if note:
            hold["current"] = note
        write_json_atomic(HOLD, hold)


def window_should_close(hold: dict, at: float | None = None) -> str | None:
    at = time.time() if at is None else at
    for request in (REQUEST, LEGACY_REQUEST):
        if request.exists():
            return f"cluster requested ({request})"
    if hold.get("expected_end") and at > parse_time(hold["expected_end"]):
        return "time cap reached"
    return None


def requests_in_flight(url: str | None = None) -> float | None:
    """Running plus waiting requests, or None when no server answers."""
    try:
        with urllib.request.urlopen((url or head_url()) + "/metrics", timeout=5) as response:
            text = response.read().decode()
    except OSError:
        return None
    total = 0.0
    for line in text.splitlines():
        if line.startswith(("vllm:num_requests_running{", "vllm:num_requests_waiting{")):
            total += float(line.rsplit(" ", 1)[1])
    return total


def idle_for(seconds: int = 30, interval: int = 5) -> bool:
    deadline = time.time() + seconds
    while True:
        load = requests_in_flight()
        if load not in (None, 0.0):
            log(f"cluster busy ({load:g} requests)")
            return False
        if time.time() >= deadline:
            return True
        time.sleep(interval)


def published_problems() -> list[str]:
    problems = []
    subprocess.run(["git", "-C", str(ROOT), "fetch", "-q", "origin"], check=False)
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True,
                          capture_output=True).stdout.strip()
    if subprocess.run(["git", "-C", str(ROOT), "merge-base", "--is-ancestor", "HEAD", "origin/main"]).returncode:
        problems.append(f"deployment commit {head[:8]} is not on origin/main")
    cluster, nodes, _ = production_configuration()
    repo = spark.repository_path(cluster)
    for node in nodes["nodes"]:
        if node["head"]:
            continue
        theirs = spark.run_ssh(nodes, node, "git", "-C", repo, "rev-parse", "HEAD").stdout.strip()
        if theirs != head:
            problems.append(f"{node['name']} checkout {theirs[:8]} differs from {head[:8]}")
    return problems


# ---------------------------------------------------------------- cluster actions

def spark_cli(*arguments: str, dry: bool = False, capture: list | None = None) -> int:
    command = [sys.executable, str(ROOT / "bin" / "spark"), *arguments]
    if dry:
        print("  $ " + shlex.join(command[1:]))
        return 0
    process = subprocess.run(command, cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for line in process.stdout.splitlines():
        if "docker run" not in line:
            print(line, flush=True)
    if capture is not None:
        capture.extend(process.stdout.splitlines())
    return process.returncode


def ready_seconds(lines: list[str]) -> float | None:
    """Seconds from launch to ready, from bin/spark's 'cluster ready ... (+N.Ns)' line."""
    for line in lines:
        found = re.search(r"cluster ready.*\(\+([0-9.]+)s\)", line)
        if found:
            return float(found.group(1))
    return None


# The container's kernel caches (TileLang, Triton, vLLM's compile cache, the CUDA JIT cache):
# host directories under the cache mount, which persist across boots. Files a boot adds are
# kernels it compiled; an image's first boot on a node compiles its changed kernels (273 and
# 427 TileLang files in candidate-58's first boots on sp1 and sp5, none in the boots after),
# which can add over a minute to its time to ready.
JIT_CACHE_ENVIRONMENT = ("TILELANG_CACHE_DIR", "TRITON_CACHE_DIR", "VLLM_CACHE_ROOT", "CUDA_CACHE_PATH")
BOOT_LEDGER = "results/private/lab/boot-ledger.jsonl"
BOOT_PROBE = (
    'since="$1"; image="$2"; shift 2; '
    'echo "image $(docker image inspect --format "{{.Id}}" "$image" 2>/dev/null || echo -)"; '
    'for d in "$@"; do [ -d "$d" ] || continue; '
    'echo "jit $(find "$d" -type f -newermt "@$since" 2>/dev/null | wc -l) $d"; done'
)


def jit_cache_dirs(cluster: dict) -> list[str]:
    """The host directories of the container's kernel caches: each cache variable's path in
    the container mapped back through the container's mounts to a node path."""
    environment, mounts, out = cluster.get("environment", {}), cluster.get("container", {}).get("mounts", []), []
    for key in JIT_CACHE_ENVIRONMENT:
        inside = environment.get(key)
        if not inside:
            continue
        for mount in mounts:
            source, target = str(mount[0]), str(mount[1]).rstrip("/")
            if inside == target or inside.startswith(target + "/"):
                out.append(spark.host_path(cluster, source.rstrip("/") + inside[len(target):]))
                break
    return list(dict.fromkeys(out))


def parse_boot_probe(text: str) -> dict:
    image, files = None, {}
    for line in text.splitlines():
        kind, _, rest = line.partition(" ")
        if kind == "image":
            image = None if rest.strip() in ("", "-") else rest.strip()
        elif kind == "jit":
            count, _, path = rest.partition(" ")
            if count.isdigit():
                files[Path(path).name] = int(count)
    return {"image_id": image, "jit_new_files": files}


def probe_boot(config: str, since: float) -> dict:
    """Each node's image ID and the kernel-cache files created since ``since`` (epoch seconds,
    the start command's time less a little for clock skew). A node that cannot be read is
    left out; the probe never fails a boot."""
    try:
        cluster = spark.read_cluster(config)
        dirs, image = jit_cache_dirs(cluster), cluster["container"]["image"]
        nodes = nodes_config()
    except Exception:  # noqa: BLE001 - an unreadable profile or node map: no record
        return {}

    def one(node: dict) -> tuple[str, dict | None]:
        try:
            done = subprocess.run(
                ["ssh", *spark.ssh_options(), spark.ssh_target(nodes, node),
                 shlex.join(["bash", "-c", BOOT_PROBE, "probe", f"{since:.0f}", image, *dirs])],
                capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL)
        except Exception:  # noqa: BLE001 - a record only; it never fails the boot
            return str(node.get("name")), None
        return node["name"], parse_boot_probe(done.stdout) if done.returncode == 0 else None

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(nodes["nodes"]))) as pool:
            return {name: found for name, found in pool.map(one, nodes["nodes"]) if found is not None}
    except Exception:  # noqa: BLE001
        return {}


def mark_first_boots(probe: dict, config: str, ready: float | None, ledger: Path | None = None) -> dict:
    """Mark each node's boot as the image's first there when the boot ledger (one line a lab
    boot: time, configuration, ready seconds, each node's image ID and new kernel files) has
    no earlier boot of that image ID on that node, then append this boot."""
    if not probe:
        return probe
    ledger = ledger or ROOT / BOOT_LEDGER
    seen = set()
    try:
        for line in ledger.read_text().splitlines():
            try:
                record = json.loads(line)
            except ValueError:
                continue
            for node, state in (record.get("nodes") or {}).items():
                if state.get("image_id"):
                    seen.add((node, state["image_id"]))
    except OSError:
        pass
    for node, state in probe.items():
        state["first_boot"] = bool(state.get("image_id")) and (node, state["image_id"]) not in seen
    record = {"time": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "config": config,
              "ready_s": ready, "nodes": probe}
    try:
        ledger.parent.mkdir(parents=True, exist_ok=True)
        with ledger.open("a") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    except OSError:
        pass
    return probe


def describe_boot_probe(config: str, probe: dict) -> str | None:
    """The boot-log line after 'boot ...: ready': the nodes where this was the image's first
    boot, and the kernel-cache files the boot added per node. candidate verdicts reads it to
    leave first boots out of time-to-ready comparisons."""
    if not probe:
        return None
    first = [node for node, state in probe.items() if state.get("first_boot")]
    compiled = {node: sum(state.get("jit_new_files", {}).values()) for node, state in probe.items()}
    text = f"boot {Path(config).name}: "
    text += (f"first boot of the image on {', '.join(first)}" if first else "not the image's first boot on any node")
    text += "; kernel cache " + ", ".join(f"{node} +{count}" for node, count in compiled.items()) + " files"
    if any(compiled.values()):
        text += " (kernels compiled during the boot: leave its time to ready out of comparisons)"
    return text


def boot(config: str, dry: bool = False, keep_kv_cache: bool = False) -> bool:
    """Start a profile. An arm begins without the conversations an earlier boot saved on
    NVMe, so that a replay of the same prompts measures prefill and not the saved cache.
    ``keep_kv_cache`` is for the restored production service and the test of that cache."""
    # A lab window restores the promoted physical fabric. It cannot undo
    # recabling or safely clean up a candidate with a different node set.
    candidate_nodes = spark.configuration(argparse.Namespace(cluster_config=config))[1]
    if candidate_nodes != nodes_config():
        log(f"lab windows require the promoted node topology ({PRODUCTION_CONFIG}); qualify a new fabric "
            "with explicit cluster commands before using it in lab runs")
        return False
    if not stop_other_engine(config, dry=dry):
        return False
    log(f"start {config}")
    started, lines = time.time(), []
    # Arms may change context or KV size; the node map is already pinned to production's above.
    ok = spark_cli("--cluster-config", config, "cluster", "start", "--replace", "--change-shape",
                   *([] if keep_kv_cache else ["--empty-kv-cache"]), "--apply",
                   dry=dry, capture=lines) == 0
    if not dry:
        ready = ready_seconds(lines)
        log(f"boot {Path(config).name}: ready +{ready} s, command {time.time() - started:.0f} s"
            f"{'' if ok else ' FAILED'}")
        probe = mark_first_boots(probe_boot(config, started - 5), config, ready)
        line = describe_boot_probe(config, probe)
        if line:
            log(line)
    return ok


def buddy_free(text: str, page_bytes: int) -> dict:
    """/proc/buddyinfo as free GiB per block size (summed over zones) and the GiB free in
    blocks of 2 MiB or more, the size a GPU large page needs."""
    free: dict[int, int] = {}
    for line in text.splitlines():
        counts = line.split()[4:]
        for order, count in enumerate(counts):
            free[order] = free.get(order, 0) + int(count)
    by_block = {f"{page_bytes * 2 ** order // 1024} KiB": round(count * page_bytes * 2 ** order / 2 ** 30, 3)
                for order, count in sorted(free.items())}
    large = sum(count * page_bytes * 2 ** order for order, count in free.items() if page_bytes * 2 ** order >= 2 ** 21)
    return {"free_gib_by_block": by_block, "free_gib_2mib_blocks": round(large / 2 ** 30, 3),
            "free_gib": round(sum(c * page_bytes * 2 ** o for o, c in free.items()) / 2 ** 30, 3)}


def memory_before_boot(compact: bool) -> dict:
    """With serving stopped: each node's free memory by block size, then (when asked) after
    ``echo 1 > /proc/sys/vm/compact_memory``."""
    nodes, out = nodes_config(), {}
    for node in nodes["nodes"]:
        page = int(spark.run_ssh(nodes, node, "getconf", "PAGESIZE").stdout.strip() or 4096)
        record = {"page_bytes": page,
                  "stopped": buddy_free(spark.run_ssh(nodes, node, "cat", "/proc/buddyinfo").stdout, page)}
        if compact:
            began = time.time()
            result = spark.run_ssh(nodes, node, "sudo", "-n", "sh", "-c", "sync; echo 1 > /proc/sys/vm/compact_memory")
            record["compact"] = {"exit": result.returncode, "seconds": round(time.time() - began, 1),
                                 **buddy_free(spark.run_ssh(nodes, node, "cat", "/proc/buddyinfo").stdout, page)}
        out[node["name"]] = record
        log(f"{node['name']}: {record['stopped']['free_gib_2mib_blocks']} GiB free in blocks of 2 MiB or more"
            + (f", {record['compact']['free_gib_2mib_blocks']} GiB after compaction" if compact else ""))
    return out


# One line every 0.25 s: time, then MemAvailable, MemFree and Cached in KiB. The loop ends at
# the first write that fails (the runner stopped reading) and in any case after an hour, the
# deployment's ready timeout, so a lost runner leaves no unbounded sampler on a node.
STARTUP_MEMORY_SAMPLER = (
    "for _ in $(seq 14400); do "
    "awk -v t=\"$(date +%s.%N)\" '/^(MemAvailable|MemFree|Cached):/ {v[$1] = $2} "
    "END {print t, v[\"MemAvailable:\"], v[\"MemFree:\"], v[\"Cached:\"]}' /proc/meminfo || exit 0; "
    "sleep 0.25; done"
)


def start_memory_samplers(prefix: Path) -> list[tuple[str, Path, subprocess.Popen]]:
    """Sample each node's memory through a boot: the startup guard reads MemAvailable, and
    GB10's allocator needs MemFree, which the page cache takes (TODO.md, boot)."""
    nodes, samplers = nodes_config(), []
    prefix.parent.mkdir(parents=True, exist_ok=True)
    for node in nodes["nodes"]:
        path = prefix.with_name(f"{prefix.name}-{node['name']}.txt")
        with path.open("w") as handle:
            process = subprocess.Popen(
                ["ssh", *spark.ssh_options(), spark.ssh_target(nodes, node),
                 shlex.join(["bash", "-c", STARTUP_MEMORY_SAMPLER])],
                stdout=handle, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
        samplers.append((node["name"], path, process))
    return samplers


def stop_memory_samplers(samplers: list[tuple[str, Path, subprocess.Popen]]) -> dict:
    out = {}
    for name, path, process in samplers:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        out[name] = memory_series(path.read_text())
    return out


OLD_ENGINE_PEAK_KIB = 2 * 1024 ** 2  # 2 GiB


def memory_series(text: str) -> dict:
    """A node's samples through a boot, summarized in GiB: the lowest MemAvailable (the
    startup guard's measure) and when it fell, the lowest MemFree and the largest page cache.

    Sampling starts with the start command, while ``cluster start --replace`` still has the
    previous engine running: its first seconds measure that engine, not the boot. The boot's
    own figures therefore start where MemAvailable peaks, once the old engine has stopped
    (with no old engine, the first sample; within 2 GiB of the peak, its plateau's start).
    The samples before it are summarized apart
    (``before_old_engine_stopped``); the raw samples are left as they are."""
    samples = []
    for line in text.splitlines():
        fields = line.split()
        if len(fields) != 4:
            continue  # a line cut off when the sampler stopped
        try:
            samples.append((float(fields[0]), *(int(field) for field in fields[1:])))
        except ValueError:
            continue
    if not samples:
        return {"samples": 0}
    start = samples[0][0]

    def gib(kib: int) -> float:
        return round(kib / 1024**2, 3)

    # The old engine has stopped at the first sample within OLD_ENGINE_PEAK_KIB of the peak:
    # a boot that fails and frees its memory again may end a little higher than that plateau.
    peak = max(sample[1] for sample in samples)
    stopped = next(index for index, sample in enumerate(samples) if sample[1] >= peak - OLD_ENGINE_PEAK_KIB)
    boot, before = samples[stopped:], samples[:stopped]
    lowest = min(boot, key=lambda sample: sample[1])
    summary = {
        "samples": len(samples),
        "seconds": round(samples[-1][0] - start, 1),
        "first": {"available_gib": gib(samples[0][1]), "free_gib": gib(samples[0][2]), "cached_gib": gib(samples[0][3])},
        "old_engine_stopped_at_seconds": round(samples[stopped][0] - start, 1),
        "available_after_old_engine_stopped_gib": gib(samples[stopped][1]),
        "cached_after_old_engine_stopped_gib": gib(samples[stopped][3]),
        "min_available_gib": gib(lowest[1]),
        "min_available_at_seconds": round(lowest[0] - start, 1),
        "min_free_gib": gib(min(sample[2] for sample in boot)),
        "max_cached_gib": gib(max(sample[3] for sample in boot)),
        "last": {"available_gib": gib(samples[-1][1]), "free_gib": gib(samples[-1][2]), "cached_gib": gib(samples[-1][3])},
    }
    if before:
        summary["before_old_engine_stopped"] = {"samples": len(before),
                                                "min_available_gib": gib(min(sample[1] for sample in before)),
                                                "min_free_gib": gib(min(sample[2] for sample in before))}
    return summary


def stop_arguments(remove: bool = False) -> list[str]:
    """Stop the production profile's containers; they are kept (stopped) unless removal is asked for."""
    return ["--cluster-config", PRODUCTION_CONFIG, "cluster", "stop", *(["--remove"] if remove else []),
            "--apply", "--parallel"]


def stop_cluster(dry: bool = False, remove: bool = False) -> bool:
    log("stop")
    ok = spark_cli(*stop_arguments(remove), dry=dry) == 0
    # An arm serving under another container name than production's stops with its own profile.
    return stop_other_engine(PRODUCTION_CONFIG, remove=remove, dry=dry) and ok


def production_live(problems: list | None = None) -> bool:
    process = subprocess.run([sys.executable, str(ROOT / "bin" / "spark"), "--cluster-config", PRODUCTION_CONFIG,
                              "doctor", "--live"], cwd=ROOT, text=True, capture_output=True)
    if problems is not None:
        problems.extend(line for line in process.stdout.splitlines() if line.startswith("ERROR"))
    return process.returncode == 0 and "live cluster matches" in process.stdout


def set_gpu_clocks(lock: list[int] | None) -> bool:
    """Lock every node's GPU SM clock to ``lock`` [min, max] MHz (``nvidia-smi -lgc``), or
    reset it (``-rgc``) when ``lock`` is None. A lock that fails on any node is reset
    everywhere, so no measurement runs with nodes at different clocks."""
    nodes = nodes_config()
    command = ("sudo", "-n", "nvidia-smi") + (("-lgc", f"{lock[0]},{lock[1]}") if lock else ("-rgc",))
    ok = True
    for node in nodes["nodes"]:
        result = spark.run_ssh(nodes, node, *command)
        now = spark.run_ssh(nodes, node, "nvidia-smi", "--query-gpu=clocks.sm,clocks.max.sm",
                            "--format=csv,noheader").stdout.strip()
        log(f"{node['name']}: GPU clocks {'locked to ' + '-'.join(map(str, lock)) if lock else 'reset'} "
            f"(exit {result.returncode}; now {now})" + (f": {result.stderr.strip()[:200]}" if result.returncode else ""))
        ok = ok and result.returncode == 0
    if lock and ok:
        write_json_atomic(GPU_CLOCKS_MARKER, {"lock_mhz": lock, "since": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    elif lock:
        set_gpu_clocks(None)
    elif ok:
        GPU_CLOCKS_MARKER.unlink(missing_ok=True)
    return ok


TELEMETRY_FIELDS = ("clocks.sm", "clocks.mem", "power.draw", "temperature.gpu", "clocks_event_reasons.active")


def summarize_telemetry(text: str) -> dict:
    """``nvidia-smi --query-gpu=timestamp,<TELEMETRY_FIELDS> --format=csv,noheader,nounits``
    lines as per-field percentiles, plus how many samples showed each clock-event reason."""
    columns: dict[str, list[float]] = {field: [] for field in TELEMETRY_FIELDS[:-1]}
    reasons: dict[str, int] = {}
    samples = 0
    for line in text.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 1 + len(TELEMETRY_FIELDS):
            continue
        samples += 1
        for field, value in zip(TELEMETRY_FIELDS[:-1], parts[1:-1]):
            try:
                columns[field].append(float(value))
            except ValueError:
                pass
        reasons[parts[-1]] = reasons.get(parts[-1], 0) + 1
    out: dict = {"samples": samples, "event_reasons": reasons}
    for field, values in columns.items():
        if values:
            ranked = sorted(values)
            pick = lambda q: ranked[min(len(ranked) - 1, max(0, round(q / 100 * len(ranked)) - 1))]
            out[field] = {"min": ranked[0], "p10": pick(10), "p50": pick(50), "p90": pick(90),
                          "max": ranked[-1], "mean": round(sum(values) / len(values), 3)}
    return out


# Runs on each node (python3 - CONTAINER_NAME SECONDS): every 2 s, one JSON line with the serving
# container's threads (name, CPU seconds, current core); the first line lists the fast cores
# (cpu_capacity above the midpoint, as sparknet's "big") and the cores that share each L3.
# Ends at SECONDS or a closed pipe.
THREAD_SAMPLER = r"""
import json, os, subprocess, sys, time
caps = {}
for name in os.listdir("/sys/devices/system/cpu"):
    if name[3:].isdigit():
        try:
            caps[int(name[3:])] = int(open(f"/sys/devices/system/cpu/{name}/cpu_capacity").read())
        except OSError:
            pass
middle = (min(caps.values()) + max(caps.values())) / 2 if caps else 0
def cpu_list(text):
    cpus = []
    for part in text.strip().split(","):
        low, _, high = part.partition("-")
        if low:
            cpus += range(int(low), int(high or low) + 1)
    return cpus
clusters = []
for cpu in sorted(caps):
    try:
        group = cpu_list(open(f"/sys/devices/system/cpu/cpu{cpu}/cache/index3/shared_cpu_list").read())
    except OSError:
        continue
    if group not in clusters:
        clusters.append(group)
tick = os.sysconf("SC_CLK_TCK")
end = time.time() + float(sys.argv[2])
try:
    print(json.dumps({"fast": sorted(c for c, v in caps.items() if v > middle), "clusters": clusters}),
          flush=True)
    while time.time() < end:
        pids = subprocess.run(["docker", "top", sys.argv[1], "-eo", "pid"], capture_output=True,
                              text=True).stdout.split()[1:]
        threads = {}
        for pid in pids:
            try:
                tids = os.listdir(f"/proc/{pid}/task")
            except OSError:
                continue
            for tid in tids:
                try:
                    stat = open(f"/proc/{pid}/task/{tid}/stat").read()
                except OSError:
                    continue
                fields = stat[stat.rindex(")") + 2:].split()
                threads[tid] = [stat[stat.index("(") + 1:stat.rindex(")")],
                                (int(fields[11]) + int(fields[12])) / tick, int(fields[36])]
        print(json.dumps({"t": time.time(), "threads": threads}), flush=True)
        time.sleep(2)
except BrokenPipeError:
    pass
"""


def summarize_threads(text: str, busy_share: float = 0.10) -> dict:
    """Thread-sampler lines as each busy thread's share of a core, how much of its CPU time
    ran on slow cores, and (when the sampler listed the L3 clusters) the cluster where most
    of it ran, that share, and how many intervals ended on a different core than they began
    (each interval's CPU time counted on the core seen at its end). ``busy_l3`` lists the
    clusters the busy threads mostly ran in: two means one step's hot threads span both
    L3s, so their shared cache lines cross clusters."""
    fast, clusters, samples = None, None, []
    for line in text.splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if "fast" in record:
            fast = set(record["fast"])
            clusters = record.get("clusters")
        elif "threads" in record:
            samples.append(record)
    if fast is None or len(samples) < 2:
        return {"samples": len(samples)}
    l3 = {cpu: index for index, group in enumerate(clusters or []) for cpu in group}
    used: dict[str, list] = {}  # tid -> [name, cpu seconds, seconds on slow cores, {l3: seconds}, moves]
    for before, after in zip(samples, samples[1:]):
        for tid, (name, cpu, core) in after["threads"].items():
            if tid in before["threads"]:
                spent = max(0.0, cpu - before["threads"][tid][1])
                entry = used.setdefault(tid, [name, 0.0, 0.0, {}, 0])
                entry[1] += spent
                entry[2] += spent if core not in fast else 0.0
                if core in l3:
                    entry[3][l3[core]] = entry[3].get(l3[core], 0.0) + spent
                if spent and core != before["threads"][tid][2]:
                    entry[4] += 1
    window = samples[-1]["t"] - samples[0]["t"]
    total = sum(entry[1] for entry in used.values())
    busy = []
    for tid, (name, cpu, slow, by_l3, moves) in used.items():
        if cpu / window < busy_share:
            continue
        thread = {"name": name, "tid": tid, "core_share": round(cpu / window, 3),
                  "slow_share": round(slow / cpu if cpu else 0.0, 3)}
        if clusters:
            home = max(by_l3, key=by_l3.get) if by_l3 else None
            thread.update(l3=home, l3_share=round(by_l3.get(home, 0.0) / cpu, 3) if cpu and home is not None else None,
                          core_changes=moves)
        busy.append(thread)
    busy.sort(key=lambda thread: thread["core_share"], reverse=True)
    summary = {"samples": len(samples), "window_s": round(window, 1), "fast_cores": sorted(fast),
               "container_cores": round(total / window, 3) if window else None,
               "slow_core_share": round(sum(e[2] for e in used.values()) / total, 3) if total else None,
               "busy_threads": busy}
    if clusters:
        summary["l3_clusters"] = clusters
        summary["busy_l3"] = sorted({thread["l3"] for thread in busy if thread["l3"] is not None})
    return summary


class Telemetry:
    """Every node's GPU clocks, power, temperature and clock-event reasons, sampled each
    second, and the serving container's threads (their CPU use and how much of it ran on
    slow cores), sampled every 2 s, while a measured step runs; summarized beside its
    output (``<out>.telemetry.json``, with the GPU clock lock in force, if any). Telemetry
    never fails a step: a node that cannot be sampled is recorded as such. ``config`` is the
    booted arm, whose container the thread sampler watches (default: production's)."""

    def __init__(self, out: str, config: str | None = None):
        self.path = ROOT / f"{out}.telemetry.json"
        self.config = config
        self.processes: dict[str, subprocess.Popen] = {}
        self.threads: dict[str, subprocess.Popen] = {}

    def __enter__(self) -> "Telemetry":
        self.started = time.time()
        try:
            nodes = nodes_config()
            container = container_name(self.config)
            command = shlex.join(["timeout", "21600", "nvidia-smi", "--query-gpu=timestamp," + ",".join(TELEMETRY_FIELDS),
                                  "--format=csv,noheader,nounits", "-lms", "1000"])
            for node in nodes["nodes"]:
                self.processes[node["name"]] = subprocess.Popen(
                    ["ssh", *spark.ssh_options(), spark.ssh_target(nodes, node), command],
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, text=True)
                sampler = subprocess.Popen(
                    ["ssh", *spark.ssh_options(), spark.ssh_target(nodes, node), "python3", "-", container, "21600"],
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.PIPE, text=True)
                sampler.stdin.write(THREAD_SAMPLER)
                sampler.stdin.close()
                sampler.stdin = None  # sent and closed: communicate() must not flush it again
                self.threads[node["name"]] = sampler
        except Exception as error:  # noqa: BLE001 - telemetry is advisory
            log(f"telemetry not started: {error}")
        return self

    def __exit__(self, *exc) -> bool:
        lock = json.loads(GPU_CLOCKS_MARKER.read_text()) if GPU_CLOCKS_MARKER.exists() else None
        summary: dict = {"started_utc": dt.datetime.fromtimestamp(self.started, dt.timezone.utc).isoformat(timespec="seconds"),
                         "seconds": round(time.time() - self.started, 1), "gpu_clocks_lock": lock, "nodes": {}}
        def collect(process: subprocess.Popen) -> str:
            process.terminate()  # the remote command ends on its next write to the closed pipe
            try:
                return process.communicate(timeout=20)[0] or ""
            except subprocess.TimeoutExpired:
                process.kill()
                return process.communicate()[0] or ""

        for name, process in self.processes.items():
            try:
                summary["nodes"][name] = summarize_telemetry(collect(process))
            except Exception as error:  # noqa: BLE001 - telemetry never fails a step
                summary["nodes"][name] = {"error": f"{type(error).__name__}: {error}"[:200]}
        for name, process in self.threads.items():
            try:
                threads = summarize_threads(collect(process))
            except Exception as error:  # noqa: BLE001
                threads = {"error": f"{type(error).__name__}: {error}"[:200]}
            summary["nodes"].setdefault(name, {})["threads"] = threads
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            write_json_atomic(self.path, summary)
        except OSError as error:
            log(f"telemetry not saved: {error}")
        return False


def restore_production(dry: bool = False) -> bool:
    if GPU_CLOCKS_MARKER.exists():
        log("resetting the GPU clocks a lab job locked")
        if not dry:
            set_gpu_clocks(None)
    if TRAINING_MARKER.exists():
        log("removing the containers a train job left")
        if not dry:
            problems = train.remove_leftovers(TRAINING_MARKER)
            if problems:
                log("; ".join(problems))
    if not dry and production_live():
        log(f"{PRODUCTION_CONFIG} already serving")
        return True
    ok = boot(PRODUCTION_CONFIG, dry=dry, keep_kv_cache=True)
    if not dry:
        ok = production_live() and ok
        log("doctor --live " + ("OK" if ok else "FAILED"))
    return ok


def container_name(config: str | None = None) -> str:
    """The serving container's name in a profile (default: the production profile)."""
    return spark.read_cluster(config or PRODUCTION_CONFIG)["container"]["name"]


def container_running() -> bool:
    """A serving container runs on this node: production's, or one under any other serving name (an arm
    from before the rename to spark-ds41f, dsv41-*, or after it)."""
    command = ["docker", "ps", "-q", *spark.serving_filters(spark.read_cluster(PRODUCTION_CONFIG))]
    return bool(subprocess.run(command, text=True, capture_output=True).stdout.strip())


def running_anywhere() -> bool:
    """container_running() on any node: when the head's engine dies the other ranks keep
    their memory. A node that does not answer counts as running."""
    if container_running():
        return True
    nodes = nodes_config()
    command = ["docker", "ps", "-q", *spark.serving_filters(spark.read_cluster(PRODUCTION_CONFIG))]
    for node in nodes["nodes"]:
        if not node["head"]:
            result = spark.run_probe(nodes, node, *command)
            if result.returncode or result.stdout.strip():
                return True
    return False


def other_engines(config: str) -> list[tuple[str, str | None]]:
    """Every serving container on any node running under another name than ``config``'s, with
    the profile that started it (None if it records none), each pair once. Every node is asked:
    when an arm's engine dies its head container exits, but the ranks' keep serving."""
    cluster = spark.read_cluster(config)
    nodes = nodes_config()
    found: list[tuple[str, str | None]] = []
    for node in nodes["nodes"]:
        result = spark.run_ssh(nodes, node, "docker", "ps", *spark.serving_filters(cluster),
                               "--format", f'{{{{.Names}}}}\t{{{{.Label "{spark.PROFILE_LABEL}"}}}}')
        for line in result.stdout.splitlines():
            name, _, profile = line.partition("\t")
            engine = (name, profile or None)
            if name and name != cluster["container"]["name"] and engine not in found:
                found.append(engine)
    return found


def stop_other_engine(config: str, remove: bool = False, dry: bool = False) -> bool:
    """``cluster start --replace`` and ``cluster stop`` act on their profile's container name
    only, so engines serving under another name (the previous release's arm beside a renamed
    candidate, or the ranks a dead arm left behind) are stopped first, each with the profile
    that started it."""
    if dry:
        return True
    found = other_engines(config)
    for name, profile in found:
        if profile is None:
            log(f"{name} is serving and records no profile; stop it before using {config}")
            return False
    ok = True
    for profile in dict.fromkeys(profile for _, profile in found):
        names = ", ".join(dict.fromkeys(name for name, started in found if started == profile))
        log(f"{names} is serving (started from {profile}); stopping it with that profile")
        ok = spark_cli("--cluster-config", profile, "cluster", "stop", *(["--remove"] if remove else []),
                       "--apply", "--parallel") == 0 and ok
    return ok


# ---------------------------------------------------------------- windows

def window_open(minutes: int, note: str, dry: bool = False) -> None:
    hold = read_hold()
    if hold and not hold_is_ours(hold):
        raise SystemExit(f"cluster held by {hold.get('holder')!r} since {hold.get('since')}; not opening")
    if hold_is_ours(hold):
        log(f"window {hold['window']} already open")
        return
    if dry:
        print(f"  would open a {minutes}-minute window restoring {PRODUCTION_CONFIG} after the publish, "
              "live and idle guards")
        return
    problems = published_problems()
    if problems:
        raise SystemExit("not opening: " + "; ".join(problems))
    # The window restores this profile when it closes; it must be what is serving now.
    live_problems = []
    if not production_live(live_problems):
        raise SystemExit(f"not opening: {PRODUCTION_CONFIG} is not the live cluster (doctor --live failed); "
                         "pass --production-config with the profile that is serving"
                         + "".join(f"\n  {line}" for line in live_problems))
    if not idle_for(30):
        raise SystemExit("not opening: the cluster is serving requests")
    hold = new_hold(minutes, note)
    claim_hold(hold)
    log(f"window {hold['window']} open until {hold['expected_end'] or 'released'}; "
        f"restores {PRODUCTION_CONFIG}")
    watchdog_log = ROOT / "results" / "private" / "lab" / f"watchdog-{hold['window']}.log"
    watchdog_log.parent.mkdir(parents=True, exist_ok=True)
    with watchdog_log.open("a") as handle:
        subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "watchdog",
                          "--production-config", PRODUCTION_CONFIG], cwd=ROOT,
                         stdout=handle, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         start_new_session=True)


def _close_window(
    reason: str,
    dry: bool = False,
    *,
    expected_window: str | None = None,
    stale_heartbeat: str | None = None,
    beat_interval: float = 60.0,
) -> tuple[bool, str]:
    if dry:
        hold = read_hold()
        if hold and not hold_is_ours(hold):
            log(f"hold belongs to {hold.get('holder')!r}; leaving the cluster alone")
            return False, "foreign"
        log(f"closing window ({reason})")
        ok = restore_production(dry=True)
        if not ok:
            log("restore FAILED; hold kept so nobody assumes production is up")
        return ok, "dry" if ok else "failed"

    with hold_lock():
        hold = read_hold()
        if hold and not hold_is_ours(hold):
            log(f"hold belongs to {hold.get('holder')!r}; leaving the cluster alone")
            return False, "foreign"
        if expected_window is not None and (not hold or hold.get("window") != expected_window):
            log(f"window {expected_window} is already gone; leaving the cluster alone")
            return True, "gone"
        if stale_heartbeat is not None and (not hold or hold.get("heartbeat") != stale_heartbeat):
            log("heartbeat was refreshed before close; leaving the window open")
            return True, "refreshed"
        window_id = hold.get("window") if hold else None
        log(f"closing window ({reason})")
        stop_close_beat = threading.Event()
        close_beater: threading.Thread | None = None
        if hold_is_ours(hold):
            hold["closing"] = reason
            hold["heartbeat"] = now()
            write_json_atomic(HOLD, hold)

            def close_heartbeat() -> None:
                while not stop_close_beat.wait(beat_interval):
                    # This thread runs only while the owning call holds hold_lock(), so it
                    # must not re-acquire the flock; atomic replace keeps readers consistent.
                    latest_in_close = read_hold()
                    if hold_is_ours(latest_in_close) and (
                        window_id is None or latest_in_close.get("window") == window_id
                    ):
                        latest_in_close["heartbeat"] = now()
                        write_json_atomic(HOLD, latest_in_close)

            close_beater = threading.Thread(target=close_heartbeat, daemon=True)
            close_beater.start()
        try:
            ok = restore_production(dry=False)
        finally:
            stop_close_beat.set()
            if close_beater is not None:
                close_beater.join()

        latest = read_hold()
        if ok and hold_is_ours(latest) and (window_id is None or latest.get("window") == window_id):
            HOLD.unlink(missing_ok=True)
            log("window closed; hold removed")
            return True, "closed"
        if not ok:
            if hold_is_ours(latest) and (window_id is None or latest.get("window") == window_id):
                latest.pop("closing", None)
                write_json_atomic(HOLD, latest)
            log("restore FAILED; hold kept so nobody assumes production is up")
            return False, "failed"
        return ok, "closed"


def window_close(
    reason: str,
    dry: bool = False,
    *,
    expected_window: str | None = None,
    stale_heartbeat: str | None = None,
    beat_interval: float = 60.0,
    _outcome: dict | None = None,
) -> bool:
    ok, status = _close_window(
        reason,
        dry=dry,
        expected_window=expected_window,
        stale_heartbeat=stale_heartbeat,
        beat_interval=beat_interval,
    )
    if _outcome is not None:
        _outcome["status"] = status
    return ok


RESTORE_ATTEMPTS = 4  # a failed restore refreshes the heartbeat, so tries are max_age apart


def watchdog(max_age: int, once: bool) -> None:
    log(f"watchdog: heartbeat limit {max_age} s")
    attempts = 0
    while True:
        hold = read_hold()
        if not hold_is_ours(hold):
            log("watchdog: no window of ours; exiting")
            return
        age = heartbeat_age(hold)
        if age > max_age:
            log(f"watchdog: heartbeat {age:.0f} s old; closing the window")
            outcome: dict[str, str] = {}
            try:
                window_close(
                    "watchdog: stale heartbeat",
                    expected_window=hold.get("window"),
                    stale_heartbeat=hold.get("heartbeat"),
                    _outcome=outcome,
                )
            except (Exception, SystemExit) as error:
                log(f"watchdog: restore raised {type(error).__name__}: {error}")
                outcome["status"] = "failed"
            if outcome.get("status") == "failed":
                attempts += 1
                if attempts >= RESTORE_ATTEMPTS:
                    log(f"watchdog: giving up after {attempts} failed restores; the hold stays")
                    return
            if outcome.get("status") in ("refreshed", "failed") and not once:
                time.sleep(60)
                continue
            return
        if once:
            return
        time.sleep(60)


# ---------------------------------------------------------------- overlays

def overlay_manifest(config: dict) -> list[str]:
    """The SHA-256 of every file the arm mounts over the image's source trees."""
    lines = []
    for source, destination, _mode in config["container"]["mounts"]:
        path = Path(spark.host_path(config, source))
        if any(destination.startswith(f"{root}/") for root in SOURCE_ROOTS) and path.is_file():
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            lines.append(f"{digest}  {path} -> {destination}")
    return lines


# ---------------------------------------------------------------- plans

def arm_config_path(experiment: str, config: str) -> str:
    return config if "/" in config else f"{experiment}/{config}"


def stop_step(job: dict) -> dict:
    """Stopped containers are kept for inspection unless the job sets "remove_stopped": true."""
    return {"kind": "stop", "remove": bool(job.get("remove_stopped", False))}


def train_steps(spec: dict, job: dict) -> list[dict]:
    """One training session or gate (spark_ds41f/train.py): it needs the memory serving uses."""
    return [stop_step(job), {**job, "out": f"results/private/lab/{spec['run']}"}]


def boot_step(run: str, arm: dict, config: str) -> dict:
    """An arm's boot; with "memory_snapshot" (or "compact_memory") serving stops first and
    each node's free memory by block size is recorded, compacted first with "compact_memory";
    with "startup_memory" each node's memory is sampled from the start command to ready;
    with "keep_kv_cache" the conversations the previous arm saved on NVMe stay."""
    step = {"kind": "boot", "config": config, "label": arm["label"]}
    if arm.get("memory_snapshot") or arm.get("compact_memory"):
        step.update(memory_out=f"results/private/determinism/{run}/memory-{arm['label']}.json",
                    compact=bool(arm.get("compact_memory")))
    if arm.get("startup_memory"):
        step["startup_memory_out"] = f"results/private/determinism/{run}/startup-memory-{arm['label']}.json"
    if arm.get("keep_kv_cache"):
        step["keep_kv_cache"] = True
    return step


def measure_steps(spec: dict, job: dict) -> list[dict]:
    experiment, run = spec["experiment"], spec["run"]
    profile = dict(PROFILES[job.get("profile", "lean")])
    if "extras" in job:  # [[script, [args...], stem], ...]: the job's own workloads
        profile["extras"] = [tuple(extra) for extra in job["extras"]]
    contracts = functional_evidence.contracts_for_extras(job, profile["extras"])
    if contracts and job.get("bench", True):
        raise ValueError("declared evidence requires bench:false; run timing after the functional phase succeeds")
    arms = list(job["arms"])
    if "suite" in job:
        if contracts:
            raise ValueError("extra evidence contracts cannot be attached to a suite job")
        return suite_steps(spec, job, arms)
    if job.get("bracket") and len(arms) > 1:
        first = dict(arms[0])
        first["label"] = f"{first['label']}-end"
        arms.append(first)
    steps = []
    for arm in arms:
        config, label = arm_config_path(experiment, arm["config"]), arm["label"]
        out = f"results/private/determinism/{run}"
        steps.append(boot_step(run, arm, config))
        steps.append({"kind": "curves", "label": label, "config": config, "out": f"{out}/curves-{label}.json"})
        if job.get("bench", True):
            # "bench_args" replaces the screen's bench with the job's own (an acceptance run).
            bench = ([str(a) for a in job["bench_args"]] if "bench_args" in job
                     else list(profile["bench_args"]) if "bench_args" in profile
                     else [*BENCH_BASE, *profile["bench"]])
            steps.append({"kind": "cli", "label": label,
                          "argv": ["--cluster-config", config, "bench", *bench,
                                   "--output", f"results/private/bench/{run}-{label}"]})
        for script, extra, stem in profile["extras"]:
            # A bare name is the experiment's own script; a path is repository-relative.
            # "{label}" and "{run}" in an argument become the arm's label and the run's name.
            extra = [str(a).replace("{label}", label).replace("{run}", run) for a in extra]
            step = {"kind": "script", "label": label, "telemetry": job.get("telemetry", True),
                    "argv": [arm_config_path(experiment, script), HEAD_URL, *extra], "url_config": config,
                    "out": f"{out}/{stem}-{label}.jsonl"}
            if stem in contracts:
                step["evidence"] = contracts[stem]
                if contracts[stem].get("record_requests"):
                    step["argv"] += ["--record-dir", f"{out}/{stem}-{label}.requests"]
            steps.append(step)
    table = profile.get("table", f"{experiment}/tables_arms.py")
    steps.append({"kind": "table", "argv": [table, run, *[a["label"] for a in arms]],
                  "out": f"results/private/lab/{run}-table.txt",
                  "curves": [f"results/private/determinism/{run}/curves-{a['label']}.json" for a in arms],
                  "summaries": [f"results/private/determinism/{run}/{stem}-{a['label']}.jsonl"
                                for _, _, stem in profile["extras"] for a in arms]})
    return steps


def suite_steps(spec: dict, job: dict, arms: list[dict]) -> list[dict]:
    """A measure job with "suite": each arm boots and runs the Sonar suite through
    bin/spark bench --suite (cooled nodes, the fan performance curve, the memory and
    temperature watch, the arm's identity in the run) into results/private/suites/<run>/<label>;
    arms after the first score the first arm's text in model steps; the table compares the
    arms' suite runs. A failed step leaves the other arms to run; a refused bench ends the job.

    "suite" may also be a list: the release suite first, then companion suites (such as
    single-stream) on the same boot, each in results/private/suites/<run>-<suite>/<label> with
    its own table, so the release suite and its recorded references stay unchanged."""
    experiment, run = spec["experiment"], spec["run"]
    if type(job.get("fail_on_suite_error", False)) is not bool:
        raise ValueError("fail_on_suite_error must be boolean")
    suites = [job["suite"]] if isinstance(job["suite"], str) else list(job["suite"])

    def run_of(name: str) -> str:
        return run if name == suites[0] else f"{run}-{name}"

    first = f"results/private/suites/{run}/{arms[0]['label']}/model.json.gz"
    steps = []
    for index, arm in enumerate(arms):
        config, label = arm_config_path(experiment, arm["config"]), arm["label"]
        steps.append(boot_step(run, arm, config))
        steps.append({"kind": "curves", "label": label, "config": config,
                      "out": f"results/private/determinism/{run}/curves-{label}.json"})
        for name in suites:
            argv = ["--cluster-config", config, "bench", "--suite", name, "--compare", "none",
                    "--output", f"results/private/suites/{run_of(name)}/{label}", "--label", label]
            if index and name == suites[0]:
                argv += ["--corpus", first]
            suffix = "" if name == suites[0] else f"-{name}"
            steps.append({"kind": "cli", "label": label, "argv": argv, "suite": name,
                          "telemetry_out": f"results/private/determinism/{run}/suite-{label}{suffix}"})
            if job.get("fail_on_suite_error"):
                steps[-1]["fail_on_suite_error"] = True
    labels = [a["label"] for a in arms]
    reference, unresolved = (recorded_reference(experiment, job["reference"], arms[0]["config"])
                             if "reference" in job else (None, None))
    for name in suites:
        table = {"kind": "table", "argv": ["scripts/sonar_table.py", run_of(name), *labels],
                 "out": f"results/private/lab/{run_of(name)}-table.txt",
                 "curves": [f"results/private/determinism/{run}/curves-{label}.json" for label in labels]}
        if "reference" in job:
            recorded = reference if name == suites[0] or reference is None else f"{reference}-{name}"
            table["argv"][2:] = [labels[0], recorded or "?", *labels[1:]]
            table.update(reference=recorded, suite=name, arms=len(arms), unresolved=unresolved)
            # The reference's repeat boot is found by name (<reference>-again, a companion's
            # <reference>-again-<suite>); "reference_repeat" names it when it is called otherwise.
            if job.get("reference_repeat"):
                again = job["reference_repeat"] if name == suites[0] else f"{job['reference_repeat']}-{name}"
                table["argv"][1:1] = ["--reference-repeat", again]
                table["reference_repeat"] = again
        elif len(labels) < 3 and not name.startswith("release"):
            # A single arm or a two-arm exploratory comparison has no repeat.
            table["argv"].insert(1, "--report-only")
        steps.append(table)
    return steps


def recorded_reference(experiment: str, reference: str, config: str) -> tuple[str | None, str | None]:
    """A suite job's recorded reference: a suite run directory (repository-relative), or
    "release", the benchmark_reference of the recipe shape the arm is built on (an arm
    overlay carries none, so its extends chain is followed to the recipe). Returns the path,
    or None and why it cannot be resolved; plan_problems reports the reason."""
    if reference != "release":
        return reference, None
    config, shape = arm_config_path(experiment, config), None
    try:
        data = spark.read_json(config)
        while spark.cluster_recipe.is_overlay(data):
            config, shape = data["extends"]["config"], data["extends"].get("shape")
            data = spark.read_json(config)
        cluster = spark.read_cluster(config, shape)
    except (OSError, ValueError, SystemExit) as error:
        return None, f"cannot resolve the release the arm is built on: {error}"
    if "benchmark_reference" not in cluster:
        return None, f"{config} (shape {shape or 'of the site'}) names no benchmark_reference"
    return cluster["benchmark_reference"], None


def reference_problems(step: dict) -> list[str]:
    """A table step's recorded reference: a run of the same suite definition, and a
    candidate measured at least twice (a boot and a repeat boot) so the verdict keeps an
    interval."""
    if step["unresolved"]:
        return [f"reference: {step['unresolved']}"]
    problems = [] if step["arms"] >= 2 else [
        "a recorded reference needs the candidate measured at least twice: a boot and a repeat boot"]
    path = ROOT / step["reference"]
    if not (path / "suite.json").is_file():
        return problems + [f"reference {step['reference']} is not a suite run (no suite.json)"]
    try:
        digest = sonar.module("suite").digest(sonar.load_suite(step["suite"]))
    except sonar.SonarUnavailable as error:
        return problems + [f"the benchmark client: {error}"]
    except (ValueError, OSError):
        return problems
    recorded = json.loads((path / "suite.json").read_text(encoding="utf-8"))["suite_sha256"]
    if recorded != digest:
        problems.append(f"reference {step['reference']} is a run of suite {step['suite']} {recorded[:12]}, "
                        f"which is now {digest[:12]}; a changed suite is a new suite: measure the reference again")
    if step.get("reference_repeat"):
        again = ROOT / step["reference_repeat"]
        if not (again / "suite.json").is_file():
            problems.append(f"reference repeat {step['reference_repeat']} is not a suite run (no suite.json)")
        elif json.loads((again / "suite.json").read_text(encoding="utf-8"))["suite_sha256"] != recorded:
            problems.append(f"reference repeat {step['reference_repeat']} is not a run of the reference's suite")
    return problems


def validate_steps(spec: dict, job: dict) -> list[dict]:
    experiment = spec["experiment"]
    tier = TIERS[job.get("tier", "full")]
    config = arm_config_path(experiment, job["config"])
    out = f"results/private/determinism/{job['name']}"
    url = HEAD_URL
    chunk = str(job.get("chunk", 4000))
    steps = [{"kind": "boot", "config": config, "label": job["name"]},
             {"kind": "fresh_inventory", "config": config},
             {"kind": "script", "argv": [f"{experiment}/c8_trace.py", url, f"{out}/c8", "--rounds", "1",
                                         "--tokens", "16"], "out": f"{out}/c8-runs.jsonl"}]
    scenarios = [f"{experiment}/scenario_trace.py", url, f"{out}/scenarios", "--repeats", "1", "--chunk", chunk]
    if tier["scenarios"]:
        scenarios += ["--scenarios", tier["scenarios"]]
    steps.append({"kind": "script", "argv": scenarios, "out": f"{out}/scenario-runs.jsonl"})
    dirs = ["c8", "scenarios"]
    if tier["mixes"]:
        steps.append({"kind": "script", "argv": [f"{experiment}/trace_mixes.py", url, f"{out}/mixes",
                                                 "--repeats", "1", "--tokens", "64", "--prompts",
                                                 "json,prose,long"], "out": f"{out}/mixes-runs.jsonl"})
        dirs.append("mixes")
    if job.get("restart", True):
        restart = [f"{experiment}/scenario_trace.py", url, f"{out}/scenarios", "--repeats", "1", "--chunk",
                   chunk, "--suffix", "-bootB"]
        if tier["restart_scenarios"]:
            restart += ["--scenarios", tier["restart_scenarios"]]
        steps.append({"kind": "boot", "config": config, "label": f"{job['name']} boot B"})
        steps.append({"kind": "script", "argv": restart, "out": f"{out}/scenario-runs-bootB.jsonl"})
    steps.append(stop_step(job))
    steps.append({"kind": "analyze", "out": out, "dirs": dirs, "config": config})
    for step in steps:
        if HEAD_URL in step.get("argv", []):
            step["url_config"] = config
    return steps


PROFILE_WORKLOADS = {
    "decode": ("profile_decode.py", ["--tokens", "128"]),
    "c8": ("profile_c8.py", ["--case", "json", "--streams", "8", "--tokens", "128"]),
    "prefill": ("profile_prefill.py", ["--tokens", "16384"]),
    "one_row": ("profile_one_row.py", []),
    # The bench's code point at sixteen streams (the experiment's profile_c8.py needs a
    # code case).
    "code16": ("profile_c8.py", ["--case", "code", "--streams", "16", "--tokens", "256"]),
}


def profile_steps(spec: dict, job: dict) -> list[dict]:
    """Torch-profiled arms (run55's method): per arm and workload every rank's trace, with
    each node's thread telemetry beside it, then kernel summaries and cost comparisons against
    the first arm, computed while the cluster is stopped."""
    experiment = spec["experiment"]
    out = f"results/private/determinism/{spec['run']}"
    workloads = job.get("workloads", [name for name in PROFILE_WORKLOADS if name != "one_row"])
    steps = []
    for arm in job["arms"]:
        config = arm_config_path(experiment, arm["config"])
        steps.append({"kind": "boot", "config": config, "label": arm["label"]})
        steps.append({"kind": "curves", "label": arm["label"], "config": config,
                      "out": f"{out}/curves-{arm['label']}.json"})
        for workload in workloads:
            script, defaults = PROFILE_WORKLOADS[workload]
            extra = job.get("workload_args", {}).get(workload, defaults)
            steps.append({"kind": "profile", "config": config, "label": arm["label"], "workload": workload,
                          "argv": [f"{experiment}/{script}", HEAD_URL, *extra], "url_config": config,
                          "out": f"{out}/{arm['label']}"})
    steps.append(stop_step(job))
    steps.append({"kind": "costs", "experiment": experiment, "out": out, "workloads": workloads,
                  "labels": [arm["label"] for arm in job["arms"]],
                  "config": arm_config_path(experiment, job["arms"][0]["config"])})
    return steps


def kernel_steps(spec: dict, job: dict) -> list[dict]:
    return [stop_step(job),
            {"kind": "kernel", "bundles": job["bundles"], "out": f"results/private/lab/{spec['run']}"}]


def sync_steps(spec: dict, job: dict) -> list[dict]:
    return [{"kind": "sync"}]


def image_steps(spec: dict, job: dict) -> list[dict]:
    """Build an arm's image on one node with serving stopped (unless that node has the tag),
    copy it to the others in the listed order ([source node, target ssh address]: the CX7
    links), and require one image ID on every node. A tag whose vLLM tree label differs
    from the recipe's is stale and is removed from every node first."""
    experiment = spec["experiment"]
    return [stop_step(job),
            {"kind": "image", "config": arm_config_path(experiment, job["config"]), "node": job["node"],
             "copies": [list(c) for c in job.get("copies", [])], "out": f"results/private/lab/{spec['run']}"}]


def fabric_steps(spec: dict, job: dict) -> list[dict]:
    """A model-free script on every node at once (rank = the node's rank), in one arm's image,
    environment and mounts: the collective probe's container with the arm's overlays, while
    serving is stopped. The job's "environment" overrides variables of the arm's (a sweep of
    transport settings without an arm each). Each node's output is saved under the run."""
    experiment = spec["experiment"]
    return [stop_step(job),
            {"kind": "fabric", "config": arm_config_path(experiment, job["config"]),
             "script": arm_config_path(experiment, job["script"]), "args": [str(a) for a in job.get("args", [])],
             "environment": {k: str(v) for k, v in job.get("environment", {}).items()},
             "label": job.get("label", Path(job["script"]).stem), "out": f"results/private/lab/{spec['run']}"}]


def gpu_clocks_steps(spec: dict, job: dict) -> list[dict]:
    """Lock every node's GPU SM clock to "lock_mhz" [min, max] for the jobs that follow, or
    reset it ("reset": true). The lock survives boots; closing the window resets it."""
    if job.get("reset"):
        return [{"kind": "gpu_clocks", "lock": None}]
    low, high = (int(v) for v in job["lock_mhz"])
    if not 0 < low <= high:
        raise SystemExit(f"gpu_clocks lock_mhz needs 0 < min <= max, got {job['lock_mhz']}")
    return [{"kind": "gpu_clocks", "lock": [low, high]}]


AGENTX_CLEAN_SECONDS = 15  # bin/spark workload --duration before every point: no request may run


def agentx_steps(spec: dict, job: dict) -> list[dict]:
    """SemiAnalysis AgentX on one arm at each concurrency in "points" (in that order). Every
    point boots the arm afresh (an empty prefix cache, counters from zero), checks that the
    server saw no request for AGENTX_CLEAN_SECONDS (bin/spark workload), then runs the pinned
    harness inside bin/spark workload for its warm-up and "duration" seconds (AgentX: 3600).
    Results go to results/private/agentx/<run>/<label>-c<N>; the table compares the points.
    A failed point keeps its evidence and the next point boots and runs."""
    experiment, run = spec["experiment"], spec["run"]
    arm = job["arm"]
    config = arm_config_path(experiment, arm["config"])
    points = [int(point) for point in job["points"]]
    if not points or min(points) < 1 or len(set(points)) != len(points):
        raise SystemExit(f"agentx points must be distinct positive concurrencies, got {job['points']}")
    dataset = job.get("dataset", agentx.DATASET)
    if dataset not in agentx.DATASETS:
        raise SystemExit(f"agentx dataset {dataset} is not pinned in scripts/agentx.py")
    out = f"results/private/agentx/{run}"
    seed = int(job.get("seed", agentx.SEED))
    # The corpus is rebuilt once per dataset, seed and tokenizer, with serving stopped (tens of
    # GiB); a host that has it skips the step and never stops serving for it.
    steps, labels = [{"kind": "agentx_prepare", "config": config, "dataset": dataset, "seed": seed,
                      "out": f"{out}/prepare.log"}], []
    for concurrency in points:
        label = f"{arm['label']}-c{concurrency}"
        labels.append(label)
        steps.append(boot_step(run, {**arm, "label": label}, config))
        steps.append({"kind": "clean", "config": config, "label": label, "seconds": AGENTX_CLEAN_SECONDS,
                      "out": f"{out}/{label}/clean.json"})
        steps.append({"kind": "agentx", "config": config, "label": label, "concurrency": concurrency,
                      "duration": int(job.get("duration", agentx.DURATION)), "seed": seed,
                      "dataset": dataset, "harness_args": [str(a) for a in job.get("harness_args", [])],
                      "out": f"{out}/{label}"})
    steps.append({"kind": "table", "argv": ["scripts/agentx.py", "table", run, *labels],
                  "out": f"results/private/lab/{run}-table.txt"})
    return steps


def agentx_target(config: str) -> dict:
    """What the harness needs from an arm: the server's URL and served name, the checkpoint
    (repository and revision, from its hub snapshot) whose tokenizer it uses, the hub cache,
    and the cores the serving container is pinned to (the client stays off them)."""
    cluster = spark.read_cluster(config)
    nodes = nodes_config()
    home = spark.node_home(cluster["host"].get("home"), nodes.get("ssh_user"))
    head = next(node for node in nodes["nodes"] if node["head"])
    snapshot = spark.cluster_recipe.model_snapshot(cluster).format(home=home)
    found = re.search(r"(.*)/models--([^/]+?)--([^/]+)/snapshots/([0-9a-f]{40})/?$", snapshot)
    if not found:
        raise SystemExit(f"{config}: the model snapshot {snapshot} is not a hub cache snapshot")
    pinned = [arg.split("=", 1)[1] for arg in cluster["container"].get("docker_run_args", [])
              if arg.startswith("--cpuset-cpus=")]
    return {"url": f"http://{head['management_ip']}:{spark.serve_arg(cluster, '--port')}",
            "model": spark.serve_arg(cluster, "--served-model-name"),
            "tokenizer": f"{found.group(2)}/{found.group(3)}", "revision": found.group(4),
            "hub": found.group(1), "avoid_cpus": pinned[0] if pinned else None}


def agentx_command(step: dict) -> list[str]:
    """bin/spark workload (the server's view of the whole run) around scripts/agentx.py run."""
    target = agentx_target(step["config"])
    out = step["out"]
    command = [sys.executable, "scripts/agentx.py", "run", target["url"], "--model", target["model"],
               "--tokenizer", target["tokenizer"], "--tokenizer-revision", target["revision"],
               "--hf-hub-cache", target["hub"], "--concurrency", str(step["concurrency"]),
               "--duration", str(step["duration"]), "--seed", str(step["seed"]), "--dataset", step["dataset"],
               "--out", out, "--require-prepared"]
    if target["avoid_cpus"]:
        command += ["--avoid-cpus", target["avoid_cpus"]]
    if step.get("harness_args"):
        command += ["--", *step["harness_args"]]
    return [sys.executable, "bin/spark", "--cluster-config", step["config"], "workload", "--interval", "30",
            "--label", step["label"], "--json", f"{out}/server-workload.json", "--", *command]


def agentx_prepare_command(step: dict) -> list[str]:
    """scripts/agentx.py prepare inside our window, with serving stopped and every core free."""
    target = agentx_target(step["config"])
    return [sys.executable, "scripts/agentx.py", "prepare", "--in-window", "--tokenizer", target["tokenizer"],
            "--tokenizer-revision", target["revision"], "--hf-hub-cache", target["hub"],
            "--dataset", step["dataset"], "--seed", str(step["seed"]), "--model", target["model"]]


def agentx_prepared(step: dict) -> bool:
    """This host rebuilt the dataset for this seed and the arm's tokenizer."""
    marker = agentx.prepared_marker(step["dataset"], step["seed"])
    if not marker.exists():
        return False
    record = json.loads(marker.read_text())
    target = agentx_target(step["config"])
    return (record.get("tokenizer"), record.get("tokenizer_revision"), record.get("harness")) == (
        target["tokenizer"], target["revision"], agentx.HARNESS_VERSION)


def clean_command(step: dict) -> list[str]:
    return [sys.executable, "bin/spark", "--cluster-config", step["config"], "workload",
            "--duration", str(step["seconds"]), "--label", f"{step['label']} clean", "--json", step["out"]]


def clean_problems(summary: dict) -> list[str]:
    """A clean window: nothing finished, ran or waited on the server during it."""
    problems = []
    finished = summary.get("requests", {}).get("finished", 0)
    if finished:
        problems.append(f"{finished} requests finished")
    for gauge in ("num_requests_running", "num_requests_waiting"):
        peak = summary.get("load", {}).get(gauge, {}).get("max", 0)
        if peak:
            problems.append(f"{gauge} reached {peak:g}")
    return problems


def agentx_problems(step: dict) -> list[str]:
    """What would fail only inside the window: the harness not installed here, the dataset not
    fetched (a download: never inside a window), the tokenizer's snapshot missing."""
    problems = []
    if not (agentx.VENV / "bin" / "agentx").exists():
        problems.append(f"the AgentX harness is not installed at {agentx.VENV} (scripts/agentx.py install)")
    if (ROOT / step["config"]).is_file():
        target = agentx_target(step["config"])
        missing = [path for path in agentx.fetched_paths(step["dataset"], target["hub"]) if not path.exists()]
        if missing:
            problems.append(f"{step['dataset']} is not fetched on this host ({missing[0]}): "
                            "scripts/agentx.py fetch, between windows")
        snapshot = (Path(target["hub"]) / f"models--{target['tokenizer'].replace('/', '--')}" / "snapshots"
                    / target["revision"] / "tokenizer.json")
        if not snapshot.exists():
            problems.append(f"the tokenizer {snapshot} is not on this host")
    return problems


# Lab extras that are Sonar commands (spark_ds41f/sonar.py); their arguments are checked with
# Sonar's parser, as each shim will pass them.
SONAR_SHIMS = {"scripts/sonar_run.py": "run", "scripts/sonar_engine.py": "engine",
               "scripts/sonar_model.py": "model", "scripts/sonar_suite.py": "suite",
               "scripts/sonar_determinism.py": "determinism", "scripts/sonar_single.py": "single",
               "scripts/sonar_ttft.py": "ttft", "scripts/sonar_mixed.py": "mixed",
               "scripts/distinct_streams.py": "streams", "scripts/acceptance_sweep.py": "acceptance"}


def sonar_parse(command: str, args: list[str]):
    """Parse a shim's arguments as Sonar will, and for a suite every step's too."""
    main = sonar.module("sonar.__main__")
    if command == "suite":
        args = sonar.suite_arguments(args)
    elif command == "mixed":
        args = sonar.mixed_arguments(args)
    parsed = main.build_parser().parse_args([command, *args])
    if command == "suite":
        suite = sonar.module("suite")
        for suite_step in suite.load(parsed.suite)["steps"]:
            main.build_parser().parse_args(suite.arguments(suite_step, parsed.url, "o.json", "l", parsed.corpus))
    return parsed


def plan_problems(steps: list[dict]) -> list[str]:
    """What would fail only after a boot: a missing arm configuration or script, or
    Sonar arguments its parser rejects."""
    problems = []
    for step in steps:
        if step["kind"] in ("boot", "image", "fabric", "train"):
            if not (ROOT / step["config"]).is_file():
                problems.append(f"arm configuration {step['config']} does not exist")
            else:
                problems.extend(f"{step['config']}: {problem}" for problem in arm_problems(step["config"]))
        if step["kind"] == "cli" and step.get("suite"):
            problems.extend(suite_problems(step))
        if step["kind"] == "table" and "reference" in step:
            problems.extend(reference_problems(step))
        if step["kind"] == "agentx_prepare":
            problems.extend(agentx_problems(step))
        if step["kind"] == "train" and (ROOT / step["config"]).is_file():
            problems.extend(train.step_problems(step))
        if step["kind"] not in ("script", "profile"):
            continue
        script, args = step["argv"][0], step["argv"][1:]
        if "evidence" in step:
            try:
                functional_evidence.validate_contract(step["evidence"])
            except (TypeError, ValueError) as error:
                problems.append(f"{script}: invalid evidence contract: {error}")
            prior = [ROOT / step["out"], ROOT / (step["out"] + ".evidence.json")]
            if isinstance(step["evidence"], dict) and step["evidence"].get("record_requests"):
                prior.append((ROOT / step["out"]).with_suffix(".requests"))
            if any(path.exists() for path in prior):
                problems.append(f"{step['out']}: prior required evidence exists; use a distinct run")
        if not (ROOT / script).is_file():
            problems.append(f"script {script} does not exist")
        elif script in SONAR_SHIMS:
            errors = io.StringIO()
            try:
                with contextlib.redirect_stderr(errors):
                    sonar_parse(SONAR_SHIMS[script], args)
            except SystemExit:
                problems.append(f"{script} {shlex.join(args[1:])}: {errors.getvalue().strip().splitlines()[-1]}")
            except sonar.SonarUnavailable as error:
                problems.append(f"{script}: the benchmark client: {error}")
            except (ValueError, OSError) as error:
                problems.append(f"{script} {shlex.join(args[1:])}: {error}")
    return list(dict.fromkeys(problems))


def arm_problems(config: str) -> list[str]:
    """The checks cluster start --apply makes on the arm before it touches a node (its
    locks, kernel backend, topology and benchmark reference), so a refusal shows before
    the window stops serving."""
    cluster, nodes, upstreams = spark.configuration(argparse.Namespace(cluster_config=config))
    return spark.split_findings(spark.local_doctor(cluster, nodes, upstreams))[0]


def suite_problems(step: dict) -> list[str]:
    """A bench --suite step: the suite and every step's Sonar arguments parse, and a
    suite that times the engine grid runs on an arm with the dev-mode collective RPC."""
    config = step["argv"][step["argv"].index("--cluster-config") + 1]
    errors = io.StringIO()
    try:
        suite = sonar.module("suite")
        build_parser = sonar.module("sonar.__main__").build_parser
    except sonar.SonarUnavailable as error:
        return [f"suite {step['suite']}: the benchmark client: {error}"]
    try:
        definition = sonar.load_suite(step["suite"])
        with contextlib.redirect_stderr(errors):
            for suite_step in definition["steps"]:
                build_parser().parse_args(suite.arguments(suite_step, "http://head:8000", "o.json", "l", None))
    except SystemExit:
        return [f"suite {step['suite']}: {errors.getvalue().strip().splitlines()[-1]}"]
    except (ValueError, OSError) as error:
        return [f"suite {step['suite']}: {error}"]
    if (ROOT / config).is_file() and suite.needs_dev_rpc(definition):
        if spark.read_cluster(config).get("environment", {}).get("VLLM_SERVER_DEV_MODE") != "1":
            return [f"suite {step['suite']} times the engine grid, but {config} lacks VLLM_SERVER_DEV_MODE=1 "
                    "(the dev-mode collective RPC)"]
    return []


def plan(spec: dict) -> list[dict]:
    builders = {"measure": measure_steps, "validate": validate_steps, "kernel": kernel_steps,
                "profile": profile_steps, "sync": sync_steps, "fabric": fabric_steps, "image": image_steps,
                "gpu_clocks": gpu_clocks_steps, "agentx": agentx_steps, "train": train_steps}
    steps = []
    for job in spec["jobs"]:
        if job["kind"] not in builders:
            raise SystemExit(f"unknown job kind {job['kind']!r}")
        steps.extend(builders[job["kind"]](spec, job))
    return steps


def describe_step(step: dict) -> str:
    if step["kind"] == "boot":
        memory = (", compact memory first" if step.get("compact") else ", memory snapshot first") if step.get("memory_out") else ""
        if step.get("startup_memory_out"):
            memory += ", memory sampled to ready"
        if step.get("keep_kv_cache"):
            memory += ", saved conversations kept"
        return f"boot {step['config']} ({step['label']}{memory})"
    if step["kind"] == "cli":
        return "bin/spark " + shlex.join(step["argv"])
    if step["kind"] == "script":
        return "python3 " + shlex.join(step["argv"]) + f" > {step['out']}"
    if step["kind"] == "profile":
        return f"profile {step['label']} {step['workload']}: python3 " + shlex.join(step["argv"])
    if step["kind"] == "costs":
        return f"summarize kernels and compare costs against {step['labels'][0]} ({', '.join(step['workloads'])})"
    if step["kind"] == "sync":
        return "sync node checkouts to origin/main"
    if step["kind"] == "stop":
        return "bin/spark " + shlex.join(stop_arguments(step.get("remove", False)))
    if step["kind"] == "curves":
        return f"save the boot's measured step costs > {step['out']}"
    if step["kind"] == "table":
        return "python3 " + shlex.join(step["argv"]) + f" > {step['out']}"
    if step["kind"] == "analyze":
        return f"analyze {step['out']} {','.join(step['dirs'])} on every node, in parallel"
    if step["kind"] == "kernel":
        return "kernel-lab " + ", ".join(f"{b['bundle']}@{b['node']}" for b in step["bundles"])
    if step["kind"] == "fabric":
        return f"fabric {step['script']} on every node ({step['config']})"
    if step["kind"] == "image":
        return f"image of {step['config']} built on {step['node']}, copied {len(step['copies'])} times"
    if step["kind"] == "clean":
        return "bin/spark " + shlex.join(clean_command(step)[2:]) + ": no request may finish, run or wait"
    if step["kind"] == "agentx_prepare":
        return (f"unless this host has rebuilt {step['dataset']} for seed {step['seed']}: stop serving, then "
                + shlex.join(agentx_prepare_command(step)[1:]) if (ROOT / step["config"]).is_file()
                else f"rebuild {step['dataset']} (arm {step['config']} missing)")
    if step["kind"] == "train":
        return (f"training gate {step['gate']} ({step['config']})" if step.get("gate")
                else f"train {step['name']} for up to {step['hours']:g} h ({step['config']})")
    if step["kind"] == "agentx":
        return (f"agentx {step['label']}: {step['concurrency']} sessions, {step['duration']} s measured, "
                f"{step['dataset']} seed {step['seed']} > {step['out']}")
    if step["kind"] == "gpu_clocks":
        lock = step["lock"]
        return f"lock GPU SM clocks to {lock[0]}-{lock[1]} MHz on every node" if lock else "reset GPU clocks on every node"
    return step["kind"]


# ---------------------------------------------------------------- execution

def run_script(step: dict) -> int:
    out = ROOT / step["out"]
    out.parent.mkdir(parents=True, exist_ok=True)
    declared = "evidence" in step
    evidence_out = Path(str(out) + ".evidence.json")
    if declared and evidence_out.exists():
        raise FileExistsError(f"prior evidence exists: {evidence_out}")
    with out.open("x" if declared else "w") as handle:
        code = subprocess.run([sys.executable, *step_argv(step)], cwd=ROOT, stdout=handle,
                              stderr=subprocess.STDOUT, env=api_key.script_environment()).returncode
    if not declared:
        return code
    result = functional_evidence.evaluate(out, step["evidence"])
    result["process_exit"] = code
    if code:
        result["errors"].append(f"collector exited {code}")
        result.update(required_evidence_passed=False, status="failed")
    write_json_atomic(evidence_out, result)
    if not result["required_evidence_passed"]:
        log(f"required evidence failed: {evidence_out}: {'; '.join(result['errors'])}")
        return code or 1
    return 0


def run_logged(argv: list[str], log_path: str) -> int:
    """A repository command with its output in ``log_path`` (a long run is followed there)."""
    path = ROOT / log_path
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        return subprocess.run(argv, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT).returncode


def fresh_inventory(config: str | None = None) -> None:
    nodes, container = nodes_config(), container_name(config)
    for node in nodes["nodes"]:
        spark.run_ssh(nodes, node, "docker", "exec", container, "sh", "-c",
                       f"rm -f {TRACE_LOG_DIR}/inventory-* {TRACE_LOG_DIR}/plans-*")


def analyze(step: dict) -> dict:
    """analyze_trace4.py per node, the three nodes concurrently (cluster stopped: memory is free)."""
    if running_anywhere():
        raise SystemExit("analysis needs the cluster stopped")
    config = spark.read_cluster(step["config"])
    image = config["container"]["image"]
    experiment = str(Path(step["config"]).parent)
    out = ROOT / step["out"]

    def one_node(node: str) -> None:
        for d in step["dirs"]:
            with (out / f"analysis4-{d}-{node}.jsonl").open("w") as handle:
                process = subprocess.run(
                    ["docker", "run", "--rm", "--memory=16g", "-e", "CUDA_VISIBLE_DEVICES=",
                     "-v", f"{ROOT / experiment / 'analyze_trace4.py'}:/a.py:ro", "-v", f"{out / d}:/t:ro",
                     "--entrypoint", "python3", image, "/a.py", "/t", "--node", node, "--chain", "12",
                     "--all-pairs"], text=True, capture_output=True)
                handle.write("".join(line + "\n" for line in (process.stdout + process.stderr).splitlines()
                                     if "Warn" not in line))

    names = [node["name"] for node in nodes_config()["nodes"]]
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(names)) as pool:
        list(pool.map(one_node, names))
    summary = summarize_analysis(out)
    write_json_atomic(out / "analysis-summary.json", summary)
    return summary


def profiler_dir(config_path: str) -> str:
    """The container's torch profiler directory, from the arm's --profiler-config."""
    args = spark.read_cluster(config_path)["serve_args"]
    return json.loads(args[args.index("--profiler-config") + 1])["torch_profiler_dir"]


def profile_workload(step: dict) -> None:
    """One workload under the torch profiler. Every rank's trace is collected (rank r runs on
    node r): rank 0 alone hides time the others spend computing while it waits in collectives."""
    container_dir = profiler_dir(step["config"])
    host_relative = container_dir.replace("/cache/", "cache/", 1)
    nodes = nodes_config()
    repo = spark.repository_path(production_configuration()[0])
    out = ROOT / step["out"]
    out.mkdir(parents=True, exist_ok=True)
    workload = step["workload"]
    container = container_name(step["config"])

    def in_container(node: dict, script: str) -> subprocess.CompletedProcess:
        return spark.run_ssh(nodes, node, "docker", "exec", container, "sh", "-c", script)

    def each(function):
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(nodes["nodes"])) as pool:
            return list(pool.map(function, nodes["nodes"]))

    each(lambda node: in_container(node, f"mkdir -p {container_dir} && rm -rf {container_dir}/*.json.gz "
                                         f"{container_dir}/{workload}"))
    with (out / f"{workload}.json").open("w") as handle:
        code = subprocess.run([sys.executable, *step_argv(step)], cwd=ROOT, stdout=handle,
                              stderr=subprocess.STDOUT, env=api_key.script_environment()).returncode
    log(f"profile {step['label']} {workload} exit {code}")
    if code:
        raise RuntimeError(f"profile {step['label']} {workload} failed with exit {code}; see {out / (workload + '.json')}")

    def trace_bytes(node: dict) -> int:
        result = spark.run_ssh(nodes, node, "sh", "-c",
                                f"cat {repo}/{host_relative}/*rank*.json.gz 2>/dev/null | wc -c")
        return int(result.stdout.strip() or 0)

    before = None
    for _ in range(120):  # traces are written after /stop_profile; wait until every node's stops growing
        sizes = each(trace_bytes)
        if all(sizes) and sizes == before:
            break
        before = sizes
        time.sleep(5)
    else:
        raise RuntimeError(f"profile {step['label']} {workload}: traces under {host_relative} "
                           f"did not settle on every rank: {before}")
    each(lambda node: in_container(node, f"mkdir -p {container_dir}/{workload} && "
                                         f"mv {container_dir}/*rank*.json.gz {container_dir}/{workload}/"))

    def fetch(node: dict) -> None:
        target = out / f"{workload}-trace" / node["name"]
        target.mkdir(parents=True, exist_ok=True)
        subprocess.run(["rsync", "-a", "-e", "ssh " + " ".join(spark.ssh_options()),
                        f"{spark.transfer_target(nodes, node)}:{repo}/{host_relative}/{workload}/", f"{target}/"],
                       check=False)

    each(fetch)


def profile_costs(step: dict) -> None:
    """summarize_kernels.py per arm, workload and rank (three at a time), then analyze_costs.py of
    each arm against the first, rank by rank; the cluster is stopped, so memory is free."""
    if running_anywhere():
        raise SystemExit("kernel summaries need the cluster stopped")
    image = spark.read_cluster(step["config"])["container"]["image"]
    experiment, out = ROOT / step["experiment"], ROOT / step["out"]
    names = [node["name"] for node in nodes_config()["nodes"]]

    def docker_python(script: str, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["docker", "run", "--rm", "--memory=16g", "-e", "CUDA_VISIBLE_DEVICES=",
                               "-v", f"{experiment / script}:/s.py:ro", "-v", f"{out}:/o",
                               "--entrypoint", "python3", image, "/s.py", *args], text=True, capture_output=True)

    def summarize(item: tuple[str, str, str]) -> None:
        label, workload, node = item
        traces = sorted((out / label / f"{workload}-trace" / node).glob("*.json.gz"))
        if traces:
            docker_python("summarize_kernels.py", f"/o/{label}/{workload}-kernels-{node}.json",
                          f"/o/{label}/{workload}-trace/{node}/{traces[0].name}")

    items = [(label, workload, node) for label in step["labels"] for workload in step["workloads"]
             for node in names]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(summarize, items))
    base = step["labels"][0]
    for label in step["labels"][1:]:
        for workload in step["workloads"]:
            for node in names:
                extra = ["--total"] if workload == "prefill" else []
                result = docker_python("analyze_costs.py", f"/o/{base}/{workload}-kernels-{node}.json",
                                       f"/o/{label}/{workload}-kernels-{node}.json", *extra, "--top", "25")
                (out / f"costs-{label}-{workload}-{node}.txt").write_text(result.stdout + result.stderr)
                log(f"costs {label} {workload} {node} against {base}:")
                print("\n".join(result.stdout.splitlines()[:12]), flush=True)


def sync_checkouts() -> bool:
    """Move every node's checkout to origin/main (between jobs: nothing runs from them)."""
    subprocess.run(["git", "-C", str(ROOT), "fetch", "-q", "origin"], check=False)
    moved = subprocess.run(["git", "-C", str(ROOT), "checkout", "-q", "--detach", "origin/main"])
    if moved.returncode:
        return False
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True,
                          capture_output=True).stdout.strip()
    ok = spark_cli("--cluster-config", PRODUCTION_CONFIG, "cluster", "sync", "--apply") == 0
    log(f"sync to {head} " + ("OK" if ok else "FAILED"))
    return ok


def summary_lines(paths: list[str]) -> str:
    """The last JSON line carrying a "summary" key of each workload output, grouped by workload."""
    lines = []
    for path in paths:
        file = ROOT / path
        if not file.exists():
            continue
        records = [l for l in file.read_text().splitlines() if l.startswith("{") and '"summary"' in l]
        lines.append(f"{file.stem}: {records[-1] if records else '(no summary)'}")
    return "\n".join(lines) + "\n"


CURVE_POINTS = (1, 6, 12, 24, 48, 256, 1024, 2048, 4096)


def save_engine_logs(out: str, lines: int = 4000, config: str | None = None) -> None:
    """After a failed step: every node's serving-container log tail, beside the step's
    output (``<out>.engine-<node>.log``), so a crash keeps its stack trace after the next
    boot replaces the container. ``config`` is the booted arm (default: production)."""
    try:
        nodes, container = nodes_config(), container_name(config)
        for node in nodes["nodes"]:
            result = spark.run_ssh(nodes, node, "docker", "logs", "--tail", str(lines), container)
            path = ROOT / f"{out}.engine-{node['name']}.log"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(result.stdout + result.stderr)
        log(f"saved serving logs beside {out}")
    except Exception as error:  # noqa: BLE001 - never fail the run over its evidence
        log(f"serving logs not saved: {error}")


def save_curves(step: dict) -> None:
    """The boot's measured DSpark step costs (vllm-0048 log line), if the arm logs them.

    Only images before vLLM 0184 time a boot profile; it runs on padding rows, which the
    MoE routers skip, so padded-row costs leave out a real step's largest part."""
    logs = subprocess.run(["docker", "logs", container_name(step.get("config"))], text=True, capture_output=True)
    lines = [l for l in (logs.stdout + logs.stderr).splitlines() if "Profiled DSpark step costs" in l]
    if not lines:
        return
    found = re.search(r"verify (\[.*?\]\]) draft (\[.*\]\])", lines[-1])
    if not found:
        return
    out = ROOT / step["out"]
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(out, {"rows": "padded", "verify": json.loads(found.group(1)),
                            "draft": json.loads(found.group(2))})


def curves_table(paths: list[str]) -> str:
    """Verify step cost (ms) at fixed token counts per arm, against the first arm with the
    same row kind (padded rows skip routed MoE, so they never compare with real rows)."""
    rows, bases = [], {}
    for path in paths:
        file = ROOT / path
        if not file.exists():
            continue
        data = json.loads(file.read_text())
        kind = data.get("rows", "padded")
        verify = dict((int(x), float(y)) for x, y in data["verify"])
        label = file.stem.removeprefix("curves-")
        base = bases.get(kind)
        cells = []
        for point in CURVE_POINTS:
            nearest = min(verify, key=lambda tokens: abs(tokens - point)) if verify else None
            value = verify.get(nearest)
            if base is None or value is None or base.get(point) is None:
                cells.append(f"{nearest}:{value:.2f}" if value is not None else "-")
            else:
                cells.append(f"{nearest}:{value:.2f} ({100 * (value / base[point] - 1):+.1f}%)")
        if base is None:
            bases[kind] = {point: verify.get(min(verify, key=lambda t: abs(t - point))) for point in CURVE_POINTS}
        rows.append(f"  {label:<14} {kind:<6} " + "  ".join(cells))
    if not rows:
        return ""
    return ("target step cost at fixed token counts, ms (boot profile, vllm-0048; padded rows skip "
            "routed MoE, real rows include it):\n" + "\n".join(rows))


def summarize_analysis(out: Path) -> dict:
    totals = {}
    for path in sorted(out.glob("analysis4-*.jsonl")):
        entry = {"pairs": 0, "rows": 0, "differing": 0, "outputs_differ": 0, "cross_boot_pairs": 0,
                 "cross_boot_rows": 0, "recompute_mismatches": 0}
        for line in path.read_text().splitlines():
            if not line.startswith("{"):
                continue
            record = json.loads(line)
            if "rows_compared" in record:
                entry["pairs"] += 1
                entry["rows"] += record["rows_compared"]
                entry["differing"] += record["rows_differing"]
                entry["outputs_differ"] += not record["outputs_equal"]
                if ("bootB" in record["request"]) != ("bootB" in record["against"]):
                    entry["cross_boot_pairs"] += 1
                    entry["cross_boot_rows"] += record["rows_compared"]
            entry["recompute_mismatches"] += len(record.get("recomputed_mismatch") or [])
        totals[path.stem] = entry
    totals["passed"] = all(e["differing"] == 0 and e["outputs_differ"] == 0 and e["recompute_mismatches"] == 0
                           for k, e in totals.items() if k != "passed") and len(totals) > 0
    return totals


FABRIC_PORT = 29581  # the fabric scripts' rendezvous, apart from serving's


def fabric_command(cluster: dict, nodes: dict, node: dict, script: str, args: list[str],
                   environment: dict | None = None) -> list[str]:
    """The collective probe's container (image, per-node environment, devices, limits) with the
    arm's mounts and ``environment`` over its variables, running ``script`` with the probe's
    rank arguments followed by ``args``."""
    base = spark.collective_probe_command(cluster, nodes, node, FABRIC_PORT)
    repo = spark.repository_path(cluster)
    start = base.index("python3")
    head = [f"{repo}/{script}:/fabric.py:ro" if arg == f"{repo}/scripts/probe_collectives.py:/probe.py:ro"
            else arg for arg in base[:start]]
    environment = environment or {}
    kept = []
    for i, arg in enumerate(head):  # drop the arm's value of an overridden variable
        if i > 0 and head[i - 1] == "--env" and arg.split("=", 1)[0] in environment:
            kept.pop()
            continue
        kept.append(arg)
    image = kept.index(cluster["container"]["image"])
    overrides = [value for key, item in sorted(environment.items()) for value in ("--env", f"{key}={item}")]
    mounts = [value for bind in spark.expected_binds(cluster) for value in ("--volume", bind)]
    return (kept[:image] + overrides + mounts + kept[image:]
            + ["python3", "/fabric.py", *base[start + 2:], *args])


def run_fabric(step: dict) -> list[dict]:
    """Run a fabric step on every node concurrently; save each node's output."""
    cluster, nodes, _ = spark.configuration(argparse.Namespace(cluster_config=step["config"]))
    out = ROOT / step["out"]
    out.mkdir(parents=True, exist_ok=True)

    def one(node: dict) -> dict:
        process = spark.run_ssh(nodes, node, *fabric_command(cluster, nodes, node, step["script"], step["args"],
                                                              step.get("environment")))
        (out / f"fabric-{step['label']}-{node['name']}.txt").write_text(process.stdout + process.stderr)
        return {"node": node["name"], "exit": process.returncode}

    with concurrent.futures.ThreadPoolExecutor(len(nodes["nodes"])) as pool:
        return list(pool.map(one, nodes["nodes"]))


def run_image(step: dict) -> str | None:
    """Build and distribute an image step's image; None on success, else the failure."""
    cluster, nodes, _ = spark.configuration(argparse.Namespace(cluster_config=step["config"]))
    image = cluster["container"]["image"]
    repo = spark.repository_path(cluster)
    out = ROOT / step["out"]
    out.mkdir(parents=True, exist_ok=True)

    def image_id(node: dict) -> str:
        process = spark.run_ssh(nodes, node, "docker", "image", "inspect", image, "--format", "{{.Id}}")
        return process.stdout.strip() if process.returncode == 0 else ""

    def image_layers(node: dict) -> str:
        """The image's layers (uncompressed content digests, in order): one image on every
        node has the same, whatever each node's storage. The image ID is not that: Docker's
        containerd image store names an image by its manifest, the overlay2 driver by its
        config, so a faithful copy between the two changes the ID (#488)."""
        process = spark.run_ssh(nodes, node, "docker", "image", "inspect", image, "--format",
                                "{{json .RootFS.Layers}}")
        return process.stdout.strip() if process.returncode == 0 else ""

    def tree(node: dict) -> str:
        process = spark.run_ssh(nodes, node, "docker", "image", "inspect", image, "--format",
                                "{{json .Config.Labels}}")
        if process.returncode:
            return ""
        return spark.source_labels.get(json.loads(process.stdout or "null") or {}, "vllm.tree") or ""

    # A tag whose vLLM tree differs from the recipe's is a stale build of the same name:
    # remove it everywhere (docker refuses while a container uses it) and build again.
    expected = spark.source_labels.get(cluster["container"].get("expected_labels", {}), "vllm.tree")
    for node in nodes["nodes"]:
        found = tree(node)
        if found and expected and found != expected:
            process = spark.run_ssh(nodes, node, "docker", "image", "rm", image)
            if process.returncode:
                return f"stale {image} on {node['name']} (tree {found[:12]}) could not be removed"
            log(f"removed stale {image} from {node['name']} (tree {found[:12]}, recipe {expected[:12]})")
    builder = spark.node_by_name(nodes, step["node"])
    if image_id(builder):
        log(f"image {image} already on {builder['name']}; not rebuilt")
    else:
        config = shlex.quote(step["config"])
        process = spark.run_ssh(nodes, builder, "bash", "-lc",
                                f"cd {shlex.quote(repo)} && bin/spark --cluster-config {config} build prepare"
                                f" && bin/spark --cluster-config {config} build image --apply")
        (out / f"image-build-{builder['name']}.txt").write_text(process.stdout + process.stderr)
        if process.returncode or not image_id(builder):
            return f"build of {image} on {builder['name']} failed (exit {process.returncode})"
        log(f"image {image} built on {builder['name']}")
    for source, target in step["copies"]:
        node = spark.node_by_name(nodes, source)
        started = time.time()
        process = spark.run_ssh(nodes, node, "bash", "-o", "pipefail", "-c",
                                f"docker save {shlex.quote(image)} | ssh -o BatchMode=yes {shlex.quote(target)}"
                                f" docker load")
        if process.returncode:
            return f"copy {source} -> {target} failed: {process.stderr.strip()[-300:]}"
        log(f"image copied {source} -> {target} in {time.time() - started:.0f} s")
    layers = {node["name"]: image_layers(node) for node in nodes["nodes"]}
    if len(set(layers.values())) != 1 or not all(layers.values()):
        differing = {name: value[:80] for name, value in layers.items()}
        return f"{image} differs between nodes (layers): {differing}"
    ids = {node["name"]: image_id(node)[:19] for node in nodes["nodes"]}
    log(f"image {image}: the same {len(json.loads(next(iter(layers.values()))))} layers on every node "
        f"(IDs {', '.join(sorted(set(ids.values())))})")
    return None


def bundle_hashes(bundle: Path, exclude: Path | None = None) -> dict[str, str]:
    """SHA-256 of each bundle input file, keyed by its path inside the bundle."""
    files = sorted(p for p in bundle.rglob("*") if p.is_file()
                   and (exclude is None or exclude not in p.parents))
    return {p.relative_to(bundle).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in files}


def run_kernel_bundles(step: dict) -> list[dict]:
    """Ship each bundle to ~/spark-lab on its node and run kernel-local there, nodes concurrently.

    Bundles, their inputs and outputs stay outside the deployment checkout: a bundle under
    development never dirties a node's checkout (a dirty checkout blocks cluster start), and
    ignored files never enter a checkout by copy. Paths listed under "sync" (inputs such as
    captures, kept out of git) go to ~/spark-lab/inputs/<path> on the other nodes.
    """
    cluster, nodes, _ = production_configuration()
    repo = spark.repository_path(cluster)
    run = Path(step["out"]).name
    home = spark.host_home(cluster)

    def rsync(node: dict, source: Path, destination: str) -> str | None:
        parent = str(Path(destination).parent)
        made = spark.run_ssh(nodes, node, "mkdir", "-p", parent)
        if made.returncode:
            return f"mkdir {parent} on {node['name']} failed: {made.stderr.strip()[-300:]}"
        process = subprocess.run(["rsync", "-a", "--delete" if source.is_dir() else "--checksum",
                                  "-e", "ssh " + " ".join(spark.ssh_options()),
                                  f"{source}/" if source.is_dir() else str(source),
                                  f"{spark.transfer_target(nodes, node)}:{destination}"
                                  f"{'/' if source.is_dir() else ''}"],
                                 check=False, capture_output=True, text=True)
        if process.returncode:
            return (f"transfer of {source} to {destination} on {node['name']} failed "
                    f"(exit {process.returncode}): {(process.stderr or '').strip()[-300:]}")
        return None

    def one(entry: dict) -> dict:
        node = spark.node_by_name(nodes, entry["node"])
        bundle = ROOT / entry["bundle"]
        candidate = json.loads((bundle / "candidate.json").read_text())
        remote = f"{home}/spark-lab/bundles/{run}/{bundle.name}"
        out = f"{home}/spark-lab/results/{run}/{bundle.name}-{entry['node']}"
        # Pin the identity before transfer: editing the local bundle while the node runs
        # must not invalidate a verdict for the copy that was sent.
        expected = bundle_hashes(bundle)
        failure = rsync(node, bundle, remote)
        if failure is None and not node["head"]:
            for relative in candidate.get("sync", []):
                failure = rsync(node, ROOT / relative, f"{home}/spark-lab/inputs/{relative}")
                if failure is not None:
                    break
        if failure is not None:
            return {"node": entry["node"], "bundle": entry["bundle"], "exit": None,
                    "passed": False, "errors": [failure]}
        process = spark.run_ssh(nodes, node, "bash", "-lc",
                                 f"cd {shlex.quote(repo)} && python3 scripts/lab.py kernel-local "
                                 f"{shlex.quote(remote)} --out {shlex.quote(out)}")
        verdict = {"node": entry["node"], "bundle": entry["bundle"], "exit": process.returncode}
        fetched = spark.run_ssh(nodes, node, "cat", f"{out}/verdict.json")
        if fetched.returncode == 0:
            verdict.update(json.loads(fetched.stdout))
        else:
            verdict.update({"passed": False, "errors": [process.stdout[-2000:], process.stderr[-2000:]]})
            return verdict
        verdict["exit"] = process.returncode
        if process.returncode:
            verdict["passed"] = False
            if not verdict.get("errors"):
                verdict["errors"] = [f"kernel-local exited {process.returncode}"]
        recorded = verdict.get("inputs_sha256")
        if not isinstance(recorded, dict):
            verdict["passed"] = False
            verdict["errors"] = [*verdict.get("errors", []),
                                 "verdict has no inputs_sha256 for the submitted bundle"]
        elif recorded != expected:
            differences = sorted(set(expected) ^ set(recorded) | {
                name for name in set(expected) & set(recorded) if expected[name] != recorded[name]})
            verdict["passed"] = False
            verdict["errors"] = [*verdict.get("errors", []),
                                 "bundle inputs differ from the submitted bundle: "
                                 + ", ".join(differences[:10])]
        return verdict

    # Same thermal starting point as a bench: every node below the cooling threshold.
    # The site's fan policy applies here too: on a board that cannot run the fan
    # control (host.fan_control false) cool_nodes returns without touching the fans,
    # exactly as command_bench passes it.
    names = sorted({entry["node"] for entry in step["bundles"]})
    spark.cool_nodes(nodes, [spark.node_by_name(nodes, name) for name in names],
                      spark.COOL_BELOW_C, spark.COOL_TIMEOUT_S,
                      fan_control=spark.fan_control_enabled(cluster))
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(step["bundles"])) as pool:
        verdicts = list(pool.map(one, step["bundles"]))
    local = ROOT / step["out"]
    local.mkdir(parents=True, exist_ok=True)
    write_json_atomic(local / "verdicts.json", {"verdicts": verdicts, "agree": verdicts_agree(verdicts)})
    return verdicts


def verdicts_agree(verdicts: list[dict]) -> bool:
    """The same bundle on different nodes must give the same row groups and bit-equality sets."""
    by_bundle = {}
    for verdict in verdicts:
        key = (tuple((g["op"], g["groups"]) for g in verdict.get("groups", [])),
               tuple((b["bits"], tuple(b.get("differs_at", []))) for b in verdict.get("bits", [])),
               tuple(verdict.get("failed", [])))
        by_bundle.setdefault(verdict["bundle"], set()).add(key)
    return all(len(keys) == 1 for keys in by_bundle.values())


# Returned by execute when a sync step moved this checkout to another commit: the queue
# puts the job back and restarts on that commit, which runs the job from its start.
RESTART_ON_NEW_COMMIT = 75


def checkout_commit() -> str:
    return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], check=True,
                          capture_output=True, text=True).stdout.strip()


def loaded_commit() -> str:
    """The commit this code was loaded from; empty where git is missing or unavailable, as in the image, which runs no queue."""
    try:
        return checkout_commit()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return ""


COMMIT_AT_START = loaded_commit()


def execute(spec: dict, dry: bool, keep_open: bool, close_on_failure: bool = True) -> int:
    """Run a spec's steps in the window (opening one unless held). The window closes when
    the run ends (unless ``keep_open``), when the window itself must end (hold lost, time
    cap, a cluster request), and when a step fails unless ``close_on_failure`` is false
    (the queue: a failed job is recorded and the next one runs)."""
    steps = plan(spec)
    if dry:
        print(f"run {spec['run']}: {len(steps)} steps; production {PRODUCTION_CONFIG}")
        for index, step in enumerate(steps, 1):
            print(f"{index:3d}. {describe_step(step)}")
        for problem in plan_problems(steps):
            print(f"  problem: {problem}")
        return 0
    hold = read_hold()
    if not hold_is_ours(hold):
        window_open(spec.get("minutes", DEFAULT_MINUTES), f"run {spec['run']}")
        hold = read_hold()
    window_id = hold.get("window") if hold_is_ours(hold) else None
    checked = set()
    failed = None
    window_ending = None  # a reason the window itself must close, not just this run
    current = {"note": "starting"}
    stop_beating = threading.Event()

    def heartbeat() -> None:
        # The heartbeat proves the runner is alive, not that a step is quick: the watchdog
        # catches a dead runner; a hung step is for whoever watches the run (or a cap).
        while not stop_beating.wait(60):
            try:
                if window_id is None:
                    beat(current["note"])
                else:
                    beat(current["note"], expected_window=window_id)
            except SystemExit:
                return

    beater = threading.Thread(target=heartbeat, daemon=True)
    beater.start()
    validated = False
    restart = False
    booted = None  # the arm serving now: its container is the one sampled and whose logs are kept
    failed_checks = []
    failed_points = []  # agentx points that failed; the job goes on to the next point's boot
    for step in steps:
        hold = read_hold()
        if not hold_is_ours(hold):
            failed = window_ending = "hold file lost"
            break
        reason = window_should_close(hold)
        if reason:
            failed = window_ending = reason
            break
        current["note"] = describe_step(step)
        if window_id is None:
            beat(current["note"])
        else:
            beat(current["note"], expected_window=window_id)
        if step["kind"] != "sync" and not validated:
            # After any sync, before the first boot: every file and Sonar argument
            # the run needs, so a mistake costs seconds rather than a boot.
            validated = True
            problems = plan_problems(steps)
            if problems:
                failed = "invalid spec: " + "; ".join(problems)
                break
        try:
            if step["kind"] == "boot":
                if step["config"] not in checked:
                    config = spark.read_cluster(step["config"])
                    manifest = ROOT / "results" / "private" / "lab" / f"overlays-{spec['run']}.txt"
                    manifest.parent.mkdir(parents=True, exist_ok=True)
                    with manifest.open("a") as handle:
                        handle.write(f"# {step['config']}\n" + "".join(l + "\n" for l in overlay_manifest(config)))
                    checked.add(step["config"])
                if step.get("memory_out"):
                    if not stop_cluster():
                        failed = "stop before the memory snapshot failed"
                        break
                    snapshot = memory_before_boot(step.get("compact", False))
                    (ROOT / step["memory_out"]).parent.mkdir(parents=True, exist_ok=True)
                    write_json_atomic(ROOT / step["memory_out"], snapshot)
                booted = step["config"]
                samplers = (start_memory_samplers(ROOT / step["startup_memory_out"].removesuffix(".json"))
                            if step.get("startup_memory_out") else None)
                try:
                    started = boot(step["config"], keep_kv_cache=step.get("keep_kv_cache", False))
                finally:
                    if samplers is not None:
                        startup = stop_memory_samplers(samplers)
                        (ROOT / step["startup_memory_out"]).parent.mkdir(parents=True, exist_ok=True)
                        write_json_atomic(ROOT / step["startup_memory_out"], startup)
                        for name, summary in startup.items():
                            log(f"{name}: lowest MemAvailable {summary.get('min_available_gib')} GiB during the boot, "
                                f"page cache up to {summary.get('max_cached_gib')} GiB"
                                + (f" (from the old engine's stop at +{summary['old_engine_stopped_at_seconds']} s)"
                                   if summary.get("before_old_engine_stopped") else ""))
                if not started:
                    failed = f"boot of {step['config']} failed"
                    # A boot that dies keeps its evidence: the next boot replaces the containers.
                    save_engine_logs(f"results/private/lab/{spec['run']}/boot-{step['label']}", config=booted)
                    break
            elif step["kind"] == "cli":
                # A bench refuses a cluster that differs from its arm; that ends the job.
                with Telemetry(step.get("telemetry_out")
                               or (step["argv"][step["argv"].index("--output") + 1] if "--output" in step["argv"]
                                   else f"results/private/lab/{spec['run']}-{step['label']}-bench"), booted):
                    code = spark_cli(*step["argv"])
                log(f"bench {step['label']} exit {code}")
                if code == 1 and step.get("suite"):
                    # A suite step failed or the run was halted: keep its other results and
                    # measure the remaining arms.
                    save_engine_logs(f"results/private/suites/{spec['run']}/{step['label']}", config=booted)
                    if step.get("fail_on_suite_error"):
                        failed = f"required suite {step['suite']} for {step['label']} exited {code}"
                        break
                elif code:
                    failed = f"bench {step['label']} exited {code}"
                    break
            elif step["kind"] == "script":
                with Telemetry(step["out"], booted) if step.get("telemetry", True) else contextlib.nullcontext():
                    code = run_script(step)
                log(f"{Path(step['argv'][0]).name} {step.get('label', '')} exit {code}")
                if code:
                    save_engine_logs(step["out"], config=booted)
                    if "evidence" in step:
                        failed = f"required evidence failed for {step['out']} (exit {code})"
                        break
            elif step["kind"] == "agentx_prepare":
                if agentx_prepared(step):
                    log(f"{step['dataset']} seed {step['seed']} already rebuilt on this host")
                else:
                    if running_anywhere() and not stop_cluster():
                        failed = "stop before the AgentX rebuild failed"
                        break
                    code = run_logged(agentx_prepare_command(step), step["out"])
                    log(f"agentx prepare exit {code}")
                    if code or not agentx_prepared(step):
                        failed = f"the AgentX rebuild failed (exit {code}); see {step['out']}"
                        break
            elif step["kind"] == "clean":
                code = run_logged(clean_command(step), f"{step['out']}.log")
                summary = json.loads((ROOT / step["out"]).read_text()) if (ROOT / step["out"]).exists() else {}
                problems = clean_problems(summary) if code == 0 and summary else [f"workload exited {code}"]
                if problems:
                    failed = f"{step['label']}: the server was not idle before the point ({'; '.join(problems)})"
                    break
                log(f"{step['label']}: no request in {step['seconds']} s before the point")
            elif step["kind"] == "agentx":
                with Telemetry(f"{step['out']}/point", booted):
                    code = run_logged(agentx_command(step), f"{step['out']}/lab.log")
                log(f"agentx {step['label']} exit {code}")
                if code:
                    failed_points.append(step["label"])
                    save_engine_logs(f"{step['out']}/point", config=booted)
            elif step["kind"] == "sync":
                if not sync_checkouts():
                    failed = "sync failed"
                    break
                if keep_open and checkout_commit() != COMMIT_AT_START:
                    # The rest of the job must not run on the code this process loaded.
                    restart = True
                    break
            elif step["kind"] == "train":
                why = train.run_step(
                    step, log=log, marker=TRAINING_MARKER, request=lambda: window_should_close(read_hold() or {}),
                    hold_lost=lambda: (read_hold() or {}).get("window") != window_id)
                if why:
                    failed = why
                    break
            elif step["kind"] == "gpu_clocks":
                if not set_gpu_clocks(step["lock"]):
                    failed = "GPU clock change failed"
                    break
            elif step["kind"] == "profile":
                # The threads' cores and L3 clusters beside the kernel traces.
                with Telemetry(f"{step['out']}/{step['workload']}", step["config"]):
                    profile_workload(step)
            elif step["kind"] == "costs":
                profile_costs(step)
            elif step["kind"] == "curves":
                save_curves(step)
            elif step["kind"] == "table":
                if (ROOT / step["argv"][0]).exists():
                    code = run_script(step)
                    if code and step["argv"][0] == "scripts/sonar_table.py":
                        # Keep all companion tables even if the first one fails.
                        failed_checks.append(step["out"])
                    table = (ROOT / step["out"]).read_text()
                elif step["argv"][0] == "scripts/sonar_table.py":
                    raise FileNotFoundError(step["argv"][0])
                else:  # an experiment without tables_arms.py: each workload's summary line per arm
                    table = summary_lines(step.get("summaries", []))
                    (ROOT / step["out"]).parent.mkdir(parents=True, exist_ok=True)
                    (ROOT / step["out"]).write_text(table)
                curves = curves_table(step.get("curves", []))
                if curves:
                    table += "\n" + curves + "\n"
                    (ROOT / step["out"]).write_text(table)
                print(table, flush=True)
            elif step["kind"] == "fresh_inventory":
                fresh_inventory(step.get("config"))
            elif step["kind"] == "stop":
                if (step.get("remove") or running_anywhere()) and not stop_cluster(remove=step.get("remove", False)):
                    failed = "stop failed"
                    break
            elif step["kind"] == "analyze":
                summary = analyze(step)
                passed = summary["passed"]
                log(f"analysed {step['out']}: {'PASSED' if passed else 'DIFFERENCES'}")
                if not passed:
                    failed = f"analysis of {step['out']} found differences"
                    break
            elif step["kind"] == "image":
                problem = run_image(step)
                if problem:
                    failed = problem
                    break
            elif step["kind"] == "fabric":
                for verdict in run_fabric(step):
                    log(f"fabric {step['label']}@{verdict['node']}: exit {verdict['exit']}")
            elif step["kind"] == "kernel":
                verdicts = run_kernel_bundles(step)
                for verdict in verdicts:
                    log(f"kernel {verdict['bundle']}@{verdict['node']}: "
                        f"{'pass' if verdict.get('passed') else 'FAIL'} ({verdict.get('seconds', '?')} s)")
                agree = verdicts_agree(verdicts)
                log(f"kernel verdicts {'agree' if agree else 'DISAGREE'} across nodes")
                # Two nodes can agree on the same failed test. Preserve every
                # result in the round and propagate failure to the queue.
                if (not agree or not verdicts or len(verdicts) != len(step["bundles"])
                        or any(v.get("passed") is not True for v in verdicts)):
                    failed_checks.append(f"{step['out']}/verdicts.json")
        except (Exception, SystemExit) as error:  # a step that raises fails the run; the window still closes
            log("".join(traceback.format_exception(error)).rstrip())
            failed = f"{describe_step(step)} raised {type(error).__name__}: {error}"
            break
    stop_beating.set()
    beater.join()
    if failed_checks and not failed:
        failed = f"qualification failed in {', '.join(failed_checks)}"
    if failed_points and not failed:
        failed = f"agentx points failed: {', '.join(failed_points)}"
    if restart:
        log("sync moved the checkout to another commit: the job restarts on it")
        return RESTART_ON_NEW_COMMIT
    if failed:
        log(f"run stopped: {failed}")
    if window_ending or not keep_open or (failed and close_on_failure):
        window_close(failed or "run complete")
    log("done")
    return 1 if failed else 0


# ---------------------------------------------------------------- queue

QUEUE = ROOT / "results" / "private" / "lab" / "queue"


def queue_add(spec_path: str) -> Path:
    spec = json.loads(Path(spec_path).read_text())
    # Reject a malformed spec now, not when its turn comes after a boot. A spec that syncs
    # first may name files this checkout does not have yet: warn, and the run checks again
    # after its sync, before the first boot.
    problems = plan_problems(plan(spec))
    if problems and not any(job["kind"] == "sync" for job in spec["jobs"]):
        raise SystemExit("not queued:\n  " + "\n  ".join(problems))
    for problem in problems:
        print(f"warning (checked again after the run's sync): {problem}", file=sys.stderr)
    QUEUE.mkdir(parents=True, exist_ok=True)
    target = QUEUE / f"{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}-{Path(spec_path).name}"
    target.write_text(json.dumps(spec, indent=2) + "\n")
    log(f"QUEUE added {target.name}")
    return target


def queued() -> list[Path]:
    return sorted(QUEUE.glob("*.json")) if QUEUE.is_dir() else []


def queue_run(idle_minutes: int, minutes: int) -> int:
    """Run queued specs back to back in one window. An empty queue keeps the window held
    for the next spec unless ``idle_minutes`` > 0 closes it after that long."""
    window_open(minutes, "queue")
    if not hold_is_ours(read_hold()):
        return 1
    me = Path(__file__).resolve()
    for state in ("running", "done", "failed"):
        (QUEUE / state).mkdir(parents=True, exist_ok=True)
    idle_since = None
    while True:
        hold = read_hold()
        if not hold_is_ours(hold):
            log("QUEUE closed (hold lost)")
            return 1
        reason = window_should_close(hold)
        if reason:
            window_close(reason)
            log(f"QUEUE closed ({reason})")
            return 0
        pending = queued()
        if not pending:
            if idle_since is None:
                idle_since = time.time()
                log(f"QUEUE idle (closing in {idle_minutes} min unless a spec arrives)" if idle_minutes
                    else "QUEUE idle (held for the next spec)")
            if idle_minutes and time.time() - idle_since > 60 * idle_minutes:
                window_close("queue empty")
                log("QUEUE closed (empty)")
                return 0
            beat("queue idle")
            time.sleep(10)
            continue
        idle_since = None
        job = pending[0]
        running = QUEUE / "running" / job.name
        os.replace(job, running)
        log(f"QUEUE job {job.name} started")
        code = execute(json.loads(running.read_text()), dry=False, keep_open=True,
                       close_on_failure=False)
        if code == RESTART_ON_NEW_COMMIT:
            os.replace(running, job)
            log(f"QUEUE job {job.name} requeued; restarting on the new commit (window stays open)")
            os.execv(sys.executable, [sys.executable, str(me), "queue", "run",
                                      "--idle-minutes", str(idle_minutes), "--minutes", str(minutes),
                                      "--production-config", PRODUCTION_CONFIG])
        os.replace(running, QUEUE / ("done" if code == 0 else "failed") / job.name)
        log(f"QUEUE job {job.name} {'done' if code == 0 else 'failed'}")
        if code and not hold_is_ours(read_hold()):
            log("QUEUE closed (the window was closed by the run)")
            return code
        if code:
            # A failed job (a boot that never came up, a step that raised) costs only
            # itself: the next spec stops and boots what it needs.
            log("QUEUE continuing after the failed job")
        if checkout_commit() != COMMIT_AT_START:
            # A sync job moved the checkout: continue the same window on the new commit.
            log("QUEUE restarting on the new commit (window stays open)")
            os.execv(sys.executable, [sys.executable, str(me), "queue", "run",
                                      "--idle-minutes", str(idle_minutes), "--minutes", str(minutes),
                                      "--production-config", PRODUCTION_CONFIG])


def queue_status() -> None:
    hold = read_hold()
    print("window:", (hold or {}).get("holder", "none"), (hold or {}).get("current", ""))
    for state in ("", "running", "done", "failed"):
        directory = QUEUE / state if state else QUEUE
        names = sorted(p.name for p in directory.glob("*.json")) if directory.is_dir() else []
        print(f"{state or 'pending'}: {', '.join(names) if names else '-'}")


# ---------------------------------------------------------------- kernel lab (node-local)

def compile_cache(candidate: dict) -> Path:
    """Per-node compile caches shared by every bundle; the GPU lock keeps jobs one at a time."""
    return Path(os.path.expanduser(candidate.get("cache", "~/.cache/spark-lab/compile")))


def bundle_mounts(bundle: Path, candidate: dict) -> list[tuple[Path, str]]:
    """Mount sources: ~-paths and absolute paths as given; otherwise the bundle's own file, else a
    synced input under ~/spark-lab/inputs, else the path in this node's checkout. A source that
    exists nowhere is reported by kernel-local; nothing falls back silently to an empty mount."""
    mounts = []
    for source, destination in candidate.get("mounts", []):
        resolved = Path(os.path.expanduser(source))
        if not resolved.is_absolute():
            for base in (bundle, LAB_HOME / "inputs", ROOT):
                if (base / source).exists():
                    resolved = base / source
                    break
            else:
                resolved = ROOT / source
        mounts.append((resolved, destination))
    return mounts


def image_source_root(image: str) -> str:
    """The candidate root of ``image``'s source trees: the parent of the vLLM tree its
    ``PYTHONPATH`` names, one of ``SOURCE_ROOTS``."""
    process = subprocess.run(["docker", "image", "inspect", image, "--format", "{{json .Config.Env}}"],
                             text=True, capture_output=True)
    if process.returncode:
        raise SystemExit(f"cannot inspect {image}: {process.stderr.strip()}")
    for entry in json.loads(process.stdout or "null") or []:
        name, _, value = entry.partition("=")
        if name == "PYTHONPATH":
            for path in value.split(":"):
                root = path.removesuffix("/vllm")
                if path.endswith("/vllm") and root in SOURCE_ROOTS:
                    return root
    raise SystemExit(f"{image} names none of {', '.join(SOURCE_ROOTS)} on its PYTHONPATH")


def bundle_command(bundle: Path, candidate: dict, out: Path) -> list[str]:
    """docker run for one kernel-lab bundle: overlay/vllm/... mounted at the image's candidate
    tree (``source_root``, else the image's own). A relative ``workdir`` is under that root."""
    image = candidate["image"]
    root = candidate.get("source_root") or image_source_root(image)
    command = ["docker", "run", "--rm", "--gpus", "all", "--ipc=host", "--ulimit=core=0"]
    for key, value in sorted(candidate.get("env", {}).items()):
        command += ["-e", f"{key}={value}"]
    if candidate.get("io_uring"):
        # Tests of io_uring readers (disk Engram rows) get the serving container's
        # allowance: Docker's default seccomp profile refuses io_uring.
        command += ["--security-opt=seccomp=unconfined", "--ulimit=memlock=-1:-1"]
    overlay = bundle / "overlay"
    if overlay.is_dir():
        for path in sorted(p for p in overlay.rglob("*") if p.is_file()):
            relative = path.relative_to(overlay)
            package = relative.parts[0]
            if package != "vllm":
                continue
            command += ["-v", f"{path}:{root}/{package}/{package}/{Path(*relative.parts[1:])}:ro"]
    for source, destination in bundle_mounts(bundle, candidate):
        command += ["-v", f"{source}:{destination}:ro"]
    command += ["-v", f"{compile_cache(candidate)}:/c"]
    command += ["-w", str(Path(root) / candidate.get("workdir", "vllm")), "--entrypoint", "python3", image,
                *candidate["argv"]]
    return command


def suite_verdict(lines: list[str]) -> dict:
    """A test-suite bundle ("verdict": "exit", e.g. pytest): it passes when tests passed and none
    failed; kernel_local also requires exit status 0. Failed test ids are what nodes must agree on."""
    failed = sorted({line.split(" - ", 1)[0].split(" ", 1)[1].strip()
                     for line in lines if line.startswith(("FAILED ", "ERROR ")) and " " in line})
    summary = next((line.strip("= \n") for line in reversed(lines)
                    if re.search(r"\b\d+ (passed|failed|errors?|skipped)\b", line)), "")
    verdict = {
        "passed": not failed and re.search(r"\b[1-9]\d* passed\b", summary) is not None
                  and re.search(r"\b\d+ (failed|errors?)\b", summary) is None,
        "summary": summary,
        "failed": failed,
        "batch_variant": [],
        "bits_unequal": [],
        "errors": failed[:20],
        "groups": [],
        "bits": [],
        "timings": [],
    }
    for line in lines:
        if line.startswith("RELEASE_TEST_NEW_SKIPS "):
            try:
                verdict["new_skips"] = json.loads(line.removeprefix("RELEASE_TEST_NEW_SKIPS "))
            except json.JSONDecodeError:
                continue
    return verdict


def status_verdict() -> dict:
    """A script bundle ("verdict": "status", e.g. a benchmark with its own gate): its exit status
    is the verdict, which kernel_local applies."""
    return {"passed": True, "summary": "", "failed": [], "batch_variant": [], "bits_unequal": [],
            "errors": [], "groups": [], "bits": [], "timings": []}


def verdict_from_lines(lines: list[str], candidate: dict) -> dict:
    """Pass when every invariant configuration has one row group and every expected-equal pair matches."""
    if candidate.get("verdict") == "exit":
        return suite_verdict(lines)
    if candidate.get("verdict") == "status":
        return status_verdict()
    exempt = tuple(candidate.get("variant_configs", ["production", "ref2"]))
    groups, bits, timings, errors = [], [], [], []
    for line in lines:
        if "Traceback" in line or line.startswith(("RuntimeError", "ValueError", "AssertionError")):
            errors.append(line.strip())
        if not line.startswith("{"):
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "groups" in record:
            groups.append(record)
        elif "bits" in record:
            bits.append(record)
        elif "timing_us" in record:
            timings.append(record)
        elif "error" in record:
            errors.append(f"{record.get('config')}: {record['error']}")
    variant = []
    for record in groups:
        name = record["op"].split()[1] if len(record["op"].split()) > 1 else record["op"]
        if record["groups"] != 1 and not name.startswith(exempt):
            variant.append(record["op"])
    unequal = [record["bits"] for record in bits if record.get("differs_at")]
    return {
        "passed": not (variant or unequal or errors) and bool(groups or bits),
        "batch_variant": variant,
        "bits_unequal": unequal,
        "errors": errors[:20],
        "groups": groups,
        "bits": bits,
        "timings": timings,
    }


def kernel_local(bundle_dir: str, out_dir: str | None, dry: bool) -> int:
    bundle = Path(bundle_dir).resolve()
    candidate = json.loads((bundle / "candidate.json").read_text())
    out = Path(out_dir).resolve() if out_dir else bundle / "out"
    command = bundle_command(bundle, candidate, out)
    if dry:
        print(shlex.join(command))
        return 0
    if container_running():
        raise SystemExit("a serving container is running on this node; the kernel lab needs the GPU to itself")
    missing = [str(source) for source, _ in bundle_mounts(bundle, candidate) if not source.exists()]
    if missing:
        raise SystemExit("missing bundle inputs: " + ", ".join(missing))
    out.mkdir(parents=True, exist_ok=True)
    compile_cache(candidate).mkdir(parents=True, exist_ok=True)
    with open("/tmp/spark-lab-gpu.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        started = time.time()
        process = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        elapsed = time.time() - started
    (out / "output.txt").write_text(process.stdout)
    verdict = verdict_from_lines(process.stdout.splitlines(), candidate)
    image_id = subprocess.run(["docker", "image", "inspect", candidate["image"], "--format", "{{.Id}}"],
                              text=True, capture_output=True).stdout.strip()
    verdict.update({
        "node": socket.gethostname(), "image": image_id, "exit": process.returncode,
        "seconds": round(elapsed, 1),
        "inputs_sha256": bundle_hashes(bundle, exclude=out),
    })
    if process.returncode:
        verdict["passed"] = False
    write_json_atomic(out / "verdict.json", verdict)
    log(f"kernel {bundle.name}: {'pass' if verdict['passed'] else 'FAIL'} in {elapsed:.0f} s")
    return 0 if verdict["passed"] else 1


# ---------------------------------------------------------------- CLI

def report(run: str) -> str:
    """A run's table, then each measured step's node telemetry: SM clock p10/p50/p90 (min),
    power, peak temperature, any clock-event reasons, and the lock in force."""
    lines = []
    table = ROOT / "results" / "private" / "lab" / f"{run}-table.txt"
    if table.exists():
        lines.append(table.read_text().rstrip())
    telemetry = sorted((ROOT / "results" / "private" / "determinism" / run).glob("*.telemetry.json"))
    if telemetry:
        lines.append(f"\ntelemetry ({run})")
    for path in telemetry:
        data = json.loads(path.read_text())
        lock = data.get("gpu_clocks_lock")
        lines.append(f"{path.name.removesuffix('.telemetry.json')}: {data['seconds']:.0f} s, "
                     f"clocks {'locked to ' + '-'.join(map(str, lock['lock_mhz'])) + ' MHz' if lock else 'unlocked'}")
        for name, node in data["nodes"].items():
            sm, power, temp = (node.get(k, {}) for k in ("clocks.sm", "power.draw", "temperature.gpu"))
            events = {reason: count for reason, count in node.get("event_reasons", {}).items()
                      if reason.strip().lower() not in ("0x0000000000000000", "0x0", "not active")}
            show = lambda value: "?" if value is None else f"{value:g}"
            lines.append(f"  {name}: SM {show(sm.get('p10'))}/{show(sm.get('p50'))}/{show(sm.get('p90'))} MHz "
                         f"(min {show(sm.get('min'))}), {show(power.get('p50'))} W, {show(temp.get('max'))} °C max"
                         + (f", clock events {events}" if events else "") + ("" if node.get("samples") else " (no samples)"))
    return "\n".join(lines) if lines else f"nothing recorded for run {run}"


def main(argv: list[str] | None = None) -> int:
    global PRODUCTION_CONFIG
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    production = argparse.ArgumentParser(add_help=False)
    production.add_argument(
        "--production-config", metavar="PATH",
        help="repository-relative cluster config the window restores and whose node map it uses "
             f"(default: the open window's record, else {spark.DEFAULT_CLUSTER_CONFIG})")
    commands = parser.add_subparsers(dest="command", required=True)
    window = commands.add_parser("window", parents=[production])
    window.add_argument("action", choices=("open", "status", "close"))
    window.add_argument("--minutes", type=int, default=DEFAULT_MINUTES)
    window.add_argument("--note", default="")
    window.add_argument("--dry-run", action="store_true")
    run = commands.add_parser("run", parents=[production])
    run.add_argument("spec")
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--keep-open", action="store_true", help="leave the window open after the run")
    queue = commands.add_parser("queue", parents=[production])
    queue.add_argument("action", choices=("add", "run", "status"))
    queue.add_argument("spec", nargs="?")
    queue.add_argument("--idle-minutes", type=int, default=0)  # 0: hold while idle
    queue.add_argument("--minutes", type=int, default=0)  # 0: no time cap
    kernel = commands.add_parser("kernel-local")
    kernel.add_argument("bundle")
    kernel.add_argument("--out")
    kernel.add_argument("--dry-run", action="store_true")
    shown = commands.add_parser("report", help="a run's table and node telemetry")
    shown.add_argument("run")
    dog = commands.add_parser("watchdog", parents=[production])
    dog.add_argument("--max-age", type=int, default=HEARTBEAT_MAX_AGE)
    dog.add_argument("--once", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "report":
        print(report(args.run))
        return 0
    if args.command != "kernel-local":
        PRODUCTION_CONFIG = resolve_production(args.production_config, read_hold())

    if args.command == "window":
        if args.action == "open":
            window_open(args.minutes, args.note, dry=args.dry_run)
        elif args.action == "close":
            return 0 if window_close("closed by hand", dry=args.dry_run) else 1
        else:
            hold = read_hold()
            print(json.dumps(hold, indent=2) if hold else "no hold")
            if hold and "heartbeat" in hold:
                print(f"heartbeat age {heartbeat_age(hold):.0f} s")
        return 0
    if args.command == "run":
        spec = json.loads(Path(args.spec).read_text())
        return execute(spec, args.dry_run, args.keep_open)
    if args.command == "queue":
        if args.action == "add":
            if not args.spec:
                raise SystemExit("queue add needs a spec")
            queue_add(args.spec)
            return 0
        if args.action == "status":
            queue_status()
            return 0
        return queue_run(args.idle_minutes, args.minutes)
    if args.command == "kernel-local":
        return kernel_local(args.bundle, args.out, args.dry_run)
    watchdog(args.max_age, args.once)
    return 0


if __name__ == "__main__":
    sys.exit(main())
