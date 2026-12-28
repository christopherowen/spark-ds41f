"""``bin/spark train``: train a LoRA adapter on the serving cluster, then serve it.

The trainer is a separate project (config/trainer.json pins it, patches/dsv41-train adapts it) and
runs inside the serving image. Training needs the memory serving uses, so a run is split into
sessions: each one holds the cluster through the lab runner (scripts/lab.py), stops serving, trains
until its time is up, and restores serving. The next session continues from the last checkpoint.

A run lives in results/private/train/<name>/ on the head: its examples as tokens, its settings
(run.json), the trainer's output (out/) and the adapters it has served. Every node keeps its own
part of each checkpoint under the same path. docs/training.md is the guide.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable

import spark_ds41f as spark  # its functions are looked up when called: the package loads this module
from . import sonar

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
import recipe  # noqa: E402  (scripts/recipe.py: the pure overlay and shape resolution)

LOCK = ROOT / "config" / "trainer.json"
CHECKOUTS = ".work/trainer"
RUNS = "results/private/train"
RUN_SCHEMA = "spark-train/1"
CONTAINER = "spark-train"
MASTER_PORT = 29591  # apart from serving's and the lab's fabric scripts' rendezvous
TRAINER_MOUNT = "/opt/dsv41-train"
VLLM_TREE = "/opt/spark-ds41f/candidate/vllm"
NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,40}")
STEP_FOLDER = re.compile(r"step-[0-9]{6}")
SHA = re.compile(r"[0-9a-f]{40}")
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
GATES = ("image", "fabric", "loss", "gradients", "memory")
GATE_SECONDS = 5400
LOOK_SECONDS = 30
LOST_LOOKS = 6  # consecutive failed looks at a node before the session gives up
STOP_PATIENCE = 2700  # seconds a stop waits for the next checkpoint when no step has been timed
# The serving environment a trainer container keeps: SparkNet RoCE fabric/topology/proxy, Gloo
# rendezvous, kernel caches, allocator and offline settings. Serving-only vLLM caps and retired
# NCCL settings stay out.
KEPT_ENVIRONMENT = ("SPARKNET_", "CUDA_", "GLOO_", "HF_", "MALLOC_", "OMP_", "TILELANG_", "TRITON_",
                    "TRANSFORMERS_", "XDG_", "DO_NOT_TRACK", "MAX_JOBS")
SERVING_ONLY_ENVIRONMENT = (
    "SPARKNET_ROCE_DIRECT_MESH_MB",
    "SPARKNET_ROCE_ALLREDUCE_",
    "SPARKNET_ROCE_ALLGATHER_",
    "SPARKNET_ROCE_MAX_COLLECTIVE_BYTES",
    "SPARKNET_ROCE_PREFILL_POLL_BUSY",
    "SPARKNET_ROCE_HOST_WAKE",
    "SPARKNET_ROCE_IDLE_SPIN_MS",
)
MEMORY_OPTIONS = {"available-gib", "moe-chunk-tokens", "ce-chunk-tokens"}  # taken by train and gate3
DEFAULTS = {"lora_rank": 32, "batch_size": 4, "epochs": 2, "learning_rate": 1e-4, "eval_every": 20,
            "seed": 0}


# ---------------------------------------------------------------- the pinned trainer

def pin(lock: Path = LOCK) -> dict:
    try:
        source = json.loads(lock.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise SystemExit(f"config/trainer.json: {error}") from error
    problems = pin_problems(source)
    if problems:
        raise SystemExit("config/trainer.json: " + "; ".join(problems))
    return source


def pin_problems(source: dict) -> list[str]:
    """What doctor reports about the pin (no network)."""
    problems = sonar.lock_problems(source)
    if not SHA.fullmatch(str(source.get("patched_tree", ""))):
        problems.append("patched_tree must be a full Git tree SHA")
    problems.extend(f"missing patch {path.relative_to(ROOT)}" for path in patches(source) if not path.is_file())
    shapes = source.get("shapes")
    if not isinstance(shapes, dict) or not shapes:
        return [*problems, "shapes must name the shapes the trainer runs on"]
    for name, entry in shapes.items():
        limit = entry.get("max_example_tokens")
        if limit is not None and (type(limit) is not int or limit < 2):
            problems.append(f"shapes.{name}.max_example_tokens must be a token count or null")
        if limit is not None and not entry.get("evidence"):
            problems.append(f"shapes.{name} names no evidence for its max_example_tokens")
        if unknown := set(entry.get("memory_options", {})) - MEMORY_OPTIONS:
            problems.append(f"shapes.{name}.memory_options: unknown {', '.join(sorted(unknown))}")
    return problems


def patches(source: dict) -> list[Path]:
    series = ROOT / str(source.get("patch_series", ""))
    if not series.is_file():
        return [series]
    names = (line.split("#")[0].strip() for line in series.read_text(encoding="utf-8").splitlines())
    return [series.parent / name for name in names if name]


def checkout_folder(source: dict) -> str:
    return f"{CHECKOUTS}/{source['revision'][:12]}-{source['patched_tree'][:12]}"


def _checkout_is_whole(path: Path, source: dict) -> bool:
    """The pinned commit with the series applied, and nothing edited since."""
    try:
        return (sonar._git("rev-parse", "HEAD", cwd=path) == source["revision"]
                and sonar._git("write-tree", cwd=path) == source["patched_tree"]
                and not sonar._git("diff", "--name-only", cwd=path))
    except (OSError, subprocess.CalledProcessError):
        return False


def checkout(source: dict | None = None) -> Path:
    """This host's checkout of the pinned trainer with our patches, fetched on first use."""
    source = source or pin()
    path = ROOT / checkout_folder(source)
    if path.is_dir() and _checkout_is_whole(path, source):
        return path
    if path.exists():
        raise SystemExit(f"{path} is not the pinned trainer with its patches; remove it to fetch it again")
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".new-", dir=path.parent))
    try:
        sonar._git("init", "-q", cwd=staging)
        sonar._git("fetch", "-q", "--depth", "1", source["upstream"], source["revision"], cwd=staging)
        sonar._git("checkout", "-q", "--detach", "FETCH_HEAD", cwd=staging)
        for patch in patches(source):
            sonar._git("apply", "--index", "--whitespace=nowarn", str(patch), cwd=staging)
        if not _checkout_is_whole(staging, source):
            raise SystemExit("the pinned trainer with its patches is not patched_tree (config/trainer.json)")
        staging.rename(path)
    except (OSError, subprocess.CalledProcessError) as error:
        detail = str(getattr(error, "stderr", None) or error).strip()
        raise SystemExit(f"cannot check out the trainer from {source['upstream']}: {detail}") from error
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return path


def cluster_shape(cluster: dict) -> str | None:
    """The profile's shape name, whether resolved from the recipe or inferred from an arm overlay."""
    shape = cluster.get("shape")
    if isinstance(shape, str) and shape:
        return shape
    inferred = getattr(spark, "_cluster_shape", None)
    return inferred(cluster) if callable(inferred) else None


def shape_settings(source: dict, shape: str | None) -> dict:
    """The trainer's settings on this shape. An arm or a trained adapter's profile carries no
    shape: a run is trained against the recipe it extends."""
    if shape is None:
        raise SystemExit(f"name the recipe, {spark.DEFAULT_CLUSTER_CONFIG}, not a profile that extends it")
    if shape not in source["shapes"]:
        raise SystemExit(f"the trainer does not run on {shape}; it runs on {', '.join(source['shapes'])}")
    return source["shapes"][shape]


def memory_options(source: dict, shape: str | None) -> list[str]:
    """The trainer options this shape needs to fit, for training and for the gate that measures it."""
    options = shape_settings(source, shape).get("memory_options", {})
    return [word for name, value in options.items() for word in (f"--{name}", str(value))]


def example_limit(source: dict, shape: str | None, given: int | None, unqualified: bool) -> int:
    """The longest example a run on this shape may have."""
    measured = shape_settings(source, shape)["max_example_tokens"]
    if measured is None:
        if not unqualified:
            raise SystemExit(f"training is not qualified on {shape}: pass its gates first (bin/spark train gate, "
                             "docs/training.md), or pass --unqualified-shape with --max-example-tokens")
        if given is None:
            raise SystemExit("--unqualified-shape needs --max-example-tokens: no gate has measured what fits")
        return given
    if given is not None and given > measured:
        raise SystemExit(f"{shape} is qualified for examples up to {measured:,} tokens, not {given:,}")
    return given or measured


# ---------------------------------------------------------------- runs

def run_folder(name: str) -> Path:
    if not NAME.fullmatch(name):
        raise SystemExit(f"run name {name!r}: use up to 41 lower-case letters, digits and hyphens")
    return ROOT / RUNS / name


def read_run(name: str) -> dict:
    path = run_folder(name) / "run.json"
    try:
        run = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise SystemExit(f"no run {name!r} here: bin/spark train check creates it") from None
    if run.get("schema") != RUN_SCHEMA:
        raise SystemExit(f"{path}: not a {RUN_SCHEMA} run")
    return run


def run_problems(run: dict, cluster: dict, source: dict) -> list[str]:
    """Why a session of this run cannot continue it: what it was checked with has changed."""
    problems = []
    if run["shape"] != cluster_shape(cluster):
        problems.append(f"it was checked for {run['shape']}, not {cluster_shape(cluster)}")
    if run["base_model"] != base_model(cluster):
        problems.append("it was checked against another model revision")
    if run["trainer"] != {"revision": source["revision"], "tree": source["patched_tree"]}:
        problems.append("it was checked with another trainer revision or patch series")
    folder = run_folder(run["name"])
    for name, digest in run["files"].items():
        if not (folder / name).is_file() or file_sha256(folder / name) != digest:
            problems.append(f"{name} is missing or changed")
    return problems


def total_steps(run: dict) -> int:
    return run["settings"]["epochs"] * math.ceil(run["examples"]["train"] / run["settings"]["batch_size"])


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_metrics(name: str) -> dict[int, dict]:
    """The trainer's record of each step. A session that resumes from an earlier checkpoint
    writes its steps again; the last record of a step is the one that counts."""
    records: dict[int, dict] = {}
    try:
        lines = (run_folder(name) / "out" / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    except OSError:
        return records
    for line in lines:
        try:
            record = json.loads(line)
            records.setdefault(int(record["step"]), {}).update(record)
        except (ValueError, KeyError, TypeError):
            continue  # a line cut short by a stop
    return dict(sorted(records.items()))


def held_out_losses(metrics: dict[int, dict]) -> dict[int, float]:
    return {step: record["test/nll"] for step, record in metrics.items() if record.get("test/nll") is not None}


def measured_rate(shape: str) -> tuple[float, str] | None:
    """Training tokens a second of the newest run on this shape, and that run's name."""
    found = []
    for path in (ROOT / RUNS).glob("*/run.json"):
        run = json.loads(path.read_text(encoding="utf-8"))
        rates = [r["tokens"] / r["train_step_s"] for r in read_metrics(path.parent.name).values()
                 if r.get("tokens") and r.get("train_step_s")]
        if run.get("shape") == shape and rates:
            found.append((run["created"], statistics.median(rates), run["name"]))
    return max(found)[1:] if found else None


# ---------------------------------------------------------------- where a run executes

def _on_head_node(nodes: dict, head: dict) -> bool:
    """Whether this host is ``head``, even when ``config/nodes.json`` names an SSH Host alias."""
    if head["name"].lower() in spark.local_host_aliases():
        return True
    boot_id = spark.local_boot_id()
    if not boot_id:
        return False
    done = spark.run_ssh(nodes, head, "cat", "/proc/sys/kernel/random/boot_id")
    return done.returncode == 0 and done.stdout.strip() == boot_id


def require_head(cluster: dict, nodes: dict) -> None:
    head = spark.head_node(nodes)
    if not _on_head_node(nodes, head):
        raise SystemExit(f"run this on {head['name']}: it uses that node's Docker, checkpoint and run folder")
    if ROOT != Path(spark.repository_path(cluster)).resolve():
        raise SystemExit(f"run this from the deployment's checkout, {spark.repository_path(cluster)}")


def base_model(cluster: dict) -> dict:
    """The served checkpoint: the profile's name for it, and its snapshot's folder name."""
    return {"name": cluster.get("model"), "snapshot": Path(cluster["serve_args"][0]).name}


def model_binds(cluster: dict) -> list[str]:
    return [f"{spark.host_path(cluster, source)}:{target}:ro"
            for source, target, _mode in cluster["container"]["mounts"] if target in recipe.MODEL_MOUNTS]


def offline_command(cluster: dict, script: str, binds: list[str], arguments: list[str],
                    pythonpath: str = VLLM_TREE) -> list[str]:
    """One of our scripts in the serving image on this host, without GPU or network, small enough
    to run beside serving."""
    command = ["docker", "run", "--rm", "--pull=never", "--network=none", "--memory=8g", "--memory-swap=8g",
               "--cpus=2", f"--user={os.getuid()}:{os.getgid()}", "--env", "HOME=/tmp",
               "--env", "HF_HUB_OFFLINE=1", "--env", f"PYTHONPATH={pythonpath}", "--entrypoint=python3"]
    for bind in (f"{ROOT / script}:/{Path(script).name}:ro", *binds):
        command.extend(["--volume", bind])
    return [*command, cluster["container"]["image"], f"/{Path(script).name}", *arguments]


def trainer_environment(cluster: dict, nodes: dict, node: dict, entry: dict) -> dict[str, str]:
    kept = {key: value for key, value in spark.expected_environment(cluster, node).items()
            if key.startswith(KEPT_ENVIRONMENT) and not key.startswith(SERVING_ONLY_ENVIRONMENT)}
    return {
        **kept,
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True,garbage_collection_threshold:0.6",
        "PYTHONPATH": f"{TRAINER_MOUNT}:{VLLM_TREE}",
        "DSV41_MODEL_NAME": str(cluster.get("model")),
        "RANK": str(node["rank"]), "LOCAL_RANK": "0", "WORLD_SIZE": str(len(nodes["nodes"])),
        "MASTER_ADDR": cluster["distributed"]["master_addr"], "MASTER_PORT": str(MASTER_PORT),
        **entry["environment"],
    }


def trainer_command(cluster: dict, nodes: dict, node: dict, source: dict, arguments: list[str]) -> list[str]:
    """One rank's container: serving's limits and devices, the trainer and the run folder mounted,
    and its own kernel cache, so training adds nothing to serving's."""
    repo = spark.repository_path(cluster)
    command = ["docker", "run", "-d", "--name", CONTAINER, "--restart=no", *cluster["container"]["docker_run_args"]]
    shape = cluster_shape(cluster)
    for key, value in sorted(trainer_environment(cluster, nodes, node, source["shapes"][shape]).items()):
        command.extend(["--env", f"{key}={value}"])
    for bind in (*model_binds(cluster), f"{repo}/{checkout_folder(source)}:{TRAINER_MOUNT}:ro",
                 f"{repo}/{CHECKOUTS}/cache:/cache:rw", f"{repo}/{RUNS}:/runs:rw"):
        command.extend(["--volume", bind])
    return [*command, "--entrypoint=python3", cluster["container"]["image"], "-m", "dsv41_train.cli", *arguments]


def train_arguments(run: dict, source: dict, model: str, resume: str | None) -> list[str]:
    """The output head stays untrained: the server's adapter loader refuses one."""
    settings, folder = run["settings"], f"/runs/{run['name']}"
    arguments = ["train", "--model-dir", model, "--output-dir", f"{folder}/out",
                 "--train-tokens-jsonl", f"{folder}/train.jsonl"]
    if run["examples"]["held_out"]:
        arguments += ["--val-tokens-jsonl", f"{folder}/held-out.jsonl"]
    arguments += ["--no-train-unembed", "--max-seq-len", str(run["max_example_tokens"]),
                  "--lora-rank", str(settings["lora_rank"]), "--lora-alpha", str(2 * settings["lora_rank"]),
                  "--batch-size", str(settings["batch_size"]), "--epochs", str(settings["epochs"]),
                  "--lr", str(settings["learning_rate"]), "--seed", str(settings["seed"]),
                  "--eval-every", str(settings["eval_every"]), "--save-every", "1",
                  *memory_options(source, run["shape"])]
    return arguments + (["--resume-from", f"{folder}/out/checkpoints/{resume}"] if resume else [])


def gate_arguments(step: dict, cluster: dict, nodes: dict, source: dict) -> list[str]:
    """The trainer's own check behind each gate."""
    model = cluster["serve_args"][0]
    if step["gate"] == "fabric":
        return ["gate0", "--model-dir", model, "--skip-load"]
    if step["gate"] == "loss":
        expected = ["--expected-nll", str(step["expected_loss"])] if step.get("expected_loss") is not None else []
        return ["gate1", "--model-dir", model, "--tokens-jsonl", f"/runs/{step['name']}/held-out.jsonl", *expected]
    if step["gate"] == "gradients":
        # It keeps every layer's activations once. The published check holds 128 tokens a node.
        return ["gate2", "--model-dir", model, "--seq-len", str(128 * len(nodes["nodes"]))]
    return ["gate3", "--model-dir", model, "--seq-len", str(step["tokens"]),
            *memory_options(source, cluster_shape(cluster))]


# ---------------------------------------------------------------- checkpoints and session control

def complete_checkpoints(listings: list[list[dict]]) -> list[dict]:
    """The checkpoints every node holds its part of, oldest first. A stop can leave the newest
    one on some nodes only; that one is not usable."""
    if not listings:
        return []
    keys = [{(c["name"], c["step"], c["generation"]) for c in listing} for listing in listings]
    return sorted((c for c in listings[0] if all((c["name"], c["step"], c["generation"]) in k for k in keys)),
                  key=lambda c: (c["step"], c["name"] == "final"))


def spent_checkpoints(checkpoints: list[dict], losses: dict[int, float]) -> list[str]:
    """What a run no longer needs: all but the newest two and the best on the held-out examples."""
    keep = {c["name"] for c in checkpoints[-2:]}
    scored = [c for c in checkpoints if c["step"] in losses]
    if scored:
        keep.add(min(scored, key=lambda c: losses[c["step"]])["name"])
    return [c["name"] for c in checkpoints if c["name"] not in keep and STEP_FOLDER.fullmatch(c["name"])]


def session_verdict(*, now: float, deadline: float, exits: dict[str, int | None], unsaved_since: float,
                    step_seconds: float | None, request: str | None,
                    waiting_since: float | None) -> tuple[str, str] | None:
    """One look at a session: ("finished" | "failed" | "stop", why), or None to train on.

    A stop loses whatever was computed since the last checkpoint, so it comes right after one:
    when the next step would not end in time, or when someone has asked for the cluster. A step
    that never ends cannot hold a stop for ever.
    """
    bad = {node: code for node, code in exits.items() if code}
    if bad:
        return "failed", "the trainer exited on " + ", ".join(f"{n} ({c})" for n, c in sorted(bad.items()))
    if exits and all(code == 0 for code in exits.values()):
        return "finished", "the trainer finished"
    step = step_seconds or 0.0
    just_saved = now - unsaved_since <= max(3 * LOOK_SECONDS, 0.1 * step)
    out_of_time = now + (step if just_saved else 0.0) > deadline
    why = request or ("its time is up" if out_of_time else None)
    if why is None:
        return None
    if just_saved:
        return "stop", why
    if waiting_since is not None and now - waiting_since > (2 * step or STOP_PATIENCE):
        return "stop", f"{why}; no checkpoint came, so the work since the last one is lost"
    return None


# Runs on a node: the trainer container's state and the checkpoints this node has its part of.
LOOK = r"""
import json, os, subprocess, sys
container, root, rank = sys.argv[1:]
state = subprocess.run(["docker", "inspect", "--format", "{{.State.Running}} {{.State.ExitCode}}", container],
                       capture_output=True, text=True).stdout.split()
found = []
for name in sorted(os.listdir(root)) if os.path.isdir(root) else []:
    try:
        with open(os.path.join(root, name, "step.json")) as handle:
            meta = json.load(handle)
        if os.path.isfile(os.path.join(root, name, f"trainer_state_rank{rank}.pt")):
            found.append({"name": name, "step": int(meta["step"]), "generation": meta.get("generation")})
    except (OSError, ValueError, KeyError):
        continue
print(json.dumps({"exit": None if state[:1] == ["true"] else int(state[1]) if len(state) == 2 else -1,
                  "checkpoints": found}))
"""


def on_every_node(nodes: dict, action: Callable[[dict], object]) -> dict[str, object]:
    with concurrent.futures.ThreadPoolExecutor(len(nodes["nodes"])) as pool:
        return dict(zip([n["name"] for n in nodes["nodes"]], pool.map(action, nodes["nodes"])))


def look(cluster: dict, nodes: dict, name: str) -> dict[str, dict | None]:
    """Every node's LOOK; None for a node that did not answer."""
    root = f"{spark.repository_path(cluster)}/{RUNS}/{name}/out/checkpoints"

    def one(node: dict) -> dict | None:
        try:
            done = spark.run_ssh(nodes, node, "python3", "-c", LOOK, CONTAINER, root, str(node["rank"]), timeout=60)
            return json.loads(done.stdout) if done.returncode == 0 else None
        except (subprocess.TimeoutExpired, ValueError):
            return None
    return on_every_node(nodes, one)


def _on_nodes_or_fail(nodes: dict, what: str, action: Callable[[dict], subprocess.CompletedProcess[str]]) -> None:
    results = on_every_node(nodes, action)
    failed = {name: (r.stderr or r.stdout).strip().splitlines()[-1:] for name, r in results.items() if r.returncode}
    if failed:
        raise RuntimeError(f"{what} failed on " + "; ".join(f"{n}: {' '.join(t)}" for n, t in failed.items()))


def _guarded(cluster: dict) -> dict:
    """The profile as the memory guard sees it, watching the trainer's container."""
    return {**cluster, "container": {**cluster["container"], "name": CONTAINER}}


def start_containers(cluster: dict, nodes: dict, source: dict, name: str, arguments: list[str]) -> None:
    repo = spark.repository_path(cluster)
    folders = [f"{repo}/{RUNS}/{name}/out", f"{repo}/{CHECKOUTS}/cache"]
    commands = {node["name"]: trainer_command(cluster, nodes, node, source, arguments) for node in nodes["nodes"]}
    _on_nodes_or_fail(nodes, "the trainer's checkout",
                      lambda node: spark.run_ssh(nodes, node, "python3", f"{repo}/bin/spark", "train", "checkout"))
    _on_nodes_or_fail(nodes, "creating the run folder",
                      lambda node: spark.run_ssh(nodes, node, "mkdir", "-p", *folders))
    _on_nodes_or_fail(nodes, "starting the trainer",
                      lambda node: spark.run_ssh(nodes, node, *commands[node["name"]]))
    spark.start_memguards(_guarded(cluster), nodes, "steady")


def stop_containers(cluster: dict, nodes: dict) -> list[str]:
    """Remove the trainer's container and its memory guard from every node; what went wrong."""
    def one(node: dict) -> str | None:
        spark.stop_memguard(_guarded(cluster), nodes, node)
        done = spark.run_ssh(nodes, node, "docker", "rm", "--force", CONTAINER)
        if done.returncode and "no such container" not in done.stderr.lower():
            return f"{node['name']}: cannot remove {CONTAINER}: {done.stderr.strip()}"
        return None
    return [problem for problem in on_every_node(nodes, one).values() if problem]


def remove_leftovers(marker: Path) -> list[str]:
    """Remove the containers of a job whose runner died; what went wrong. The marker stays until
    they are gone."""
    left = json.loads(marker.read_text(encoding="utf-8"))
    cluster, nodes, _ = spark.configuration(argparse.Namespace(cluster_config=left["config"]))
    problems = stop_containers(cluster, nodes)
    if not problems:
        marker.unlink(missing_ok=True)
    return problems


def save_logs(cluster: dict, nodes: dict, folder: Path) -> dict[str, str]:
    folder.mkdir(parents=True, exist_ok=True)

    def one(node: dict) -> str:
        done = spark.run_ssh(nodes, node, "docker", "logs", CONTAINER)
        (folder / f"{node['name']}.log").write_text(done.stdout + done.stderr, encoding="utf-8")
        return done.stdout
    return on_every_node(nodes, one)


def remove_checkpoints(cluster: dict, nodes: dict, name: str, folders: list[str]) -> None:
    """The trainer writes as the container's root, so a container removes them."""
    if not folders or not all(STEP_FOLDER.fullmatch(folder) for folder in folders):
        return
    root = f"{spark.repository_path(cluster)}/{RUNS}/{name}/out/checkpoints"
    command = ["docker", "run", "--rm", "--pull=never", "--network=none", "--entrypoint=rm",
               "--volume", f"{root}:/checkpoints:rw", cluster["container"]["image"], "-rf",
               *(f"/checkpoints/{folder}" for folder in folders)]
    on_every_node(nodes, lambda node: spark.run_ssh(nodes, node, *command))


# ---------------------------------------------------------------- lab steps

def step_problems(step: dict) -> list[str]:
    """What would fail only after serving has stopped."""
    try:
        cluster, _, _ = spark.configuration(argparse.Namespace(cluster_config=step["config"]))
        source = pin()
        shape_settings(source, cluster_shape(cluster))
        if step.get("gate") and not step.get("name"):
            return []
        return [f"run {step['name']}: {p}" for p in run_problems(read_run(step["name"]), cluster, source)]
    except SystemExit as error:
        return [str(error)]


def run_step(step: dict, *, log: Callable[[str], None], marker: Path,
             request: Callable[[], str | None], hold_lost: Callable[[], bool]) -> str | None:
    """A lab step, with serving stopped: a gate or a training session. None on success, else what
    failed. The containers are gone when it returns; ``marker`` exists while they may not be, so
    whoever restores serving after a crash removes them first."""
    cluster, nodes, _ = spark.configuration(argparse.Namespace(cluster_config=step["config"]))
    source = pin()
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps({"config": step["config"], "name": step.get("name"), "gate": step.get("gate")}) + "\n")
    try:
        if step.get("gate"):
            return _run_gate(step, cluster, nodes, source, log=log, hold_lost=hold_lost)
        return _run_session(step, cluster, nodes, source, log=log, request=request, hold_lost=hold_lost)
    finally:
        problems = stop_containers(cluster, nodes)
        if problems:
            log("; ".join(problems))
        else:
            marker.unlink(missing_ok=True)


def _run_gate(step: dict, cluster: dict, nodes: dict, source: dict, *, log: Callable[[str], None],
              hold_lost: Callable[[], bool]) -> str | None:
    name, began = step.get("name") or "gates", time.time()
    start_containers(cluster, nodes, source, name, gate_arguments(step, cluster, nodes, source))
    why = None
    while why is None:
        time.sleep(LOOK_SECONDS)
        seen = look(cluster, nodes, name)
        exits = [state["exit"] if state else None for state in seen.values()]
        if all(code is not None for code in exits) or any(exits):
            break
        if hold_lost():
            why = "the hold was lost"
        elif time.time() - began > GATE_SECONDS:
            why = f"no result in {GATE_SECONDS // 60} minutes"
    output = save_logs(cluster, nodes, ROOT / step["out"])
    if why:
        return f"gate {step['gate']}: {why}"
    bad = [name for name, state in seen.items() if not state or state["exit"] != 0]
    log(f"gate {step['gate']}: {'FAILED on ' + ', '.join(bad) if bad else 'passed'}; logs in {step['out']}")
    head = output[spark.head_node(nodes)["name"]].strip().splitlines()
    if head:
        log(head[-1])
    return f"gate {step['gate']} failed on {', '.join(bad)}" if bad else None


def _run_session(step: dict, cluster: dict, nodes: dict, source: dict, *, log: Callable[[str], None],
                 request: Callable[[], str | None], hold_lost: Callable[[], bool]) -> str | None:
    run = read_run(step["name"])
    name, steps = run["name"], total_steps(run)
    began = time.time()
    deadline = began + 3600 * step["hours"]
    first = look(cluster, nodes, name)
    if None in first.values():
        return "cannot read the checkpoints on " + ", ".join(n for n, s in first.items() if s is None)
    held = complete_checkpoints([s["checkpoints"] for s in first.values()])
    if held and held[-1]["step"] >= steps:
        log(f"train {name}: all {steps} steps are done")
        return None
    resume = held[-1] if held else None
    from_step = at_step = resume["step"] if resume else 0
    log(f"train {name}: from step {from_step} of {steps}, for up to {step['hours']:g} h")
    start_containers(cluster, nodes, source, name,
                     train_arguments(run, source, cluster["serve_args"][0], resume["name"] if resume else None))

    saved_at, step_seconds, waiting_since, lost = time.time(), None, None, 0
    verdict = None
    while verdict is None:
        time.sleep(LOOK_SECONDS)
        now = time.time()
        if hold_lost():
            verdict = "failed", "the hold was lost"
            break
        seen = look(cluster, nodes, name)
        lost = lost + 1 if None in seen.values() else 0
        if lost >= LOST_LOOKS:
            verdict = "failed", "no answer from " + ", ".join(n for n, s in seen.items() if s is None)
            break
        if not lost:
            held = complete_checkpoints([s["checkpoints"] for s in seen.values()])
            if held and held[-1]["step"] > at_step:
                # The first step also loads the weights, so only later ones time a step.
                step_seconds = (now - saved_at) / (held[-1]["step"] - at_step) if at_step > from_step else None
                saved_at, at_step = now, held[-1]["step"]
                log(f"train {name}: step {at_step} of {steps} saved")
                remove_checkpoints(cluster, nodes, name,
                                   spent_checkpoints(held, held_out_losses(read_metrics(name))))
        asked = request()
        if waiting_since is None and (asked or now > deadline):
            waiting_since = now
        verdict = session_verdict(
            now=now, deadline=deadline, exits={n: s["exit"] if s else None for n, s in seen.items()},
            unsaved_since=saved_at, step_seconds=step_seconds, request=asked, waiting_since=waiting_since)

    outcome, why = verdict
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(began))
    save_logs(cluster, nodes, run_folder(name) / "logs" / stamp)
    record = {"started": stamp, "minutes": round((time.time() - began) / 60, 1), "outcome": outcome, "why": why,
              "from_step": from_step, "to_step": at_step}
    with (run_folder(name) / "sessions.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    log(f"train {name}: {outcome} at step {at_step} of {steps}: {why}")
    return why if outcome == "failed" else None


# ---------------------------------------------------------------- commands

def command_checkout(args: argparse.Namespace) -> int:
    print(checkout())
    return 0


def split_examples(rows: list[dict], held_out: float, limit: int, drop_long: bool) -> tuple[list[dict], list[dict], list[int]]:
    """(training, held-out, left-out line numbers). The held-out rows are picked by their content,
    so the same example lands on the same side when the data is checked again."""
    long = [row["line"] for row in rows if len(row["ids"]) > limit]
    if long and not drop_long:
        shown = ", ".join(str(line) for line in long[:10]) + (", ..." if len(long) > 10 else "")
        raise SystemExit(f"{len(long)} examples are longer than {limit:,} tokens (lines {shown}); shorten them, "
                         "or pass --drop-long to leave them out")
    kept = [row for row in rows if len(row["ids"]) <= limit]
    count = min(max(1, round(held_out * len(kept))), len(kept) - 1) if held_out and len(kept) > 1 else 0
    order = sorted(kept, key=lambda row: hashlib.sha256(json.dumps(row["ids"]).encode()).hexdigest())
    chosen = {row["line"] for row in order[:count]}
    return ([r for r in kept if r["line"] not in chosen], [r for r in kept if r["line"] in chosen], long)


def command_check(args: argparse.Namespace) -> int:
    cluster, nodes, _ = spark.configuration(args)
    source = pin()
    shape = cluster_shape(cluster)
    limit = example_limit(source, shape, args.max_example_tokens, args.unqualified_shape)
    require_head(cluster, nodes)
    folder, data = run_folder(args.name), Path(args.data).resolve()
    if not data.is_file():
        raise SystemExit(f"{args.data} does not exist")
    if (folder / "out").exists():
        raise SystemExit(f"run {args.name!r} has trained already; its examples cannot change: use another name")
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as scratch:
        done = subprocess.run(offline_command(
            cluster, "scripts/train_tokenize.py", [*model_binds(cluster), f"{data}:/data.jsonl:ro", f"{scratch}:/out:rw"],
            ["--model-dir", cluster["serve_args"][0], "--data", "/data.jsonl", "--out", "/out/rows.jsonl"]))
        if done.returncode:
            return done.returncode
        rows = [json.loads(line) for line in (Path(scratch) / "rows.jsonl").read_text(encoding="utf-8").splitlines()]
    train, held_out, long = split_examples(rows, args.held_out, limit, args.drop_long)
    if not train:
        raise SystemExit("no training examples are left")
    files = {"train.jsonl": train, **({"held-out.jsonl": held_out} if held_out else {})}
    (folder / "held-out.jsonl").unlink(missing_ok=True)
    for name, chosen in files.items():
        (folder / name).write_text("".join(json.dumps({"ids": r["ids"], "loss_weights": r["weights"]}) + "\n"
                                           for r in chosen), encoding="utf-8")
    run = {
        "schema": RUN_SCHEMA, "name": args.name, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "shape": shape, "base_model": base_model(cluster), "image": cluster["container"]["image"],
        "trainer": {"revision": source["revision"], "tree": source["patched_tree"]},
        "data": {"file": data.name, "sha256": file_sha256(data)}, "max_example_tokens": limit,
        "examples": {"train": len(train), "held_out": len(held_out), "left_out": len(long)},
        "tokens": {"train": sum(len(r["ids"]) for r in train), "held_out": sum(len(r["ids"]) for r in held_out),
                   "replies": sum(int(sum(r["weights"])) for r in train),
                   "longest": max(len(r["ids"]) for r in (*train, *held_out))},
        "files": {name: file_sha256(folder / name) for name in files},
        "settings": {key: getattr(args, key) for key in DEFAULTS},
    }
    (folder / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    print("\n".join(describe_run(run, measured_rate(run["shape"]))))
    return 0


def describe_run(run: dict, rate: tuple[float, str] | None) -> list[str]:
    examples, tokens = run["examples"], run["tokens"]
    lines = [
        f"run {run['name']} on {run['shape']}",
        f"  examples   {examples['train']} to train on, {examples['held_out']} held out"
        + (f", {examples['left_out']} left out as too long" if examples["left_out"] else ""),
        f"  tokens     {tokens['train']:,}, of which {tokens['replies']:,} are replies the model learns; "
        f"longest example {tokens['longest']:,} (limit {run['max_example_tokens']:,})",
        f"  steps      {total_steps(run)}",
    ]
    if rate:
        # Held-out passes and checkpoints come on top, so this is a floor.
        hours = run["settings"]["epochs"] * tokens["train"] / rate[0] / 3600
        lines.append(f"  time       at least {hours:.1f} h, at the {rate[0]:,.0f} tokens/s run {rate[1]} trained at")
    else:
        lines.append(f"  time       unknown: no run on {run['shape']} has been timed yet")
    return lines


def _lab(args: argparse.Namespace, run: str, job: dict) -> int:
    """Hand a job to the lab runner, which holds the cluster, stops serving and restores it."""
    from . import lab
    spec = {"experiment": "", "run": run, "jobs": [{"kind": "train", **job}]}
    if not args.apply:
        lab.PRODUCTION_CONFIG = lab.resolve_production(args.restore, lab.read_hold())
        lab.execute(spec, dry=True, keep_open=False)
        print("plan only; pass --apply to take the cluster, stop serving, do this and restore serving")
        return 0
    path = ROOT / RUNS / "sessions" / f"{run}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    restore = ["--production-config", args.restore] if args.restore else []
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "lab.py"), "run", str(path), *restore],
                          cwd=ROOT).returncode


def command_run(args: argparse.Namespace) -> int:
    spark.require_named_profile(args)
    if args.hours <= 0:
        raise SystemExit("--hours must be positive")
    cluster, nodes, _ = spark.configuration(args)
    run = read_run(args.name)
    example_limit(pin(), cluster_shape(cluster), run["max_example_tokens"], args.unqualified_shape)
    if args.apply:
        require_head(cluster, nodes)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    return _lab(args, f"train-{args.name}-{stamp}",
                {"config": spark.cluster_config_path(args)[1], "name": args.name, "hours": args.hours})


def command_gate(args: argparse.Namespace) -> int:
    cluster, nodes, _ = spark.configuration(args)
    source = pin()
    shape_settings(source, cluster_shape(cluster))
    if args.gate == "image":
        require_head(cluster, nodes)
        return subprocess.run(offline_command(
            cluster, "scripts/train_image_check.py", [f"{checkout(source)}:{TRAINER_MOUNT}:ro"], [],
            pythonpath=f"{TRAINER_MOUNT}:{VLLM_TREE}")).returncode
    spark.require_named_profile(args)
    job: dict = {"config": spark.cluster_config_path(args)[1], "gate": args.gate}
    if args.gate == "loss":
        if not args.name:
            raise SystemExit("the loss gate reads a run's held-out examples: name the run with --name")
        if not read_run(args.name)["examples"]["held_out"]:
            raise SystemExit(f"run {args.name!r} holds no examples out")
        job.update(name=args.name, expected_loss=args.expected_loss)
    if args.gate == "memory":
        if not args.max_example_tokens:
            raise SystemExit("the memory gate needs --max-example-tokens: the example length to try")
        job["tokens"] = args.max_example_tokens
    if args.apply:
        require_head(cluster, nodes)
    return _lab(args, f"train-gate-{args.gate}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}", job)


def command_status(args: argparse.Namespace) -> int:
    names = [args.name] if args.name else sorted(p.parent.name for p in (ROOT / RUNS).glob("*/run.json"))
    if not names:
        print("no runs here: bin/spark train check creates one")
    for name in names:
        run = read_run(name)
        folder = run_folder(name)
        try:
            progress = json.loads((folder / "out" / "progress.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            progress = {}
        try:
            sessions = [json.loads(line) for line in (folder / "sessions.jsonl").read_text().splitlines()]
        except OSError:
            sessions = []
        print("\n".join(describe_status(run, read_metrics(name), progress, sessions, time.time())))
    return 0


def describe_status(run: dict, metrics: dict[int, dict], progress: dict, sessions: list[dict], now: float) -> list[str]:
    steps = total_steps(run)
    done = max([s for s in metrics if s > 0], default=0)
    lines = [f"run {run['name']} on {run['shape']}: step {done} of {steps}"]
    updated = progress.get("updated_at")
    if updated and progress.get("phase") != "done" and now - updated < STOP_PATIENCE and not (
            sessions and _epoch(sessions[-1]) > updated):
        lines.append(f"  now        {progress.get('phase')}, last update {(now - updated) / 60:.0f} min ago")
    if done and metrics[done].get("train_mean_nll") is not None:
        lines.append(f"  loss       {metrics[done]['train_mean_nll']:.4f} on the last step's examples")
    losses = held_out_losses(metrics)
    if losses:
        best = min(losses, key=losses.get)
        text = f"  held out   {losses[max(losses)]:.4f} at step {max(losses)}, best {losses[best]:.4f} at step {best}"
        lines.append(text + (f", {losses[0]:.4f} before training" if 0 in losses else ""))
    timed = [r["step_s"] for r in metrics.values() if r.get("step_s")]
    if timed and done < steps:
        step = statistics.median(timed[-10:])
        lines.append(f"  time left  about {(steps - done) * step / 3600:.1f} h of training, at {step / 60:.1f} min a step")
    if sessions:
        last = sessions[-1]
        lines.append(f"  sessions   {len(sessions)}; the last {last['outcome']} at step {last['to_step']}: {last['why']}")
    return lines


def _epoch(session: dict) -> float:
    import calendar
    return calendar.timegm(time.strptime(session["started"], "%Y%m%dT%H%M%SZ")) + 60 * session["minutes"]


def choose_adapter(folders: dict[str, int], losses: dict[int, float], wanted: str) -> tuple[str, str]:
    """(checkpoint folder, why): "best" on the held-out examples, "last", or a step number."""
    if not folders:
        raise SystemExit("this run has no saved adapter yet")
    newest = max(folders, key=lambda name: (folders[name], name == "final"))
    if wanted == "last":
        return newest, f"the last one, step {folders[newest]}"
    if wanted != "best":
        found = [name for name, step in folders.items() if str(step) == wanted]
        if not found:
            raise SystemExit(f"no adapter of step {wanted} is kept; there are steps "
                             + ", ".join(str(s) for s in sorted(set(folders.values()))))
        return found[0], f"step {wanted}, as asked"
    scored = [name for name in folders if folders[name] in losses]
    if not scored:
        return newest, f"the last one, step {folders[newest]}: none has a held-out loss"
    best = min(scored, key=lambda name: losses[folders[name]])
    why = f"the best on the held-out examples, step {folders[best]} ({losses[folders[best]]:.4f}"
    if 0 in losses:
        why += f", stock model {losses[0]:.4f}"
        if losses[folders[best]] >= losses[0]:
            why += ": no better than the stock model"
    return best, why + ")"


def adapter_profile(config: str, shape: str, name: str, served: str, digest: str) -> dict:
    """The serving profile with this adapter as its second model. It takes the place of the
    recipe's own adapter: the engine applies one."""
    return {
        "extends": {"config": config, "shape": shape},
        "set": {"lora": {"served_model_name": served, "path": f"{{checkout}}/{RUNS}/{name}/adapters/{digest[:12]}",
                         "sha256": digest, "generation_defaults": None}},
        "notes": f"Serves the adapter of training run {name} beside the stock model (bin/spark train serve).",
    }


def command_serve(args: argparse.Namespace) -> int:
    spark.require_named_profile(args)
    cluster, nodes, _ = spark.configuration(args)
    config = spark.cluster_config_path(args)[1]
    if not recipe.is_recipe(json.loads((ROOT / config).read_text(encoding="utf-8"))):
        raise SystemExit(f"name the recipe the adapter is added to ({spark.DEFAULT_CLUSTER_CONFIG}), not {config}")
    run = read_run(args.name)
    if run["base_model"] != base_model(cluster):
        raise SystemExit(f"run {args.name!r} was trained on another model revision than {config} serves")
    require_head(cluster, nodes)
    checkpoints = run_folder(args.name) / "out" / "checkpoints"
    folders = {}
    for path in checkpoints.glob("*/step.json"):
        if all((path.parent / name).is_file() for name in ADAPTER_FILES):
            folders[path.parent.name] = int(json.loads(path.read_text(encoding="utf-8"))["step"])
    chosen, why = choose_adapter(folders, held_out_losses(read_metrics(args.name)), args.step)
    digest = file_sha256(checkpoints / chosen / ADAPTER_FILES[1])
    served = args.served_name or f"{spark.served_model_names(cluster)[0]}-{args.name}"
    profile_path = f"config/trained-{args.name}.local.json"
    profile = json.dumps(adapter_profile(config, cluster["shape"], args.name, served, digest), indent=2) + "\n"
    target = f"{spark.repository_path(cluster)}/{RUNS}/{args.name}/adapters/{digest[:12]}"
    start = ["--cluster-config", profile_path, "cluster", "start", "--replace", "--apply"]
    print(f"adapter:  {why}")
    print(f"served:   {served}, beside {spark.served_model_names(cluster)[0]}")
    replaced = (cluster.get("lora") or {}).get("served_model_name")
    if replaced:
        print(f"replaces: {replaced} (the engine applies one adapter)")
    print(f"copy:     {target} on {', '.join(n['name'] for n in nodes['nodes'])}")
    print(f"profile:  {profile_path} on every node")
    print(f"start:    bin/spark {shlex.join(start)}")
    if not args.apply:
        print("plan only; pass --apply to copy the adapter and restart serving with it")
        return 0
    from . import lab
    hold = lab.read_hold()
    if hold:
        raise SystemExit(f"the cluster is held by {hold.get('holder')!r}; serve the adapter once it is free")
    copy_adapter(nodes, checkpoints / chosen, target, digest)
    _on_nodes_or_fail(nodes, "writing the profile", lambda node: spark.write_remote_file(
        nodes, node, f"{spark.repository_path(cluster)}/{profile_path}", profile))
    return subprocess.run([sys.executable, str(ROOT / "bin" / "spark"), *start], cwd=ROOT).returncode


def copy_adapter(nodes: dict, source: Path, target: str, digest: str) -> None:
    """The adapter's two files on every node, over the cluster's own links, checked there."""
    script = ("set -e; mkdir -p \"$1.new\"; tar -C \"$1.new\" -xf -; "
              "echo \"$2  $1.new/adapter_model.safetensors\" | sha256sum --check --quiet; "
              "rm -rf \"$1\"; mv \"$1.new\" \"$1\"")

    def one(node: dict) -> subprocess.CompletedProcess[str]:
        remote = shlex.join(["bash", "-c", script, "copy", target, digest])
        send = subprocess.Popen(["tar", "-C", str(source), "-cf", "-", *ADAPTER_FILES], stdout=subprocess.PIPE)
        where = spark.ssh_target(nodes, node) if node["head"] else spark.transfer_target(nodes, node)
        done = subprocess.run(["ssh", *spark.ssh_options(), where, remote], stdin=send.stdout, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        send.stdout.close()
        if send.wait() and done.returncode == 0:
            done.returncode, done.stderr = 1, "cannot read the adapter"
        return done
    _on_nodes_or_fail(nodes, "copying the adapter", one)


def add_parser(commands) -> None:
    train = commands.add_parser("train", help="train a LoRA adapter between serving sessions, and serve it")
    sub = train.add_subparsers(dest="train_command", required=True)

    check = sub.add_parser("check", help="turn chat examples into a run: tokens, limits, steps (serving stays up)")
    check.add_argument("name")
    check.add_argument("data", help="JSONL; each line has messages, and may have tools and chat_template_kwargs")
    check.add_argument("--held-out", type=float, default=0.05, help="share of the examples kept to measure the "
                       "adapter with (default 0.05; 0 for none)")
    check.add_argument("--drop-long", action="store_true", help="leave out examples over the limit")
    check.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    check.add_argument("--batch-size", type=int, default=DEFAULTS["batch_size"], help="examples a step")
    check.add_argument("--learning-rate", type=float, default=DEFAULTS["learning_rate"])
    check.add_argument("--lora-rank", type=int, default=DEFAULTS["lora_rank"])
    check.add_argument("--eval-every", type=int, default=DEFAULTS["eval_every"],
                       help="steps between measurements on the held-out examples")
    check.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    check.set_defaults(func=command_check)

    run = sub.add_parser("run", help="one training session: stop serving, train, restore serving")
    run.add_argument("name")
    run.add_argument("--hours", type=float, required=True, help="how long the session may train")
    run.set_defaults(func=command_run)

    gate = sub.add_parser("gate", help="qualify a shape for training, one check at a time")
    gate.add_argument("gate", choices=GATES)
    gate.add_argument("--name", help="loss: the run whose held-out examples to use")
    gate.add_argument("--expected-loss", type=float, help="loss: the mean loss the trainer must match")
    gate.set_defaults(func=command_gate)

    for command in (check, run):
        command.add_argument("--unqualified-shape", action="store_true",
                             help="train on a shape whose gates have not passed")
    for command in (check, gate):
        command.add_argument("--max-example-tokens", type=int, help="the longest example allowed (gate: to try)")
    for command in (run, gate):
        command.add_argument("--restore", metavar="PATH", help="the profile that is serving now and is restored "
                             "(default config/cluster.json)")

    status = sub.add_parser("status", help="a run's step, losses and time left")
    status.add_argument("name", nargs="?")
    status.set_defaults(func=command_status)

    serve = sub.add_parser("serve", help="copy an adapter to every node and restart serving with it")
    serve.add_argument("name")
    serve.add_argument("--step", default="best", help="best (default), last, or a step number")
    serve.add_argument("--served-name", help="the model name clients use (default: the stock name and the run's)")
    serve.set_defaults(func=command_serve)
    for command in (run, gate, serve):
        command.add_argument("--apply", action="store_true", help="act; without it the command prints its plan")

    fetch = sub.add_parser("checkout", help="check out the pinned trainer on this host and print its path")
    fetch.set_defaults(func=command_checkout)
