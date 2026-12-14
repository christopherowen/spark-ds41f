"""Shareable context for failed commands. Imported only on failure."""
from __future__ import annotations

import argparse
import contextlib
import json
import re
import subprocess
import sys
import time

from . import config, doctor


def profile_fields(args: argparse.Namespace) -> dict:
    # Resolve the same local recipe as the command. Do not query the nodes,
    # retry preflight, or copy a path, an environment or a command line.
    cluster, _, _ = config.configuration(args)
    fields = {}
    shape = doctor._cluster_shape(cluster)
    if shape and re.fullmatch(r"(?:pp\d+-)?tp\d+(?:-(?:switched|ring|direct|triangle|socket|4k))*", shape):
        fields["shape"] = shape
    container = cluster["container"]
    image = container["image"]
    if re.fullmatch(r"spark-ds41f:(?:\d{4}|candidate-\d+(?:-r\d+)?)", image):
        fields["image"] = image
    labels = container.get("expected_labels", {})
    for source in ("spark_ds41", "vllm"):
        tree = labels.get(f"local.spark-ds41f.{source}.tree", "")
        if re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}", tree):
            fields[source + "_tree"] = tree[:12]
    for key, flag in (
        ("nodes", "--nnodes"), ("tp", "--tensor-parallel-size"),
        ("pp", "--pipeline-parallel-size"), ("context", "--max-model-len"),
        ("kv_bytes", "--kv-cache-memory-bytes"), ("sequences", "--max-num-seqs"),
        ("batch_tokens", "--max-num-batched-tokens"),
    ):
        value = config.topology.argument(cluster, flag)
        if re.fullmatch(r"[0-9]{1,18}", str(value)):
            fields[key] = int(value)
    return fields


def rank_report(rank: int, state, logs) -> None:
    """Only copy validated fields and fixed signatures, never log lines."""
    fields = {"rank": rank, "inspect_exit": state.returncode, "logs_exit": logs.returncode}
    for key, pattern in (
        ("state", "created|running|paused|restarting|removing|exited|dead"),
        ("exit", r"\d{1,4}"), ("oom", "true|false"), ("finished", r"[0-9T:Z.+-]{20,35}"),
        ("image_id", "sha256:[0-9a-f]{64}"),
    ):
        match = re.search(rf"(?:^| ){key}=({pattern})(?= |$)", state.stdout.strip())
        if match:
            fields[key] = match[1]
    signatures = (
        "CUDA out of memory", "OutOfMemoryError", "illegal memory access", "NCCL error",
        "TileLang process compilation failed", "AssertionError", "ValidationError",
        "numerical corruption", "AsyncLLM output_handler failed", "No space left on device",
        "Address already in use", "Permission denied", "FileNotFoundError",
        "Failed to set the allowed dynamic shared memory size",
    )
    fields["signals"] = [s for s in signatures if s in logs.stdout or s in logs.stderr]
    for stream in (logs.stdout, logs.stderr):
        size = re.search(
            r"Failed to set the allowed dynamic shared memory size to ([0-9]{1,7})(?=\s|$)",
            stream,
        )
        if size:
            fields["dynamic_shared_bytes"] = int(size[1])
            if "in __tvm_ffi_sparse_mla\n" in stream:
                fields["kernel"] = "sparse_mla"
            break
    print("spark report " + json.dumps(fields, sort_keys=True), file=sys.stderr)


def report(args: argparse.Namespace, code: int, error: BaseException | None = None) -> None:
    # Both names are argparse subparser choices, never free-form arguments.
    command = args.command
    subcommand = getattr(args, command + "_command", None)
    fields = {
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "operation": f"{command} {subcommand}" if subcommand else command,
        "exit": code,
    }
    if hasattr(args, "apply"):
        fields["mode"] = "apply" if args.apply else "plan"
    if getattr(args, "live", False):
        fields["live"] = True
    if hasattr(args, "_failure_stage"):
        fields["stage"] = args._failure_stage
    rank = getattr(args, "_failure_rank", None)
    if isinstance(rank, int):
        fields["rank"] = rank
    if hasattr(args, "_failure_signal"):
        fields["signal"] = args._failure_signal
    if error is not None:
        fields["exception"] = type(error).__name__
        if isinstance(error, OSError) and error.errno is not None:
            fields["errno"] = error.errno
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"], cwd=config.ROOT,
            stderr=subprocess.DEVNULL, timeout=2, text=True,
        ).strip()
        if re.fullmatch(r"[a-f0-9]{12,40}", commit):
            fields["commit"] = commit
    if command in {"doctor", "status", "cluster", "build", "bench", "cache", "render", "upstream"}:
        try:
            fields["profile"] = profile_fields(args)
        except (Exception, SystemExit):
            fields["profile"] = "unresolved"
    print("spark report " + json.dumps(fields, sort_keys=True), file=sys.stderr)
