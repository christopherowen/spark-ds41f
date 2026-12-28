"""One recipe for every cluster shape.

``config/cluster.json`` holds everything the shapes share (image, kernels,
features, serving flags) once, and a ``shapes`` table with only what a shape
really changes:

- the cabling: the node map, the one-shot transport and the NCCL settings of
  sparknet's profile for that fabric;
- the sizing that follows from memory per rank: context, streams, batched
  tokens, KV cache bytes, prefix-cache retention, the display carve-out;
- the DSpark cost curves measured on that shape;
- ``benchmark_reference``: the release benchmark that qualified the recipe's
  image on that shape. A shape without one may not start in production.

A shape may ``extend`` another (the 4 KiB-page variant of TP3 changes the host
kernel and the sizing only). An experiment arm is an overlay: ``extends`` names
a configuration (the recipe at a shape, or another arm) and ``set``/``unset``
hold only what the arm changes, so arms cannot drift from what they compare to. ``models``
names each checkpoint the recipe serves (a snapshot and its blob store, or a hub cache and the
snapshot within it) and ``model`` the one mounted and served; ``generation_defaults`` is the sampling a request that sets none
gets (vLLM's ``--override-generation-config``). An arm may set either. ``glp``, when present,
serves a GLP-steered variant of the model beside it: its ``served_model_name`` and the
``file`` of a Hugging Face ``repo`` at a pinned ``revision`` (with its ``sha256``), rendered
as the second served name, vLLM's steering variables and a read-only mount of the file
from the node's hub cache. The site names the shape it is cabled as in
``config/site.json``; a site that names none gets the recipe's ``default_shape``,
and ``--shape`` overrides either for planning.

``resolve`` returns the same concrete cluster configuration a per-shape file
used to be, so everything downstream reads one form. Derived values are not
written by hand: the tensor-parallel size is the node count, CUDA-graph
capture sizes run up to the rows of the largest decode step (``decode_rows``), and the
long-prefill threshold leaves those rows beside a whole chunk.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import shlex
import string
from pathlib import Path

SITE_FILE = "config/site.json"
NODES_FILE = "config/nodes.json"
NODE_MAP_EXAMPLES = {
    NODES_FILE: "config/nodes.example.json",
    "config/nodes-chain3.local.json": "config/examples/nodes-chain3.json",
    "config/nodes-direct2.local.json": "config/examples/nodes-direct2.json",
    "config/nodes-ring4.local.json": "config/examples/nodes-ring4.json",
    "config/nodes-switched.local.json": "config/examples/nodes-switched.json",
    "config/nodes-switched2.local.json": "config/examples/nodes-switched2.json",
    "config/nodes-switched3.local.json": "config/examples/nodes-switched3.json",
    "config/nodes-switched5.local.json": "config/examples/nodes-switched5.json",
    "config/nodes-switched6.local.json": "config/examples/nodes-switched6.json",
    "config/nodes-switched7.local.json": "config/examples/nodes-switched7.json",
    "config/nodes-switched8.local.json": "config/examples/nodes-switched8.json",
    "config/nodes-tp1.local.json": "config/examples/nodes-tp1.json",
}
# The recipe values a site may name for itself in SITE_FILE, without a commit.
SITE_SOCKET_ENVIRONMENT_KEYS = ("GLOO_SOCKET_IFNAME", "NCCL_SOCKET_IFNAME", "TP_SOCKET_IFNAME")
PROMPT_REPLAY_ENV = "VLLM_DS41_CED_REPLAY_WINDOW"
MEDIA_DECODE_BYTES_ENV = "VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES"
SITE_RUNTIME_ENVIRONMENT_KEYS = (PROMPT_REPLAY_ENV, MEDIA_DECODE_BYTES_ENV)
SITE_ENVIRONMENT_KEYS = (*SITE_SOCKET_ENVIRONMENT_KEYS, *SITE_RUNTIME_ENVIRONMENT_KEYS)
CED_REPLAY_WINDOW_MIN = 128
SITE_SETTINGS = {
    "distributed": ("master_addr",),
    "host": ("home", "fan_control"),
    "deployment": ("path", "repository", "branch"),
    "ced": ("replay_window",),
    "environment": SITE_ENVIRONMENT_KEYS,
    "server": ("api_key",),
}
# The site settings that are true or false; ced.replay_window is an int >= 128; server.api_key
# may be empty; the others are non-empty strings.
SITE_SWITCHES = {("host", "fan_control")}


def ced_replay_window_problem(value: object) -> str | None:
    """Validate VLLM_DS41_CED_REPLAY_WINDOW (decimal integer string >= 128)."""
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]+", value) or int(value) < CED_REPLAY_WINDOW_MIN:
        return (
            f"environment.{PROMPT_REPLAY_ENV} must be an integer string >= {CED_REPLAY_WINDOW_MIN} "
            f"(got {value!r})"
        )
    return None


def media_decode_bytes_problem(value: object) -> str | None:
    """Validate VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES (positive decimal integer byte string)."""
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]+", value) or int(value) < 1:
        return (
            f"environment.{MEDIA_DECODE_BYTES_ENV} must be a positive integer byte string "
            f"(got {value!r})"
        )
    return None
# Where the selected model is mounted: a snapshot at /models with its blob store at
# /blobs, or a whole Hugging Face hub cache at /hub (a snapshot whose blobs link on into
# a shared store resolves only inside the hub it was laid out in).
MODEL_MOUNTS = ("/models", "/blobs", "/hub")
# GLP steering (``glp``): where the file is mounted, the variables vLLM reads, and the hub
# cache on each node that ``hf download`` fills.
GLP_TARGET = "/glp/vector.gguf"
STEER_PATH, STEER_MODEL = "WEIGHTLESS_STEER_PATH", "WEIGHTLESS_STEER_MODEL"
STEER_ALPHA = "WEIGHTLESS_STEER_ALPHA"
STEER_GEN_DEFAULTS = "WEIGHTLESS_STEER_GENERATION_DEFAULTS"
GLP_GEN_DEFAULT_KEYS = frozenset({"temperature", "top_p", "top_k", "min_p"})
GLP_HUB = "{home}/.cache/huggingface/hub"
GLP_KEYS = ("served_model_name", "repo", "revision", "file", "sha256")
# LoRA adapter serving (``lora`` and its ``ultra`` preset): where the adapter directory is
# mounted, the variables vLLM reads, and the hub cache on each node that ``hf download`` fills.
LORA_TARGET = "/lora"
LORA_DIR = "VLLM_DS41_LORA_DIR"
LORA_MODEL = "VLLM_DS41_LORA_MODEL"
LORA_GEN_DEFAULTS = "VLLM_DS41_LORA_GENERATION_DEFAULTS"
LORA_GEN_DEFAULT_KEYS = GLP_GEN_DEFAULT_KEYS
LORA_HUB = GLP_HUB
LORA_WEIGHTS_FILE = "adapter_model.safetensors"
LORA_ALLOWED_KEYS = frozenset(
    {"served_model_name", "path", "repo", "revision", "sha256", "generation_defaults", "notes"}
)
ULTRA_ALLOWED_KEYS = LORA_ALLOWED_KEYS | {"enabled"}
LORA_REPO_RE = re.compile(r"[\w.-]+/[\w.-]+")
LORA_REVISION_RE = re.compile(r"[0-9a-f]{40}")
LORA_SHA256_RE = re.compile(r"[0-9a-f]{64}")
DEFAULT_ULTRA_SERVED_MODEL_NAME = "deepseek-v4.1-flash-ultra"
DEFAULT_ULTRA_LORA: dict[str, object] = {
    "served_model_name": DEFAULT_ULTRA_SERVED_MODEL_NAME,
    "repo": "JordiHugging/DeepSeek-V4.1-Flash-1214-TinyERC2",
    "revision": "51d564197d509291d07c404eba56d9143664ee7b",
    "sha256": "7ba2fd567fc7762c1901c3928c497668542931a5713c1f4b2b6ed0a77693b1a1",
}
DEFAULT_LITE_SERVED_MODEL_NAME = "deepseek-v4.1-flash-lite"
LITE_REASONING_EFFORTS = frozenset({"none", "low", "medium", "high"})
LITE_GEN_DEFAULT_KEYS = frozenset({"temperature", "top_p", "top_k", "min_p"})
LITE_SPEC_SWITCH_KEYS = frozenset({
    "relax_acceptance",
    "dead_rows_tau",
    "gcouple_scale",
})
LITE_SPECULATIVE_KEYS = frozenset({
    "relax_acceptance",
    "relax_top_k",
    "relax_max_gap",
    "think_relax_max_gap",
    "anti_repeat_window",
    "dead_rows_tau",
    "gcouple_scale",
})
LITE_MOE_KEYS = frozenset({
    "enabled",
    "anchor_top_k",
    "draft_top_k",
    "min_top_k",
    "min_weight_share",
    "preserve_first_layers",
    "preserve_last_layers",
})
LITE_KEYS = frozenset({
    "enabled",
    "served_model_name",
    "reasoning_effort",
    "thinking_token_budget",
    "generation_defaults",
    "speculative",
    "moe",
    *LITE_SPEC_SWITCH_KEYS,
})
LITE_FORBIDDEN_ENV_PREFIXES = (
    "VLLM_DS41_LITE",
    "SPARK_DS41F_LITE",
    "SPARK_DS41F_GCOUPLE",
    "SPARK_DS41F_CERT_",
)
SIZING_KEYS = ("max_model_len", "max_num_seqs", "max_num_batched_tokens", "kv_cache_memory_bytes",
               "prefix_cache_retention_interval")
ADDITIONAL_FEATURE_KEYS = (
    "ced",
    "scheduler",
    "l2_prefetch",
    "sp_prefill",
    "c1_dinkelbach",
    "direct_roce",
    "expert_offload",
    "sink",
    "sparse_kv_pool",
    "lite",
)
TYPED_FEATURE_KEYS = (*ADDITIONAL_FEATURE_KEYS, "kv_offload")
# Keys a shape may set beside its sizing; anything else belongs to every shape.
SHAPE_KEYS = {"extends", "nodes", "nodes_config", "fabric", "sizing",
              "cudagraph_mode", "drafts", "usual_drafts", "speculative", "environment", "host", "engram_on_disk",
              *TYPED_FEATURE_KEYS, "glp", "lora", "ultra", "benchmark_reference", "notes"}
# Top-level keys an arm overlay's ``set`` block may name (fail-closed against silent no-ops).
OVERLAY_SET_KEYS = frozenset({
    "build", "container", "deployment", "distributed", "drafter", "drafters",
    "drafts", "engram_on_disk", "environment", "fabric", "generation_defaults",
    "glp", "host", "lora", "model", "models", "nodes", "nodes_config",
    "promoted_baseline", "serve_args", "sizing",
    "speculative", "ultra", "upstreams_config", "usual_drafts", *TYPED_FEATURE_KEYS,
})
OVERLAY_SIZING_KEYS = frozenset((*SIZING_KEYS, "memory_gib", "engram_on_disk", "renderer_num_workers"))
_SIZING_FLAGS = {
    "max_model_len": "--max-model-len",
    "max_num_seqs": "--max-num-seqs",
    "max_num_batched_tokens": "--max-num-batched-tokens",
    "kv_cache_memory_bytes": "--kv-cache-memory-bytes",
    "prefix_cache_retention_interval": "--prefix-cache-retention-interval",
}
SWITCHED_STRIP_RING_KEYS = (
    "NCCL_SWITCHLESS_BIDIRECTIONAL", "NCCL_MIN_TRAFFIC_PER_CHANNEL",
    "NCCL_THREAD_THRESHOLDS", "NCCL_ALGO", "NCCL_MIN_NCHANNELS",
    "NCCL_P2P_NET_CHUNKSIZE",
    "NCCL_ALGO_PLUGIN", "NCCL_TUNER_PLUGIN", "NCCL_GRAPH_FILE", "NCCL_TOPO_FILE",
    "NCCL_COLLNET_ENABLE", "NCCL_CUMEM_HOST_ENABLE", "NCCL_GIN_ENABLE",
    "NCCL_IB_SUBNET_PREFIX_LEN", "NCCL_MNNVL_ENABLE", "NCCL_PAT_ENABLE",
    "NCCL_RMA_DISABLE", "NCCL_RUNTIME_CONNECT",
    "SPARKNET_ROCE_MAX_COLLECTIVE_BYTES",
)
# One-shot RoCE keys irrelevant to single-node local serving.
LOCAL_STRIP_FABRIC_KEYS = (
    "SPARKNET_ROCE_ALLREDUCE_CAPACITY_BYTES",
    "SPARKNET_ROCE_ALLREDUCE_DISPATCH_MAX_BYTES",
    "SPARKNET_ROCE_PROXY_CPU",
    "SPARKNET_ROCE_TIMEOUT_MS",
    "SPARKNET_ROCE_HOST_WAKE",
    "SPARKNET_ROCE_PREFILL_POLL_BUSY",
    "SPARKNET_ROCE_IDLE_SPIN_MS",
    "SPARKNET_ROCE_PP_PEER_HCAS",
    "SPARKNET_ROCE_PP_HCA",
    "SPARKNET_ROCE_PP_SLOT_BYTES",
    "SPARKNET_ROCE_PP_PACK_BYTES",
    "SPARKNET_ROCE_PP_TIMEOUT_MS",
    "SPARKNET_ROCE_PP_PROXY_CPU",
    "VLLM_SHARE_PYNCCL_COMMS",
    "NCCL_PROXY_CPUSET",
)
# sparknet's direct / oneshot-switched fabric settings (replacing tp4-ring's 4-channel ring values).
SWITCHED_DIRECT_ENV = {
    "NCCL_BUFFSIZE": "1048576",
    "NCCL_CUMEM_ENABLE": "0",
    "NCCL_MAX_NCHANNELS": "8",
    "SPARKNET_ROCE_ALLGATHER_MAX_BYTES": "4194304",
}


def _apply_switched_direct_env(target: dict, explicit_env: dict, unset: list[str] | tuple[str, ...] = ()) -> None:
    env = target.get("environment")
    if not isinstance(env, dict):
        return
    unset_env = {path.split(".", 1)[1] for path in unset if path.startswith("environment.")}
    for key in SWITCHED_STRIP_RING_KEYS:
        if key not in explicit_env:
            env.pop(key, None)
    transport = target.get("fabric", {}).get("transport")
    for key, value in SWITCHED_DIRECT_ENV.items():
        if key.startswith("SPARKNET_") and transport == "nccl-switched":
            continue
        if key not in explicit_env and key not in unset_env:
            env[key] = value


def is_recipe(cluster: dict) -> bool:
    return "shapes" in cluster


def capture_sizes(max_size: int) -> list[int]:
    """The CUDA-graph capture ladder up to ``max_size``: 1-4, 6, 8, every 4th to 32, every
    8th to 192, then every 16th, ending at ``max_size`` itself. vLLM refuses a ladder whose
    largest size is not ``--max-cudagraph-capture-size``, so a stream count whose rows fall
    between two steps (6 streams x 6 rows = 36) adds its own last step (#434)."""
    ladder = [
        1,
        2,
        3,
        4,
        6,
        8,
        *range(12, 33, 4),
        *range(40, min(max_size, 192) + 1, 8),
        *range(208, max_size + 1, 16),
    ]
    return [*(size for size in ladder if size < max_size), max_size]


def _argument(args: list[str], flag: str) -> str | None:
    if flag not in args:
        return None
    at = args.index(flag) + 1
    return args[at] if at < len(args) else None


# The most streams that draft past ``usual_drafts`` in a step.
LONG_DRAFT_STREAMS = 2


def decode_rows(streams: int, drafts: int, usual: object = None) -> int:
    """The rows of the largest decode step: a row for each stream and one for each draft.

    ``usual`` (``usual_drafts``) belongs to an image whose scheduler picks the depth each
    step. Its streams draft that many, and up to ``LONG_DRAFT_STREAMS`` of them ``drafts``
    where the text earns it. The engine sizes itself by the same rule
    (``spark_ds41.scheduler.draft_depth.decode_rows``)."""
    if usual is None:
        return streams * (1 + drafts)
    if not _is_int(usual) or usual < 1:
        raise SystemExit(f"usual_drafts must be a positive integer, got {usual!r}")
    return max(streams * (1 + min(usual, drafts)), min(streams, LONG_DRAFT_STREAMS) * (1 + drafts))


def _parse_roce_byte_size(raw: object) -> int | None:
    if raw is None:
        return None
    text = str(raw).strip().upper()
    if not text:
        return None
    mult = 1
    for suffix, scale in (("GIB", 1024**3), ("GB", 1024**3), ("MIB", 1024**2), ("MB", 1024**2),
                          ("KIB", 1024), ("KB", 1024), ("B", 1)):
        if text.endswith(suffix):
            text = text[: -len(suffix)].strip()
            mult = scale
            break
    if not text.isdigit() or int(text) <= 0:
        return None
    return int(text) * mult


def _roce_capture_problems(
    cluster: dict,
    args: list[str],
    speculative: dict,
    streams: str,
    drafts: int,
    usual: object,
    uniform_rows: int,
    largest: int,
) -> tuple[list[str], list[str]]:
    """Fail preflight when CUDA-graph-captured decode collectives exceed fail-closed
    SparkNet RoCE-only stream-capture limits (where DirectMesh cannot take over), and
    warn when SPARKNET_ROCE_MAX_COLLECTIVE_BYTES forces decode Engram row-slicing below
    a single shard's capacity."""
    env = cluster.get("environment")
    if not isinstance(env, dict):
        return [], []
    if str(env.get("VLLM_DISABLE_PYNCCL", "0")).strip() != "1":
        return [], []
    if str(env.get("NCCL_IB_DISABLE", "0")).strip() == "1":
        return [], []
    mesh_raw = str(env.get("SPARKNET_ROCE_DIRECT_MESH_MB", "0")).strip()
    if not mesh_raw.isdigit() or int(mesh_raw) <= 0:
        return [], []
    tp_raw = _argument(args, "--tensor-parallel-size")
    if not tp_raw or not str(tp_raw).isdigit():
        return [], []
    tp = int(tp_raw)
    if tp <= 1:
        return [], []

    dtype = (_argument(args, "--dtype") or "bfloat16").strip().lower()
    itemsize = 4 if dtype in ("float32", "fp32", "float") else 2
    hidden_row_bytes = 5120 * itemsize

    copy_drafts_raw = speculative.get("copy_drafts_max_drafts") if isinstance(speculative, dict) else None
    copy_drafts = int(copy_drafts_raw) if isinstance(copy_drafts_raw, int) and not isinstance(copy_drafts_raw, bool) else 0
    if copy_drafts > drafts:
        block = min(int(usual), drafts) if (usual is not None and _is_int(usual) and int(usual) < drafts) else drafts
        max_decode_rows = uniform_rows + copy_drafts - block
    else:
        max_decode_rows = uniform_rows

    ar_cap = _parse_roce_byte_size(env.get("SPARKNET_ROCE_ALLREDUCE_CAPACITY_BYTES"))
    one_shot_cap: int | None = None
    if ar_cap is not None and hidden_row_bytes > 0:
        padded_above = -(-(ar_cap // hidden_row_bytes + 1) // tp) * tp
        one_shot_cap = max(0, padded_above - tp)

    widened_rows = (
        max(uniform_rows, one_shot_cap)
        if (one_shot_cap is not None and max_decode_rows > one_shot_cap)
        else max_decode_rows
    )
    captured_rows = max(largest, widened_rows)
    errors: list[str] = []
    warnings: list[str] = []

    max_collective = _parse_roce_byte_size(env.get("SPARKNET_ROCE_MAX_COLLECTIVE_BYTES"))
    max_ag_shard = _parse_roce_byte_size(env.get("SPARKNET_ROCE_ALLGATHER_MAX_BYTES")) or 4194304

    # Above SPARKNET_ROCE_ALLREDUCE_DISPATCH_MAX_BYTES, all_reduce_rank_order decomposes
    # captured all-reduces into one-shot reduce_scatter + all_gather (0045), bounded by
    # SPARKNET_ROCE_ALLREDUCE_CAPACITY_BYTES and SPARKNET_ROCE_MAX_COLLECTIVE_BYTES.
    ar_limits = [
        (key, limit)
        for key, limit in (
            ("SPARKNET_ROCE_ALLREDUCE_CAPACITY_BYTES", ar_cap),
            ("SPARKNET_ROCE_MAX_COLLECTIVE_BYTES", max_collective),
        )
        if limit is not None
    ]
    if ar_limits:
        ar_key, ar_limit = min(ar_limits, key=lambda kv: kv[1])
        ar_bytes = captured_rows * hidden_row_bytes
        if ar_bytes > ar_limit:
            max_ar_rows = ar_limit // hidden_row_bytes
            errors.append(
                f"sizing.max_num_seqs ({streams}) captures up to {captured_rows} decode rows "
                f"({ar_bytes} bytes all-reduce at ({captured_rows}, 5120)), above {ar_key}={ar_limit} "
                f"(at most {max_ar_rows} rows): lower sizing.max_num_seqs or raise {ar_key}"
            )

    if drafts > 0:
        dspark_padded = -(-5120 // (tp * 32)) * (tp * 32)
        dspark_shard_cols = dspark_padded // tp
        dspark_shard_bytes = captured_rows * dspark_shard_cols * itemsize
        dspark_total_bytes = dspark_shard_bytes * tp
        if max_collective is not None and dspark_total_bytes > max_collective:
            max_ds_rows = max_collective // (dspark_padded * itemsize)
            errors.append(
                f"sizing.max_num_seqs ({streams}) captures up to {captured_rows} decode rows "
                f"whose DSpark all-gather ({captured_rows}, {dspark_shard_cols}) across {tp} ranks is "
                f"{dspark_total_bytes} bytes, above SPARKNET_ROCE_MAX_COLLECTIVE_BYTES={max_collective} "
                f"(at most {max_ds_rows} rows): lower sizing.max_num_seqs or raise SPARKNET_ROCE_MAX_COLLECTIVE_BYTES"
            )
        elif dspark_shard_bytes > max_ag_shard:
            max_ds_rows = max_ag_shard // (dspark_shard_cols * itemsize)
            errors.append(
                f"sizing.max_num_seqs ({streams}) captures up to {captured_rows} decode rows "
                f"whose DSpark all-gather shard ({captured_rows}, {dspark_shard_cols}) is "
                f"{dspark_shard_bytes} bytes, above SPARKNET_ROCE_ALLGATHER_MAX_BYTES={max_ag_shard} "
                f"(at most {max_ds_rows} rows): lower sizing.max_num_seqs or raise SPARKNET_ROCE_ALLGATHER_MAX_BYTES"
            )

    engram_raw = _argument(args, "--engram-config")
    projection_tp = False
    if engram_raw:
        try:
            engram_cfg = json.loads(engram_raw)
            projection_tp = bool(isinstance(engram_cfg, dict) and engram_cfg.get("projection_tp"))
        except ValueError:
            projection_tp = False
    if projection_tp and max_collective is not None:
        engram_padded = -(-25600 // (tp * 32)) * (tp * 32)
        block_cols = engram_padded // tp
        engram_row_bytes = engram_padded * itemsize
        engram_total_bytes = captured_rows * engram_row_bytes
        if engram_row_bytes > max_collective:
            errors.append(
                f"Engram all-gather (1, {block_cols}) across {tp} ranks is {engram_row_bytes} bytes, "
                f"above SPARKNET_ROCE_MAX_COLLECTIVE_BYTES={max_collective}: raise SPARKNET_ROCE_MAX_COLLECTIVE_BYTES"
            )
        elif engram_total_bytes > max_collective and max_collective <= max_ag_shard:
            max_engram_rows = max_collective // engram_row_bytes
            slices = -(-captured_rows // max(1, max_engram_rows))
            warnings.append(
                f"sizing.max_num_seqs ({streams}) captures up to {captured_rows} decode rows "
                f"whose Engram all-gather ({captured_rows}, {block_cols}) across {tp} ranks is "
                f"{engram_total_bytes} bytes, above SPARKNET_ROCE_MAX_COLLECTIVE_BYTES={max_collective} "
                f"(at most {max_engram_rows} rows unsliced): Engram slices each decode all-gather into "
                f"{slices} pieces; raise SPARKNET_ROCE_MAX_COLLECTIVE_BYTES or lower sizing.max_num_seqs"
            )

    return errors, warnings


def capture_problems(cluster: dict) -> tuple[list[str], list[str]]:
    """Errors and warnings when a configuration's CUDA-graph capture sizes disagree with its
    sizing. The recipe derives both from ``sizing.max_num_seqs`` x (1 + drafts); a profile
    that writes its own ``serve_args`` can leave the ladder behind when it changes the
    stream count. vLLM refuses to start when the ladder does not end at
    ``--max-cudagraph-capture-size`` (an error); a ladder that ends below the rows a full
    decode step holds boots, but runs those steps without a CUDA graph (a warning). A
    ladder above the rows is not flagged: its larger sizes still serve mixed prefill
    steps as piecewise graphs."""
    args = cluster.get("serve_args", [])
    if "--enforce-eager" in args:
        return [], []
    try:
        compilation = json.loads(_argument(args, "--compilation-config") or "{}")
        speculative = json.loads(_argument(args, "--speculative-config") or "{}")
    except ValueError:
        return ["--compilation-config and --speculative-config must be JSON"], []
    sizes = compilation.get("cudagraph_capture_sizes")
    maximum = _argument(args, "--max-cudagraph-capture-size") or compilation.get("max_cudagraph_capture_size")
    streams = _argument(args, "--max-num-seqs")
    if not sizes or maximum is None or streams is None:
        return [], []
    drafts = int(speculative.get("num_speculative_tokens", 0)) if speculative else 0
    usual = cluster.get("usual_drafts")
    rows = decode_rows(int(streams), drafts, usual)
    per_stream = drafts if usual is None else min(usual, drafts)
    rule = f"sizing.max_num_seqs ({streams}) x (1 + {per_stream} drafts) = {rows} rows"
    largest, maximum = max(sizes), int(maximum)
    if largest != maximum:
        return [f"the CUDA-graph capture sizes end at {largest} and --max-cudagraph-capture-size is "
                f"{maximum}, which vLLM refuses at startup; both follow {rule}: a profile that writes "
                "its own serve_args changes all three together"], []
    roce_errors, roce_warnings = _roce_capture_problems(
        cluster, args, speculative if isinstance(speculative, dict) else {}, streams, drafts, usual, rows, largest
    )
    if largest < rows:
        return roce_errors, [
            f"CUDA graphs are captured up to {largest} rows, below {rule}: "
            "decode steps above it run without a CUDA graph",
            *roce_warnings,
        ]
    return roce_errors, roce_warnings


def shape_entry(recipe: dict, name: str) -> dict:
    """The shape's own entry merged over the one it extends."""
    shapes = recipe["shapes"]
    if name not in shapes:
        raise SystemExit(f"unknown shape {name!r}; the recipe defines {', '.join(sorted(shapes))}")
    entry = shapes[name]
    if "pipeline_parallel_size" in entry:
        raise SystemExit(f"shape {name} runs pipeline stages, which this version no longer has: "
                         "use a tp shape, or the release that defines it")
    unknown = set(entry) - SHAPE_KEYS
    if unknown:
        raise SystemExit(f"shape {name}: {', '.join(sorted(unknown))} belong to every shape, not one")
    if "ultra" in entry and "lora" in entry:
        raise SystemExit(f"shape {name}: cannot set both ultra and lora; ultra is a preset for lora")
    if "extends" not in entry:
        return copy.deepcopy(entry)
    base = shape_entry(recipe, entry["extends"])
    merged = copy.deepcopy(base)
    if "ultra" in entry:
        merged.pop("lora", None)
    elif "lora" in entry:
        merged.pop("ultra", None)
    for key, value in entry.items():
        if key == "extends":
            continue
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
            if (
                key == "scheduler"
                and value.get("prefill_layer_segments") == {"enabled": False}
            ):
                merged["scheduler"]["prefill_layer_segments"] = {"enabled": False}
        else:
            merged[key] = copy.deepcopy(value)
    if (merged.get("fabric", {}).get("topology") == "switched"
            and base.get("fabric", {}).get("topology") != "switched"):
        _apply_switched_direct_env(merged, entry.get("environment", {}))
    if "benchmark_reference" not in entry:
        # A variant is qualified by its own release benchmark, never through its base.
        merged.pop("benchmark_reference", None)
    return merged


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in over.items():
        out[key] = _merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else copy.deepcopy(value)
    return out


def _model_profile(cluster: dict) -> dict:
    name, models = cluster.get("model"), cluster.get("models", {})
    if name not in models:
        raise SystemExit(f"unknown model {name!r}; the recipe defines {', '.join(sorted(models))}")
    return models[name]


def model_mounts(cluster: dict) -> tuple[list[list[str]], str]:
    """The mounts of the selected model (``model``, one of ``models``) and the path vLLM
    serves it from. A profile names a ``snapshot`` and its ``blobs`` (mounted at /models
    and /blobs), or a ``hub`` cache root and the ``snapshot`` path within it (the root
    mounted at /hub, served from /hub/<snapshot>); every mount is read-only."""
    profile = _model_profile(cluster)
    if "hub" in profile:
        return [[profile["hub"], "/hub", "ro"]], f"/hub/{profile['snapshot']}"
    return ([[profile["snapshot"], "/models", "ro"], [profile["blobs"], "/blobs", "ro"]],
            "/models")


def model_snapshot(cluster: dict) -> str:
    """The selected model's snapshot directory on the host (``{home}`` unexpanded)."""
    profile = _model_profile(cluster)
    return f"{profile['hub']}/{profile['snapshot']}" if "hub" in profile else profile["snapshot"]


def model_download(cluster: dict) -> str | None:
    """The ``hf download`` command for the selected model, when its snapshot is a Hugging
    Face cache path (``models--<owner>--<name>/snapshots/<revision>``)."""
    found = re.search(r"models--([^/]+?)--([^/]+)/snapshots/([0-9a-f]{40})/?$", model_snapshot(cluster))
    if found is None:
        return None
    return shlex.join(["hf", "download", f"{found[1]}/{found[2]}", "--revision", found[3]])


def _with_model_mounts(cluster: dict) -> None:
    mounts, path = model_mounts(cluster)
    cluster["container"]["mounts"] = mounts + [
        mount for mount in cluster["container"].get("mounts", []) if mount[1] not in MODEL_MOUNTS]
    if not cluster["serve_args"] or not cluster["serve_args"][0].startswith("/"):
        raise SystemExit("serve_args must start with the model path")
    cluster["serve_args"] = [path, *cluster["serve_args"][1:]]


def glp_file(cluster: dict) -> str | None:
    """The host path (``{home}`` unexpanded) of the ``glp`` block's file: its pinned
    revision in the node's Hugging Face hub cache, where ``hf download`` puts it."""
    glp = cluster.get("glp")
    if not glp:
        return None
    owner, name = glp["repo"].split("/", 1)
    return f"{GLP_HUB}/models--{owner}--{name}/snapshots/{glp['revision']}/{glp['file']}"


def glp_download(cluster: dict) -> str:
    glp = cluster["glp"]
    return shlex.join(["hf", "download", glp["repo"], glp["file"], "--revision", glp["revision"]])


def generation_defaults_problems(gen_defaults: object, prefix: str) -> list[str]:
    if not isinstance(gen_defaults, dict):
        return [f"{prefix} generation_defaults must be an object"]
    problems: list[str] = []
    unknown = sorted(set(gen_defaults) - GLP_GEN_DEFAULT_KEYS)
    if unknown:
        problems.append(f"{prefix} generation_defaults has unsupported keys: {', '.join(unknown)}")
    for key, value in gen_defaults.items():
        if key not in GLP_GEN_DEFAULT_KEYS:
            continue
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value)):
            problems.append(f"{prefix} generation_defaults.{key} must be a finite number, got {value!r}")
            continue
        if key == "temperature" and value < 0:
            problems.append(f"{prefix} generation_defaults.temperature must be >= 0, got {value!r}")
        if key == "top_p" and not (0 < value <= 1):
            problems.append(f"{prefix} generation_defaults.top_p must be in (0, 1], got {value!r}")
        if key == "min_p" and not (0 <= value <= 1):
            problems.append(f"{prefix} generation_defaults.min_p must be in [0, 1], got {value!r}")
    return problems


def _glp_rendering(glp: dict) -> tuple[dict[str, str], list[str]]:
    environment = {STEER_PATH: GLP_TARGET, STEER_MODEL: glp["served_model_name"]}
    alpha = glp.get("alpha")
    if alpha is not None:
        if (isinstance(alpha, bool) or not isinstance(alpha, (int, float))
                or not math.isfinite(alpha) or alpha <= 0):
            raise SystemExit(f"glp alpha is {alpha!r}; the serve-time dose must be a positive number")
        environment[STEER_ALPHA] = repr(float(alpha))
    gen_defaults = glp.get("generation_defaults")
    if gen_defaults is not None:
        problems = generation_defaults_problems(gen_defaults, "glp")
        if problems:
            raise SystemExit(problems[0])
        if gen_defaults:
            environment[STEER_GEN_DEFAULTS] = json.dumps(gen_defaults, separators=(",", ":"))
    return environment, [glp_file({"glp": glp}), GLP_TARGET, "ro"]


def _strip_previous_glp(cluster: dict, previous: object) -> None:
    if not previous or not isinstance(previous, dict):
        return
    args, environment = cluster["serve_args"], cluster["environment"]
    mounts = cluster["container"].setdefault("mounts", [])
    prev_name = previous.get("served_model_name")
    if prev_name and "--served-model-name" in args:
        start = args.index("--served-model-name") + 1
        end = start
        while end < len(args) and not args[end].startswith("--"):
            end += 1
        args[start:end] = [
            name for idx, name in enumerate(args[start:end]) if not (idx > 0 and name == prev_name)
        ]
    for key in (STEER_PATH, STEER_MODEL, STEER_ALPHA, STEER_GEN_DEFAULTS):
        environment.pop(key, None)
    mounts[:] = [mount for mount in mounts if mount[1] != GLP_TARGET]


def _with_glp(cluster: dict, previous: dict | None = None) -> None:
    """Render ``glp`` (the steered model name and the GLP file it is steered with) as the
    second ``--served-model-name``, vLLM's ``WEIGHTLESS_STEER_*`` variables and a
    read-only mount of the file, after removing what ``previous`` rendered."""
    args, environment = cluster["serve_args"], cluster["environment"]
    mounts = cluster["container"].setdefault("mounts", [])
    if previous:
        _strip_previous_glp(cluster, previous)
    glp = cluster.get("glp")
    if not glp:
        return
    missing = [key for key in GLP_KEYS if not glp.get(key)]
    if missing:
        raise SystemExit(f"glp lacks {', '.join(missing)}")
    if (STEER_PATH in environment or STEER_MODEL in environment
            or STEER_ALPHA in environment or STEER_GEN_DEFAULTS in environment
            or any(mount[1] == GLP_TARGET for mount in mounts)):
        raise SystemExit(
            f"glp renders {STEER_PATH}, {STEER_MODEL}, {STEER_ALPHA}, {STEER_GEN_DEFAULTS} and the "
            f"{GLP_TARGET} mount; a profile does not set them itself"
        )
    if "--served-model-name" not in args:
        raise SystemExit("glp needs --served-model-name in serve_args: the stock name it serves beside")
    at = args.index("--served-model-name") + 1
    while at < len(args) and not args[at].startswith("--"):
        at += 1
    args.insert(at, glp["served_model_name"])
    rendered, mount = _glp_rendering(glp)
    environment.update(rendered)
    mounts.append(mount)


def without_glp(cluster: dict) -> dict:
    """The profile serving its stock model only: a copy without the ``glp`` block and
    without the served name, variables and mount the block renders."""
    result = copy.deepcopy(cluster)
    glp = result.pop("glp", None)
    if glp:
        _with_glp(result, previous=glp)
    return result


def _merge_lora_override(base_lora: object, over_lora: dict) -> dict[str, object]:
    """Merge a ``lora`` override dict over an inherited ``lora`` block, clearing superseded
    location fields when switching between local ``path`` and Hugging Face ``repo``+``revision``."""
    if not isinstance(base_lora, dict):
        return copy.deepcopy(over_lora)
    seed = copy.deepcopy(base_lora)
    if over_lora.get("path") is not None and over_lora.get("repo") is None and over_lora.get("revision") is None:
        seed.pop("repo", None)
        seed.pop("revision", None)
        if "sha256" not in over_lora:
            seed.pop("sha256", None)
    elif (over_lora.get("repo") is not None or over_lora.get("revision") is not None) and over_lora.get("path") is None:
        seed.pop("path", None)
    merged = _merge(seed, over_lora)
    for key in ("path", "repo", "revision", "sha256"):
        if key in over_lora and over_lora[key] is None:
            merged.pop(key, None)
    return merged


def _normalize_ultra_to_lora(
    raw_ultra: object,
    base_lora: object = None,
) -> dict[str, object] | None:
    """Expand the ``ultra`` preset (boolean, override dict, or null) into a canonical ``lora`` block."""
    if raw_ultra is None or raw_ultra is False:
        return None
    if raw_ultra is True:
        return copy.deepcopy(DEFAULT_ULTRA_LORA)
    if not isinstance(raw_ultra, dict):
        raise SystemExit("ultra must be a boolean, an object, or null")
    unknown = sorted(set(raw_ultra) - ULTRA_ALLOWED_KEYS)
    if unknown:
        raise SystemExit(f"ultra has unsupported keys: {', '.join(unknown)}")
    enabled = raw_ultra.get("enabled", True)
    if not isinstance(enabled, bool):
        raise SystemExit(f"ultra.enabled must be true or false, got {enabled!r}")
    if not enabled:
        return None
    seed: dict[str, object] = (
        copy.deepcopy(base_lora)
        if isinstance(base_lora, dict)
        else copy.deepcopy(DEFAULT_ULTRA_LORA)
    )
    if raw_ultra.get("path") is not None and "repo" not in raw_ultra and "revision" not in raw_ultra:
        seed.pop("repo", None)
        seed.pop("revision", None)
        if "sha256" not in raw_ultra:
            seed.pop("sha256", None)
    elif ("repo" in raw_ultra or "revision" in raw_ultra) and "path" not in raw_ultra:
        seed.pop("path", None)
        new_repo = raw_ultra.get("repo", seed.get("repo"))
        new_rev = raw_ultra.get("revision", seed.get("revision"))
        if (new_repo, new_rev) != (seed.get("repo"), seed.get("revision")) and "sha256" not in raw_ultra:
            seed.pop("sha256", None)
    merged = _merge(seed, {key: val for key, val in raw_ultra.items() if key != "enabled"})
    for key in [k for k, v in merged.items() if v is None]:
        merged.pop(key, None)
    return merged


def lora_mount(cluster: dict) -> tuple[str, str] | None:
    """The host mount source (``{home}`` / ``{checkout}`` unexpanded) and the container
    adapter path inside ``/lora`` for the ``lora`` block. A Hugging Face cache snapshot
    mounts the Hugging Face hub root (``{home}/.cache/huggingface/hub``) at ``/lora`` so
    both ``snapshots/<rev>/../../blobs/*`` and HF Hub v1 shared ``../../blobs/<xx>/*``
    symlinks resolve inside the mount."""
    lora = cluster.get("lora")
    if not lora or not isinstance(lora, dict):
        return None
    path = lora.get("path")
    if path is not None:
        return path, LORA_TARGET
    repo, revision = lora.get("repo"), lora.get("revision")
    if repo and revision and "/" in str(repo):
        owner, name = str(repo).split("/", 1)
        return LORA_HUB, f"{LORA_TARGET}/models--{owner}--{name}/snapshots/{revision}"
    return None


def lora_dir(cluster: dict) -> str | None:
    """The host path (``{home}`` / ``{checkout}`` unexpanded) of the ``lora`` block's
    adapter directory: either its explicit ``path`` or its pinned Hugging Face snapshot."""
    lora = cluster.get("lora")
    if not lora or not isinstance(lora, dict):
        return None
    path = lora.get("path")
    if path is not None:
        return path
    repo, revision = lora.get("repo"), lora.get("revision")
    if repo and revision and "/" in str(repo):
        owner, name = str(repo).split("/", 1)
        return f"{LORA_HUB}/models--{owner}--{name}/snapshots/{revision}"
    return None


def lora_download(cluster: dict) -> str | None:
    """The ``hf download`` command for the ``lora`` block when it pins a Hugging Face
    ``repo`` and ``revision``, or None for a local ``path`` (or absent block)."""
    lora = cluster.get("lora")
    if not lora or not isinstance(lora, dict) or lora.get("path") is not None:
        return None
    repo, revision = lora.get("repo"), lora.get("revision")
    if not repo or not revision:
        return None
    return shlex.join(["hf", "download", repo, "--revision", revision])


def _forbid_handwritten_lora(environment: dict, mounts: list) -> None:
    if (LORA_DIR in environment or LORA_MODEL in environment
            or LORA_GEN_DEFAULTS in environment
            or any(isinstance(mount, (list, tuple)) and len(mount) >= 2 and mount[1] == LORA_TARGET
                   for mount in mounts)):
        raise SystemExit(
            f"lora renders {LORA_DIR}, {LORA_MODEL}, {LORA_GEN_DEFAULTS} and the "
            f"{LORA_TARGET} mount; a profile does not set them itself"
        )


def _lora_rendering(lora: dict) -> tuple[dict[str, str], list[str]]:
    if not isinstance(lora, dict):
        raise SystemExit("lora must be an object")
    unknown = sorted(set(lora) - LORA_ALLOWED_KEYS)
    if unknown:
        raise SystemExit(f"lora has unsupported keys: {', '.join(unknown)}")
    name = lora.get("served_model_name")
    if (
        not isinstance(name, str)
        or not name.strip()
        or any(ch.isspace() for ch in name)
        or name.startswith("--")
    ):
        raise SystemExit("lora.served_model_name must be a non-empty model identifier without whitespace or '--' prefix")
    has_path = lora.get("path") is not None
    has_repo = lora.get("repo") is not None
    has_rev = lora.get("revision") is not None
    if has_path and (has_repo or has_rev):
        raise SystemExit("lora must set either path or repo+revision, not both")
    if has_path:
        path = lora["path"]
        if not isinstance(path, str) or not path.strip():
            raise SystemExit(f"lora.path must be a non-empty string, got {path!r}")
        mount_src, container_dir = path, LORA_TARGET
    elif has_repo or has_rev:
        repo, revision = lora.get("repo"), lora.get("revision")
        if not isinstance(repo, str) or not LORA_REPO_RE.fullmatch(repo):
            raise SystemExit(f"lora.repo is {repo!r}; expected owner/name")
        if not isinstance(revision, str) or not LORA_REVISION_RE.fullmatch(revision):
            raise SystemExit(f"lora.revision is {revision!r}; expected a 40-hex commit SHA")
        mount_info = lora_mount({"lora": lora})
        assert mount_info is not None
        mount_src, container_dir = mount_info
    else:
        raise SystemExit("lora must set either path or repo and revision")
    sha = lora.get("sha256")
    if sha is not None and (not isinstance(sha, str) or not LORA_SHA256_RE.fullmatch(sha)):
        raise SystemExit(f"lora.sha256 is {sha!r}; expected a 64-hex SHA-256 digest")
    environment = {LORA_DIR: container_dir, LORA_MODEL: name}
    gen_defaults = lora.get("generation_defaults")
    if gen_defaults is not None:
        problems = generation_defaults_problems(gen_defaults, "lora")
        if problems:
            raise SystemExit(problems[0])
        if gen_defaults:
            environment[LORA_GEN_DEFAULTS] = json.dumps(gen_defaults, separators=(",", ":"))
    return environment, [mount_src, LORA_TARGET, "ro"]


def _strip_previous_lora(cluster: dict, previous: object) -> None:
    if not previous:
        return
    args, environment = cluster["serve_args"], cluster["environment"]
    mounts = cluster["container"].setdefault("mounts", [])
    prev_name = previous.get("served_model_name") if isinstance(previous, dict) else None
    if prev_name and "--served-model-name" in args:
        start = args.index("--served-model-name") + 1
        end = start
        while end < len(args) and not args[end].startswith("--"):
            end += 1
        args[start:end] = [
            name for idx, name in enumerate(args[start:end]) if not (idx > 0 and name == prev_name)
        ]
    for key in (LORA_DIR, LORA_MODEL, LORA_GEN_DEFAULTS):
        environment.pop(key, None)
    mounts[:] = [mount for mount in mounts if mount[1] != LORA_TARGET]


def _with_lora(cluster: dict, previous: dict | None = None) -> None:
    """Render ``lora`` (the adapter alias name, host directory or HF snapshot, and optional
    generation defaults) as an additional ``--served-model-name``, vLLM's ``VLLM_DS41_LORA_*``
    variables and a read-only mount at ``/lora``, after removing what ``previous`` rendered."""
    args, environment = cluster["serve_args"], cluster["environment"]
    mounts = cluster["container"].setdefault("mounts", [])
    if previous:
        _strip_previous_lora(cluster, previous)
    lora = cluster.get("lora")
    if not lora:
        _forbid_handwritten_lora(environment, mounts)
        return
    _forbid_handwritten_lora(environment, mounts)
    rendered, mount = _lora_rendering(lora)
    if "--served-model-name" not in args:
        raise SystemExit("lora needs --served-model-name in serve_args: the stock name it serves beside")
    start = args.index("--served-model-name") + 1
    at = start
    while at < len(args) and not args[at].startswith("--"):
        at += 1
    existing_names = args[start:at]
    if not existing_names:
        raise SystemExit("lora needs --served-model-name in serve_args: the stock name it serves beside")
    name = lora["served_model_name"]
    glp = cluster.get("glp")
    glp_name = glp.get("served_model_name") if isinstance(glp, dict) else None
    lite_name = _lite_served_name(cluster.get("lite"))
    if (
        name in existing_names
        or (glp_name and name == glp_name)
        or (lite_name and name == lite_name)
    ):
        raise SystemExit(
            f"lora.served_model_name {name!r} collides with an already-served model name "
            f"({', '.join(existing_names)})"
        )
    args.insert(at, name)
    environment.update(rendered)
    mounts.append(mount)


def without_lora(cluster: dict) -> dict:
    """The profile without its ``lora`` block and without the served name, variables
    and mount the block renders."""
    result = copy.deepcopy(cluster)
    lora = result.pop("lora", None)
    if lora:
        _with_lora(result, previous=lora)
    return result


def _with_generation_defaults(cluster: dict) -> None:
    """Render ``generation_defaults`` (the sampling a request that sets none gets) as
    vLLM's ``--override-generation-config``, beside ``--generation-config``."""
    args = list(cluster["serve_args"])
    if "--override-generation-config" in args:
        at = args.index("--override-generation-config")
        del args[at : at + 2]
    defaults = cluster.get("generation_defaults")
    if defaults:
        flag = ["--override-generation-config", json.dumps(defaults, separators=(",", ":"), sort_keys=True)]
        at = args.index("--generation-config") + 2 if "--generation-config" in args else len(args)
        args[at:at] = flag
    cluster["serve_args"] = args


def engram_on_disk(recipe: dict, shape: dict) -> bool:
    """Whether ``shape`` keeps the Engram tables on disk (default True)."""
    sizing = shape.get("sizing", {})
    if "engram_on_disk" in sizing:
        on_disk = sizing["engram_on_disk"]
    elif "engram_on_disk" in shape:
        on_disk = shape["engram_on_disk"]
    else:
        on_disk = recipe.get("engram_on_disk", True)
    if not isinstance(on_disk, bool):
        raise SystemExit("engram_on_disk must be a boolean")
    return on_disk


def _with_engram_on_disk(cluster: dict, on_disk: bool) -> None:
    """Render ``engram_on_disk`` into ``--engram-config``'s ``table_memory``."""
    if not isinstance(on_disk, bool):
        raise SystemExit("engram_on_disk must be a boolean")
    args = list(cluster["serve_args"])
    if "--engram-config" in args:
        at = args.index("--engram-config") + 1
        if at < len(args):
            engram = json.loads(args[at])
            engram["table_memory"] = "disk" if on_disk else "device"
            args[at] = json.dumps(engram, separators=(",", ":"))
    cluster["serve_args"] = args


_KEEP_TAU = object()
_KEEP_DRAFT_QUANT = object()
DRAFT_QUANTIZATION_KEYS = frozenset({"enabled", "lm_head", "markov_head"})
CED_KEYS = frozenset({"replay_window", "prefix_extend"})
SCHEDULER_KEYS = frozenset({
    "idle_burst_coalesce_ms",
    "idle_burst_quiet_ms",
    "late_admission_layer",
    "prefill_layer_segments",
})
PREFILL_LAYER_SEGMENTS_KEYS = frozenset({
    "enabled",
    "min_tokens",
    "max_tokens",
    "boundaries",
    "max_interleave_steps",
})
L2_PREFETCH_KEYS = frozenset({"enabled", "wo_mb", "ffn_mb", "next_mb", "grid", "wo_bands", "max_tokens"})
EXPERT_OFFLOAD_KEYS = frozenset({
    "slots",
    "global_pool",
    "global_slots",
    "static_slots",
    "cache_dir",
    "half_life",
    "hotlist",
    "hotlist_mode",
    "lookahead",
    "lookahead_cap",
    "lookahead_topk",
    "lru_window_frac",
    "pair_eviction",
    "prefill_next_use",
    "prefill_protect_rows",
    "prefill_scratch_in_slots",
    "prefill_memory_slots",
    "drive_slots",
    "long_chunk_memory_slots",
    "offload_dspark",
    "dspark_slots",
    "slot_memory",
})
SINK_KEYS = frozenset({
    "enabled",
    "rejection",
    "column",
    "threshold",
    "max_retries",
    "low_threshold",
    "bos_cos_threshold",
})
KV_OFFLOAD_KEYS = frozenset({
    "enabled",
    "backend",
    "ring_dir",
    "capacity_gb",
    "min_offload_tokens",
    "read_qd",
    "write_qd",
    "failure_policy",
    "eviction_policy",
    "defer_stores_during_expert_io",
    "selective_recall",
    "selective_recall_max_ext_tokens",
    "selective_recall_min_blocks",
    "selective_recall_tail_blocks",
})
SPARSE_KV_POOL_KEYS = frozenset({
    "enabled",
    "l20_gpu_slots",
    "enc_gpu_slots",
    "nvme_capacity_gb",
    "ring_dir",
    "read_qd",
    "write_qd",
    "verify_crc",
    "swa_block_size",
})


def _is_int(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, int)


def _is_finite_number(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _validate_dead_rows_tau(tau: object) -> float | None:
    if tau is None:
        return None
    if not _is_finite_number(tau) or tau < 0:
        raise SystemExit(f"speculative.dead_rows_tau must be a finite number >= 0 or null, got {tau!r}")
    val = float(tau)
    return None if val == 0.0 else val


def _existing_dead_rows_tau(args: list[str]) -> float | None:
    raw = _argument(args, "--additional-config")
    if not raw:
        return None
    try:
        payload = json.loads(raw)
    except ValueError:
        return None
    if isinstance(payload, dict) and "dead_rows_tau" in payload:
        return _validate_dead_rows_tau(payload["dead_rows_tau"])
    return None


def _validate_draft_quantization(raw: object) -> bool | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        return raw
    if not isinstance(raw, dict):
        raise SystemExit(
            f"speculative.draft_quantization must be a boolean, an object, or null, got {raw!r}"
        )
    unknown = sorted(set(raw) - DRAFT_QUANTIZATION_KEYS)
    if unknown:
        raise SystemExit(
            f"speculative.draft_quantization has unsupported keys: {', '.join(unknown)}"
        )
    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise SystemExit(
            f"speculative.draft_quantization.enabled must be true or false, got {enabled!r}"
        )
    if "lm_head" in raw and raw["lm_head"] is not None and raw["lm_head"] != "mxfp4":
        raise SystemExit(
            f"speculative.draft_quantization.lm_head must be 'mxfp4', got {raw['lm_head']!r}"
        )
    if (
        "markov_head" in raw
        and raw["markov_head"] is not None
        and raw["markov_head"] != "mxfp8"
    ):
        raise SystemExit(
            f"speculative.draft_quantization.markov_head must be 'mxfp8', got {raw['markov_head']!r}"
        )
    return enabled


def _existing_draft_quantization(args: list[str]) -> bool | None:
    raw = _argument(args, "--additional-config")
    if not raw:
        return None
    try:
        payload = json.loads(raw)
    except ValueError:
        return None
    if isinstance(payload, dict) and "draft_quantization" in payload:
        return _validate_draft_quantization(payload["draft_quantization"])
    return None


def _has_legacy_lite_env(cluster: dict) -> bool:
    env = cluster.get("environment")
    return isinstance(env, dict) and any(
        isinstance(key, str) and key.startswith(LITE_FORBIDDEN_ENV_PREFIXES)
        for key in env
    )


def _has_typed_features(cluster: dict) -> bool:
    if any(key in cluster for key in ADDITIONAL_FEATURE_KEYS):
        return True
    if _has_legacy_lite_env(cluster):
        return True
    host = cluster.get("host")
    return isinstance(host, dict) and "display_carveout_weights" in host


def _validate_ced(ced: object) -> dict[str, object]:
    if not isinstance(ced, dict):
        raise SystemExit("ced must be an object")
    unknown = sorted(set(ced) - CED_KEYS)
    if unknown:
        raise SystemExit(f"ced has unsupported keys: {', '.join(unknown)}")
    replay_window = ced.get("replay_window", CED_REPLAY_WINDOW_MIN)
    if not _is_int(replay_window) or replay_window < CED_REPLAY_WINDOW_MIN:
        raise SystemExit(
            f"ced.replay_window must be an integer >= {CED_REPLAY_WINDOW_MIN}, got {replay_window!r}"
        )
    out: dict[str, object] = {"replay_window": replay_window}
    # Only for images up to candidate-88 r7, which leave it off unless told: later ones
    # always extend a prefix and refuse false.
    if "prefix_extend" in ced:
        if not isinstance(ced["prefix_extend"], bool):
            raise SystemExit(f"ced.prefix_extend must be true or false, got {ced['prefix_extend']!r}")
        out["prefix_extend"] = ced["prefix_extend"]
    return out


def _validate_prefill_layer_segments(cfg: object) -> dict[str, object] | None:
    if cfg is None:
        return None
    if not isinstance(cfg, dict):
        raise SystemExit("scheduler.prefill_layer_segments must be an object or null")
    unknown = sorted(set(cfg) - PREFILL_LAYER_SEGMENTS_KEYS)
    if unknown:
        raise SystemExit(
            f"scheduler.prefill_layer_segments has unsupported keys: {', '.join(unknown)}"
        )
    if not cfg:
        return None
    enabled = cfg.get("enabled", True)
    if not isinstance(enabled, bool):
        raise SystemExit(
            f"scheduler.prefill_layer_segments.enabled must be true or false, got {enabled!r}"
        )
    out: dict[str, object] = {"enabled": enabled}
    for key in ("min_tokens", "max_tokens"):
        if key in cfg:
            val = cfg[key]
            if not _is_int(val) or val <= 0:
                raise SystemExit(
                    f"scheduler.prefill_layer_segments.{key} must be a positive integer, got {val!r}"
                )
            out[key] = val
    if out.get("max_tokens", out.get("min_tokens", 0)) < out.get("min_tokens", 0):
        raise SystemExit(
            "scheduler.prefill_layer_segments.max_tokens must not be below min_tokens, got "
            f"{out['max_tokens']!r}"
        )
    if "boundaries" in cfg:
        val = cfg["boundaries"]
        if (
            not isinstance(val, list)
            or not val
            or not all(_is_int(x) and x > 0 for x in val)
            or val != sorted(set(val))
        ):
            raise SystemExit(
                "scheduler.prefill_layer_segments.boundaries must be a non-empty list of "
                f"strictly increasing positive integers, got {val!r}"
            )
        out["boundaries"] = list(val)
    if "max_interleave_steps" in cfg:
        val = cfg["max_interleave_steps"]
        if not _is_int(val) or val < 0:
            raise SystemExit(
                "scheduler.prefill_layer_segments.max_interleave_steps must be an integer >= 0, "
                f"got {val!r}"
            )
        out["max_interleave_steps"] = val
    return out


def _validate_scheduler(scheduler: object) -> dict[str, object]:
    if not isinstance(scheduler, dict):
        raise SystemExit("scheduler must be an object")
    unknown = sorted(set(scheduler) - SCHEDULER_KEYS)
    if unknown:
        raise SystemExit(f"scheduler has unsupported keys: {', '.join(unknown)}")
    out: dict[str, object] = {}
    for key in ("idle_burst_coalesce_ms", "idle_burst_quiet_ms"):
        if key in scheduler:
            val = scheduler[key]
            if not _is_finite_number(val) or val < 0:
                raise SystemExit(f"scheduler.{key} must be a finite number >= 0, got {val!r}")
            out[key] = val
    if "late_admission_layer" in scheduler:
        layer = scheduler["late_admission_layer"]
        if layer is not None:
            if not _is_int(layer) or layer < 0:
                raise SystemExit(
                    f"scheduler.late_admission_layer must be an integer >= 0 or null, got {layer!r}"
                )
            out["late_admission_layer"] = layer
    if "prefill_layer_segments" in scheduler:
        seg = _validate_prefill_layer_segments(scheduler["prefill_layer_segments"])
        if seg is not None:
            out["prefill_layer_segments"] = seg
    return out


def _validate_l2_prefetch(l2: object) -> dict[str, object]:
    if isinstance(l2, bool):
        return {"enabled": l2}
    if not isinstance(l2, dict):
        raise SystemExit("l2_prefetch must be a boolean or an object")
    unknown = sorted(set(l2) - L2_PREFETCH_KEYS)
    if unknown:
        raise SystemExit(f"l2_prefetch has unsupported keys: {', '.join(unknown)}")
    enabled = l2.get("enabled", True)
    if not isinstance(enabled, bool):
        raise SystemExit(f"l2_prefetch.enabled must be true or false, got {enabled!r}")
    out: dict[str, object] = {"enabled": enabled}
    for key in ("wo_mb", "ffn_mb", "next_mb"):
        if key in l2:
            val = l2[key]
            if not _is_finite_number(val) or val <= 0:
                raise SystemExit(f"l2_prefetch.{key} must be a positive finite number, got {val!r}")
            out[key] = val
    for key in ("grid", "max_tokens"):
        if key in l2:
            val = l2[key]
            if not _is_int(val) or val < 1:
                raise SystemExit(f"l2_prefetch.{key} must be an integer >= 1, got {val!r}")
            out[key] = val
    if "wo_bands" in l2:
        bands = l2["wo_bands"]
        if bands is not None:
            if not isinstance(bands, str) or not bands.strip():
                raise SystemExit(f"l2_prefetch.wo_bands must be a non-empty string or null, got {bands!r}")
            out["wo_bands"] = bands
    return out


def _validate_expert_offload(offload: object) -> dict[str, object] | None:
    if offload is False or offload is None:
        return None
    if offload is True or not isinstance(offload, dict):
        raise SystemExit("expert_offload must be an object, false, or null")
    unknown = sorted(set(offload) - EXPERT_OFFLOAD_KEYS)
    if unknown:
        raise SystemExit(f"expert_offload has unsupported keys: {', '.join(unknown)}")
    out: dict[str, object] = {}
    for key in (
        "slots",
        "global_slots",
        "lookahead_cap",
        "prefill_memory_slots",
        "drive_slots",
        "long_chunk_memory_slots",
        "prefill_protect_rows",
        "dspark_slots",
    ):
        if key in offload:
            val = offload[key]
            if not _is_int(val) or val < 0:
                raise SystemExit(f"expert_offload.{key} must be an integer >= 0, got {val!r}")
            out[key] = val
    if "static_slots" in offload:
        val = offload["static_slots"]
        if not _is_int(val) or val < -1:
            raise SystemExit(f"expert_offload.static_slots must be an integer >= -1, got {val!r}")
        out["static_slots"] = val
    if "lookahead_topk" in offload:
        val = offload["lookahead_topk"]
        if not _is_int(val) or val < 1:
            raise SystemExit(f"expert_offload.lookahead_topk must be an integer >= 1, got {val!r}")
        out["lookahead_topk"] = val
    for key in (
        "global_pool",
        "lookahead",
        "offload_dspark",
        "pair_eviction",
        "prefill_next_use",
        "prefill_scratch_in_slots",
    ):
        if key in offload:
            val = offload[key]
            if not isinstance(val, bool):
                raise SystemExit(f"expert_offload.{key} must be true or false, got {val!r}")
            out[key] = val
    for key in ("cache_dir", "hotlist_mode"):
        if key in offload:
            val = offload[key]
            if not isinstance(val, str) or not val.strip():
                raise SystemExit(f"expert_offload.{key} must be a non-empty string, got {val!r}")
            out[key] = val
    if "slot_memory" in offload:
        val = offload["slot_memory"]
        if val not in ("pinned", "device"):
            raise SystemExit(f"expert_offload.slot_memory must be 'pinned' or 'device', got {val!r}")
        out["slot_memory"] = val
    if out.get("prefill_scratch_in_slots") and out.get("slot_memory") != "device":
        raise SystemExit("expert_offload.prefill_scratch_in_slots needs slot_memory 'device'")
    for key in ("prefill_memory_slots", "drive_slots"):
        if out.get(key) and out.get("slot_memory") != "device":
            raise SystemExit(f"expert_offload.{key} needs slot_memory 'device'")
    if out.get("long_chunk_memory_slots", 0) and not out.get("prefill_memory_slots"):
        raise SystemExit("expert_offload.long_chunk_memory_slots needs prefill_memory_slots")
    if "hotlist" in offload:
        val = offload["hotlist"]
        if val is not None:
            if not isinstance(val, str) or not val.strip():
                raise SystemExit(f"expert_offload.hotlist must be a non-empty string or null, got {val!r}")
            out["hotlist"] = val
    if "half_life" in offload:
        val = offload["half_life"]
        if not _is_finite_number(val) or val <= 0:
            raise SystemExit(f"expert_offload.half_life must be a positive finite number, got {val!r}")
        out["half_life"] = val
    if "lru_window_frac" in offload:
        val = offload["lru_window_frac"]
        if not _is_finite_number(val) or not (0 < val <= 1):
            raise SystemExit(f"expert_offload.lru_window_frac must be in (0, 1], got {val!r}")
        out["lru_window_frac"] = val
    return out


def _validate_sink(sink_cfg: object) -> dict[str, object]:
    if not isinstance(sink_cfg, dict):
        raise SystemExit("sink must be an object")
    unknown = sorted(set(sink_cfg) - SINK_KEYS)
    if unknown:
        raise SystemExit(f"sink has unsupported keys: {', '.join(unknown)}")
    out: dict[str, object] = {}
    for key in ("enabled", "rejection"):
        if key in sink_cfg:
            val = sink_cfg[key]
            if not isinstance(val, bool):
                raise SystemExit(f"sink.{key} must be true or false, got {val!r}")
            out[key] = val
    for key in ("column", "max_retries"):
        if key in sink_cfg:
            val = sink_cfg[key]
            if not _is_int(val) or val < 0:
                raise SystemExit(f"sink.{key} must be an integer >= 0, got {val!r}")
            out[key] = val
    if "threshold" in sink_cfg:
        val = sink_cfg["threshold"]
        if not _is_finite_number(val) or val <= 0:
            raise SystemExit(f"sink.threshold must be a positive finite number, got {val!r}")
        out["threshold"] = val
    if "low_threshold" in sink_cfg:
        val = sink_cfg["low_threshold"]
        if not _is_finite_number(val) or val <= 0:
            raise SystemExit(
                f"sink.low_threshold must be a positive finite number, got {val!r}"
            )
        out["low_threshold"] = val
    if "bos_cos_threshold" in sink_cfg:
        val = sink_cfg["bos_cos_threshold"]
        if not _is_finite_number(val) or not (0.0 < float(val) <= 1.0):
            raise SystemExit(
                f"sink.bos_cos_threshold must be a finite number in (0, 1], got {val!r}"
            )
        out["bos_cos_threshold"] = val
    if ("low_threshold" in out) != ("bos_cos_threshold" in out):
        raise SystemExit(
            "sink.low_threshold and sink.bos_cos_threshold must be set together"
        )
    if "low_threshold" in out and "threshold" in out:
        if float(out["low_threshold"]) >= float(out["threshold"]):
            raise SystemExit(
                "sink.low_threshold must be strictly less than sink.threshold"
            )
    if out.get("rejection") is True and out.get("enabled") is False:
        raise SystemExit("sink.rejection cannot be true when sink.enabled is false")
    return out


def _validate_lite_generation_defaults(gen_defaults: object) -> dict[str, int | float]:
    if gen_defaults is None:
        return {}
    if not isinstance(gen_defaults, dict):
        raise SystemExit("lite.generation_defaults must be an object or null")
    unknown = sorted(set(gen_defaults) - LITE_GEN_DEFAULT_KEYS)
    if unknown:
        raise SystemExit(
            f"lite.generation_defaults has unsupported keys: {', '.join(unknown)}"
        )
    out: dict[str, int | float] = {}
    for key in sorted(gen_defaults):
        value = gen_defaults[key]
        if key == "top_k":
            if not _is_int(value) or value < -1:
                raise SystemExit(
                    f"lite.generation_defaults.top_k must be an integer >= -1, got {value!r}"
                )
            out[key] = int(value)
            continue
        if not _is_finite_number(value):
            raise SystemExit(
                f"lite.generation_defaults.{key} must be a finite number, got {value!r}"
            )
        val = float(value)
        if key == "temperature" and val < 0.0:
            raise SystemExit(
                f"lite.generation_defaults.temperature must be >= 0, got {value!r}"
            )
        if key == "top_p" and not (0.0 < val <= 1.0):
            raise SystemExit(
                f"lite.generation_defaults.top_p must be in (0, 1], got {value!r}"
            )
        if key == "min_p" and not (0.0 <= val <= 1.0):
            raise SystemExit(
                f"lite.generation_defaults.min_p must be in [0, 1], got {value!r}"
            )
        out[key] = val
    return out


def _validate_lite_tau_switch(raw_tau: object, field: str) -> float | None:
    if raw_tau is None or raw_tau is False:
        return None
    if raw_tau is True:
        return 0.30
    if not _is_finite_number(raw_tau) or float(raw_tau) < 0.0:
        raise SystemExit(
            f"{field} must be a boolean, a finite number >= 0, or null, got {raw_tau!r}"
        )
    tau_val = float(raw_tau)
    return None if tau_val == 0.0 else tau_val


def _validate_lite_gcouple_switch(raw_gcouple: object, field: str) -> float | bool | None:
    if raw_gcouple is None or raw_gcouple is False:
        return None
    if raw_gcouple is True:
        return True  # the image's own default
    if not _is_finite_number(raw_gcouple) or not (0.0 <= float(raw_gcouple) <= 2.0):
        raise SystemExit(
            f"{field} must be a boolean, a finite number in [0, 2.0], or null, got {raw_gcouple!r}"
        )
    gc_val = float(raw_gcouple)
    return None if gc_val == 0.0 else gc_val


def _merge_lite_dict(base_lite: dict, over_lite: dict) -> dict:
    merged = _merge(base_lite, over_lite)
    if "speculative" in over_lite:
        over_spec = over_lite["speculative"]
        if isinstance(over_spec, bool):
            for k in LITE_SPEC_SWITCH_KEYS:
                if k not in over_lite:
                    merged.pop(k, None)
        elif isinstance(over_spec, dict):
            for k in LITE_SPEC_SWITCH_KEYS:
                if k in over_spec and k not in over_lite:
                    merged.pop(k, None)
    for k in LITE_SPEC_SWITCH_KEYS:
        if k in over_lite and "speculative" not in over_lite and isinstance(merged.get("speculative"), dict):
            merged["speculative"].pop(k, None)
    return merged


def _validate_lite_speculative(spec_cfg: object) -> tuple[dict[str, object], bool]:
    if isinstance(spec_cfg, bool):
        spec_dict: dict[str, object] = {
            "relax_acceptance": spec_cfg,
            "dead_rows_tau": 0.30 if spec_cfg else None,
            "gcouple_scale": spec_cfg,
        }
    elif isinstance(spec_cfg, dict):
        unknown = sorted(set(spec_cfg) - LITE_SPECULATIVE_KEYS)
        if unknown:
            raise SystemExit(
                f"lite.speculative has unsupported keys: {', '.join(unknown)}"
            )
        spec_dict = spec_cfg
    else:
        raise SystemExit("lite.speculative must be a boolean or an object")

    relax_acceptance = spec_dict.get("relax_acceptance", True)
    if not isinstance(relax_acceptance, bool):
        raise SystemExit(
            "lite.speculative.relax_acceptance must be true or false, "
            f"got {relax_acceptance!r}"
        )
    relax_top_k = spec_dict.get("relax_top_k", 4)
    if not _is_int(relax_top_k) or not (2 <= relax_top_k <= 16):
        raise SystemExit(
            "lite.speculative.relax_top_k must be an integer in [2, 16], "
            f"got {relax_top_k!r}"
        )
    relax_max_gap = spec_dict.get("relax_max_gap", 0.75)
    if not _is_finite_number(relax_max_gap) or float(relax_max_gap) < 0.0:
        raise SystemExit(
            "lite.speculative.relax_max_gap must be a finite number >= 0, "
            f"got {relax_max_gap!r}"
        )
    think_relax_max_gap = spec_dict.get("think_relax_max_gap", 0.35)
    if not _is_finite_number(think_relax_max_gap) or float(think_relax_max_gap) < 0.0:
        raise SystemExit(
            "lite.speculative.think_relax_max_gap must be a finite number >= 0, "
            f"got {think_relax_max_gap!r}"
        )
    if float(think_relax_max_gap) > float(relax_max_gap):
        raise SystemExit(
            "lite.speculative.think_relax_max_gap must be <= lite.speculative.relax_max_gap"
        )
    anti_repeat_window = spec_dict.get("anti_repeat_window", 512)
    if not _is_int(anti_repeat_window) or not (0 <= anti_repeat_window <= 2048):
        raise SystemExit(
            "lite.speculative.anti_repeat_window must be an integer in [0, 2048], "
            f"got {anti_repeat_window!r}"
        )
    tau = _validate_lite_tau_switch(
        spec_dict.get("dead_rows_tau", 0.30), "lite.speculative.dead_rows_tau"
    )
    gcouple_scale = _validate_lite_gcouple_switch(
        spec_dict.get("gcouple_scale", True), "lite.speculative.gcouple_scale"
    )

    has_custom_thresholds = (
        int(relax_top_k) != 4
        or float(relax_max_gap) != 0.75
        or float(think_relax_max_gap) != 0.35
        or int(anti_repeat_window) != 512
    )
    out: dict[str, object] = {
        "relax_acceptance": relax_acceptance,
        "relax_top_k": int(relax_top_k),
        "relax_max_gap": float(relax_max_gap),
        "think_relax_max_gap": float(think_relax_max_gap),
        "anti_repeat_window": int(anti_repeat_window),
        "dead_rows_tau": tau,
        "gcouple_scale": gcouple_scale,
    }
    return out, has_custom_thresholds


def _validate_lite_moe(moe_cfg: object) -> dict[str, object]:
    if isinstance(moe_cfg, bool):
        moe_dict: dict[str, object] = {"enabled": moe_cfg}
    elif isinstance(moe_cfg, dict):
        unknown = sorted(set(moe_cfg) - LITE_MOE_KEYS)
        if unknown:
            raise SystemExit(
                f"lite.moe has unsupported keys: {', '.join(unknown)}"
            )
        moe_dict = moe_cfg
    else:
        raise SystemExit("lite.moe must be a boolean or an object")

    enabled = moe_dict.get("enabled", True)
    if not isinstance(enabled, bool):
        raise SystemExit(f"lite.moe.enabled must be true or false, got {enabled!r}")
    anchor_top_k = moe_dict.get("anchor_top_k", 4)
    if not _is_int(anchor_top_k) or not (1 <= anchor_top_k <= 6):
        raise SystemExit(
            f"lite.moe.anchor_top_k must be an integer in [1, 6], got {anchor_top_k!r}"
        )
    draft_top_k = moe_dict.get("draft_top_k", min(3, int(anchor_top_k)))
    if not _is_int(draft_top_k) or not (1 <= draft_top_k <= 6):
        raise SystemExit(
            f"lite.moe.draft_top_k must be an integer in [1, 6], got {draft_top_k!r}"
        )
    min_top_k = moe_dict.get("min_top_k", min(2, int(draft_top_k)))
    if not _is_int(min_top_k) or not (1 <= min_top_k <= 6):
        raise SystemExit(
            f"lite.moe.min_top_k must be an integer in [1, 6], got {min_top_k!r}"
        )
    if not (int(min_top_k) <= int(draft_top_k) <= int(anchor_top_k)):
        raise SystemExit(
            "lite.moe requires min_top_k <= draft_top_k <= anchor_top_k "
            f"(got {min_top_k}, {draft_top_k}, {anchor_top_k})"
        )
    min_weight_share = moe_dict.get("min_weight_share", 0.08)
    if not _is_finite_number(min_weight_share) or not (0.0 <= float(min_weight_share) <= 0.5):
        raise SystemExit(
            "lite.moe.min_weight_share must be a finite number in [0, 0.5], "
            f"got {min_weight_share!r}"
        )
    preserve_first = moe_dict.get("preserve_first_layers", 3)
    if not _is_int(preserve_first) or not (0 <= preserve_first <= 40):
        raise SystemExit(
            "lite.moe.preserve_first_layers must be an integer in [0, 40], "
            f"got {preserve_first!r}"
        )
    preserve_last = moe_dict.get("preserve_last_layers", 1)
    if not _is_int(preserve_last) or not (0 <= preserve_last <= 40):
        raise SystemExit(
            "lite.moe.preserve_last_layers must be an integer in [0, 40], "
            f"got {preserve_last!r}"
        )
    if int(preserve_first) + int(preserve_last) > 40:
        raise SystemExit(
            "lite.moe preserve_first_layers + preserve_last_layers must be <= 40"
        )
    return {
        "enabled": enabled,
        "anchor_top_k": int(anchor_top_k),
        "draft_top_k": int(draft_top_k),
        "min_top_k": int(min_top_k),
        "min_weight_share": float(min_weight_share),
        "preserve_first_layers": int(preserve_first),
        "preserve_last_layers": int(preserve_last),
    }


def _validate_lite(lite_cfg: object) -> dict[str, object] | None:
    if lite_cfg is None or lite_cfg is False:
        return None
    if lite_cfg is True:
        cfg_dict: dict[str, object] = {}
    elif isinstance(lite_cfg, dict):
        unknown = sorted(set(lite_cfg) - LITE_KEYS)
        if unknown:
            raise SystemExit(f"lite has unsupported keys: {', '.join(unknown)}")
        cfg_dict = lite_cfg
    else:
        raise SystemExit("lite must be a boolean, an object, or null")

    enabled = cfg_dict.get("enabled", True)
    if not isinstance(enabled, bool):
        raise SystemExit(f"lite.enabled must be true or false, got {enabled!r}")
    if not enabled:
        return None

    served_name = cfg_dict.get("served_model_name", DEFAULT_LITE_SERVED_MODEL_NAME)
    if (
        not isinstance(served_name, str)
        or not served_name.strip()
        or any(ch.isspace() for ch in served_name)
        or served_name.startswith("--")
    ):
        raise SystemExit(
            "lite.served_model_name must be a non-empty model identifier without whitespace "
            f"or '--' prefix, got {served_name!r}"
        )

    if "reasoning_effort" in cfg_dict:
        effort = cfg_dict["reasoning_effort"]
        if effort is not None and effort not in LITE_REASONING_EFFORTS:
            raise SystemExit(
                "lite.reasoning_effort must be one of 'none', 'low', 'medium', 'high', "
                f"or null, got {effort!r}"
            )
    else:
        effort = "low"

    if "thinking_token_budget" in cfg_dict:
        budget = cfg_dict["thinking_token_budget"]
        if budget is not None and (not _is_int(budget) or budget < 16):
            raise SystemExit(
                "lite.thinking_token_budget must be an integer >= 16 or null, "
                f"got {budget!r}"
            )
    else:
        budget = 512

    if "generation_defaults" in cfg_dict:
        gen_defaults = _validate_lite_generation_defaults(cfg_dict["generation_defaults"])
    else:
        gen_defaults = {"temperature": 0.0}

    top_spec = {k: cfg_dict[k] for k in LITE_SPEC_SWITCH_KEYS if k in cfg_dict}
    raw_spec = cfg_dict.get("speculative")
    if top_spec:
        if isinstance(raw_spec, bool):
            raise SystemExit(
                "lite cannot set both boolean lite.speculative and top-level "
                f"speculative switches ({', '.join(sorted(top_spec))})"
            )
        if raw_spec is None:
            raw_spec = top_spec
        elif isinstance(raw_spec, dict):
            conflicts = [
                k for k in sorted(top_spec)
                if k in raw_spec and raw_spec[k] != top_spec[k]
            ]
            if conflicts:
                raise SystemExit(
                    "lite top-level speculative switches conflict with lite.speculative: "
                    f"{', '.join(conflicts)}"
                )
            raw_spec = {**raw_spec, **top_spec}
        else:
            raise SystemExit("lite.speculative must be a boolean or an object")

    speculative, has_custom_spec = _validate_lite_speculative(
        {} if raw_spec is None else raw_spec
    )
    moe = _validate_lite_moe(cfg_dict.get("moe", {}))
    has_custom_moe = (
        moe["anchor_top_k"] != 4
        or moe["draft_top_k"] != 3
        or moe["min_top_k"] != 2
        or moe["min_weight_share"] != 0.08
        or moe["preserve_first_layers"] != 3
        or moe["preserve_last_layers"] != 1
    )
    moe_rendered: object = moe if has_custom_moe else bool(moe["enabled"])

    out: dict[str, object] = {
        "enabled": True,
        "served_model_name": served_name,
        "moe": moe_rendered,
    }
    if has_custom_spec:
        spec_out = dict(speculative)
        if spec_out["dead_rows_tau"] is None:
            spec_out.pop("dead_rows_tau")
        if spec_out["gcouple_scale"] is None:
            spec_out.pop("gcouple_scale")
        out["speculative"] = spec_out
    else:
        tau_val = speculative["dead_rows_tau"]
        gc_val = speculative["gcouple_scale"]
        out["relax_acceptance"] = bool(speculative["relax_acceptance"])
        out["dead_rows_tau"] = (
            True if tau_val == 0.30 else (False if tau_val is None else tau_val)
        )
        out["gcouple_scale"] = False if gc_val is None else gc_val
    if effort is not None:
        out["reasoning_effort"] = effort
    if budget is not None:
        out["thinking_token_budget"] = int(budget)
    if gen_defaults:
        out["generation_defaults"] = gen_defaults
    return out


def _lite_served_name(lite_cfg: object) -> str | None:
    if lite_cfg is None or lite_cfg is False:
        return None
    if lite_cfg is True:
        return DEFAULT_LITE_SERVED_MODEL_NAME
    if isinstance(lite_cfg, dict):
        if lite_cfg.get("enabled", True) is False:
            return None
        name = lite_cfg.get("served_model_name", DEFAULT_LITE_SERVED_MODEL_NAME)
        return name if isinstance(name, str) and name else None
    return None


def _strip_previous_lite(cluster: dict, previous: object) -> None:
    prev_name = _lite_served_name(previous)
    if not prev_name:
        return
    args = list(cluster.get("serve_args", []))
    if "--served-model-name" in args:
        start = args.index("--served-model-name") + 1
        end = start
        while end < len(args) and not args[end].startswith("--"):
            end += 1
        kept = [
            name
            for idx, name in enumerate(args[start:end])
            if not (idx > 0 and name == prev_name)
        ]
        args[start:end] = kept
        cluster["serve_args"] = args


def _with_lite(cluster: dict, previous: object = None) -> None:
    """Render ``lite``'s ``served_model_name`` onto ``--served-model-name`` in ``serve_args``."""
    if previous is not None:
        _strip_previous_lite(cluster, previous)
    args = list(cluster.get("serve_args", []))

    cfg = _validate_lite(cluster.get("lite")) if "lite" in cluster else None
    if cfg is None:
        cluster["serve_args"] = args
        return

    if "--served-model-name" not in args:
        raise SystemExit(
            "lite needs --served-model-name in serve_args: the stock name it serves beside"
        )
    start = args.index("--served-model-name") + 1
    end = start
    while end < len(args) and not args[end].startswith("--"):
        end += 1
    existing = args[start:end]
    if not existing:
        raise SystemExit(
            "lite needs --served-model-name in serve_args: the stock name it serves beside"
        )
    served_name = str(cfg["served_model_name"])
    if served_name in existing:
        raise SystemExit(
            f"lite.served_model_name {served_name!r} collides with an existing --served-model-name"
        )
    args.insert(end, served_name)
    cluster["serve_args"] = args


def without_lite(cluster: dict) -> dict:
    """A copy of ``cluster`` without the ``lite`` block or its rendered serve_args entries."""
    result = copy.deepcopy(cluster)
    prev = result.pop("lite", None)
    if prev is not None:
        _with_lite(result, previous=prev)
        _with_additional_config(result, had_managed_additional=True)
    return result


def _validate_kv_offload(kv_cfg: object) -> dict[str, object] | None:
    if kv_cfg is None or kv_cfg is False:
        return None
    if not isinstance(kv_cfg, dict):
        raise SystemExit("kv_offload must be an object, false, or null")
    unknown = sorted(set(kv_cfg) - KV_OFFLOAD_KEYS)
    if unknown:
        raise SystemExit(f"kv_offload has unsupported keys: {', '.join(unknown)}")
    enabled = kv_cfg.get("enabled", True)
    if not isinstance(enabled, bool):
        raise SystemExit(f"kv_offload.enabled must be true or false, got {enabled!r}")
    if not enabled:
        return None
    backend = kv_cfg.get("backend", "spark_nvme")
    if backend != "spark_nvme":
        raise SystemExit(f"kv_offload.backend must be 'spark_nvme', got {backend!r}")
    ring_dir = kv_cfg.get("ring_dir", "/cache/ds41_kv_nvme")
    if not isinstance(ring_dir, str) or not ring_dir.strip():
        raise SystemExit(f"kv_offload.ring_dir must be a non-empty string, got {ring_dir!r}")
    capacity_gb = kv_cfg.get("capacity_gb", 64)
    if not _is_finite_number(capacity_gb) or float(capacity_gb) <= 0:
        raise SystemExit(f"kv_offload.capacity_gb must be a positive finite number, got {capacity_gb!r}")
    min_offload_tokens = kv_cfg.get("min_offload_tokens", 4096)
    if not _is_int(min_offload_tokens) or min_offload_tokens < 0:
        raise SystemExit(
            f"kv_offload.min_offload_tokens must be an integer >= 0, got {min_offload_tokens!r}"
        )
    failure_policy = kv_cfg.get("failure_policy", "recompute")
    if failure_policy not in ("recompute", "fail"):
        raise SystemExit(
            f"kv_offload.failure_policy must be 'recompute' or 'fail', got {failure_policy!r}"
        )
    out: dict[str, object] = {
        "enabled": True,
        "backend": backend,
        "ring_dir": ring_dir,
        "capacity_gb": capacity_gb,
        "min_offload_tokens": min_offload_tokens,
        "failure_policy": failure_policy,
    }
    for key in ("read_qd", "write_qd"):
        if key in kv_cfg and kv_cfg[key] is not None:
            val = kv_cfg[key]
            if not _is_int(val) or val < 1:
                raise SystemExit(f"kv_offload.{key} must be an integer >= 1, got {val!r}")
            out[key] = val
    if "eviction_policy" in kv_cfg and kv_cfg["eviction_policy"] is not None:
        val = kv_cfg["eviction_policy"]
        if val not in ("leaf_first", "lru"):
            raise SystemExit(
                f"kv_offload.eviction_policy must be 'leaf_first' or 'lru', got {val!r}"
            )
        out["eviction_policy"] = val
    if (
        "defer_stores_during_expert_io" in kv_cfg
        and kv_cfg["defer_stores_during_expert_io"] is not None
    ):
        val = kv_cfg["defer_stores_during_expert_io"]
        if not isinstance(val, bool):
            raise SystemExit(
                "kv_offload.defer_stores_during_expert_io must be true or false, "
                f"got {val!r}"
            )
        out["defer_stores_during_expert_io"] = val
    if "selective_recall" in kv_cfg and kv_cfg["selective_recall"] is not None:
        val = kv_cfg["selective_recall"]
        if not isinstance(val, bool):
            raise SystemExit(
                f"kv_offload.selective_recall must be true or false, got {val!r}"
            )
        out["selective_recall"] = val
    if (
        "selective_recall_max_ext_tokens" in kv_cfg
        and kv_cfg["selective_recall_max_ext_tokens"] is not None
    ):
        val = kv_cfg["selective_recall_max_ext_tokens"]
        if not _is_int(val) or val < 0:
            raise SystemExit(
                "kv_offload.selective_recall_max_ext_tokens must be an integer >= 0, "
                f"got {val!r}"
            )
        out["selective_recall_max_ext_tokens"] = val
    if (
        "selective_recall_min_blocks" in kv_cfg
        and kv_cfg["selective_recall_min_blocks"] is not None
    ):
        val = kv_cfg["selective_recall_min_blocks"]
        if not _is_int(val) or val < 1:
            raise SystemExit(
                "kv_offload.selective_recall_min_blocks must be an integer >= 1, "
                f"got {val!r}"
            )
        out["selective_recall_min_blocks"] = val
    if (
        "selective_recall_tail_blocks" in kv_cfg
        and kv_cfg["selective_recall_tail_blocks"] is not None
    ):
        val = kv_cfg["selective_recall_tail_blocks"]
        if not _is_int(val) or val < 0:
            raise SystemExit(
                "kv_offload.selective_recall_tail_blocks must be an integer >= 0, "
                f"got {val!r}"
            )
        out["selective_recall_tail_blocks"] = val
    return out


def validated_kv_offload(cluster: dict) -> dict[str, object] | None:
    """The ``kv_offload`` settings with their defaults, or None when it is off."""
    return _validate_kv_offload(cluster.get("kv_offload"))


def _validate_sparse_kv_pool(raw: object) -> dict[str, object] | None:
    if raw is None or raw is False:
        return None
    if not isinstance(raw, dict):
        raise SystemExit("sparse_kv_pool must be an object, false, or null")
    unknown = sorted(set(raw) - SPARSE_KV_POOL_KEYS)
    if unknown:
        raise SystemExit(
            f"sparse_kv_pool has unsupported keys: {', '.join(unknown)}"
        )
    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise SystemExit(
            f"sparse_kv_pool.enabled must be true or false, got {enabled!r}"
        )
    if not enabled:
        return None
    out: dict[str, object] = {"enabled": True}
    for key in ("l20_gpu_slots", "enc_gpu_slots", "read_qd", "write_qd", "swa_block_size"):
        if key in raw and raw[key] is not None:
            val = raw[key]
            if not _is_int(val) or val < 1:
                raise SystemExit(
                    f"sparse_kv_pool.{key} must be an integer >= 1, got {val!r}"
                )
            out[key] = val
    if "nvme_capacity_gb" in raw and raw["nvme_capacity_gb"] is not None:
        val = raw["nvme_capacity_gb"]
        if not _is_finite_number(val) or float(val) <= 0:
            raise SystemExit(
                f"sparse_kv_pool.nvme_capacity_gb must be a positive finite number, got {val!r}"
            )
        out["nvme_capacity_gb"] = val
    if "ring_dir" in raw and raw["ring_dir"] is not None:
        val = raw["ring_dir"]
        if not isinstance(val, str) or not val.strip():
            raise SystemExit(
                f"sparse_kv_pool.ring_dir must be a non-empty string, got {val!r}"
            )
        out["ring_dir"] = val
    if "verify_crc" in raw and raw["verify_crc"] is not None:
        val = raw["verify_crc"]
        if not isinstance(val, bool):
            raise SystemExit(
                f"sparse_kv_pool.verify_crc must be true or false, got {val!r}"
            )
        out["verify_crc"] = val
    return out


def with_kv_identity(cluster: dict) -> list[str]:
    """``serve_args`` as the engine is started with them: ``--kv-transfer-config`` also says
    which boots may read each other's KV blocks from disk. Rendered at the start, not in the
    profile, because it covers all the container gets, the site's own values included."""
    args = list(cluster["serve_args"])
    if "--kv-transfer-config" not in args:
        return args
    at = args.index("--kv-transfer-config")
    transfer = json.loads(args[at + 1])
    if transfer["kv_load_failure_policy"] != "recompute":
        return args  # A block that did not survive would fail the request.
    others = args[:at] + args[at + 2 :]
    container, environment = cluster["container"], cluster.get("environment", {})
    started = [container["image"], container.get("expected_labels"), container["mounts"], environment, others]
    # What can be replaced in place: the weights and the adapter (their own directories, not
    # the hub around them), the steering file and any mounted source file. A "rw" mount holds
    # what the engine itself writes.
    paths = {target for _, target, mode in container["mounts"]
             if mode == "ro" and target not in (*MODEL_MOUNTS, LORA_TARGET)}
    paths.update(path for path in (others[0], environment.get(LORA_DIR)) if path and path.startswith("/"))
    transfer["kv_connector_extra_config"].update(
        nvme_identity_paths=sorted(paths),
        nvme_profile_digest=hashlib.sha256(json.dumps(started, sort_keys=True).encode()).hexdigest(),
    )
    args[at + 1] = json.dumps(transfer, separators=(",", ":"), sort_keys=True)
    return args


def _with_kv_offload(cluster: dict, *, had_managed_kv_offload: bool = False) -> None:
    """Validate ``kv_offload`` and render ``--kv-transfer-config`` in ``serve_args``."""
    cfg = _validate_kv_offload(cluster.get("kv_offload")) if "kv_offload" in cluster else None
    if isinstance(cluster.get("kv_offload"), dict):
        cluster["kv_offload"] = {k: v for k, v in cluster["kv_offload"].items() if v is not None}
    args = list(cluster.get("serve_args", []))
    if cfg is not None:
        extra: dict[str, object] = {
            "min_offload_tokens": cfg["min_offload_tokens"],
            "nvme_capacity_gb": cfg["capacity_gb"],
            "nvme_ring_dir": cfg["ring_dir"],
            "spec_module_path": "spark_ds41.kv_offload.spec",
            "spec_name": "SparkNVMeOffloadingSpec",
        }
        if "read_qd" in cfg:
            extra["nvme_read_qd"] = cfg["read_qd"]
        if "write_qd" in cfg:
            extra["nvme_write_qd"] = cfg["write_qd"]
        if "eviction_policy" in cfg:
            extra["nvme_eviction_policy"] = cfg["eviction_policy"]
        if "defer_stores_during_expert_io" in cfg:
            extra["nvme_defer_stores_during_expert_io"] = cfg[
                "defer_stores_during_expert_io"
            ]
        if "selective_recall" in cfg:
            extra["nvme_selective_recall"] = cfg["selective_recall"]
        if "selective_recall_max_ext_tokens" in cfg:
            extra["nvme_selective_recall_max_ext_tokens"] = cfg[
                "selective_recall_max_ext_tokens"
            ]
        if "selective_recall_min_blocks" in cfg:
            extra["nvme_selective_recall_min_blocks"] = cfg[
                "selective_recall_min_blocks"
            ]
        if "selective_recall_tail_blocks" in cfg:
            extra["nvme_selective_recall_tail_blocks"] = cfg[
                "selective_recall_tail_blocks"
            ]
        payload = json.dumps(
            {
                "kv_connector": "SparkNVMeKVConnector",
                "kv_connector_extra_config": extra,
                "kv_connector_module_path": "spark_ds41.kv_offload.connector",
                "kv_load_failure_policy": cfg["failure_policy"],
                "kv_role": "kv_both",
            },
            separators=(",", ":"),
            sort_keys=True,
        )
        if "--kv-transfer-config" in args:
            at = args.index("--kv-transfer-config")
            if at + 1 >= len(args) or args[at + 1].startswith("--"):
                raise SystemExit("--kv-transfer-config in serve_args lacks a JSON value")
            args[at + 1] = payload
        else:
            args.extend(["--kv-transfer-config", payload])
        cluster["serve_args"] = args
    elif (had_managed_kv_offload or "kv_offload" in cluster) and "--kv-transfer-config" in args:
        at = args.index("--kv-transfer-config")
        del args[at : at + 2]
        cluster["serve_args"] = args


def _with_additional_config(
    cluster: dict,
    *,
    dead_rows_tau: object = _KEEP_TAU,
    draft_quantization: object = _KEEP_DRAFT_QUANT,
    had_managed_additional: bool = False,
) -> None:
    """Validate typed cluster feature blocks and render ``--additional-config`` in ``serve_args``."""
    additional: dict[str, object] = {}
    forbidden_env: set[str] = set()
    forbid_expert_prefix = False

    if "ced" in cluster:
        additional["ced"] = _validate_ced(cluster["ced"])
        forbidden_env.update(("VLLM_DS41_CED_REPLAY_WINDOW", "VLLM_DS41_CED_PREFIX_EXTEND"))
    if "scheduler" in cluster:
        sched = _validate_scheduler(cluster["scheduler"])
        if sched:
            additional["scheduler"] = sched
        forbidden_env.update((
            "VLLM_IDLE_BURST_COALESCE_MS",
            "VLLM_IDLE_BURST_QUIET_MS",
            "VLLM_LATE_ADMISSION_LAYER",
        ))
    if "c1_dinkelbach" in cluster:
        if not isinstance(cluster["c1_dinkelbach"], bool):
            raise SystemExit("c1_dinkelbach must be true or false")
        additional["c1_dinkelbach"] = cluster["c1_dinkelbach"]
    if "direct_roce" in cluster:
        mode = cluster["direct_roce"]
        # The strings hold part of the path back, for measuring one lever at a time.
        if not (isinstance(mode, bool) or mode in ("one-step", "two-step")):
            raise SystemExit('direct_roce must be true, false, "one-step" or "two-step"')
        additional["direct_roce"] = mode
    if cluster.get("sp_prefill") is not None:
        sp = cluster["sp_prefill"]
        if not isinstance(sp, dict) or set(sp) - {"moe_slice_tokens", "uneven_full_heads"}:
            raise SystemExit("sp_prefill must be an object with only moe_slice_tokens and uneven_full_heads")
        sp_out: dict[str, object] = {}
        tokens = sp.get("moe_slice_tokens")
        if tokens is not None:
            if not _is_int(tokens) or tokens < 1:
                raise SystemExit("sp_prefill.moe_slice_tokens must be an integer >= 1")
            sp_out["moe_slice_tokens"] = tokens
        uneven = sp.get("uneven_full_heads")
        if uneven is not None:
            if not isinstance(uneven, bool):
                raise SystemExit("sp_prefill.uneven_full_heads must be true or false")
            sp_out["uneven_full_heads"] = uneven
        if sp_out:
            additional["sp_prefill"] = sp_out
    if "l2_prefetch" in cluster:
        additional["l2_prefetch"] = _validate_l2_prefetch(cluster["l2_prefetch"])
        forbidden_env.update((
            "VLLM_DS41_L2_PREFETCH",
            "VLLM_DS41_L2_PREFETCH_WO_MB",
            "VLLM_DS41_L2_PREFETCH_FFN_MB",
            "VLLM_DS41_L2_PREFETCH_NEXT_MB",
            "VLLM_DS41_L2_PREFETCH_WO_BANDS",
            "VLLM_L2_PREFETCH_GRID",
            "VLLM_L2_PREFETCH_KERNELS",
        ))
    if "expert_offload" in cluster:
        offload = _validate_expert_offload(cluster["expert_offload"])
        if offload is not None:
            additional["expert_offload"] = offload
        forbidden_env.update(("VLLM_DS41_OFFLOAD_DSPARK", "VLLM_DS41_DSPARK_SLOTS"))
        forbid_expert_prefix = True
    if "sink" in cluster and cluster["sink"] is not None:
        sink_out = _validate_sink(cluster["sink"])
        if sink_out:
            additional["sink"] = sink_out
        forbidden_env.update((
            "VLLM_SINK_REJECTION",
            "VLLM_SINK_DETECTOR_COLUMN",
            "VLLM_SINK_DETECTOR_THRESHOLD",
            "VLLM_SINK_REJECTION_MAX_RETRIES",
        ))
    if "lite" in cluster:
        lite_out = _validate_lite(cluster["lite"])
        if lite_out is not None:
            additional["lite"] = lite_out
    if "sparse_kv_pool" in cluster and cluster["sparse_kv_pool"] is not None:
        sparse_out = _validate_sparse_kv_pool(cluster["sparse_kv_pool"])
        if sparse_out is not None:
            additional["sparse_kv_pool"] = sparse_out

    host = cluster.get("host")
    if isinstance(host, dict):
        if "display_carveout_weights" in host:
            val = host["display_carveout_weights"]
            if not isinstance(val, bool):
                raise SystemExit(f"host.display_carveout_weights must be true or false, got {val!r}")
            additional["display_carveout_weights"] = val
            forbidden_env.add("SPARK_DS41F_DISPLAY_CARVEOUT_WEIGHTS")

    args = list(cluster.get("serve_args", []))
    tau = _existing_dead_rows_tau(args) if dead_rows_tau is _KEEP_TAU else dead_rows_tau
    if "--speculative-config" not in args and dead_rows_tau is _KEEP_TAU:
        tau = None
    if tau is not None:
        additional["dead_rows_tau"] = float(tau)
        forbidden_env.add("SPARK_DS41F_DSPARK_DEAD_ROWS_TAU")
    elif dead_rows_tau is not _KEEP_TAU:
        forbidden_env.add("SPARK_DS41F_DSPARK_DEAD_ROWS_TAU")

    dq = (
        _existing_draft_quantization(args)
        if draft_quantization is _KEEP_DRAFT_QUANT
        else draft_quantization
    )
    if "--speculative-config" not in args and draft_quantization is _KEEP_DRAFT_QUANT:
        dq = None
    if dq is not None:
        additional["draft_quantization"] = bool(dq)

    env = cluster.get("environment")
    if isinstance(env, dict):
        conflicts = sorted(
            key for key in env
            if key in forbidden_env
            or (forbid_expert_prefix and key.startswith("VLLM_DS41_EXPERT_"))
            or key.startswith(LITE_FORBIDDEN_ENV_PREFIXES)
        )
        if conflicts:
            raise SystemExit(
                f"typed feature config conflicts with legacy environment variables: {', '.join(conflicts)}"
            )

    if additional:
        payload = json.dumps(additional, separators=(",", ":"), sort_keys=True)
        if "--additional-config" in args:
            at = args.index("--additional-config")
            if at + 1 >= len(args) or args[at + 1].startswith("--"):
                raise SystemExit("--additional-config in serve_args lacks a JSON value")
            args[at + 1] = payload
        else:
            args.extend(["--additional-config", payload])
        cluster["serve_args"] = args
    elif had_managed_additional and "--additional-config" in args:
        at = args.index("--additional-config")
        del args[at : at + 2]
        cluster["serve_args"] = args


def _with_speculative(cluster: dict, shape: dict) -> tuple[object, object]:
    """Apply per-shape ``--speculative-config`` overrides (None removes a key; False strips the flag).

    Extracts ``dead_rows_tau`` and ``draft_quantization`` (which vLLM's ``SpeculativeConfig``
    rejects) and returns ``(tau_update, draft_quant_update)``.
    """
    overrides = shape.get("speculative")
    if overrides is None:
        return _KEEP_TAU, _KEEP_DRAFT_QUANT
    args = list(cluster["serve_args"])
    if overrides is False:
        if "--speculative-config" in args:
            at = args.index("--speculative-config")
            del args[at : at + 2]
        cluster["serve_args"] = args
        return None, None
    if not isinstance(overrides, dict):
        raise SystemExit("shape.speculative must be an object or false")
    if not overrides:
        return _KEEP_TAU, _KEEP_DRAFT_QUANT
    spec_overrides = dict(overrides)
    tau_update: object = _KEEP_TAU
    dq_update: object = _KEEP_DRAFT_QUANT
    if "dead_rows_tau" in spec_overrides:
        tau_update = _validate_dead_rows_tau(spec_overrides.pop("dead_rows_tau"))
    if "draft_quantization" in spec_overrides:
        dq_update = _validate_draft_quantization(spec_overrides.pop("draft_quantization"))
    if spec_overrides and "--speculative-config" in args:
        at = args.index("--speculative-config") + 1
        if at < len(args):
            speculative = json.loads(args[at])
            for key, value in spec_overrides.items():
                if value is None:
                    speculative.pop(key, None)
                else:
                    speculative[key] = value
            args[at] = json.dumps(speculative, separators=(",", ":"))
            cluster["serve_args"] = args
    return tau_update, dq_update


def _renderer_num_workers(sizing: dict) -> int:
    raw = sizing.get("renderer_num_workers", 8)
    if raw == "auto":
        return min(8, max(1, int(sizing["max_num_seqs"]) // 4))
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
        raise SystemExit(
            f"sizing.renderer_num_workers must be a positive integer or 'auto', got {raw!r}"
        )
    return raw


def values(recipe: dict, shape: dict) -> dict[str, str]:
    """The placeholders of ``serve_args`` for one shape."""
    sizing = shape["sizing"]
    missing = [key for key in SIZING_KEYS if key not in sizing]
    if missing:
        raise SystemExit(f"shape sizing lacks {', '.join(missing)}")
    nodes = int(shape["nodes"])
    raw_drafts = shape.get("drafts", recipe["drafts"])
    if not _is_int(raw_drafts) or raw_drafts < 0:
        raise SystemExit(f"shape drafts must be a non-negative integer, got {raw_drafts!r}")
    drafts = 0 if shape.get("speculative") is False else int(raw_drafts)
    rows = decode_rows(int(sizing["max_num_seqs"]), drafts,
                       shape.get("usual_drafts", recipe.get("usual_drafts")))
    on_disk = engram_on_disk(recipe, shape)
    transport = shape["fabric"].get("transport") if isinstance(shape.get("fabric"), dict) else None
    derived = {
        "tensor_parallel_size": nodes,
        "nnodes": nodes,
        "max_cudagraph_capture_size": rows,
        "cudagraph_capture_sizes": json.dumps(capture_sizes(rows), separators=(",", ":")),
        "cudagraph_mode": shape.get("cudagraph_mode", "FULL_AND_PIECEWISE"),
        "long_prefill_token_threshold": int(sizing["max_num_batched_tokens"]) - rows,
        "distributed_executor_backend": "uni" if transport == "local" else "mp",
        "drafts": drafts,
        "engram_on_disk": str(on_disk).lower(),
        "engram_table_memory": "disk" if on_disk else "device",
        "renderer_num_workers": _renderer_num_workers(sizing),
    }
    return {key: str(value) for key, value in {**sizing, **derived}.items()}


def resolve(recipe: dict, name: str) -> dict:
    """The concrete cluster configuration of shape ``name``."""
    if "ultra" in recipe and "lora" in recipe:
        raise SystemExit("recipe cannot set both ultra and lora; ultra is a preset for lora")
    shape = shape_entry(recipe, name)
    cluster = {key: copy.deepcopy(value) for key, value in recipe.items()
               if key not in ("shapes", "drafts", "engram_on_disk", "default_shape", "speculative", "ultra")}
    if "ultra" in recipe:
        recipe_lora = _normalize_ultra_to_lora(recipe["ultra"])
        if recipe_lora is not None:
            cluster["lora"] = recipe_lora
        else:
            cluster.pop("lora", None)
    cluster["schema_version"] = 1
    cluster["shape"] = name
    if "usual_drafts" in shape:
        cluster["usual_drafts"] = shape["usual_drafts"]
    fill = values(recipe, shape)
    try:
        cluster["serve_args"] = [string.Template(arg).substitute(fill) for arg in recipe["serve_args"]]
    except KeyError as error:
        raise SystemExit(f"serve_args names ${{{error.args[0]}}}, which no shape value defines") from error
    _with_engram_on_disk(cluster, engram_on_disk(recipe, shape))
    recipe_tau, recipe_dq = _with_speculative(cluster, recipe)
    shape_tau, shape_dq = _with_speculative(cluster, shape)
    effective_tau = recipe_tau if shape_tau is _KEEP_TAU else shape_tau
    effective_dq = recipe_dq if shape_dq is _KEEP_DRAFT_QUANT else shape_dq
    for feature_key in TYPED_FEATURE_KEYS:
        if feature_key in shape:
            shape_val = shape[feature_key]
            base_val = cluster.get(feature_key)
            if feature_key == "sink" and shape_val is None:
                cluster.pop("sink", None)
                continue
            if feature_key == "kv_offload" and shape_val in (None, False):
                cluster.pop("kv_offload", None)
                continue
            if feature_key == "lite" and shape_val in (None, False):
                cluster.pop("lite", None)
                continue
            if feature_key in ("l2_prefetch", "lite") and base_val is True and isinstance(shape_val, dict):
                base_val = {"enabled": True}
            if isinstance(shape_val, dict) and isinstance(base_val, dict):
                cluster[feature_key] = (
                    _merge_lite_dict(base_val, shape_val)
                    if feature_key == "lite"
                    else _merge(base_val, shape_val)
                )
            else:
                cluster[feature_key] = copy.deepcopy(shape_val)
    shape_env = shape.get("environment", {})
    overlap = set(recipe["environment"]) & set(shape_env)
    if overlap:
        raise SystemExit(f"shape {name} repeats shared environment {', '.join(sorted(overlap))}")
    cluster["environment"] = {
        k: v for k, v in {**recipe["environment"], **shape_env}.items() if v is not None
    }
    cluster["fabric"] = shape["fabric"]
    memory_gib = shape["sizing"].get("memory_gib")
    if memory_gib is not None:
        docker_args = cluster.get("container", {}).get("docker_run_args")
        if isinstance(docker_args, list):
            cluster["container"]["docker_run_args"] = [
                f"--memory={memory_gib}g" if arg.startswith("--memory=") else
                f"--memory-swap={memory_gib}g" if arg.startswith("--memory-swap=") else arg
                for arg in docker_args
            ]
    if isinstance(shape.get("fabric"), dict) and shape["fabric"].get("transport") == "oneshot-chain3":
        cluster["environment"].pop("NCCL_SWITCHLESS_BIDIRECTIONAL", None)
    if isinstance(shape.get("fabric"), dict) and shape["fabric"].get("transport") == "local":
        docker_args = cluster.get("container", {}).get("docker_run_args")
        if isinstance(docker_args, list):
            cluster["container"]["docker_run_args"] = [
                "--cpuset-cpus=5-9,15-19" if arg == "--cpuset-cpus=0-9,15-19" else arg
                for arg in docker_args if arg != "--device=/dev/infiniband:/dev/infiniband:rwm"
            ]
        for key in LOCAL_STRIP_FABRIC_KEYS:
            cluster["environment"].pop(key, None)
    cluster["host"] = _merge(recipe["host"], shape.get("host", {}))
    if "nodes_config" in shape:
        cluster["nodes_config"] = shape["nodes_config"]
    if "benchmark_reference" in shape:
        cluster["benchmark_reference"] = shape["benchmark_reference"]
    if "models" in recipe:
        _with_model_mounts(cluster)
    if "generation_defaults" in recipe:
        _with_generation_defaults(cluster)
    if "ultra" in shape:
        shape_lora = _normalize_ultra_to_lora(shape["ultra"], cluster.get("lora"))
        if shape_lora is None:
            cluster.pop("lora", None)
        else:
            cluster["lora"] = shape_lora
    elif "lora" in shape:
        shape_lora_raw = shape["lora"]
        if shape_lora_raw in (None, False):
            cluster.pop("lora", None)
        elif isinstance(shape_lora_raw, dict) and isinstance(cluster.get("lora"), dict):
            cluster["lora"] = _merge_lora_override(cluster["lora"], shape_lora_raw)
        else:
            cluster["lora"] = copy.deepcopy(shape_lora_raw)
    if "glp" in shape:
        if shape["glp"] in (None, False):
            cluster.pop("glp", None)
        elif isinstance(shape["glp"], dict) and isinstance(cluster.get("glp"), dict):
            cluster["glp"] = _merge(cluster["glp"], shape["glp"])
        else:
            cluster["glp"] = copy.deepcopy(shape["glp"])
    if cluster.get("glp"):
        _with_glp(cluster)
    if "lite" in cluster:
        _with_lite(cluster)
    _with_lora(cluster)
    _with_additional_config(
        cluster,
        dead_rows_tau=effective_tau,
        draft_quantization=effective_dq,
    )
    _with_kv_offload(cluster)
    return cluster


def is_overlay(cluster: dict) -> bool:
    return "extends" in cluster


def _set_serve_flag(args: list[str], flag: str, value: str) -> None:
    if flag in args:
        at = args.index(flag)
        if at + 1 < len(args) and not args[at + 1].startswith("--"):
            args[at + 1] = value


def _refresh_derived_capture_args(
    cluster: dict,
    *,
    drafts: int,
    explicit_options: dict[str, str],
) -> None:
    """Re-derive capture ladder and long-prefill threshold after an overlay changes
    ``drafts`` or ``sizing``, respecting flags the arm explicitly set in ``serve_options``."""
    args = list(cluster.get("serve_args", []))
    streams_raw = _argument(args, "--max-num-seqs")
    if streams_raw is None or not str(streams_raw).isdigit():
        return
    rows = decode_rows(int(streams_raw), drafts, cluster.get("usual_drafts"))
    if "--max-cudagraph-capture-size" not in explicit_options:
        _set_serve_flag(args, "--max-cudagraph-capture-size", str(rows))
    if "--compilation-config" not in explicit_options and "--compilation-config" in args:
        at = args.index("--compilation-config") + 1
        if at < len(args) and not args[at].startswith("--"):
            try:
                compilation = json.loads(args[at])
            except ValueError:
                compilation = None
            if isinstance(compilation, dict):
                if "cudagraph_capture_sizes" in compilation:
                    compilation["cudagraph_capture_sizes"] = capture_sizes(rows)
                if "max_cudagraph_capture_size" in compilation:
                    compilation["max_cudagraph_capture_size"] = rows
                args[at] = json.dumps(compilation, separators=(",", ":"))
    batched_raw = _argument(args, "--max-num-batched-tokens")
    if (
        "--long-prefill-token-threshold" not in explicit_options
        and batched_raw is not None
        and str(batched_raw).isdigit()
        and int(batched_raw) > rows
    ):
        _set_serve_flag(args, "--long-prefill-token-threshold", str(int(batched_raw) - rows))
    cluster["serve_args"] = args


def _validate_overlay_set_keys(sets: object) -> dict:
    if not isinstance(sets, dict):
        raise SystemExit("an arm overlay's set must be an object")
    unknown = sorted(set(sets) - OVERLAY_SET_KEYS)
    if unknown:
        hints = []
        for key in unknown:
            if key == "env":
                hints.append("env (did you mean environment?)")
            elif key == "cudagraph_mode":
                hints.append("cudagraph_mode (use serve_options on --compilation-config)")
            else:
                hints.append(key)
        raise SystemExit("an arm overlay's set does not support: " + ", ".join(hints))
    return sets


def _current_drafts(args: list[str]) -> int:
    raw = _argument(args, "--speculative-config")
    if not raw:
        return 0
    try:
        spec = json.loads(raw)
    except ValueError:
        return 0
    return int(spec.get("num_speculative_tokens", 0)) if isinstance(spec, dict) else 0


def overlay(arm: dict, base: dict) -> dict:
    """An experiment arm: ``base`` (the recipe at a shape, or another arm, already
    resolved) with ``set`` merged in, the values of the ``serve_options`` it changes, and
    the dotted paths of ``unset`` removed.

    ``serve_options`` maps a flag that ``serve_args`` passes once, with a value, to the
    arm's value, so an arm that changes one serving option still follows every other
    argument of its base (``set`` replaces a list whole).

    An arm is not production: it carries neither the recipe's shape nor its
    qualifying benchmark, so starting it needs no qualification and a bench names
    its own reference.
    """
    unknown = set(arm) - {"extends", "set", "serve_options", "add_serve_options", "unset", "notes"}
    if unknown:
        raise SystemExit("an arm overlay holds extends, set, serve_options, add_serve_options, unset and notes; not "
                         + ", ".join(sorted(unknown)))
    sets = _validate_overlay_set_keys(arm.get("set", {}))
    if "ultra" in sets and "lora" in sets:
        raise SystemExit("an arm overlay's set cannot set both ultra and lora; ultra is a preset for lora")
    _forbid_handwritten_lora(sets.get("environment", {}), sets.get("container", {}).get("mounts", []))
    base_tau = _existing_dead_rows_tau(base.get("serve_args", []))
    base_dq = _existing_draft_quantization(base.get("serve_args", []))
    had_managed_additional = (
        _has_typed_features(base) or base_tau is not None or base_dq is not None
    )
    had_managed_kv_offload = "kv_offload" in base
    cluster = _merge(base, sets)
    if isinstance(base.get("lite"), dict) and isinstance(sets.get("lite"), dict):
        cluster["lite"] = _merge_lite_dict(base["lite"], sets["lite"])
    for flag, value in arm.get("serve_options", {}).items():
        args = cluster["serve_args"]
        if args.count(flag) != 1 or args.index(flag) + 1 == len(args) or args[args.index(flag) + 1].startswith("--"):
            raise SystemExit(f"the arm sets {flag}, which its base's serve_args do not pass once with a value")
        if not isinstance(value, str):
            raise SystemExit(f"the arm sets {flag} to {value!r}: serve_args values are strings")
        args[args.index(flag) + 1] = value
    for flag, value in arm.get("add_serve_options", {}).items():
        args = cluster["serve_args"]
        if not isinstance(flag, str) or not flag.startswith("--"):
            raise SystemExit(f"the arm adds {flag!r}: add_serve_options keys must be --flags")
        if flag in args:
            raise SystemExit(f"the arm adds {flag}, which its base's serve_args already pass (use serve_options)")
        if not isinstance(value, str):
            raise SystemExit(f"the arm adds {flag} to {value!r}: serve_args values are strings")
        args.extend([flag, value])
    serve_options = arm.get("serve_options", {})
    refresh_capture_drafts: int | None = None
    if "sizing" in sets:
        sizing = cluster.pop("sizing")
        if not isinstance(sizing, dict):
            raise SystemExit("set.sizing must be an object")
        bad_sizing = sorted(set(sizing) - OVERLAY_SIZING_KEYS)
        if bad_sizing:
            raise SystemExit(f"set.sizing has unsupported keys: {', '.join(bad_sizing)}")
        if "engram_on_disk" in sizing and "engram_on_disk" not in sets:
            _with_engram_on_disk(cluster, sizing["engram_on_disk"])
        if "memory_gib" in sizing and sizing["memory_gib"] is not None:
            docker_args = cluster.get("container", {}).get("docker_run_args")
            if isinstance(docker_args, list):
                mg = sizing["memory_gib"]
                cluster["container"]["docker_run_args"] = [
                    f"--memory={mg}g" if arg.startswith("--memory=") else
                    f"--memory-swap={mg}g" if arg.startswith("--memory-swap=") else arg
                    for arg in docker_args
                ]
        if "serve_args" not in sets:
            args = list(cluster.get("serve_args", []))
            for key, flag in _SIZING_FLAGS.items():
                if key in sizing and flag not in serve_options:
                    _set_serve_flag(args, flag, str(sizing[key]))
            if (
                "renderer_num_workers" in sizing
                and "--renderer-num-workers" not in serve_options
            ):
                if "max_num_seqs" in sizing:
                    seqs = int(sizing["max_num_seqs"])
                elif "--max-num-seqs" in args:
                    seqs = int(args[args.index("--max-num-seqs") + 1])
                else:
                    seqs = 4
                resolved_rw = _renderer_num_workers(
                    {
                        "max_num_seqs": seqs,
                        "renderer_num_workers": sizing["renderer_num_workers"],
                    }
                )
                _set_serve_flag(args, "--renderer-num-workers", str(resolved_rw))
            cluster["serve_args"] = args
            if "max_num_seqs" in sizing or "max_num_batched_tokens" in sizing:
                refresh_capture_drafts = _current_drafts(args)
    if "drafts" in sets:
        drafts_val = cluster.pop("drafts")
        if not _is_int(drafts_val) or drafts_val < 0:
            raise SystemExit(f"set.drafts must be a non-negative integer, got {drafts_val!r}")
        spec_set = sets.get("speculative")
        if spec_set is False and drafts_val > 0:
            raise SystemExit("set.drafts conflicts with set.speculative=false")
        if isinstance(spec_set, dict) and "num_speculative_tokens" in spec_set:
            if spec_set["num_speculative_tokens"] != drafts_val:
                raise SystemExit(
                    f"set.drafts ({drafts_val}) conflicts with set.speculative.num_speculative_tokens "
                    f"({spec_set['num_speculative_tokens']})"
                )
        if drafts_val == 0:
            if not isinstance(spec_set, dict):
                _with_speculative(cluster, {"speculative": False})
        else:
            if "--speculative-config" not in cluster.get("serve_args", []):
                raise SystemExit("set.drafts requires --speculative-config in the base serve_args")
            _with_speculative(cluster, {"speculative": {"num_speculative_tokens": drafts_val}})
        if "serve_args" not in sets:
            refresh_capture_drafts = drafts_val
    elif "usual_drafts" in sets and "serve_args" not in sets:
        refresh_capture_drafts = _current_drafts(cluster.get("serve_args", []))
    if "sink" in sets and sets["sink"] is None:
        cluster.pop("sink", None)
    if "kv_offload" in sets and sets["kv_offload"] in (None, False):
        cluster.pop("kv_offload", None)
    if "lite" in sets and sets["lite"] in (None, False):
        cluster.pop("lite", None)
    if "sparse_kv_pool" in sets and sets["sparse_kv_pool"] in (None, False):
        cluster.pop("sparse_kv_pool", None)
    if "ultra" in sets:
        raw_ultra = cluster.pop("ultra", None)
        norm_lora = _normalize_ultra_to_lora(raw_ultra, base.get("lora"))
        if norm_lora is None:
            cluster.pop("lora", None)
        else:
            cluster["lora"] = norm_lora
    elif "lora" in sets:
        if sets["lora"] in (None, False):
            cluster.pop("lora", None)
        elif isinstance(sets["lora"], dict) and isinstance(base.get("lora"), dict):
            cluster["lora"] = _merge_lora_override(base["lora"], sets["lora"])
    if "models" in cluster and ("model" in sets or "mounts" in sets.get("container", {})):
        # The arm serves its model (another of the recipe's, or the one it extends)
        # whatever mounts it lists: a mount list replaces the base's, which held the
        # model's mounts.
        _with_model_mounts(cluster)
    if "generation_defaults" in arm.get("set", {}):
        _with_generation_defaults(cluster)
    if "engram_on_disk" in sets:
        _with_engram_on_disk(cluster, cluster.pop("engram_on_disk"))
    overlay_tau: object = _KEEP_TAU
    overlay_dq: object = _KEEP_DRAFT_QUANT
    if "speculative" in sets:
        overlay_tau, overlay_dq = _with_speculative(
            cluster, {"speculative": cluster.pop("speculative")}
        )
        if sets["speculative"] is False and refresh_capture_drafts is not None:
            refresh_capture_drafts = 0
    elif "serve_args" in sets and "--speculative-config" in cluster.get("serve_args", []):
        if base_tau is not None:
            overlay_tau = base_tau
        if base_dq is not None:
            overlay_dq = base_dq
    if refresh_capture_drafts is not None and "serve_args" not in sets:
        _refresh_derived_capture_args(
            cluster,
            drafts=refresh_capture_drafts,
            explicit_options=serve_options,
        )
    for dotted in arm.get("unset", []):
        effective_dotted = dotted
        if dotted == "ultra" and "ultra" not in cluster and "lora" in cluster:
            effective_dotted = "lora"
        elif dotted.startswith("ultra.") and "ultra" not in cluster and "lora" in cluster:
            effective_dotted = "lora." + dotted[len("ultra."):]
        parts = effective_dotted.split(".")
        node = cluster
        last = parts[-1]
        for idx, part in enumerate(parts[:-1]):
            if not isinstance(node, dict):
                node = {}
                break
            rest = ".".join(parts[idx:])
            if rest in node:
                last = rest
                break
            node = node.get(part, {})
        if not isinstance(node, dict) or last not in node:
            raise SystemExit(f"the arm unsets {dotted}, which its base does not set")
        del node[last]
    for key in ("shape", "benchmark_reference"):
        cluster.pop(key, None)
    if "notes" in arm:
        cluster["notes"] = arm["notes"]
    else:
        cluster.pop("notes", None)
    if (cluster.get("fabric", {}).get("topology") == "switched"
            and base.get("fabric", {}).get("topology") != "switched"):
        _apply_switched_direct_env(cluster, sets.get("environment", {}), arm.get("unset", ()))
    if cluster.get("fabric", {}).get("transport") == "oneshot-chain3":
        if "NCCL_SWITCHLESS_BIDIRECTIONAL" not in sets.get("environment", {}):
            cluster.get("environment", {}).pop("NCCL_SWITCHLESS_BIDIRECTIONAL", None)
    if cluster.get("fabric", {}).get("transport") == "nccl-socket":
        env = cluster.get("environment", {})
        for key in list(env):
            if key.startswith(("SPARKNET_ROCE_", "NCCL_IB_")) or key in SWITCHED_STRIP_RING_KEYS:
                env.pop(key, None)
        env["NCCL_IB_DISABLE"] = "1"
        env["NCCL_NET"] = "Socket"
        if "--disable-custom-all-reduce" not in cluster["serve_args"]:
            cluster["serve_args"] = [*cluster["serve_args"], "--disable-custom-all-reduce"]
    # Strip previous rendered model aliases and mounts first, then render the
    # active blocks in canonical order: [stock, (glp), (lite), (lora/ultra)].
    if base.get("glp"):
        _strip_previous_glp(cluster, base.get("glp"))
    if "lite" in base:
        _strip_previous_lite(cluster, base.get("lite"))
    if base.get("lora"):
        _strip_previous_lora(cluster, base.get("lora"))
    if base.get("glp") or cluster.get("glp"):
        _with_glp(cluster)
    if "lite" in base or "lite" in cluster:
        _with_lite(cluster)
    if base.get("lora") or cluster.get("lora"):
        _with_lora(cluster)
    if (
        had_managed_additional
        or _has_typed_features(cluster)
        or overlay_tau is not _KEEP_TAU
        or overlay_dq is not _KEEP_DRAFT_QUANT
    ):
        _with_additional_config(
            cluster,
            dead_rows_tau=overlay_tau,
            draft_quantization=overlay_dq,
            had_managed_additional=had_managed_additional,
        )
    if had_managed_kv_offload or "kv_offload" in cluster or "kv_offload" in sets:
        _with_kv_offload(cluster, had_managed_kv_offload=had_managed_kv_offload)
    return cluster


def site_file(root: Path) -> dict:
    """``config/site.json``, the git-ignored file of what is true of this site only: the
    ``shape`` it is cabled as and, under ``set``, the few recipe values that name the
    site (``SITE_SETTINGS``). An absent file is an empty one."""
    path = root / SITE_FILE
    if not path.is_file():
        return {}
    try:
        site = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise SystemExit(f"invalid JSON in {SITE_FILE}: {error}") from error
    allowed = ", ".join(
        f"{section}.{key}" for section, keys in SITE_SETTINGS.items() for key in keys)
    if not isinstance(site, dict) or set(site) - {"shape", "set"}:
        raise SystemExit(f"{SITE_FILE} holds shape and set; set may name {allowed}")
    settings = site.get("set", {})
    if not isinstance(settings, dict):
        raise SystemExit(f"{SITE_FILE}: set is an object; it may name {allowed}")
    for section, values in settings.items():
        if section not in SITE_SETTINGS or not isinstance(values, dict):
            raise SystemExit(f"{SITE_FILE}: set.{section} is not a site setting; set may name {allowed}")
        for key, value in values.items():
            if key not in SITE_SETTINGS[section]:
                raise SystemExit(
                    f"{SITE_FILE}: set.{section}.{key} is not a site setting; set may name {allowed}. "
                    "Any other change to the recipe is a commit (docs/setup.md, Carrying a site change of your own)")
            if (section, key) in SITE_SWITCHES:
                if not isinstance(value, bool):
                    raise SystemExit(f"{SITE_FILE}: set.{section}.{key} must be true or false")
            elif section == "ced" and key == "replay_window":
                if not _is_int(value) or value < CED_REPLAY_WINDOW_MIN:
                    raise SystemExit(
                        f"{SITE_FILE}: set.ced.replay_window must be an integer >= {CED_REPLAY_WINDOW_MIN} "
                        f"(got {value!r})"
                    )
            elif (section, key) == ("server", "api_key"):
                # The message leaves the value out: it is a secret.
                if not isinstance(value, str) or not re.fullmatch(r"[!-~]*", value):
                    raise SystemExit(f"{SITE_FILE}: set.server.api_key must be a string of printable ASCII "
                                     "characters without spaces, or empty to accept any key")
            elif not isinstance(value, str) or not value:
                raise SystemExit(f"{SITE_FILE}: set.{section}.{key} must be a non-empty string")
            if section == "environment" and key == PROMPT_REPLAY_ENV:
                problem = ced_replay_window_problem(value)
                if problem:
                    raise SystemExit(f"{SITE_FILE}: set.{problem}")
            if section == "environment" and key == MEDIA_DECODE_BYTES_ENV:
                problem = media_decode_bytes_problem(value)
                if problem:
                    raise SystemExit(f"{SITE_FILE}: set.{problem}")
    if "ced" in settings and PROMPT_REPLAY_ENV in settings.get("environment", {}):
        raise SystemExit(
            f"{SITE_FILE}: set.ced conflicts with legacy set.environment.{PROMPT_REPLAY_ENV}; set ced only"
        )
    return site


def site_shape(root: Path) -> str | None:
    """The shape this site is cabled as (``config/site.json``), or None."""
    return site_file(root).get("shape")


def site_settings(root: Path) -> dict:
    """The recipe values this site names for itself (``set`` of ``config/site.json``).
    The API key is not one: a configuration is printed, hashed and recorded."""
    return {section: values for section, values in site_file(root).get("set", {}).items() if section != "server"}


def site_api_key(root: Path) -> str:
    """The key clients must send (``set.server.api_key`` of ``config/site.json``), or ""
    when the server accepts any key and none."""
    return site_file(root).get("set", {}).get("server", {}).get("api_key", "")


def with_site_settings(cluster: dict, settings: dict) -> dict:
    """``cluster`` with the site's own values in place of the recipe's. They name the
    site, including the management interfaces, serving paths, fan control and
    the optional prompt replay override."""
    if not settings:
        return cluster
    merged = _merge(cluster, settings)
    if (
        "ced" in merged
        and isinstance(merged.get("environment"), dict)
        and PROMPT_REPLAY_ENV in merged["environment"]
        and "ced" not in settings
    ):
        raw = merged["environment"].pop(PROMPT_REPLAY_ENV)
        problem = ced_replay_window_problem(raw)
        if problem:
            raise SystemExit(f"{SITE_FILE}: set.{problem}")
        merged["ced"] = {**merged["ced"], "replay_window": int(raw)}
    if "ced" in settings or "ced" in merged or _has_typed_features(merged):
        _with_additional_config(merged)
    return merged


def chosen_shape(recipe: dict, root: Path, override: str | None = None) -> str | None:
    """The shape to resolve ``recipe`` at: ``override`` (``--shape``), else the one this
    site is cabled as (``config/site.json``), else the recipe's ``default_shape``."""
    return override or site_shape(root) or recipe.get("default_shape")
