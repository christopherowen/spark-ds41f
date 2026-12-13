# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CED row packing and batch metadata; no model computation lives here."""

from __future__ import annotations

import os
from bisect import bisect_left
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import torch

from spark_ds41.cluster_features import get_additional_config
from spark_ds41.tilelang import ced as ced_kernels
from spark_ds41.tilelang import columns, prepare

if TYPE_CHECKING:
    from .sp_prefill import SPRows
    from .sparse_mla import DeepseekV41Metadata

# Graph dispatch and prompt replay are independent contracts. In particular,
# raising the replay budget must not change which queries can use a graph.
CED_CUDAGRAPH_QUERY_LEN = 128
MIN_PROMPT_REPLAY_TOKENS = 128


@dataclass(frozen=True, slots=True)
class PromptReplay:
    """Prompt tokens the decoder needs to rebuild before generation."""

    standard_tokens: int
    loop_tokens: int

    @property
    def prefix_reserve(self) -> int:
        # Prefix lookup has one cap for all requests, including drafts.
        return max(self.standard_tokens, self.loop_tokens)

    @staticmethod
    def _parse_token_count(
        name: str, raw_val: Any, default: int, *, optional: bool = False
    ) -> int:
        if raw_val is None:
            return default
        if isinstance(raw_val, int) and not isinstance(raw_val, bool):
            if raw_val < 0:
                raise ValueError(f"{name}={raw_val!r} must be a decimal token count")
            return raw_val
        raw = str(raw_val).strip()
        if optional and not raw:
            return default
        try:
            value = int(raw)
        except ValueError:
            value = -1
        if not raw.isascii() or not raw.isdecimal() or value < 0:
            raise ValueError(f"{name}={raw!r} must be a decimal token count")
        return value

    @classmethod
    def from_environment(cls) -> PromptReplay:
        standard = cls._parse_token_count(
            "VLLM_DS41_CED_REPLAY_WINDOW",
            os.environ.get(
                "VLLM_DS41_CED_REPLAY_WINDOW", str(MIN_PROMPT_REPLAY_TOKENS)
            ),
            MIN_PROMPT_REPLAY_TOKENS,
        )
        if standard < MIN_PROMPT_REPLAY_TOKENS:
            raise ValueError(
                f"VLLM_DS41_CED_REPLAY_WINDOW={standard} leaves too little "
                f"prompt history, expected at least {MIN_PROMPT_REPLAY_TOKENS} tokens"
            )
        loop = cls._parse_token_count(
            "VLLM_DS41_LOOP_CED_REPLAY_WINDOW",
            os.environ.get("VLLM_DS41_LOOP_CED_REPLAY_WINDOW", ""),
            standard,
            optional=True,
        )
        return cls(standard, max(standard, loop))

    @classmethod
    def from_vllm_config(cls, vllm_config: Any = None) -> PromptReplay:
        add_cfg = get_additional_config(vllm_config)
        ced_cfg = add_cfg.get("ced")
        if isinstance(ced_cfg, Mapping) and ced_cfg.get("replay_window") is not None:
            standard = cls._parse_token_count(
                "ced.replay_window",
                ced_cfg["replay_window"],
                MIN_PROMPT_REPLAY_TOKENS,
            )
            if standard < MIN_PROMPT_REPLAY_TOKENS:
                raise ValueError(
                    f"ced.replay_window={standard} leaves too little "
                    f"prompt history, expected at least {MIN_PROMPT_REPLAY_TOKENS} tokens"
                )
            loop_raw = ced_cfg.get("loop_replay_window")
            if loop_raw is None:
                loop_cfg = add_cfg.get("loop")
                if isinstance(loop_cfg, Mapping):
                    loop_raw = loop_cfg.get("ced_replay_window")
            if loop_raw is not None:
                loop = cls._parse_token_count(
                    "ced.loop_replay_window", loop_raw, standard, optional=True
                )
            else:
                loop = cls._parse_token_count(
                    "VLLM_DS41_LOOP_CED_REPLAY_WINDOW",
                    os.environ.get("VLLM_DS41_LOOP_CED_REPLAY_WINDOW", ""),
                    standard,
                    optional=True,
                )
            return cls(standard, max(standard, loop))
        if PROMPT_REPLAY is not _INITIAL_PROMPT_REPLAY:
            return PROMPT_REPLAY
        return cls.from_environment()


_INITIAL_PROMPT_REPLAY = PROMPT_REPLAY = PromptReplay.from_environment()
_CONFIGURED_FROM_VLLM_CONFIG: bool = False


def configure_from_vllm_config(vllm_config: Any) -> PromptReplay:
    """Update ``PROMPT_REPLAY`` when ``vllm_config.additional_config`` specifies ``ced``."""
    global PROMPT_REPLAY, _INITIAL_PROMPT_REPLAY, _CONFIGURED_FROM_VLLM_CONFIG
    add_cfg = get_additional_config(vllm_config)
    ced_cfg = add_cfg.get("ced")
    if isinstance(ced_cfg, Mapping) and ced_cfg.get("replay_window") is not None:
        PROMPT_REPLAY = PromptReplay.from_vllm_config(vllm_config)
        _CONFIGURED_FROM_VLLM_CONFIG = True
    elif _CONFIGURED_FROM_VLLM_CONFIG:
        _INITIAL_PROMPT_REPLAY = PROMPT_REPLAY = PromptReplay.from_environment()
        _CONFIGURED_FROM_VLLM_CONFIG = False
    return PROMPT_REPLAY


# The kept-row limit of a request that keeps every row (prompt logprobs, capture).
KEEP_ALL = 2**31 - 1


def ced_decoder_start(hf_config: Any) -> int | None:
    """Find the full-resolution KV source following the compressed encoder."""
    ratios = getattr(hf_config, "compress_ratios", ())
    layers = getattr(hf_config, "num_hidden_layers", len(ratios))
    for source in sorted(getattr(hf_config, "kv_source_layer_ids", ())):
        if (
            0 < source < min(layers, len(ratios))
            and ratios[source] == 1
            and any(ratio > 1 for ratio in ratios[:source])
        ):
            return source
    return None


def gather_rows(source: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Gather first-axis rows, zeroing invalid indices (including graph padding)."""
    output = source.new_empty((indices.numel(), *source.shape[1:]))
    if output.numel():
        ced_kernels.copy_rows(source, indices, output, scatter=False)
    return output


def gather_sp_rows(
    sp: SPRows, indices: torch.Tensor, *sources: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    """Select global rows from local SP carries without gathering the full carry.

    Each rank contributes one slot per selected row; only its owning rank fills
    the slot. After a grouped gather, integer selection reads that owner's slot.
    No floating-point reduction is introduced, including for signed zero and NaN.
    """
    from .sp_prefill import SPRows

    for source in sources:
        if source.shape[0] != sp.local_rows:
            raise ValueError(
                f"CED SP gather expects {sp.local_rows} rows, got {source.shape}"
            )
    if not indices.numel():
        return tuple(source[:0] for source in sources)
    local = torch.empty_like(indices)
    merged = torch.empty_like(indices)
    ced_kernels.sp_indices_kernel()(
        indices, local, merged, sp.start, sp.local_rows, sp.num_tokens
    )
    selected = tuple(gather_rows(source, local) for source in sources)
    compact = SPRows(indices.numel() * sp.world_size, sp.world_size, sp.rank)
    gathered = compact.gather_many(*selected)
    return tuple(gather_rows(source, merged) for source in gathered)


def scatter_rows(
    source: torch.Tensor, indices: torch.Tensor, full_rows: int
) -> torch.Tensor:
    """Restore the full-row ABI; discarded rows are always zero."""
    output = columns.zero_(source.new_empty((full_rows, *source.shape[1:])))
    if source.numel():
        ced_kernels.copy_rows(source, indices, output, scatter=True)
    return output


@dataclass(frozen=True)
class CEDPlan:
    """CPU scheduling bounds; GPU starts remain authoritative for actual rows."""

    capacity: int
    num_tokens: int
    max_query_len: int
    keep_full: tuple[bool, ...]


def plan_ced(
    query_lengths,
    keep_full,
    capacities: tuple[int, ...],
    limits=None,
    req_windows=None,
) -> CEDPlan | None:
    """The CPU bounds of a step's decoder rows: each request's last replay window of
    rows (or its per-request ``req_windows[i]``), or every row where ``keep_full``.
    ``limits`` (``replay_rows``) lowers a request's kept rows further, or expands
    them while recovering accepted outputs after preemption. None when every
    request keeps all its rows; ``max_query_len`` keeps at least the window bound,
    so short limited chunks retain their original decoder mode."""
    bounds = tuple(
        int(q)
        if full
        else min(
            int(q),
            max(
                PROMPT_REPLAY.standard_tokens if req_windows is None else int(req_windows[i]),
                int(limits[i]) if limits is not None else 0,
            ),
        )
        for i, (q, full) in enumerate(zip(query_lengths, keep_full))
    )
    kept = (
        bounds
        if limits is None
        else tuple(min(b, int(limit)) for b, limit in zip(bounds, limits))
    )
    if all(k == int(q) for k, q in zip(kept, query_lengths)):
        return None
    count = sum(kept)
    return CEDPlan(
        capacities[bisect_left(capacities, count)],
        count,
        max(bounds, default=0),
        tuple(keep_full),
    )


def replay_rows(
    query_lengths,
    computed,
    prefill_lens,
    prefix_start,
    keep_full,
    prompt_lens=None,
    req_windows=None,
) -> tuple[list[int], list[int]]:
    """Each request's replay floor and kept-row limit, anchored at its prompt end.

    The decoder replays the configured tail of the prompt. A prefilling
    request starts replay at the prompt end minus its replay length, or
    its prefix start where that is later (the decoder has no rows
    before it), and every chunk of the prompt keeps exactly its rows from the floor
    on. A chunk that ends at or before the floor keeps one row, its last, whose
    logits the runner discards (a chunked prefill samples no token); the requests
    kernel replays that row from itself. Wherever the prompt's chunks end, each
    replayed row then sees the same decoder rows, and the drafter, whose context
    rows are the kept rows, the same context. ``prefill_len`` includes accepted
    outputs after preemption; ``prompt_lens`` preserves the original prompt end.
    Recovery must replay every generated row after that original floor: bounding
    recovery to the final window would change the earlier rows that deeper
    decoder layers consume.

    A decoding request keeps up to one replay window of rows from its prefix start: its
    rows lie past the prompt's floor, whose window no longer reaches it. A
    ``keep_full`` request (prompt logprobs) keeps every row from its prefix start.
    """
    floors, limits = [], []
    for i, (q, start, total, prefix, full) in enumerate(
        zip(query_lengths, computed, prefill_lens, prefix_start, keep_full)
    ):
        start, total, prefix = int(start), int(total), int(prefix)
        prompt_end = total if prompt_lens is None else int(prompt_lens[i])
        win = PROMPT_REPLAY.standard_tokens if req_windows is None else int(req_windows[i])
        if full:
            floors.append(prefix)
            limits.append(KEEP_ALL)
        elif start < total:
            floor = max(prefix, prompt_end - win)
            floors.append(floor)
            limit = max(start + int(q) - floor, 1)
            limits.append(limit if prompt_end < total else min(limit, win))
        else:
            floors.append(prefix)
            limits.append(win)
    return floors, limits


class CEDState:
    """Stable per-model staging buffers shared by dummy, capture, and runtime."""

    _STAGE_RING_SIZE = 4

    def __init__(
        self, max_requests: int, max_tokens: int, capacities: tuple[int, ...], device
    ):
        self.capacities = capacities
        self.max_requests = max_requests
        self.indices = torch.empty(max_tokens, dtype=torch.int64, device=device)
        self.starts = torch.empty(max_requests + 1, dtype=torch.int32, device=device)
        self.request_positions = torch.empty(
            max_requests, dtype=torch.int64, device=device
        )
        self.replay_start = torch.empty_like(self.request_positions)
        self.counts = torch.empty(2, dtype=torch.int32, device=device)
        self.limits = torch.empty(max_requests, dtype=torch.int32, device=device)
        self.floors = torch.empty_like(self.request_positions)
        self.plan: CEDPlan | None = None
        self.encoder_only: bool = False
        pin = self.indices.device.type == "cuda"
        self._limits_host_ring = tuple(
            torch.empty(max_requests, dtype=torch.int32, device="cpu", pin_memory=pin)
            for _ in range(self._STAGE_RING_SIZE)
        )
        self._floors_host_ring = tuple(
            torch.empty(max_requests, dtype=torch.int64, device="cpu", pin_memory=pin)
            for _ in range(self._STAGE_RING_SIZE)
        )
        self._limits_host_np = tuple(t.numpy() for t in self._limits_host_ring)
        self._floors_host_np = tuple(t.numpy() for t in self._floors_host_ring)
        self._stage_ring_idx = 0
        self._staged_floors: list[int | None] = [None] * max_requests

    def warmup(
        self, hidden_size: int, hc_mult: int, *, pipeline: bool, sink_columns: bool
    ) -> None:
        """Resolve the row mapping before graph capture, and declare the metadata
        kernels and the packing layouts the deployment launches for preparation
        (compiled before memory profiling); ``pipeline``: pipeline parallel, whose
        stages also scatter the pre-mix; ``sink_columns``: the model keeps the
        attention-sink detector's columns, which a compacted decoder scatters back
        to every row in the pre-mix's layout.
        """
        device = self.indices.device
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("CED packing must be warmed before graph capture")
        if self.indices.numel() <= CED_CUDAGRAPH_QUERY_LEN:
            return
        count = CED_CUDAGRAPH_QUERY_LEN + 1
        starts = torch.tensor([0, count], dtype=torch.int32, device=device)
        seq = torch.tensor([count], dtype=torch.int32, device=device)
        rows, streams, mixes = (hidden_size,), (hc_mult, hidden_size), (hc_mult,)
        copies = (
            # Gathered: the decoder boundary's rows, mixes, positions and token
            # ids, the decoder's attention metadata, the step's padding mask and
            # the drafter's context rows, positions and slots.
            (torch.int32, (), False),
            (torch.int64, (), False),
            (torch.bool, (), False),
            (torch.bfloat16, rows, False),
            (torch.bfloat16, streams, False),
            (torch.float32, mixes, False),
            (torch.float32, (hc_mult, hc_mult), False),
            # Scattered back to every row: hidden states (collapsed, or the MTP
            # buffer's streams or a pipeline stage's), and a stage's pre-mix or the
            # sink detector's columns (both [tokens, hc_mult] float32).
            (torch.bfloat16, rows, True),
            (torch.bfloat16, streams, True),
            *(((torch.float32, mixes, True),) if pipeline or sink_columns else ()),
        )

        def warm_metadata():
            self.stage(starts, seq, [count], [False], [0], [CED_CUDAGRAPH_QUERY_LEN])
            self.plan = None
            self.encoder_only = False
            self.replay_start.zero_()

        prepare.declare(
            lambda: [
                prepare.call(ced_kernels.indices_kernel, self.max_requests),
                prepare.call(ced_kernels.sp_indices_kernel),
                prepare.call(ced_kernels.token_metadata_kernel),
                prepare.call(ced_kernels.routing_mask_kernel),
                prepare.call(ced_kernels.slots_kernel),
                prepare.call(columns.zero_packs_kernel),
                # Packed rows of each layout. A source view of wider rows would
                # stop its first CED step with KernelNotPreparedError.
                *(
                    prepare.call(
                        ced_kernels.copy_rows_kernel,
                        *ced_kernels.packed_copy_rows_key(
                            str(dtype).removeprefix("torch."), tail, scatter
                        ),
                    )
                    for dtype, tail, scatter in copies
                ),
                # Unchanged rows, then a compaction of one request and of several.
                *(
                    prepare.call(
                        ced_kernels.requests_kernel, self.max_requests, compact, single
                    )
                    for compact, single in ((False, False), (True, True), (True, False))
                ),
            ],
            warm=warm_metadata,
        )

    def stage(
        self,
        starts: torch.Tensor,
        seq: torch.Tensor,
        query_lengths,
        keep_full,
        floors,
        limits=None,
        req_windows=None,
    ) -> None:
        """``floors``: each request's replay floor; ``limits``: optional per-request
        kept-row limits (both from ``replay_rows``)."""
        nr = len(query_lengths)
        self.plan = plan_ced(
            query_lengths, keep_full, self.capacities, limits, req_windows=req_windows
        )
        # Rotate through preallocated pinned host buffers so async H2D transfers
        # never allocate per-step pinned host tensors or race the previous step.
        # A request keeps at most its limit of rows: all of them, the window, or
        # the rows from its replay floor on.
        if nr > 0:
            ring_slot = self._stage_ring_idx % self._STAGE_RING_SIZE
            self._stage_ring_idx += 1
            limits_host = self._limits_host_ring[ring_slot][:nr]
            floors_host = self._floors_host_ring[ring_slot][:nr]
            self._limits_host_np[ring_slot][:nr] = [
                KEEP_ALL
                if full
                else (
                    (PROMPT_REPLAY.standard_tokens if req_windows is None else int(req_windows[i]))
                    if limits is None
                    else limits[i]
                )
                for i, full in enumerate(keep_full)
            ]
            floors_list = [int(f) for f in floors[:nr]]
            self._floors_host_np[ring_slot][:nr] = floors_list
            self.limits[:nr].copy_(limits_host, non_blocking=True)
            self.floors[:nr].copy_(floors_host, non_blocking=True)
            self._staged_floors[:nr] = floors_list
        ced_kernels.requests(
            starts,
            seq,
            self.limits,
            self.floors,
            self.starts,
            self.request_positions,
            self.replay_start,
            self.counts,
            nr,
            compact=self.plan is not None,
        )
        if self.plan is not None:
            ced_kernels.indices(
                starts,
                self.starts,
                self.indices[: self.plan.capacity],
                nr,
                self.plan.num_tokens,
            )

    def stage_floors(self, floors) -> None:
        """Stage per-request replay floors for non-compacting FULL CUDA graph replay."""
        self.plan = None
        nr = len(floors)
        if nr == 0:
            return
        floors_list = [int(f) for f in floors]
        if self._staged_floors[:nr] == floors_list:
            return
        ring_slot = self._stage_ring_idx % self._STAGE_RING_SIZE
        self._stage_ring_idx += 1
        floors_host = self._floors_host_ring[ring_slot][:nr]
        self._floors_host_np[ring_slot][:nr] = floors_list
        self.floors[:nr].copy_(floors_host, non_blocking=True)
        self._staged_floors[:nr] = floors_list

    def prepare_cudagraph_replay(
        self, starts: torch.Tensor, seq: torch.Tensor, num_reqs: int
    ) -> None:
        """Refresh request positions and SWA replay starts inside a FULL CUDA graph."""
        ced_kernels.requests(
            starts,
            seq,
            self.limits,
            self.floors,
            self.starts,
            self.request_positions,
            self.replay_start,
            self.counts,
            num_reqs,
            compact=False,
        )

    def get_indices(self) -> torch.Tensor | None:
        return None if self.plan is None else self.indices[: self.plan.num_tokens]

    def decoder_metadata(
        self, metadata: DeepseekV41Metadata
    ) -> DeepseekV41Metadata:
        plan = self.plan
        assert plan is not None
        indices = self.indices[: plan.num_tokens]
        # The native metadata's sentinels at invalid rows: -1, and 0 lengths.
        positions, reqs, slots, lengths = ced_kernels.token_metadata(
            indices,
            metadata.positions,
            metadata.req_id_per_token,
            metadata.slot_mapping,
            metadata.cache_lengths,
        )
        return replace(
            metadata,
            num_actual_tokens=plan.num_tokens,
            max_query_len=plan.max_query_len,
            query_start_loc=self.starts,
            request_positions=self.request_positions,
            live_counts=self.counts,
            positions=positions,
            req_id_per_token=reqs,
            slot_mapping=slots,
            cache_lengths=lengths,
            is_decode=plan.max_query_len <= 1,
            decoder=None,
            swa_replay_start=self.replay_start,
        )
