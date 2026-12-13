# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CED row packing and batch metadata; no model computation lives here."""

from __future__ import annotations

import os
from bisect import bisect_left
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import torch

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

    @classmethod
    def from_environment(cls) -> PromptReplay:
        def tokens(name: str, default: int, *, optional: bool = False) -> int:
            raw = os.environ.get(name, str(default)).strip()
            if optional and not raw:
                return default
            try:
                value = int(raw)
            except ValueError:
                value = -1
            if not raw.isascii() or not raw.isdecimal() or value < 0:
                raise ValueError(f"{name}={raw!r} must be a decimal token count")
            return value

        standard = tokens("VLLM_DS41_CED_REPLAY_WINDOW", MIN_PROMPT_REPLAY_TOKENS)
        if standard < MIN_PROMPT_REPLAY_TOKENS:
            raise ValueError(
                f"VLLM_DS41_CED_REPLAY_WINDOW={standard} leaves too little "
                f"prompt history, expected at least {MIN_PROMPT_REPLAY_TOKENS} tokens"
            )
        loop = tokens("VLLM_DS41_LOOP_CED_REPLAY_WINDOW", standard, optional=True)
        return cls(standard, max(standard, loop))


PROMPT_REPLAY = PromptReplay.from_environment()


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
        pack_single=False,
    ) -> None:
        """``floors``: each request's replay floor; ``limits``: optional per-request
        kept-row limits (both from ``replay_rows``)."""
        nr = len(query_lengths)
        self.plan = plan_ced(
            query_lengths, keep_full, self.capacities, limits, req_windows=req_windows
        )
        if pack_single and self.plan is None:
            count = int(query_lengths[0])
            self.plan = CEDPlan(
                self.capacities[bisect_left(self.capacities, count)],
                count, count, (False,),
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


def last_group_rows(config, models, replay_tokens):
    """Minimum live suffix at the final index source of a full decoder.

    Only narrow the qualified 1017 model with full history. A smaller
    final chunk cannot drop any rows before the last index group.
    Resolve this once per worker, outside scheduling and graph replay.
    """
    if not models:
        return None
    start = models[0].ced_decoder_start
    end = config.num_hidden_layers
    window = config.sliding_window
    if (start, end, window) != (20, 40, 128):
        return None
    if replay_tokens != (end - start) * window or any(
        m.start_layer != 0 or m.end_layer != end or m.ced_decoder_start != start
        for m in models
    ):
        return None
    last = max((i for i in config.index_source_layer_ids if start <= i < end), default=start)
    return (end - last) * window


def can_ring_tail(sp, total, selected):
    """A contiguous, unpadded suffix owned entirely by the last TP4 rank.

    The opposite shard travels in two equal halves via the neighbours.
    An incomplete shard or a split source needs the general gather.
    """
    return (
        sp.world_size == 4 and selected > 0 and selected % (2 * sp.world_size) == 0
        and (sp.world_size - 1) * sp.local_rows + selected <= total <= sp.num_tokens
    )


def replay_width(available: int, layers_left: int, window: int) -> int:
    """Input rows retained for the remaining local attention layers.

    A read reaches back at most window - 1 rows. Keep a full window
    even at the last output and cap every suffix at the available input.
    """
    return min(available, max(1, layers_left) * window)


def narrow_metadata(context, width, new_source=True):
    """View the suffix of one eager prompt, keeping global KV and absolute positions."""
    seen = set()
    for main in context.attn_metadata.values():
        d = getattr(main, "decoder", None)
        if d is None or id(main) in seen:
            continue
        seen.add(id(main))
        if d.num_reqs != 1 or d.routing_mask is None or d.num_actual_tokens <= width:
            raise RuntimeError(f"Invalid CED narrowing geometry {d.num_reqs=} {d.num_actual_tokens=} {width=}")
        # Each layer has its own SWA. Earlier rows were not evaluated at this
        # depth. Keep the shared source's candidate arrays in layer-20 order.
        start = d.positions[-width:1-width]
        offset = getattr(d, "candidate_offset", 0) + d.num_actual_tokens - width
        sub = replace(
            d, num_actual_tokens=width, max_query_len=width,
            positions=d.positions[-width:], req_id_per_token=d.req_id_per_token[-width:],
            slot_mapping=d.slot_mapping[-width:], cache_lengths=d.cache_lengths[-width:],
            swa_replay_start=start, routing_mask=d.routing_mask[-width:],
        )
        sub.candidate_offset = offset
        sub.index_row_offset = (
            0 if new_source else
            getattr(d, "index_row_offset", 0) + d.num_actual_tokens - width
        )
        main.decoder = sub
    context._ds41_ced_routing_masks = None


def suffix_moves(before, width, world):
    # Old and new SP partitions, intersected in old logical row order.
    old, new = (before+world-1)//world, (width+world-1)//world
    trim = before - width
    for dst in range(world):
        start = trim + dst * new
        for src in range(world):
            lo = max(start, src * old)
            hi = min(start + new, (src+1) * old, before)
            if hi > lo:
                yield src, dst, lo - src * old, lo - start, hi - lo


def transfer_suffix(sp, target, *fields):
    # Every rank derives the same plan. Keep the existing collective for
    # non-neighbours and the final handoff to fully replicated rows.
    from .sp_prefill import _tp_pynccl_comm, materialize

    width = target.num_tokens
    moves = list(suffix_moves(sp.num_tokens, width, sp.world_size))
    comm = _tp_pynccl_comm()
    if comm is None or any(abs(src - dst) > 1 for src, dst, *_ in moves):
        return tuple(target.local_slice(x[-width:]) for x in sp.gather_many(*fields))
    inputs = [materialize(x).contiguous() for x in fields]
    outputs = [x.new_empty((target.local_rows, *x.shape[1:])) for x in inputs]
    if target.real_rows < target.local_rows:
        for x in outputs:
            x[target.real_rows:].zero_()
    messages = []
    for src, dst, a, b, count in moves:
        if sp.rank != src and sp.rank != dst:
            continue
        for x, y in zip(inputs, outputs, strict=True):
            if src == dst:
                y[b:b+count].copy_(x[a:a+count])
            elif src == sp.rank:
                messages.append((comm.send, x[a:a+count], dst))
            else:
                messages.append((comm.recv, y[b:b+count], src))
    if messages:
        comm.group_start()
        for issue, buf, peer in messages:
            issue(buf, peer)
        comm.group_end()
    return tuple(outputs)


def ring_tail(sp, target, total, *fields):
    # The final single-request prefill occupies [0,total). Every selected
    # row is on rank 3. Deliver rank 1's half-shards through its two peers.
    from .sp_prefill import _tp_pynccl_comm
    comm = _tp_pynccl_comm()
    rank = sp.rank
    n = target.local_rows
    half = n // 2
    start = total - target.num_tokens - sp.local_rows * 3
    assert comm is not None and sp.world_size == 4 and start >= 0
    assert target.num_tokens == 4 * n and start + 4 * n <= sp.local_rows and n % 2 == 0
    outputs = [x.new_empty((n, *x.shape[1:])) for x in fields]
    # Each edge carries the local shard followed by half of the antipodal
    # shard. Use one contiguous message per field on each edge.
    if rank == 3:
        source = [x[start:start+4*n].contiguous() for x in fields]
        for x,y in zip(source,outputs,strict=True):
            y.copy_(x[n*3:])
        comm.group_start()
        for x in source:
            comm.send(x[:n+half], 0)
            comm.send(x[n+half:3*n], 2)
        comm.group_end()
    elif rank in (0,2):
        via = [x.new_empty((n+half,*x.shape[1:])) for x in fields]
        comm.group_start()
        for x in via:
            comm.recv(x,3)
        comm.group_end()
        for x,y in zip(via,outputs,strict=True):
            y.copy_(x[:n] if rank==0 else x[half:])
        comm.group_start()
        for x in via:
            comm.send(x[n:] if rank==0 else x[:half],1)
        comm.group_end()
    else:
        comm.group_start()
        for y in outputs:
            comm.recv(y[:half],0)
            comm.recv(y[half:],2)
        comm.group_end()
    return tuple(outputs)
