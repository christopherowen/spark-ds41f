# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill sequence parallelism (SP) for DeepSeek V4.1 tensor parallelism.

## Mode

At tensor parallel size N every rank repeats the row-wise work of a decoder
layer (mHC mixes, norms, the Engram gate, the residual carry) on every token.
For a long prefill forward, SP turns the per-layer all-reduces into dim-0
reduce-scatters so that each rank owns 1/N of the rows for that work, and
all-gathers the rows back before the ops that need all of them. Weights stay
exactly as in ordinary TP, except that each compressor layer (the CED
boundary's ratio one, the encoder's ratio two) retains one full BF16
compressor weight for its local-row projection. The static
``_use_sequence_parallel`` construction flag stays off: this mode changes no
module.

SP trades two all-gathers per layer for reduce-scatters that split the
row-wise work across the ranks, so a forward runs sequence-parallel exactly
when that trade can pay; there is no setting. It must be prompt processing:
decode forwards (at most the largest CUDA graph capture size, and at most
``max_num_seqs * (1 + num_speculative_tokens)`` tokens) replay captured
graphs and keep full rows. And its reduce-scatter must really scatter: a
conservative hidden-state byte threshold comes from the TP group's
registered one-shot RoCE capacity. This preserves the qualified SP boundary
when transport dispatch is tuned independently below that capacity. It is
a performance policy, not a claim that every smaller message uses RoCE.
``DeepseekV4Model.forward`` decides per forward from the token count T,
which every rank shares, so no agreement between ranks is needed. SP is off
only where it cannot apply: tensor parallel size 1,
static sequence parallelism and request boundary checkpoints. With CED
compaction, only the encoder layers before ``ced_decoder_start`` run on
every row: SP covers those and the boundary's row-wise normalization. The
boundary projects local global-KV rows and gathers their 512-column values,
plus the selected replay rows of its normalized input and residual carry.
Selections keep the full carry gather when compact slots plus the narrow
projection gather would cost at least as many bytes.

## Rows

- Collectives see ``Tp = N * ceil(T / N)`` rows; each rank owns ``L = Tp / N``
  rows, rank r the padded rows ``[r * L, (r + 1) * L)``.
- Kernels never see more than T rows: gathered tensors are used as ``[:T]``.
- Reduce-scatter inputs and unreduced parts are Tp-row buffers whose pad rows
  are zero (TileLang's zero fill).
- The last rank's local rows can include pad rows. They stay finite and are
  never read back into real outputs: every op on local rows is row-wise and every
  gather keeps the first T rows. Zeros keep their values, and the routing and
  expert work they cause, the same in every run.

## Where each op runs

- Local rows (L): the residual carry, mHC pre / post / post_pre / collapse,
  attn_norm, ffn_norm, the Engram gate (``run_engram_mix``), the MoE gate and
  top-k routing, and the final norm.
- Gathered rows (T): the Engram table lookup (for disk column shards, each rank
  exchanges its gathered hash columns all-to-all so it interleaves and projects
  only its own L rows locally through ``wkv``'s column blocks; resident row
  shards slice ``wkv`` and exchange the blocks all-to-all), attention
  (``wq_b``, indexer, compressor, KV cache writes, sparse MLA, WO), and the
  MoE routed and shared experts.
- In attention layers without a compressor, and in the compressor layers
  (ratio one and two), the row-wise front (``fused_wqa_wkv``, the q norm and
  MXFP8 cast, the kv norm, RoPE and SWA record packing, and the local index
  head weights) runs on local rows; only the MXFP8 q cast and 528-byte SWA
  records are gathered, and index head weights stay rank-local. The
  compressor projects the local rows too and gathers its 512-column values
  (and, at ratio two, gates).
- In encoder attention layers, ``WO-A`` projects all ``T`` rows into its
  native MXFP8 ``o_lora`` activations, exchanges those narrower rows across
  ranks while projecting this rank's own ``WO-B`` shard on local rows, and
  projects the peer ``WO-B`` shards on local rows into the rank-order parts.
- In MoE layers, ``mhc.post_pre`` already writes the local rows' MXFP8 cast and
  the router routes the local BF16 rows; one grouped all-gather exchanges the
  MXFP8 values, scales and local top-k routes instead of gathering the BF16
  hidden state and casting every row again on every rank.

Per decoder layer: all-gather before attention (inside
``DeepseekV4Attention._forward``, behind the opaque attention op, which reads
the rows from ``current()``), reduce-scatter after WO instead of the
all-reduce, all-gather before the MoE, and reduce-scatter of the MoE output
(shared + routed) instead of the runner's final all-reduce. The embedding
reduce-scatters its masked partial rows (each token has one owning
vocabulary shard, so the sum is exact); ``inputs_embeds`` are sliced. After
the final collapse and norm, and for every aux hidden state a drafter
consumes, the rows are gathered back to T. DSpark drafts from the aux hidden
states only, so its pre-collapse MTP buffer is not filled under SP; other
drafters gather it.

## Unreduced results

With ``UNREDUCED`` and the TP group's rank-order reduce-scatter (DS4.1's TileLang
family on the RoCE fabric), the attention's WO output and the MoE output skip the
sum: every rank's partial of this rank's rows is exchanged into one
``(N, L, hidden)`` buffer, this rank's own written in place, and the decoder layer
hands it on as ``RankOrderParts``. TileLang mHC's ``post_pre`` adds the parts in
rank order as it loads them, the same arithmetic and the same bits as the
rank-order reduce-scatter; any other consumer calls ``sum()``. Only real rows are
projected into the buffers; the pad rows of the last rank's block are zeroed.
The MoE combine (shared expert folded in) is that projection: it writes each
rank's block straight into its slot, the other ranks' first, and the exchange of
each slice runs under the combine of this rank's block and of the next slice.

A column-banded MoE exchange (``project_exchange_banded``) goes further and leaves
the parts in DirectMesh's exchange arena. That memory is only lent: the next
reduce-scatter, all-reduce or exchange on the mesh is staged there too, and a
peer's lands by RDMA without asking. The layer after it must therefore read the
parts before any rank starts such a collective. mHC does (its first collective is
an all-gather, which has its own arena and needs every rank's rows). A consumer
that starts with one of the others calls ``release_bands`` first.
"""

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import torch

from vllm.distributed import (
    get_tp_group,
    model_parallel_is_initialized,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_to_all_rows,
    tensor_model_parallel_reduce_scatter,
)
from vllm.logger import init_logger

logger = init_logger(__name__)


def _prefill_sp_capacity_bytes() -> int:
    """Registered RoCE capacity used as the conservative SP floor; 0 if none."""
    if not model_parallel_is_initialized():
        return 0
    dev_comm = get_tp_group().device_communicator
    capacity = getattr(dev_comm, "all_reduce_capacity_bytes", None)
    if capacity is not None:
        return int(capacity)
    comm = getattr(dev_comm, "roce_ar_comm", None)
    return int(getattr(comm, "all_reduce_capacity_bytes", 0)) if comm is not None else 0


def rows_above_bytes(limit: int, row_bytes: int, world_size: int) -> int:
    """The fewest tokens T whose ``Tp``-row message exceeds ``limit`` bytes."""
    padded = -(-(limit // row_bytes + 1) // world_size) * world_size
    return padded - world_size + 1


def resolve_min_rows(vllm_config, *, static_sequence_parallel: bool = False) -> int:
    """The smallest forward, in tokens, that runs sequence-parallel; 0 is never.

    The larger of: one token more than any decode forward (the largest CUDA
    graph capture size, ``max_num_seqs * (1 + num_speculative_tokens)``), and
    the fewest tokens whose padded hidden-state message exceeds the
    registered RoCE capacity. Dispatch tuning must not also retune SP.
    """
    parallel = vllm_config.parallel_config
    reason = None
    if parallel.tensor_parallel_size <= 1:
        reason = "tensor parallel size is 1"
    elif static_sequence_parallel:
        reason = "static sequence parallelism is enabled"
    elif getattr(vllm_config, "use_request_boundary_checkpoints", False):
        reason = "request boundary checkpoints are enabled"
    if reason is not None:
        logger.info("DeepSeek V4.1 prefill sequence parallelism off: %s", reason)
        return 0
    capture_rows = vllm_config.compilation_config.max_cudagraph_capture_size or 0
    limit = _prefill_sp_capacity_bytes()
    if limit > 0:
        model = vllm_config.model_config
        row_bytes = model.get_hidden_size() * model.dtype.itemsize
        tp = parallel.tensor_parallel_size
        roce_rows = rows_above_bytes(limit, row_bytes, tp)
        # Only captured CUDA graphs must stay on full rows past the one-shot
        # RoCE all-reduce limit; uncaptured high-concurrency decode/verify steps
        # above roce_rows - 1 run sequence-parallel instead of falling to PyNCCL.
        decode_rows = max(capture_rows, tp)
        rows = max(decode_rows + 1, roce_rows)
        if rows > roce_rows:
            logger.warning(
                "max_cudagraph_capture_size (%d) exceeds one-shot RoCE all-reduce "
                "capacity (%d rows, %d bytes); captured forwards of %d..%d rows "
                "cannot use sequence parallelism or one-shot all-reduce",
                capture_rows,
                roce_rows - 1,
                limit,
                roce_rows,
                rows - 1,
            )
    else:
        decode_rows = max(
            capture_rows,
            # Every decode row the scheduler lays out, copy drafts' included.
            vllm_config.max_decode_rows,
            parallel.tensor_parallel_size,
        )
        rows = decode_rows + 1
    logger.info(
        "DeepSeek V4.1 prefill sequence parallelism from %d tokens "
        "(capacity floor=%d bytes; independent of all-reduce dispatch)",
        rows,
        limit,
    )
    return rows


@dataclass(frozen=True)
class SPRows:
    """Row layout of one sequence-parallel forward on one TP rank."""

    num_tokens: int
    world_size: int
    rank: int
    # Results stay unreduced (see "Unreduced results").
    unreduced: bool = False

    @property
    def padded_rows(self) -> int:
        """Tp: rows seen by collectives, T rounded up to a multiple of N."""
        return -(-self.num_tokens // self.world_size) * self.world_size

    @property
    def local_rows(self) -> int:
        """L: rows this rank owns between collectives."""
        return self.padded_rows // self.world_size

    @property
    def start(self) -> int:
        """First padded row owned by this rank."""
        return self.rank * self.local_rows

    @property
    def real_rows(self) -> int:
        """Leading local rows that are real tokens; the rest are padding."""
        return max(0, min(self.local_rows, self.num_tokens - self.start))

    def gather(self, x: torch.Tensor) -> torch.Tensor:
        """All-gather this rank's L rows into the first T rows."""
        x = materialize(x)
        if x.shape[0] != self.local_rows:
            raise ValueError(f"SP gather expects {self.local_rows} rows, got {x.shape}")
        if self.local_rows == 0 or self.world_size <= 1:
            return x[: self.num_tokens]
        roce_comm = None
        if model_parallel_is_initialized():
            dev_comm = getattr(get_tp_group(), "device_communicator", None)
            cand = getattr(dev_comm, "roce_ar_comm", None)
            if cand is not None and not getattr(cand, "disabled", False):
                roce_comm = cand
        if roce_comm is not None and not roce_comm.should_all_gather(x, 0):
            # Chunk along dim 0 when the gathered tensor exceeds DirectMesh /
            # one-shot all-gather capacity (e.g., 4-stream residual gather under
            # VLLM_DISABLE_PYNCCL=1 or 32K prompt_logprobs).
            row_bytes = (x.numel() // self.local_rows) * x.element_size()
            max_gather = int(getattr(roce_comm, "max_gather_bytes", 0))
            if max_gather <= 0:
                max_gather = int(getattr(roce_comm, "max_size", 0)) // max(
                    1, self.world_size
                )
            chunk_rows = (
                max(1, max_gather // max(1, row_bytes))
                if max_gather > 0
                else self.local_rows
            )
            if chunk_rows < self.local_rows:
                out = torch.empty(
                    (self.padded_rows, *x.shape[1:]),
                    dtype=x.dtype,
                    device=x.device,
                )
                for start in range(0, self.local_rows, chunk_rows):
                    stop = min(self.local_rows, start + chunk_rows)
                    sub = x[start:stop].contiguous()
                    gathered = tensor_model_parallel_all_gather(sub, dim=0)
                    c_len = stop - start
                    for r in range(self.world_size):
                        dst0 = r * self.local_rows + start
                        out[dst0 : dst0 + c_len].copy_(
                            gathered[r * c_len : (r + 1) * c_len]
                        )
                return out[: self.num_tokens]
        return tensor_model_parallel_all_gather(x, dim=0)[: self.num_tokens]

    def can_gather_async(self, device: torch.device | None = None) -> bool:
        """Whether ``gather_many_async`` can run asynchronously (DirectMesh or PyNCCL)."""
        if not model_parallel_is_initialized():
            return False
        if _tp_direct_mesh() is None and _tp_pynccl_comm() is None:
            return False
        if not torch.cuda.is_available() or torch.cuda.is_current_stream_capturing():
            return False
        return device is None or device.type == "cuda"

    def can_gather_mxfp8_async(self, device: torch.device | None = None) -> bool:
        """Whether ``gather_mxfp8_async`` can run asynchronously without bypassing monkeypatches."""
        return (
            type(self).gather_mxfp8 is _DEFAULT_GATHER_MXFP8
            and "gather_mxfp8" not in self.__dict__
            and self.can_gather_async(device)
        )

    def _prepare_gather_many(
        self, *tensors: torch.Tensor, padded_rows: tuple[int, ...] = ()
    ) -> tuple[list[torch.Tensor], tuple[int, ...], object | None]:
        inputs = []
        for x in tensors:
            x = materialize(x)
            if x.shape[0] != self.local_rows:
                raise ValueError(
                    f"SP gather expects {self.local_rows} rows, got {x.shape}"
                )
            inputs.append(x)
        limits = padded_rows + (self.num_tokens,) * (len(inputs) - len(padded_rows))
        comm = (
            getattr(get_tp_group().device_communicator, "pynccl_comm", None)
            if model_parallel_is_initialized()
            else None
        )
        if comm is not None and getattr(comm, "disabled", False):
            comm = None
        return inputs, limits, comm

    def _launch_pynccl_gather(
        self,
        inputs: list[torch.Tensor],
        limits: tuple[int, ...],
        comm,
        *,
        stream: torch.cuda.Stream | None = None,
        ready_event: torch.cuda.Event | None = None,
        done_event: torch.cuda.Event | None = None,
    ) -> tuple[torch.Tensor, ...]:
        outs = []
        pairs = []
        for x, rows in zip(inputs, limits):
            inp = x.contiguous()
            alloc_rows = max(self.padded_rows, rows)
            out = torch.empty(
                (alloc_rows, *inp.shape[1:]), dtype=inp.dtype, device=inp.device
            )

            outs.append(out[:rows])
            pairs.append((out[: self.padded_rows], inp))
        if stream is not None:
            main = torch.cuda.current_stream(inputs[0].device)
            if ready_event is not None:
                ready_event.record(main)
                stream.wait_event(ready_event)
            else:
                stream.wait_stream(main)
        comm.group_start()
        for dst, src in pairs:
            if stream is None:
                comm.all_gather(dst, src)
            else:
                comm.all_gather(dst, src, stream=stream)
        comm.group_end()
        if stream is not None and done_event is not None:
            done_event.record(stream)
        return tuple(outs)

    def gather_many(
        self, *tensors: torch.Tensor, padded_rows: tuple[int, ...] = ()
    ) -> tuple[torch.Tensor, ...]:
        """All-gather several L-row tensors into their first T rows (or ``padded_rows``
        when given for a tensor) in one grouped collective when available."""
        inputs, limits, comm = self._prepare_gather_many(
            *tensors, padded_rows=padded_rows
        )
        mesh = _tp_direct_mesh() if inputs else None
        if (
            mesh is not None
            and not torch.cuda.is_current_stream_capturing()
            and mesh.can_allgather_many(inputs, padded_rows=limits)
        ):
            outs, wait = mesh.allgather_many_async(inputs, out_rows=limits)
            wait()
            return tuple(o.clone() for o in outs)
        if comm is None:
            outs = []
            for x, rows in zip(inputs, limits):
                gathered = tensor_model_parallel_all_gather(x, dim=0)
                if rows > gathered.shape[0]:
                    padded = x.new_empty((rows, *x.shape[1:]))
                    padded[: gathered.shape[0]].copy_(gathered)
                    outs.append(padded)
                else:
                    outs.append(gathered[:rows])
            return tuple(outs)
        return self._launch_pynccl_gather(inputs, limits, comm)

    def gather_many_async(
        self, *tensors: torch.Tensor, padded_rows: tuple[int, ...] = ()
    ) -> tuple[tuple[torch.Tensor, ...], Callable[[], None]]:
        """Start an async grouped all-gather (Zero-SM DirectMesh when available,
        else PyNCCL on ``_side_stream``) and return ``(outs, wait_fn)``."""
        inputs, limits, comm = self._prepare_gather_many(
            *tensors, padded_rows=padded_rows
        )
        if not inputs or not self.can_gather_async(inputs[0].device):
            return self.gather_many(*tensors, padded_rows=padded_rows), (lambda: None)
        mesh = _tp_direct_mesh()
        if mesh is not None and mesh.can_allgather_many(inputs, padded_rows=limits):
            outs, mesh_wait = mesh.allgather_many_async(inputs, out_rows=limits)
            return outs, lambda: mesh_wait()
        if comm is None:
            return self.gather_many(*tensors, padded_rows=padded_rows), (lambda: None)
        inputs = [x.contiguous() for x in inputs]
        device = inputs[0].device
        side = _side_stream(device)
        ready_ev, done_ev = _next_gather_events(device)
        outs = self._launch_pynccl_gather(
            inputs,
            limits,
            comm,
            stream=side,
            ready_event=ready_ev,
            done_event=done_ev,
        )
        # Keep both contiguous sources and outputs alive until main waits on done_ev
        # so the caching allocator cannot recycle them on main mid-transfer.
        held: tuple[list[torch.Tensor], tuple[torch.Tensor, ...]] | None = (
            inputs,
            outs,
        )
        waited = False

        def wait() -> None:
            nonlocal waited, held
            if not waited:
                waited = True
                torch.cuda.current_stream(device).wait_event(done_ev)
                held = None

        return outs, wait

    def gather_mxfp8(self, x_q, *extra: torch.Tensor):
        """All-gather this rank's L-row ``MXFP8Rows`` (and any ``extra`` L-row
        tensors, such as local top-k routes) in one grouped collective, returning
        ``(MXFP8Rows, *extra_gathered)``."""
        from spark_ds41.tilelang.linear import MXFP8Rows, mxfp8_rows

        local = self.local_rows
        if x_q.rows.shape[0] != local:
            raise ValueError(
                f"SP MXFP8 gather expects {local} rows, got {x_q.rows.shape}"
            )
        rows_q = mxfp8_rows(self.num_tokens)
        values, scales, *rest = self.gather_many(
            x_q.values[:local],
            x_q.scales[:local],
            *extra,
            padded_rows=(rows_q, rows_q),
        )
        rows = torch.empty(
            (self.num_tokens, *x_q.rows.shape[1:]),
            dtype=x_q.rows.dtype,
            device=x_q.rows.device,
        )
        return (MXFP8Rows(rows, values, scales), *rest)

    def gather_mxfp8_async(self, x_q, *extra: torch.Tensor):
        """Asynchronous ``gather_mxfp8`` returning ``((MXFP8Rows, *extra), wait_fn)``."""
        if not self.can_gather_mxfp8_async(x_q.rows.device):
            return self.gather_mxfp8(x_q, *extra), (lambda: None)
        from spark_ds41.tilelang.linear import MXFP8Rows, mxfp8_rows

        local = self.local_rows
        if x_q.rows.shape[0] != local:
            raise ValueError(
                f"SP MXFP8 gather expects {local} rows, got {x_q.rows.shape}"
            )
        rows_q = mxfp8_rows(self.num_tokens)
        (values, scales, *rest), wait = self.gather_many_async(
            x_q.values[:local],
            x_q.scales[:local],
            *extra,
            padded_rows=(rows_q, rows_q),
        )
        rows = torch.empty(
            (self.num_tokens, *x_q.rows.shape[1:]),
            dtype=x_q.rows.dtype,
            device=x_q.rows.device,
        )
        return (MXFP8Rows(rows, values, scales), *rest), wait

    def reduce_scatter(self, padded: torch.Tensor) -> torch.Tensor:
        """Sum a zero-padded Tp-row buffer over the ranks into this rank's rows."""
        if padded.shape[0] != self.padded_rows:
            raise ValueError(
                f"SP reduce-scatter expects {self.padded_rows} rows, got {padded.shape}"
            )
        return tensor_model_parallel_reduce_scatter(padded, dim=0)

    def exchange_rows(self, local: torch.Tensor) -> torch.Tensor:
        """Every rank's column block of this rank's rows of a column-parallel product
        of all T rows, ``local`` being this rank's block of every row: ``[N, L, C]``,
        [s] from rank s, so the blocks side by side in rank order are the columns an
        all-gather gives. An all-to-all of each rank's real rows: 1/N of the
        all-gather's bytes, no copy. Rows past this rank's real rows are not written."""
        if local.shape[0] != self.num_tokens:
            raise ValueError(
                f"SP row exchange expects {self.num_tokens} rows, got {local.shape}"
            )
        return tensor_model_parallel_all_to_all_rows(local, self.local_rows)

    def project_exchange_rows(
        self,
        project,
        row_shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        slices: int = 1,
        then=None,
    ) -> torch.Tensor:
        """Every rank's column block of this rank's rows of a column-parallel product
        of all T rows, ``[N, L, *row_shape]``, [s] from rank s.

        ``project(start, stop, out)`` writes this rank's column block of rows
        ``start:stop`` into ``out``. Each slice's peer blocks are projected into a send
        buffer and exchanged into ``out[:, lo:hi]`` on a side stream (``copy_self=False``)
        while this rank's own block of the slice is projected straight into
        ``out[rank, lo : lo + real]`` without allocating a full-row intermediate or
        copying the self-block. ``then()`` runs on the current stream after the last
        projection, before the last exchange is awaited. Rows past this rank's real
        rows are not written.

        Under the one-shot RoCE policy, one slice is one full-row projection,
        ``then()`` and the TP group's row exchange (``exchange_rows``, one-shot RoCE
        when the rows fit, else PyNCCL); two or more slices take the PyNCCL
        pipeline above."""
        local, world, tokens = self.local_rows, self.world_size, self.num_tokens
        comm = _tp_pynccl_comm()
        slices = max(slices, 1)
        roce_rows = (
            getattr(_tp_roce_comm(), "should_all_to_all_rows", None) is not None
        )
        if comm is None or (roce_rows and slices == 1):
            local_kv = torch.empty((tokens, *row_shape), dtype=dtype, device=device)
            if tokens:
                project(0, tokens, local_kv)
            if then is not None:
                then()
            return self.exchange_rows(local_kv)
        out = torch.empty((world, local, *row_shape), dtype=dtype, device=device)
        send = torch.empty((world * local, *row_shape), dtype=dtype, device=device)
        bounds = [local * i // slices for i in range(slices + 1)]
        use_cuda_streams = device.type == "cuda" and torch.cuda.is_available()
        main = torch.cuda.current_stream(device) if use_cuda_streams else None
        side = _side_stream(device) if use_cuda_streams else None
        try:
            for lo, hi in zip(bounds, bounds[1:]):
                slice_rows = hi - lo
                if slice_rows == 0:
                    continue
                send_slice = send[world * lo : world * hi].view(
                    world, slice_rows, *row_shape
                )
                slice_total = 0
                for owner in range(world):
                    real = max(0, min(hi, tokens - owner * local) - lo)
                    slice_total += real
                    if owner != self.rank and real:
                        start = owner * local + lo
                        project(start, start + real, send_slice[owner, :real])
                if slice_total:
                    flat_send = send_slice.view(world * slice_rows, *row_shape)[
                        :slice_total
                    ]
                    if use_cuda_streams:
                        side.wait_stream(main)
                        with torch.cuda.stream(side):
                            comm.all_to_all_rows(
                                out[:, lo:hi],
                                flat_send,
                                slice_rows,
                                stream=side,
                                copy_self=False,
                            )
                    else:
                        comm.all_to_all_rows(
                            out[:, lo:hi],
                            flat_send,
                            slice_rows,
                            stream=None,
                            copy_self=False,
                        )
                real_me = max(0, min(hi, tokens - self.rank * local) - lo)
                if real_me:
                    start = self.rank * local + lo
                    project(start, start + real_me, out[self.rank, lo : lo + real_me])
            if then is not None:
                then()
        finally:
            if use_cuda_streams:
                # send and out are freed only after this wait, on this stream.
                main.wait_stream(side)
        return out

    def empty_padded(
        self, row_shape: tuple[int, ...], dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor:
        """A Tp-row buffer whose pad rows (T and beyond) are zero."""
        padded = torch.empty((self.padded_rows, *row_shape), dtype=dtype, device=device)
        padded[self.num_tokens :].zero_()
        return padded

    def local_slice(self, x: torch.Tensor) -> torch.Tensor:
        """This rank's L rows of a T-row tensor; pad rows are zero."""
        if x.shape[0] != self.num_tokens:
            raise ValueError(f"SP slice expects {self.num_tokens} rows, got {x.shape}")
        real = self.real_rows
        rows = x[self.start : self.start + real]
        if real == self.local_rows:
            return rows
        local = x.new_zeros((self.local_rows, *x.shape[1:]))
        local[:real].copy_(rows)
        return local

    def project_reduce_scatter(
        self,
        project,
        row_shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        slices: int = 1,
        then=None,
        per_block: bool = False,
    ) -> torch.Tensor:
        """This rank's L rows of the sum over ranks of a T-row projection.

        ``project(start, stop, out)`` writes rows ``start:stop`` of the projection
        into ``out``. With ``slices`` > 1 each rank's block is projected in that many
        pieces, every piece of every block into one contiguous buffer, and each
        piece is reduce-scattered on a side stream while the next is projected.
        A projection whose rows do not depend on one another reduces to the same
        bits as one projection and one reduce-scatter. ``then()`` runs on the
        current stream after the last projection, before the last reduce-scatter
        is awaited.

        With ``unreduced`` rows the result is every rank's unreduced partial of
        this rank's rows instead, ``(N, L, *row_shape)``; see "Unreduced results".
        Block by block (``per_block``, or ``slices`` > 1), each rank's block is
        written with its own call, this rank's straight into its slot, and each
        slice's exchange starts on the side stream once the other ranks' blocks
        are written, under this rank's own and the next slice (for writers that
        cost nothing per call, such as the MoE combine). Otherwise one call
        writes every row and this rank's block is copied into its slot (a
        projection reads its weights once).
        """
        from . import kernels as _ds41_kernels

        ab_remap, wait_sh_b = _ds41_kernels.current_ab_ffn_state()
        if wait_sh_b is not None:
            wait_sh_b()
        if self.unreduced:
            return self._project_exchange(
                project,
                row_shape,
                dtype,
                device,
                slices,
                then,
                per_block,
                ab_remap=ab_remap,
            )
        if slices <= 1 and not ab_remap:
            padded = self.empty_padded(row_shape, dtype, device)
            project(0, self.num_tokens, padded[: self.num_tokens])
            if then is not None:
                then()
            return self.reduce_scatter(padded)
        local, world, tokens = self.local_rows, self.world_size, self.num_tokens
        out = torch.empty((local, *row_shape), dtype=dtype, device=device)
        qa = ab_remap if ab_remap > 1 else local // 2
        qb = local - qa
        ma = world * qa
        bounds = (
            [0, qa, local]
            if ab_remap
            else [local * i // slices for i in range(slices + 1)]
        )
        main = torch.cuda.current_stream(device)
        side = _side_stream(device)
        pieces: list[torch.Tensor] = []
        try:
            for s_idx, (lo, hi) in enumerate(zip(bounds, bounds[1:])):
                if hi == lo:
                    continue
                piece = torch.empty(
                    (world, hi - lo, *row_shape), dtype=dtype, device=device
                )
                pieces.append(piece)
                for owner in range(world):
                    if ab_remap:
                        start = (owner * qa) if s_idx == 0 else (ma + owner * qb)
                        orig_start = owner * local + lo
                        real = max(0, min(orig_start + (hi - lo), tokens) - orig_start)
                    else:
                        start, stop = owner * local + lo, owner * local + hi
                        real = max(0, min(stop, tokens) - start)
                    if real:
                        project(start, start + real, piece[owner, :real])
                    if real < hi - lo:
                        piece[owner, real:].zero_()
                side.wait_stream(main)
                with torch.cuda.stream(side):
                    reduced = tensor_model_parallel_reduce_scatter(
                        piece.view(world * (hi - lo), *row_shape), dim=0
                    )
                    out[lo:hi].copy_(reduced)
            if then is not None:
                then()
        finally:
            main.wait_stream(side)
        return out

    def _project_exchange(
        self,
        project,
        row_shape,
        dtype,
        device,
        slices,
        then,
        per_block=False,
        ab_remap: int = 0,
    ):
        """``project_reduce_scatter`` without the sum: each rank's block goes into
        its slot of one send buffer, this rank's own straight into its slot of
        the parts, and the chunks are exchanged into the parts. Block by block,
        each slice is exchanged on the side stream once the other ranks' blocks
        of it are projected, while this rank's own block and the next slice
        are."""
        from spark_ds41.tilelang import columns
        from spark_ds41.tilelang.collectives import exchange_into

        local, world, tokens = self.local_rows, self.world_size, self.num_tokens
        send = torch.empty((world, local, *row_shape), dtype=dtype, device=device)
        parts = torch.empty_like(send)
        slices = max(slices, 1)
        if slices == 1 and not per_block and not ab_remap:
            flat = send.view(world * local, *row_shape)
            project(0, tokens, flat[:tokens])
            columns.zero_(flat[tokens:])
            parts[self.rank].copy_(send[self.rank])
            if then is not None:
                then()
            self.exchange_into(send, parts)
            return parts

        qa = ab_remap if ab_remap > 1 else local // 2
        qb = local - qa
        ma = world * qa

        def write(owner, lo, hi, s_idx=0):
            dest = parts if owner == self.rank else send
            if ab_remap:
                start = (owner * qa) if s_idx == 0 else (ma + owner * qb)
                orig_start = owner * local + lo
                real = max(0, min(orig_start + (hi - lo), tokens) - orig_start)
            else:
                start, stop = owner * local + lo, owner * local + hi
                real = max(0, min(stop, tokens) - start)
            if real:
                project(start, start + real, dest[owner, lo : lo + real])
            columns.zero_(dest[owner, lo + real : hi])

        bounds = (
            [0, qa, local]
            if ab_remap
            else [local * i // slices for i in range(slices + 1)]
        )
        main = torch.cuda.current_stream(device)
        side = _side_stream(device)
        try:
            for s_idx, (lo, hi) in enumerate(zip(bounds, bounds[1:])):
                if hi == lo:
                    continue
                for owner in range(world):
                    if owner != self.rank:
                        write(owner, lo, hi, s_idx)
                side.wait_stream(main)
                with torch.cuda.stream(side):
                    self.exchange_into(send[:, lo:hi], parts[:, lo:hi])
                write(self.rank, lo, hi, s_idx)
            if then is not None:
                then()
        finally:
            # send and parts are freed only after this wait, on this stream.
            main.wait_stream(side)
        return parts

    def release_bands(self, parts) -> torch.Tensor:
        """The sum of column-banded ``parts``, once every rank has taken its own.

        For a consumer whose next collective uses the exchange arena the parts lie
        in (see "Unreduced results"). The sum is queued before the zero-byte
        exchange, whose flag from a peer says that peer's sum is done. No rank
        passes the wait before every rank has read its parts, so neither this
        rank's staging nor a peer's RDMA write can land on parts still to be read.
        Every rank of the step must call it, as with any collective.
        """
        total = parts.sum()
        mesh = _tp_direct_mesh()
        if mesh is not None:
            base = mesh.exchange_arena_base
            mesh.exchange_async(base, base, 0, 0)()
        return total

    def can_project_exchange_banded(
        self, bands: int, hidden: int, dtype: torch.dtype
    ) -> bool:
        """Whether column-banded ``W2`` + Zero-SM DirectMesh exchange fits the slab."""
        if (
            not self.unreduced
            or bands < 2
            or hidden % bands != 0
            or not torch.cuda.is_available()
            or torch.cuda.is_current_stream_capturing()
        ):
            return False
        mesh = _tp_direct_mesh()
        if mesh is None:
            return False
        return bool(
            mesh.can_banded_exchange(bands, self.local_rows, (hidden // bands,), dtype)
        )

    def project_exchange_banded(
        self,
        run_band,
        bands: int,
        hidden: int,
        dtype: torch.dtype,
        device: torch.device,
        then=None,
    ) -> torch.Tensor:
        """Overlap column-banded W2 + unshared combine with Zero-SM DirectMesh
        all-to-all exchange, returning a zero-copy ``(bands, world, L, H // bands)``
        view in the UMA slab for mHC's banded ``project_streams``."""
        from spark_ds41.tilelang import columns
        from . import kernels as _ds41_kernels

        ab_remap, wait_sh_b = _ds41_kernels.current_ab_ffn_state()
        await_side_mesh_event(device)
        mesh = _tp_direct_mesh()
        assert mesh is not None
        local, world, tokens = self.local_rows, self.world_size, self.num_tokens
        qa = ab_remap if ab_remap > 1 else local // 2
        qb = local - qa
        ma = world * qa
        session = mesh.banded_exchange(bands, local, (hidden // bands,), dtype)

        def _combine_owner(combine_band, owner: int, dst: torch.Tensor) -> None:
            if ab_remap:
                # Half A owns global rows [owner * local, owner * local + qa), stored at
                # [owner * qa, (owner + 1) * qa); Half B owns [owner * local + qa,
                # (owner + 1) * local), stored at [ma + owner * qb, ma + (owner + 1) * qb).
                orig_a = owner * local
                real_a = max(0, min(orig_a + qa, tokens) - orig_a)
                start_a = owner * qa
                if real_a:
                    combine_band(start_a, start_a + real_a, dst[:real_a])
                if real_a < qa:
                    columns.zero_(dst[real_a:qa])
                orig_b = owner * local + qa
                real_b = max(0, min(orig_b + qb, tokens) - orig_b)
                start_b = ma + owner * qb
                if real_b:
                    combine_band(start_b, start_b + real_b, dst[qa : qa + real_b])
                if real_b < qb:
                    columns.zero_(dst[qa + real_b : local])
            else:
                start = owner * local
                real = max(0, min(start + local, tokens) - start)
                if real:
                    combine_band(start, start + real, dst[:real])
                if real < local:
                    columns.zero_(dst[real:])

        run_direct = getattr(run_band, "_sp_banded_direct", None)
        if run_direct is not None:
            if wait_sh_b is not None:
                wait_sh_b()
            last_owner = world - 1
            last_start = last_owner * local
            last_real = max(0, min(last_start + local, tokens) - last_start)
            for b in range(bands):
                send_buf = session.send_buf(b)
                recv_self = session.recv_self_buf(b)
                run_direct(
                    b,
                    send_buf,
                    recv_self,
                    self.rank,
                    world,
                    local,
                    int(ab_remap),
                )
                if last_real < local:
                    tail_dst = (
                        recv_self
                        if last_owner == self.rank
                        else send_buf[last_owner]
                    )
                    columns.zero_(tail_dst[last_real:])
                session.launch(b)
        else:
            for b in range(bands):
                combine_band = run_band(b)
                # shared_experts(Half B) overlaps dispatch + W1/W3 + W2(band 0) on the side
                # stream; synchronize right before the first banded combine reads shared_out.
                if b == 0 and wait_sh_b is not None:
                    wait_sh_b()
                send_buf = session.send_buf(b)
                for owner in range(world):
                    if owner != self.rank:
                        _combine_owner(combine_band, owner, send_buf[owner])
                session.launch(b)
                recv_self = session.recv_self_buf(b)
                _combine_owner(combine_band, self.rank, recv_self)
        if then is not None:
            then()
        if self.unreduced and bands >= 2:
            # Leave the final band (bands - 1) in flight behind W2 compute so
            # mHC runs bands 0..bands-2 on chunk 0 before awaiting the final band.
            cur_st = torch.cuda.current_stream(device)
            waits = getattr(session, "_waits", None)
            if isinstance(waits, list) and len(waits) == bands:
                ready_bands = bands - 1
                for b_done in range(ready_bands):
                    w = waits[b_done]
                    if w is not None:
                        w(cur_st)
                        waits[b_done] = None
                done_flag = [False]

                def _finish_tail_once() -> None:
                    if not done_flag[0]:
                        done_flag[0] = True
                        session.finish(torch.cuda.current_stream(device))

                _set_pending_banded_tail(
                    session.recv_buf.data_ptr(), ready_bands, _finish_tail_once
                )
                return session.recv_buf
        return session.finish()

    def _roce_exchange_list(self, roce_comm, send, recv) -> bool:
        """Pad/chunk uneven or oversized per-peer exchanges so SparkNet RoCE
        exchanges them without PyNCCL (TP3/TP5/TP6/TP7 and large payloads)."""
        if roce_comm is None:
            return False
        send_is_seq = isinstance(send, (list, tuple))
        recv_is_seq = isinstance(recv, (list, tuple))
        send_is_tensor = isinstance(send, torch.Tensor)
        recv_is_tensor = isinstance(recv, torch.Tensor)
        if not (send_is_seq or send_is_tensor) or not (recv_is_seq or recv_is_tensor):
            return False
        if len(send) != self.world_size or len(recv) != self.world_size:
            return False
        ref = (
            send
            if send_is_tensor
            else next((t for t in send if isinstance(t, torch.Tensor)), None)
        )
        if ref is None or not ref.is_cuda:
            return False
        elem_size = int(ref.element_size())
        if elem_size <= 0:
            return False
        send_cols = [
            int(send.shape[-1])
            if send_is_tensor
            else int(send[p].shape[-1])
            for p in range(self.world_size)
            if p != self.rank
        ]
        recv_cols = [
            int(recv.shape[-1])
            if recv_is_tensor
            else int(recv[p].shape[-1])
            for p in range(self.world_size)
            if p != self.rank
        ]
        raw_cols = max(max(send_cols, default=0), max(recv_cols, default=0))
        if raw_cols == 0:
            return True
        lead = send.shape[1:-1] if send_is_tensor else ref.shape[:-1]
        rows = int(lead[0]) if lead else 1
        inner = 1
        for d in lead[1:]:
            inner *= int(d)
        # Ensure per-peer chunk_bytes is 16-byte aligned for one-shot RoCE.
        align_elems = max(1, 16 // elem_size)
        pad_cols = ((raw_cols + align_elems - 1) // align_elems) * align_elems
        row_bytes = self.world_size * inner * pad_cols * elem_size
        max_bytes = 0
        max_fn = getattr(roce_comm, "_max_collective_bytes", None)
        if callable(max_fn):
            try:
                max_bytes = int(max_fn())
            except Exception:
                max_bytes = 0
        chunk_rows = rows
        if max_bytes > 0 and rows > 0 and rows * row_bytes > max_bytes:
            # Keep DirectMesh fast path if it handles the full padded tensor.
            full_try_send = torch.empty(
                (self.world_size, *lead, pad_cols), dtype=ref.dtype, device=ref.device
            )
            full_try_recv = torch.empty_like(full_try_send)
            if _roce_should_exchange(roce_comm, full_try_send, full_try_recv):
                for peer in range(self.world_size):
                    if peer != self.rank:
                        src = send[peer]
                        full_try_send[peer][..., : src.shape[-1]].copy_(src)
                roce_comm.exchange_into(full_try_send, full_try_recv)
                for peer in range(self.world_size):
                    if peer != self.rank:
                        dst = recv[peer]
                        dst.copy_(full_try_recv[peer][..., : dst.shape[-1]])
                return True
            del full_try_send, full_try_recv
            chunk_rows = max(1, max_bytes // max(1, row_bytes))
        if not lead:
            pad_send = torch.empty(
                (self.world_size, pad_cols), dtype=ref.dtype, device=ref.device
            )
            pad_recv = torch.empty_like(pad_send)
            for peer in range(self.world_size):
                if peer != self.rank:
                    src = send[peer]
                    pad_send[peer, : src.shape[-1]].copy_(src)
            if not _roce_should_exchange(roce_comm, pad_send, pad_recv):
                return False
            roce_comm.exchange_into(pad_send, pad_recv)
            for peer in range(self.world_size):
                if peer != self.rank:
                    dst = recv[peer]
                    dst.copy_(pad_recv[peer, : dst.shape[-1]])
            return True
        pad_send = torch.empty(
            (self.world_size, min(rows, chunk_rows), *lead[1:], pad_cols),
            dtype=ref.dtype,
            device=ref.device,
        )
        pad_recv = torch.empty_like(pad_send)
        for r0 in range(0, rows, chunk_rows):
            r1 = min(rows, r0 + chunk_rows)
            n = r1 - r0
            s_buf = pad_send[:, :n]
            r_buf = pad_recv[:, :n]
            if not s_buf.is_contiguous():
                s_buf = torch.empty(
                    (self.world_size, n, *lead[1:], pad_cols),
                    dtype=ref.dtype,
                    device=ref.device,
                )
                r_buf = torch.empty_like(s_buf)
            for peer in range(self.world_size):
                if peer != self.rank:
                    src = send[peer][r0:r1]
                    s_buf[peer][..., : src.shape[-1]].copy_(src)
            if not _roce_should_exchange(roce_comm, s_buf, r_buf):
                return False
            roce_comm.exchange_into(s_buf, r_buf)
            for peer in range(self.world_size):
                if peer != self.rank:
                    dst = recv[peer][r0:r1]
                    dst.copy_(r_buf[peer][..., : dst.shape[-1]])
        return True

    def exchange_into(self, send: torch.Tensor, recv) -> None:
        """Exchange ``send[peer]`` into ``recv[peer]`` for every peer ``!= rank``."""
        from spark_ds41.tilelang.collectives import exchange_into

        dev_comm = get_tp_group().device_communicator
        comm = dev_comm.pynccl_comm
        roce_comm = _tp_roce_comm()
        if (
            isinstance(recv, torch.Tensor)
            and roce_comm is not None
            and _roce_should_exchange(roce_comm, send, recv)
        ):
            roce_comm.exchange_into(send, recv)
            return
        if self._roce_exchange_list(roce_comm, send, recv):
            return
        if comm is None or getattr(comm, "disabled", False):
            shape_desc = (
                tuple(send.shape)
                if isinstance(send, torch.Tensor)
                else [tuple(t.shape) for t in send]
            )
            dtype_desc = (
                send.dtype
                if isinstance(send, torch.Tensor)
                else (send[0].dtype if send else None)
            )
            raise RuntimeError(
                f"SparkNet RoCE-only policy cannot exchange {shape_desc} {dtype_desc}"
            )
        exchange_into(comm, send, recv, self.rank, self.world_size)

    def exchange_many_into(self, *pairs) -> None:
        """Exchange multiple `(send, recv)` pairs in one collective group when possible."""
        if not pairs:
            return
        if (
            len(pairs) == 1
            or not model_parallel_is_initialized()
            or type(self).exchange_into is not _DEFAULT_EXCHANGE_INTO
            or "exchange_into" in self.__dict__
        ):
            for send, recv in pairs:
                self.exchange_into(send, recv)
            return
        from spark_ds41.tilelang import collectives

        dev_comm = get_tp_group().device_communicator
        comm = dev_comm.pynccl_comm
        roce_comm = _tp_roce_comm()
        nccl_pairs = []
        for send, recv in pairs:
            if (
                isinstance(recv, torch.Tensor)
                and roce_comm is not None
                and _roce_should_exchange(roce_comm, send, recv)
            ):
                roce_comm.exchange_into(send, recv)
            elif self._roce_exchange_list(roce_comm, send, recv):
                pass
            else:
                nccl_pairs.append((send, recv))
        if not nccl_pairs:
            return
        if comm is None or getattr(comm, "disabled", False):
            raise RuntimeError(
                f"SparkNet RoCE-only policy cannot exchange {len(nccl_pairs)} pair(s) without PyNCCL"
            )
        if (
            len(nccl_pairs) == 1
            or (self.world_size == 4 and collectives.ring4_relay())
            or not hasattr(comm, "group_start")
        ):
            for send, recv in nccl_pairs:
                collectives.exchange_into(
                    comm, send, recv, self.rank, self.world_size
                )
            return
        comm.group_start()
        for send, recv in nccl_pairs:
            for peer in range(self.world_size):
                if peer != self.rank:
                    collectives._send(comm, send[peer], peer)
                    collectives._recv(comm, recv[peer], peer)
        comm.group_end()

    def exchange_many_ring4_phased(
        self, side: torch.cuda.Stream, *pairs
    ) -> torch.cuda.Event | None:
        """Run grouped 2-phase ring4_relay on ``side`` and return an event recorded
        after Phase 1 (when recv[nxt] and recv[prv] are ready), or None if fallback."""
        if (
            self.world_size != 4
            or not model_parallel_is_initialized()
            or not all(isinstance(recv, torch.Tensor) for _, recv in pairs)
        ):
            return None
        from spark_ds41.tilelang import collectives

        if not collectives.ring4_relay():
            return None
        roce_comm = _tp_roce_comm()
        if roce_comm is not None and any(
            _roce_should_exchange(roce_comm, send, recv) for send, recv in pairs
        ):
            return None
        dev_comm = get_tp_group().device_communicator
        comm = dev_comm.pynccl_comm
        if comm is None or getattr(comm, "disabled", False) or not hasattr(comm, "group_start"):
            return None
        ev_p1 = torch.cuda.Event(enable_timing=False)
        with torch.cuda.stream(side):
            collectives.exchange_many_into_ring4(
                comm,
                pairs,
                self.rank,
                self.world_size,
                phase1_event=ev_p1,
                stream=side,
            )
        return ev_p1


_DEFAULT_GATHER_MXFP8 = SPRows.gather_mxfp8
_DEFAULT_EXCHANGE_INTO = SPRows.exchange_into
SPRows._DEFAULT_GATHER_MXFP8 = _DEFAULT_GATHER_MXFP8
SPRows._DEFAULT_EXCHANGE_INTO = _DEFAULT_EXCHANGE_INTO


# The attention's WO projection is reduce-scattered in two slices from this many
# tokens, so half its reduce-scatter runs under the other half's projection.
WO_SLICE_TOKENS = 2048


def wo_slices(num_tokens: int) -> int:
    """Slices of a sequence-parallel WO projection of ``num_tokens`` tokens."""
    return 2 if num_tokens >= WO_SLICE_TOKENS else 1


# The Engram projection's row exchange runs in two slices from this many tokens,
# so each slice's peer exchange runs under this rank's own block and the next slice
# once the per-slice projection GEMM is large enough to amortize weight streaming.
ENGRAM_SLICE_TOKENS = 6144


def engram_slices(num_tokens: int) -> int:
    """Slices of a sequence-parallel Engram projection of ``num_tokens`` tokens."""
    return 2 if num_tokens >= ENGRAM_SLICE_TOKENS else 1


# The MoE output is exchanged in one slice per this many tokens: each slice's
# exchange runs under the combine of the next. A slice's message to a peer is at
# least 1,024 rows at TP4, so an exchange's fixed cost stays small beside it.
MOE_SLICE_TOKENS = 4096


def get_moe_slice_tokens(vllm_config: object = None) -> int:
    """Token budget per slice of an unbanded SP MoE exchange."""
    from spark_ds41.cluster_features import get_additional_config

    config = get_additional_config(vllm_config).get("sp_prefill")
    if isinstance(config, Mapping) and config.get("moe_slice_tokens") is not None:
        tokens = config["moe_slice_tokens"]
        if type(tokens) is not int or tokens < 1:
            raise ValueError("sp_prefill.moe_slice_tokens must be a positive integer")
        return tokens
    return MOE_SLICE_TOKENS


def uneven_full_heads(vllm_config: object = None) -> bool:
    """Whether a shape whose last rank holds fewer heads prefills with all heads on
    every rank. Set per shape: the full weights cost each node about 2 GiB."""
    from spark_ds41.cluster_features import get_additional_config

    config = get_additional_config(vllm_config).get("sp_prefill")
    value = config.get("uneven_full_heads", False) if isinstance(config, Mapping) else False
    if not isinstance(value, bool):
        raise ValueError("sp_prefill.uneven_full_heads must be a boolean")
    return value


def moe_slices(num_tokens: int) -> int:
    """Slices of a sequence-parallel MoE output exchange of ``num_tokens`` tokens."""
    return max(1, num_tokens // get_moe_slice_tokens())


# Results of sequence-parallel steps stay unreduced where the TP group's
# reduce-scatter is the rank-order one (see "Unreduced results"): the TileLang
# family on the RoCE policy.
UNREDUCED = True


def unreduced_enabled() -> bool:
    """Whether this process's SP steps keep their results unreduced."""
    if not UNREDUCED or not model_parallel_is_initialized():
        return False
    comm = get_tp_group().device_communicator
    return bool(getattr(comm, "rank_order_reduce_scatter", False))


def materialize(x):
    """``x``, or the rank-order sum of its parts."""
    from spark_ds41.tilelang.collectives import RankOrderParts

    return x.sum() if isinstance(x, RankOrderParts) else x


_PENDING_BANDED_TAIL: tuple[int, int, object] | None = None


def _set_pending_banded_tail(ptr: int, ready_bands: int, finish_tail) -> None:
    global _PENDING_BANDED_TAIL
    if _PENDING_BANDED_TAIL is not None:
        _, _, prev_finish = _PENDING_BANDED_TAIL
        _PENDING_BANDED_TAIL = None
        prev_finish()
    _PENDING_BANDED_TAIL = (ptr, ready_bands, finish_tail)


def unreduced_parts(x: torch.Tensor, addend: torch.Tensor | None = None):
    """A packed ``(N, L, ...)`` result of an unreduced step as ``RankOrderParts``."""
    global _PENDING_BANDED_TAIL
    from spark_ds41.tilelang.collectives import RankOrderParts

    ready_bands = 0
    finish_tail = None
    if _PENDING_BANDED_TAIL is not None:
        ptr, rb, ft = _PENDING_BANDED_TAIL
        if x.data_ptr() == ptr:
            _PENDING_BANDED_TAIL = None
            ready_bands = rb
            finish_tail = ft
        else:
            _PENDING_BANDED_TAIL = None
            ft()
    return RankOrderParts(
        x, addend=addend, ready_bands=ready_bands, finish_tail=finish_tail
    )


def can_project_exchange_banded_current(
    bands: int, hidden: int, dtype: torch.dtype
) -> bool:
    sp = current()
    return sp is not None and sp.can_project_exchange_banded(bands, hidden, dtype)


def project_reduce_scatter_current(
    project, rows, padded_rows, row_shape, dtype, device, then=None
) -> torch.Tensor:
    """The MoE runner's reduce-scatter hook: ``project_reduce_scatter`` over the
    rows of the active SP forward (``activate``). ``project`` is the experts'
    combine, so each block is combined straight into its exchange slot, and the
    exchange runs in ``moe_slices`` slices under the rest of the combine."""
    sp = current()
    if (
        sp is None
        or rows not in (sp.num_tokens, sp.padded_rows)
        or sp.padded_rows != padded_rows
    ):
        raise RuntimeError(
            f"SP reduce-scatter of {rows} rows ({padded_rows} padded) outside its "
            f"forward ({sp})"
        )
    banded_run = getattr(project, "_sp_banded_run", None)
    if banded_run is not None:
        bands = int(getattr(project, "_sp_banded_count", 4))
        assert len(row_shape) == 1
        return sp.project_exchange_banded(
            banded_run, bands, int(row_shape[0]), dtype, device, then=then
        )
    return sp.project_reduce_scatter(
        project,
        row_shape,
        dtype,
        device,
        slices=moe_slices(rows),
        then=then,
        per_block=True,
    )


_SIDE_STREAMS: dict = {}
_GATHER_EVENTS: dict = {}


def _next_gather_events(
    device: torch.device,
) -> tuple[torch.cuda.Event, torch.cuda.Event]:
    """Next per-collective (ready, done) CUDA event pair from a ring on ``device``."""
    entry = _GATHER_EVENTS.get(device)
    if entry is None:
        with torch.cuda.device(device):
            ring = [(torch.cuda.Event(), torch.cuda.Event()) for _ in range(16)]
        idx = 0
    else:
        ring, idx = entry
    pair = ring[idx]
    _GATHER_EVENTS[device] = (ring, (idx + 1) % len(ring))
    return pair


def _tp_roce_comm():
    """The TP group's one-shot RoCE communicator when active, else None."""
    try:
        dev_comm = get_tp_group().device_communicator
    except Exception:
        return None
    roce_comm = getattr(dev_comm, "roce_ar_comm", None)
    if roce_comm is None or getattr(roce_comm, "disabled", False):
        return None
    return roce_comm


def _tp_direct_mesh():
    """The TP group's Zero-SM DirectMesh runtime when active, else None."""
    roce_comm = _tp_roce_comm()
    if roce_comm is None:
        return None
    mesh = getattr(roce_comm, "direct_mesh", None)
    if mesh is None or getattr(mesh, "failed", False):
        return None
    return mesh


_PENDING_SIDE_MESH_EVENTS: dict[torch.device, torch.cuda.Event] = {}


def _norm_cuda_dev(device: torch.device) -> torch.device:
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return device


def record_side_mesh_event(device: torch.device, event: torch.cuda.Event) -> None:
    """Track a side-stream event whose work may use DirectMesh exchange arena."""
    if device.type == "cuda":
        _PENDING_SIDE_MESH_EVENTS[_norm_cuda_dev(device)] = event


def clear_side_mesh_event(
    device: torch.device, event: torch.cuda.Event | None = None
) -> None:
    """Clear a tracked side-stream DirectMesh event once main has awaited it."""
    if device.type != "cuda":
        return
    key = _norm_cuda_dev(device)
    if event is None or _PENDING_SIDE_MESH_EVENTS.get(key) is event:
        _PENDING_SIDE_MESH_EVENTS.pop(key, None)


def await_side_mesh_event(device: torch.device) -> None:
    """Ensure any prior side-stream DirectMesh exchange retired before reuse."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return
    key = _norm_cuda_dev(device)
    ev = _PENDING_SIDE_MESH_EVENTS.pop(key, None)
    if ev is not None:
        torch.cuda.current_stream(key).wait_event(ev)


def detach_from_direct_mesh_slab(tensor: torch.Tensor) -> torch.Tensor:
    """Clone tensor when its backing memory aliases DirectMesh reusable UMA slab."""
    if not isinstance(tensor, torch.Tensor) or tensor.numel() == 0:
        return tensor
    mesh = _tp_direct_mesh()
    if mesh is None:
        return tensor
    slab = getattr(mesh, "slab_tensor", None)
    if not isinstance(slab, torch.Tensor) or slab.numel() == 0:
        return tensor
    if tensor.device != slab.device:
        return tensor
    s_lo = slab.data_ptr()
    s_hi = s_lo + slab.numel() * slab.element_size()
    t_ptr = tensor.data_ptr()
    t_storage = tensor.untyped_storage().data_ptr()
    if (s_lo <= t_ptr < s_hi) or (s_lo <= t_storage < s_hi):
        return tensor.clone()
    return tensor


def _tp_pynccl_comm():
    """The TP group's PyNCCL communicator when active, else None."""
    try:
        dev_comm = get_tp_group().device_communicator
    except Exception:
        return None
    comm = getattr(dev_comm, "pynccl_comm", None)
    if comm is None or getattr(comm, "disabled", False):
        return None
    return comm


def _roce_should_exchange(
    roce_comm, send: torch.Tensor, recv: torch.Tensor
) -> bool:
    should_ex = getattr(roce_comm, "should_exchange", None)
    if should_ex is None or getattr(roce_comm, "exchange_into", None) is None:
        return False
    try:
        return bool(should_ex(send, recv))
    except TypeError:
        return bool(should_ex(send))


def _side_stream(device: torch.device) -> torch.cuda.Stream:
    """One high-priority stream per device for overlapped side-stream work."""
    if device not in _SIDE_STREAMS:
        _SIDE_STREAMS[device] = torch.cuda.Stream(device, priority=-1)
    return _SIDE_STREAMS[device]


def reduce_scatter_embedding(
    embed_mod, input_ids: torch.Tensor, padded_rows: int, *, on_launched=None
) -> torch.Tensor | None:
    """Pipelined Zero-SM DirectMesh embedding reduce-scatter for SP prefill.

    Looks up this rank's vocabulary shard directly into DirectMesh's banded
    send/recv buffers in row slices (overlapping lookup with RDMA exchange and
    avoiding the full-sequence 160 MiB buffer and chunked PyTorch adds), then
    reduces each slice in exact rank order via ``collectives.rank_order_sum``.
    Returns ``None`` when DirectMesh cannot handle the shape so the caller falls
    back to ``embed_mod.forward_reduce_scatter``.
    """
    if (
        not model_parallel_is_initialized()
        or not torch.cuda.is_available()
        or torch.cuda.is_current_stream_capturing()
        or input_ids.ndim != 1
        or not input_ids.is_cuda
    ):
        return None
    mesh = _tp_direct_mesh()
    if mesh is None:
        return None
    qmethod = getattr(embed_mod, "quant_method", None)
    par_emb = getattr(qmethod, "parallel_embedding", None)
    if not callable(par_emb):
        return None
    tp = get_tp_group()
    world, rank = tp.world_size, tp.rank_in_group
    rows = int(input_ids.shape[0])
    if world < 2 or padded_rows < rows or padded_rows % world != 0:
        return None
    local = padded_rows // world
    if local < 256:
        return None
    hidden = int(
        getattr(embed_mod, "packed_bf16_in_features", embed_mod.weight.shape[1])
    )
    dtype = (
        torch.bfloat16
        if hasattr(embed_mod, "packed_bf16_exponent_base")
        else embed_mod.weight.dtype
    )
    slices = 0
    for cand in (4, 8, 16):
        if local % cand == 0 and mesh.can_banded_exchange(
            cand, local // cand, (hidden,), dtype
        ):
            slices = cand
            break
    if slices == 0:
        return None

    from spark_ds41.tilelang import collectives, columns

    s_rows = local // slices
    session = mesh.banded_exchange(slices, s_rows, (hidden,), dtype)
    for s in range(slices):
        send_buf = session.send_buf(s)
        recv_self = session.recv_self_buf(s)
        for owner in range(world):
            g0 = owner * local + s * s_rows
            g1 = g0 + s_rows
            real = max(0, min(g1, rows) - g0)
            dst = recv_self if owner == rank else send_buf[owner]
            if real > 0:
                par_emb(embed_mod, input_ids[g0 : g0 + real], out=dst[:real])
            if real < s_rows:
                columns.zero_(dst[real:])
        session.launch(s)
    if on_launched is not None:
        on_launched()
    parts = session.finish()  # (slices, world, s_rows, hidden)
    out = torch.empty((local, hidden), dtype=dtype, device=input_ids.device)
    for s in range(slices):
        collectives.rank_order_sum(
            [parts[s, r] for r in range(world)],
            out=out[s * s_rows : (s + 1) * s_rows],
        )
    return out


def plan_rows(
    num_tokens: int,
    min_rows: int,
    world_size: int,
    rank: int,
    unreduced: bool = False,
) -> SPRows | None:
    """The SP row layout for a forward of ``num_tokens`` tokens, or None."""
    if min_rows <= 0 or world_size <= 1 or num_tokens < min_rows:
        return None
    if not 0 <= rank < world_size:
        raise ValueError(f"TP rank {rank} is outside world size {world_size}")
    return SPRows(num_tokens, world_size, rank, unreduced)


_ROWS: ContextVar[SPRows | None] = ContextVar("ds41_prefill_sp_rows", default=None)
_PENDING_ENGRAM_PREFETCH: list[object | None] = [None]


def set_engram_prefetch(fn) -> None:
    """Register a one-shot Engram SP gather+A2A prefetch callback for the active layer's attn."""
    _PENDING_ENGRAM_PREFETCH[0] = fn


def pop_engram_prefetch():
    """Pop and return any pending one-shot Engram prefetch callback."""
    fn = _PENDING_ENGRAM_PREFETCH[0]
    _PENDING_ENGRAM_PREFETCH[0] = None
    return fn


def current() -> SPRows | None:
    """The SP rows of the attention call in progress, if any."""
    return _ROWS.get()


@contextmanager
def activate(rows: SPRows) -> Iterator[None]:
    """Expose ``rows`` across the opaque attention op and MoE runner boundaries."""
    token = _ROWS.set(rows)
    try:
        yield
    finally:
        _ROWS.reset(token)
