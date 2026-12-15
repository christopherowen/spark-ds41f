# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Copy drafts beside DSpark (``SpeculativeConfig.copy_drafts``), on wherever
DSpark verifies greedy drafts adaptively.

After DSpark drafts, each request whose context ends with text it has seen
before (an exact suffix match of at least ``min_match`` tokens over its own
prompt and output) takes its best continuation (see ``tilelang_copy``) in place
of DSpark's drafts, up to its cap; every other request keeps DSpark's. The copy's
confidences (the request's acceptance estimate at every draft) enter adaptive
verification's budget beside DSpark's, which decides how many rows a step
verifies; verification commits only the target's own tokens, so drafts change
the speed, never the text.

Everything is the request's own: the history is its row of the request state
up to its length, and its copy state (cap, acceptance estimate, pending
proposal) lives in its slot, reset when a request takes the slot. Nothing is
read from or kept for any other request.

The scheduler lays out a request's rows before the step that follows its
proposal is verified (async scheduling): each proposal also reports
``alloc``, the drafts of the proposal after it if this one is accepted in full,
which the scheduler gives the request's step after next (within its decode-row
envelope), and the planned confidences the budget reads at that step.

A step's copy work reads only the committed history and the copy state, never
DSpark's drafts. ``prepare_alloc`` runs the match, state's update, choice and
allocation on the current model stream before DSpark. Its allocation is still
delivered asynchronously on the output copy stream; ``propose`` writes the
proposals after DSpark on the model stream.
"""

import logging
import os
from typing import Any

import torch

from vllm.config.speculative import CopyDraftsConfig
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.utils import CpuGpuBuffer
from spark_ds41.sampling import tilelang_inputs
from spark_ds41.sampling import tilelang_copy
from vllm.v1.worker.gpu.states import RequestState

logger = logging.getLogger(__name__)


class CopyDrafter:
    def __init__(
        self,
        config: CopyDraftsConfig,
        req_states: RequestState,
        num_draft_steps: int,
        device: torch.device,
    ):
        self.config = config
        self.req_states = req_states
        self.min_match = config.min_match
        self.initial = config.initial_drafts
        # The verification lookahead: the request state's draft width.
        self.lookahead = req_states.num_speculative_steps
        assert self.lookahead == max(config.max_drafts, num_draft_steps)
        self.num_draft_steps = num_draft_steps
        max_reqs = req_states.max_num_reqs
        columns = tilelang_copy.STATE_COLUMNS
        # Per slot: (cap doublings, drafts of the pending copy proposal) and
        # (accepted, judged) drafts, decayed. All zero is a request's start.
        self.int_state = torch.zeros(
            (max_reqs, columns), dtype=torch.int32, device=device
        )
        self.float_state = torch.zeros(
            (max_reqs, columns), dtype=torch.float32, device=device
        )
        # Strictly per-slot 8-stride 8-gram hash index for >32K contexts, and
        # each slot's (indexed_upto, generation) state. Slot reuse bumps the
        # 14-bit generation tag instead of zeroing 512 KiB; only wraparound
        # (once every 16,383 indexed requests on a slot) clears hash_table.
        self.indexed_upto = torch.zeros(
            (max_reqs, tilelang_copy.INDEX_STATE_COLUMNS),
            dtype=torch.int32,
            device=device,
        )
        self.indexed_upto[:, 1] = 1
        self.hash_table = torch.zeros(
            (max_reqs, tilelang_copy.HASH_TABLE_WIDTH),
            dtype=torch.int32,
            device=device,
        )
        # The step's packed int64 chunk scores, in batch order.
        self.sources = torch.full(
            (max_reqs, tilelang_copy.CHUNKS),
            -1,
            dtype=torch.int64,
            device=device,
        )
        self.drafts = torch.zeros(
            (max_reqs, self.lookahead), dtype=torch.int64, device=device
        )
        self.confidences = torch.zeros(
            (max_reqs, self.lookahead), dtype=torch.float32, device=device
        )
        self.planned = torch.zeros_like(self.confidences)
        # Ring of pre-allocated buffers and events for async output delivery of
        # alloc without per-step tensor or event allocation.
        self._ring_size = 3
        self._ring_idx = 0
        self._alloc_buffers = [
            CpuGpuBuffer(max_reqs, dtype=torch.int32, device=device)
            for _ in range(self._ring_size)
        ]
        self._ring_events = [
            torch.cuda.Event(blocking=True) for _ in range(self._ring_size)
        ]
        self.alloc = self._alloc_buffers[0].gpu
        # The step's choice per request (source, offered drafts, next drafts) and
        # acceptance estimate, from prepare_alloc for propose, in batch order.
        self.chosen = torch.zeros(
            (max_reqs, tilelang_copy.CHOSEN_COLUMNS), dtype=torch.int32, device=device
        )
        self.estimates = torch.zeros(max_reqs, dtype=torch.float32, device=device)
        # A step that verified no drafts: nothing to judge.
        self._no_drafts = torch.zeros(max_reqs, dtype=torch.int32, device=device)
        self._new_rows: list[int] = []
        # Host-side per-slot generation tracking: bump generation on reuse of
        # an indexed slot instead of zeroing its 512 KiB hash_table row.
        self._slot_indexed: list[bool] = [False] * max_reqs
        self._slot_gen: list[int] = [1] * max_reqs
        self._hybrid = None
        self._hybrid_match_idx: torch.Tensor | None = None
        if os.environ.get("SPARK_DS41F_HYBRID_COPY", "0") == "1":
            self._init_hybrid(max_reqs, device)

    def _init_hybrid(self, max_reqs: int, device: torch.device) -> None:
        from spark_ds41.sampling.tilelang_hybrid_copy import (
            HybridCopyExtension,
            build_dsml_rules_from_tokenizer,
        )

        shared_corpus = os.environ.get("SPARK_DS41F_HYBRID_SHARED_CORPUS", "0") == "1"
        rules = []
        tok_path = os.environ.get("SPARK_DS41F_TOKENIZER_PATH")
        if tok_path:
            try:
                from transformers import AutoTokenizer

                tok = AutoTokenizer.from_pretrained(tok_path, local_files_only=True)
                rules = build_dsml_rules_from_tokenizer(tok)
            except Exception as exc:
                logger.warning(
                    "[hybrid_copy] failed to load DSML rules from %s: %s",
                    tok_path,
                    exc,
                )
        self._hybrid = HybridCopyExtension(
            max_reqs=max_reqs,
            max_seq=int(self.req_states.all_token_ids.gpu.shape[1]),
            lookahead=self.lookahead,
            dspark_steps=self.num_draft_steps,
            min_full_match=self.min_match,
            shared_corpus=shared_corpus,
            dsml_rules=rules,
            device=device,
        )
        self._hybrid_match_idx = torch.full(
            (max_reqs,), -1, dtype=torch.int64, device=device
        )
        logger.info(
            "[hybrid_copy] enabled HybridCopyExtension (lookahead=%d, dspark=%d, "
            "shared_corpus=%s, dsml_rules=%d)",
            self.lookahead,
            self.num_draft_steps,
            shared_corpus,
            len(rules),
        )

    def register_warmups(self) -> None:
        """Declare the copy kernels and the copy state's reset."""
        tilelang_inputs.declare(
            lambda: (
                tilelang_copy.copy_calls(
                    self.min_match, self.lookahead, self.num_draft_steps, self.initial
                )
                + tilelang_inputs.fill_rows_calls(torch.int64, torch.int32)
                + tilelang_inputs.fill_rows_calls(torch.int64, torch.float32)
                + tilelang_inputs.scatter_rows_calls(torch.int64, torch.int32, False)
            )
        )

    def add_request(self, req_idx: int) -> None:
        self._new_rows.append(req_idx)

    def apply_staged_writes(self) -> None:
        """Reset the new requests' copy state and advance per-slot hash
        generation: nothing of a slot's previous request carries over, without
        zeroing 512 KiB of hash_table except on 14-bit generation wraparound."""
        if self._new_rows:
            device = self.int_state.device
            rows = async_tensor_h2d(self._new_rows, dtype=torch.int64, device=device)
            tilelang_inputs.fill_rows(rows, self.int_state, 0)
            tilelang_inputs.fill_rows(rows, self.float_state, 0.0)
            if self._hybrid is not None:
                self._hybrid.reset_slots(rows)
            wrap_rows: list[int] = []
            idx_state_rows: list[list[int]] = []
            for r in self._new_rows:
                if self._slot_indexed[r]:
                    nxt = self._slot_gen[r] + 1
                    if nxt > tilelang_copy._HASH_MAX_GEN:
                        nxt = 1
                        wrap_rows.append(r)
                    self._slot_gen[r] = nxt
                    self._slot_indexed[r] = False
                idx_state_rows.append([0, self._slot_gen[r], 0, 0])
            idx_state = async_tensor_h2d(
                idx_state_rows, dtype=torch.int32, device=device
            )
            tilelang_inputs.scatter_rows(rows, idx_state, self.indexed_upto, gather=False)
            if wrap_rows:
                wrap_t = (
                    rows
                    if len(wrap_rows) == len(self._new_rows)
                    else async_tensor_h2d(wrap_rows, dtype=torch.int64, device=device)
                )
                tilelang_inputs.fill_rows(wrap_t, self.hash_table, 0)
            self._new_rows.clear()

    def _slots_needing_index(self) -> list[int] | None:
        """Return active slots whose length may exceed ``_DENSE_SCAN_LIMIT``
        using host-side upper bounds (zero GPU sync), or ``None`` if host
        bounds are unavailable (caller must index conservatively)."""
        max_seq_len = getattr(self.req_states, "max_seq_len", None)
        active = getattr(self.req_states, "req_id_to_index", None)
        if max_seq_len is None or not active:
            return None
        prefill_len = getattr(self.req_states, "prefill_len", None)
        prefill_np = getattr(prefill_len, "np", None)
        computed_np = getattr(self.req_states, "num_computed_tokens_np", None)
        limit = tilelang_copy._DENSE_SCAN_LIMIT
        margin = 4 * self.lookahead + 64
        need: list[int] = []
        any_populated = False
        for slot in active.values():
            cap = int(max_seq_len[slot])
            if cap <= 0:
                continue
            any_populated = True
            if prefill_np is not None and computed_np is not None:
                p_len = int(prefill_np[slot])
                c_len = int(computed_np[slot])
                if p_len > 0 or c_len > 0:
                    est = min(cap, max(p_len, c_len) + margin)
                else:
                    est = cap
            else:
                est = cap
            if est > limit:
                need.append(slot)
        if not any_populated:
            return None
        return need

    def prepare_alloc(
        self,
        idx_mapping: torch.Tensor,
        num_sampled: torch.Tensor,
        verified: torch.Tensor | None,
        dead_row_cut: torch.Tensor | None,
        *,
        match_idx_mapping: torch.Tensor | None = None,
    ) -> None:
        """Match the batch's updated histories, update their copy state from this
        step's verification, and write the step's choice and ``alloc[:num_reqs]``,
        so the async output copy does not wait behind the drafter.

        The work and the later ``propose`` run on the current model stream, so
        the choice/state are ordered without a separate readiness event. The
        allocation's asynchronous host copy is attached before DSpark runs.
        """
        self._ring_idx = (self._ring_idx + 1) % self._ring_size
        self.alloc = self._alloc_buffers[self._ring_idx].gpu
        num_reqs = idx_mapping.shape[0]
        if verified is None:
            verified = self._no_drafts[:num_reqs]
        self._prepare(
            idx_mapping, match_idx_mapping, num_sampled, verified, dead_row_cut
        )

    def _prepare(
        self,
        idx_mapping: torch.Tensor,
        match_idx_mapping: torch.Tensor | None,
        num_sampled: torch.Tensor,
        verified: torch.Tensor,
        dead_row_cut: torch.Tensor | None,
    ) -> None:
        num_reqs = idx_mapping.shape[0]
        total_len = self.req_states.total_len.gpu
        sources = self.sources[:num_reqs]
        match_idx = idx_mapping if match_idx_mapping is None else match_idx_mapping
        need_index = self._slots_needing_index()
        if need_index is None:
            for i in range(len(self._slot_indexed)):
                self._slot_indexed[i] = True
            tilelang_copy.copy_index(
                match_idx,
                self.req_states.all_token_ids.gpu,
                total_len,
                self.indexed_upto,
                self.hash_table,
            )
        elif need_index:
            for slot in need_index:
                self._slot_indexed[slot] = True
            tilelang_copy.copy_index(
                match_idx,
                self.req_states.all_token_ids.gpu,
                total_len,
                self.indexed_upto,
                self.hash_table,
            )
        tilelang_copy.copy_match(
            match_idx,
            self.req_states.all_token_ids.gpu,
            total_len,
            sources,
            self.min_match,
            self.lookahead,
            indexed_upto=self.indexed_upto,
            hash_table=self.hash_table,
        )
        tilelang_copy.copy_alloc(
            idx_mapping,
            total_len,
            sources,
            num_sampled,
            verified,
            verified if dead_row_cut is None else dead_row_cut,
            self.int_state,
            self.float_state,
            self.chosen[:num_reqs],
            self.estimates[:num_reqs],
            self.alloc[:num_reqs],
            self.min_match,
            self.lookahead,
            self.num_draft_steps,
            self.initial,
            indexed_upto=self.indexed_upto,
        )
        if self._hybrid is not None:
            assert self._hybrid_match_idx is not None
            self._hybrid_match_idx[:num_reqs].copy_(match_idx)
            self._hybrid.update_corpus(
                match_idx,
                self.req_states.all_token_ids.gpu,
                total_len,
            )
            h_alloc = self._hybrid.prepare_alloc(
                match_idx,
                self.req_states.all_token_ids.gpu,
                total_len,
                self.alloc[:num_reqs],
                num_sampled=num_sampled,
            )
            self.alloc[:num_reqs].copy_(h_alloc)

    def attach_async_output(
        self,
        async_output: Any,
        num_reqs: int,
        copy_stream: torch.cuda.Stream,
        main_stream: torch.cuda.Stream,
    ) -> None:
        """Queue async D2H copy of this step's ``alloc`` using pre-allocated ring
        buffers and events."""
        idx = self._ring_idx
        async_output.attach_copy_draft_alloc(
            self._alloc_buffers[idx],
            copy_stream,
            main_stream,
            num_reqs=num_reqs,
            alloc_event=self._ring_events[idx],
        )

    def propose(
        self,
        idx_mapping: torch.Tensor,
        dspark_drafts: torch.Tensor,
        dspark_confidences: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The batch's drafts, confidences and planned confidences
        (``[num_reqs, lookahead]``), from this step's ``prepare_alloc``.

        Args:
            idx_mapping: The batch's request slots, as ``prepare_alloc``'s.
            dspark_drafts: DSpark's drafts, ``[num_reqs, num_draft_steps]``.
            dspark_confidences: Their confidences (``[>= num_reqs, steps]``).
        """
        num_reqs = idx_mapping.shape[0]
        drafts = self.drafts[:num_reqs]
        confidences = self.confidences[:num_reqs]
        planned = self.planned[:num_reqs]
        tilelang_copy.copy_apply(
            idx_mapping,
            self.req_states.all_token_ids.gpu,
            self.chosen[:num_reqs],
            self.estimates[:num_reqs],
            self.int_state,
            dspark_drafts[:num_reqs],
            dspark_confidences[:num_reqs, : self.num_draft_steps],
            drafts,
            confidences,
            planned,
        )
        if self._hybrid is not None:
            assert self._hybrid_match_idx is not None
            h_drafts, h_conf, h_src = self._hybrid.propose(
                self._hybrid_match_idx[:num_reqs],
                self.req_states.all_token_ids.gpu,
                self.req_states.total_len.gpu,
                self.chosen[:num_reqs],
                drafts,
                confidences,
                dspark_drafts[:num_reqs],
                dspark_confidences[:num_reqs, : self.num_draft_steps],
            )
            drafts.copy_(h_drafts)
            confidences.copy_(h_conf)
            hybrid_mask = (h_src >= 2).unsqueeze(1)
            torch.where(hybrid_mask, h_conf, planned, out=planned)
        return drafts, confidences, planned
