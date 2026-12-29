# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import numpy as np
import torch

from vllm.sampling_params import SamplingParams
from spark_ds41.sampling import tilelang_inputs
from vllm.v1.worker.gpu import buffer_utils
from vllm.v1.worker.gpu.buffer_utils import UvaBackedTensor
from spark_ds41.sampling.gumbel import apply_temperature
from spark_ds41.sampling.min_p import apply_min_p
from spark_ds41.sampling.tilelang_topk_topp import apply_top_k_top_p

NO_LOGPROBS = -1
_NP_INT64_MIN = np.iinfo(np.int64).min
_NP_INT64_MAX = np.iinfo(np.int64).max


def unseeded_request_seed_rng(seed: int | None) -> np.random.Generator:
    """The generator of unseeded requests' seeds for configured seed ``seed``
    (ModelConfig.seed, the value the worker passes to set_random_seed).

    It depends on nothing rank-local, so every TP rank draws the same seed for
    each unseeded request, and a different ``--seed`` gives a different stream.
    ``None`` (no configured seed) is vLLM's default seed, 0.
    """
    return np.random.default_rng(0 if seed is None else int(seed) % (1 << 64))


class SamplingStates:
    def __init__(
        self,
        max_num_reqs: int,
        vocab_size: int,
        seed: int | None = None,
        draft_temperature_scale: float = 1.0,
    ):
        self.max_num_reqs = max_num_reqs
        self.vocab_size = vocab_size
        self.draft_temperature_scale = float(draft_temperature_scale)

        # Kernels read these from host memory. A step is prepared as soon as the tokens of the
        # step two before it have left, and that one's drafter, or another rank's sampler, may
        # still read its settings then. So one buffer more than steps are in flight: what the
        # step three before used is done on every rank, because the tokens that left needed it.
        def per_step(dtype: torch.dtype) -> UvaBackedTensor:
            return UvaBackedTensor(
                max_num_reqs, dtype, buffer_utils._DEFAULT_MAX_CONCURRENCY + 1
            )

        self.temperature = per_step(torch.float32)
        self.draft_temperature = (
            self.temperature
            if self.draft_temperature_scale == 1.0
            else per_step(torch.float32)
        )
        self.top_k = per_step(torch.int32)
        self.top_p = per_step(torch.float32)
        self.min_p = per_step(torch.float32)
        self.seeds = per_step(torch.int64)
        # Tracks whether `seed` was set explicitly by the user, so callers
        # can fall back from RNG paths that don't honor per-request seeds.
        self.seeds_set = np.zeros(max_num_reqs, dtype=bool)
        # Dedicated lockstep generator so unseeded requests draw identical
        # per-request seeds across TP ranks regardless of rank-local callers
        # touching the process-global NumPy RNG, keyed by the configured seed.
        self._seed_rng = unseeded_request_seed_rng(seed)

        # Initialize top_k and top_p manually because 0 is an invalid value for them.
        self.top_k.np.fill(self.vocab_size)
        self.top_k.copy_to_uva()
        self.top_p.np.fill(1.0)
        self.top_p.copy_to_uva()

        self.num_logprobs = np.empty(self.max_num_reqs, dtype=np.int32)
        # -1 means no logprobs are requested.
        self.num_logprobs.fill(NO_LOGPROBS)

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> None:
        self.temperature.np[req_idx] = sampling_params.temperature
        draft_temperature = getattr(self, "draft_temperature", self.temperature)
        if draft_temperature is not self.temperature:
            draft_temperature.np[req_idx] = (
                sampling_params.temperature * getattr(self, "draft_temperature_scale", 1.0)
            )
        self.top_p.np[req_idx] = sampling_params.top_p
        top_k = sampling_params.top_k
        if top_k <= 0 or top_k > self.vocab_size:
            top_k = self.vocab_size
        self.top_k.np[req_idx] = top_k
        self.min_p.np[req_idx] = sampling_params.min_p

        seed = sampling_params.seed
        self.seeds_set[req_idx] = seed is not None
        if seed is None:
            seed_rng = getattr(self, "_seed_rng", None)
            if seed_rng is None:
                seed_rng = unseeded_request_seed_rng(None)
                self._seed_rng = seed_rng
            seed = int(
                seed_rng.integers(_NP_INT64_MIN, _NP_INT64_MAX, dtype=np.int64)
            )
        self.seeds.np[req_idx] = seed

        num_logprobs = sampling_params.logprobs
        if num_logprobs is None:
            num_logprobs = NO_LOGPROBS
        elif num_logprobs == -1:
            num_logprobs = self.vocab_size
        self.num_logprobs[req_idx] = num_logprobs

    def apply_staged_writes(self) -> None:
        self.temperature.copy_to_uva()
        if self.draft_temperature is not self.temperature:
            self.draft_temperature.copy_to_uva()
        self.top_p.copy_to_uva()
        self.top_k.copy_to_uva()
        self.min_p.copy_to_uva()
        self.seeds.copy_to_uva()

    def apply_temperature(
        self,
        logits: torch.Tensor,
        expanded_idx_mapping: torch.Tensor,
        idx_mapping_np: np.ndarray,
    ) -> None:
        temp_np = self.temperature.np[idx_mapping_np]
        if np.all((temp_np == 0.0) | (temp_np == 1.0)):
            # No request requires temperature. Skip the kernel launch.
            return

        apply_temperature(logits, expanded_idx_mapping, self.temperature.gpu)

    def apply_min_p(
        self,
        logits: torch.Tensor,
        expanded_idx_mapping: torch.Tensor,
        idx_mapping_np: np.ndarray,
    ) -> None:
        if np.all(self.min_p.np[idx_mapping_np] == 0.0):
            # No request uses min_p. Skip the kernel launch.
            return
        apply_min_p(logits, expanded_idx_mapping, self.min_p.gpu)

    def get_top_k_top_p(
        self, expanded_idx_mapping: torch.Tensor, idx_mapping_np: np.ndarray
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        do_top_k = np.any(self.top_k.np[idx_mapping_np] != self.vocab_size)
        do_top_p = np.any(self.top_p.np[idx_mapping_np] != 1.0)
        top_k = _gather(self.top_k.gpu, expanded_idx_mapping) if do_top_k else None
        top_p = _gather(self.top_p.gpu, expanded_idx_mapping) if do_top_p else None
        return top_k, top_p

    def register_warmups(self) -> None:
        """Declare ``get_top_k_top_p``'s gathers: int32 top-k and FP32 top-p, by the
        runner's int64 request indices or another caller's int32."""
        tilelang_inputs.declare(
            lambda: [
                call
                for index_dtype in (torch.int32, torch.int64)
                for dtype in (self.top_k.dtype, self.top_p.dtype)
                for call in tilelang_inputs.gather_rows_calls(index_dtype, dtype)
            ]
        )

    def apply_top_k_top_p(
        self,
        logits: torch.Tensor,
        expanded_idx_mapping: torch.Tensor,
        idx_mapping_np: np.ndarray,
    ) -> torch.Tensor:
        top_k, top_p = self.get_top_k_top_p(expanded_idx_mapping, idx_mapping_np)
        if top_k is None and top_p is None:
            return logits
        return apply_top_k_top_p(logits, top_k, top_p)

    def any_greedy(self, idx_mapping_np: np.ndarray) -> bool:
        return bool(np.any(self.temperature.np[idx_mapping_np] == 0.0))

    def any_explicit_seed(self, idx_mapping_np: np.ndarray) -> bool:
        return bool(np.any(self.seeds_set[idx_mapping_np]))

    def max_num_logprobs(self, idx_mapping_np: np.ndarray) -> int:
        return int(np.max(self.num_logprobs[idx_mapping_np]))


def _gather(state: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """``state[index]`` of a per-request state (1-D), as a new tensor, through the
    runner's TileLang row gather: a negative index wraps, as torch's indexing does."""
    out = torch.empty((index.shape[0], 1), dtype=state.dtype, device=index.device)
    tilelang_inputs.gather_rows(index, state.view(-1, 1), out)
    return out.view(-1)
