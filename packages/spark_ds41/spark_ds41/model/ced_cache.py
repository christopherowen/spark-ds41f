# SPDX-License-Identifier: Apache-2.0
"""Keep the CED prompt replay budget separate from physical SWA retention."""

from dataclasses import dataclass

from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import ManagerConfig


class CEDWindowManager(SlidingWindowManager):
    @dataclass(frozen=True, slots=True, kw_only=True)
    class Params(SlidingWindowManager.Params):
        replay_tokens: int

    @classmethod
    def prefix_replay_tokens(cls, config: ManagerConfig) -> int:
        params = config.params
        assert isinstance(params, cls.Params)
        if not params.bounded_replay:
            return 0
        return max(params.sliding_window, params.replay_tokens)
