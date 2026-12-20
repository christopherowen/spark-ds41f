# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the ``turbo`` model selector policy, vLLM serving seams,
KV-cache block-hash isolation, decode MoE tail-expert pruning, host-gated
``</think>`` wrap-up pulsing, and guarded near-tie greedy verification."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
import unittest

from spark_ds41 import cluster_features, turbo

try:
    import pytest
except ImportError:  # pragma: no cover - stdlib unittest host runs
    pytest = None  # type: ignore[assignment]

try:
    import numpy as np
    import torch
except ImportError:  # pragma: no cover - stdlib unittest host runs
    np = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]

try:
    from spark_ds41.direct_io import weightless
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
    from vllm.entrypoints.serve.engine.serving import BaseServing
    from vllm.sampling_params import BeamSearchParams, SamplingParams
    from vllm.v1.core.kv_cache_utils import generate_block_hash_extra_keys

    HAS_VLLM = True
except Exception:  # pragma: no cover - host runs without vllm installed
    HAS_VLLM = False


STOCK = "deepseek-v4.1-flash"
STEERED = "deepseek-v4.1-flash-weightless"
TURBO = "deepseek-v4.1-flash-turbo"


def _vllm_cfg(turbo_block: object = True) -> SimpleNamespace:
    add: dict[str, object] = {}
    if turbo_block is not None:
        add["turbo"] = turbo_block
    return SimpleNamespace(additional_config=add)


class TurboPolicyStdlibTest(unittest.TestCase):
    """Pure-Python policy and schema tests (runnable with stdlib unittest and pytest)."""

    def tearDown(self) -> None:
        turbo.configure_from_vllm_config(_vllm_cfg(None))

    def test_parse_defaults_and_rendered_roundtrip(self) -> None:
        disabled = turbo.parse_turbo_config(None)
        self.assertFalse(disabled.enabled)
        self.assertIsNone(turbo.turbo_model(_vllm_cfg(False)))

        cfg = turbo.parse_turbo_config(True)
        self.assertTrue(cfg.enabled)
        self.assertEqual(cfg.served_model_name, TURBO)
        self.assertEqual(cfg.reasoning_effort, "low")
        self.assertEqual(cfg.thinking_token_budget, 512)
        self.assertEqual(cfg.generation_defaults_dict, {"temperature": 0.0})
        self.assertTrue(cfg.speculative.relax_acceptance)
        self.assertEqual(cfg.speculative.relax_top_k, 4)
        self.assertAlmostEqual(cfg.speculative.relax_max_gap, 0.75)
        self.assertAlmostEqual(cfg.speculative.think_relax_max_gap, 0.35)
        self.assertEqual(cfg.speculative.anti_repeat_window, 512)
        self.assertAlmostEqual(cfg.speculative.dead_rows_tau or 0.0, 0.30)
        self.assertTrue(cfg.moe.enabled)
        self.assertEqual(
            (cfg.moe.anchor_top_k, cfg.moe.draft_top_k, cfg.moe.min_top_k),
            (4, 3, 2),
        )
        self.assertEqual(
            (cfg.moe.preserve_first_layers, cfg.moe.preserve_last_layers),
            (3, 1),
        )

        # Rendered recipe dict with cleared optional fields keeps them cleared.
        rendered_cleared = {
            "enabled": True,
            "served_model_name": "custom-turbo",
            "speculative": {
                "relax_acceptance": True,
                "relax_top_k": 3,
                "relax_max_gap": 0.5,
                "think_relax_max_gap": 0.25,
                "anti_repeat_window": 256,
            },
            "moe": {
                "enabled": True,
                "anchor_top_k": 4,
                "draft_top_k": 3,
                "min_top_k": 2,
                "min_weight_share": 0.1,
                "preserve_first_layers": 2,
                "preserve_last_layers": 2,
            },
        }
        parsed_cleared = turbo.parse_turbo_config(rendered_cleared)
        self.assertEqual(parsed_cleared.served_model_name, "custom-turbo")
        self.assertIsNone(parsed_cleared.reasoning_effort)
        self.assertIsNone(parsed_cleared.thinking_token_budget)
        self.assertEqual(parsed_cleared.generation_defaults, ())
        self.assertIsNone(parsed_cleared.speculative.dead_rows_tau)

    def test_parse_rejects_invalid_configs(self) -> None:
        bad_payloads = (
            "invalid",
            {"unknown_key": 1},
            {"served_model_name": ""},
            {"served_model_name": "bad name"},
            {"served_model_name": "--flag"},
            {"reasoning_effort": "extreme"},
            {"thinking_token_budget": 8},
            {"thinking_token_budget": True},
            {"generation_defaults": {"bad": 1}},
            {"generation_defaults": {"temperature": -0.1}},
            {"generation_defaults": {"top_p": 0.0}},
            {"generation_defaults": {"min_p": 1.2}},
            {"speculative": {"relax_top_k": 1}},
            {"speculative": {"relax_top_k": 17}},
            {"speculative": {"relax_max_gap": 0.3, "think_relax_max_gap": 0.5}},
            {"speculative": {"anti_repeat_window": 4096}},
            {"moe": {"anchor_top_k": 3, "draft_top_k": 4}},
            {"moe": {"draft_top_k": 2, "min_top_k": 3}},
            {"moe": {"min_weight_share": 0.7}},
            {"moe": {"preserve_first_layers": 25, "preserve_last_layers": 20}},
        )
        for bad in bad_payloads:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                turbo.parse_turbo_config(bad)

    def test_mark_anti_spoofing_sampling_and_reasoning_defaults(self) -> None:
        vcfg = _vllm_cfg(True)
        turbo.configure_from_vllm_config(vcfg)
        self.assertIn("turbo", cluster_features.provenance_fingerprint(vcfg))

        # Server mark sets and strips extra_args["spark_turbo"].
        self.assertEqual(turbo.mark(None, True), {turbo.EXTRA_ARGS_KEY: True})
        self.assertEqual(
            turbo.mark({"user_k": 7, turbo.EXTRA_ARGS_KEY: True}, False),
            {"user_k": 7},
        )
        self.assertIsNone(turbo.mark({turbo.EXTRA_ARGS_KEY: True}, False))
        self.assertTrue(
            turbo.is_marked(SimpleNamespace(extra_args={turbo.EXTRA_ARGS_KEY: True}))
        )
        self.assertFalse(turbo.is_marked(SimpleNamespace(extra_args=None)))

        # Stock sampling defaults remain untouched; turbo gets greedy default for n=1
        # and drops temperature=0.0 when n > 1.
        base_defaults = {"temperature": 1.0, "top_p": 1.0}
        self.assertEqual(
            turbo.sampling_defaults(STOCK, base_defaults),
            {"temperature": 1.0, "top_p": 1.0},
        )
        self.assertEqual(
            turbo.sampling_defaults(TURBO, base_defaults, n=1),
            {"temperature": 0.0, "top_p": 1.0},
        )
        self.assertEqual(
            turbo.sampling_defaults(TURBO, base_defaults, n=4),
            {"temperature": 1.0, "top_p": 1.0},
        )

        # Chat reasoning defaults apply only to turbo and yield to explicit caller args.
        extra, effort = turbo.apply_chat_reasoning_defaults(
            STOCK, {}, {}, reasoning_effort=None
        )
        self.assertEqual((extra, effort), ({}, None))

        extra, effort = turbo.apply_chat_reasoning_defaults(
            TURBO, {}, {}, reasoning_effort=None
        )
        self.assertEqual((extra, effort), ({}, "low"))

        # Explicit caller overrides always win.
        self.assertEqual(
            turbo.apply_chat_reasoning_defaults(
                TURBO, {}, {}, reasoning_effort="high"
            ),
            ({}, "high"),
        )
        self.assertEqual(
            turbo.apply_chat_reasoning_defaults(
                TURBO,
                {"thinking": True},
                {},
                reasoning_effort=None,
                has_explicit_thinking=True,
            ),
            ({"thinking": True}, None),
        )
        self.assertEqual(
            turbo.apply_chat_reasoning_defaults(
                TURBO, {}, {"enable_thinking": True}, reasoning_effort=None
            ),
            ({}, None),
        )

        # reasoning_effort="none" disables thinking in template kwargs when omitted.
        none_cfg = _vllm_cfg({"enabled": True, "reasoning_effort": "none"})
        extra_none, effort_none = turbo.apply_chat_reasoning_defaults(
            TURBO, {}, {}, reasoning_effort=None, vllm_config=none_cfg
        )
        self.assertEqual(effort_none, "none")
        self.assertEqual(extra_none, {"thinking": False, "enable_thinking": False})


@unittest.skipUnless(torch is not None and np is not None, "requires torch and numpy")
class TurboKernelReferenceAndIsolationTest(unittest.TestCase):
    """Tests for MoE route pruning, guarded near-tie verification, and budget pulsing."""

    def test_moe_pruning_preserves_stock_prefill_dead_and_renormalizes_turbo(self) -> None:
        from spark_ds41.model.turbo_moe import (
            build_turbo_moe_pruning,
            prune_turbo_routes_reference,
        )

        # Layer protection: L0 is dense, L1..L2 and L39 preserved, L3..L38 covered.
        pruner = build_turbo_moe_pruning(
            num_layers=40,
            moe_layer_indices=range(1, 40),
            max_tokens=32,
            top_k=6,
            turbo_cfg=turbo.parse_turbo_config(True),
        )
        assert pruner is not None
        self.assertNotIn(0, pruner.layers)
        self.assertNotIn(1, pruner.layers)
        self.assertNotIn(2, pruner.layers)
        self.assertNotIn(39, pruner.layers)
        self.assertIn(3, pruner.layers)
        self.assertIn(38, pruner.layers)

        # Mixed 4-row batch:
        # row 0: stock decode (mode 0) -> 0-ULP untouched
        # row 1: turbo anchor (mode 1) -> unsorted weights, keeps top-4 >= 8% share, renormalizes to 2.5
        # row 2: turbo draft (mode 2) -> keeps top-3 >= 8% share (drops tiny 3rd slot < 8%), renormalizes to 2.5
        # row 3: turbo dead draft row (topk_ids[3, 0] == -1, mode 2) -> untouched (-1, 0.0)
        orig_ids = torch.tensor(
            [
                [10, 20, 30, 40, 50, 60],
                [11, 22, 33, 44, 55, 66],
                [12, 23, 34, 45, 56, 67],
                [-1, -1, -1, -1, -1, -1],
            ],
            dtype=torch.int64,
        )
        # Note: deliberately unsorted weights (as biased top-k selection produces).
        orig_w = torch.tensor(
            [
                [0.20, 0.80, 0.15, 0.65, 0.40, 0.30],
                [0.10, 0.90, 0.05, 0.70, 0.45, 0.30],  # sum = 2.50; sorted: 0.90, 0.70, 0.45, 0.30, 0.10, 0.05
                [1.30, 0.95, 0.10, 0.05, 0.05, 0.05],  # sum = 2.50; 0.10 / 2.50 = 0.04 < 0.08 -> keeps min_top_k=2!
                [0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
            ],
            dtype=torch.float32,
        )
        modes = torch.tensor([0, 1, 2, 2], dtype=torch.int32)
        out_ids, out_w = prune_turbo_routes_reference(
            orig_ids,
            orig_w,
            modes,
            anchor_top_k=4,
            draft_top_k=3,
            min_top_k=2,
            min_weight_share=0.08,
        )

        # Row 0 (stock): 0-ULP bit-identical!
        self.assertTrue(torch.equal(out_ids[0], orig_ids[0]))
        self.assertTrue(torch.equal(out_w[0], orig_w[0]))

        # Row 1 (turbo anchor): top 4 by weight are experts [22, 44, 55, 66] (all >= 0.20 = 8% of 2.50).
        self.assertEqual(out_ids[1].tolist(), [22, 44, 55, 66, -1, -1])
        self.assertAlmostEqual(float(out_w[1, :4].sum().item()), 2.50, places=5)
        self.assertEqual(out_w[1, 4:].tolist(), [0.0, 0.0])

        # Row 2 (turbo draft): 3rd weight 0.10 is 4% (< 8% share), so pruned to min_top_k=2 ([12, 23]).
        self.assertEqual(out_ids[2].tolist(), [12, 23, -1, -1, -1, -1])
        self.assertAlmostEqual(float(out_w[2, :2].sum().item()), 2.50, places=5)
        self.assertEqual(out_w[2, 2:].tolist(), [0.0, 0.0, 0.0, 0.0])

        # Row 3 (dead draft): untouched.
        self.assertEqual(out_ids[3].tolist(), [-1, -1, -1, -1, -1, -1])
        self.assertEqual(out_w[3].tolist(), [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

        # Case-0 CUDA graph capture guard prevents launching even on covered layer 10.
        pruner.rows[:4].copy_(modes)
        pruner.capture_enabled = False
        pruner.step_active = True
        ids_case0 = orig_ids.clone()
        w_case0 = orig_w.clone()
        pruner.maybe_prune(10, ids_case0, w_case0)
        self.assertTrue(torch.equal(ids_case0, orig_ids))
        self.assertTrue(torch.equal(w_case0, orig_w))

    def test_guarded_near_tie_greedy_verification_mixed_batch_and_guards(self) -> None:
        from spark_ds41.sampling.turbo_greedy import (
            DEFAULT_DSML_TOKEN_ID,
            DEFAULT_EOS_TOKEN_ID,
            DEFAULT_THINK_END_ID,
            DEFAULT_THINK_START_ID,
            turbo_greedy_verify_reference,
        )

        # 2 TP ranks, k=4 -> row_topk has width 2 * (2 * 4) = 16 columns per row:
        # rank 0: [v0..v3, id0..id3], rank 1: [v0..v3, id0..id3].
        def make_row(cands_r0: list[tuple[float, int]], cands_r1: list[tuple[float, int]]) -> list[float]:
            v0 = [c[0] for c in cands_r0]
            i0 = [float(c[1]) for c in cands_r0]
            v1 = [c[0] for c in cands_r1]
            i1 = [float(c[1]) for c in cands_r1]
            return v0 + i0 + v1 + i1

        # Build a mixed 4-request verification batch (2 drafts + 1 bonus = 3 rows each):
        # Req 0 (slot 0, STOCK): draft0=101 has gap 0.10 (< 0.75) vs target 100 -> MUST REJECT (stock is strict!).
        # Req 1 (slot 1, TURBO answer): draft0=201 has gap 0.50 (<= 0.75, rank 2) -> ACCEPT;
        #                               draft1=202 has gap 0.90 (> 0.75) -> REJECT and commit target 200.
        # Req 2 (slot 2, TURBO inside <think>): draft0=301 has gap 0.50 (> think_gap 0.35!) -> REJECT!
        # Req 3 (slot 3, TURBO answer with repeated bigram (500, 501) in recent history):
        #                               draft0=501 has gap 0.10 (<= 0.75) -> REJECT due to 32-token bigram guard!
        r_near = make_row(
            [(10.0, 100), (9.90, 101), (8.0, 102), (7.0, 103)],
            [(9.50, 104), (8.5, 105), (6.0, 106), (5.0, 107)],
        )
        r_ans0 = make_row(
            [(10.0, 200), (9.2, 203), (8.0, 204), (7.0, 205)],
            [(9.50, 201), (8.5, 206), (6.0, 207), (5.0, 208)],
        )
        r_ans1 = make_row(
            [(10.0, 200), (9.10, 202), (8.0, 204), (7.0, 205)],
            [(8.90, 206), (8.5, 207), (6.0, 208), (5.0, 209)],
        )
        r_think0 = make_row(
            [(10.0, 300), (9.50, 301), (8.0, 302), (7.0, 303)],
            [(9.10, 304), (8.5, 305), (6.0, 306), (5.0, 307)],
        )
        r_rep0 = make_row(
            [(10.0, 502), (9.90, 501), (8.0, 503), (7.0, 504)],
            [(9.00, 505), (8.5, 506), (6.0, 507), (5.0, 508)],
        )
        row_topk = torch.tensor(
            [
                r_near, r_near, r_near,      # req 0 (stock)
                r_ans0, r_ans1, r_ans0,      # req 1 (turbo answer)
                r_think0, r_think0, r_think0,# req 2 (turbo <think>)
                r_rep0, r_rep0, r_rep0,      # req 3 (turbo bigram repeat)
            ],
            dtype=torch.float32,
        )
        # draft_sampled[start + 1] is draft 0, draft_sampled[start + 2] is draft 1.
        draft_sampled = torch.tensor(
            [
                0, 101, 100,
                0, 201, 202,
                0, 301, 300,
                0, 501, 502,
            ],
            dtype=torch.int32,
        )
        cu_num_logits = torch.tensor([0, 3, 6, 9, 12], dtype=torch.int32)
        seq_lens = torch.tensor([20, 20, 20, 20], dtype=torch.int32)
        idx_mapping = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
        prefill_len = torch.tensor([10, 10, 10, 10], dtype=torch.int32)
        turbo_marks = torch.tensor([0, 1, 1, 1], dtype=torch.int32)

        all_token_ids = torch.full((4, 32), 42, dtype=torch.int32)
        # Slot 1: closed </think>, now in answer span.
        all_token_ids[1, 5] = DEFAULT_THINK_START_ID
        all_token_ids[1, 9] = DEFAULT_THINK_END_ID
        # Slot 2: open <think>, not yet closed.
        all_token_ids[2, 5] = DEFAULT_THINK_START_ID
        # Slot 3: closed </think>, and recent bigram (500, 501) ending with 500 at tail!
        all_token_ids[3, 5] = DEFAULT_THINK_START_ID
        all_token_ids[3, 8] = DEFAULT_THINK_END_ID
        all_token_ids[3, 12] = 500
        all_token_ids[3, 13] = 501
        all_token_ids[3, 19] = 500
        total_lens = torch.tensor([20, 20, 20, 20], dtype=torch.int32)

        sampled, num_sampled, num_rejected, _ = turbo_greedy_verify_reference(
            row_topk,
            draft_sampled,
            cu_num_logits,
            2,
            seq_lens,
            idx_mapping,
            prefill_len,
            turbo_marks,
            all_token_ids,
            total_lens,
            k=4,
            relax_top_k=4,
            relax_max_gap=0.75,
            think_relax_max_gap=0.35,
            anti_repeat_window=512,
        )

        # Req 0 (STOCK): strict argmax rejected 101 -> committed [100], num_sampled=1!
        self.assertEqual(int(num_sampled[0].item()), 1)
        self.assertEqual(int(sampled[0, 0].item()), 100)

        # Req 1 (TURBO answer): accepted near-tie 201, rejected wide-gap 202 -> committed [201, 200], num_sampled=2!
        self.assertEqual(int(num_sampled[1].item()), 2)
        self.assertEqual(sampled[1, :2].tolist(), [201, 200])
        self.assertEqual(int(num_rejected[1].item()), 1)

        # Req 2 (TURBO <think>): gap 0.50 > 0.35 -> rejected 301, committed exact 300!
        self.assertEqual(int(num_sampled[2].item()), 1)
        self.assertEqual(int(sampled[2, 0].item()), 300)

        # Req 3 (TURBO anti-repeat): (500, 501) repeated within 32 tokens -> rejected 501, committed exact 502!
        self.assertEqual(int(num_sampled[3].item()), 1)
        self.assertEqual(int(sampled[3, 0].item()), 502)

        # DSML tool-call span and EOS guard: inside DSML, near-tie 201 is rejected strictly!
        all_token_ids_dsml = all_token_ids.clone()
        all_token_ids_dsml[1, 15] = DEFAULT_DSML_TOKEN_ID
        sampled_dsml, num_sampled_dsml, _, _ = turbo_greedy_verify_reference(
            row_topk,
            draft_sampled,
            cu_num_logits,
            2,
            seq_lens,
            idx_mapping,
            prefill_len,
            turbo_marks,
            all_token_ids_dsml,
            total_lens,
            k=4,
        )
        self.assertEqual(int(num_sampled_dsml[1].item()), 1)
        self.assertEqual(int(sampled_dsml[1, 0].item()), 200)

        # EOS guard: never relax when target_argmax is EOS or draft is EOS.
        r_eos = make_row(
            [(10.0, DEFAULT_EOS_TOKEN_ID), (9.95, 201), (8.0, 204), (7.0, 205)],
            [(9.0, 206), (8.5, 207), (6.0, 208), (5.0, 209)],
        )
        eos_topk = torch.tensor([r_eos, r_eos, r_eos], dtype=torch.float32)
        sampled_eos, num_sampled_eos, _, _ = turbo_greedy_verify_reference(
            eos_topk,
            torch.tensor([0, 201, 201], dtype=torch.int32),
            torch.tensor([0, 3], dtype=torch.int32),
            2,
            torch.tensor([20], dtype=torch.int32),
            torch.tensor([1], dtype=torch.int64),
            prefill_len,
            turbo_marks,
            all_token_ids,
            total_lens,
            k=4,
        )
        self.assertEqual(int(num_sampled_eos[0].item()), 1)
        self.assertEqual(int(sampled_eos[0, 0].item()), DEFAULT_EOS_TOKEN_ID)

    def test_host_gated_thinking_budget_pulses_two_steps_then_restores_fast_path(self) -> None:
        from spark_ds41.runner.mixin import SparkModelRunnerMixin

        forced_history: list[set[int]] = []

        class _FakeSampler:
            def __init__(self) -> None:
                self.thinking_budget_state = SimpleNamespace(_forced_reqs=set())

            def set_forced_thinking_end(self, req_indices: set[int]) -> set[int]:
                forced_history.append(set(req_indices))
                self.thinking_budget_state._forced_reqs = set(req_indices)
                return set(req_indices)

        runner = SimpleNamespace(
            model_state=SimpleNamespace(
                _turbo_cfg=turbo.parse_turbo_config(
                    {"enabled": True, "thinking_token_budget": 64}
                ),
                _turbo_auto_budget_slots={2},
                _turbo_budget_pulse_steps={},
                _turbo_budget_done_slots=set(),
            ),
            sampler=_FakeSampler(),
            req_states=SimpleNamespace(
                num_computed_tokens_np=np.array([0, 0, 50, 0], dtype=np.int32),
                prompt_len=SimpleNamespace(np=np.array([10, 10, 10, 10], dtype=np.int32)),
            ),
        )
        batch = SimpleNamespace(
            idx_mapping_np=np.array([0, 2], dtype=np.int64),
            num_reqs=2,
        )

        # Below budget (50 - 10 = 40 < 64): zero calls to set_forced_thinking_end!
        SparkModelRunnerMixin._sync_turbo_thinking_budget(runner, batch)
        self.assertEqual(forced_history, [])

        # Reach budget (74 - 10 = 64 >= 64): pulses slot 2 for step 1 and step 2,
        # then clears back to set() on step 3 and never pulses again!
        runner.req_states.num_computed_tokens_np[2] = 74
        SparkModelRunnerMixin._sync_turbo_thinking_budget(runner, batch)
        SparkModelRunnerMixin._sync_turbo_thinking_budget(runner, batch)
        SparkModelRunnerMixin._sync_turbo_thinking_budget(runner, batch)
        SparkModelRunnerMixin._sync_turbo_thinking_budget(runner, batch)
        self.assertEqual(forced_history, [{2}, {2}, set()])
        self.assertIn(2, runner.model_state._turbo_budget_done_slots)


@unittest.skipUnless(HAS_VLLM, "requires vllm runtime environment")
class TurboVllmSeamTest(unittest.TestCase):
    """Tests for vLLM BaseServing, Chat/Responses protocols, and KV block-hash isolation."""

    def setUp(self) -> None:
        cluster_features.configure_cluster_features(_vllm_cfg(True))

    def tearDown(self) -> None:
        cluster_features.configure_cluster_features(_vllm_cfg(None))

    def _server(self, serves_steered: bool = True) -> BaseServing:
        class _Models:
            lora_requests: dict = {}

            def is_base_model(self, name: str | None) -> bool:
                return name in (STOCK, STEERED, TURBO)

            def model_name(self, lora_request=None) -> str:
                return STOCK if lora_request is None else lora_request.lora_name

        srv = BaseServing(_Models(), model_config=None)
        srv.serves_steered_model = serves_steered
        srv.default_sampling_params = {"temperature": 1.0, "top_p": 1.0}
        return srv

    def test_base_serving_marks_turbo_strips_spoof_and_preserves_stock(self) -> None:
        srv = self._server(True)

        # Turbo request is marked and echoes turbo model name.
        t_params = SamplingParams(extra_args={"caller_tag": 1})
        req_turbo = SimpleNamespace(model=TURBO, n=1)
        srv._mark_steering(req_turbo, t_params)
        self.assertTrue(turbo.is_marked(t_params))
        self.assertFalse(weightless.is_marked(t_params))
        self.assertEqual(t_params.extra_args, {"caller_tag": 1, turbo.EXTRA_ARGS_KEY: True})
        self.assertEqual(srv._served_model_name(req_turbo, None), TURBO)
        self.assertEqual(
            srv._default_sampling_params_for(req_turbo),
            {"temperature": 0.0, "top_p": 1.0},
        )
        self.assertEqual(
            srv._default_sampling_params_for(SimpleNamespace(model=TURBO, n=3)),
            {"temperature": 1.0, "top_p": 1.0},
        )

        # Stock request strips caller-spoofed spark_turbo mark and keeps stock defaults.
        s_params = SamplingParams(extra_args={turbo.EXTRA_ARGS_KEY: True})
        req_stock = SimpleNamespace(model=STOCK, n=1)
        srv._mark_steering(req_stock, s_params)
        self.assertFalse(turbo.is_marked(s_params))
        self.assertIsNone(s_params.extra_args)
        self.assertEqual(srv._served_model_name(req_stock, None), STOCK)
        self.assertEqual(
            srv._default_sampling_params_for(req_stock),
            {"temperature": 1.0, "top_p": 1.0},
        )

        # Pooling servers and beam search reject turbo cleanly.
        pooling_srv = self._server(False)
        refused = asyncio.run(pooling_srv._check_model(req_turbo))
        self.assertIsNotNone(refused)
        self.assertIsNone(asyncio.run(pooling_srv._check_model(req_stock)))
        beam_refused = asyncio.run(
            srv._check_model(SimpleNamespace(model=TURBO, use_beam_search=True))
        )
        self.assertIsNotNone(beam_refused)
        beam_params = BeamSearchParams(beam_width=2, max_tokens=4)
        srv._mark_steering(req_turbo, beam_params)

    def test_chat_and_responses_protocols_reduce_reasoning_only_on_turbo(self) -> None:
        stock_chat = ChatCompletionRequest(
            model=STOCK,
            messages=[{"role": "user", "content": "Hello"}],
        )
        self.assertIsNone(stock_chat.build_chat_params().reasoning_effort)

        turbo_chat = ChatCompletionRequest(
            model=TURBO,
            messages=[{"role": "user", "content": "Hello"}],
        )
        self.assertEqual(turbo_chat.build_chat_params().reasoning_effort, "low")

        # Explicit caller override wins on turbo.
        turbo_high = ChatCompletionRequest(
            model=TURBO,
            messages=[{"role": "user", "content": "Hello"}],
            reasoning_effort="high",
        )
        self.assertEqual(turbo_high.build_chat_params().reasoning_effort, "high")

        # Responses API applies the same rule.
        stock_resp = ResponsesRequest(model=STOCK, input="Hello")
        self.assertIsNone(stock_resp.build_chat_params().reasoning_effort)
        turbo_resp = ResponsesRequest(model=TURBO, input="Hello")
        self.assertEqual(turbo_resp.build_chat_params().reasoning_effort, "low")

    def test_kv_block_hash_isolates_turbo_from_stock_steered_and_cache_salt(self) -> None:
        def _req(params: SamplingParams, cache_salt: str | None = None) -> SimpleNamespace:
            return SimpleNamespace(
                sampling_params=params,
                cache_salt=cache_salt,
                mm_features=[],
                lora_request=None,
                prompt_embeds=None,
            )

        stock_req = _req(SamplingParams())
        steered_req = _req(SamplingParams(extra_args={weightless.EXTRA_ARGS_KEY: True}))
        turbo_req = _req(SamplingParams(extra_args={turbo.EXTRA_ARGS_KEY: True}))
        salted_req = _req(SamplingParams(), cache_salt="spark_turbo")

        self.assertEqual(generate_block_hash_extra_keys(stock_req, 0, 16, 0), (None, 0))
        turbo_keys, _ = generate_block_hash_extra_keys(turbo_req, 0, 16, 0)
        steered_keys, _ = generate_block_hash_extra_keys(steered_req, 0, 16, 0)
        salted_keys, _ = generate_block_hash_extra_keys(salted_req, 0, 16, 0)

        self.assertEqual(turbo_keys, (turbo.BLOCK_HASH_KEY,))
        self.assertNotEqual(turbo_keys, steered_keys)
        self.assertNotEqual(turbo_keys, salted_keys)
        # Only block 0 needs the extra key (chaining isolates every subsequent block).
        self.assertEqual(generate_block_hash_extra_keys(turbo_req, 16, 32, 0), (None, 0))


@unittest.skipUnless(
    HAS_VLLM and torch is not None and torch.cuda.is_available(),
    "requires CUDA + TileLang runtime",
)
class TurboTileLangCudaEquivalenceTest(unittest.TestCase):
    """Bit-for-bit GPU equivalence of TileLang turbo kernels against PyTorch references."""

    def test_tilelang_turbo_moe_and_greedy_kernels_match_reference(self) -> None:
        from spark_ds41.model.turbo_moe import prune_turbo_routes_reference
        from spark_ds41.sampling.turbo_greedy import (
            turbo_greedy_rejection_sample_fused,
            turbo_greedy_verify_reference,
        )
        from spark_ds41.tilelang.turbo_moe import mark_turbo_rows, prune_turbo_routes

        dev = torch.device("cuda")
        rows = torch.zeros(6, dtype=torch.int32, device=dev)
        idx_mapping = torch.tensor([0, 1, 2], dtype=torch.int64, device=dev)
        qsl = torch.tensor([0, 2, 4, 6], dtype=torch.int32, device=dev)
        marks = torch.tensor([0, 1, 1], dtype=torch.int32, device=dev)
        # Slot 0: stock decode; Slot 1: turbo prefill (computed 4 < prefill 8 -> mode 0);
        # Slot 2: turbo decode (computed 8 >= prefill 8 -> row 4 mode 1, row 5 mode 2).
        computed = torch.tensor([8, 4, 8], dtype=torch.int32, device=dev)
        prefill = torch.tensor([8, 8, 8], dtype=torch.int32, device=dev)
        input_ids = torch.tensor([10, 11, 12, 13, 14, 15], dtype=torch.int32, device=dev)
        mark_turbo_rows(rows, idx_mapping, qsl, marks, computed, prefill, input_ids)
        self.assertEqual(rows.cpu().tolist(), [0, 0, 0, 0, 1, 2])

        ids = torch.tensor(
            [
                [1, 2, 3, 4, 5, 6],
                [1, 2, 3, 4, 5, 6],
                [1, 2, 3, 4, 5, 6],
                [1, 2, 3, 4, 5, 6],
                [10, 20, 30, 40, 50, 60],
                [10, 20, 30, 40, 50, 60],
            ],
            dtype=torch.int64,
            device=dev,
        )
        weights = torch.tensor(
            [
                [0.4, 0.5, 0.6, 0.3, 0.4, 0.3],
                [0.4, 0.5, 0.6, 0.3, 0.4, 0.3],
                [0.4, 0.5, 0.6, 0.3, 0.4, 0.3],
                [0.4, 0.5, 0.6, 0.3, 0.4, 0.3],
                [0.10, 0.90, 0.05, 0.70, 0.45, 0.30],
                [0.10, 0.90, 0.05, 0.70, 0.45, 0.30],
            ],
            dtype=torch.float32,
            device=dev,
        )
        ref_ids, ref_w = prune_turbo_routes_reference(
            ids.cpu(),
            weights.cpu(),
            rows.cpu(),
            anchor_top_k=4,
            draft_top_k=3,
            min_top_k=2,
            min_weight_share=0.08,
        )
        prune_turbo_routes(
            ids,
            weights,
            rows,
            anchor_top_k=4,
            draft_top_k=3,
            min_top_k=2,
            min_weight_share=0.08,
        )
        self.assertTrue(torch.equal(ids.cpu(), ref_ids))
        self.assertTrue(torch.allclose(weights.cpu(), ref_w, atol=1e-6, rtol=1e-6))

        # Compare GPU turbo_greedy_rejection_sample_fused vs CPU reference.
        row_topk = torch.tensor(
            [
                [10.0, 9.9, 8.0, 7.0, 100.0, 101.0, 102.0, 103.0, 9.5, 8.5, 6.0, 5.0, 104.0, 105.0, 106.0, 107.0],
                [10.0, 9.9, 8.0, 7.0, 100.0, 101.0, 102.0, 103.0, 9.5, 8.5, 6.0, 5.0, 104.0, 105.0, 106.0, 107.0],
                [10.0, 9.2, 8.0, 7.0, 200.0, 203.0, 204.0, 205.0, 9.5, 8.5, 6.0, 5.0, 201.0, 206.0, 207.0, 208.0],
                [10.0, 9.1, 8.0, 7.0, 200.0, 202.0, 204.0, 205.0, 8.9, 8.5, 6.0, 5.0, 206.0, 207.0, 208.0, 209.0],
            ],
            dtype=torch.float32,
            device=dev,
        )
        drafts = torch.tensor([0, 101, 0, 201], dtype=torch.int32, device=dev)
        cu = torch.tensor([0, 2, 4], dtype=torch.int32, device=dev)
        seq_lens = torch.tensor([16, 16], dtype=torch.int32, device=dev)
        imap = torch.tensor([0, 2], dtype=torch.int64, device=dev)
        all_ids = torch.full((3, 32), 50, dtype=torch.int32, device=dev)
        tot_lens = torch.tensor([16, 16, 16], dtype=torch.int32, device=dev)

        gpu_s, gpu_ns, gpu_nr, _ = turbo_greedy_rejection_sample_fused(
            row_topk,
            drafts,
            cu,
            1,
            seq_lens,
            imap,
            prefill,
            marks,
            all_ids,
            tot_lens,
            k=4,
        )
        ref_s, ref_ns, ref_nr, _ = turbo_greedy_verify_reference(
            row_topk.cpu(),
            drafts.cpu(),
            cu.cpu(),
            1,
            seq_lens.cpu(),
            imap.cpu(),
            prefill.cpu(),
            marks.cpu(),
            all_ids.cpu(),
            tot_lens.cpu(),
            k=4,
        )
        self.assertTrue(torch.equal(gpu_ns.cpu(), ref_ns))
        self.assertTrue(torch.equal(gpu_nr.cpu(), ref_nr))
        for r in range(2):
            n_r = int(ref_ns[r].item())
            self.assertEqual(gpu_s[r, :n_r].cpu().tolist(), ref_s[r, :n_r].tolist())


if __name__ == "__main__":
    unittest.main()
