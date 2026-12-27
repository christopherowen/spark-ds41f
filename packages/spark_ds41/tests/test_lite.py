# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the ``lite`` model selector policy, vLLM serving seams,
KV-cache block-hash isolation, decode MoE tail-expert pruning, host-gated
``</think>`` wrap-up pulsing, and guarded near-tie greedy verification."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
import unittest

from spark_ds41 import cluster_features, lite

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
LITE = "deepseek-v4.1-flash-lite"


def _vllm_cfg(lite_block: object = True) -> SimpleNamespace:
    add: dict[str, object] = {}
    if lite_block is not None:
        add["lite"] = lite_block
    return SimpleNamespace(additional_config=add)


class LitePolicyStdlibTest(unittest.TestCase):
    """Pure-Python policy and schema tests (runnable with stdlib unittest and pytest)."""

    def tearDown(self) -> None:
        lite.configure_from_vllm_config(_vllm_cfg(None))

    def test_parse_defaults_and_rendered_roundtrip(self) -> None:
        disabled = lite.parse_lite_config(None)
        self.assertFalse(disabled.enabled)
        self.assertIsNone(lite.lite_model(_vllm_cfg(False)))

        cfg = lite.parse_lite_config(True)
        self.assertTrue(cfg.enabled)
        self.assertEqual(cfg.served_model_name, LITE)
        self.assertEqual(cfg.reasoning_effort, "low")
        self.assertEqual(cfg.thinking_token_budget, 512)
        self.assertEqual(cfg.generation_defaults_dict, {"temperature": 0.0})
        self.assertFalse(cfg.speculative.relax_acceptance)
        self.assertEqual(cfg.speculative.relax_top_k, 4)
        self.assertAlmostEqual(cfg.speculative.relax_max_gap, 0.75)
        self.assertAlmostEqual(cfg.speculative.think_relax_max_gap, 0.35)
        self.assertEqual(cfg.speculative.anti_repeat_window, 512)
        self.assertAlmostEqual(cfg.speculative.dead_rows_tau or 0.0, 0.30)
        self.assertEqual(cfg.speculative.gcouple_scale, 2.0)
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
            "served_model_name": "custom-lite",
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
        parsed_cleared = lite.parse_lite_config(rendered_cleared)
        self.assertEqual(parsed_cleared.served_model_name, "custom-lite")
        self.assertIsNone(parsed_cleared.reasoning_effort)
        self.assertIsNone(parsed_cleared.thinking_token_budget)
        self.assertEqual(parsed_cleared.generation_defaults, ())
        self.assertIsNone(parsed_cleared.speculative.dead_rows_tau)
        self.assertIsNone(parsed_cleared.speculative.gcouple_scale)

        # The two draft-width settings may be cleared; the approximations may not.
        flat_switches = lite.parse_lite_config(
            {
                "enabled": True,
                "served_model_name": LITE,
                "moe": True,
                "relax_acceptance": True,
                "dead_rows_tau": False,
                "gcouple_scale": False,
            }
        )
        self.assertEqual(flat_switches.moe, lite.LiteMoEConfig())
        self.assertIsNone(flat_switches.speculative.dead_rows_tau)
        self.assertIsNone(flat_switches.speculative.gcouple_scale)
        self.assertIsNone(flat_switches.reasoning_effort)
        self.assertIsNone(flat_switches.thinking_token_budget)
        self.assertEqual(flat_switches.generation_defaults, ())

        flat_on = lite.parse_lite_config(
            {
                "enabled": True,
                "served_model_name": LITE,
                "reasoning_effort": "low",
                "thinking_token_budget": 512,
                "generation_defaults": {"temperature": 0.0},
                "moe": True,
                "relax_acceptance": True,
                "dead_rows_tau": True,
                "gcouple_scale": True,
            }
        )
        self.assertTrue(flat_on.speculative.relax_acceptance)
        relaxed_off = lite.parse_lite_config(
            {
                "enabled": True,
                "served_model_name": LITE,
                "speculative": {"relax_acceptance": False},
            }
        )
        self.assertFalse(relaxed_off.speculative.relax_acceptance)
        self.assertIsInstance(flat_on.speculative.dead_rows_tau, float)
        self.assertIsInstance(flat_on.speculative.gcouple_scale, float)
        self.assertAlmostEqual(float(flat_on.speculative.dead_rows_tau), 0.30)
        self.assertEqual(flat_on.speculative.gcouple_scale, 2.0)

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
            {"speculative": {"gcouple_scale": -0.1}},
            {"speculative": {"gcouple_scale": 2.5}},
            {"speculative": {"cert_sampled": True}},
            {"speculative": {"cert_max_rows": 16}},
            {"speculative": False},
            {"speculative": False, "relax_acceptance": True},
            {"moe": False},
            {"moe": {"enabled": False}},
            {"moe": {"anchor_top_k": 3, "draft_top_k": 4}},
            {"moe": {"draft_top_k": 2, "min_top_k": 3}},
            {"moe": {"min_weight_share": 0.7}},
            {"moe": {"preserve_first_layers": 25, "preserve_last_layers": 20}},
        )
        for bad in bad_payloads:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                lite.parse_lite_config(bad)

    def test_mark_anti_spoofing_sampling_and_reasoning_defaults(self) -> None:
        vcfg = _vllm_cfg(True)
        lite.configure_from_vllm_config(vcfg)
        self.assertIn("lite", cluster_features.provenance_fingerprint(vcfg))

        # Server mark sets and strips extra_args["spark_lite"].
        self.assertEqual(lite.mark(None, True), {lite.EXTRA_ARGS_KEY: True})
        self.assertEqual(
            lite.mark({"user_k": 7, lite.EXTRA_ARGS_KEY: True}, False),
            {"user_k": 7},
        )
        self.assertIsNone(lite.mark({lite.EXTRA_ARGS_KEY: True}, False))
        self.assertTrue(
            lite.is_marked(SimpleNamespace(extra_args={lite.EXTRA_ARGS_KEY: True}))
        )
        self.assertFalse(lite.is_marked(SimpleNamespace(extra_args=None)))

        # Stock sampling defaults remain untouched; lite gets greedy default for n=1
        # and drops temperature=0.0 when n > 1.
        base_defaults = {"temperature": 1.0, "top_p": 1.0}
        self.assertEqual(
            lite.sampling_defaults(STOCK, base_defaults),
            {"temperature": 1.0, "top_p": 1.0},
        )
        self.assertEqual(
            lite.sampling_defaults(LITE, base_defaults, n=1),
            {"temperature": 0.0, "top_p": 1.0},
        )
        self.assertEqual(
            lite.sampling_defaults(LITE, base_defaults, n=4),
            {"temperature": 1.0, "top_p": 1.0},
        )

        # Chat reasoning defaults apply only to lite and yield to explicit caller args.
        extra, effort = lite.apply_chat_reasoning_defaults(
            STOCK, {}, {}, reasoning_effort=None
        )
        self.assertEqual((extra, effort), ({}, None))

        extra, effort = lite.apply_chat_reasoning_defaults(
            LITE, {}, {}, reasoning_effort=None
        )
        self.assertEqual((extra, effort), ({}, "low"))

        # Explicit caller overrides always win.
        self.assertEqual(
            lite.apply_chat_reasoning_defaults(
                LITE, {}, {}, reasoning_effort="high"
            ),
            ({}, "high"),
        )
        self.assertEqual(
            lite.apply_chat_reasoning_defaults(
                LITE,
                {"thinking": True},
                {},
                reasoning_effort=None,
                has_explicit_thinking=True,
            ),
            ({"thinking": True}, None),
        )
        self.assertEqual(
            lite.apply_chat_reasoning_defaults(
                LITE, {}, {"enable_thinking": True}, reasoning_effort=None
            ),
            ({}, None),
        )

        # reasoning_effort="none" disables thinking in template kwargs when omitted.
        none_cfg = _vllm_cfg({"enabled": True, "reasoning_effort": "none"})
        extra_none, effort_none = lite.apply_chat_reasoning_defaults(
            LITE, {}, {}, reasoning_effort=None, vllm_config=none_cfg
        )
        self.assertEqual(effort_none, "none")
        self.assertEqual(extra_none, {"thinking": False, "enable_thinking": False})

    def test_cert2_cauchy_schwarz_and_philox_stdlib_reference(self) -> None:
        import math
        import random
        import struct

        def bf16_f(val: float) -> float:
            bits = struct.unpack("<I", struct.pack("<f", val))[0]
            lsb = (bits >> 16) & 1
            rounded = (bits + 0x7FFF + lsb) & 0xFFFF0000
            return struct.unpack("<f", struct.pack("<I", rounded & 0xFFFFFFFF))[0]

        def philox10(c0: int, c1: int, c2: int, c3: int, k0: int, k1: int) -> int:
            for _ in range(10):
                a, b = c0, c2
                c0 = (((0xCD9E8D57 * b) >> 32) ^ c1 ^ k0) & 0xFFFFFFFF
                c2 = (((0xD2511F53 * a) >> 32) ^ c3 ^ k1) & 0xFFFFFFFF
                c1 = (0xCD9E8D57 * b) & 0xFFFFFFFF
                c3 = (0xD2511F53 * a) & 0xFFFFFFFF
                k0 = (k0 + 0x9E3779B9) & 0xFFFFFFFF
                k1 = (k1 + 0xBB67AE85) & 0xFFFFFFFF
            return c0

        def randint64(seed: int, offset: int) -> int:
            key = seed & 0xFFFFFFFFFFFFFFFF
            off = offset & 0xFFFFFFFFFFFFFFFF
            return philox10(off & 0xFFFFFFFF, off >> 32, 0, 0, key & 0xFFFFFFFF, key >> 32)

        def randint32(wseed: int, col: int) -> int:
            return philox10(col & 0xFFFFFFFF, 0, 0, 0, wseed & 0xFFFFFFFF, 0)

        # 1. Verify TP=4 Philox shard-offset invariance (target pos vs drafter sample_pos - 1).
        seed = 20261220
        target_pos = 17
        drafter_pos = 18
        wseed_tgt = randint64(seed, target_pos)
        wseed_drf = randint64(seed, drafter_pos - 1)
        self.assertEqual(wseed_tgt, wseed_drf)
        for rank in range(4):
            vstart = rank * 64
            for local_c in range(64):
                gcol = vstart + local_c
                self.assertEqual(randint32(wseed_tgt, gcol), randint32(wseed_drf, vstart + local_c))

        # 2. Verify CERT=2 Cauchy-Schwarz pruning soundness across TP=4 shards (0 mismatches).
        rng = random.Random(1442)
        k_dim, v_total, tp_size = 32, 128, 4
        n_shard = v_total // tp_size
        flt_eps = 1.1920928955078125e-7
        w_bf16 = [[bf16_f(rng.gauss(0.0, 0.2)) for _ in range(k_dim)] for _ in range(v_total)]
        # Peaked hidden vector aligned with row 3 on shard 0 -> non-winning shards prune to 0!
        x_vec = [bf16_f(w_bf16[3][j] * 8.0 + rng.gauss(0.0, 0.04)) for j in range(k_dim)]
        x_norm = math.sqrt(sum(v * v for v in x_vec)) * 1.0001 + 1e-12

        row_scale, w_approx, row_mma_tol, row_bound = [], [], [], []
        for row in w_bf16:
            amax = max(abs(v) for v in row)
            sc = (amax / 127.0) if amax > 0.0 else 1.0
            row_scale.append(sc)
            ap = [max(-127, min(127, round(v / sc))) * sc for v in row]
            w_approx.append(ap)
            resid = math.sqrt(sum((a - b) ** 2 for a, b in zip(row, ap)))
            wn = math.sqrt(sum(a * a for a in row))
            tol = wn * 2e-3 + 1e-4
            row_mma_tol.append(tol)
            row_bound.append(resid * 1.001 + tol)

        for temp in (0.0, 0.7, 1.2):
            noise = [
                -math.log(-math.log1p(-rng.uniform(1e-5, 1.0 - 1e-5))) if temp > 0.0 else 0.0
                for _ in range(v_total)
            ]
            exact_scores = []
            for c in range(v_total):
                dot = bf16_f(sum(x_vec[j] * w_bf16[c][j] for j in range(k_dim)))
                exact_scores.append((dot / temp + noise[c]) if temp > 0.0 else dot)

            u_all = []
            lo_all = []
            for rk in range(tp_size):
                vs = rk * n_shard
                best_est, best_vh = -math.inf, -1
                u_s = []
                for lc in range(n_shard):
                    gc = vs + lc
                    v0 = sum(x_vec[j] * w_approx[gc][j] for j in range(k_dim))
                    hi_raw = v0 + x_norm * row_bound[gc]
                    if temp > 0.0:
                        hi_raw = bf16_f(hi_raw) + abs(hi_raw) / 256.0 + 1e-5
                        hi_div = hi_raw / temp
                        eps_d = max(1e-5, 4.0 * flt_eps * max(abs(hi_raw), abs(hi_div)))
                        u_val = hi_div + noise[gc] + eps_d + 4.0 * flt_eps * abs(noise[gc])
                        v_est = v0 / temp + noise[gc]
                    else:
                        u_val = bf16_f(hi_raw)
                        v_est = v0
                    u_s.append(u_val)
                    if v_est > best_est:
                        best_est, best_vh = v_est, gc
                u_all.append(u_s)
                dot_hat = sum(x_vec[j] * w_bf16[best_vh][j] for j in range(k_dim))
                lo_raw = dot_hat - x_norm * row_mma_tol[best_vh]
                lo_raw = lo_raw - abs(lo_raw) / 128.0 - 1e-5
                if temp > 0.0:
                    lo_div = lo_raw / temp
                    eps_d = max(1e-5, 4.0 * flt_eps * max(abs(lo_raw), abs(lo_div)))
                    lo_all.append(lo_div + noise[best_vh] - eps_d - 4.0 * flt_eps * abs(noise[best_vh]))
                else:
                    lo_all.append(lo_raw)

            thresh = max(lo_all)
            survivors = []
            shard_active = []
            for rk in range(tp_size):
                vs = rk * n_shard
                cnt = 0
                for lc, u_val in enumerate(u_all[rk]):
                    if not (u_val < thresh):
                        survivors.append(vs + lc)
                        cnt += 1
                shard_active.append(cnt)
            best_ref = max(range(v_total), key=lambda c: (exact_scores[c], -c))
            best_cert = max(survivors, key=lambda c: (exact_scores[c], -c))
            self.assertEqual(best_cert, best_ref)
            if temp == 0.0:
                self.assertEqual(min(shard_active[1:]), 0)

    def test_p1_p2_regression_guards_stdlib(self) -> None:
        import ast
        import math
        from pathlib import Path
        from typing import Any

        import spark_ds41

        pkg_dir = Path(spark_ds41.__file__).resolve().parent

        # 1. Verify sampled_rejection_sample*_from_shards defaults coupled=False.
        gv_tree = ast.parse((pkg_dir / "sampling" / "greedy_verification.py").read_text())
        for fn_name in (
            "sampled_rejection_sample_from_shards",
            "sampled_rejection_sample_and_alternates_from_shards",
        ):
            fn_node = next(
                n for n in gv_tree.body if isinstance(n, ast.FunctionDef) and n.name == fn_name
            )
            kw_defaults = dict(
                zip(
                    [a.arg for a in fn_node.args.args[-len(fn_node.args.defaults) :]],
                    fn_node.args.defaults,
                )
            )
            self.assertIn("coupled", kw_defaults)
            self.assertIs(ast.literal_eval(kw_defaults["coupled"]), False)

        # 2. Extract and execute _should_auto_budget_lite_request directly from model_state.py.
        ms_tree = ast.parse((pkg_dir / "model" / "model_state.py").read_text())
        ms_cls = next(
            n for n in ms_tree.body if isinstance(n, ast.ClassDef) and n.name == "DeepseekV41ModelState"
        )
        budget_fn_node = next(
            n for n in ms_cls.body if isinstance(n, ast.FunctionDef) and n.name == "_should_auto_budget_lite_request"
        )
        mod_budget = ast.Module(body=[budget_fn_node], type_ignores=[])
        ns_budget: dict[str, Any] = {"Any": Any}
        exec(compile(mod_budget, "model_state.py", "exec"), ns_budget)
        should_budget = ns_budget["_should_auto_budget_lite_request"]
        fake_ms = SimpleNamespace(_think_start_id=128798, _think_end_id=128799)
        self.assertFalse(should_budget(fake_ms, [10, 128798, 271, 128799, 271], "none"))
        self.assertFalse(should_budget(fake_ms, [10, 20, 30], "none"))
        self.assertFalse(should_budget(fake_ms, None, "none"))
        self.assertTrue(should_budget(fake_ms, [10, 128798, 201], "none"))
        self.assertTrue(should_budget(fake_ms, [10, 128798, 201], "low"))
        self.assertTrue(should_budget(fake_ms, [10, 20, 30], "low"))
        self.assertFalse(should_budget(fake_ms, [10, 128798, 271, 128799, 271], "low"))

        # 3. Extract and execute _lite_thinking_pulse_steps + _sync_lite_thinking_budget from mixin.py.
        mixin_src = (pkg_dir / "runner" / "mixin.py").read_text()
        mixin_tree = ast.parse(mixin_src)
        mixin_cls = next(
            n for n in mixin_tree.body if isinstance(n, ast.ClassDef) and n.name == "SparkModelRunnerMixin"
        )
        pulse_node = next(
            n for n in mixin_cls.body if isinstance(n, ast.FunctionDef) and n.name == "_lite_thinking_pulse_steps"
        )
        sync_node = next(
            n for n in mixin_cls.body if isinstance(n, ast.FunctionDef) and n.name == "_sync_lite_thinking_budget"
        )
        mod_sync = ast.Module(body=[pulse_node, sync_node], type_ignores=[])

        class _MixinStub:
            pass

        ns_sync: dict[str, Any] = {"Any": Any, "InputBatch": Any, "SparkModelRunnerMixin": _MixinStub}
        exec(compile(mod_sync, "mixin.py", "exec"), ns_sync)
        _MixinStub._lite_thinking_pulse_steps = ns_sync["_lite_thinking_pulse_steps"]
        sync_fn = ns_sync["_sync_lite_thinking_budget"]

        history: list[set[int]] = []
        fake_sampler = SimpleNamespace(
            thinking_budget_state=SimpleNamespace(
                _forced_reqs=set(),
                reasoning_end_token_ids=(201, 128799, 271),
            ),
            set_forced_thinking_end=lambda s: history.append(set(s)),
        )
        # Note: _forced_reqs must track s so clearing triggers on exit step.
        def _set_forced(s: set[int]) -> None:
            history.append(set(s))
            fake_sampler.thinking_budget_state._forced_reqs = set(s)

        fake_sampler.set_forced_thinking_end = _set_forced
        fake_runner = SimpleNamespace(
            model_state=SimpleNamespace(
                _lite_cfg=lite.parse_lite_config({"enabled": True, "thinking_token_budget": 64}),
                _lite_auto_budget_slots={1},
                _lite_budget_pulse_steps={},
                _lite_budget_done_slots=set(),
            ),
            sampler=fake_sampler,
            req_states=SimpleNamespace(
                num_computed_tokens_np=[0, 74],
                prompt_len=SimpleNamespace(np=[10, 10]),
            ),
        )
        fake_batch = SimpleNamespace(idx_mapping_np=[0, 1], num_reqs=2)
        # Resumed after preemption: a prefill chunk that emits nothing spends no pulse.
        fake_batch.num_scheduled_tokens = [1, 32]
        fake_batch.num_computed_prefill_tokens_np = [10, 0]
        fake_batch.prefill_len_np = [10, 74]
        sync_fn(fake_runner, fake_batch)
        self.assertEqual(history, [])
        fake_batch.num_computed_prefill_tokens_np = [10, 42]
        for _ in range(5):
            sync_fn(fake_runner, fake_batch)
        self.assertEqual(history, [{1}, {1}, {1}, set()])

        # 4. Verify LiteMoEPruning.declare_kernels declares int32 & int64 idx_dtypes
        # and CERT=2 coupled_x_norm_kernel templates IdxT with default idx_dtype="int64".
        tmoe_src = (pkg_dir / "model" / "lite_moe.py").read_text()
        for pair in (
            '("int32", "int32")',
            '("int32", "int64")',
            '("int64", "int32")',
            '("int64", "int64")',
        ):
            self.assertIn(f"mark_lite_rows_kernel, {pair[1:-1]}", tmoe_src)
        vocab_src = (pkg_dir / "tilelang" / "vocab.py").read_text()
        self.assertIn("template <int THREADS, int K, typename IdxT>", vocab_src)
        self.assertIn('idx_dtype: str = "int64"', vocab_src)
        self.assertIn("self.sink.num_alternates == 0", mixin_src)

        # 5. Verify NaN first-index winner symmetry between top_k == 1 and top_k > 1 at tp_size > 1:
        # r == 0 preserves NaN so cross-shard winner selection matches top_k == 1, while
        # secondary NaNs (r > 0) map to -inf so finite sink alternates are preserved.
        coupled_finish_idx = vocab_src.index("vllm_vocab_finish_active_coupled_argmax(")
        self.assertIn(
            "(r == 0) ? best_v : ((best_v != best_v) ? -CUDART_INF_F : best_v);",
            vocab_src[coupled_finish_idx:],
        )
        tl_sampling_src = (pkg_dir / "sampling" / "tilelang_sampling.py").read_text()
        coupled_tl_idx = tl_sampling_src.index("def coupled_shard_pair_and_topk_kernel(")
        self.assertIn("best[0]\n                            if rank == 0", tl_sampling_src[coupled_tl_idx:])

        def first_argmax_keep(av: float, ai: int, bv: float, bi: int) -> bool:
            a_nan = math.isnan(av)
            b_nan = math.isnan(bv)
            return (a_nan and (not b_nan or ai < bi)) or (
                not a_nan and not b_nan and (av > bv or (av == bv and ai < bi))
            )

        def sim_shard_coupled(
            scores: list[float], vocab_start: int, top_k: int, cut_col: int = -1
        ) -> tuple[tuple[float, float], list[float]]:
            masked = [
                float("-inf") if c == cut_col else s for c, s in enumerate(scores)
            ]
            if top_k == 1:
                bv, bi = float("-inf"), 2147483647
                for col, v in enumerate(masked):
                    if first_argmax_keep(v, col, bv, bi):
                        bv, bi = v, col
                g_idx = float(vocab_start + bi) if bi < 2147483647 else float(1 << 30)
                return (bv, g_idx), []
            chosen: list[int] = []
            tk_vals: list[float] = []
            tk_idxs: list[float] = []
            pair0 = (float("-inf"), float(1 << 30))
            for r in range(top_k):
                bv, bi = float("-inf"), 2147483647
                for col, v in enumerate(masked):
                    if col not in chosen and first_argmax_keep(v, col, bv, bi):
                        bv, bi = v, col
                chosen.append(bi)
                g_idx = float(vocab_start + bi) if bi < 2147483647 else float(1 << 30)
                if r == 0:
                    pair0 = (bv, g_idx)
                tk_vals.append(bv if r == 0 else (float("-inf") if math.isnan(bv) else bv))
                tk_idxs.append(g_idx)
            return pair0, tk_vals + tk_idxs

        def cross_rank_winner(rank_pairs: list[tuple[float, float]]) -> int:
            bv, bi = rank_pairs[0][0], int(rank_pairs[0][1])
            for pv, pi_f in rank_pairs[1:]:
                pi = int(pi_f)
                if first_argmax_keep(pv, pi, bv, bi):
                    bv, bi = pv, pi
            return bi

        nan = float("nan")
        shard_cases = [
            # Shard 1 has two NaNs (133, 140) + finite 8.0; Shard 2 has NaN (260); Shard 3 has 25.0 (400)
            (
                [
                    ([1.0, 12.0, 3.0, 2.0, 0.5, -1.0], -1),
                    ([-2.0, nan, nan, 8.0, 1.0, 0.0], -1),
                    ([nan, 4.0, 3.0, 2.0, 1.0, 0.0], -1),
                    ([5.0, 25.0, 7.0, 6.0, 1.0, 0.0], -1),
                ],
                7,  # shard 1 (vocab_start=6) + col 1 -> global index 7
            ),
            # Only Shard 3 has NaN while Shard 0 has higher finite 50.0
            (
                [
                    ([50.0, 10.0, 9.0, 8.0, 7.0, 6.0], -1),
                    ([40.0, 10.0, 9.0, 8.0, 7.0, 6.0], -1),
                    ([30.0, 10.0, 9.0, 8.0, 7.0, 6.0], -1),
                    ([1.0, 2.0, nan, 4.0, 3.0, 0.0], -1),
                ],
                20,  # shard 3 (vocab_start=18) + col 2 -> global index 20
            ),
            # Entire row NaN across all 4 shards with cut_col=0 on Shard 0 -> global index 1 wins!
            (
                [
                    ([nan, nan, nan, nan, nan, nan], 0),
                    ([nan, nan, nan, nan, nan, nan], -1),
                    ([nan, nan, nan, nan, nan, nan], -1),
                    ([nan, nan, nan, nan, nan, nan], -1),
                ],
                1,
            ),
        ]
        for shards, expected_winner in shard_cases:
            pairs_k1 = [
                sim_shard_coupled(sc, rk * 6, top_k=1, cut_col=cc)[0]
                for rk, (sc, cc) in enumerate(shards)
            ]
            tks_k4 = [
                sim_shard_coupled(sc, rk * 6, top_k=4, cut_col=cc)[1]
                for rk, (sc, cc) in enumerate(shards)
            ]
            # greedy_verification.py derives pairs[..., 0] = rt[..., 0], pairs[..., 1] = rt[..., top_k]
            pairs_from_k4 = [(tk[0], tk[4]) for tk in tks_k4]
            self.assertEqual(cross_rank_winner(pairs_k1), expected_winner)
            self.assertEqual(cross_rank_winner(pairs_from_k4), expected_winner)
            for (v1, i1), (v4, i4) in zip(pairs_k1, pairs_from_k4):
                self.assertEqual(i1, i4)
                self.assertEqual(math.isnan(v1), math.isnan(v4))
                if not math.isnan(v1):
                    self.assertEqual(v1, v4)
            # Secondary slots r > 0 never carry NaN
            for tk in tks_k4:
                self.assertTrue(all(not math.isnan(v) for v in tk[1:4]))


@unittest.skipUnless(torch is not None and np is not None, "requires torch and numpy")
class LiteKernelReferenceAndIsolationTest(unittest.TestCase):
    """Tests for MoE route pruning, guarded near-tie verification, and budget pulsing."""

    def test_moe_pruning_preserves_stock_prefill_dead_and_renormalizes_lite(self) -> None:
        from spark_ds41.model.lite_moe import (
            build_lite_moe_pruning,
            prune_lite_routes_reference,
        )

        # Layer protection: L0 is dense, L1..L2 and L39 preserved, L3..L38 covered.
        pruner = build_lite_moe_pruning(
            num_layers=40,
            moe_layer_indices=range(1, 40),
            max_tokens=32,
            top_k=6,
            lite_cfg=lite.parse_lite_config(True),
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
        # row 1: lite anchor (mode 1) -> unsorted weights, keeps top-4 >= 8% share, renormalizes to 2.5
        # row 2: lite draft (mode 2) -> keeps top-3 >= 8% share (drops tiny 3rd slot < 8%), renormalizes to 2.5
        # row 3: lite dead draft row (topk_ids[3, 0] == -1, mode 2) -> untouched (-1, 0.0)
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
        out_ids, out_w = prune_lite_routes_reference(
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

        # Row 1 (lite anchor): top 4 by weight are experts [22, 44, 55, 66] (all >= 0.20 = 8% of 2.50).
        self.assertEqual(out_ids[1].tolist(), [22, 44, 55, 66, -1, -1])
        self.assertAlmostEqual(float(out_w[1, :4].sum().item()), 2.50, places=5)
        self.assertEqual(out_w[1, 4:].tolist(), [0.0, 0.0])

        # Row 2 (lite draft): 3rd weight 0.10 is 4% (< 8% share), so pruned to min_top_k=2 ([12, 23]).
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

    def _verify_one_near_tie_draft(self, history, prefill_len, **kwargs):
        """One lite request, two rows: the draft 201 is 0.5 below the target 200."""
        from spark_ds41.sampling.lite_greedy import lite_greedy_verify_reference

        row = [10.0, 9.5, 8.0, 7.0, 200.0, 201.0, 202.0, 203.0]
        sampled, num_sampled, num_rejected, _ = lite_greedy_verify_reference(
            torch.tensor([row, row]),
            torch.tensor([0, 201], dtype=torch.int32),
            torch.tensor([0, 2], dtype=torch.int32),
            1,
            torch.tensor([len(history)], dtype=torch.int32),
            torch.tensor([0], dtype=torch.int64),
            torch.tensor([prefill_len], dtype=torch.int32),
            torch.tensor([1], dtype=torch.int32),
            torch.tensor([history], dtype=torch.int32),
            torch.tensor([len(history)], dtype=torch.int32),
            k=4,
            **kwargs,
        )
        n = int(num_sampled[0])
        return sampled[0, :n].tolist(), int(num_rejected[0])

    def test_dead_row_cut_emits_the_target_not_a_relaxed_draft(self) -> None:
        history = list(range(1000, 1020))
        self.assertEqual(self._verify_one_near_tie_draft(history, 10), ([201, 200], 0))
        cut = torch.tensor([0], dtype=torch.int32)
        self.assertEqual(
            self._verify_one_near_tie_draft(history, 10, dead_row_cut=cut), ([200], 1)
        )

    def test_long_tool_payload_and_reasoning_stay_guarded(self) -> None:
        from spark_ds41.sampling.lite_greedy import (
            DEFAULT_DSML_TOKEN_ID,
            DEFAULT_THINK_END_ID,
            DEFAULT_THINK_START_ID,
        )

        # The marker is the first generated token, 3,000 tokens before the draft.
        prompt, payload = [5] * 10, list(range(1000, 4000))
        for marker, relaxed in (
            (DEFAULT_DSML_TOKEN_ID, False),
            (DEFAULT_THINK_START_ID, False),
            (DEFAULT_THINK_END_ID, True),
        ):
            tokens, _ = self._verify_one_near_tie_draft([*prompt, marker, *payload], 10)
            self.assertEqual(tokens, [201, 200] if relaxed else [200])

    def test_coupled_temperature_does_not_outlive_its_request(self) -> None:
        if not HAS_VLLM:
            self.skipTest("requires vLLM")
        from spark_ds41.spec_decode.dspark import DSparkSpeculator

        spec = object.__new__(DSparkSpeculator)
        spec.draft_logits = None
        spec._coupled_temperature = torch.zeros(2)
        spec._has_coupled_temp = False
        spec._lite_slot_mask = None
        # Slot 0 samples with top_p; slot 1 has a temperature but is not in the step.
        temps = np.array([0.8, 0.7], dtype=np.float32)
        sampler = SimpleNamespace(
            use_fp64_gumbel=False,
            sampling_states=SimpleNamespace(
                temperature=SimpleNamespace(gpu=torch.from_numpy(temps), np=temps)
            ),
            needs_full_vocab_logits_processing=np.array([True, False]),
            get_logprobs_dims=lambda idx_np: None,
        )
        step = lambda slot: SimpleNamespace(idx_mapping_np=np.array([slot]))  # noqa: E731
        spec._update_coupled_temperature(step(0), sampler)
        # Slot 1 now goes to a greedy request: it must draft greedily.
        temps[1] = 0.0
        spec._update_coupled_temperature(step(1), sampler)
        self.assertEqual(spec._coupled_temperature.tolist(), [0.0, 0.0])

    def test_guarded_near_tie_greedy_verification_mixed_batch_and_guards(self) -> None:
        from spark_ds41.sampling.lite_greedy import (
            DEFAULT_DSML_TOKEN_ID,
            DEFAULT_EOS_TOKEN_ID,
            DEFAULT_THINK_END_ID,
            DEFAULT_THINK_START_ID,
            lite_greedy_verify_reference,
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
        # Req 1 (slot 1, LITE answer): draft0=201 has gap 0.50 (<= 0.75, rank 2) -> ACCEPT;
        #                               draft1=202 has gap 0.90 (> 0.75) -> REJECT and commit target 200.
        # Req 2 (slot 2, LITE inside <think>): draft0=301 has gap 0.50 (> think_gap 0.35!) -> REJECT!
        # Req 3 (slot 3, LITE answer with repeated bigram (500, 501) in recent history):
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
                r_ans0, r_ans1, r_ans0,      # req 1 (lite answer)
                r_think0, r_think0, r_think0,# req 2 (lite <think>)
                r_rep0, r_rep0, r_rep0,      # req 3 (lite bigram repeat)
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
        lite_marks = torch.tensor([0, 1, 1, 1], dtype=torch.int32)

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

        sampled, num_sampled, num_rejected, _ = lite_greedy_verify_reference(
            row_topk,
            draft_sampled,
            cu_num_logits,
            2,
            seq_lens,
            idx_mapping,
            prefill_len,
            lite_marks,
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

        # Req 1 (LITE answer): accepted near-tie 201, rejected wide-gap 202 -> committed [201, 200], num_sampled=2!
        self.assertEqual(int(num_sampled[1].item()), 2)
        self.assertEqual(sampled[1, :2].tolist(), [201, 200])
        self.assertEqual(int(num_rejected[1].item()), 1)

        # Req 2 (LITE <think>): gap 0.50 > 0.35 -> rejected 301, committed exact 300!
        self.assertEqual(int(num_sampled[2].item()), 1)
        self.assertEqual(int(sampled[2, 0].item()), 300)

        # Req 3 (LITE anti-repeat): (500, 501) repeated within 32 tokens -> rejected 501, committed exact 502!
        self.assertEqual(int(num_sampled[3].item()), 1)
        self.assertEqual(int(sampled[3, 0].item()), 502)

        # DSML tool-call span and EOS guard: inside DSML, near-tie 201 is rejected strictly!
        all_token_ids_dsml = all_token_ids.clone()
        all_token_ids_dsml[1, 15] = DEFAULT_DSML_TOKEN_ID
        sampled_dsml, num_sampled_dsml, _, _ = lite_greedy_verify_reference(
            row_topk,
            draft_sampled,
            cu_num_logits,
            2,
            seq_lens,
            idx_mapping,
            prefill_len,
            lite_marks,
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
        sampled_eos, num_sampled_eos, _, _ = lite_greedy_verify_reference(
            eos_topk,
            torch.tensor([0, 201, 201], dtype=torch.int32),
            torch.tensor([0, 3], dtype=torch.int32),
            2,
            torch.tensor([20], dtype=torch.int32),
            torch.tensor([1], dtype=torch.int64),
            prefill_len,
            lite_marks,
            all_token_ids,
            total_lens,
            k=4,
        )
        self.assertEqual(int(num_sampled_eos[0].item()), 1)
        self.assertEqual(int(sampled_eos[0, 0].item()), DEFAULT_EOS_TOKEN_ID)

        # NaN on Shard 1 (r == 0 preserved in row_topk) beats finite 25.0 on Shard 0,
        # disables near-tie relaxation, and excludes NaN from fused sink alternates.
        nan_val = float("nan")
        neg_inf = float("-inf")
        nan_row_topk = torch.tensor(
            [
                make_row(
                    [(25.0, 10), (19.0, 11), (18.0, 12), (17.0, 13)],
                    [(nan_val, 300), (neg_inf, 301), (22.0, 302), (15.0, 303)],
                ),
                make_row(
                    [(25.0, 10), (19.0, 11), (18.0, 12), (17.0, 13)],
                    [(nan_val, 300), (neg_inf, 301), (22.0, 302), (15.0, 303)],
                ),
            ],
            dtype=torch.float32,
        )
        s_nan, ns_nan, _, alts_nan = lite_greedy_verify_reference(
            nan_row_topk,
            torch.tensor([0, 10], dtype=torch.int32),
            torch.tensor([0, 2], dtype=torch.int32),
            1,
            torch.tensor([20], dtype=torch.int32),
            torch.tensor([1], dtype=torch.int64),
            prefill_len,
            lite_marks,
            all_token_ids,
            total_lens,
            k=4,
            num_alternates=3,
        )
        self.assertEqual(int(ns_nan[0].item()), 1)
        self.assertEqual(int(s_nan[0, 0].item()), 300)
        assert alts_nan is not None
        self.assertEqual(alts_nan[0].tolist(), [10, 302, 11])

    @unittest.skipUnless(HAS_VLLM, "requires vllm runtime environment")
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
                _lite_cfg=lite.parse_lite_config(
                    {"enabled": True, "thinking_token_budget": 64}
                ),
                _lite_auto_budget_slots={2},
                _lite_budget_pulse_steps={},
                _lite_budget_done_slots=set(),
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
        SparkModelRunnerMixin._sync_lite_thinking_budget(runner, batch)
        self.assertEqual(forced_history, [])

        # Reach budget (74 - 10 = 64 >= 64): pulses slot 2 for step 1 and step 2,
        # then clears back to set() on step 3 and never pulses again!
        runner.req_states.num_computed_tokens_np[2] = 74
        SparkModelRunnerMixin._sync_lite_thinking_budget(runner, batch)
        SparkModelRunnerMixin._sync_lite_thinking_budget(runner, batch)
        SparkModelRunnerMixin._sync_lite_thinking_budget(runner, batch)
        SparkModelRunnerMixin._sync_lite_thinking_budget(runner, batch)
        self.assertEqual(forced_history, [{2}, {2}, set()])
        self.assertIn(2, runner.model_state._lite_budget_done_slots)

        # 3-token reasoning_end_token_ids (e.g. [\n, </think>, \n\n]) pulses dynamically
        # for 3 steps so 1-token/step speculative rejection finishes closing reasoning.
        forced_history.clear()
        runner.sampler.thinking_budget_state.reasoning_end_token_ids = torch.tensor(
            [201, 128799, 271], dtype=torch.int32
        )
        runner.model_state._lite_budget_done_slots.clear()
        runner.model_state._lite_budget_pulse_steps.clear()
        for _ in range(5):
            SparkModelRunnerMixin._sync_lite_thinking_budget(runner, batch)
        self.assertEqual(forced_history, [{2}, {2}, {2}, set()])
        self.assertIn(2, runner.model_state._lite_budget_done_slots)

    @unittest.skipUnless(HAS_VLLM, "requires vllm runtime environment")
    def test_auto_budget_skips_non_thinking_and_declare_kernels_covers_int32_int64(self) -> None:
        import inspect
        from unittest.mock import patch

        from spark_ds41.model.model_state import DeepseekV41ModelState
        from spark_ds41.model.lite_moe import LiteMoEPruning
        from spark_ds41.sampling.greedy_verification import (
            sampled_rejection_sample_and_alternates_from_shards,
            sampled_rejection_sample_from_shards,
        )

        # P1 #1 guard: sampled_rejection_sample*_from_shards must default coupled=False.
        self.assertIs(
            inspect.signature(sampled_rejection_sample_from_shards)
            .parameters["coupled"]
            .default,
            False,
        )
        self.assertIs(
            inspect.signature(sampled_rejection_sample_and_alternates_from_shards)
            .parameters["coupled"]
            .default,
            False,
        )

        # P1 #2 guard: _should_auto_budget_lite_request skips reasoning_effort="none"
        # and already-closed <think>...</think> prefixes, while keeping unclosed <think>.
        fake_ms = SimpleNamespace(_think_start_id=128798, _think_end_id=128799)
        check_budget = lambda ids, effort: (
            DeepseekV41ModelState._should_auto_budget_lite_request(fake_ms, ids, effort)
        )
        self.assertFalse(check_budget([10, 128798, 271, 128799, 271], "none"))
        self.assertFalse(check_budget([10, 20, 30], "none"))
        self.assertFalse(check_budget(None, "none"))
        self.assertTrue(check_budget([10, 128798, 201], "none"))
        self.assertTrue(check_budget([10, 128798, 201], "low"))
        self.assertTrue(check_budget([10, 20, 30], "low"))
        self.assertFalse(check_budget([10, 128798, 271, 128799, 271], "low"))

        # P2 #4 guard: LiteMoEPruning.declare_kernels declares int32 and int64 idx_dtypes.
        pruning = LiteMoEPruning(
            layers=[4, 5],
            max_tokens=16,
            top_k=6,
            anchor_top_k=4,
            draft_top_k=3,
            min_top_k=2,
            min_weight_share=0.08,
        )
        declared_builders = []
        with patch(
            "spark_ds41.tilelang.prepare.declare",
            side_effect=lambda fn, **kw: declared_builders.append(fn),
        ):
            pruning.declare_kernels()
        self.assertEqual(len(declared_builders), 1)
        calls = declared_builders[0]()
        mark_args = {
            tuple(c[1])
            for c in calls
            if getattr(c[0], "__name__", getattr(getattr(c[0], "func", None), "__name__", ""))
            == "mark_lite_rows_kernel"
        }
        self.assertEqual(
            mark_args,
            {
                ("int32", "int32"),
                ("int32", "int64"),
                ("int64", "int32"),
                ("int64", "int64"),
            },
        )

    def test_cert2_cauchy_schwarz_soundness_and_per_slot_gcouple_isolation(self) -> None:
        # 1. Verify CERT=2 Cauchy-Schwarz upper/lower bound soundness across TP=4 shards
        # on mixed T == 0 and T > 0 batches with top_k in {1, 4} and cut_cols.
        rng = np.random.default_rng(4242)
        m_rows, k_dim, v_total, tp_size = 6, 128, 512, 4
        n_shard = v_total // tp_size
        flt_eps = float(np.finfo(np.float32).eps)

        def bf16_round(arr: np.ndarray) -> np.ndarray:
            return torch.from_numpy(arr.astype(np.float32)).to(torch.bfloat16).float().numpy()

        w_bf16 = bf16_round(rng.standard_normal((v_total, k_dim)) * 0.18)
        x_peaked = bf16_round(
            np.tile(w_bf16[5:6] * 10.0, (m_rows, 1))
            + rng.standard_normal((m_rows, k_dim)) * 0.05
        )
        x_random = bf16_round(rng.standard_normal((m_rows, k_dim)) * 0.5)

        w_abs_max = np.max(np.abs(w_bf16), axis=1).astype(np.float32)
        row_scale = np.where(w_abs_max > 0, w_abs_max / 127.0, 1.0).astype(np.float32)
        w_q = np.clip(np.round(w_bf16 / row_scale[:, None]), -127, 127).astype(np.float32)
        w_approx = w_q * row_scale[:, None]
        resid_norm = np.linalg.norm(w_bf16 - w_approx, axis=1).astype(np.float32)
        w_norm = np.linalg.norm(w_bf16, axis=1).astype(np.float32)
        row_mma_tol = (w_norm * 2e-3 + 1e-4).astype(np.float32)
        row_bound = (resid_norm * 1.001 + row_mma_tol).astype(np.float32)

        for regime, x_mat in (("random", x_random), ("peaked", x_peaked)):
            x_norm = (np.linalg.norm(x_mat, axis=1) * 1.0001 + 1e-12).astype(np.float32)
            temps = np.array([0.0, 0.6, 1.0, 1.5, 0.0, 0.8], dtype=np.float32)
            u_noise = rng.uniform(1e-6, 1.0 - 1e-6, size=(m_rows, v_total)).astype(np.float32)
            noise = (-np.log(-np.log1p(-u_noise))).astype(np.float32)
            cut_cols = np.array([-1, -1, 5, -1, -1, -1], dtype=np.int32)

            exact_logits = bf16_round(x_mat @ w_bf16.T)
            exact_scores = np.empty_like(exact_logits)
            for m in range(m_rows):
                exact_scores[m] = (
                    exact_logits[m] / temps[m] + noise[m]
                    if temps[m] > 0.0
                    else exact_logits[m]
                )
                if cut_cols[m] >= 0:
                    exact_scores[m, cut_cols[m]] = -np.inf

            for top_k in (1, 4):
                u_shards = []
                lo_shards = []
                for rk in range(tp_size):
                    vs = rk * n_shard
                    v0_mat = x_mat @ w_approx[vs : vs + n_shard].T
                    rb_s = row_bound[vs : vs + n_shard]
                    tol_s = row_mma_tol[vs : vs + n_shard]
                    u_s = np.empty((m_rows, n_shard), dtype=np.float32)
                    vest_s = np.empty((m_rows, n_shard), dtype=np.float32)
                    for m in range(m_rows):
                        hi_raw = v0_mat[m] + x_norm[m] * rb_s
                        if temps[m] > 0.0:
                            hi_raw = bf16_round(hi_raw) + np.abs(hi_raw) / 256.0 + 1e-5
                            hi_div = hi_raw / temps[m]
                            eps_div = np.maximum(
                                1e-5, 4.0 * flt_eps * np.maximum(np.abs(hi_raw), np.abs(hi_div))
                            )
                            n_s = noise[m, vs : vs + n_shard]
                            u_s[m] = hi_div + n_s + eps_div + 4.0 * flt_eps * np.abs(n_s)
                            vest_s[m] = v0_mat[m] / temps[m] + n_s
                        else:
                            u_s[m] = bf16_round(hi_raw)
                            vest_s[m] = v0_mat[m]
                        if vs <= cut_cols[m] < vs + n_shard:
                            u_s[m, cut_cols[m] - vs] = -np.inf
                            vest_s[m, cut_cols[m] - vs] = -np.inf
                    u_shards.append(u_s)

                    lo_w = max(4, ((top_k + 3) // 4) * 4)
                    local_lo = np.full((m_rows, lo_w), -np.inf, dtype=np.float32)
                    for m in range(m_rows):
                        order = np.argsort(-vest_s[m], kind="stable")[:top_k]
                        for ki, vh in enumerate(order):
                            if vest_s[m, vh] == -np.inf:
                                continue
                            dot = float(np.dot(x_mat[m], w_bf16[vs + vh]))
                            lo_raw = dot - float(x_norm[m] * tol_s[vh])
                            lo_raw = lo_raw - abs(lo_raw) / 128.0 - 1e-5
                            if temps[m] > 0.0:
                                lo_div = lo_raw / temps[m]
                                eps_div = max(1e-5, 4.0 * flt_eps * max(abs(lo_raw), abs(lo_div)))
                                n_v = float(noise[m, vs + vh])
                                local_lo[m, ki] = lo_div + n_v - eps_div - 4.0 * flt_eps * abs(n_v)
                            else:
                                local_lo[m, ki] = lo_raw
                    lo_shards.append(local_lo)

                gathered_lo = np.concatenate(lo_shards, axis=1)
                row_thresh = np.sort(gathered_lo, axis=1)[:, ::-1][:, top_k - 1]
                active_counts = []
                shard_cands: list[list[list[tuple[float, int]]]] = [
                    [[] for _ in range(m_rows)] for _ in range(tp_size)
                ]
                for rk in range(tp_size):
                    vs = rk * n_shard
                    alive = np.any(~(u_shards[rk] < row_thresh[:, None]), axis=0)
                    act_cols = np.flatnonzero(alive)
                    active_counts.append(int(act_cols.size))
                    if act_cols.size > 0:
                        sub = exact_scores[:, vs + act_cols]
                        for m in range(m_rows):
                            ord_m = np.argsort(-sub[m], kind="stable")[: min(top_k, act_cols.size)]
                            for idx_o in ord_m:
                                shard_cands[rk][m].append(
                                    (float(sub[m, idx_o]), int(vs + act_cols[idx_o]))
                                )
                for m in range(m_rows):
                    merged = [c for rk in range(tp_size) for c in shard_cands[rk][m]]
                    merged.sort(key=lambda pair: (-pair[0], pair[1]))
                    ref_top = [int(i) for i in np.argsort(-exact_scores[m], kind="stable")[:top_k]]
                    self.assertEqual([pair[1] for pair in merged[:top_k]], ref_top)
                if regime == "peaked" and top_k == 1:
                    self.assertEqual(min(active_counts[1:]), 0)

        if not HAS_VLLM:
            return
        from spark_ds41.runner.mixin import SparkModelRunnerMixin
        from spark_ds41.spec_decode.dspark import DSparkSpeculator

        # 2. Verify per-slot gcouple_scale isolation in DSparkSpeculator._update_coupled_temperature:
        # stock T>0 drafts at T/2, lite T>0 at T/gcouple_scale, T==0 stays 0.0.
        lite.configure_from_vllm_config(_vllm_cfg({"gcouple_scale": 0.8}))
        try:
            spec = object.__new__(DSparkSpeculator)
            spec.draft_logits = None
            spec._coupled_temperature = torch.zeros(4, dtype=torch.float32)
            spec._lite_slot_mask = np.array([False, True, True, True], dtype=np.bool_)
            spec._coupled_host_ring = None
            spec._coupled_ring_idx = 0
            temps_arr = np.array([0.8, 0.8, 0.0, 1.0], dtype=np.float32)
            sampler = SimpleNamespace(
                use_fp64_gumbel=False,
                sampling_states=SimpleNamespace(
                    temperature=SimpleNamespace(
                        gpu=torch.from_numpy(temps_arr),
                        np=temps_arr,
                    )
                ),
                needs_full_vocab_logits_processing=np.array(
                    [False, False, False, True], dtype=np.bool_
                ),
                get_logprobs_dims=lambda idx_np: None,
            )
            batch = SimpleNamespace(idx_mapping_np=np.array([0, 1, 2, 3], dtype=np.int32))
            spec._update_coupled_temperature(batch, sampler)
            coupled_t = spec._coupled_temperature.tolist()
            self.assertAlmostEqual(coupled_t[0], 0.4, places=6)  # stock T=0.8 / 2
            self.assertAlmostEqual(coupled_t[1], 1.0, places=6)  # lite T=0.8 / 0.8
            self.assertEqual(coupled_t[2], 0.0)  # lite T=0.0 -> 0.0
            self.assertEqual(coupled_t[3], 0.0)  # lite with top_p/penalties -> 0.0
            self.assertTrue(spec._has_coupled_temp)

            # Switched off, lite's requests draft at their own temperature.
            lite.configure_from_vllm_config(_vllm_cfg({"gcouple_scale": False}))
            spec._update_coupled_temperature(batch, sampler)
            self.assertAlmostEqual(spec._coupled_temperature.tolist()[1], 0.8, places=6)

            # The default is one divisor for every slot, with or without lite's.
            lite.configure_from_vllm_config(_vllm_cfg(True))
            sampler.needs_full_vocab_logits_processing = np.zeros(4, dtype=np.bool_)
            for lite_slots in ([False, True, True, True], [False] * 4):
                spec._lite_slot_mask = np.array(lite_slots, dtype=np.bool_)
                spec._update_coupled_temperature(batch, sampler)
                np.testing.assert_allclose(
                    spec._coupled_temperature.numpy(), temps_arr / 2, rtol=1e-6
                )
            spec._lite_slot_mask = np.array([False, True, True, True], dtype=np.bool_)
            sampler.needs_full_vocab_logits_processing = np.array(
                [False, False, False, True], dtype=np.bool_
            )

            # When only slot 2 (T=0.0) and slot 3 (masked by ctrl_flags) are scheduled,
            # _has_coupled_temp is False so top2_branch_margin is preserved.
            spec._update_coupled_temperature(
                SimpleNamespace(idx_mapping_np=np.array([2, 3], dtype=np.int32)),
                sampler,
            )
            self.assertFalse(spec._has_coupled_temp)

            # Non-DSpark speculator without _coupled_temperature disables coupled verification.
            non_dspark_runner = object.__new__(SparkModelRunnerMixin)
            non_dspark_runner.vllm_config = _vllm_cfg(True)
            non_dspark_runner._greedy_verification = True
            non_dspark_runner.rejection_sampler = SimpleNamespace()
            non_dspark_runner.speculator = SimpleNamespace(draft_logits=None)
            non_dspark_runner.sampler = SimpleNamespace(use_fp64_gumbel=False)
            self.assertFalse(non_dspark_runner._coupled_verification_available())

            # The dispatch assertions below exercise the lite relax path in
            # _verify_coupled; relax acceptance is opt-in since the
            # batch-invariance fix, so enable it explicitly for this block.
            lite.configure_from_vllm_config(_vllm_cfg({"relax_acceptance": True}))

            # P1 #3 guard: _verify_coupled populates an empty (num_reqs, 0) SinkAlternates
            # when sink.num_alternates == 0.
            from unittest.mock import patch

            verify_runner = object.__new__(SparkModelRunnerMixin)
            verify_runner.device = torch.device("cpu")
            verify_runner.rejection_sampler = SimpleNamespace(num_speculative_steps=1)
            verify_runner.sampler = SimpleNamespace(
                sampling_states=SimpleNamespace(
                    temperature=SimpleNamespace(
                        gpu=torch.tensor([0.8, 0.0], dtype=torch.float32),
                        np=np.array([0.8, 0.0], dtype=np.float32),
                    ),
                    seeds=SimpleNamespace(gpu=torch.tensor([1, 2], dtype=torch.int64)),
                ),
                req_states=SimpleNamespace(
                    prefill_len=SimpleNamespace(gpu=torch.tensor([4, 4], dtype=torch.int32))
                ),
                any_shard_min_tokens_mask=lambda idx_np: False,
            )
            verify_runner.req_states = SimpleNamespace(
                all_token_ids=SimpleNamespace(gpu=torch.zeros((2, 16), dtype=torch.int32)),
                total_len=SimpleNamespace(gpu=torch.tensor([6, 6], dtype=torch.int32)),
            )
            verify_runner.sink = SimpleNamespace(
                num_alternates=0,
                num_candidates=1,
                cut=lambda *a, **kw: None,
                cut_cols=lambda *a, **kw: torch.full((4,), -1, dtype=torch.int32),
            )
            verify_runner.model = SimpleNamespace(
                compute_logits_local=lambda hs: torch.zeros((hs.shape[0], 32), dtype=torch.float32)
            )
            fake_head = SimpleNamespace(
                shard_indices=SimpleNamespace(org_vocab_start_index=0, num_org_elements=32),
                packed_bf16_exponent_base=0,
            )
            verify_runner._language_model = lambda: SimpleNamespace(lm_head=fake_head)
            from spark_ds41.model.model_state import DeepseekV41ModelState

            state = object.__new__(DeepseekV41ModelState)
            state._lite_cfg = lite.get_lite_config()
            state.lite_requests = SimpleNamespace(
                np=np.array([0, 1], dtype=np.int32),
                gpu=torch.tensor([0, 1], dtype=torch.int32),
            )
            verify_runner.model_state = state
            for idx_arr, n_reqs in (
                (np.array([0], dtype=np.int32), 1),
                (np.array([0, 1], dtype=np.int32), 2),
                (np.array([1, 0], dtype=np.int32), 2),
            ):
                n_rows = 2 * n_reqs
                v_batch = SimpleNamespace(
                    num_reqs=n_reqs,
                    num_draft_tokens=n_reqs,
                    num_draft_tokens_per_req=np.ones(n_reqs, dtype=np.int32),
                    idx_mapping_np=idx_arr,
                    idx_mapping=torch.from_numpy(idx_arr).to(torch.int64),
                    expanded_idx_mapping=torch.from_numpy(
                        np.repeat(idx_arr, 2)
                    ).to(torch.int64),
                    cu_num_logits=torch.arange(0, n_rows + 1, 2, dtype=torch.int32),
                    seq_lens=torch.full((n_reqs,), 6, dtype=torch.int32),
                )
                hs = torch.zeros((n_rows, 16), dtype=torch.float32)
                sink_flags = torch.ones((n_reqs,), dtype=torch.int32)
                fake_pairs = torch.zeros((n_rows, 4), dtype=torch.float32)
                fake_topk = torch.zeros((n_rows, 8), dtype=torch.float32)
                with (
                    patch(
                        "spark_ds41.runner.mixin.get_tensor_model_parallel_world_size",
                        return_value=1,
                    ),
                    patch(
                        "spark_ds41.runner.mixin.logits_rows",
                        return_value=(
                            torch.zeros((n_rows,), dtype=torch.int32),
                            torch.arange(n_rows, dtype=torch.int64),
                        ),
                    ),
                    patch(
                        "spark_ds41.runner.mixin.vocab_parallel_coupled_pairs",
                        side_effect=lambda *a, **kw: (
                            (fake_pairs, fake_topk) if kw.get("top_k", 1) > 1 else fake_pairs
                        ),
                    ),
                    patch(
                        "spark_ds41.runner.mixin.vocab_parallel_coupled_pairs_from_head",
                        side_effect=lambda *a, **kw: (
                            (fake_pairs, fake_topk) if kw.get("top_k", 1) > 1 else fake_pairs
                        ),
                    ),
                    patch(
                        "spark_ds41.runner.mixin.greedy_rejection_sample_fused",
                        return_value=(
                            torch.zeros((n_reqs, 2), dtype=torch.int64),
                            torch.ones((n_reqs,), dtype=torch.int32),
                            torch.zeros((n_reqs,), dtype=torch.int32),
                            None,
                        ),
                    ),
                    patch(
                        "spark_ds41.sampling.lite_greedy.lite_greedy_rejection_sample_fused",
                        return_value=(
                            torch.zeros((n_reqs, 2), dtype=torch.int64),
                            torch.ones((n_reqs,), dtype=torch.int32),
                            torch.zeros((n_reqs,), dtype=torch.int32),
                            None,
                        ),
                    ) as lite_verify,
                ):
                    out = verify_runner._verify_coupled(hs, v_batch, sink_flags=sink_flags)
                if n_reqs == 2:
                    lite_verify.assert_called_once()
                    self.assertEqual(lite_verify.call_args.args[7].tolist(), [0, 1])
                else:
                    lite_verify.assert_not_called()
                self.assertIsNotNone(out.sink_alternates)
                self.assertEqual(tuple(out.sink_alternates.tokens.shape), (n_reqs, 0))

            lite.configure_from_vllm_config(_vllm_cfg(True))

            # 3. Verify _batch_verifies_coupled enables lossless Coupled Gumbel-Max
            # (scale=1.0, CERT=2, relax=False) for stock T > 0 batches while keeping
            # pure greedy (T == 0) batches on greedy verification, and _coupled_lite_greedy_mask
            # marks ONLY (lite == 1 and T == 0.0) slots!
            dummy_runner = object.__new__(SparkModelRunnerMixin)
            dummy_runner.device = torch.device("cpu")
            dummy_runner._coupled_verification = True
            dummy_runner.sampler = SimpleNamespace(
                sampling_states=sampler.sampling_states,
                any_full_vocab_logits_processing=lambda idx_np: False,
                get_logprobs_dims=lambda idx_np: None,
            )
            dummy_runner.model_state = SimpleNamespace(
                _lite_cfg=lite.get_lite_config(),
                _lite_req_ids={"req-lite-1", "req-lite-2"},
            )
            # Pure stock T > 0 batch -> True (lossless Coupled Gumbel-Max, scale=1.0, relax=False)
            self.assertTrue(
                dummy_runner._batch_verifies_coupled(
                    np.array([0], dtype=np.int32), ["req-stock-0"], 1, 5, False
                )
            )
            # Pure stock T == 0 batch -> False (stays on greedy verification)
            self.assertFalse(
                dummy_runner._batch_verifies_coupled(
                    np.array([2], dtype=np.int32), ["req-stock-2"], 1, 5, False
                )
            )
            # Mixed stock T=0.8 + lite T=0.0 -> True!
            self.assertTrue(
                dummy_runner._batch_verifies_coupled(
                    np.array([0, 2], dtype=np.int32),
                    ["req-stock-0", "req-lite-2"],
                    2,
                    5,
                    False,
                )
            )
            has_relax, mask_gpu = dummy_runner._coupled_lite_greedy_mask(
                np.array([0, 1, 2], dtype=np.int32),
                3,
                np.array([0, 1, 1, 1], dtype=np.int32),
                temps_arr,
            )
            self.assertTrue(has_relax)
            assert mask_gpu is not None
            # Slot 0 (stock T=0.8) -> 0; Slot 1 (lite T=0.8) -> 0; Slot 2 (lite T=0.0) -> 1!
            self.assertEqual(mask_gpu.tolist(), [0, 0, 1, 0])
        finally:
            lite.configure_from_vllm_config(_vllm_cfg(None))


@unittest.skipUnless(HAS_VLLM, "requires vllm runtime environment")
class LiteVllmSeamTest(unittest.TestCase):
    """Tests for vLLM BaseServing, Chat/Responses protocols, and KV block-hash isolation."""

    def setUp(self) -> None:
        cluster_features.configure_cluster_features(_vllm_cfg(True))

    def tearDown(self) -> None:
        cluster_features.configure_cluster_features(_vllm_cfg(None))

    def _server(self, serves_steered: bool = True) -> BaseServing:
        class _Models:
            lora_requests: dict = {}

            def is_base_model(self, name: str | None) -> bool:
                return name in (STOCK, STEERED, LITE)

            def model_name(self, lora_request=None) -> str:
                return STOCK if lora_request is None else lora_request.lora_name

        srv = BaseServing(_Models(), model_config=None)
        srv.serves_steered_model = serves_steered
        srv.default_sampling_params = {"temperature": 1.0, "top_p": 1.0}
        return srv

    def test_base_serving_marks_lite_strips_spoof_and_preserves_stock(self) -> None:
        srv = self._server(True)

        # Lite request is marked and echoes lite model name.
        t_params = SamplingParams(extra_args={"caller_tag": 1})
        req_lite = SimpleNamespace(model=LITE, n=1)
        srv._mark_steering(req_lite, t_params)
        self.assertTrue(lite.is_marked(t_params))
        self.assertFalse(weightless.is_marked(t_params))
        self.assertEqual(t_params.extra_args, {"caller_tag": 1, lite.EXTRA_ARGS_KEY: True})
        self.assertEqual(srv._served_model_name(req_lite, None), LITE)
        self.assertEqual(
            srv._default_sampling_params_for(req_lite),
            {"temperature": 0.0, "top_p": 1.0},
        )
        self.assertEqual(
            srv._default_sampling_params_for(SimpleNamespace(model=LITE, n=3)),
            {"temperature": 1.0, "top_p": 1.0},
        )

        # Stock request strips caller-spoofed spark_lite mark and keeps stock defaults.
        s_params = SamplingParams(extra_args={lite.EXTRA_ARGS_KEY: True})
        req_stock = SimpleNamespace(model=STOCK, n=1)
        srv._mark_steering(req_stock, s_params)
        self.assertFalse(lite.is_marked(s_params))
        self.assertIsNone(s_params.extra_args)
        self.assertEqual(srv._served_model_name(req_stock, None), STOCK)
        self.assertEqual(
            srv._default_sampling_params_for(req_stock),
            {"temperature": 1.0, "top_p": 1.0},
        )

        # Pooling servers and beam search reject lite cleanly.
        pooling_srv = self._server(False)
        refused = asyncio.run(pooling_srv._check_model(req_lite))
        self.assertIsNotNone(refused)
        self.assertIsNone(asyncio.run(pooling_srv._check_model(req_stock)))
        beam_refused = asyncio.run(
            srv._check_model(SimpleNamespace(model=LITE, use_beam_search=True))
        )
        self.assertIsNotNone(beam_refused)
        beam_params = BeamSearchParams(beam_width=2, max_tokens=4)
        srv._mark_steering(req_lite, beam_params)

    def test_chat_and_responses_protocols_reduce_reasoning_only_on_lite(self) -> None:
        stock_chat = ChatCompletionRequest(
            model=STOCK,
            messages=[{"role": "user", "content": "Hello"}],
        )
        self.assertIsNone(stock_chat.build_chat_params().reasoning_effort)

        lite_chat = ChatCompletionRequest(
            model=LITE,
            messages=[{"role": "user", "content": "Hello"}],
        )
        self.assertEqual(lite_chat.build_chat_params().reasoning_effort, "low")

        # Explicit caller override wins on lite.
        lite_high = ChatCompletionRequest(
            model=LITE,
            messages=[{"role": "user", "content": "Hello"}],
            reasoning_effort="high",
        )
        self.assertEqual(lite_high.build_chat_params().reasoning_effort, "high")

        # Responses API applies the same rule.
        stock_resp = ResponsesRequest(model=STOCK, input="Hello")
        self.assertIsNone(stock_resp.build_chat_params().reasoning_effort)
        lite_resp = ResponsesRequest(model=LITE, input="Hello")
        self.assertEqual(lite_resp.build_chat_params().reasoning_effort, "low")

    def test_kv_block_hash_isolates_lite_from_stock_steered_and_cache_salt(self) -> None:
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
        lite_req = _req(SamplingParams(extra_args={lite.EXTRA_ARGS_KEY: True}))
        salted_req = _req(SamplingParams(), cache_salt="spark_lite")

        self.assertEqual(generate_block_hash_extra_keys(stock_req, 0, 16, 0), (None, 0))
        lite_keys, _ = generate_block_hash_extra_keys(lite_req, 0, 16, 0)
        steered_keys, _ = generate_block_hash_extra_keys(steered_req, 0, 16, 0)
        salted_keys, _ = generate_block_hash_extra_keys(salted_req, 0, 16, 0)

        self.assertEqual(lite_keys, (lite.BLOCK_HASH_KEY,))
        self.assertNotEqual(lite_keys, steered_keys)
        self.assertNotEqual(lite_keys, salted_keys)
        # Only block 0 needs the extra key (chaining isolates every subsequent block).
        self.assertEqual(generate_block_hash_extra_keys(lite_req, 16, 32, 0), (None, 0))

    def test_direct_loader_sync_tp_after_direct_weight_load(self) -> None:
        from unittest.mock import patch

        from spark_ds41.direct_io.direct_loader import _sync_tp_after_direct_weight_load

        gathered: list[tuple[object, object]] = []
        sentinel_cpu_group = object()

        def _ok_gather(out_list, val, group=None):
            gathered.append((val, group))
            out_list[:] = [None, None, None]

        with (
            patch("vllm.distributed.model_parallel_is_initialized", return_value=True),
            patch("torch.distributed.is_initialized", return_value=True),
            patch(
                "vllm.distributed.get_tp_group",
                return_value=SimpleNamespace(world_size=3, cpu_group=sentinel_cpu_group),
            ),
            patch("torch.distributed.all_gather_object", side_effect=_ok_gather),
        ):
            _sync_tp_after_direct_weight_load(None)
        self.assertEqual(gathered, [(None, sentinel_cpu_group)])

        # A peer rank error aborts healthy ranks immediately instead of stranding them.
        def _peer_err_gather(out_list, val, group=None):
            out_list[:] = [None, "OSError: short read", None]

        with (
            patch("vllm.distributed.model_parallel_is_initialized", return_value=True),
            patch("torch.distributed.is_initialized", return_value=True),
            patch(
                "vllm.distributed.get_tp_group",
                return_value=SimpleNamespace(world_size=3, cpu_group=sentinel_cpu_group),
            ),
            patch("torch.distributed.all_gather_object", side_effect=_peer_err_gather),
        ):
            with self.assertRaisesRegex(RuntimeError, "rank 1: OSError: short read"):
                _sync_tp_after_direct_weight_load(None)

        gathered.clear()
        with (
            patch("vllm.distributed.model_parallel_is_initialized", return_value=True),
            patch("torch.distributed.is_initialized", return_value=True),
            patch(
                "vllm.distributed.get_tp_group",
                return_value=SimpleNamespace(world_size=1, cpu_group=sentinel_cpu_group),
            ),
            patch("torch.distributed.all_gather_object", side_effect=_ok_gather),
        ):
            _sync_tp_after_direct_weight_load(None)
        self.assertEqual(gathered, [])


@unittest.skipUnless(
    HAS_VLLM and torch is not None and torch.cuda.is_available(),
    "requires CUDA + TileLang runtime",
)
class LiteTileLangCudaEquivalenceTest(unittest.TestCase):
    """Bit-for-bit GPU equivalence of TileLang lite kernels against PyTorch references."""

    def test_tilelang_lite_moe_and_greedy_kernels_match_reference(self) -> None:
        from spark_ds41.model.lite_moe import prune_lite_routes_reference
        from spark_ds41.sampling.lite_greedy import (
            lite_greedy_rejection_sample_fused,
            lite_greedy_verify_reference,
        )
        from spark_ds41.tilelang.lite_moe import mark_lite_rows, prune_lite_routes

        dev = torch.device("cuda")
        rows = torch.zeros(6, dtype=torch.int32, device=dev)
        idx_mapping = torch.tensor([0, 1, 2], dtype=torch.int64, device=dev)
        qsl = torch.tensor([0, 2, 4, 6], dtype=torch.int32, device=dev)
        marks = torch.tensor([0, 1, 1], dtype=torch.int32, device=dev)
        # Slot 0: stock decode; Slot 1: lite prefill (computed 4 < prefill 8 -> mode 0);
        # Slot 2: lite decode (computed 8 >= prefill 8 -> rows 4 and 5 both mode 1:
        # pruning no longer depends on a token's position within the step).
        computed = torch.tensor([8, 4, 8], dtype=torch.int32, device=dev)
        prefill = torch.tensor([8, 8, 8], dtype=torch.int32, device=dev)
        input_ids = torch.tensor([10, 11, 12, 13, 14, 15], dtype=torch.int32, device=dev)
        mark_lite_rows(rows, idx_mapping, qsl, marks, computed, prefill, input_ids)
        self.assertEqual(rows.cpu().tolist(), [0, 0, 0, 0, 1, 1])
        rows_i32 = torch.zeros_like(rows)
        mark_lite_rows(
            rows_i32,
            idx_mapping.to(torch.int32),
            qsl,
            marks,
            computed,
            prefill,
            input_ids,
        )
        self.assertEqual(rows_i32.cpu().tolist(), [0, 0, 0, 0, 1, 1])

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
        ref_ids, ref_w = prune_lite_routes_reference(
            ids.cpu(),
            weights.cpu(),
            rows.cpu(),
            anchor_top_k=4,
            draft_top_k=3,
            min_top_k=2,
            min_weight_share=0.08,
        )
        prune_lite_routes(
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

        # Compare GPU lite_greedy_rejection_sample_fused vs CPU reference.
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

        gpu_s, gpu_ns, gpu_nr, _ = lite_greedy_rejection_sample_fused(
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
        ref_s, ref_ns, ref_nr, _ = lite_greedy_verify_reference(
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

    def test_tilelang_cert2_coupled_screen_matches_unscreened_shard_reduction(self) -> None:
        from torch import nn

        from spark_ds41.sampling.tilelang_sampling import coupled_shard_pair_and_topk
        from spark_ds41.tilelang.vocab import (
            pack_bf16_weight,
            project_head,
            project_head_coupled_pairs,
        )

        dev = torch.device("cuda")
        torch.manual_seed(1442)
        n_vocab, k_dim, rows = 256, 256, 6
        raw_w = (torch.randn(n_vocab, k_dim, device=dev) * 0.15).to(torch.bfloat16)
        packed = pack_bf16_weight(raw_w)

        layer = nn.Module()
        layer.register_buffer("weight", packed.values)
        layer.register_buffer("weight_exception_rows", packed.exception_rows)
        layer.register_buffer("weight_exception_entries", packed.exception_entries)
        layer.register_buffer("weight_row_offsets", packed.row_offsets)
        layer.packed_bf16_in_features = k_dim
        layer.packed_bf16_exponent_base = packed.exponent_base
        layer.tilelang_vocab_dtype = torch.bfloat16

        x = (torch.randn(rows, k_dim, device=dev) * 0.5).to(torch.bfloat16)
        idx_map = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.int32, device=dev)
        temps = torch.tensor([0.0, 0.7, 1.1], dtype=torch.float32, device=dev)
        seeds = torch.tensor([101, 20202, 99991], dtype=torch.int64, device=dev)
        pos = torch.arange(10, 10 + rows, dtype=torch.int64, device=dev)
        cut_cols = torch.tensor([-1, -1, 7, -1, -1, -1], dtype=torch.int32, device=dev)

        # Unscreened exact 12-bit packed-BF16 logits + coupled_shard_pair_and_topk reference
        from spark_ds41.tilelang.vocab import _bf16_head_kernels, _packed_head_kernels

        del _bf16_head_kernels
        p_kernels = _packed_head_kernels(layer, torch.bfloat16)
        layer.tilelang_vocab = {
            bm: fn(*args, **kw) for bm, (fn, args, kw) in p_kernels.items()
        }
        exact_logits = project_head(layer, x)

        for idx_dtype in (torch.int64, torch.int32):
            idx_arg = idx_map.to(idx_dtype)
            for top_k in (1, 4):
                ref_out = coupled_shard_pair_and_topk(
                    exact_logits,
                    n_vocab,
                    1000,
                    idx_arg,
                    temps,
                    seeds,
                    pos,
                    top_k=top_k,
                    cut_cols=cut_cols,
                )
                cert_out = project_head_coupled_pairs(
                    layer,
                    x,
                    vocab=n_vocab,
                    vocab_start=1000,
                    expanded_idx_mapping=idx_arg,
                    temperature=temps,
                    seeds=seeds,
                    pos=pos,
                    tp_size=1,
                    cut_cols=cut_cols,
                    top_k=top_k,
                )
                if top_k == 1:
                    self.assertTrue(torch.equal(cert_out[:, 1], ref_out[:, 1]))
                    self.assertTrue(
                        torch.allclose(cert_out[:, 0], ref_out[:, 0], atol=1e-4, rtol=1e-4)
                    )
                else:
                    _, ref_tk = ref_out
                    _, cert_tk = cert_out
                    self.assertTrue(torch.equal(cert_tk[:, top_k:], ref_tk[:, top_k:]))
                    self.assertTrue(
                        torch.allclose(
                            cert_tk[:, :top_k], ref_tk[:, :top_k], atol=1e-4, rtol=1e-4
                        )
                    )
                    self.assertEqual(
                        cert_tk.data_ptr(),
                        layer._tilelang_vocab_coupled_scratch[3].data_ptr(),
                    )

        # Verify TP=4 NaN winner symmetry across top_k == 1 and top_k == 4 on GPU
        # for both coupled_shard_pair_and_topk and CERT=2 project_head_coupled_pairs:
        # Shard 0 is finite, Shard 1 has NaNs, Shard 2 has higher finite logits.
        x_nan = x[:2].clone()
        x_nan[1, 0] = float("nan")
        logits_s0 = exact_logits[:2].clone()
        logits_s1 = exact_logits[:2].clone()
        logits_s1[0, 5] = float("nan")
        logits_s1[0, 19] = float("nan")
        idx_2 = idx_map[:2].to(torch.int64)
        pos_2 = pos[:2]
        cut_2 = torch.tensor([-1, 0], dtype=torch.int32, device=dev)

        s0_p1 = coupled_shard_pair_and_topk(
            logits_s0, n_vocab, 0, idx_2, temps, seeds, pos_2, top_k=1, cut_cols=cut_2
        )
        s1_p1 = coupled_shard_pair_and_topk(
            logits_s1, n_vocab, n_vocab, idx_2, temps, seeds, pos_2, top_k=1, cut_cols=cut_2
        )
        _, s0_tk4 = coupled_shard_pair_and_topk(
            logits_s0, n_vocab, 0, idx_2, temps, seeds, pos_2, top_k=4, cut_cols=cut_2
        )
        _, s1_tk4 = coupled_shard_pair_and_topk(
            logits_s1, n_vocab, n_vocab, idx_2, temps, seeds, pos_2, top_k=4, cut_cols=cut_2
        )
        self.assertTrue(torch.isnan(s1_p1[0, 0]).item())
        self.assertTrue(torch.isnan(s1_tk4[0, 0]).item())
        self.assertEqual(float(s1_p1[0, 1].item()), float(n_vocab + 5))
        self.assertEqual(float(s1_tk4[0, 4].item()), float(n_vocab + 5))
        # Secondary NaN slot (r == 1) is mapped to -inf while r == 0 preserves NaN.
        self.assertEqual(float(s1_tk4[0, 1].item()), float("-inf"))

        cert_nan_p1 = project_head_coupled_pairs(
            layer,
            x_nan,
            vocab=n_vocab,
            vocab_start=0,
            expanded_idx_mapping=idx_2,
            temperature=temps,
            seeds=seeds,
            pos=pos_2,
            tp_size=1,
            cut_cols=cut_2,
            top_k=1,
        )
        _, cert_nan_tk4 = project_head_coupled_pairs(
            layer,
            x_nan,
            vocab=n_vocab,
            vocab_start=0,
            expanded_idx_mapping=idx_2,
            temperature=temps,
            seeds=seeds,
            pos=pos_2,
            tp_size=1,
            cut_cols=cut_2,
            top_k=4,
        )
        # Row 1 of x_nan is all-NaN with cut_col=0 -> first unmasked index 1 wins on both top_k=1 and top_k=4!
        self.assertTrue(torch.isnan(cert_nan_p1[1, 0]).item())
        self.assertTrue(torch.isnan(cert_nan_tk4[1, 0]).item())
        self.assertEqual(float(cert_nan_p1[1, 1].item()), 1.0)
        self.assertEqual(float(cert_nan_tk4[1, 4].item()), 1.0)
        self.assertTrue(torch.all(cert_nan_tk4[1, 1:4] == float("-inf")).item())

    def test_coupled_screen_matches_full_head_at_every_screened_width(self) -> None:
        from types import SimpleNamespace

        from spark_ds41.sampling.tilelang_sampling import coupled_shard_pair_and_topk
        from spark_ds41.tilelang.vocab import (
            cert_max_rows,
            pack_bf16_weight,
            prepare_packed_head,
            project_head,
            project_head_coupled_pairs,
        )

        dev = torch.device("cuda")
        torch.manual_seed(1443)
        # K above two column groups, so each token tile runs its serving configuration.
        n_vocab, k_dim = 1024, 1024
        packed = pack_bf16_weight(
            (torch.randn(n_vocab, k_dim, device=dev) * 0.15).to(torch.bfloat16)
        )
        layer = SimpleNamespace(
            weight=packed.values,
            weight_exception_rows=packed.exception_rows,
            weight_exception_entries=packed.exception_entries,
            weight_row_offsets=packed.row_offsets,
            packed_bf16_in_features=k_dim,
            packed_bf16_exponent_base=packed.exponent_base,
            tilelang_vocab_dtype=torch.float32,
        )
        prepare_packed_head(layer, torch.float32)
        temps = torch.tensor([0.0, 0.7, 1.0], dtype=torch.float32, device=dev)
        seeds = torch.tensor([101, 20202, 99991], dtype=torch.int64, device=dev)
        for rows in (16, 17, 32, 33, 48, cert_max_rows()):
            x = (torch.randn(rows, k_dim, device=dev) * 0.5).to(torch.bfloat16)
            slots = torch.arange(rows, dtype=torch.int64, device=dev) % 3
            pos = torch.arange(10, 10 + rows, dtype=torch.int64, device=dev)
            with self.subTest(rows=rows):
                full = coupled_shard_pair_and_topk(
                    project_head(layer, x), n_vocab, 1000, slots, temps, seeds, pos
                )
                screened = project_head_coupled_pairs(
                    layer,
                    x,
                    vocab=n_vocab,
                    vocab_start=1000,
                    expanded_idx_mapping=slots,
                    temperature=temps,
                    seeds=seeds,
                    pos=pos,
                )
                self.assertTrue(torch.equal(screened[:, :2], full[:, :2]))


if __name__ == "__main__":
    unittest.main()
