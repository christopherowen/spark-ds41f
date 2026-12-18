"""Repository checks for the canonical vllm-project/vllm + spark_ds41 architecture."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from spark_ds41f import config as spark_config

ROOT = Path(__file__).resolve().parents[1]


class CanonicalVllmSeamsTests(unittest.TestCase):
    def test_active_vllm_seam_series_has_provenance_hooks_and_no_retired_specs(self) -> None:
        lock = json.loads((ROOT / "upstreams.lock.json").read_text(encoding="utf-8"))
        series_rel = lock["sources"]["vllm"]["patch_series"]
        series_file = ROOT / series_rel
        series_dir = series_file.parent
        patch_names = [
            line.strip()
            for line in series_file.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        self.assertEqual(len(patch_names), lock["sources"]["vllm"]["patch_count"])
        combined = "\n".join((series_dir / name).read_text(encoding="utf-8") for name in patch_names)

        # Retired fork KV specs and dead hooks must not reappear
        for retired in (
            "class CircularBufferSpec",
            "class SlidingWindowMLASpec",
            "def select_kernel_block_sizes",
            "prefill_replay_tokens",
            "observe_verification",
            "_setup_dynamo_compile_hook",
            "sagemaker/api_router.py",
        ):
            self.assertNotIn(retired, combined)

        # Required parity and safety hooks must remain present across the seam series
        for hook in (
            "_roce_guarded",
            "display_carveout.start_checks()",
            "_profile_deepseek_v4_attention",
            "_default_sampling_params_for",
            "_mark_steering",
            "_served_model_name",
            "DeepSeekV41ServingParser",
            "def _dsml_open_value_extender(",
            "def __getattr__(name: str):",
            "KV_POISON_WORD = -1",
            "is_device_capability_family(120)",
            "slot_mapping_circular",
            "self._init_sink(",
            "self._spark_dummy_sampler_run(",
            "sink_draft_zero_req_ids",
            "class SinkStats:",
            "build_sink_usage",
            "_LazyPILImage(",
            "weight_digest.log_weight_digest",
            "or compilation_config.uses_legacy_cudagraph_sizes",
            '"VLLM_DS41_L2_PREFETCH_WO_BANDS":',
            '"VLLM_NATIVE_CACHE_DIR":',
            "from vllm.utils.hashing import safe_hash",
            "from fastapi.responses import StreamingResponse",
            "self.sink.log_counts(get_tensor_model_parallel_rank())",
            "get_tensor_model_parallel_rank,",
        ):
            self.assertIn(hook, combined)

        # Core vLLM seam patches carry required AGENTS.md provenance trailers
        for name in patch_names[:9]:
            patch_text = (series_dir / name).read_text(encoding="utf-8")
            for trailer in (
                "Upstream base:",
                "Rationale:",
                "Tests:",
                "Upstream status:",
            ):
                self.assertIn(trailer, patch_text, f"{name} missing {trailer}")
            self.assertTrue(
                any(q in patch_text for q in ("Quality impact:", "Quality implications:", "Quality:")),
                f"{name} missing Quality trailer",
            )

    def test_spark_ds41_plugin_registers_importable_model_paths(self) -> None:
        plugin_src = (
            ROOT / "packages" / "spark_ds41" / "spark_ds41" / "plugin.py"
        ).read_text(encoding="utf-8")
        self.assertIn(
            '"spark_ds41.model.vl_model:DeepseekV41ForCausalLM"',
            plugin_src,
        )
        self.assertIn(
            '"spark_ds41.model.dspark:DSparkDeepseekV4ForCausalLM"',
            plugin_src,
        )
        model_init = (
            ROOT / "packages" / "spark_ds41" / "spark_ds41" / "model" / "__init__.py"
        ).read_text(encoding="utf-8")
        self.assertIn("def __getattr__(name: str):", model_init)
        self.assertIn("DeepseekV41ForCausalLM", model_init)
        self.assertIn("DSparkDeepseekV4ForCausalLM", model_init)

    def test_spark_ds41_hardening_and_recipe_shape_invariants(self) -> None:
        engram_rows = (
            ROOT / "packages" / "spark_ds41" / "spark_ds41" / "tilelang" / "engram_rows.py"
        ).read_text(encoding="utf-8")
        self.assertIn("ENGRAM_SYNC_CLAIMED", engram_rows)
        self.assertIn("atom.cas.relaxed.gpu.global.b32", engram_rows)
        self.assertNotIn("(col_block == 0) & (t == 0)", engram_rows)

        engram_py = (
            ROOT / "packages" / "spark_ds41" / "spark_ds41" / "model" / "engram.py"
        ).read_text(encoding="utf-8")
        self.assertIn("SPARK_DS41F_ENGRAM_IDS_TIMEOUT_MS", engram_py)
        self.assertIn("ids_timeout_s=ENGRAM_IDS_TIMEOUT_S", engram_py)

        ced_py = (
            ROOT / "packages" / "spark_ds41" / "spark_ds41" / "model" / "ced.py"
        ).read_text(encoding="utf-8")
        self.assertIn("CED_CUDAGRAPH_QUERY_LEN = 128", ced_py)
        self.assertIn("VLLM_DS41_CED_REPLAY_WINDOW", ced_py)

        rejection_py = (
            ROOT
            / "packages"
            / "spark_ds41"
            / "spark_ds41"
            / "sampling"
            / "tilelang_rejection.py"
        ).read_text(encoding="utf-8")
        self.assertIn(
            "(temp != T.float32(0)) | (stop_row == end - 1) | (stop_pos == steps)",
            rejection_py,
        )

        tp8 = spark_config.read_cluster("config/cluster.json", "tp8-switched")
        self.assertIn("SPARKNET_ROCE_ALLREDUCE_DISPATCH_MAX_BYTES", tp8["environment"])
        self.assertEqual(tp8["environment"]["SPARKNET_ROCE_PROXY_CPU"], "big")
        self.assertNotIn("NCCL_IB_GID_INDEX", tp8["environment"])

        tp3 = spark_config.read_cluster("config/cluster.json", "tp3-triangle")
        self.assertEqual(tp3["environment"]["NCCL_BUFFSIZE"], "4194304")
        self.assertNotIn("NCCL_LL128_BUFFSIZE", tp3["environment"])

        tp4s = spark_config.read_cluster("config/cluster.json", "tp4-switched")
        self.assertEqual(tp4s["environment"]["NCCL_BUFFSIZE"], "2097152")

        tp3_4k = spark_config.read_cluster("config/cluster.json", "tp3-triangle-4k")
        self.assertEqual(
            tp3_4k["environment"]["PYTORCH_CUDA_ALLOC_CONF"],
            "garbage_collection_threshold:0.6",
        )


if __name__ == "__main__":
    unittest.main()
