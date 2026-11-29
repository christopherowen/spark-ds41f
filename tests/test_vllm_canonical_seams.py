"""Repository checks for the canonical vllm-project/vllm + spark_ds41 rebase."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments" / "2026-11-28-canonical-vllm-rebase"


class CanonicalVllmSeamsTests(unittest.TestCase):
    def test_canonical_rebase_profile_isolates_single_variable(self) -> None:
        tp3 = json.loads((EXP / "tp3.json").read_text())
        env = tp3.get("set", {}).get("environment", {})
        self.assertNotIn("VLLM_SHARE_PYNCCL_COMMS", env)
        self.assertEqual(tp3["extends"]["config"], "releases/spark-ds41f-1126/cluster.json")
        self.assertEqual(tp3["extends"]["shape"], "tp3-triangle")

    def test_canonical_rebase_series_has_no_dead_kv_specs_or_double_observe(self) -> None:
        series_file = EXP / "vllm" / "series"
        patch_names = [
            line.strip()
            for line in series_file.read_text().splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        self.assertEqual(len(patch_names), 9)
        combined = "\n".join((EXP / "vllm" / name).read_text() for name in patch_names)

        # Retired fork KV specs and dead hooks must not reappear
        self.assertNotIn("class CircularBufferSpec", combined)
        self.assertNotIn("class SlidingWindowMLASpec", combined)
        self.assertNotIn("def select_kernel_block_sizes", combined)
        self.assertNotIn("prefill_replay_tokens", combined)
        self.assertNotIn("vllm/v1/worker/gpu/spec_decode/speculator.py", combined)

        # Required parity and safety hooks must be present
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
            "self._init_sink()",
            "self._spark_dummy_sampler_run(",
            "sink_draft_zero_req_ids",
            "class SinkStats:",
            "build_sink_usage",
            "class _LazyPILImage(",
            "weight_digest.log_weight_digest",
        ):
            self.assertIn(hook, combined)

        # Every vLLM seam patch carries required AGENTS.md provenance trailers
        for name in patch_names:
            patch_text = (EXP / "vllm" / name).read_text()
            for trailer in (
                "Upstream base:",
                "Rationale:",
                "Quality impact:",
                "Tests:",
                "Upstream status:",
            ):
                self.assertIn(trailer, patch_text, f"{name} missing {trailer}")


if __name__ == "__main__":
    unittest.main()
