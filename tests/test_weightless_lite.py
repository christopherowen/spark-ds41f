"""Offline host-side unit tests for combined weightless-lite (GLP + lite) alias.

Exercises the real ``packages/spark_ds41/spark_ds41/direct_io/weightless.py`` and
``packages/spark_ds41/spark_ds41/lite.py`` without requiring vLLM or a GPU, and
validates the staged vLLM serving seam patch under
``experiments/2026-12-30-weightless-lite/``.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import types
from typing import Any
import unittest

ROOT = Path(__file__).resolve().parents[1]
WEIGHTLESS_PATH = (
    ROOT / "packages" / "spark_ds41" / "spark_ds41" / "direct_io" / "weightless.py"
)
LITE_PATH = ROOT / "packages" / "spark_ds41" / "spark_ds41" / "lite.py"
PATCH_PATH = (
    ROOT
    / "experiments"
    / "2026-12-30-weightless-lite"
    / "0045-Allow-combined-weightless-lite-model-marking.patch"
)
PATCH_0042_PATH = (
    ROOT
    / "experiments"
    / "2026-12-18-tilelang-prefill"
    / "vllm"
    / "0042-Add-LoRA-alias-serving-and-KV-hash-isolation.patch"
)


def _load_weightless_and_lite() -> tuple[Any, Any, Any, dict[str, Any]]:
    """Load real weightless.py and lite.py with minimal vllm.envs stub if vllm is absent."""
    saved: dict[str, Any] = {}

    def _set_mod(name: str, mod: types.ModuleType) -> None:
        if name not in saved:
            saved[name] = sys.modules.get(name)
        sys.modules[name] = mod

    fake_envs = types.ModuleType("vllm.envs")
    fake_envs.WEIGHTLESS_STEER_MODEL = "deepseek-v4.1-flash-weightless"
    fake_envs.WEIGHTLESS_STEER_GENERATION_DEFAULTS = '{"temperature": 0.3, "top_p": 0.95}'

    vllm_pkg = types.ModuleType("vllm")
    vllm_pkg.__path__ = []  # type: ignore[attr-defined]
    vllm_pkg.envs = fake_envs  # type: ignore[attr-defined]
    _set_mod("vllm", vllm_pkg)
    _set_mod("vllm.envs", fake_envs)

    spark_pkg = types.ModuleType("spark_ds41")
    spark_pkg.__path__ = [str(ROOT / "packages" / "spark_ds41" / "spark_ds41")]  # type: ignore[attr-defined]
    direct_io_pkg = types.ModuleType("spark_ds41.direct_io")
    direct_io_pkg.__path__ = [str(WEIGHTLESS_PATH.parent)]  # type: ignore[attr-defined]
    cf_mod = types.ModuleType("spark_ds41.cluster_features")
    cf_mod._current_vllm_config_or_none = lambda: None  # type: ignore[attr-defined]
    cf_mod.get_additional_config = (  # type: ignore[attr-defined]
        lambda cfg: (getattr(cfg, "additional_config", None) or {})
        if cfg is not None
        else {}
    )

    _set_mod("spark_ds41", spark_pkg)
    _set_mod("spark_ds41.direct_io", direct_io_pkg)
    _set_mod("spark_ds41.cluster_features", cf_mod)

    w_spec = importlib.util.spec_from_file_location(
        "spark_ds41.direct_io.weightless", WEIGHTLESS_PATH
    )
    assert w_spec is not None and w_spec.loader is not None
    w_mod = importlib.util.module_from_spec(w_spec)
    _set_mod("spark_ds41.direct_io.weightless", w_mod)
    direct_io_pkg.weightless = w_mod  # type: ignore[attr-defined]
    w_spec.loader.exec_module(w_mod)

    l_spec = importlib.util.spec_from_file_location("spark_ds41.lite", LITE_PATH)
    assert l_spec is not None and l_spec.loader is not None
    l_mod = importlib.util.module_from_spec(l_spec)
    _set_mod("spark_ds41.lite", l_mod)
    spark_pkg.lite = l_mod  # type: ignore[attr-defined]
    l_spec.loader.exec_module(l_mod)

    return w_mod, l_mod, fake_envs, saved


def _restore_modules(saved: dict[str, Any]) -> None:
    for name, prev in saved.items():
        if prev is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = prev


class WeightlessLiteTests(unittest.TestCase):
    def setUp(self) -> None:
        self.weightless, self.lite, self.envs, self._saved = _load_weightless_and_lite()

    def _set_lite(self, raw: Any) -> None:
        vcfg = types.SimpleNamespace(additional_config={} if raw is None else {"lite": raw})
        self.lite.configure_from_vllm_config(vcfg)

    def tearDown(self) -> None:
        self._set_lite(None)
        _restore_modules(self._saved)

    def test_combined_alias_requires_both_glp_and_lite(self) -> None:
        stock = "deepseek-v4.1-flash"
        steered = "deepseek-v4.1-flash-weightless"
        pure_lite = "deepseek-v4.1-flash-lite"
        combined = "deepseek-v4.1-flash-weightless-lite"

        self.assertEqual(self.weightless.combined_lite_model(), combined)

        # With lite disabled, combined alias is neither steered nor lite.
        self._set_lite(None)
        self.assertTrue(self.weightless.is_steered_model(steered))
        self.assertFalse(self.weightless.is_steered_model(combined))
        self.assertFalse(self.lite.is_lite_model(combined))

        # With both enabled, combined selects both while preserving single variants.
        self._set_lite(
            {
                "enabled": True,
                "served_model_name": pure_lite,
                "generation_defaults": {"temperature": 0.0},
            }
        )
        self.assertTrue(self.weightless.is_steered_model(combined))
        self.assertTrue(self.lite.is_lite_model(combined))

        self.assertTrue(self.weightless.is_steered_model(steered))
        self.assertFalse(self.lite.is_lite_model(steered))

        self.assertFalse(self.weightless.is_steered_model(pure_lite))
        self.assertTrue(self.lite.is_lite_model(pure_lite))

        self.assertFalse(self.weightless.is_steered_model(stock))
        self.assertFalse(self.lite.is_lite_model(stock))

        # Sampling defaults compose cleanly: weightless base overlaid by lite defaults.
        base = {"temperature": 1.0, "top_p": 1.0}
        after_w = self.weightless.sampling_defaults(combined, base)
        after_both = self.lite.sampling_defaults(combined, after_w, n=1)
        self.assertEqual(after_w, {"temperature": 0.3, "top_p": 0.95})
        self.assertEqual(after_both, {"temperature": 0.0, "top_p": 0.95})
        # With n > 1, lite drops temperature=0.0 so weightless stochastic temperature survives.
        self.assertEqual(
            self.lite.sampling_defaults(combined, after_w, n=3),
            {"temperature": 0.3, "top_p": 0.95},
        )

        # Disabling WEIGHTLESS_STEER_MODEL disables combined on both predicates.
        self.envs.WEIGHTLESS_STEER_MODEL = None
        self.assertIsNone(self.weightless.combined_lite_model())
        self.assertFalse(self.weightless.is_steered_model(combined))
        self.assertFalse(self.lite.is_lite_model(combined))

    def test_marks_and_block_hash_keys_compose_independently(self) -> None:
        extra = self.weightless.mark(None, True)
        extra = self.lite.mark(extra, True)
        self.assertEqual(
            extra,
            {self.weightless.EXTRA_ARGS_KEY: True, self.lite.EXTRA_ARGS_KEY: True},
        )
        # Clearing one mark leaves the other intact.
        self.assertEqual(
            self.weightless.mark(extra, False),
            {self.lite.EXTRA_ARGS_KEY: True},
        )
        self.assertEqual(
            self.lite.mark(extra, False),
            {self.weightless.EXTRA_ARGS_KEY: True},
        )
        self.assertNotEqual(self.weightless.BLOCK_HASH_KEY, self.lite.BLOCK_HASH_KEY)

    def test_staged_vllm_patch_matches_0042_seam_and_provenance(self) -> None:
        patch_text = PATCH_PATH.read_text(encoding="utf-8")
        patch_0042 = PATCH_0042_PATH.read_text(encoding="utf-8")
        for trailer in (
            "Upstream base:",
            "Rationale:",
            "Quality impact:",
            "Tests:",
            "Upstream status:",
        ):
            self.assertIn(trailer, patch_text)
        # Patch 0042 introduced the `not is_lite` exclusion that 0045 removes.
        self.assertIn(
            "not is_lora and not is_lite and weightless.is_steered_model(model_name)",
            patch_0042,
        )
        self.assertIn(
            "-            not is_lora and not is_lite and weightless.is_steered_model(model_name)",
            patch_text,
        )
        self.assertIn(
            "+        is_steered = not is_lora and weightless.is_steered_model(model_name)",
            patch_text,
        )


if __name__ == "__main__":
    unittest.main()
