"""Offline host-side unit tests for opt-in batch-size-adaptive lite MoE pruning.

Exercises ``packages/spark_ds41/spark_ds41/lite.py``,
``packages/spark_ds41/spark_ds41/model/lite_moe.py``, and ``scripts/recipe.py``
without requiring a GPU or an installed ``vllm`` package.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import types
from typing import Any
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import recipe  # noqa: E402

LITE_PATH = ROOT / "packages" / "spark_ds41" / "spark_ds41" / "lite.py"
LITE_MOE_PATH = ROOT / "packages" / "spark_ds41" / "spark_ds41" / "model" / "lite_moe.py"


def _load_lite_and_moe() -> tuple[Any, Any, dict[str, Any]]:
    saved: dict[str, Any] = {}

    def _set_mod(name: str, mod: types.ModuleType) -> None:
        if name not in saved:
            saved[name] = sys.modules.get(name)
        sys.modules[name] = mod

    spark_pkg = types.ModuleType("spark_ds41")
    spark_pkg.__path__ = [str(ROOT / "packages" / "spark_ds41" / "spark_ds41")]  # type: ignore[attr-defined]
    model_pkg = types.ModuleType("spark_ds41.model")
    model_pkg.__path__ = [str(LITE_MOE_PATH.parent)]  # type: ignore[attr-defined]
    cf_mod = types.ModuleType("spark_ds41.cluster_features")
    cf_mod._current_vllm_config_or_none = lambda: None  # type: ignore[attr-defined]
    cf_mod.get_additional_config = lambda _cfg: {}  # type: ignore[attr-defined]
    _set_mod("spark_ds41", spark_pkg)
    _set_mod("spark_ds41.model", model_pkg)
    _set_mod("spark_ds41.cluster_features", cf_mod)

    if "torch" not in sys.modules:
        try:
            import torch  # noqa: F401
        except ImportError:
            torch_mod = types.ModuleType("torch")
            nn_mod = types.ModuleType("torch.nn")

            class _Module:
                def register_buffer(self, name: str, val: Any, persistent: bool = True) -> None:
                    setattr(self, name, val)

            nn_mod.Module = _Module  # type: ignore[attr-defined]
            torch_mod.nn = nn_mod  # type: ignore[attr-defined]
            torch_mod.int32 = "int32"  # type: ignore[attr-defined]
            torch_mod.Tensor = object  # type: ignore[attr-defined]
            torch_mod.zeros = lambda shape, dtype=None: types.SimpleNamespace(shape=(shape,))  # type: ignore[attr-defined]
            torch_mod.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
                is_available=lambda: False,
                is_current_stream_capturing=lambda: False,
            )
            _set_mod("torch", torch_mod)
            _set_mod("torch.nn", nn_mod)

    l_spec = importlib.util.spec_from_file_location("spark_ds41.lite", LITE_PATH)
    assert l_spec is not None and l_spec.loader is not None
    l_mod = importlib.util.module_from_spec(l_spec)
    _set_mod("spark_ds41.lite", l_mod)
    spark_pkg.lite = l_mod  # type: ignore[attr-defined]
    l_spec.loader.exec_module(l_mod)

    m_spec = importlib.util.spec_from_file_location("spark_ds41.model.lite_moe", LITE_MOE_PATH)
    assert m_spec is not None and m_spec.loader is not None
    m_mod = importlib.util.module_from_spec(m_spec)
    _set_mod("spark_ds41.model.lite_moe", m_mod)
    model_pkg.lite_moe = m_mod  # type: ignore[attr-defined]
    m_spec.loader.exec_module(m_mod)

    return l_mod, m_mod, saved


def _restore_modules(saved: dict[str, Any]) -> None:
    for name, prev in saved.items():
        if prev is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = prev


class LiteMoEAdaptivePruningTests(unittest.TestCase):
    def setUp(self) -> None:
        self.lite, self.lite_moe, self._saved = _load_lite_and_moe()

    def tearDown(self) -> None:
        _restore_modules(self._saved)

    def test_default_disabled_preserves_fixed_batch_invariant_caps(self) -> None:
        cfg = self.lite.parse_lite_config({"enabled": True, "moe": True})
        self.assertFalse(cfg.moe.adaptive_batch_pruning)
        pruning = self.lite_moe.build_lite_moe_pruning(
            num_layers=40,
            moe_layer_indices=range(1, 40),
            max_tokens=256,
            top_k=6,
            lite_cfg=cfg,
        )
        assert pruning is not None
        self.assertFalse(pruning.adaptive_batch_pruning)
        for tokens in (1, 8, 24, 25, 48, 95, 96, 256):
            self.assertEqual(pruning.effective_pruning_caps(tokens), (4, 3, 0.08))

    def test_opt_in_adaptive_batch_pruning_regimes_and_invariants(self) -> None:
        cfg = self.lite.parse_lite_config(
            {"enabled": True, "moe": {"adaptive_batch_pruning": True}}
        )
        self.assertTrue(cfg.moe.adaptive_batch_pruning)
        pruning = self.lite_moe.build_lite_moe_pruning(
            num_layers=40,
            moe_layer_indices=range(1, 40),
            max_tokens=256,
            top_k=6,
            lite_cfg=cfg,
        )
        assert pruning is not None
        self.assertTrue(pruning.adaptive_batch_pruning)
        # Low concurrency (c=1..4): unchanged aggressive pruning
        self.assertEqual(pruning.effective_pruning_caps(8), (4, 3, 0.08))
        self.assertEqual(pruning.effective_pruning_caps(24), (4, 3, 0.08))
        # Mid-batch (c=5..8): raises draft_top_k by 1, capped at anchor_top_k
        self.assertEqual(pruning.effective_pruning_caps(25), (4, 4, 0.08))
        self.assertEqual(pruning.effective_pruning_caps(48), (4, 4, 0.08))
        self.assertEqual(pruning.effective_pruning_caps(95), (4, 4, 0.08))
        # Saturated high-batch (c>=16): relaxes toward full top_k routing
        self.assertEqual(pruning.effective_pruning_caps(96), (6, 5, 0.0))
        self.assertEqual(pruning.effective_pruning_caps(256), (6, 5, 0.0))

        # Tight anchor_top_k=3 enforces eff_draft <= eff_anchor in mid-batch.
        tight = self.lite_moe.LiteMoEPruning(
            layers=[4],
            max_tokens=256,
            top_k=6,
            anchor_top_k=3,
            draft_top_k=3,
            min_top_k=2,
            min_weight_share=0.08,
            adaptive_batch_pruning=True,
        )
        self.assertEqual(tight.effective_pruning_caps(40), (3, 3, 0.08))

    def test_validation_rejects_non_bool_and_recipe_roundtrips(self) -> None:
        with self.assertRaises(ValueError):
            self.lite.parse_lite_config(
                {"enabled": True, "moe": {"adaptive_batch_pruning": "yes"}}
            )
        with self.assertRaises(SystemExit):
            recipe._validate_lite_moe({"adaptive_batch_pruning": 1})

        # Default rendering stays compact bool `True` when adaptive_batch_pruning is off.
        default_rendered = recipe._validate_lite({"enabled": True, "moe": True})
        assert default_rendered is not None
        self.assertIs(default_rendered["moe"], True)

        # Opting in renders explicit moe dict with adaptive_batch_pruning=True,
        # and parses cleanly through spark_ds41.lite.parse_lite_config.
        opt_in_rendered = recipe._validate_lite(
            {"enabled": True, "moe": {"adaptive_batch_pruning": True}}
        )
        assert opt_in_rendered is not None
        self.assertIsInstance(opt_in_rendered["moe"], dict)
        self.assertTrue(opt_in_rendered["moe"]["adaptive_batch_pruning"])
        parsed = self.lite.parse_lite_config(opt_in_rendered)
        self.assertTrue(parsed.moe.adaptive_batch_pruning)


if __name__ == "__main__":
    unittest.main()
