# SPDX-License-Identifier: Apache-2.0
"""Host-runnable unit tests for structured ``vllm_config.additional_config`` feature wiring."""

from __future__ import annotations

import os
from types import SimpleNamespace as NS

import pytest

from spark_ds41 import cluster_features
from spark_ds41.worker import cpu_affinity


@pytest.fixture(autouse=True)
def _reset_cluster_features(monkeypatch: pytest.MonkeyPatch):
    saved_env = os.environ.copy()
    yield
    os.environ.clear()
    os.environ.update(saved_env)
    cluster_features.configure_cluster_features(NS(additional_config={}))


def _served(additional_config=None, *, layers=40, stages=1, async_scheduling=True):
    return NS(
        additional_config=additional_config or {},
        model_config=NS(hf_text_config=NS(num_hidden_layers=layers)),
        parallel_config=NS(pipeline_parallel_size=stages),
        scheduler_config=NS(async_scheduling=async_scheduling),
    )


def test_full_additional_config_schema_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = NS(
        additional_config={
            "ced": {
                "replay_window": 2560,
                "prefix_extend": True,
            },
            "dead_rows_tau": 0.2,
            "display_carveout_weights": False,
            "roce_aux_efficiency_cores": True,
            "l2_prefetch": {
                "enabled": True,
                "wo_mb": 15,
                "ffn_mb": 12,
                "next_mb": 12,
                "grid": 2,
                "wo_bands": "17-32=10",
            },
            "scheduler": {
                "idle_burst_coalesce_ms": 20,
                "idle_burst_quiet_ms": 0.4,
                "late_admission_layer": 30,
            },
            "expert_offload": {
                "slots": 240,
                "global_pool": True,
                "global_slots": 10120,
                "static_slots": 0,
                "cache_dir": "/cache/ds41_expert_slots",
                "half_life": 32,
                "hotlist": "multidomain",
                "hotlist_mode": "pure",
                "lookahead": True,
                "lookahead_cap": 2,
                "lookahead_topk": 6,
                "lru_window_frac": 0.5,
                "prefill_protect_rows": 24,
                "offload_dspark": False,
                "dspark_slots": 0,
            },
            "pipeline_parallel": {
                "sparknet_p2p": True,
            },
            "sink": {
                "enabled": True,
                "rejection": True,
                "column": 2455,
                "threshold": 85000.0,
                "max_retries": 4,
            },
        }
    )

    cluster_features.configure_cluster_features(cfg)

    assert cluster_features.get_display_carveout_weights(cfg) is False
    assert cluster_features.get_roce_aux_efficiency_cores(cfg) is True
    assert cluster_features.get_pp_sparknet_p2p(cfg) is True
    assert os.environ[cpu_affinity.ENV_PP_SPARKNET_P2P] == "1"
    assert os.environ["VLLM_DS41_EXPERT_SLOTS"] == "240"

    eo = cluster_features.get_expert_offload_config(cfg)
    assert eo.enabled is True
    assert eo.slots == 240
    assert eo.global_pool is True
    assert eo.global_slots == 10120
    assert eo.static_slots == 0
    assert eo.cache_dir == "/cache/ds41_expert_slots"
    assert eo.half_life == pytest.approx(32.0)
    assert eo.hotlist == "multidomain"
    assert eo.hotlist_mode == "pure"
    assert eo.lookahead is True
    assert eo.lookahead_cap == 2
    assert eo.lookahead_topk == 6
    assert eo.lru_window_frac == pytest.approx(0.5)
    assert eo.prefill_protect_rows == 24
    assert eo.offload_dspark is False
    assert eo.dspark_slots == 48  # 0 resolves to default minimum reserve 48 when unused

    fp = cluster_features.provenance_fingerprint(cfg)
    assert "dead_rows_tau" not in fp  # accepted from older profiles, and unused
    assert '"replay_window":2560' in fp
    assert '"sink":' in fp

    sink_feat = cluster_features.get_sink_feature_config(cfg)
    assert sink_feat == cluster_features.SinkFeatureConfig(
        enabled=True,
        rejection=True,
        column=2455,
        threshold=85000.0,
        max_retries=4,
    )
    assert cluster_features.get_sink_feature_config(
        NS(additional_config={})
    ) == cluster_features.SinkFeatureConfig()


def test_late_admission_runs_wherever_a_step_can_queue(monkeypatch) -> None:
    for served, layer in (
        (_served(), "30"),
        (_served(async_scheduling=None), "30"),  # vLLM has not decided yet
        (_served(async_scheduling=False), "-1"),
        (_served(stages=2), "-1"),
        (_served(layers=30), "-1"),
        (NS(additional_config={}), "-1"),
    ):
        monkeypatch.setenv("VLLM_LATE_ADMISSION_LAYER", "5")
        cluster_features.configure_cluster_features(served)
        assert os.environ["VLLM_LATE_ADMISSION_LAYER"] == layer


def test_pipeline_stages_may_say_that_they_do_not_pause_a_prefill() -> None:
    off = {"scheduler": {"prefill_layer_segments": {"enabled": False}}}
    cluster_features.refuse_other_paths(_served(off, stages=2))
    with pytest.raises(ValueError, match="prefill_layer_segments.enabled is False"):
        cluster_features.refuse_other_paths(_served(off))


def test_a_former_setting_may_only_name_the_path_that_is_left() -> None:
    refuse = cluster_features.refuse_other_paths
    for add_cfg in ({}, {"ced": None}, {"ced": {}}, {"ced": {"prefix_extend": True}}):
        refuse(NS(additional_config=add_cfg))
    other = NS(additional_config={"ced": {"prefix_extend": False}})
    with pytest.raises(ValueError, match="ced.prefix_extend is False"):
        refuse(other)
    with pytest.raises(ValueError, match="ced.prefix_extend is False"):
        cluster_features.configure_cluster_features(other)


def test_expert_offload_tp1_and_legacy_env_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    tp1_cfg = NS(
        additional_config={
            "expert_offload": {
                "slots": "auto",
                "global_pool": True,
                "global_slots": 5120,
                "static_slots": 0,
                "offload_dspark": True,
                "dspark_slots": 96,
            }
        }
    )
    eo_tp1 = cluster_features.configure_expert_offload(tp1_cfg)
    assert eo_tp1.slots == -1
    assert eo_tp1.enabled is True
    assert eo_tp1.offload_dspark is True
    assert eo_tp1.dspark_slots == 96
    assert os.environ["VLLM_DS41_EXPERT_SLOTS"] == "-1"

    # Empty additional_config falls back to legacy env for 1209 compatibility / tests.
    empty_cfg = NS(additional_config={})
    cluster_features.configure_expert_offload(empty_cfg)
    monkeypatch.setenv("VLLM_DS41_EXPERT_SLOTS", "108")
    monkeypatch.setenv("VLLM_DS41_OFFLOAD_DSPARK", "1")
    monkeypatch.setenv("VLLM_DS41_DSPARK_SLOTS", "64")
    eo_env = cluster_features.get_expert_offload_config(empty_cfg)
    assert eo_env.slots == 108
    assert eo_env.offload_dspark is True
    assert eo_env.dspark_slots == 64


def test_sink_secondary_gate_feature_config() -> None:
    cfg = NS(
        additional_config={
            "sink": {
                "enabled": True,
                "threshold": 70000.0,
                "low_threshold": 40000.0,
                "bos_cos_threshold": 0.75,
            }
        }
    )
    assert cluster_features.get_sink_feature_config(cfg) == cluster_features.SinkFeatureConfig(
        enabled=True,
        threshold=70000.0,
        low_threshold=40000.0,
        bos_cos_threshold=0.75,
    )


def test_a_prefill_never_pauses_past_the_layer_that_picks_candidates() -> None:
    def config(boundaries, **text_config):
        return NS(
            additional_config={
                "scheduler": {"prefill_layer_segments": {"boundaries": boundaries}}
            },
            model_config=NS(hf_text_config=NS(**text_config)),
        )

    parse = cluster_features.get_prefill_layer_segments_config
    assert parse(config([2, 14, 20])).boundaries == (2, 14, 20)
    with pytest.raises(ValueError, match="past layer 20"):
        parse(config([2, 14, 21]))
    # The model says which layer that is.
    assert parse(config([2, 24], candidate_source_layer_id=24)).boundaries == (2, 24)
    with pytest.raises(ValueError, match="past layer 12"):
        parse(config([2, 14], candidate_source_layer_id=12))
