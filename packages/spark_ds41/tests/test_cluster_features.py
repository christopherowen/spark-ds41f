# SPDX-License-Identifier: Apache-2.0
"""Host-runnable unit tests for structured ``vllm_config.additional_config`` feature wiring."""

from __future__ import annotations

import os
from types import SimpleNamespace as NS

import pytest

from spark_ds41 import cluster_features


@pytest.fixture(autouse=True)
def _reset_cluster_features(monkeypatch: pytest.MonkeyPatch):
    saved_env = os.environ.copy()
    yield
    os.environ.clear()
    os.environ.update(saved_env)
    cluster_features.configure_cluster_features(NS(additional_config={}))


def _served(additional_config=None, *, layers=40, async_scheduling=True):
    return NS(
        additional_config=additional_config or {},
        model_config=NS(hf_text_config=NS(num_hidden_layers=layers)),
        scheduler_config=NS(async_scheduling=async_scheduling),
    )


def test_full_additional_config_schema_resolution() -> None:
    cfg = NS(
        additional_config={
            "ced": {
                "replay_window": 2560,
                "prefix_extend": True,
            },
            "dead_rows_tau": 0.2,
            "display_carveout_weights": False,
            "l2_prefetch": {
                "enabled": True,
                "wo_mb": 15,
                "ffn_mb": 12,
                "next_mb": 12,
                "grid": 4,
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
                "slot_memory": "device",
                "static_slots": 0,
                "cache_dir": "/cache/ds41_expert_slots",
                "half_life": 128,
                "hotlist": "multidomain",
                "hotlist_mode": "pure",
                "lookahead": True,
                "lookahead_cap": 2,
                "lookahead_topk": 4,
                "lru_window_frac": 0.5,
                "prefill_protect_rows": 24,
                "offload_dspark": False,
                "dspark_slots": 0,
            },
            "sink": {
                "enabled": True,
                "rejection": True,
                "column": 2455,
                "threshold": 5000.0,
                "max_retries": 3,
            },
        }
    )

    cluster_features.configure_cluster_features(cfg)

    assert cluster_features.get_display_carveout_weights(cfg) is False
    assert cluster_features.get_memory_guard_bytes(cfg) == 3 << 30  # nothing says so
    assert cluster_features.get_memory_guard_bytes(NS(additional_config={"memguard_gib": 2})) == 2 << 30

    eo = cluster_features.get_expert_offload_config(cfg)
    assert eo.enabled is True
    assert eo.global_slots == 10120
    assert eo.cache_dir == "/cache/ds41_expert_slots"
    assert eo.prefill_protect_rows == 24
    assert eo.offload_dspark is False
    assert eo.dspark_slots == 48  # 0 resolves to default minimum reserve 48 when unused
    assert eo.prefill_memory_slots == 0
    assert eo.pair_eviction is False
    assert eo.prefill_scratch_in_slots is False

    fp = cluster_features.provenance_fingerprint(cfg)
    assert "dead_rows_tau" not in fp  # accepted from older profiles, and unused
    assert '"replay_window":2560' in fp
    assert '"sink":' in fp


def test_late_admission_runs_wherever_a_step_can_queue(monkeypatch) -> None:
    for served, layer in (
        (_served(), "30"),
        (_served(async_scheduling=None), "30"),  # vLLM has not decided yet
        (_served(async_scheduling=False), "-1"),
        (_served(layers=30), "-1"),
        (NS(additional_config={}), "-1"),
    ):
        monkeypatch.setenv("VLLM_LATE_ADMISSION_LAYER", "5")
        cluster_features.configure_cluster_features(served)
        assert os.environ["VLLM_LATE_ADMISSION_LAYER"] == layer


def test_the_start_of_the_former_fit_is_no_price_for_one_spark() -> None:
    def config(price, *, slots=5640, ranks=1):
        return NS(
            additional_config={"expert_offload": {"global_slots": slots}} if slots else {},
            parallel_config=NS(tensor_parallel_size=ranks),
            speculative_config=NS(adaptive_verification_row_cost=price),
        )

    refuse = cluster_features.refuse_fitted_row_cost
    for served in (config(0.2), config(0.17), config(None), config(0.38, slots=0), config(0.38, ranks=2)):
        refuse(served)
    refuse(NS(additional_config={"expert_offload": {"global_slots": 5640}}, speculative_config=None))
    with pytest.raises(ValueError, match="row_cost is 0.38.*Set 0.2"):
        refuse(config(0.38))
    with pytest.raises(ValueError, match="no longer the start of a fit"):
        cluster_features.configure_cluster_features(config(0.38))


def test_a_former_setting_may_only_name_the_path_that_is_left() -> None:
    refuse = cluster_features.refuse_other_paths
    for add_cfg in ({}, {"ced": None}, {"ced": {}}, {"ced": {"prefix_extend": True}}):
        refuse(NS(additional_config=add_cfg))
    with pytest.raises(ValueError, match="prefill_layer_segments.enabled is False"):
        refuse(_served({"scheduler": {"prefill_layer_segments": {"enabled": False}}}))
    for sink in ({"threshold": 70000.0}, {"low_threshold": 40000.0}):
        with pytest.raises(ValueError, match="this runtime only has"):
            refuse(NS(additional_config={"sink": sink}))
    with pytest.raises(ValueError, match="expert_offload.prefill_next_use is False"):
        refuse(NS(additional_config={"expert_offload": {"prefill_next_use": False}}))
    other = NS(additional_config={"ced": {"prefix_extend": False}})
    with pytest.raises(ValueError, match="ced.prefix_extend is False"):
        refuse(other)
    with pytest.raises(ValueError, match="expert_offload.slot_memory is 'pinned'"):
        refuse(NS(additional_config={"expert_offload": {"slot_memory": "pinned"}}))
    with pytest.raises(ValueError, match="ced.prefix_extend is False"):
        cluster_features.configure_cluster_features(other)


def test_expert_offload_on_one_spark_and_without_it(monkeypatch: pytest.MonkeyPatch) -> None:
    tp1_cfg = NS(
        additional_config={
            "expert_offload": {
                "slots": 108,
                "global_pool": True,
                "global_slots": 5120,
                "static_slots": 0,
                "offload_dspark": True,
                "dspark_slots": 96,
                "prefill_memory_slots": 200,
                "pair_eviction": True,
                "slot_memory": "device",
                "prefill_scratch_in_slots": True,
            }
        }
    )
    eo_tp1 = cluster_features.configure_expert_offload(tp1_cfg)
    assert eo_tp1.global_slots == 5120
    assert eo_tp1.enabled is True
    assert eo_tp1.offload_dspark is True
    assert eo_tp1.dspark_slots == 96
    assert eo_tp1.prefill_memory_slots == 200
    sizes = cluster_features.ChunkSizes(32768, 61440, 32816, 61488)
    assert eo_tp1.long_chunk_memory_slots(sizes, 17_500_000) == 200 + 680
    assert eo_tp1.long_chunk_memory_slots(cluster_features.ChunkSizes(32768), 17_500_000) == 200
    assert eo_tp1.pair_eviction is True
    assert eo_tp1.prefill_scratch_in_slots is True

    # A process that has no config at hand sees what it was configured with.
    monkeypatch.setattr(cluster_features, "_ACTIVE_ADDITIONAL_CONFIG", None)
    monkeypatch.setattr(cluster_features, "_current_vllm_config_or_none", lambda: None)
    assert cluster_features.get_expert_offload_config() == eo_tp1

    # Without the block every expert stays in memory. With it, their number has to be there.
    with pytest.raises(ValueError, match="needs global_slots"):
        cluster_features.configure_expert_offload(NS(additional_config={"expert_offload": {"slots": 108}}))
    resident = cluster_features.configure_expert_offload(NS(additional_config={}))
    assert not resident.enabled
    assert cluster_features.get_expert_offload_config() == resident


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


def test_the_longest_chunk_that_pauses_is_not_below_the_shortest() -> None:
    def parse(**segments):
        return cluster_features.get_prefill_layer_segments_config(
            NS(additional_config={"scheduler": {"prefill_layer_segments": segments}})
        )

    assert parse(min_tokens=4096).max_tokens == 0
    assert parse(max_tokens=16384).max_tokens == 16384
    with pytest.raises(ValueError, match="not be below min_tokens"):
        parse(min_tokens=4096, max_tokens=4095)
    with pytest.raises(ValueError, match="positive integer"):
        parse(max_tokens=0)
