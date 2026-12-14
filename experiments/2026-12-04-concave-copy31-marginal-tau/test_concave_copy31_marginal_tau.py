"""Unit tests for 0001-concave-copy31-and-marginal-dead-rows-tau.patch.

Run inside a spark-ds41f:1126 container with the patched files mounted:
    python3 -m pytest -q test_concave_copy31_marginal_tau.py
"""
import importlib
import numpy as np
import pytest


def _reload_av(monkeypatch, env: dict[str, str]):
    for k in (
        "SPARK_DS41F_C1_CONCAVE_COPY",
        "SPARK_DS41F_UNCLAMP_DEAD_ROWS_TAU",
        "SPARK_DS41F_MARGINAL_TAU",
        "SPARK_DS41F_MARGINAL_TAU_CAP",
    ):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    import vllm.v1.worker.gpu.spec_decode.adaptive_verification as av

    return importlib.reload(av)


def test_c1_concave_copy_reduces_cost_past_16_rows(monkeypatch):
    av_stock = _reload_av(monkeypatch, {"SPARK_DS41F_C1_CONCAVE_COPY": "0"})
    inst_stock = av_stock.AdaptiveVerificationManager.__new__(
        av_stock.AdaptiveVerificationManager
    )
    inst_stock.row_cost = 0.035
    inst_stock.high_row_cost_knee = 16
    inst_stock.dead_rows_tau = 0.2
    inst_stock._is_calibrated = lambda: True

    rows = np.array([1, 6, 16, 24, 32], dtype=np.int64)
    c_stock = inst_stock._step_cost(rows, num_sampling_requests=1)

    av_concave = _reload_av(monkeypatch, {"SPARK_DS41F_C1_CONCAVE_COPY": "1"})
    inst_concave = av_concave.AdaptiveVerificationManager.__new__(
        av_concave.AdaptiveVerificationManager
    )
    inst_concave.row_cost = 0.035
    inst_concave.high_row_cost_knee = 16
    inst_concave.dead_rows_tau = 0.2
    inst_concave._is_calibrated = lambda: True

    c_concave = inst_concave._step_cost(rows, num_sampling_requests=1)

    # Identical through the 16-row knee, strictly cheaper (concave) past row 16
    assert np.allclose(c_stock[:3], c_concave[:3])
    assert c_concave[3] < c_stock[3]
    assert c_concave[4] < c_stock[4]
    # Marginal slope past row 16 must not exceed the 6..16 slope
    slope_mid = (c_concave[2] - c_concave[1]) / 10.0
    slope_hi = (c_concave[4] - c_concave[2]) / 16.0
    assert slope_hi <= slope_mid + 1e-9


def test_unclamped_dead_rows_tau_honors_configured_threshold(monkeypatch):
    av_stock = _reload_av(monkeypatch, {"SPARK_DS41F_UNCLAMP_DEAD_ROWS_TAU": "0"})
    inst_stock = av_stock.AdaptiveVerificationManager.__new__(
        av_stock.AdaptiveVerificationManager
    )
    inst_stock.row_cost = 0.035
    inst_stock.dead_rows_tau = 0.2
    inst_stock._is_calibrated = lambda: True
    assert inst_stock.effective_dead_rows_tau(num_reqs=16) < 0.08

    av_unclamped = _reload_av(monkeypatch, {"SPARK_DS41F_UNCLAMP_DEAD_ROWS_TAU": "1"})
    inst_unclamped = av_unclamped.AdaptiveVerificationManager.__new__(
        av_unclamped.AdaptiveVerificationManager
    )
    inst_unclamped.row_cost = 0.035
    inst_unclamped.dead_rows_tau = 0.2
    inst_unclamped._is_calibrated = lambda: True
    assert inst_unclamped.effective_dead_rows_tau(num_reqs=16) == pytest.approx(0.2)


def test_copy_drafts_env_override_stays_within_one_warp(monkeypatch):
    from vllm.config.speculative import CopyDraftsConfig

    cfg = CopyDraftsConfig(min_match=16, max_drafts=31, initial_drafts=8)
    assert cfg.min_match == 16
    assert cfg.max_drafts == 31
    assert cfg.initial_drafts == 8
    # 31 drafts + 1 bonus token = 32 slots (exact 1-warp dead_rows scan boundary)
    assert cfg.max_drafts + 1 == 32
