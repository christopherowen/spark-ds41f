"""Unit tests for 0001-copy-drafter-low-conc-short-match.patch.

Run inside a spark-ds41f:1126 container with patched copy_drafts.py mounted:
    python3 -m pytest -q test_copy_drafter_short_match.py
"""
import torch
from vllm.config.speculative import CopyDraftsConfig
from vllm.v1.worker.gpu.spec_decode.copy_drafts import CopyDrafter


class _DummyBuf:
    def __init__(self, tensor: torch.Tensor):
        self.gpu = tensor


class _DummyReqStates:
    def __init__(self, device: torch.device, max_drafts: int = 31, max_reqs: int = 32):
        self.num_speculative_steps = max_drafts
        self.max_num_reqs = max_reqs
        self.total_len = _DummyBuf(torch.zeros(max_reqs, dtype=torch.int32, device=device))
        self.all_token_ids = _DummyBuf(
            torch.zeros((max_reqs, 64), dtype=torch.int32, device=device)
        )


def test_short_match_disabled_by_default(monkeypatch):
    for k in (
        "SPARK_DS41F_COPY_SHORT_MIN_MATCH",
        "SPARK_DS41F_COPY_SHORT_MAX_REQS",
        "SPARK_DS41F_COPY_SHORT_INITIAL_DRAFTS",
    ):
        monkeypatch.delenv(k, raising=False)
    dev = torch.device("cpu")
    cd = CopyDrafter(
        CopyDraftsConfig(min_match=16, max_drafts=31, initial_drafts=8),
        _DummyReqStates(dev),
        5,
        dev,
    )
    assert cd.short_min_match is None
    assert cd.sources_short is None
    assert cd.sources.shape == (32, 32, 5)


def test_short_match_enabled_routes_low_vs_high_concurrency(monkeypatch):
    monkeypatch.setenv("SPARK_DS41F_COPY_SHORT_MIN_MATCH", "8")
    monkeypatch.setenv("SPARK_DS41F_COPY_SHORT_MAX_REQS", "2")
    monkeypatch.setenv("SPARK_DS41F_COPY_SHORT_INITIAL_DRAFTS", "12")
    dev = torch.device("cpu")
    cd = CopyDrafter(
        CopyDraftsConfig(min_match=16, max_drafts=31, initial_drafts=8),
        _DummyReqStates(dev),
        5,
        dev,
    )
    assert cd.min_match == 16
    assert cd.short_min_match == 8
    assert cd.short_max_reqs == 2
    assert cd.short_initial == 12
    assert cd.sources.shape == (32, 32, 5)
    assert cd.sources_short is not None
    assert cd.sources_short.shape == (32, 32, 6)

    seen: list[tuple[int, int, int]] = []

    def _fake_match(idx, hist, tlen, srcs, mm, lookahead):
        seen.append(("match", idx.shape[0], mm, srcs.shape[-1]))

    def _fake_alloc(idx, tlen, srcs, ns, ver, cut, ist, fst, ch, est, al, mm, la, blk, init):
        seen.append(("alloc", idx.shape[0], mm, init))

    import vllm.v1.worker.gpu.spec_decode.tilelang_copy as tlc

    monkeypatch.setattr(tlc, "copy_match", _fake_match)
    monkeypatch.setattr(tlc, "copy_alloc", _fake_alloc)

    for nreq in (1, 2, 4, 16):
        idx = torch.arange(nreq, dtype=torch.int64, device=dev)
        z = torch.zeros(nreq, dtype=torch.int32, device=dev)
        cd._prepare(idx, None, z, z, None)

    assert seen == [
        ("match", 1, 8, 6),
        ("alloc", 1, 8, 12),
        ("match", 2, 8, 6),
        ("alloc", 2, 8, 12),
        ("match", 4, 16, 5),
        ("alloc", 4, 16, 8),
        ("match", 16, 16, 5),
        ("alloc", 16, 16, 8),
    ]
