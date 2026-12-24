# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

from vllm.tokenizers import deepseek_v41 as dsv41_tok


def test_subchunk_cache_reuses_prefix_subchunks_bit_exact():
    calls = []

    def encode_batch(texts):
        calls.append(list(texts))
        return [[ord(c) for c in t[:4]] + [len(t)] for t in texts]

    cache = dsv41_tok._BoundedPieceCache()
    prefix = "".join(
        f"line_{i:04d} alpha beta gamma delta epsilon zeta\n" for i in range(1600)
    )
    p1 = prefix + "tail_one\n"
    p2 = prefix + "tail_two_longer\n"

    dsv41_tok._resolve_cached_pieces([p1], cache, encode_batch)
    assert len(calls[0]) >= 4

    r2 = dsv41_tok._resolve_cached_pieces([p2], cache, encode_batch)
    assert len(calls) == 2
    assert len(calls[1]) == 1

    fresh_cache = dsv41_tok._BoundedPieceCache()
    r2_fresh = dsv41_tok._resolve_cached_pieces([p2], fresh_cache, encode_batch)
    assert r2[p2] == r2_fresh[p2]


def test_subchunk_cache_reuses_single_line_and_minified_json_prefixes():
    for label, prefix, t1, t2 in (
        (
            "single_line",
            " ".join(f"word_{i:04d} alpha beta gamma delta" for i in range(2400)),
            " tail_one",
            " tail_two_longer",
        ),
        (
            "minified_json",
            "["
            + ",".join(
                f'{{"id":{i},"name":"alpha","tag":"bravo"}}' for i in range(2400)
            ),
            ',{"id":9999,"name":"one"}]',
            ',{"id":9999,"name":"two_longer"}]',
        ),
    ):
        calls = []

        def encode_batch(texts, _calls=calls):
            _calls.append(list(texts))
            return [[ord(c) for c in t[:4]] + [len(t)] for t in texts]

        cache = dsv41_tok._BoundedPieceCache()
        p1 = prefix + t1
        p2 = prefix + t2

        dsv41_tok._resolve_cached_pieces([p1], cache, encode_batch)
        assert len(calls[0]) >= 4, label

        r2 = dsv41_tok._resolve_cached_pieces([p2], cache, encode_batch)
        assert len(calls) == 2, label
        assert len(calls[1]) == 1, label

        fresh_cache = dsv41_tok._BoundedPieceCache()
        r2_fresh = dsv41_tok._resolve_cached_pieces([p2], fresh_cache, encode_batch)
        assert r2[p2] == r2_fresh[p2], label


def test_subchunk_fallback_respects_added_vocab_delimiter_guards():
    single = " ".join(f"token_{i:04d} alpha beta gamma" for i in range(2400))
    minified = "[" + ",".join(
        f'{{"id":{i},"name":"alpha"}}' for i in range(3200)
    ) + "]"
    assert len(
        dsv41_tok._split_parallel_newline_chunks(
            single, allow_space=False, allow_quote=False
        )
    ) == 1
    assert len(
        dsv41_tok._split_parallel_newline_chunks(
            minified, allow_space=True, allow_quote=False
        )
    ) == 1
    parts_single = dsv41_tok._split_parallel_newline_chunks(single)
    parts_minified = dsv41_tok._split_parallel_newline_chunks(minified)
    assert len(parts_single) >= 4 and "".join(parts_single) == single
    assert len(parts_minified) >= 4 and "".join(parts_minified) == minified


def test_deepseek_v4_renderer_initializes_lazy_thread_pool(monkeypatch):
    from vllm.renderers import deepseek_v4 as dsv4_rend

    pooled = []
    monkeypatch.setattr(
        dsv4_rend,
        "maybe_make_thread_pool",
        lambda tok, copies: pooled.append((tok, copies)) or tok,
    )
    monkeypatch.setattr(
        dsv4_rend.BaseRenderer,
        "__init__",
        lambda self, cfg, tok: (
            setattr(self, "tokenizer", tok),
            setattr(self, "_executor", None),
        )
        and None,
    )
    tok = object()
    cfg1 = SimpleNamespace(model_config=SimpleNamespace(renderer_num_workers=1))
    dsv4_rend.DeepseekV4Renderer(cfg1, tok)
    assert pooled == []

    cfg8 = SimpleNamespace(model_config=SimpleNamespace(renderer_num_workers=8))
    dsv4_rend.DeepseekV4Renderer(cfg8, tok)
    assert pooled == [(tok, 0)]
