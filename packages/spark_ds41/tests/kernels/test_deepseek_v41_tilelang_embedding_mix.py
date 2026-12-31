# SPDX-License-Identifier: Apache-2.0
"""First text entry. Keep the four-stream oracle independent of the shortcut."""

import pytest
import torch

from vllm.platforms import current_platform

if not (
    current_platform.is_cuda() and current_platform.is_device_capability_family(120)
):
    pytest.skip("TileLang V4.1 kernels target SM120/SM121", allow_module_level=True)

pytest.importorskip("tilelang")

from spark_ds41.tilelang import embedding_mix as em  # noqa: E402


@pytest.mark.parametrize("reference", [False, True])
def test_first_mix(reference):
    gen = torch.Generator(device="cuda").manual_seed(414)

    def rand(*shape):
        return torch.randn(*shape, generator=gen, device="cuda")

    rows = rand(19, 5120).bfloat16()
    rows[-1].zero_()
    fn = rand(24, 4 * 5120) * 0.01
    scale = rand(3)
    base = rand(24)
    norm = rand(5120).bfloat16()
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        table = em.build_table(
            lambda ids: rows[ids],
            len(rows), fn, scale, base, chunk=19, reference_fp32=reference,
        )
        dtype = torch.float32 if reference else torch.float64
        x = rows.to(dtype)
        streams = x.repeat(1, 4)
        scores = streams @ fn.to(dtype).T
        scores *= torch.rsqrt(streams.square().mean(1, keepdim=True) + 1e-20)
        scores *= scale.to(dtype)[[0] * 4 + [1] * 4 + [2] * 16]
        scores += base
        pre = scores[:, :4].sigmoid() + 1e-6
        post = 2 * scores[:, 4:8].sigmoid()
        mix = scores[:, 8:].reshape(-1, 4, 4).softmax(-1) + 1e-6
        for i in range(20):
            if i:
                mix /= mix.sum(-1, keepdim=True) + 1e-6
            mix /= mix.sum(-2, keepdim=True) + 1e-6
        expected = torch.cat((pre, post, mix.flatten(1)), dim=1).float()
        assert torch.equal(table[:, :24], expected)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    ids = torch.tensor([18, 7, 0, 7, 6, 8, 12, 14, 17], device="cuda")
    full = em.entry(ids, rows[ids], table, norm)
    assert torch.equal(full[0], rows[ids, None].expand(-1, 4, -1))
    assert torch.equal(full[1], expected[ids, 4:8])
    assert torch.equal(full[2].flatten(1), expected[ids, 8:])
    assert torch.equal(full[4], expected[ids, :4])
    assert not full[3][0].count_nonzero()

    # Each row goes through both the one-warp and the four-warp layouts.
    for i, token in enumerate(ids.split(1)):
        small = em.entry(token.int(), rows[token], table, norm, write_bf16=False)
        for k in (0, 1, 2, 4):
            assert torch.equal(small[k][0], full[k][i])
        for attr in ("values", "scales"):
            a = getattr(small[5], attr)[0].view(torch.uint8)
            b = getattr(full[5], attr)[i].view(torch.uint8)
            assert torch.equal(a, b)
