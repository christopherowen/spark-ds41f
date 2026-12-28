"""Split prefill's sparse attention at the rows a node takes of a prompt chunk: two to eight Sparks (queries rotated in the kernel) and one.

Random caches and selections with every list full, as after the first few hundred tokens of a prompt. Run with tests.sh under mma_pairs.py."""
import importlib.util

import pytest
import torch

spec = importlib.util.spec_from_file_location("attention_tests", "/w/packages/spark_ds41/tests/kernels/attention/test_deepseek_v41_tilelang.py")
tests = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tests)


@pytest.mark.parametrize("idx_width", [512, 0])
@pytest.mark.parametrize("rotate", [True, False])
@pytest.mark.parametrize("rows", [1536, 2048, 4192])
def test_split_prefill_attention(rows, rotate, idx_width):
    case = tests._mla_case(idx_width, 64, rows)
    plan = tests.SparseMlaV41Plan(64, 128, idx_width, 128, swa_page_size=128, max_rows=rows, decode_max_rows=0, split_max_rows=0, emit_mxfp8=True, apply_q_rope=rotate)
    case["swa_len"].fill_(128)
    gen = torch.Generator("cuda").manual_seed(3)
    slots = torch.rand((rows, 4096), generator=gen, device="cuda").argsort(1).to(torch.int32)
    swa, idx = slots[:, :128].remainder(24 * 128).contiguous(), slots[:, :512].contiguous()
    out = torch.empty((rows, 64, 512), dtype=torch.float8_e4m3fn, device="cuda"), torch.empty((rows, 64, 16), dtype=torch.uint8, device="cuda")
    case["q"] = case["q"].contiguous()
    indexed = {}
    if idx_width:
        indexed = dict(idx_cache=tests._paged(case["idx"], 128), idx_indices=idx, idx_lengths=case["idx_len"].fill_(512), idx_page_table=case["table"])
    plan.run(case["q"], tests._paged(case["swa"], 128), swa, case["swa_len"], case["sinks"], case["positions"], case["rope"], out, kernel="extend", **indexed)
    assert torch.isfinite(out[0].float()).all()


LAYERS = [(128, 512, 128), (128, 512, 256), (192, 0, 256), (128, 0, 256)]  # window, indexed rows, page of the indexed cache


@pytest.mark.parametrize("window,idx_width,page", LAYERS)
@pytest.mark.parametrize("heads", [16, 64])
def test_attention_layers(heads, window, idx_width, page, monkeypatch):
    """Four Sparks' 16 heads and one Spark's 64, every kernel of a layer at the rows it serves: steps up to 16 rows, more rows with `extend`."""
    for rows in (1, 6, 12, 16, 32, 64, 128):
        with monkeypatch.context() as patch:
            patch.setattr(tests, "SparseMlaV41Plan", lambda *args, **kw: None)  # the case's own plan has another output type
            case = tests._mla_case(idx_width, heads, rows, swa_width=window, idx_page=page)
        steps = rows if rows <= 16 else 0
        plan = tests.SparseMlaV41Plan(heads, window, idx_width, page, swa_page_size=128, max_rows=rows, decode_max_rows=steps, split_max_rows=steps, emit_mxfp8=True)
        pool, indexed = tests._paged(case["swa"], 128), {}
        if idx_width:
            indexed = dict(idx_cache=tests._paged(case["idx"], page), idx_indices=case["idx_logical"], idx_lengths=case["idx_len"], idx_page_table=case["table"])
        outs = []
        for kernel in plan.kernels:
            out = torch.empty((rows, heads, 512), dtype=torch.float8_e4m3fn, device="cuda"), torch.empty((rows, heads, 16), dtype=torch.uint8, device="cuda")
            plan.run(case["q"], pool, case["swa_idx"], case["swa_len"], case["sinks"], case["positions"], case["rope"], out, kernel=kernel, **indexed)
            outs.append(out)
        for out in outs[1:]:
            assert torch.equal(out[0].view(torch.uint8), outs[0][0].view(torch.uint8)) and torch.equal(out[1], outs[0][1])
