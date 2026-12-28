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
