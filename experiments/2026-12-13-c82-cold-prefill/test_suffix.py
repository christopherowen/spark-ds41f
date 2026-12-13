"""Exercise suffix Q, MLA, position lookups and row ownership on CPU."""
import ast
import contextlib
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

MODEL = Path(__file__).resolve().parents[2] / "packages/spark_ds41/spark_ds41/model"


def function(file, name, env):
    tree = ast.parse((MODEL / file).read_text())
    fn, = [v for v in ast.walk(tree) if isinstance(v, ast.FunctionDef) and v.name == name]
    fn.decorator_list = []
    exec(compile(ast.Module(body=[fn], type_ignores=[]), file, "exec"), env)
    return env[name]


@pytest.mark.parametrize("rows,skip", [(2000,80), (640,128), (513,1), (1024,0),
                                        (512,128), (385,129), (256,128)])
@pytest.mark.parametrize("deferred", [True, False])
@pytest.mark.parametrize("indexed,offset", [(False,0), (True,0), (True,384)])
def test_query_views(rows, skip, deferred, indexed, offset):
    # Keep the front and index metadata at the original width. Give each
    # row a different integer, including the already offset index source.
    positions = torch.arange(rows) + 531
    live = positions[skip:]
    original = NS(is_decode=False)
    owner = NS(topk_indices_buffer=torch.arange(rows+offset) - offset + 531)
    main = NS(index_row_offset=offset)
    cache = NS(attn_metadata={"swa": original, "owner": main})
    events = []
    scratch = NS(get_simultaneous=lambda *specs: tuple(torch.empty(rows, dtype=torch.int64)
                                                        for _ in specs))
    def metadata(bufs, swa, source, full):
        assert full == rows and source is (main if indexed else None)
        assert swa is original
        for i,b in enumerate(bufs):
            b.copy_(positions+i)
        events.append("metadata")
    def attend(mode, q, output, **kw):
        assert mode == "extend"
        assert torch.equal(kw["positions"], live)
        assert torch.equal(q[:,0,0], live)
        assert torch.equal(kw["swa_indices"], live)
        assert torch.equal(kw["swa_lengths"], live+1)
        if indexed:
            assert torch.equal(kw["indexed_lengths"], live+2)
            assert torch.equal(kw["indexed_page_table"], live+3)
            assert torch.equal(kw["indexed_indices"], live)
        else:
            assert "indexed_indices" not in kw
        output.copy_(q)
        events.append("attend")
    def projection(qr):
        assert torch.equal(qr, live)
        events.append("project")
        return qr[:,None].expand(-1,512)
    def rope(q, pos, role):
        assert role == "q" and torch.equal(pos, live)
        events.append("rotate")
        return q
    def trim(c, lo, hi):
        assert c.rows is positions and lo == skip and hi == rows
        return NS(rows=c.rows[lo:hi])
    def scratch_specs(mode, n):
        assert mode == "extend" and n == len(live)
        return ()
    kernels = NS(mxfp8_inputs=lambda x: contextlib.nullcontext(), slice_mxfp8=trim)
    env = dict(torch=torch, get_forward_context=lambda:cache,
               current_workspace_manager=lambda:scratch,
               retain_cuda_graph_capture_resource=lambda _:None,
               _source=lambda *a:"source", kernels=kernels)
    fn = function("attention.py", "forward_mqa", env)
    obj = NS(n_local_heads=1, indexer=None, is_ced_decoder=True,
             swa_cache_layer=NS(prefix="swa"), _query_metadata=lambda m:m,
             _check_attention_rows=lambda mode,n: events.append(("capacity",mode,n)),
             _decode_is_padding=lambda *a:None, compress_ratio=int(indexed),
             _owner=lambda:NS(prefix="owner"), _context={"source":owner}, prefix="p",
             index_source_layer_id=20, _decode_capacity=128,
             _attention_workspace_specs={"extend":(1,2,3,4)},
             _attention_scratch_specs=scratch_specs,
             _write_decode_metadata=metadata, _attend=attend,
             _issue_wo_prefetch=lambda *a,**k:None, _rope=rope, wq_b=projection)
    q = None if deferred else live[:,None,None].expand(-1,1,512)
    t = fn(obj, q, None, positions, None if deferred else torch.empty_like(q),
           deferred_q=(positions,NS(rows=positions)) if deferred else None,
           query_skip=skip)
    assert torch.equal(t[:,0,0], live)
    assert events == ([("capacity","extend",rows)] +
                      (["project","rotate"] if deferred else []) + ["metadata","attend"])


def test_next_input_is_identical_for_all_final_chunk_sizes():
    width = function("ced.py", "replay_width", {})
    moves = function("ced.py", "suffix_moves", {})
    for n in range(513,2561):
        for layer in range(21,40):
            before = width(n, 40-layer, 128)
            after = width(before, 39-layer, 128)
            if after == before:
                continue
            assert after == width(n, 39-layer, 128)
            old, new = (before+3)//4, (after+3)//4
            covered = 0
            for src,dst,a,b,count in moves(before, after, 4):
                first = dst*new + b
                assert first == covered
                assert src*old+a == first + before-after
                assert first + count <= after
                covered += count
            assert covered == after


def test_last_group_and_replay_selection():
    threshold = function("ced.py", "last_group_rows", {})
    model = NS(start_layer=0, end_layer=40, ced_decoder_start=20)
    cfg = NS(num_hidden_layers=40, sliding_window=128,
             index_source_layer_ids=[0, 4, 8, 12, 16, 20, 24, 28, 32, 36])
    assert threshold(cfg, [model], 2560) == 512
    assert threshold(cfg, (), 2560) is None
    for replay in (128, 512, 2559, 2561):
        assert threshold(cfg, [model], replay) is None
    cfg.index_source_layer_ids[-1] = 37
    assert threshold(cfg, [model], 2560) == 384
    partial = NS(start_layer=20, end_layer=40, ced_decoder_start=20)
    assert threshold(cfg, [model, partial], 2560) is None
    cfg.sliding_window = 256
    assert threshold(cfg, [model], 5120) is None


def test_single_final_prefill_only():
    stage = function("model_state.py", "_stage_ced", dict(InputBatch=NS))
    calls = []
    m = NS()
    state = NS(ced_state=NS(stage=lambda *a, **k: calls.append(k["pack_single"])),
               _ced_last_group_rows=512, ced_models=(m,), _ced_recovery_prompt_end={})
    for n, rows, left, expected in ((1, 512, 0, False), (1, 513, 0, True),
                                    (1, 1999, 1, False), (1, 2001, 0, True),
                                    (1, 16192, 0, True), (2, 2000, 0, False)):
        batch = NS(num_reqs=n, num_scheduled_tokens=[rows]*n,
                   num_computed_prefill_tokens_np=[16192]*n, query_start_loc=None,
                   seq_lens=None, prefill_len_np=[16192 + rows + left]*n)
        for reason in ("normal", "full", "logprobs", "loop", "recovery", "unsupported"):
            state._ced_last_group_rows = None if reason == "unsupported" else 512
            state._ced_recovery_prompt_end = {"a": 20} if reason == "recovery" else {}
            state.requires_eager_execution = lambda b: reason == "loop"
            state._ced_rows = lambda b: ([reason == "logprobs"] * n, [0] * n, None, None)
            stage(state, batch, force_full=reason == "full")
            active = expected and reason == "normal"
            assert calls[-1] == m._ced_narrow == active
            assert m._ced_final_rows == (rows if active else 0)


def test_ring_ownership():
    accept = function("ced.py", "can_ring_tail", {})
    for actual in range(1, 16385):
        local = (actual + 3) // 4
        sp = NS(world_size=4, local_rows=local, num_tokens=actual)
        last = actual - 3 * local
        for selected in (0, 1, 7, 8, 511, 512, 1999, 2000, 2559, 2560,
                         last - 1, last, last + 1):
            # All ranks must have identical even shards and both ends of
            # the selected interval must belong to physical rank three.
            fits = (selected > 0 and selected % 8 == 0
                    and (actual - selected) // local == (actual - 1) // local == 3)
            assert accept(sp, actual, selected) == fits
    for world in (1, 2, 3, 6):
        assert not accept(NS(world_size=world, local_rows=4096, num_tokens=16384), 16384, 2560)
    padded = NS(world_size=4, local_rows=4096, num_tokens=16384)
    assert accept(padded, 16381, 2560)
    assert not accept(padded, 16385, 2560)
