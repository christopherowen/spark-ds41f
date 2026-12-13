"""An independent dependency check for grouped CED at the 1017 boundaries."""
import pytest


def valid_lengths(length, trim=0):
    """Propagate the number of provably exact rows after one local window."""
    result = []
    width = min(length, 2560)
    guaranteed = width
    for layer in range(20, 40):
        if layer in (24, 28, 32, 36):
            width = min(width, (40-layer)*128-trim)
            guaranteed = min(width, guaranteed)
        result.append(guaranteed)
        if guaranteed < length:
            guaranteed -= 127
    return result, guaranteed


@pytest.mark.parametrize("p", [513, 768, 1024, 1025, 1536, 1999, 2048, 2049,
                               2540, 2541, 2559, 2560, 2561, 4096, 31798, 1048576])
def test_cover(p):
    rows, final = valid_lengths(p)
    assert final >= 1
    assert min(rows) >= 128
    for i, count in enumerate(rows):
        assert count >= min(p, 1 + (20-i)*127)


def test_one_missing_row():
    rows, final = valid_lengths(31798, 4)
    assert final == 0
    assert rows[-1] == 127


def test_window_identity():
    # The longest affected layer-39 input starts 19*127 rows back.
    # A missing marker at the edge would affect the last output and live KV.
    for index in (24, 28, 32, 36):
        n = (40-index)*128
        earliest = 1 + (40-index)*127
        assert n >= earliest
        assert n-128 < earliest


@pytest.mark.parametrize("p", [513, 1024, 1535, 1536, 1999, 2047, 2048, 2559, 2560, 2561, 32768])
def test_last_window_ffn(p):
    # Reconstruct the causal support of the last window independently.
    needed = min(128, p)
    for layer in reversed(range(21, 40)):
        available = min(p, (40 - layer) * 128)
        assert needed <= available
        needed = min(p, needed + 127)
    assert needed <= min(p, 2560)


def test_tp4_suffix_moves():
    # Execute just the pure planner from the tested code without importing CUDA.
    import ast
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    path = root / "packages/spark_ds41/spark_ds41/model/ced.py"
    tree = ast.parse(path.read_text())
    fn, = (x for x in tree.body if getattr(x, "name", "") == "suffix_moves")
    scope = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), scope)
    for before in range(129, 2561):
        for step in (128, 512):
            width = (before-1)//step*step
            if width <= 0:
                continue
            old = (before+3)//4
            new = (width+3)//4
            seen = 0
            for src, dst, a, b, count in scope["suffix_moves"](before, width, 4):
                assert a >= 0 and b >= 0 and count > 0
                assert a+count <= old and b+count <= new
                assert src*old+a == before-width+seen
                assert dst*new+b == seen
                seen += count
            assert seen == width


@pytest.mark.parametrize("p", [513, 641, 1999, 2002, 2048, 2050, 2559, 2560])
def test_per_layer_index_alignment(p):
    rows = p
    for layer in range(20,40):
        prev = rows
        rows = min(rows, (40-layer)*128)
        if layer in (20, 24, 28, 32, 36):
            source, offset = rows, 0
        else:
            offset += prev-rows
        assert p-source+offset == p-rows
        # The last token and all the stored KV required by the next step
        # are inside the part of the window with complete upstream context.
        assert rows >= min(p, 1 + (40-layer)*127)


@pytest.mark.parametrize("selected", [8, 504, 512, 640, 1024, 1536, 2000, 2048, 2552, 2560])
def test_ring_tail_exact(selected):
    # Simulate the real two-hop code in source-first order, with padded
    # and incomplete input lengths, without starting a distributed engine.
    import ast
    from collections import defaultdict, deque
    from pathlib import Path
    from types import SimpleNamespace
    import torch

    queues = defaultdict(deque)
    def send(x, peer):
        assert x.is_contiguous()
        assert abs(rank-peer) in (1, 3)
        queues[rank, peer].append(x.clone())
    def recv(y, peer):
        assert y.is_contiguous()
        x = queues[peer, rank].popleft()
        assert y.shape == x.shape and x.dtype == y.dtype
        y.copy_(x)
    comm = SimpleNamespace(group_start=lambda: None, group_end=lambda:None,
                           send=send, recv=recv)
    scope = {"_tp_pynccl_comm":lambda:comm}
    root = Path(__file__).resolve().parents[2]
    path = root / "packages/spark_ds41/spark_ds41/model/ced.py"
    tree = ast.parse(path.read_text())
    fn, = (x for x in tree.body if getattr(x,"name","") == "ring_tail")
    fn.body = [x for x in fn.body if not isinstance(x,ast.ImportFrom)]
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"),scope)
    t = SimpleNamespace(num_tokens=selected, local_rows=selected // 4)
    for count,pad in [(4 * selected,0), (13810,2), (15607,0), (16191,1)]:
        n = (count + pad + 3)//4
        x = torch.arange(4*n*9,dtype=torch.int32)
        fields = [x.view(torch.float32).reshape(4*n,3,3),
                  x.view(torch.bfloat16).reshape(4*n,18)]
        got = {}
        for rank in [3,0,2,1]:
            sp = SimpleNamespace(world_size=4,rank=rank,local_rows=n)
            got[rank] = scope["ring_tail"](sp,t,count,*[f[rank*n:(rank+1)*n] for f in fields])
        assert all(not q for q in queues.values())
        for j,f in enumerate(fields):
            actual = torch.cat([got[k][j] for k in range(4)])
            assert torch.equal(actual.view(torch.uint8), f[count-selected:count].view(torch.uint8))


@pytest.mark.parametrize("full", [513, 641, 1999, 2000, 2048, 2050, 2559, 2560])
def test_layer20_candidate_ownership(full):
    # Nonidentity list contents and varying valid counts expose both fields.
    source = [(i*47+13, i % 2049) for i in range(full)]
    local = (full+3)//4
    shards = [source[i*local:(i+1)*local] for i in range(4)]
    shared = sum(shards, [])
    for layer in (24,28,32,36):
        n = min(full, (40-layer)*128)
        rank_rows = (n+3)//4
        missing=0
        for rank in range(4):
            for j in range(rank*rank_rows,min((rank+1)*rank_rows,n)):
                old = full-n+j
                missing += old//local != rank
                assert shared[old] == source[-n+j]
        if (layer, full) == (24,2560):
            assert missing == 768


def test_routed_suffix_is_live_through_the_next_trim():
    """The following layer consumes the exact same input, including its slack."""
    import ast
    from pathlib import Path
    from textwrap import dedent
    from types import SimpleNamespace
    root = Path(__file__).resolve().parents[2] / "packages/spark_ds41/spark_ds41/model"
    src = ast.parse((root / "ced.py").read_text())
    width_fn, = [v for v in src.body if getattr(v,"name","") == "replay_width"]
    scope = {}
    exec(compile(ast.Module(body=[width_fn],type_ignores=[]), "<replay width>", "exec"),scope)
    text = (root / "model.py").read_text()
    start = text.index("                        next_layer = idx\n")
    body = text[start:text.index("                        ctx = get_forward_context()", start)]
    plan = compile(ast.parse(dedent(body)), "<routed suffix>", "exec")
    model = SimpleNamespace(config=SimpleNamespace(sliding_window=128),
                            end_layer=40, aux_hidden_state_layers=(27,35))
    for variants in [("line",), ("line","mask"), ("line","count_all"), ("mask",)]:
        for i in range(21,40):
            opt = dict(idx=i, self=model, _COLD=variants, **scope)
            for n in range(513,2561):
                old = min(n,(40-i)*128)
                downstream = min(old,max(128, (39-i)*128))
                opt["width"] = old
                exec(plan,opt)
                used = opt["keep"]
                if i+1 in model.aux_hidden_state_layers or "line" not in variants or "count_all" in variants:
                    assert used == old
                else:
                    assert used == downstream
                assert used >= downstream


def test_replay_width_for_shorter_or_longer_windows():
    import ast
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    tree = ast.parse((root / "packages/spark_ds41/spark_ds41/model/ced.py").read_text())
    fn, = [v for v in tree.body if getattr(v,"name","")=="replay_width"]
    scope = {}
    exec(compile(ast.Module(body=[fn],type_ignores=[]), "<replay width>", "exec"),scope)
    for window in (64,128,256):
        for available in (1,window-1,window,window+1, 21*window):
            for left in range(21):
                actual = scope["replay_width"](available,left,window)
                assert actual == min(available,max(window,left*window))
