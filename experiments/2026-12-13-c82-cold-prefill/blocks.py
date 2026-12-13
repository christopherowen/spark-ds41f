"""Time the entire exact score, shortlist and gather, including forced tail blocks."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile

from tiles import torch
from mixed import time_calls
from spark_ds41.tilelang import indexer as reference


def finer(folder):
    src = Path(reference.__file__).read_text()
    # Restrict the edits to the score kernel. In particular leave the scale
    # address and head reduction code alone.
    start = src.index("def _build_score_blockmax_header(")
    end = src.index("_SCORE_BLOCKMAX_HEADER =", start)
    body = src[start:end]
    for old, new, n in (
        ("CHUNK_B = CHUNK_T * 2", "CHUNK_B = CHUNK_T * 4", 1),
        ("__reduce_max_sync(0xffffffffu, ok)",
         "__reduce_max_sync((tx & 16) ? 0xffff0000u : 0xffffu, ok)", 2),
        ("if ((tx & 31) == 0", "if ((tx & 15) == 0", 2),
        ("st * 2 + ((tx >> 5) & 1)", "st * 4 + ((tx >> 4) & 3)", 2),
        ("blk_id = t_chunk0 * 2", "blk_id = t_chunk0 * 4", 1),
        ("(ext_r + 31) >> 5", "(ext_r + 15) >> 4", 1),
        ("(ext_r - 1) >> 5", "(ext_r - 1) >> 4", 1),
        ("(width >> 5)", "(width >> 4)", 1),
    ):
        assert body.count(old) == n, (old, body.count(old), n)
        body = body.replace(old, new)
    src = (src[:start] + body + src[end:]).replace("_BLOCKMAX_BLOCK = 32", "_BLOCKMAX_BLOCK = 16")
    src = src.replace("chunk_b = (1 << _BLOCKMAX_CHUNK_SHIFT) * 2",
                      "chunk_b = (1 << _BLOCKMAX_CHUNK_SHIFT) * 4")
    path = folder / "fine.py"
    path.write_text(src)
    spec = importlib.util.spec_from_file_location(reference.__package__ + ".fine", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    assert mod._BLOCKMAX_BLOCK == 16
    return mod


def inputs(rows, width, page, live):
    def byte(shape, low=0, high=256):
        return torch.randint(low, high, shape, dtype=torch.uint8, device="cuda")
    q = byte((rows, 32, 64))
    scales = byte((rows, 32, 4), 124, 131)
    weights = (torch.randn(rows, 32, device="cuda") / 64).bfloat16()
    # Exact ties in the final selection, including across superblocks.
    weights[1].zero_()
    pages = width // page
    pool = byte((pages, reference.page_bytes(page)))
    pool[:, page * 64:] = byte((pages, page * 4), 124, 131)
    table = torch.randperm(pages, device="cuda", dtype=torch.int32).repeat(rows, 1)
    lengths = live - torch.arange(rows, device="cuda", dtype=torch.int32)
    lengths[-9:] = torch.tensor([0, 1, 15, 16, 17, 127, 511, 512, 513], device="cuda")
    active = torch.tensor([live], dtype=torch.int32, device="cuda")
    return q, scales, weights, pool, table, lengths, active


def trial(modules, rows, width, page, publish, lives):
    plans = {k: m.IndexerV41Plan(width, page, candidate_blocks=publish) for k, m in modules.items()}
    assert all(p._blockmax for p in plans.values()) and rows >= reference._BLOCKMAX_MIN_ROWS

    def ints(*dims):
        return torch.full(dims, -77, dtype=torch.int32, device="cuda")

    extras = {k: dict(out=ints(rows, 512)) for k in plans}
    if publish:
        for kw in extras.values():
            kw.update(candidate_out=ints(rows, reference.CANDIDATE_BLOCKS),
                      candidate_out_lengths=ints(rows))
    scratch = {k: reference._take(None, p.scratch_specs(rows)) for k, p in plans.items()}
    size = {k: sum(t.numel() * t.element_size() for t in s) for k, s in scratch.items()}
    for live in lives:
        args = inputs(rows, width, page, live)
        scores = {}

        def launch(k):
            _, scores[k] = plans[k].run(*args, **extras[k], scratch=scratch[k])

        def verify(k):
            if k == "base":
                return
            for key, tensor in extras[k].items():
                assert torch.equal(tensor, extras["base"][key]), (key, width, publish, live,
                    int((tensor != extras["base"][key]).sum()))
            for i in range(0, rows, 8):
                visible = torch.arange(live, device="cuda")[None, :] < args[5][i:i+8, None]
                x, y = [scores[a][i:i+8, :live].view(torch.int16) for a in ("base", k)]
                assert not torch.any(visible & (x != y)), (i, width, publish, live)

        us, med = time_calls(launch, list(plans), verify, False)
        print("record", json.dumps(dict(rows=rows, width=width, page=page, publish=publish,
              live=live, exact=True, peak=torch.cuda.max_memory_allocated(), scratch=size, us=us, med=med)))
        print("median", width, page, publish, live, med)


def run(native=False):
    torch.manual_seed(1017)
    with tempfile.TemporaryDirectory() as folder:
        modules = {"base": reference, "fine": finer(Path(folder))}
        shapes = [(128, 32768), (128, 65536), (128, 131072), (128, 262144),
                  (256, 262144), (128, 524288), (128, 1048576)]
        if native:
            # Cache pages contain 256 input tokens. Layers 2..19 store
            # one record per two inputs, layers 20..39 one per input.
            shapes = [(128, 524288), (256, 1048576)]
        for page, width in shapes:
            lives = [width]
            if width == 262144:
                lives = [512, 2047, 8192, 16384, 32765, 65531, 131071, width]
            if native:
                lives = [512, 2047, 8192, 16384, 16385, 32765, 65531, 131071, 262144, 524287, width]
            for publish in (False, True):
                trial(modules, 256, width, page, publish, lives)
    print("SUCCESS")


if __name__ == "__main__":
    run(sys.argv[1:] == ["native"])
