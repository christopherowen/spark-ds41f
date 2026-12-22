#!/usr/bin/env python3
"""The prefill index scorer with eight query rows a block instead of six.

``indexer_score_blockmax_v41`` already takes the group size as an argument, so both arms
are the serving kernel. Shapes are TP4 prefill's: 256 query rows a launch and 18
launches back to back (one rank's rows of an 18,432-token chunk), rows of one request
sharing one page table with extents that grow along the chunk, on a 1M-token cache of
128-position pages.

Timed at several contexts: the 18 scorer launches alone, and 18 whole selections (score,
superblock top-k, gather). Scores, block maxima and selected positions must be the same
bytes. One JSON line a case; exit 0 when every byte matched. The speed bar is read from
the lines by hand (README.md).
"""

import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

from spark_ds41.tilelang import prepare
from spark_ds41.tilelang.indexer import (
    INDEX_HEADS,
    INDEX_TOPK,
    IndexerV41Plan,
    _blockmax_score_call,
    _make,
    page_bytes,
)
from vllm.config import VllmConfig, set_current_vllm_config

PAGE, WIDTH = 128, 524288  # positions: two tokens each
ROWS, LAUNCHES = 256, 18
CONTEXTS = (16384, 65536, 131072, 262144)  # tokens
GROUPS = (6, 8)
LAYERS, PAD = 3, 256  # a layer's pages stride over the other layers' and padding
REPEATS = 15
DEVICE = "cuda"


def inputs(context, gen):
    positions = context // 2
    pages = positions // PAGE
    pool = torch.randint(
        0, 256, (pages + 3, LAYERS, page_bytes(PAGE) + PAD), generator=gen, device=DEVICE, dtype=torch.uint8
    )[:, 1]
    # Block exponents near one; random bytes there would overflow the scores.
    pool[:, PAGE * 64 : PAGE * 68] = torch.randint(
        124, 131, (pages + 3, PAGE * 4), generator=gen, device=DEVICE, dtype=torch.uint8
    )
    table = torch.zeros((ROWS, WIDTH // PAGE), dtype=torch.int32, device=DEVICE)
    table[:, :pages] = torch.randperm(pages + 3, generator=gen, device=DEVICE)[:pages].to(torch.int32)
    chunks = []
    for launch in range(LAUNCHES):
        rows = torch.arange(launch * ROWS, (launch + 1) * ROWS, device=DEVICE)
        extents = positions - (LAUNCHES * ROWS - 1 - rows) // 2
        chunks.append((
            torch.randint(0, 256, (ROWS, INDEX_HEADS, 64), generator=gen, device=DEVICE, dtype=torch.uint8),
            torch.randint(124, 131, (ROWS, INDEX_HEADS, 4), generator=gen, device=DEVICE, dtype=torch.uint8),
            (torch.randn((ROWS, INDEX_HEADS), generator=gen, device=DEVICE) / 64).bfloat16(),
            pool,
            table,
            extents.to(torch.int32),
            torch.tensor([positions], dtype=torch.int32, device=DEVICE),
        ))
    return chunks


def scorer_args(chunk):
    """The plan's own views of a call's tensors (IndexerV41Plan.run)."""
    q, scales, weights, pool, table, lengths, active = chunk
    nbytes = page_bytes(PAGE)
    return (
        q.view(torch.int8), scales.view(torch.uint32).reshape(ROWS, -1), weights,
        pool.view(torch.int8)[:, :nbytes], pool.view(torch.uint32)[:, : nbytes // 4],
        table, lengths, active,
    )


def timed(run):
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    begin.record()
    run()
    end.record()
    torch.cuda.synchronize()
    return begin.elapsed_time(end) * 1e3


def report_code(since):
    """Local-memory instructions (register spills) of each compiled scorer."""
    tool = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    if not Path(tool).exists():
        print(json.dumps({"case": "code", "note": "no cuobjdump in the image"}), flush=True)
        return
    for cubin in Path(os.environ["TILELANG_CACHE_DIR"]).rglob("kernel.cubin"):
        if cubin.stat().st_mtime < since:
            continue
        sass = subprocess.run([tool, "-sass", str(cubin)], capture_output=True, text=True).stdout
        if "indexer_score_blockmax" in sass:
            print(json.dumps({"case": "code", "cache_entry": cubin.parent.name[:12],
                              "spill_loads": sass.count("LDL"), "spill_stores": sass.count("STL"),
                              "lines": sass.count("\n")}), flush=True)


def main() -> int:
    torch.cuda.set_device(0)
    began = time.time()
    gen = torch.Generator(device=DEVICE).manual_seed(88)
    flush = torch.empty(64 << 20, dtype=torch.uint8, device=DEVICE)
    matched = True
    with set_current_vllm_config(VllmConfig()):
        calls = {group: _blockmax_score_call(WIDTH, PAGE, False, row_group=group) for group in GROUPS}
        prepare.declare(lambda: [*IndexerV41Plan.calls(WIDTH, PAGE), *calls.values()])
        plan = IndexerV41Plan(WIDTH, PAGE)
        assert plan._should_use_blockmax(ROWS), "serving scores these rows with BlockMax"
        scorers = {group: _make(call) for group, call in calls.items()}
        report_code(began)
        scores = torch.empty((ROWS, WIDTH), dtype=torch.bfloat16, device=DEVICE)
        block_max = torch.empty((ROWS, WIDTH // 32), dtype=torch.bfloat16, device=DEVICE)
        picked = torch.empty((ROWS, INDEX_TOPK), dtype=torch.int32, device=DEVICE)
        scratch = [torch.empty(shape, dtype=dtype, device=DEVICE) for shape, dtype in plan.scratch_specs(ROWS)]

        for context in CONTEXTS:
            chunks = inputs(context, gen)
            views = [scorer_args(chunk) for chunk in chunks]

            def score(group):
                for view in views:
                    scorers[group](*view, scores, block_max)

            def select(group):
                plan._bm_score = scorers[group]
                for chunk in chunks:
                    plan.run(*chunk, out=picked, scratch=scratch)

            differs = 0
            for view, chunk in zip(views, chunks):
                seen = []
                for group in GROUPS:
                    scores.zero_()
                    block_max.zero_()
                    scorers[group](*view, scores, block_max)
                    plan._bm_score = scorers[group]
                    plan.run(*chunk, out=picked, scratch=scratch)
                    seen.append([t.view(torch.int16).clone() for t in (scores, block_max, picked)])
                differs += any(not torch.equal(a, b) for a, b in zip(*seen))
            matched &= differs == 0

            result = {}
            for name, run in (("score", score), ("select", select)):
                samples = {group: [] for group in GROUPS}
                for repeat in range(REPEATS + 1):
                    for group in GROUPS[:: 1 if repeat % 2 else -1]:
                        flush.zero_()
                        elapsed = timed(lambda: run(group))
                        if repeat:
                            samples[group].append(elapsed / LAUNCHES)
                median = {group: statistics.median(s) for group, s in samples.items()}
                result[name] = {
                    "us_a_launch": {group: round(v, 1) for group, v in median.items()},
                    "us_min_max": {group: [round(min(s), 1), round(max(s), 1)] for group, s in samples.items()},
                    "eight_faster_pct": round(100 * (median[6] / median[8] - 1), 2),
                }
            print(json.dumps({"case": "indexer", "context_tokens": context,
                              "launches_with_different_bytes": differs, **result}), flush=True)
    return 0 if matched else 1


if __name__ == "__main__":
    sys.exit(main())
