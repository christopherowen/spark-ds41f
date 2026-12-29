#!/usr/bin/env python3
"""usage: windows.py MODEL_DIRECTORY   Which positions does a row attend to in the sliding window, in each kind of layer?

Run in packages/spark_ds41 with a GPU. The model's own rule comes from the checkpoint's inference/model.py (get_window_topk_idxs, run
as it is), ours from the window metadata that the sparse attention gets. One conversation: a prompt of 1,024 tokens, an answer of
40, a next turn of 15 that continues 0, 2, 16 and 46 positions before the answer's end. "differ" counts the rows whose positions
are not the model's. The compressed part of the attention has no such cut: a row sees every compressed position up to its own."""
import ast
import sys
from functools import lru_cache
from pathlib import Path

import torch

import tests.kernels.attention.test_deepseek_v41_ced_replay as t
from spark_ds41.tilelang import metadata

t.ced.PROMPT_REPLAY = t.ced.PromptReplay(t.REPLAY_TOKENS)
W, FIRST, ANSWER, NEW = t.ATTENTION_WINDOW, 1024, 40, 15
END, TOTAL = FIRST + ANSWER, FIRST + ANSWER + NEW

source = (Path(sys.argv[1]) / "inference/model.py").read_text()
rule = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "get_window_topk_idxs")
space = {"torch": torch, "lru_cache": lru_cache}
exec(compile(ast.Module([rule], []), "model.py", "exec"), space)
whole = space["get_window_topk_idxs"](W, 1, TOTAL, 0)[0].tolist()  # a prompt: a row a position
model = {p: sorted(i for i in row if i >= 0) for p, row in enumerate(whole)}
for p in (W - 1, FIRST, TOTAL - 1):  # a decode step: slots of a ring, slot s holds the last position that is s modulo the window
    slots = space["get_window_topk_idxs"](W, 1, 1, p)[0][0].tolist()
    assert sorted(p - (p - s) % W for s in slots if s >= 0) == model[p]


def encoder(start, rows):
    """Layers 0 to 19: every row of the step, no replay floor."""
    n, dev = rows, t.DEVICE
    table = (torch.arange(TOTAL // t.PAGE + 2, dtype=torch.int32, device=dev) + 1)[None]
    positions, zero = torch.arange(start, start + rows, device=dev), torch.zeros(n, dtype=torch.int32, device=dev)
    swa, lengths = torch.empty((n, W), dtype=torch.int32, device=dev), torch.empty(n, dtype=torch.int32, device=dev)
    metadata.chunk(positions, zero, table, swa, lengths, torch.empty_like(lengths), (positions + 1).int(),
                   torch.tensor([0, rows], dtype=torch.int32, device=dev), positions[:1], 0, n, page=t.PAGE, window=W, draft=False)
    return {p: sorted(s - t.PAGE for s in row[:k]) for p, row, k in zip(positions.tolist(), swa.tolist(), lengths.tolist())}


def show(name, got):
    rows = [p for p in got if p >= END]
    wrong = [p for p in rows if got[p] != model[p]]
    spans = [f"{p}: {got[p][0]}..{got[p][-1]}" + ("" if got[p] == list(range(got[p][0], got[p][-1] + 1)) else " with gaps") for p in (END, END + NEW // 2, TOTAL - 1)]
    print(f"{name:58} {len(wrong):3} of {len(rows)} differ | {', '.join(spans)}")
    again = [p for p in got if FIRST <= p < END]
    if again:
        print(f"{'  rows of the answer that it computes again':58} {sum(got[p] != model[p] for p in again):3} of {len(again)} differ")


show("the model's own code, every layer", model)
show("layers 0 to 19, next turn from the answer's end", encoder(END, NEW))
show("layers 0 to 19, the whole text as a prompt", encoder(0, TOTAL))
show("layers 20 to 39, the whole text as a prompt", t.attended(t.model_state_stager(0), 0, TOTAL, TOTAL))
for back in (0, 2, 16, 46):
    show(f"layers 20 to 39, next turn from {back} before the answer's end",
         t.attended(t.next_turn_stager(END - back, TOTAL, FIRST - t.REPLAY_TOKENS), END - back, TOTAL - END + back, TOTAL))
