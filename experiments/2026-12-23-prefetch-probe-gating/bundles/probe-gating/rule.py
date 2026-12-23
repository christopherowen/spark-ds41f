"""The speed rule, fixed before the first run (README.md). No GPU code here."""

import math

CONTROL, REPEAT, ONE_BLOCK = "timer", "timer-again", "timer-1-block"
MIN_GAIN = 0.01  # of the whole chain, over all cells
TICK_US = 0.5  # about the resolution of CUDA event times
LAYERS = 40  # TP4 target layers with this window, for the share of a step


def geomean(values):
    values = list(values)
    return math.exp(sum(math.log(v) for v in values) / len(values))


def judge(chain, wo_a, gated):
    """One verdict an arm in ``gated``.

    ``chain`` and ``wo_a`` map a cell to ``{arm: microseconds}``: the main stream from
    the window's start to the end of WO-B, and WO-A alone. An arm passes when it is

    1. faster than the timer over all cells by 1% and by twice the timer's own repeat;
    2. slower than the timer in no cell, in the chain or in WO-A, by more than 0.5 us and more
       than 1% or the worst repeat;
    3. faster than the timer issuing from one block, or the block count is the lever.
    """
    ratio = lambda table, cell, arm, to: table[cell][arm] / table[cell][to]
    noise = abs(geomean(ratio(chain, c, REPEAT, CONTROL) for c in chain) - 1)
    worst = {
        name: max(MIN_GAIN, *(abs(ratio(table, c, REPEAT, CONTROL) - 1) for c in table))
        for name, table in (("chain", chain), ("wo_a", wo_a))
    }
    one_block = geomean(ratio(chain, c, ONE_BLOCK, CONTROL) for c in chain)
    verdicts = {}
    for arm in gated:
        overall = geomean(ratio(chain, c, arm, CONTROL) for c in chain)
        slower = [
            f"{name} {cell}"
            for name, table in (("chain", chain), ("wo_a", wo_a))
            for cell in table
            if ratio(table, cell, arm, CONTROL) > 1 + worst[name]
            and table[cell][arm] - table[cell][CONTROL] > TICK_US
        ]
        saved = sum(chain[c][CONTROL] - chain[c][arm] for c in chain) / len(chain)
        verdicts[arm] = {
            "passed": overall <= 1 - max(MIN_GAIN, 2 * noise) and not slower and overall < one_block,
            "chain_vs_timer_pct": round(100 * (overall - 1), 2),
            "slower_cells": slower,
            "saved_us_a_layer": round(saved, 2),
            "saved_us_a_step": round(saved * LAYERS, 1),
        }
    return {
        "arms": verdicts,
        "timer_repeat_pct": round(100 * noise, 2),
        "timer_1_block_vs_timer_pct": round(100 * (one_block - 1), 2),
    }
