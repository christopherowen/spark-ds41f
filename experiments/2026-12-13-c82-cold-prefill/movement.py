"""Count logical bytes on the measured TP4 decoder path. No accelerator needed."""
import ast
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
CARRY = 2 * 5120 * (4 + 1) + 4 * (4 * 4 + 2 * 4)
CANDIDATES = (2048 + 1) * 4


def planner():
    path = HERE.parents[1] / "packages/spark_ds41/spark_ds41/model/ced.py"
    tree = ast.parse(path.read_text())
    fn, = (x for x in tree.body if getattr(x, "name", "") == "suffix_moves")
    scope = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), scope)
    return scope["suffix_moves"]


def rows(n, fine, *, partitioned=False):
    """Exclude the encoder handoff, rank-local copies and final output."""
    total = 0
    moves = planner()
    for i in range(21, 40):
        if not fine and i not in (24, 28, 32, 36):
            continue
        width = min(n, (40 - i) * 128)
        if width == n:
            continue
        # Replicated layer-20 outputs can be sliced locally at layer 21.
        if i != 21 or partitioned:
            parts = list(moves(n, width, 4))
            if not fine or width < 219 or any(abs(a - b) > 1 for a, b, *_ in parts):
                total += ((n + 3) // 4) * 4 * 3
            else:
                total += sum(c for a, b, _, _, c in parts if a != b)
        n = width
    return total


def handoff():
    """For the observed single-owner case include both the relay and the index fix."""
    n = 2560
    grouped = 4 * 3 * n * CARRY + rows(n, False) * CARRY
    corrected = (
        n * CARRY
        + rows(n, True, partitioned=True) * CARRY
        + n * 3 * CANDIDATES
    )
    return grouped, corrected


def expert_rows(records):
    """Count active tile slots and model the six routes per live text row."""
    slots = routes = weights = 0
    for layer, n, tile, experts, blocks, *_ in records:
        # In trace1 the cutoff moves on every layer even though the input
        # is repartitioned only at index boundaries. Padding consumes MMA
        # slots but neither writes nor reads a row of the BF16 intermediate.
        active = n if layer < 20 else min(n, (40 - layer) * 128)
        assert 0 < 6 * active <= tile * blocks
        assert 0 < experts <= blocks
        slots += tile * blocks
        routes += 6 * active
        weights += experts * 3 * 5120 * 576 // 2
    # One BF16 store per routed down output and one read by combine.
    return slots, routes, weights, routes * 5120 * 2 * 2


if __name__ == "__main__":
    for n in (2000, 2560):
        before, after = rows(n, False), rows(n, True)
        print("regroup", n, before * CARRY, after * CARRY)
    print("full handoff and regroup", *handoff())
    print("rows phase slots routes padding_pct once_per_expert_B down_and_combine_B")
    for n, trace in json.loads((HERE / "layers.json").read_text()).items():
        assert [r[0] for r in trace] == list(range(40))
        assert trace[0][1] == int(n)
        for label, records in (("encoder", trace[:20]), ("decoder", trace[20:])):
            slots, routes, weights, intermediate = expert_rows(records)
            print(n, label, slots, routes, round((1 - routes / slots) * 100, 2),
                  weights, intermediate)
