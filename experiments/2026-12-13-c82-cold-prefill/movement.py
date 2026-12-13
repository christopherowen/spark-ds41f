"""Count logical bytes sent between ranks when TP4 regroups the 1017 decoder."""
from pathlib import Path
import ast


def planner():
    path = Path(__file__).resolve().parents[2] / "packages/spark_ds41/spark_ds41/model/ced.py"
    tree = ast.parse(path.read_text())
    fn, = (x for x in tree.body if getattr(x, "name", "") == "suffix_moves")
    scope = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), scope)
    return scope["suffix_moves"]


def rows(n, fine):
    # Exclude the encoder handoff, rank-local copies, and the final output.
    # Layer 20 starts replicated. With a dense identity handoff the first
    # cut at these two widths sees the same initial input row count.
    total = 0
    moves = planner()
    for i in range(21, 40):
        if not fine and i not in (24,28,32,36):
            continue
        width = min(n, (40-i)*128)
        if width == n:
            continue
        if i != 21:
            parts = list(moves(n, width, 4))
            if not fine or width < 219 or any(abs(a-b)>1 for a,b,*_ in parts):
                total += ((n+3)//4)*4*3
            else:
                total += sum(c for a,b,_,_,c in parts if a!=b)
        n = width
    return total


if __name__ == "__main__":
    for n in (2000,2560):
        before, after = rows(n, False), rows(n, True)
        b = 2*5120*(4+1) + 4*(4*4+2*4)
        print(n, before, after, before*b, after*b, round(100*(1-after/before),2))
