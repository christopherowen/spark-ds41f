"""passes.py   How long a prompt of 98,304 tokens takes beside running answers on one Spark, by the size of its chunks and the layers between two pauses. Calculated: the missing
experts are those of the replay (runs/replay-*.txt), the rates are measured ones of this week (one engine, 2026-12-29-read-ahead-in-attention and 2026-12-28-prompt-gaps)."""
READ = 1.39  # ms an expert, the drive
ATTENTION, KERNELS = 5.7e-3, 4.65e-3  # ms a row and layer, chunks of 32,768 rows
LAYER = 15  # ms a layer besides
STEP = lambda rows, missing: 47.4 + 7.6 * rows + 1.12 * missing  # ms a decode step (2026-12-28)
#        rows   every  answers: missing a chunk, in layers 20-39, in a step beside the prompt
REPLAY = [(8192, 3, {1: (4111, 1915, 50), 4: (4407, 1184, 126)}), (16384, 3, {1: (4372, 1771, 45), 4: (4627, 1726, 121)}), (16384, 2, {1: (4386, 1735, 46), 4: (4607, 1731, 113)}),
          (32768, 3, {1: (4589, 1806, 43), 4: (4675, 1348, 112)}), (32768, 2, {1: (4573, 1809, 42), 4: (4650, 1310, 110)}), (32768, 1, {1: (4551, 1788, 42), 4: (4622, 1270, 104)})]
print("each pause costs the decode step alone / 0.3 s more, as the fourth of four prompts of 10,000 tokens says (36.2 s in 2026-12-28-prompt-gaps)")
for answers, rows_a_step in ((1, 2.2), (4, 8)):
    for rows, every, got in REPLAY:
        missing, late, step = got[answers]; chunks = 98304 // rows; pauses = {3: 7, 2: 10, 1: 20}[every]
        layer = max(missing / 20 * READ, rows * (ATTENTION + KERNELS)) + LAYER; decode = STEP(rows_a_step, step); last = late * READ + 20 * LAYER
        out = []
        for more in (0, 300):
            total = chunks * (20 * layer + pauses * (decode + more)) + last
            out.append(f"first token {total / 1e3:5.1f} s, steps of the answers a second {chunks * pauses / total * 1e3:4.2f}, usual gap {(every * layer + decode + more) / 1e3:4.2f} s")
        print(f"{answers} answer{'s' if answers > 1 else ' '} {rows:6d} rows, pause every {every}: " + " | ".join(out) + f" | layers 20-39 in one piece {last / 1e3:3.1f} s")
