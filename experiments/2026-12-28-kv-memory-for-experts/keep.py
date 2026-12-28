"""A simulation, not a measurement: how many earlier conversations each KV pool can continue.

The real KV cache manager, shared window blocks, saved ends and lent blocks run without a GPU, with
the engine's groups (17 with window blocks of 128 rows, 10 with 64, 6 with 32). Conversations of 300 to 6,000 tokens and an answer of 300 come one after the
other. Then every one gets its next turn, oldest first, after GAP others came in between; in the
second table a prompt of 100,000 tokens comes just before it. A turn continues "from memory", "from
the drive", or neither, and is then computed again from the start or from a whole block.

    keep.py [GAP ...]      in the image, with the package's tests as `tests` on the path
"""
import random, sys, time
from collections import defaultdict, deque

from spark_ds41.model.lent_blocks import install_lent_blocks
from tests.v1.core import test_shared_window as tsw
from tests.v1.core.test_ends_on_drive import WithDrive
from tests.v1.core.test_saved_ends import NS, words

tsw.CHUNK = CHUNK = 32768


class Quick(tsw.SerialEngine):
    """Without the rows' contents."""

    def __init__(self, *args, size=128, **kwargs):
        layers = 3 * 128 // size  # that share a pool block
        tsw.KINDS = ("dense", *["encoder"] * -(-20 // layers), *["decoder"] * -(-23 // layers), "ring")
        tsw.ENCODERS = [g for g, k in enumerate(tsw.KINDS) if k == "encoder"]
        super().__init__(*args, size=size, **kwargs)
        self.pages = defaultdict(dict)

    def execute(self):
        copies, rows, output = self.queue.popleft()
        self.done += 1
        for request, count, drafts, tables in rows:
            state = self.live[request.request_id]
            if state.computed is None:
                state.computed = self.starts[request.request_id]
            start = state.computed
            right = count if start < request.num_prompt_tokens else min(4, max(len(state.stream) - start, 1))
            state.computed += right
            request.num_in_flight_tokens -= count
            if request.is_finished():
                continue
            if drafts:
                request.num_computed_tokens -= count - right
            if state.computed >= request.num_prompt_tokens:
                self.append(request, state.computed)
        while self.deferred and self.deferred[0][0] <= self.done:
            self.pool.free_blocks(self.deferred.pop(0)[1])


class QuickDrive(WithDrive, Quick):
    def __init__(self, *args, kept=0, **kwargs):
        super().__init__(*args, **kwargs)
        self.drive.late, self.lent = 0, None
        if kept:
            blocks = self.pool.num_gpu_blocks
            self.lent = install_lent_blocks(
                NS(kv_cache_manager=self.manager, connector=NS(lend_blocks=lambda lent: None),
                   cache_config=NS(kv_cache_memory_bytes=blocks * 1000),
                   scheduler_config=NS(max_num_batched_tokens=CHUNK)), kept * 1000)
            plain = self.drive.take
            self.drive.take = lambda: (self.lent.step(), plain())[1]

    usable = property(lambda self: self.pool.num_gpu_blocks - 1, lambda self, value: None)


ARMS = {
    "today, 12,076 blocks": lambda: Quick(12_076, share=False, chunk=CHUNK),
    "shared, 5,040": lambda: Quick(5_040, chunk=CHUNK),
    "shared, 64 rows, 5,312": lambda: Quick(5_312, chunk=CHUNK, size=64),
    "shared, 32 rows, 5,792": lambda: Quick(5_792, chunk=CHUNK, size=32),
    "shared + drive, 5,040": lambda: QuickDrive(5_040, chunk=CHUNK),
    "shared + drive + lent, 1,500 of 5,040": lambda: QuickDrive(5_040, chunk=CHUNK, kept=1_500),
}


def run(make, gap, long):
    source, engine = random.Random(1), make()
    talks = deque()
    counts = dict(memory=0, drive=0, neither=0)
    for i in range(gap + 60):
        prompt, answer = words(source.randrange(300, 6000), 1000 + i), words(300, 5000 + i)
        engine.run(engine.request(prompt, answer))
        talks.append(prompt + answer)
        if len(talks) <= gap:
            continue
        if long:
            engine.run(engine.request(words(100_000, 9000 + i), words(8, 3)))
        before = getattr(engine, "drive", NS(loads=0)).loads
        talk = talks.popleft()
        [start] = engine.run(engine.request(talk + words(30, 20_000 + i), words(8, 4)))
        read = getattr(engine, "drive", NS(loads=0)).loads > before
        counts["neither" if start < len(talk) - 6 else "drive" if read else "memory"] += 1
    return counts, getattr(engine, "lent", None)


gaps = [int(a) for a in sys.argv[1:]] or [20, 60, 120, 250]
for long in (False, True):
    print(f"\nof 60 next turns{', each right after a prompt of 100,000 tokens' if long else ''}: memory / drive / neither")
    print(f"{'others in between':40s}" + "".join(f"{g:>16d}" for g in (gaps if not long else gaps[:2])))
    for name, make in ARMS.items():
        row, t0 = "", time.time()
        for gap in gaps if not long else gaps[:2]:
            c, _ = run(make, gap, long)
            row += f"{c['memory']:>8d}/{c['drive']:>2d}/{c['neither']:>2d}  "
        print(f"{name:40s}{row}   ({time.time() - t0:.0f} s)", flush=True)
