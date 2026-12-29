"""repeat.py TIMES [load]: test_refusals_inside_a_draft again and again in one process; every difference is printed in full."""
import importlib.util, subprocess, sys, time
import pytest, torch
path = "/opt/spark-ds41f/candidate/spark_ds41/tests/v1/worker/test_gpu_shard_grammar.py"
spec = importlib.util.spec_from_file_location("shard_grammar", path)
t = importlib.util.module_from_spec(spec); sys.modules["shard_grammar"] = t; spec.loader.exec_module(t)
LOAD = """
import torch
a = torch.randn(6144, 6144, device="cuda"); b = torch.zeros(1 << 28, dtype=torch.uint8, device="cuda")
while True:
    for _ in range(20): a @ a; b.clone()
    torch.cuda.synchronize()
"""
load = [subprocess.Popen([sys.executable, "-c", LOAD]) for _ in range(2)] if "load" in sys.argv else []
if load: time.sleep(8)
where, bad, runs = None, 0, 0

def same(outputs, reference):
    expected, batch = reference
    want, lines = expected.num_sampled.tolist(), []
    def rows(o): return o.sampled_token_ids.view(4, -1).tolist()
    for rank, (o, b) in enumerate(outputs):
        got = o.num_sampled.tolist()
        diff = [k for k in range(4) if got[k] != want[k] or rows(o)[k][:want[k]] != rows(expected)[k][:want[k]]]
        if diff or b.input_ids.tolist() != batch.input_ids.tolist() or not torch.equal(o.sink_alternates.tokens, expected.sink_alternates.tokens):
            lines.append(f"   rank {rank}: requests {diff}; counts {got} for {want}; rejected {o.num_rejected.tolist()} for {expected.num_rejected.tolist()}")
            lines.append(f"      shards    {rows(o)}")
            lines.append(f"      whole     {rows(expected)}")
            lines.append(f"      alternates the same: {torch.equal(o.sink_alternates.tokens, expected.sink_alternates.tokens)}; ids {b.input_ids.tolist()} for {batch.input_ids.tolist()}")
    if lines: print(f"DIFFERENT {where}", *lines, sep="\n", flush=True)
    return real(outputs, reference)

real, t._same = t._same, same
wait = torch.cuda.synchronize
if "sync-setup" in sys.argv:       # after the runner and its sampler are set up
    make = t._runner
    t._runner = lambda *a: (make(*a), wait())[0]
if "sync-step" in sys.argv:        # after every step, before its runner and buffers are dropped
    step = t.SparkModelRunnerMixin._spark_try_sample
    def stepped(self, *a):
        try: return step(self, *a)
        finally: wait()
    t.SparkModelRunnerMixin._spark_try_sample = stepped
if "sync-kernels" in sys.argv:     # after every TileLang kernel
    import tilelang.jit.kernel as jk
    call = jk.JITKernel.__call__
    def called(self, *a, **k):
        out = call(self, *a, **k); wait(); return out
    jk.JITKernel.__call__ = called
if "keep" in sys.argv:             # no step's objects are ever dropped
    kept, made = [], t._runner
    def keeping(*a):
        r = made(*a); kept.append(r); return r
    t._runner = keeping
names = {"greedy": t.GREEDY, "seeded": t.SAMPLED, "top_p": t.CONTROL}
try:
    for turn in range(int(sys.argv[1])):
        for masked in [(1,), (0, 2), (0, 1, 2, 3)]:
            for name, params in names.items():
                for ranks in (2, 4):
                    where = f"turn {turn} {masked}-{name}-{ranks} at {time.strftime('%T', time.gmtime())}"
                    runs += 1; began = time.time()
                    with pytest.MonkeyPatch.context() as m:
                        try: t.test_refusals_inside_a_draft(m, ranks, params, masked)
                        except AssertionError as e:
                            bad += 1; f = e.__traceback__
                            while f.tb_next: f = f.tb_next
                            print(f"FAILED {where}, line {f.tb_lineno} of {f.tb_frame.f_code.co_name}, {time.time() - began:.1f} s", flush=True)
                        else:
                            if turn == 0: print(f"ok {where}, {time.time() - began:.1f} s", flush=True)
finally:
    for p in load: p.kill()
print(f"{bad} of {runs} failed", flush=True)
