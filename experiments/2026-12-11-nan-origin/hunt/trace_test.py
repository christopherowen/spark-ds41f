"""CPU layout check against the hook mounted by the trace arms."""
from types import SimpleNamespace
import torch
import spark_nanwatch as nw

tt = {"step": torch.tensor(7)}
nw.STATE["t"] = tt
nw._trace_alloc(tt, "cpu")
batch = SimpleNamespace(num_tokens=2, num_reqs=1, input_ids=torch.tensor([10, 11]),
                        positions=torch.tensor([55, 56]), is_padding=torch.tensor([False, True]),
                        query_start_loc=torch.tensor([0, 2]))
record = dict(step=7, tokens=2, reqs=["a"])
nw._trace_prepare(tt, batch, 7, record)


class Layer:
    layer_id = 20
    swa_cache_layer = SimpleNamespace(kv_cache=torch.zeros((2, 128*528), dtype=torch.uint8))
    kv_cache = torch.zeros((2, 128*288), dtype=torch.uint8)
    _main_page = 128

    def _owner(self):
        return self

    def _attend(self, *args, **kwargs):
        return 17


nw._trace_attention(SimpleNamespace(DeepseekV41TileLangAttention=Layer))
layer = Layer()
layer.kv_cache[1, 288+256] = 255
ix = dict(swa_indices=torch.zeros(2, 128, dtype=torch.int32),
          swa_lengths=torch.tensor([128, 0], dtype=torch.int32),
          indexed_lengths=torch.tensor([2, 0], dtype=torch.int32),
          indexed_indices=torch.arange(512, dtype=torch.int32).repeat(2, 1),
          indexed_page_table=torch.ones(2, 4, dtype=torch.int32))
for layer.layer_id in [20, 0]:
    assert layer._attend("decode", batch.positions, None, scratch=[], positions=batch.positions, **ix) == 17
nw._trace_dump(tt, [record])
assert record["gpu_qsl"] == [0, 2] and record["inputs"] == [[10, 55, 0], [11, 56, 1]]
assert set(record["reads"]) == {0, 20}
row = record["reads"][20][0]
assert [row[i] for i in [0, 1, 258, 260, 772, 1284]] == [55, 128, 2, 1, 129, 255]
print("trace round trip passed")


class Runner:
    def postprocess_sampled(self, *args):
        return True

    def propose(self, *args):
        return torch.arange(31).view(1, -1), None, None


nw.STATE["hstep"] = 7
nw.STATE["ring"].clear()
nw.STATE["ring"].extend([dict(record, trace_slot=7), dict(step=8)])
nw._trace_results(SimpleNamespace(GPUModelRunner=Runner))
nw._trace_proposals(SimpleNamespace(CopyDrafter=Runner))
runner = Runner()
runner.chosen = torch.tensor([[428, 31, 31]])
runner.int_state = torch.tensor([[1, 31]])
idx = torch.tensor([0])
assert runner.postprocess_sampled(idx, torch.tensor([[0, 1, 2]]), torch.tensor([2]), torch.tensor([1]))
runner.propose(idx)
nw.STATE["hstep"] = 8
logs = []
nw._write = logs.append
nw._trace_history(tt)
r = logs[0]["records"][0]
assert r["samples"] == [[2, 1, 0, 1]]
assert r["proposals"][0] == [428, 31, 31, 31, *range(31)]
print("history round trip passed")
