"""Buffers whose rows past the first ``BODY_ROWS`` have memory only during long prompts."""

import pytest
import torch

from spark_ds41 import cluster_features, prompt_memory
from spark_ds41.prompt_memory import BODY_ROWS

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.fixture(autouse=True)
def on(monkeypatch):
    monkeypatch.setattr(prompt_memory, "enabled", lambda: True)
    monkeypatch.setattr(prompt_memory, "_buffers", [])
    monkeypatch.setattr(prompt_memory, "_trimmers", [])
    # Not those of an engine that an earlier test configured.
    monkeypatch.setattr(cluster_features, "get_chunk_sizes", cluster_features.ChunkSizes)


def free() -> int:
    torch.cuda.synchronize()
    return torch.cuda.mem_get_info()[0]


def test_rows_past_the_body_come_and_go():
    x = prompt_memory.chunk_buffer(32816, 5120, dtype=torch.bfloat16, device="cuda")
    address = x.data_ptr()
    assert x.shape == (32816, 5120) and not x.any()
    x.fill_(3)
    tail = prompt_memory.mapped_tail_bytes()
    assert tail > 270 << 20
    before = free()
    prompt_memory.unmap_tails()
    assert free() - before > tail * 0.9 and prompt_memory.mapped_tail_bytes() == 0
    assert (x[:BODY_ROWS] == 3).all()  # small steps keep their rows
    x[:BODY_ROWS].fill_(4)
    prompt_memory.map_tails()
    prompt_memory.map_tails()
    assert x.data_ptr() == address
    assert (x[:BODY_ROWS] == 4).all()
    # The first map granule after the body's last row may keep its old values.
    assert not x[BODY_ROWS + 256 :].any()


def test_rows_past_a_usual_chunk_have_memory_only_for_a_long_one(monkeypatch):
    sizes = cluster_features.ChunkSizes(32768, 61440, 32816, 61488)
    monkeypatch.setattr(cluster_features, "get_chunk_sizes", lambda: sizes)
    x = prompt_memory.chunk_buffer(61488, 5120, dtype=torch.bfloat16, device="cuda", fill=7)
    address, (buffer,) = x.data_ptr(), prompt_memory._buffers
    everything = buffer.array().end
    torch.cuda.synchronize()
    prompt_memory.unmap_tails(32816)
    usual = buffer.array().end
    assert 32816 * 10240 <= usual < everything - (250 << 20)
    x[:32816].fill_(3)
    prompt_memory.map_tails(61440)
    assert buffer.array().end == everything and x.data_ptr() == address
    assert (x[:32816] == 3).all() and (x[32816 + 256 :] == 7).all()
    prompt_memory.unmap_tails()
    assert (x[:BODY_ROWS] == 3).all() and prompt_memory.mapped_tail_bytes() == 0
    prompt_memory.map_tails(5000)  # any chunk of up to the usual size
    assert buffer.array().end == usual
    prompt_memory.map_tails(100)  # never less
    assert buffer.array().end == usual


def test_a_workspace_gives_a_chunk_what_it_asks_for(monkeypatch):
    """Its need may not go by the rows, so the share of a usual chunk is only where it starts."""
    from vllm.v1.worker import workspace

    sizes = cluster_features.ChunkSizes(32768, 61440, 32816, 61488)
    monkeypatch.setattr(cluster_features, "get_chunk_sizes", lambda: sizes)
    manager = workspace.WorkspaceManager(torch.device("cuda:0"))
    monkeypatch.setattr(workspace, "_manager", manager)
    (big,) = manager.get_simultaneous(((300 << 20,), torch.uint8))
    del big
    prompt_memory.back_workspaces()
    (buffer,) = prompt_memory._buffers
    prompt_memory.unmap_tails(32816)
    assert buffer.array().end < 170 << 20
    manager.lock()
    (a,) = manager.get_simultaneous(((280 << 20,), torch.uint8))
    a.fill_(5)
    assert (a == 5).all()
    prompt_memory.unmap_tails()
    assert prompt_memory.mapped_tail_bytes() == 0


def test_a_captured_graph_keeps_working_on_the_first_rows():
    x = prompt_memory.chunk_buffer(32816, 5120, dtype=torch.float32, device="cuda")
    y = torch.zeros(5120, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y.copy_(x[:256].sum(0))
    for value in (1.0, 2.0):
        prompt_memory.unmap_tails()
        x[:256].fill_(value)
        graph.replay()
        torch.cuda.synchronize()
        assert (y == 256 * value).all()
        prompt_memory.map_tails()
        graph.replay()
        torch.cuda.synchronize()
        assert (y == 256 * value).all()


def test_small_buffers_and_other_shapes_stay_ordinary(monkeypatch):
    assert not prompt_memory.chunk_buffer(32816, dtype=torch.int32, device="cuda").any()
    monkeypatch.setattr(prompt_memory, "enabled", lambda: False)
    x = prompt_memory.chunk_buffer(32816, 512, dtype=torch.int32, device="cuda", fill=7)
    assert (x == 7).all() and not prompt_memory._buffers


def test_a_dropped_buffer_frees_its_memory():
    before = free()
    x = prompt_memory.chunk_buffer(32816, 5120, dtype=torch.float32, device="cuda")
    assert before - free() > 600 << 20
    del x
    assert before - free() < 16 << 20
    prompt_memory.map_tails()
    assert not prompt_memory._buffers


def test_a_workspace_keeps_what_small_steps_and_graphs_ask_for(monkeypatch):
    from vllm.v1.worker import workspace

    manager = workspace.WorkspaceManager(torch.device("cuda:0"))
    monkeypatch.setattr(workspace, "_manager", manager)
    (big,) = manager.get_simultaneous(((300 << 20,), torch.uint8))
    del big
    prompt_memory.back_workspaces()
    prompt_memory.unmap_tails()  # the slots take their memory before the capture
    backed = manager._current_workspaces[0].data_ptr()
    prompt_memory.back_workspaces()
    assert manager._current_workspaces[0].data_ptr() == backed
    manager.lock()
    graph = torch.cuda.CUDAGraph()
    out = torch.zeros(1, device="cuda")
    with torch.cuda.graph(graph):
        (a,) = manager.get_simultaneous(((5 << 20,), torch.float32))
        a.fill_(1)
        out.copy_(a.sum())
    prompt_memory.map_tails()
    before = free()
    prompt_memory.unmap_tails()
    assert free() - before > 250 << 20
    graph.replay()
    torch.cuda.synchronize()
    assert out.item() == 5 << 20
    (b,) = manager.get_simultaneous(((40 << 20,), torch.uint8))  # a larger small step
    b.fill_(9)
    assert (b == 9).all()
    prompt_memory.map_tails()
    (c,) = manager.get_simultaneous(((300 << 20,), torch.uint8))
    c.fill_(2)
    assert (c == 2).all()
    with pytest.raises(AssertionError):
        manager.get_simultaneous(((400 << 20,), torch.uint8))


def test_the_runner_backs_the_workspaces_before_it_captures(monkeypatch):
    """vLLM's runner has its own capture_model, which hides the mixin's."""
    from spark_ds41.runner import mixin
    from spark_ds41.worker import mixin as worker

    calls = []
    monkeypatch.setattr(prompt_memory, "back_workspaces", lambda: calls.append("back"))
    monkeypatch.setattr(worker, "move_program_copies", lambda config: calls.append(config))

    class Runner(mixin.SparkModelRunnerMixin):
        vllm_config = "config"

        def needs_cudagraph_capture(self):
            return True

        def capture_model(self, *, profile_only=False):
            calls.append("capture")
            return 0

    Runner().capture_model(profile_only=True)
    assert calls == ["capture"]
    Runner().capture_model()
    assert calls == ["capture", "config", "back", "capture"]


def test_layers_of_a_slot_pool_share_the_ticket_scratch(monkeypatch):
    from types import SimpleNamespace

    from spark_ds41.tilelang import moe

    monkeypatch.setattr(moe, "_pool_ticket_buffers", None)

    def layer(slot_map):
        plan = SimpleNamespace(
            slot_map=slot_map, max_rows=32816, _l2_band_fp32=None, _l2_tickets=None, _l2_work_ctrs=None
        )
        return moe.MoeExpertsV41Plan._ensure_l2_ticket_buffers(
            plan, 600, 16, torch.device("cuda:0")
        )

    (band, tickets, _), (band2, tickets2, _) = layer(True), layer(True)
    assert band.shape == (600, 256) and not tickets.view(torch.int32).any()
    assert (band.data_ptr(), tickets.data_ptr()) == (band2.data_ptr(), tickets2.data_ptr())
    assert prompt_memory.mapped_tail_bytes() > 24 << 20
    (own, _, _), (own2, _, _) = layer(False), layer(False)
    assert own.data_ptr() != own2.data_ptr()


def test_host_rows_past_the_body_come_and_go():
    device = torch.device("cuda", 0)
    assert prompt_memory.host_rows(BODY_ROWS * 24 + 100, 256, 24, device) is None
    rows = prompt_memory.host_rows(32816 * 24, 256, 24, device)
    body = BODY_ROWS * 24
    assert rows.device_view.device == device and rows.device_view.shape == (32816 * 24, 256)
    rows.host[:body].fill_(3)
    prompt_memory.map_tails()
    rows.host[body:].fill_(5)
    assert (rows.device_view[:body] == 3).all() and (rows.device_view[body:] == 5).all()
    tail = prompt_memory.mapped_tail_bytes()
    assert tail > 160 << 20
    torch.cuda.synchronize()
    prompt_memory.unmap_tails()
    assert prompt_memory.mapped_tail_bytes() == 0
    assert (rows.device_view[:body] == 3).all()
    prompt_memory.map_tails()
    # The huge page that holds the body's last row keeps its old values.
    assert not rows.host[body + (2 << 20) // 256 :].any()
    rows.close()
    rows.close()


def test_a_trim_is_forgotten_with_its_owner():
    calls = []

    class Owner:
        def trim(self):
            calls.append(1)

    owner = Owner()
    prompt_memory.trim_after_prompts(owner.trim)
    prompt_memory.trim()
    del owner
    prompt_memory.trim()
    assert calls == [1]
