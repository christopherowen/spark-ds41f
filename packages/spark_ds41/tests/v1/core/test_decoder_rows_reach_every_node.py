# SPDX-License-Identifier: Apache-2.0
"""Where a next turn's cached decoder rows begin has to reach every node: a node that did
not hear of it would give the turn's rows another window than the others."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from spark_ds41.model.ced_cache import tell_decoder_rows
from vllm.distributed.device_communicators.shm_broadcast import MessageQueue
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput


def new_request(name, length):
    tokens = list(range(length))
    return NewRequestData(
        req_id=name, prompt_token_ids=tokens, mm_features=[],
        sampling_params=SamplingParams(temperature=0), pooling_params=None,
        block_ids=([1, 2, 3],), num_computed_tokens=length - 15, lora_request=None,
        prefill_token_ids=tokens,
    )  # fmt: skip


@pytest.mark.parametrize("length", [40, 6063])
def test_a_local_and_a_remote_worker_hear_of_it(length):
    """Through the queue that carries every step: shared memory to the node's own worker, a
    socket to the others. Long prompts travel packed."""
    output = SchedulerOutput.make_empty()
    output.scheduled_new_reqs = [new_request("turn", length), new_request("other", length)]
    manager = SimpleNamespace(
        coordinator=SimpleNamespace(
            single_type_managers=(
                SimpleNamespace(), SimpleNamespace(_restored_floor={"turn": 17})
            )
        )
    )  # fmt: skip
    tell_decoder_rows(SimpleNamespace(kv_cache_manager=manager), output)

    queue = MessageQueue(2, 1, connect_ip="127.0.0.1")
    readers = [MessageQueue.create_from_handle(queue.export_handle(), r) for r in (0, 1)]
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda q: q.wait_until_ready(), (queue, *readers), timeout=30))
    try:
        queue.enqueue(("execute_model", (output,), {}, None))
        for reader in readers:
            _, (got,), _, _ = reader.dequeue(timeout=30)
            assert [n.decoder_rows_from for n in got.scheduled_new_reqs] == [17, None]
            assert [n.prompt_len for n in got.scheduled_new_reqs] == [length] * 2
    finally:
        # The remote reader's watchdog ends its process 30 s after the writer has gone.
        for q in (*readers, queue):
            q.shutdown()
