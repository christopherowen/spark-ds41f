# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV offload across the pieces of a layer-segmented prefill: a step that is only one
piece still queues the saves it was given, and still tells the connector which requests
finished or were preempted before it."""

from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from spark_ds41.kv_offload.connector import SparkNVMeKVConnector
from spark_ds41.scheduler.mixin import SparkSchedulerMixin, _PausedPrefill

pytestmark = pytest.mark.cpu_test


def _worker_connector():
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
        OffloadingConnectorWorker,
    )

    connector = SparkNVMeKVConnector.__new__(SparkNVMeKVConnector)
    connector._connector_metadata = connector._unsaved_metadata = None
    worker = OffloadingConnectorWorker.__new__(OffloadingConnectorWorker)
    worker.worker, worker._kv_caches = Mock(), Mock()
    worker._unsubmitted_store_jobs, worker._is_store_writer = [], True
    connector.connector_worker = worker
    return connector, worker


def _metadata(store_jobs):
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
        OffloadingConnectorMetadata,
    )
    from vllm.v1.kv_offload.base import GPULoadStoreSpec

    jobs = {
        job: SimpleNamespace(src_spec=Mock(spec=GPULoadStoreSpec), dst_spec=f"slot-{job}")
        for job in store_jobs
    }
    metadata = Mock(spec=OffloadingConnectorMetadata)
    metadata.store_jobs, metadata.load_jobs, metadata.jobs_to_flush = jobs, {}, set()
    return metadata


def test_a_prefill_piece_queues_the_saves_of_its_step():
    connector, worker = _worker_connector()
    # What the model runner does on a piece that is not the last: no wait_for_save().
    connector.handle_preemptions(_metadata([7, 8]))
    connector.clear_connector_metadata()
    assert [job for job, _, _ in worker._unsubmitted_store_jobs] == [7, 8]


def test_a_whole_step_queues_its_saves_once():
    connector, worker = _worker_connector()
    metadata = _metadata([7])
    connector.handle_preemptions(metadata)
    connector.bind_connector_metadata(metadata)
    connector.wait_for_save()
    connector.clear_connector_metadata()
    connector.clear_connector_metadata()
    assert [job for job, _, _ in worker._unsubmitted_store_jobs] == [7]


class _Scheduler(SparkSchedulerMixin):
    """The state one piece of a paused prompt reads, without vLLM's scheduler."""

    def __init__(self, *, finished=(), preempted=(), copies=()):
        self.requests = {"long": SimpleNamespace(request_id="long")}
        self._paused_prefill = _PausedPrefill(
            req_id="long", chunk_tokens=800, num_computed_at_start=0, is_encoder_only=True,
            segments=((0, 2), (2, 8), (8, 14)), next_segment_idx=1, interleaved_steps=0,
        )
        self.finished_req_ids, self.reset_preempted_req_ids = set(finished), set(preempted)
        self.kv_cache_manager = MagicMock()
        self.kv_cache_manager.take_kv_cache_block_copies.return_value = (list(copies), [])
        self.kv_cache_manager.take_mamba_prefill_checkpoints.return_value = ({}, [])
        self.encoder_cache_manager = MagicMock()
        self._encoder_cache_epoch, self.num_spec_tokens = 0, 0
        self.dynamic_sd_lookup = self.aux_output_connector = self.ec_connector = None
        self.can_skip_drafts = self.sink_rejection = self.defer_block_free = False
        self._kv_transfer_req_ids = set()
        self.connector = object()
        self.views = []

    def _spark_next_prefill_segment(self, paused, request):
        index = paused.next_segment_idx
        return paused.segments[index], index == len(paused.segments) - 1

    def _make_cached_request_data(self, *args, **kwargs):
        return Mock()

    def _get_new_block_ids_to_zero(self):
        return None

    def _build_kv_connector_meta(self, connector, output):
        self.views.append(output)
        return "metadata"

    def _update_after_schedule(self, output):
        self.finished_req_ids, self.reset_preempted_req_ids = set(), set()


@pytest.mark.parametrize("told", [{"finished": ["done"]}, {"preempted": ["other"]},
                                  {"copies": [Mock()]}])
def test_a_prefill_piece_tells_the_connector_what_happened_before_it(told):
    scheduler = _Scheduler(**told)
    output = scheduler._spark_schedule_paused_prefill_segment(None, None)
    assert not output.prefill_segment_final
    assert output.num_scheduled_tokens == {"long": 800}
    assert output.kv_connector_metadata == "metadata"
    (view,) = scheduler.views
    assert view.finished_req_ids == set(told.get("finished", ()))
    assert view.preempted_req_ids == set(told.get("preempted", ()))
    # The paused prompt's half-written blocks are not offered.
    assert view.num_scheduled_tokens == {} and view.total_num_scheduled_tokens == 0
    assert view.kv_connector_block_state is None


def test_a_prefill_piece_with_nothing_to_tell_builds_no_metadata():
    scheduler = _Scheduler()
    output = scheduler._spark_schedule_paused_prefill_segment(None, None)
    assert output.kv_connector_metadata is None and scheduler.views == []
