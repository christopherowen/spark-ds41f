# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV offload across the pieces of a layer-segmented prefill: a step that is only one
piece still queues the saves it was given."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from spark_ds41.kv_offload.connector import SparkNVMeKVConnector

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
