# SPDX-License-Identifier: Apache-2.0
"""The drive as the second home of the ends that ``model/saved_ends.py`` remembers.

The offloading connector saves whole hashed blocks of long prompts. The last, partly
filled blocks of a prompt and its answer, and everything of a short question, existed
in memory only: once other requests took those blocks, the next turn computed up to a
thousand tokens again. Here a finished request's ends go to the same ring file, in the
idle time behind every expert read, and come back with a read of a few megabytes.

``EndsOnDrive`` is the scheduler's side. It takes slots from the offloading manager and
puts its transfers beside those of the connector in a step's metadata. ``EndTransfers``
is what travels to the workers, and ``WorkerMetadata`` brings their answers back. The
worker's side is ``SparkNVMeOffloadingWorker.begin_end_transfers``.

An end's blocks have no hash of their own, so each gets a key that is used once
(``kv_offload/end_transfers.py``). The
scheduler alone knows what it stands for; the index that outlives a restart does not
keep these keys.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingWorkerMetadata,
)
from vllm.v1.kv_offload.base import (
    CompletedTransfer,
    LookupResult,
    OffloadKey,
    ReqContext,
    StepEndContext,
    StoreTrigger,
)

from spark_ds41.kv_offload.end_transfers import END_JOBS, EndTransfers


@dataclass
class WorkerMetadata(OffloadingWorkerMetadata):
    """The connector's answer with, for each finished job of an end, how many workers
    finished it and whether all of them could."""

    ends: dict[int, tuple[int, bool]] = field(default_factory=dict)

    @classmethod
    def of(cls, meta: OffloadingWorkerMetadata | None, ends=None) -> WorkerMetadata:
        out = cls(ends=dict(ends or getattr(meta, "ends", {})))
        if meta is not None:
            out.completed_jobs = meta.completed_jobs
            out.failed_jobs = meta.failed_jobs
            out.fatal_jobs = meta.fatal_jobs
            out.transfer_stats = meta.transfer_stats
            out.ready_ranks = meta.ready_ranks
        return out

    def aggregate(self, other: Any) -> WorkerMetadata:
        ends = dict(self.ends)
        for job, (count, ok) in getattr(other, "ends", {}).items():
            before, was_ok = ends.get(job, (0, True))
            ends[job] = (before + count, was_ok and ok)
        return WorkerMetadata.of(super().aggregate(other), ends)


@dataclass(eq=False, slots=True)
class _Job:
    store: bool
    keys: tuple[OffloadKey, ...]
    context: ReqContext
    due: int
    done: Callable[[bool], None]
    ok: bool = True


class EndsOnDrive:
    """Saves and loads blocks for the scheduler's table of ends."""

    def __init__(self, scheduler: Any) -> None:
        self._scheduler = scheduler
        self._jobs: dict[int, _Job] = {}
        self._next_job = END_JOBS
        self._next = EndTransfers()

    @property
    def pending(self) -> bool:
        return bool(self._jobs or self._next)

    @property
    def min_prompt_tokens(self) -> int:
        """Prompts shorter than this keep none of their hashed blocks on the drive."""
        return int(getattr(self._scheduler.manager, "_min_offload_tokens", 0))

    @contextmanager
    def _manager(self) -> Iterator[Any]:
        manager = self._scheduler.manager
        if self._scheduler._step_region is not None:
            yield manager
            return
        with manager.lock:
            yield manager

    def holds(self, keys: Sequence[OffloadKey]) -> bool:
        with self._manager() as manager:
            return all(manager.lookup(key, None) is LookupResult.HIT for key in keys)

    def store(
        self,
        request_id: str,
        keys: Sequence[OffloadKey],
        block_ids: Sequence[int],
        done: Callable[[bool], None],
    ) -> int | None:
        """Save ``block_ids`` under ``keys``, but for keys the drive has. Returns the
        job, or None when nothing is saved."""
        context = ReqContext(req_id=request_id)
        with self._manager() as manager:
            plan = manager.prepare_store(
                list(keys), context, trigger=StoreTrigger.ON_COMPUTE
            )
            if plan is None or not plan.keys_to_store:
                return None
            if plan.keys_to_retry:
                # Not enough slots for all of them, and a part is of no use.
                self._release(tuple(plan.keys_to_store), context, True, False)
                return None
        block_of = dict(zip(keys, block_ids))
        job = self._add(True, plan.keys_to_store, context, done)
        self._next.stores.append(
            (job, [block_of[key] for key in plan.keys_to_store], plan.store_spec)
        )
        return job

    def load(
        self,
        request_id: str,
        keys: Sequence[OffloadKey],
        block_ids: Sequence[int],
        done: Callable[[bool], None],
    ) -> None:
        """Read ``keys``, which the drive holds, into ``block_ids``."""
        context = ReqContext(req_id=request_id)
        with self._manager() as manager:
            spec = manager.prepare_load(list(keys), context)
        # Saves of what these blocks held before come first.
        self._scheduler._current_batch_write_candidate_block_ids.update(block_ids)
        job = self._add(False, keys, context, done)
        self._next.loads.append((job, list(block_ids), spec))

    def flush(self, job: int) -> None:
        """The next step writes to a block that ``job`` still reads."""
        if job in self._jobs:
            self._next.flush.add(job)

    def _add(self, store, keys, context, done) -> int:
        job = self._next_job
        self._next_job += 1
        workers = int(self._scheduler.config.num_workers)
        self._jobs[job] = _Job(store, tuple(keys), context, workers, done)
        return job

    def take(self) -> EndTransfers | None:
        """What this step's metadata carries, if anything."""
        if not self._next:
            return None
        out, self._next = self._next, EndTransfers()
        return out

    def answers(self, ends: dict[int, tuple[int, bool]]) -> None:
        for job_id, (count, ok) in ends.items():
            job = self._jobs.get(job_id)
            if job is None:
                continue  # A reset gave it up.
            job.due -= count
            job.ok = job.ok and ok
            if job.due > 0:
                continue
            del self._jobs[job_id]
            with self._manager():
                self._release(job.keys, job.context, job.store, job.ok)
            job.done(job.ok)

    def _release(self, keys, context, store: bool, ok: bool) -> None:
        scheduler = self._scheduler
        scheduler._manager_results.add(
            scheduler.manager.on_step_end(
                StepEndContext(
                    transfers=[
                        CompletedTransfer(
                            keys=keys,
                            req_context=context,
                            trigger=StoreTrigger.ON_COMPUTE if store else None,
                            success=ok,
                        )
                    ]
                )
            )
        )

    def reset(self) -> None:
        """The drive's table is empty: nothing under way counts any more. The workers
        finish what they began before a later save can use its slots."""
        jobs, self._jobs = self._jobs, {}
        started = jobs.keys() - {job for job, *_ in self._next.stores + self._next.loads}
        self._next = EndTransfers(flush=set(started))
        for job in jobs.values():
            job.done(False)
