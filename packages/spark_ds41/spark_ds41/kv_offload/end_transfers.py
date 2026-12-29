# SPDX-License-Identifier: Apache-2.0
"""What the scheduler and the workers share about saved ends on the drive: see
``kv_offload/ends.py``."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

from vllm.v1.kv_offload.base import OffloadKey, make_offload_key

# The connector numbers its own jobs from zero.
END_JOBS = 1 << 40
_MARK = b"saved-end:"


def end_key(serial: int, group: int, index: int) -> OffloadKey:
    """The key of one block of the ends saved together under ``serial``."""
    digest = hashlib.sha256(b"%d:%d:%d" % (serial, group, index)).digest()
    return make_offload_key(_MARK + digest[: 32 - len(_MARK)], group)


def is_end_key(key: Any) -> bool:
    return isinstance(key, bytes) and key.startswith(_MARK)


@dataclass(slots=True)
class EndTransfers:
    """One step's transfers: a job, the pool's blocks and the drive's slots of each.
    ``flush`` names the saves whose blocks this step writes."""

    stores: list[tuple[int, list[int], Any]] = field(default_factory=list)
    loads: list[tuple[int, list[int], Any]] = field(default_factory=list)
    flush: set[int] = field(default_factory=set)

    def __bool__(self) -> bool:
        return bool(self.stores or self.loads or self.flush)
