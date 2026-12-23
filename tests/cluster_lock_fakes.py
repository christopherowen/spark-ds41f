"""A cluster lock that is always free, for tests that never contact a node."""

from __future__ import annotations

import unittest
from unittest import mock

import spark_ds41f as spark


class FreeLock:
    problems: list[str] = []

    def __init__(self, *_args, **_kwargs) -> None:
        pass

    def __enter__(self) -> "FreeLock":
        return self

    def __exit__(self, *_error) -> None:
        pass


def use_free_lock() -> None:
    """Call from a module's setUpModule."""
    patch = mock.patch.object(spark, "ClusterLock", FreeLock)
    patch.start()
    unittest.addModuleCleanup(patch.stop)
