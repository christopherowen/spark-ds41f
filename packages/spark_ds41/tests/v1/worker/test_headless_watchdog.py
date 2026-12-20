# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for #1417 headless ZMQ disconnect watchdog."""

from __future__ import annotations

import threading
import time
import types

import pytest

zmq = pytest.importorskip("zmq")

from spark_ds41.worker.headless_watchdog import attach_remote_mq_watchdog


def test_headless_watchdog_triggers_on_peer_disconnect():
    ctx = zmq.Context()
    pub = ctx.socket(zmq.XPUB)
    port = pub.bind_to_random_port("tcp://127.0.0.1")
    sub = ctx.socket(zmq.SUB)
    sub.setsockopt_string(zmq.SUBSCRIBE, "")
    sub.connect(f"tcp://127.0.0.1:{port}")

    fired = threading.Event()
    reasons: list[str] = []
    mq = types.SimpleNamespace(
        _is_remote_reader=True,
        remote_socket=sub,
        shutting_down=False,
    )
    try:
        t = attach_remote_mq_watchdog(
            mq,
            grace_s=0.25,
            on_orphan=lambda msg: (reasons.append(msg), fired.set()),
        )
        assert t is not None
        # Wait for handshake (SUB subscription arrives at XPUB).
        assert pub.poll(timeout=2000)
        pub.recv()
        # Simulate abnormal rank-0 exit by closing XPUB abruptly.
        pub.close(linger=0)
        assert fired.wait(timeout=3.0), "watchdog did not fire after XPUB close"
        assert "orphaned --headless worker" in reasons[0]
    finally:
        mq.shutting_down = True
        sub.close(linger=0)
        if not pub.closed:
            pub.close(linger=0)
        ctx.term()


def test_headless_watchdog_ignores_local_and_clean_shutdown():
    local_mq = types.SimpleNamespace(_is_remote_reader=False, remote_socket=None)
    assert attach_remote_mq_watchdog(local_mq, grace_s=0.1) is None

    ctx = zmq.Context()
    pub = ctx.socket(zmq.XPUB)
    port = pub.bind_to_random_port("tcp://127.0.0.1")
    sub = ctx.socket(zmq.SUB)
    sub.setsockopt_string(zmq.SUBSCRIBE, "")
    sub.connect(f"tcp://127.0.0.1:{port}")
    fired = threading.Event()
    mq = types.SimpleNamespace(
        _is_remote_reader=True,
        remote_socket=sub,
        shutting_down=False,
    )
    try:
        t = attach_remote_mq_watchdog(
            mq,
            grace_s=0.5,
            on_orphan=lambda _msg: fired.set(),
        )
        assert t is not None
        assert pub.poll(timeout=2000)
        pub.recv()
        mq.shutting_down = True
        pub.close(linger=0)
        t.join(timeout=2.0)
        assert not t.is_alive()
        time.sleep(0.1)
        assert not fired.is_set()
    finally:
        mq.shutting_down = True
        sub.close(linger=0)
        if not pub.closed:
            pub.close(linger=0)
        ctx.term()
