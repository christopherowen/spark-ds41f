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


def test_remote_heartbeat_precedes_bind_and_connect(monkeypatch):
    from vllm.distributed.device_communicators.shm_broadcast import MessageQueue

    monkeypatch.setenv("SPARK_HEADLESS_DISCONNECT_GRACE_S", "0")
    observed = []

    def record(method):
        original = getattr(zmq.Socket, method)

        def wrapped(sock, address):
            if str(address).startswith("tcp://"):
                observed.append((method, sock.getsockopt(zmq.TCP_KEEPALIVE),
                                 sock.getsockopt(zmq.HEARTBEAT_IVL)))
            return original(sock, address)

        monkeypatch.setattr(zmq.Socket, method, wrapped)

    record("bind")
    record("connect")
    writer = MessageQueue(n_reader=1, n_local_reader=0, connect_ip="127.0.0.1")
    try:
        reader = MessageQueue.create_from_handle(writer.export_handle(), rank=1)
        try:
            assert observed == [("bind", 1, 5000), ("connect", 1, 5000)]
            assert getattr(reader, "_spark_disconnect_watchdog", None) is None
        finally:
            reader.shutdown()
    finally:
        writer.shutdown()


def test_remote_shutdown_wakes_indefinite_receive(monkeypatch):
    from vllm.distributed.device_communicators.shm_broadcast import MessageQueue

    monkeypatch.setenv("SPARK_HEADLESS_DISCONNECT_GRACE_S", "0")
    writer = MessageQueue(n_reader=1, n_local_reader=0, connect_ip="127.0.0.1")
    reader = MessageQueue.create_from_handle(writer.export_handle(), rank=1)
    pending = threading.Event()
    errors = []

    def wait():
        pending.set()
        try:
            reader.dequeue(indefinite=True)
        except RuntimeError as exc:
            errors.append(str(exc))

    try:
        writer.wait_until_ready()
        reader.wait_until_ready()
        thread = threading.Thread(target=wait, daemon=True)
        thread.start()
        assert pending.wait(timeout=2)
        reader.shutdown()
        thread.join(timeout=2)
        assert not thread.is_alive()
        assert errors == ["cancelled"]
    finally:
        reader.shutdown()
        writer.shutdown()


def test_remote_idle_and_buffered_message_before_disconnect(monkeypatch):
    from spark_ds41.worker import headless_watchdog
    from vllm.distributed.device_communicators.shm_broadcast import MessageQueue

    fired = threading.Event()
    original = headless_watchdog.configure_remote_socket

    def short_heartbeats(sock):
        original(sock)
        sock.setsockopt(zmq.HEARTBEAT_IVL, 100)
        sock.setsockopt(zmq.HEARTBEAT_TIMEOUT, 500)
        sock.setsockopt(zmq.HEARTBEAT_TTL, 500)

    monkeypatch.setattr(headless_watchdog, "configure_remote_socket", short_heartbeats)
    monkeypatch.setattr(
        headless_watchdog, "attach_remote_mq_watchdog",
        lambda mq: attach_remote_mq_watchdog(
            mq, grace_s=0.25, on_orphan=lambda _: fired.set()
        ),
    )
    writer = MessageQueue(n_reader=1, n_local_reader=0, connect_ip="127.0.0.1")
    reader = MessageQueue.create_from_handle(writer.export_handle(), rank=1)
    try:
        writer.wait_until_ready()
        reader.wait_until_ready()
        with pytest.raises(TimeoutError):
            reader.dequeue(timeout=1.0)
        assert not fired.is_set()
        writer.enqueue("last")
        assert reader.remote_socket.poll(timeout=2000)
        writer.remote_socket.close(linger=0)
        assert reader.dequeue(timeout=2) == "last"
        assert fired.wait(timeout=3)
    finally:
        reader.shutdown()
        writer.shutdown()
