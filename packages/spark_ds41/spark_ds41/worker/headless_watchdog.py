# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fail-stop liveness monitor for orphaned remote ``--headless`` ZMQ readers.

Addresses #1417: on multi-node deployments (``nnodes > 1``), inline ``--headless``
workers wait indefinitely inside ``MessageQueue.dequeue(indefinite=True)`` on a
ZMQ ``SUB`` socket connected to rank 0's ``XPUB`` TCP endpoint. When rank 0 exits
abnormally (crash, ``SIGKILL``, or host loss), ZMQ ``SUB`` silently reconnects
forever while retaining ~115 GiB UMA, ``/dev/shm`` mappings, and RoCE QPs.

Attaching a lightweight ZMQ socket monitor (``EVENT_DISCONNECTED`` /
``EVENT_CONNECTED``) with TCP keepalive and a bounded grace window adds zero
per-step overhead on the RPC hot path and exits the orphaned worker cleanly if
rank 0 does not return within the grace window.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Callable

logger = logging.getLogger(__name__)

ENV_HEADLESS_DISCONNECT_GRACE_S = "SPARK_HEADLESS_DISCONNECT_GRACE_S"
DEFAULT_DISCONNECT_GRACE_S = 30.0

_INSTALLED = False
_INSTALL_LOCK = threading.Lock()


def _disconnect_grace_seconds() -> float:
    raw = os.environ.get(ENV_HEADLESS_DISCONNECT_GRACE_S)
    if raw is None or not raw.strip():
        return DEFAULT_DISCONNECT_GRACE_S
    try:
        return max(0.0, float(raw))
    except ValueError:
        return DEFAULT_DISCONNECT_GRACE_S


def _configure_tcp_keepalive(sock: Any) -> None:
    import zmq

    for opt_name, val in (
        ("TCP_KEEPALIVE", 1),
        ("TCP_KEEPALIVE_IDLE", 10),
        ("TCP_KEEPALIVE_INTVL", 5),
        ("TCP_KEEPALIVE_CNT", 3),
        ("HEARTBEAT_IVL", 5000),
        ("HEARTBEAT_TIMEOUT", 30000),
        ("HEARTBEAT_TTL", 30000),
    ):
        opt = getattr(zmq, opt_name, None)
        if opt is not None:
            try:
                sock.setsockopt(opt, val)
            except Exception:  # noqa: BLE001
                pass


def attach_remote_mq_watchdog(
    mq: Any,
    *,
    grace_s: float | None = None,
    on_orphan: Callable[[str], None] | None = None,
) -> threading.Thread | None:
    """Attach a ZMQ disconnect monitor to a remote ``MessageQueue`` reader."""
    if not getattr(mq, "_is_remote_reader", False):
        return None
    remote_socket = getattr(mq, "remote_socket", None)
    if remote_socket is None or getattr(mq, "_spark_disconnect_watchdog", None) is not None:
        return None
    effective_grace = _disconnect_grace_seconds() if grace_s is None else max(0.0, float(grace_s))
    if effective_grace <= 0.0:
        return None

    import zmq
    from zmq.utils.monitor import recv_monitor_message

    _configure_tcp_keepalive(remote_socket)
    events = zmq.EVENT_DISCONNECTED | zmq.EVENT_CONNECTED | zmq.EVENT_MONITOR_STOPPED
    try:
        monitor = remote_socket.get_monitor_socket(events=events)
    except Exception:  # noqa: BLE001
        logger.debug("Could not attach ZMQ disconnect monitor to remote MessageQueue", exc_info=True)
        return None

    def _default_exit(reason: str) -> None:
        logger.error("%s", reason)
        os._exit(1)

    fail_cb = on_orphan if on_orphan is not None else _default_exit

    def _watch() -> None:
        disconnected_since: float | None = None
        poll_ms = max(50, min(1000, int(effective_grace * 250)))
        try:
            while not getattr(mq, "shutting_down", False):
                try:
                    ready = monitor.poll(timeout=poll_ms)
                except zmq.ZMQError:
                    break
                if ready:
                    try:
                        evt = recv_monitor_message(monitor, flags=zmq.NOBLOCK)
                    except zmq.Again:
                        evt = None
                    except zmq.ZMQError:
                        break
                    if evt is not None:
                        ev_type = evt.get("event")
                        if ev_type == zmq.EVENT_MONITOR_STOPPED:
                            break
                        if ev_type == zmq.EVENT_CONNECTED:
                            disconnected_since = None
                        elif ev_type == zmq.EVENT_DISCONNECTED:
                            if disconnected_since is None:
                                disconnected_since = time.monotonic()
                                logger.warning(
                                    "Remote RPC XPUB peer disconnected; starting %.1fs orphan-worker grace timer",
                                    effective_grace,
                                )
                if disconnected_since is not None and not getattr(mq, "shutting_down", False):
                    elapsed = time.monotonic() - disconnected_since
                    if elapsed >= effective_grace:
                        fail_cb(
                            f"Rank-0 RPC XPUB stayed disconnected for {elapsed:.1f}s "
                            "(grace %.1fs); exiting orphaned --headless worker to release "
                            "UMA memory and RoCE QPs" % effective_grace
                        )
                        return
        finally:
            try:
                monitor.close(linger=0)
            except Exception:  # noqa: BLE001
                pass

    thread = threading.Thread(
        target=_watch,
        name="spark-headless-mq-watchdog",
        daemon=True,
    )
    mq._spark_disconnect_watchdog = thread
    thread.start()
    return thread


def install_headless_mq_watchdog() -> bool:
    """Wrap ``MessageQueue.create_from_handle`` to monitor remote readers (#1417)."""
    global _INSTALLED
    if _INSTALLED:
        return True
    with _INSTALL_LOCK:
        if _INSTALLED:
            return True
        try:
            from vllm.distributed.device_communicators.shm_broadcast import MessageQueue
        except Exception:  # noqa: BLE001
            return False
        orig = getattr(MessageQueue, "create_from_handle", None)
        if not callable(orig) or getattr(orig, "_spark_watchdog_wrapped", False):
            _INSTALLED = True
            return True

        orig_init = getattr(MessageQueue, "__init__", None)
        if callable(orig_init) and not getattr(orig_init, "_spark_heartbeat_wrapped", False):
            def _wrapped_init(self, *args: Any, **kwargs: Any):
                orig_init(self, *args, **kwargs)
                rs = getattr(self, "remote_socket", None)
                if rs is not None:
                    _configure_tcp_keepalive(rs)

            _wrapped_init._spark_heartbeat_wrapped = True  # type: ignore[attr-defined]
            MessageQueue.__init__ = _wrapped_init  # type: ignore[method-assign]

        @classmethod  # type: ignore[misc]
        def _wrapped_create_from_handle(cls, *args: Any, **kwargs: Any):
            mq = orig.__func__(cls, *args, **kwargs) if hasattr(orig, "__func__") else orig(*args, **kwargs)
            attach_remote_mq_watchdog(mq)
            return mq

        _wrapped_create_from_handle._spark_watchdog_wrapped = True  # type: ignore[attr-defined]
        MessageQueue.create_from_handle = _wrapped_create_from_handle  # type: ignore[method-assign]
        _INSTALLED = True
        return True
