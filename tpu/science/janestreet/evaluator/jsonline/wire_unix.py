"""One request/reply over a worker's Unix socket, with a deadline.

The farm task and the test client both talk to ``worker_service`` this way. The
obvious spelling -- ``settimeout(deadline)`` plus ``makefile('rwb', buffering=0)``
and ``readline()`` -- is what the fleet ran until 2026-12-01, and it loses grades:
a socket in timeout mode is a non-blocking socket underneath, so a read that has no
data yet can surface as ``BlockingIOError`` (EAGAIN) instead of waiting. The farm
reported that as the worker failing mid-grade, an infrastructure fault, and dropped
the candidate after its retries (measured: 3,803 such failures in 3 h on one run,
and 135 of 256 samples lost in a single step).

So wait on the socket explicitly and treat EAGAIN as "not yet", which is what it
means. Only the deadline ends the wait.
"""
from __future__ import annotations
import errno
import json
import select
import socket
import time


class WorkerUnavailable(Exception):
    """The worker did not answer: caller decides whether that is infrastructure."""


def _wait_readable(sock, deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise WorkerUnavailable('timed out waiting for the worker')
    if not select.select([sock], [], [], remaining)[0]:
        raise WorkerUnavailable('timed out waiting for the worker')


def exchange(path, request, timeout):
    """Send one NDJSON request to the worker at `path`; return its decoded reply."""
    deadline = time.monotonic() + timeout
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.setblocking(True)                 # no timeout mode: we poll ourselves
        try:
            sock.connect(str(path))
        except OSError as exc:
            raise WorkerUnavailable(f'cannot reach the worker: {exc}') from exc
        payload = (json.dumps(request) + '\n').encode()
        while payload:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise WorkerUnavailable('timed out sending the request')
            if not select.select([], [sock], [], remaining)[1]:
                raise WorkerUnavailable('timed out sending the request')
            try:
                payload = payload[sock.send(payload):]
            except BlockingIOError:
                continue
            except OSError as exc:
                raise WorkerUnavailable(f'send failed: {exc}') from exc
        chunks = bytearray()
        while b'\n' not in chunks:
            _wait_readable(sock, deadline)
            try:
                piece = sock.recv(65536)
            except BlockingIOError:
                continue                        # EAGAIN: nothing yet, keep waiting
            except OSError as exc:
                if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EINTR):
                    continue
                raise WorkerUnavailable(f'receive failed: {exc}') from exc
            if not piece:
                raise WorkerUnavailable('worker closed the connection without a verdict')
            chunks += piece
    return json.loads(bytes(chunks).split(b'\n', 1)[0])
