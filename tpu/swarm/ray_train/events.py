"""Structured per-host status, usable before Ray is initialized."""
import json
import os
from pathlib import Path
import socket
import time


def emit(path: Path, event: str, **fields):
    record = dict(time=time.time(), event=event, host=socket.gethostname(), pid=os.getpid(), **fields)
    text = json.dumps(record, sort_keys=True)
    # SKYRL_EVENTS_QUIET=1: the events file only. Clients that also send stdout to a log file wrote every event
    # twice (Inkling qubit clients: ~1 GB/h of duplicate log per 5 seeds, 2026-12-10).
    if os.environ.get("SKYRL_EVENTS_QUIET") != "1":
        print(text, flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as output:
        output.write(text + "\n")
    return record
