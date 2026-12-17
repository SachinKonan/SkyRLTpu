"""Per-host cap on GCS objects written by the periodic run writeback (host.py _sync_run).

Every object write is a billed Class A operation. Two writeback bugs (cba6d036, 0b3bf1a9) re-uploaded whole
directories every 60 s and cost millions of writes a day before anyone noticed. This cap bounds any future bug of
that kind per host: at most ``cap`` objects in any rolling hour. Above it the writeback is skipped (the files stay
on the host and go out once the hour drains), a loud ``writeback_capped`` event is logged, and the
WRITEBACK_CAPPED flag is raised once: a local file in the run dir plus one marker object under
gs://<bucket>/writeback-capped/<run_id>/host-<rank>.json that the hourly alarm lists.
"""
from collections import deque
import time

WINDOW_SECONDS = 3600
FLAG_NAME = "WRITEBACK_CAPPED.json"
FLAG_PREFIX = "writeback-capped"


class WritebackBudget:
    def __init__(self, cap, clock=time.time):
        if type(cap) is not int or cap < 1:
            raise ValueError("writeback cap must be a positive integer")
        self.cap = cap
        self.clock = clock
        self.writes = deque()   # (time, objects)
        self.capped = None      # first refusal: dict(time, label, objects, used)

    def used(self):
        horizon = self.clock() - WINDOW_SECONDS
        while self.writes and self.writes[0][0] <= horizon:
            self.writes.popleft()
        return sum(n for _, n in self.writes)

    def remaining(self):
        return max(0, self.cap - self.used())

    def charge(self, objects):
        if objects > 0:
            self.writes.append((self.clock(), int(objects)))

    def allow(self, objects, label):
        """True and charged if `objects` more writes fit in this hour; else False (and the first refusal recorded)."""
        used = self.used()
        if used + objects <= self.cap:
            self.charge(objects)
            return True
        if self.capped is None:
            self.capped = dict(time=self.clock(), label=label, objects=int(objects), used=used, cap=self.cap)
        return False


def flag_uri(bucket, run_id, rank):
    return f"{bucket.rstrip('/')}/{FLAG_PREFIX}/{run_id}/host-{rank}.json"


def copied_objects(log_path, offset):
    """Objects a gcloud storage cp/rsync reported copying in its log after byte `offset`."""
    try:
        with open(log_path, "rb") as f:
            f.seek(offset)
            text = f.read().decode(errors="replace")
    except OSError:
        return 0
    return sum(1 for line in text.splitlines() if line.lstrip().startswith("Copying "))


def changed_since(root, since):
    """Files under `root` modified after `since` (epoch seconds; 0 = every file): the floor for an rsync's charge."""
    import os
    count = 0
    for dirpath, _, names in os.walk(root):
        for name in names:
            try:
                if os.stat(os.path.join(dirpath, name)).st_mtime > since:
                    count += 1
            except OSError:
                pass
    return count
