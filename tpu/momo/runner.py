"""Asynchronous MOMO scheduler.

dispatch (whenever outstanding work < max_outstanding and budget is left):
    parents = pool.select(k)            # PUCT + virtual loss + lineage blocking, done at dispatch
    adapter = thompson(parent writers)  # hierarchical Thompson over all adapters
    reserve parents; charge budget (len(parents) x children programs); put the job on adapter.model's queue
worker (one per slot of each model):
    job -> expander[model].expand(adapter, parents, children) -> graded children
    pool.commit, Thompson records (win = best valid child beats parent by > eps)
    failure: refund the budget, release the parents, retry later (bounded)
    always: release the parents' pending marks
checkpoint (pool + records + counters) every `checkpoint_every` completed jobs; resume refunds whatever was in flight.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from dataclasses import dataclass, field

from .pool import ParentResult, Pool, atomic_write_json
from .select import Adapter, ThompsonSelector

logger = logging.getLogger(__name__)


class Expander:
    """Generate `children` completions per parent with `adapter`, grade them, return the graded children."""
    async def expand(self, adapter: Adapter, parents: list[dict], children: int) -> list[ParentResult]:
        raise NotImplementedError


@dataclass
class Job:
    job_id: str
    adapter: Adapter
    parents: list[dict]
    writers: list[str]
    programs: int
    dispatched_at: float = field(default_factory=time.time)


@dataclass
class RunConfig:
    budget_programs: int                 # e.g. 39 steps x 512 = 19,968
    parents_per_job: int = 8
    children: int = 32
    eps: float = 0.0                     # win margin on the value scale (circuit: grading noise)
    max_outstanding: int = 16            # queued + running jobs; keep ~ total slots so parents stay fresh
    max_failures: int = 50               # failed jobs (refunded) before the run aborts
    checkpoint_every: int = 4
    checkpoint_path: str | None = None
    log_path: str | None = None          # jsonl, one row per finished job


class MomoRunner:
    def __init__(self, pool: Pool, selector: ThompsonSelector, expanders: dict[str, Expander],
                 slots: dict[str, int], cfg: RunConfig, *, completed_programs: int = 0, jobs_done: int = 0):
        missing = {a.model for a in selector.adapters} - set(expanders)
        if missing:
            raise ValueError(f'no expander for models {sorted(missing)}')
        self.pool, self.sel, self.exp, self.slots, self.cfg = pool, selector, expanders, slots, cfg
        self.charged = completed_programs        # programs charged at dispatch (completed + in flight)
        self.completed_programs = completed_programs
        self.jobs_done = jobs_done
        self.failures = 0
        self.fatal: Exception | None = None
        self.queues = {m: asyncio.Queue() for m in expanders}
        self.outstanding = 0
        self.changed = asyncio.Event()
        self._seq = jobs_done
        self.max_pending_seen = 0

    # ------------------------------------------------------------------ dispatch
    def _remaining(self) -> int:
        return self.cfg.budget_programs - self.charged

    def _dispatch_one(self) -> bool:
        rem = self._remaining()
        k = min(self.cfg.parents_per_job, rem // self.cfg.children)
        if k <= 0:
            return False
        parents = self.pool.select(k)
        if not parents:
            return False
        writers = [self.pool.writer.get(p['id'], '?') for p in parents]
        adapter = self.sel.choose(writers, allowed_models=set(self.exp))
        self.pool.reserve([p['id'] for p in parents])
        self.max_pending_seen = max(self.max_pending_seen, max(self.pool.pending.values()))
        programs = len(parents) * self.cfg.children
        self.charged += programs
        self._seq += 1
        job = Job(f'j{self._seq:05d}', adapter, parents, writers, programs)
        self.outstanding += 1
        self.queues[adapter.model].put_nowait(job)
        return True

    async def _dispatcher(self):
        while True:
            if self.fatal:
                raise self.fatal
            while self.outstanding < self.cfg.max_outstanding and self._dispatch_one():
                pass
            if self.outstanding == 0:
                if self._remaining() < self.cfg.children:
                    return
                raise RuntimeError('budget left but no selectable parent and nothing in flight')
            self.changed.clear()
            await self.changed.wait()

    # ------------------------------------------------------------------ workers
    async def _worker(self, model: str):
        q = self.queues[model]
        while True:
            job = await q.get()
            if job is None:
                return
            ids = [p['id'] for p in job.parents]
            try:
                results = await self.exp[model].expand(job.adapter, job.parents, self.cfg.children)
                self._finish(job, results)
            except Exception as exc:       # generation/grading infrastructure failure: refund; a new job re-selects
                logger.warning('job %s (%s) failed: %s', job.job_id, job.adapter.name, exc)
                self.charged -= job.programs
                self.failures += 1
                if self.failures > self.cfg.max_failures:
                    self.fatal = RuntimeError(f'{self.failures} failed jobs; last: {exc!r}')
            finally:
                self.pool.release(ids)
                self.outstanding -= 1
                self.changed.set()

    def _finish(self, job: Job, results: list[ParentResult]):
        model = job.adapter.model
        added = self.pool.commit(results, writer_model=model, job_id=job.job_id)
        wins = 0
        for pr in results:
            parent = self.pool.by_id.get(pr.parent_id)
            pv = parent.get('value') if parent else None
            valid = [c.value for c in pr.children if c.value is not None]
            win = bool(valid) and pv is not None and max(valid) > float(pv) + self.cfg.eps
            wins += win
            self.sel.record(job.adapter, self.pool.writer.get(pr.parent_id, '?'), win)
        self.completed_programs += job.programs
        self.jobs_done += 1
        if self.cfg.log_path:
            row = dict(job=job.job_id, adapter=job.adapter.name, model=model, parents=[p['id'] for p in job.parents],
                       writers=job.writers, wins=wins, added=len(added), best=self.pool._value(self.pool.best()),
                       seconds=round(time.time() - job.dispatched_at, 1), completed_programs=self.completed_programs)
            with open(self.cfg.log_path, 'a') as f:
                f.write(json.dumps(row) + '\n')
        if self.cfg.checkpoint_path and self.jobs_done % self.cfg.checkpoint_every == 0:
            self.checkpoint()

    # ------------------------------------------------------------------ persistence
    def checkpoint(self, path: str | None = None):
        path = path or self.cfg.checkpoint_path
        if not path:
            return
        pool = self.pool.to_dict()
        atomic_write_json(path, dict(pool=pool, records=self.sel.to_dict(), completed_programs=self.completed_programs,
                                     jobs_done=self.jobs_done, failed_jobs=self.failures, dispatched_seq=self._seq,
                                     budget_programs=self.cfg.budget_programs, saved_unix=time.time()))

    @classmethod
    def resume(cls, path: str, selector: ThompsonSelector, expanders, slots, cfg: RunConfig) -> 'MomoRunner':
        """Restart from a checkpoint: jobs in flight at the crash are not in it, so their budget is simply not
        charged (refunded) and their parents carry no pending mark."""
        d = json.load(open(path))
        pool = Pool.from_dict(d['pool'])
        selector.load(d['records'])
        r = cls(pool, selector, expanders, slots, cfg, completed_programs=d['completed_programs'], jobs_done=d['jobs_done'])
        r.failures = d.get('failed_jobs', 0)
        # Job ids continue after every id dispatched before the checkpoint (jobs finish out of order, so jobs_done
        # can be below an id already committed to the pool).
        r._seq = max(r._seq, int(d.get('dispatched_seq', 0)))
        return r

    # ------------------------------------------------------------------ main
    async def run(self) -> dict:
        workers = [asyncio.create_task(self._worker(m)) for m, n in self.slots.items() if m in self.exp for _ in range(n)]
        try:
            await self._dispatcher()
        finally:
            for m, n in self.slots.items():
                if m in self.exp:
                    for _ in range(n):
                        self.queues[m].put_nowait(None)
        await asyncio.gather(*workers)
        if self.cfg.checkpoint_path:
            self.checkpoint()
        best = self.pool.best()
        return dict(best_value=self.pool._value(best), best_id=best['id'], best_writer=self.pool.writer.get(best['id']),
                    completed_programs=self.completed_programs, failed_jobs=self.failures,
                    jobs_done=self.jobs_done, max_pending_seen=self.max_pending_seen, records=self.sel.to_dict())
