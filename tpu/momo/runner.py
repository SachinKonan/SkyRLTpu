"""Asynchronous MOMO scheduler.

dispatch (whenever outstanding work < max_outstanding and budget is left):
    parents = pool.select(k)            # PUCT (sampler score) + per-state job cap + lineage blocking, at dispatch
    adapter = selector(parent writers)  # Thompson over the model x writer table, then the model's next adapter
    reserve parents; charge budget (len(parents) x children programs); put the job on adapter.model's queue
    dispatch pauses while any model has max_waiting_per_model jobs waiting (default 1): parents and model are
    chosen when work can start, so reserved parents and the table's counts stay fresh
worker (one per slot of each model):
    wait out the model's failure backoff, then
    job -> expander[model].expand(adapter, parents, children) within job_timeout -> graded children
    pool.commit, table records (win = best valid child, copies of the parent excluded, beats parent by > eps),
    jobs.jsonl row
    failure (exception or timeout, nothing committed): refund the budget, back off the model, retry later (bounded)
    always: release the parents' pending marks
checkpoint (pool + records + counters + selector RNG) every `checkpoint_every` completed jobs and whenever run()
exits (finished, fatal error, cancellation / SIGTERM); resume refunds whatever was in flight.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass, field

from .pool import ParentResult, Pool, atomic_write_json
from .select import Adapter, TableSelector

logger = logging.getLogger(__name__)


class Expander:
    """Generate `children` completions per parent with `adapter`, grade them, return the graded children."""
    async def expand(self, adapter: Adapter, parents: list[dict], children: int) -> list[ParentResult]:
        raise NotImplementedError

    async def aclose(self) -> None:
        """Release what the expander holds (e.g. end its ingress phases); called when the run ends."""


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
    eps: float = 0.0                     # win margin on the VALUE scale: the re-grade noise floor (Erdos 1e-9;
                                         # circuit 4e-3 cost ~ 1e-3 in value = 1/(1+cost) at cost ~1)
    max_outstanding: int = 16            # queued + running jobs; keep ~ total slots so parents stay fresh
    max_waiting_per_model: int = 1       # dispatch pauses while a model has this many jobs waiting (0 = no limit)
    max_failures: int = 50               # failed jobs (refunded) before the run aborts
    checkpoint_every: int = 4
    checkpoint_path: str | None = None
    log_path: str | None = None          # jsonl, one row per finished job
    job_timeout: float | None = 3 * 3600.0   # one job (generate + grade); a hung job is cancelled and refunded
    backoff_base: float = 30.0           # a model's first wait after a failure; doubles per further failure
    backoff_max: float = 1800.0
    max_identical_failures: int = 8      # consecutive identical failures of one model (a burst counts once) -> abort


def error_signature(exc: BaseException) -> str:
    """Type + message with digits blanked (ports, ids, counts), so 'the same error' survives incidental numbers."""
    return f'{type(exc).__name__}: {re.sub(r"[0-9]+", "#", str(exc))[:200]}'


async def _expand_within(coro, timeout: float | None):
    if not timeout:
        return await coro
    try:
        return await asyncio.wait_for(coro, timeout)
    except asyncio.TimeoutError:
        raise TimeoutError(f'job exceeded job_timeout {timeout:.0f} s and was cancelled') from None


class MomoRunner:
    def __init__(self, pool: Pool, selector: TableSelector, expanders: dict[str, Expander],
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
        self.model_jobs: dict[str, int] = {}     # completed jobs per model (summary model_share)
        # Per-model failure backoff. Jobs already in flight when a failure happens that fail too (a burst: ingress
        # down, farm lost) count once toward the streak and the identical-error stop.
        self.backoff_until = {m: 0.0 for m in expanders}
        self.fail_streak = {m: 0 for m in expanders}
        self.last_fail_at = {m: float('-inf') for m in expanders}
        self.same_error = {m: ('', 0) for m in expanders}

    # ------------------------------------------------------------------ dispatch
    def _remaining(self) -> int:
        return self.cfg.budget_programs - self.charged

    def _healthy(self) -> set[str]:
        """Models not in failure backoff. A model in backoff gets no new jobs (its workers would only hold them, and
        with the waiting cap they would block every model) until the backoff ends."""
        now = time.monotonic()
        return {m for m in self.exp if self.backoff_until[m] <= now}

    def _backoff_wait(self) -> float | None:
        """Seconds until the next model leaves backoff (None if none is in backoff)."""
        now = time.monotonic()
        ends = [t - now for m, t in self.backoff_until.items() if m in self.exp and t > now]
        return max(0.01, min(ends)) if ends else None

    def _dispatch_one(self) -> bool:
        rem = self._remaining()
        k = min(self.cfg.parents_per_job, rem // self.cfg.children)
        if k <= 0:
            return False
        healthy = self._healthy()
        if not healthy:
            return False
        parents = self.pool.select(k)
        if not parents:
            return False
        writers = [self.pool.writer.get(p['id'], '?') for p in parents]
        adapter = self.sel.choose(writers, allowed_models=healthy)
        self.pool.reserve([p['id'] for p in parents])
        self.max_pending_seen = max(self.max_pending_seen, max(self.pool.pending.values()))
        programs = len(parents) * self.cfg.children
        self.charged += programs
        self._seq += 1
        job = Job(f'j{self._seq:05d}', adapter, parents, writers, programs)
        self.outstanding += 1
        self.queues[adapter.model].put_nowait(job)
        return True

    def _room(self) -> bool:
        lim = self.cfg.max_waiting_per_model
        healthy = self._healthy()
        return not lim or all(q.qsize() < lim for m, q in self.queues.items() if m in healthy)

    async def _dispatcher(self):
        while True:
            if self.fatal:
                raise self.fatal
            while self.outstanding < self.cfg.max_outstanding and self._room() and self._dispatch_one():
                pass
            wait = self._backoff_wait()
            if self.outstanding == 0:
                if self._remaining() < self.cfg.children:
                    return
                if wait is None:
                    raise RuntimeError('budget left but no selectable parent and nothing in flight')
            self.changed.clear()
            try:   # woken by a job taken or finished, or when a model leaves backoff
                await asyncio.wait_for(self.changed.wait(), wait)
            except asyncio.TimeoutError:
                pass

    # ------------------------------------------------------------------ workers
    async def _worker(self, model: str):
        q = self.queues[model]
        while True:
            job = await q.get()
            if job is None:
                return
            self.changed.set()      # a waiting slot freed up: the dispatcher may choose the next job now
            ids = [p['id'] for p in job.parents]
            try:
                wait = self.backoff_until[model] - time.monotonic()
                if wait > 0:
                    await asyncio.sleep(wait)
                started = time.monotonic()
                try:
                    results = await _expand_within(self.exp[model].expand(job.adapter, job.parents, self.cfg.children),
                                                   self.cfg.job_timeout)
                    self.pool.check_results(results, ids)      # nothing is mutated before this passes
                except Exception as exc:   # generation/grading failure, timeout or bad results: refund, re-select later
                    self._failed(job, model, exc, started)
                    continue
                try:
                    self._finish(job, results)
                except Exception as exc:
                    # Already committed to the pool: never refund (the programs were spent and are in the pool).
                    logger.exception('job %s: results committed but bookkeeping failed', job.job_id)
                    self.fatal = RuntimeError(f'job {job.job_id}: results committed but bookkeeping failed: {exc!r}')
                    continue
                self.fail_streak[model], self.same_error[model] = 0, ('', 0)
            finally:
                self.pool.release(ids)
                self.outstanding -= 1
                self.changed.set()

    def _failed(self, job: Job, model: str, exc: Exception, started: float):
        self.charged -= job.programs
        self.failures += 1
        now = time.monotonic()
        sig = error_signature(exc)
        if started > self.last_fail_at[model]:
            # A fresh attempt (started after the model's last failure), not another job of the same burst.
            self.fail_streak[model] += 1
            last, same = self.same_error[model]
            self.same_error[model] = (sig, same + 1 if sig == last else 1)
            delay = min(self.cfg.backoff_max, self.cfg.backoff_base * 2 ** (self.fail_streak[model] - 1))
            self.backoff_until[model] = max(self.backoff_until[model], now + delay)
        self.last_fail_at[model] = now
        same = self.same_error[model][1]
        logger.warning('job %s (%s) failed: %s; %s backs off %.0f s (streak %d, same error x%d)', job.job_id,
                       job.adapter.name, sig, model, max(0.0, self.backoff_until[model] - now),
                       self.fail_streak[model], same)
        if self.failures > self.cfg.max_failures:
            self.fatal = RuntimeError(f'{self.failures} failed jobs (max_failures {self.cfg.max_failures}); last: {sig}')
        elif same >= self.cfg.max_identical_failures:
            self.fatal = RuntimeError(f'model {model}: {same} consecutive identical failures, stopping: {sig}')

    def _finish(self, job: Job, results: list[ParentResult]):
        """Commit one job. The results passed Pool.check_results; if anything below raises, the caller stops the run
        without a refund, so the pool and the budget never disagree."""
        model = job.adapter.model
        known = set(self.pool._codes)          # codes already in the pool before this job's children
        added = self.pool.commit(results, writer_model=model, job_id=job.job_id)
        wins = 0
        valid_per_parent, children_per_parent = [], []
        for pr in results:
            parent = self.pool.by_id.get(pr.parent_id)
            pv = parent.get('value') if parent else None
            valid = [c.value for c in pr.children if c.value is not None]
            valid_per_parent.append(len(valid))
            children_per_parent.append(len(pr.children))
            # A child that re-emits code already in the pool (the parent's, or an ancestor's / sibling's shown in
            # the prompt) is a re-grade, not an improvement: its value differs from the original only by noise.
            new = [c.value for c in pr.children if c.value is not None and not (c.code and c.code in known)]
            win = bool(new) and pv is not None and max(new) > float(pv) + self.cfg.eps
            wins += win
            self.sel.record(job.adapter, self.pool.writer.get(pr.parent_id, '?'), win)
        self.completed_programs += job.programs
        self.jobs_done += 1
        self.model_jobs[model] = self.model_jobs.get(model, 0) + 1
        if self.cfg.log_path:
            row = dict(job=job.job_id, adapter=job.adapter.name, model=model, parents=[p['id'] for p in job.parents],
                       writers=job.writers, wins=wins, added=len(added),
                       valid=sum(valid_per_parent), children=sum(children_per_parent),
                       valid_per_parent=valid_per_parent, children_per_parent=children_per_parent, best=self.pool._value(self.pool.best()),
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
        version, internal, gauss = self.sel.rng.getstate()
        atomic_write_json(path, dict(pool=pool, records=self.sel.to_dict(), completed_programs=self.completed_programs,
                                     jobs_done=self.jobs_done, failed_jobs=self.failures, dispatched_seq=self._seq,
                                     model_jobs=self.model_jobs,
                                     budget_programs=self.cfg.budget_programs, saved_unix=time.time(),
                                     selector_rng=[version, list(internal), gauss]))

    @classmethod
    def resume(cls, path: str, selector: TableSelector, expanders, slots, cfg: RunConfig) -> 'MomoRunner':
        """Restart from a checkpoint: jobs in flight at the crash are not in it, so their budget is simply not
        charged (refunded) and their parents carry no pending mark. The selector RNG continues where it stopped."""
        d = json.load(open(path))
        pool = Pool.from_dict(d['pool'])
        selector.load(d['records'])
        if d.get('selector_rng'):
            version, internal, gauss = d['selector_rng']
            selector.rng.setstate((version, tuple(internal), gauss))
        r = cls(pool, selector, expanders, slots, cfg, completed_programs=d['completed_programs'], jobs_done=d['jobs_done'])
        r.failures = d.get('failed_jobs', 0)
        r.model_jobs = dict(d.get('model_jobs') or {})
        # Job ids continue after every id dispatched before the checkpoint (jobs finish out of order, so jobs_done
        # can be below an id already committed to the pool).
        r._seq = max(r._seq, int(d.get('dispatched_seq', 0)))
        return r

    # ------------------------------------------------------------------ main
    async def run(self) -> dict:
        """Run to the budget. However it ends (done, fatal error, cancelled on SIGTERM), unfinished jobs are cancelled
        (refunded: they are not in the checkpoint) and a final checkpoint is written."""
        workers = [asyncio.create_task(self._worker(m)) for m, n in self.slots.items() if m in self.exp for _ in range(n)]
        try:
            await self._dispatcher()
            for m, n in self.slots.items():
                if m in self.exp:
                    for _ in range(n):
                        self.queues[m].put_nowait(None)
            await asyncio.gather(*workers)
        finally:
            for w in workers:
                if not w.done():
                    w.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
            await asyncio.gather(*(e.aclose() for e in self.exp.values() if hasattr(e, 'aclose')),
                                 return_exceptions=True)
            if self.cfg.checkpoint_path:
                try:
                    self.checkpoint()
                except Exception:
                    logger.exception('final checkpoint failed')
        best = self.pool.best()
        return dict(best_value=self.pool._value(best), best_id=best['id'], best_writer=self.pool.writer.get(best['id']),
                    completed_programs=self.completed_programs, failed_jobs=self.failures,
                    jobs_done=self.jobs_done, max_pending_seen=self.max_pending_seen, records=self.sel.to_dict(),
                    table=self.sel.table(),
                    model_jobs=dict(self.model_jobs),
                    model_share={m: n / self.jobs_done for m, n in sorted(self.model_jobs.items())} if self.jobs_done else {})
