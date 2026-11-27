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

MOMO-train (train_every_jobs > 0; off = the behaviour above, unchanged):
    after train_every_jobs jobs DISPATCHED since the last barrier (failed ones included), dispatch stops; the
    barrier waits for every job in flight (after barrier_timeout the rest are cancelled and refunded; refunded
    budget is re-dispatched only after the barrier, i.e. with the new adapters), then every trainable model with
    >= train_min_jobs committed jobs since its last update runs expander.train(job ids, groups) (models in
    parallel); models below the minimum carry their jobs to the next barrier (their adapter did not change, so
    those groups stay on-policy). train_frozen: the same barrier path, updates skipped (the clean control).
    No update at the barrier that ends the budget (nothing would sample from it). Groups are persisted per job
    (groups_dir/<ext id>.pkl) before the commit; the checkpoint holds per model the update index, the expander's
    train state (state / sampler paths) and the committed job ids not yet trained on.
    Each update first checkpoints a train intent (its job ids, expected update index, base state); the checkpoint
    after the update clears it. A run stopped inside train() (lost reply, kill) replays the intent with the SAME
    job ids on --resume before any dispatch (the Inkling shim is idempotent per job_ids; a TPU update restarts from
    the recorded base state). An update the expander reports as skipped (no trainable datum) drops its jobs and
    keeps the adapter.
    Job ids: external ids '<block>:<incarnation>:<job>' (incarnation +1 at every start, persisted at once), so a job
    id is never reused after a hard kill (the in-run counter restarts from the last checkpoint).
"""
from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import os
import pickle
import re
import time
from dataclasses import dataclass, field

from .pool import ParentResult, Pool, atomic_write_json
from .select import Adapter, TableSelector

logger = logging.getLogger(__name__)


# The running job's external id ('<block>:<incarnation>:<job>'), visible inside Expander.expand (set by the worker;
# a retried job is a new dispatch with a new id; the incarnation rises on every start). The Inkling shim keys its
# rollout groups by it.
JOB_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar('momo_job_id', default=None)


class Expander:
    """Generate `children` completions per parent with `adapter`, grade them, return the graded children."""
    trainable = False          # MOMO-train: train() / train_state() / restore_train_state() are implemented

    async def expand(self, adapter: Adapter, parents: list[dict], children: int) -> list[ParentResult]:
        raise NotImplementedError

    async def aclose(self) -> None:
        """Release what the expander holds (e.g. end its ingress phases); called when the run ends."""

    async def train(self, job_ids: list[str], groups: list) -> dict:
        """One RL update on the groups of `job_ids` (external ids); afterwards expand() samples the new adapter.
        Returns metrics (n_groups, n_datums, dropped, seconds, state_path / sampler_path ...)."""
        raise NotImplementedError

    def train_state(self) -> dict:
        """What a resume needs to restore the current adapter (JSON)."""
        return {}

    def restore_train_state(self, state: dict) -> None:
        pass


@dataclass
class Job:
    job_id: str
    adapter: Adapter
    parents: list[dict]
    writers: list[str]
    programs: int
    dispatched_at: float = field(default_factory=time.time)
    aborted: bool = False                # cancelled by the barrier timeout
    task: asyncio.Future | None = None   # the running expand()
    ext: str = ''                        # external id '<block>:<incarnation>:<job>' (JOB_ID, groups, train())


def save_groups(path: str, groups: list) -> None:
    tmp = f'{path}.tmp'
    with open(tmp, 'wb') as f:
        pickle.dump(groups, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def load_groups(path: str) -> list:
    with open(path, 'rb') as f:
        return pickle.load(f)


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
    # MOMO-train (module docstring); train_every_jobs 0 = no barrier
    train_every_jobs: int = 0
    train_min_jobs: int = 2
    barrier_timeout: float | None = None # seconds from the barrier start; then in-flight jobs are cancelled + refunded
    train_frozen: bool = False           # barrier path with updates skipped (control arm)
    groups_dir: str | None = None        # per-job trajectory groups; None = kept in memory (lost on restart)
    job_prefix: str = ''                 # external job ids '<prefix>:<job>' (JOB_ID, train())
    updates_path: str | None = None      # jsonl, one row per update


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
        # MOMO-train
        self.trainable = sorted(m for m, e in expanders.items() if getattr(e, 'trainable', False)) \
            if cfg.train_every_jobs else []
        self.train = {m: dict(update=0, pending=[], updates=[], state={}) for m in self.trainable}
        self.since_barrier = 0
        self.barriers = 0
        self.inflight: dict[str, Job] = {}
        self.mem_groups: dict[str, list] = {}
        self.incarnation = 1                     # +1 per resume (MOMO-train checkpoints persist it)
        self.barrier_cancelled = 0               # jobs cancelled + refunded by the barrier timeout (not failures)

    def ext_id(self, job_id: str) -> str:
        base = f'{self.incarnation}:{job_id}'
        return f'{self.cfg.job_prefix}:{base}' if self.cfg.job_prefix else base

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

    def _barrier_due(self) -> bool:
        return bool(self.cfg.train_every_jobs) and self.since_barrier >= self.cfg.train_every_jobs

    def _dispatch_one(self) -> bool:
        if self._barrier_due():
            return False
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
        job.ext = self.ext_id(job.job_id)
        self.outstanding += 1
        self.since_barrier += 1
        self.inflight[job.job_id] = job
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
            if self._barrier_due():
                await self._barrier()
                continue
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

    # ------------------------------------------------------------------ barrier (MOMO-train)
    async def _barrier(self):
        """Wait for every job in flight (cancel + refund what is still running after barrier_timeout), then update
        the trainable models that have enough committed jobs, checkpoint, and open the next window."""
        deadline = time.monotonic() + self.cfg.barrier_timeout if self.cfg.barrier_timeout else None
        while self.outstanding:
            if self.fatal:
                raise self.fatal
            self.changed.clear()
            wait = None
            if deadline is not None:
                wait = deadline - time.monotonic()
                if wait <= 0:
                    logger.warning('barrier timeout: cancelling %d jobs in flight (refunded, re-dispatched after '
                                   'the barrier)', len(self.inflight))
                    for job in self.inflight.values():
                        job.aborted = True
                        if job.task is not None:
                            job.task.cancel()
                    deadline = None
                    continue
            try:
                await asyncio.wait_for(self.changed.wait(), wait)
            except asyncio.TimeoutError:
                pass
        if self.fatal:
            raise self.fatal
        self.barriers += 1
        self.since_barrier = 0
        if self._remaining() >= self.cfg.children:      # an update after the last job would never be sampled
            await self._update_models()
        self.checkpoint()

    async def _update_models(self):
        due = [m for m in self.trainable if len(self.train[m]['pending']) >= self.cfg.train_min_jobs]
        carried = {m: len(self.train[m]['pending']) for m in self.trainable if m not in due}
        logger.info('barrier %d: updating %s%s', self.barriers, due or 'no model',
                    f'; carried (< {self.cfg.train_min_jobs} jobs): {carried}' if carried else '')
        await self._run_updates(due, f'barrier {self.barriers}')

    async def _replay_intents(self):
        """--resume: finish the updates a previous incarnation started (train intent in the checkpoint) before any
        job is dispatched, with the same job ids, so no job samples an adapter the trainer has already replaced."""
        todo = [m for m in self.trainable if self.train[m].get('intent')]
        if todo:
            logger.warning('replaying interrupted updates of %s before any dispatch', todo)
            await self._run_updates(todo, 'replay')

    async def _run_updates(self, models: list[str], label: str):
        if not models:
            return
        out = await asyncio.gather(*(self._update(m) for m in models), return_exceptions=True)
        errors = [(m, r) for m, r in zip(models, out) if isinstance(r, BaseException)]
        for m, exc in errors:
            logger.error('update of %s failed: %r', m, exc)
        if errors:
            # Successful updates are checkpointed as each finishes; a failed model keeps its pending jobs and its
            # train intent, so --resume replays the same update before dispatching.
            self.fatal = RuntimeError(f'{label}: update failed for '
                                      + ', '.join(f'{m}: {error_signature(e)}' for m, e in errors))
            raise self.fatal

    async def _update(self, model: str):
        st = self.train[model]
        jobs = list(st['intent']['jobs']) if st.get('intent') else list(st['pending'])
        t0 = time.time()
        if self.cfg.train_frozen:
            info = dict(frozen=True)
        else:
            st['intent'] = dict(jobs=jobs, expected_update=st['update'] + 1, base=dict(st['state']))
            self.checkpoint()          # before train(): a lost reply or a kill replays these job ids on --resume
            groups = []
            for j in jobs:
                groups += (self.mem_groups.get(j, []) if not self.cfg.groups_dir
                           else await asyncio.to_thread(load_groups, self._groups_path(j)))
            info = await self.exp[model].train(jobs, groups) or {}
            info = json.loads(json.dumps(info, default=str))     # goes into the JSON checkpoint
            if info.get('skipped'):
                logger.warning('update of %s skipped (%s): its %d jobs are dropped, the adapter is kept', model,
                               info['skipped'], len(jobs))
            else:
                st['update'] += 1
            st['state'] = self.exp[model].train_state()
        row = dict(model=model, update=st['update'], barrier=self.barriers, jobs=jobs,
                   seconds=round(time.time() - t0, 1), **info)
        row.setdefault('n_groups', None)
        st['updates'].append(row)
        done = set(jobs)
        st['pending'] = [j for j in st['pending'] if j not in done]
        st.pop('intent', None)
        for j in jobs:
            self.mem_groups.pop(j, None)
        self.checkpoint()              # each model's update is durable as soon as it finishes
        if self.cfg.updates_path:
            with open(self.cfg.updates_path, 'a') as f:
                f.write(json.dumps(row, default=str) + '\n')
        logger.info('update %s #%d on %d jobs: %s', model, st['update'], len(jobs),
                    {k: v for k, v in info.items() if k != 'metrics'})

    def _groups_path(self, ext: str) -> str:
        return os.path.join(self.cfg.groups_dir, ext.replace(':', '_') + '.pkl')

    async def _save_groups(self, job: Job, results: list[ParentResult]):
        """Persist the job's trajectory groups BEFORE the commit (a failure here is refunded like a failed job)."""
        if job.adapter.model not in self.train or self.cfg.train_frozen:
            return
        groups = [r.trajectory for r in results if r.trajectory is not None]
        if self.cfg.groups_dir:
            os.makedirs(self.cfg.groups_dir, exist_ok=True)
            await asyncio.to_thread(save_groups, self._groups_path(job.ext), groups)
        else:
            self.mem_groups[job.ext] = groups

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
                    if job.aborted:
                        raise TimeoutError('cancelled at the barrier (barrier_timeout) before it started')
                    token = JOB_ID.set(job.ext)
                    try:
                        job.task = asyncio.ensure_future(
                            self.exp[model].expand(job.adapter, job.parents, self.cfg.children))
                    finally:
                        JOB_ID.reset(token)
                    try:
                        results = await _expand_within(job.task, self.cfg.job_timeout)
                    except asyncio.CancelledError:
                        if not job.aborted or asyncio.current_task().cancelling():
                            raise
                        raise TimeoutError('job exceeded barrier_timeout and was cancelled') from None
                    self.pool.check_results(results, ids)      # nothing is mutated before this passes
                    await self._save_groups(job, results)
                except Exception as exc:   # generation/grading failure, timeout or bad results: refund, re-select later
                    if job.aborted:        # the barrier timeout, not a model failure: no backoff / streak / count
                        self.charged -= job.programs
                        self.barrier_cancelled += 1
                        logger.warning('job %s (%s) cancelled at the barrier and refunded: %s', job.job_id,
                                       job.adapter.name, exc)
                    else:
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
                self.inflight.pop(job.job_id, None)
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
        if model in self.train:
            self.train[model]['pending'].append(job.ext)
        if self.cfg.log_path:
            row = dict(job=job.job_id, adapter=job.adapter.name, model=model, parents=[p['id'] for p in job.parents],
                       writers=job.writers, wins=wins, added=len(added),
                       valid=sum(valid_per_parent), children=sum(children_per_parent),
                       valid_per_parent=valid_per_parent, children_per_parent=children_per_parent, best=self.pool._value(self.pool.best()),
                       seconds=round(time.time() - job.dispatched_at, 1), completed_programs=self.completed_programs)
            if model in self.train:
                row['update'] = self.train[model]['update']      # the adapter version that sampled this job
                row['job_ext'] = job.ext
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
                                     **(dict(train=self.train, barriers=self.barriers, train_frozen=self.cfg.train_frozen,
                                             incarnation=self.incarnation, barrier_cancelled=self.barrier_cancelled)
                                        if self.cfg.train_every_jobs else {}),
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
        if cfg.train_every_jobs:
            r._restore_train(d)
        return r

    def _restore_train(self, d: dict):
        """Per trainable model: update index, adapter state (expander.restore_train_state) and the committed jobs
        not yet trained on (their groups must be on disk). A new window starts: in-flight jobs were refunded."""
        if 'train' not in d:
            raise ValueError('checkpoint has no MOMO-train state (written by a run without a train block)')
        if bool(d.get('train_frozen')) != self.cfg.train_frozen:
            raise ValueError(f"checkpoint train_frozen={d.get('train_frozen')} differs from this run's "
                             f'{self.cfg.train_frozen}')
        saved = d['train']
        lost = sorted(m for m, st in saved.items() if m not in self.train and st.get('update'))
        if lost:
            raise ValueError(f'models {lost} were trained in the checkpoint but are not trainable in this spec')
        self.barriers = int(d.get('barriers', 0))
        self.incarnation = int(d.get('incarnation', 0)) + 1
        self.barrier_cancelled = int(d.get('barrier_cancelled', 0))
        for m, st in saved.items():
            if m not in self.train:
                continue
            self.train[m] = dict(update=int(st['update']), pending=list(st['pending']), updates=list(st['updates']),
                                 state=dict(st.get('state') or {}))
            if st.get('intent'):
                self.train[m]['intent'] = dict(st['intent'])
            if self.train[m]['state']:
                self.exp[m].restore_train_state(self.train[m]['state'])
            if not self.cfg.train_frozen:
                if not self.cfg.groups_dir:
                    logger.warning('%s: %d pending jobs have no saved groups (no groups_dir); dropped', m,
                                   len(st['pending']))
                    self.train[m]['pending'] = []
                    self.train[m].pop('intent', None)
                need = set(self.train[m]['pending']) | set((self.train[m].get('intent') or {}).get('jobs', []))
                missing = sorted(j for j in need if self.cfg.groups_dir and not os.path.exists(self._groups_path(j)))
                if missing:
                    raise ValueError(f'{m}: groups of pending jobs {missing} missing in {self.cfg.groups_dir}')

    # ------------------------------------------------------------------ main
    async def run(self) -> dict:
        """Run to the budget. However it ends (done, fatal error, cancelled on SIGTERM), unfinished jobs are cancelled
        (refunded: they are not in the checkpoint) and a final checkpoint is written."""
        workers = [asyncio.create_task(self._worker(m)) for m, n in self.slots.items() if m in self.exp for _ in range(n)]
        try:
            if self.cfg.train_every_jobs:
                self.checkpoint()                  # persist this incarnation before any job id is handed out
                await self._replay_intents()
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
            for job in list(self.inflight.values()):     # dispatched but never taken by a worker (still queued)
                self.pool.release([p['id'] for p in job.parents])
                self.charged -= job.programs
                self.outstanding -= 1
            self.inflight.clear()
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
                    **(dict(barriers=self.barriers, updates={m: st['updates'] for m, st in self.train.items()},
                            train_frozen=self.cfg.train_frozen, barrier_cancelled=self.barrier_cancelled,
                            incarnation=self.incarnation) if self.cfg.train_every_jobs else {}),
                    model_share={m: n / self.jobs_done for m, n in sorted(self.model_jobs.items())} if self.jobs_done else {})
