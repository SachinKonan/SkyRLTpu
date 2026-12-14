"""Asynchronous MOMO scheduler.

dispatch (whenever outstanding work < max_outstanding and budget is left):
    parents = pool.select(k)            # PUCT (sampler score) + per-state job cap + lineage blocking, at dispatch
    adapter = selector(parent writers)  # Thompson over the model x writer table, then the model's next adapter
    reserve parents; charge budget (len(parents) x children programs); put the job on adapter.model's queue
    fair dispatch: a job for a busy model waits in that model's queue (up to max_waiting_per_model, default 1);
    when the picked model's queue is full, dispatch waits for it rather than giving the job to another model, so
    job shares follow the selector, not model speed; after max_block_seconds (default 600) the pick lapses and the
    selector re-picks among the other models (counted as block_lapses)
worker (one per slot of each model):
    wait out the model's failure backoff, then
    job -> expander[model].expand(adapter, parents, children) within job_timeout -> graded children
    pool.commit, table records (win = best valid child, copies of the parent excluded, beats parent by > eps),
    jobs.jsonl row
    failure (exception or timeout, nothing committed): refund the budget, back off the model, retry later (bounded)
    always: release the parents' pending marks
checkpoint (pool + records + counters + selector RNG) every `checkpoint_every` completed jobs and whenever run()
exits (finished, fatal error, cancellation / SIGTERM); resume refunds whatever was in flight.

MOMO-train (train_every_jobs = K > 0; off = the behaviour above, unchanged), per model, no global barrier:
    every trainable model has a version v (updates applied). expand() samples the model's CURRENT version and the
    expander records which version sampled each job (job_version(ext)). A committed job whose version is still the
    model's current one, while no update of that model runs, joins the model's pending list; any other committed job
    (sampled by an older version, or committed during the update) is stale: its programs count for the search, it is
    never trained on. When a model has K pending jobs (and budget is left to sample the result), its update starts as
    a background task: train(job ids, hooks) (TPU: optim_step on the gradients streamed per graded group, then save
    + commit; Inkling: the shim's /train). While it trains the model KEEPS SAMPLING its old weights; those jobs
    count for the search, never for training. When the new weights are ready to publish (hooks.before_publish) the
    model's queued jobs are held for the short publish and every job of that model still in flight (generating or
    grading) is CANCELLED: budget refunded, parent locks released, not a failure (no backoff, no table record), so
    the loop re-selects. After the publish (hooks.after_publish) held jobs start on v+1, and v+1 jobs count toward
    the next update. train_frozen: the same schedule, updates skipped (the clean control).
    Each update first checkpoints a train intent (its job ids, expected update index, base state); the checkpoint
    after the update clears it. A run stopped inside train() (lost reply, kill) replays the intent with the SAME job
    ids on --resume, in the background (only that model is held until the replay publishes) (the Inkling shim is idempotent per job_ids; a TPU expander restarts from the
    recorded base state on its persisted streamed groups). A failed update stops the run (fatal); an update the
    expander reports as skipped (no trainable datum) drops its jobs and keeps the adapter.
    Job ids: external ids '<block>:<incarnation>:<job>' (incarnation +1 at every start, persisted at once), so a job
    id is never reused after a hard kill (the in-run counter restarts from the last checkpoint).
    (The rules above are the legacy v3/v5 train mode; train_mode 'v6' below replaces them.)

MOMO-train v6 (train_mode 'v6'; async, training never blocks generation, no pause, no hold, no refund at a publish):
    dispatch = the v2 rule: the selector picks among the HEALTHY models (not slot-aware), the job goes on that model's
    queue, and nothing is dispatched while ANY healthy model's queue holds >= max_waiting_per_model jobs (job shares
    follow the selector, never model speed). No blocked pick, no max_block_seconds, no pause_on_update.
    Each trainable model has its own update loop: an update starts when the model is READY, none runs for it and
    budget is left; models update concurrently and dispatch never waits for an update.
    READY, on-prem TPU model (expander.streams_groups): the expander trains per group (backends.TrainableFarmExpander,
    v6): exactly groups_per_update (G) forward_backwards of current-version groups have completed. Its update kills
    the parents still GENERATING on the old weights and restarts them inside their job on the new weights; the job is
    never cancelled or refunded, its children always reach the pool.
    READY, Inkling (the shim trains): the committed current-version jobs hold >= G parent groups with reward spread
    (children values not all equal, None = invalid counts as one value); train() sends those job ids to /train. Inkling
    jobs in flight at its publish finish on the old sampler and are search-only (stale).
    The interrupted-update replay: TPU models need none (resume reloads the last published state and re-streams the
    version's persisted groups, which count toward G, so the update is re-made on the same groups); Inkling keeps the
    train intent + replay of the legacy mode, without the hold (jobs sampled meanwhile are stale).

MOMO v7 (selector = select.TreeAdapterSelector, spec selection.rule 'tree_adapter_ts'; frozen adapters only, no
MOMO-train; everything above is unchanged for the other selectors):
    job = still parents_per_job parent slots x children programs, the budget unit and the COMMIT unit. Each slot
    picks its parent, then draws its adapter from the cells of that parent's tree (per-parent Thompson). The job is
    split by adapter into batches; each batch is one expand(adapter, its parents) on that adapter's expander, all
    batches of a job run concurrently, the job commits when its last batch is back (one jobs.jsonl row, with
    per-parent tree / model / adapter / win lists; `model` and `adapter` are '+'-joined tags when mixed).
    parents (tree_schedule {warmup_steps W, keep_value, keep_gain, phase_b_steps B, parents_per_step S}; absent =
    phase C from the first job):
      A  every tree runs W tree-steps: S parents by the tree's OWN PUCT (Pool.select_tree_step: candidates, rank
         prior, value scale and T of that tree only; one parent per lineage within the step), cut into jobs of
         parents_per_job, all of one tree. A tree's next step is selected only after every job of its previous step
         has COMMITTED (strict; trees run in parallel, so the prefix lasts about (W + B) x the slowest batch).
      cut  when every A job has committed: keep the keep_value trees with the best current value, plus the keep_gain
         trees with the largest warmup gain (best now - best at the start) among the rest (ties: spec tree order).
      B  B more tree-steps for each kept tree, as in A.
      C  Pool.select on the merged pool (v6: elite slot, pending cap, lineage block), to the end of the budget.
    capacity counts PARENTS, not jobs: a model holds at most slots x parents_per_job parents in flight, an adapter at
    most max_parents_per_adapter (default 2 x parents_per_job; each TPU adapter has its own ingress and farms;
    adapter_caps overrides it per adapter: under a MODEL-level ingress any farm serves any of the model's adapters,
    so the default there is the model's whole slots x parents_per_job and only the model cap binds). A
    batch starts as soon as it is dispatched (no per-model queue; max_waiting_per_model and max_block_seconds do not
    apply).
    the draw NEVER looks at capacity or failures: a slot's draw is the best sampled cell over ALL adapters (model and
    adapter shares follow the Thompson posterior only; no load balancing). Capacity and backoff only DELAY: a drawn
    job is fixed (same parents, same adapters, never redrawn or reassigned) and waits in `waiting` until every one
    of its adapters and their models has room and none of its models is in failure backoff; then all its batches
    start. Each dispatch round starts every waiting job that fits now, oldest first, so a job waiting for Inkling
    does not block a later job whose adapters have room. While it waits a job holds its budget, its parents'
    pending marks and (phases A/B) its plan slot. max_outstanding caps waiting + in-flight jobs (v7 specs: ~40), and
    no new job is drawn while no healthy adapter has room at all. jobs.jsonl `wait_seconds` = draw -> dispatch
    (`seconds` = dispatch -> commit).
    failure of a batch (exception, timeout, wrong parents): nothing is refunded or re-selected; the model backs off
    as above and the SAME batch is retried in place (max_failures / max_identical_failures stop the run as above).
    checkpoint: also the cells, the phase, the cut and each tree's step + the parent lists of its current step
    (jobs of that step not yet committed are dispatched again with the same parents on --resume, adapters re-drawn).
    Waiting jobs are NOT persisted: like jobs in flight they are refunded at the stop and drawn again on --resume
    (the only re-draw there is; phases A/B: same parents, phase C: selected again).

MOMO v8, commit 'group' (RunConfig.commit, spec `commit`; default 'job' = everything above, unchanged). v7 selector,
no tree_schedule:
    a job is still the DRAW and BUDGET unit (parents_per_job slots x children, one jobs.jsonl row), but no longer
    the start or the commit unit. The draw is v7's and is final (same parents, same adapters, never redrawn or
    reassigned: no load balancing). Every parent slot then STARTS on its own, as soon as its own adapter and model
    have room and the model is not in backoff (oldest drawn slot first; a job never waits whole for its fullest
    model), while the job's other slots keep waiting with their pending marks and their budget. max_outstanding
    counts jobs with a slot waiting or running. Every slot runs as its own expand (one group; id
    '<job ext>.p<slot>') and COMMITS the moment its children are all graded (_commit_group): Pool.commit of that one result (top-k children, n / T / m /
    tree_T, dedup: unchanged semantics), the selector's win / loss for its (tree, adapter), the parent's pending
    mark released, its room on the adapter / model freed, completed_programs + children. Every later draw (the elite
    slot and PUCT read the live pool) sees it, also draws of jobs that start while this job's slower groups still
    run. A failed slot is retried in place, alone. groups.jsonl gets one row per committed group (job, slot, parent,
    tree, model, adapter, win, child values, the states added, timestamps, t_committed), in commit order: the pool's
    history can be replayed from it. The job's row is written when its last group has committed, with the job-commit
    row's fields plus t_committed per parent (`commit`: 'group').
    v7-train: a group reaches its adapter's training at its OWN commit (TPU: commit_job of the slot's id; Inkling:
    the slot's id joins the pending batches), not at the job's. The current-version rule is unchanged and is
    evaluated at that earlier moment, so fewer groups go stale waiting for a job's slowest group.
    checkpoint: every checkpoint_every x parents_per_job committed groups (and at the stop): groups_done and the
    jobs with some but not all groups committed (per slot: the committed group's record). --resume: committed groups
    stay (pool, selector, budget); such a job comes back first and only its UNCOMMITTED slots are drawn again
    (parents selected from the live pool, one Thompson draw each: exactly what v7 does on --resume for a job that
    had not committed; nothing drawn before the stop is kept for them), under the job's id; jobs with no committed
    group are refunded and drawn again as in v7. A checkpoint of one commit mode is refused by the other.

MOMO v8-fast (commit 'group' only; RunConfig / spec fill_idle, explore_every; both off = v8 above, bit for bit):
    fill_idle (AHC v8: the waiting slots filled with picks of the slowest model, draws stopped, the fast model
    idled). Each model m has a quota W_m of WAITING parent slots (fill_idle_waiting, default slots x
    parents_per_job). Per parent of a drawn job, the allowed models are the healthy ones whose waiting slots (those
    this job already took included) are below W_m; the selector's normal draw is kept if its model is allowed,
    else one more draw over the allowed models' adapters only (TreeAdapterSelector.choose allowed_models). A parent
    with no allowed model: the job is not drawn (nothing reserved or charged; drawn again on the next wake-up). The
    draw gate (_may_draw) is then: some healthy model is below its quota, and running + waiting slots < total
    capacity + sum of the quotas (max_waiting_slots is not used; max_outstanding still bounds open jobs). Outcomes
    go to the selector for the adapter actually used; groups.jsonl `fill_redraw` (jobs.jsonl: per parent) marks a
    redraw. A slot refilled after --resume is drawn the same way.
    explore_every N (AHC b3: every group went to one lineage while the block's winning tree, started lowest, was
    never a parent). Jobs whose id number is a multiple of N (the job sequence continues across --resume) are
    exploration jobs: trees ranked by their parent groups so far (committed, from the checkpoint's tree_groups or
    the selector's raw trials, plus drawn and not yet committed), fewest first, ties in spec tree order rotated by
    one tree per exploration turn; the first up to parents_per_job trees with a selectable state each give one
    parent: the tree's best state by its own PUCT (Pool.scores(tree)) below the pending cap and outside the
    lineages already in the job; its adapter is the tree's OWN adapter '<tree_id>-a12' (no draw, no fill_idle).
    They commit and update the pool and the selector like any group; rows carry `explore`. No tree with a
    selectable state: a normal job. Slots of an exploration job refilled after --resume get normal draws.

MOMO v7-train (train_mode 'v7' with the tree_adapter_ts selector; everything above is unchanged without it):
    the training unit is the ADAPTER, not the model. A trainable model's expander is an AdapterSetExpander: one unit
    expander per adapter (TPU: backends.AdapterTrainExpander, all adapters of a model on ONE trainer; Inkling: one
    HttpTinkerExpander per adapter). self.train / updating / published are keyed by adapter name; the update rules
    are v6's, per adapter:
      groups  an adapter trains only on ITS OWN parent groups, i.e. the parents whose draw picked it, and only once
              their job has COMMITTED (TPU: the unit holds a batch's graded groups until commit_job; a job that never
              commits never reaches the gradient. Inkling: the shim streams at grading time, MOMO counts committed
              batches only).
      update  after groups_per_update (spec train.update_groups, default 16) of its own current-version groups with
              reward spread: TPU = that many forward_backwards done; Inkling = committed batches holding that many.
              Updates of different adapters run concurrently in the runner; a TPU model's adapters serialize their
              trainer steps (optim_step, save + export) on the model's trainer lock.
      publish TPU: the new PEFT tar is fetched from the trainer and uploaded to that adapter's own ingress (the one
              MOMO-gen uses); Inkling: the shim returns the adapter's new sampler_path.
      draws   unchanged: the selector never looks at capacity, failures or training. A drawn batch never waits for
              training: it samples the adapter's CURRENT published version. The only wait is the swap itself (TPU:
              from the drain of that adapter's in-flight generations until its ingress serves the new tar; a parent
              that has not started generating waits and starts on the new version, one still generating after
              drain_timeout is killed and restarted on it; Inkling: none, the sampler path just changes).
      ids     a trainable adapter's batch has the id '<job ext>' ('<job ext>~r<n>' for its n-th retry): JOB_ID inside
              expand, the id the Inkling shim stores, the id in updates.jsonl `jobs`.
      rows    jobs.jsonl: `versions` (per parent: the adapter version that generated its group, None = frozen
              adapter), `batches` (trainable adapter -> batch id), `job_ext`. updates.jsonl: one row per update with
              model, adapter, update, version, n_groups, n_datums, seconds.
      resume  checkpoint `train` holds, per adapter: update count, unit state (version, state / sampler / tar), pending
              batches + spread (Inkling), train intent (Inkling: replayed with the same batch ids). TPU units re-stream
              the version's persisted groups and recover an interrupted publish from their own journal.
"""
from __future__ import annotations

import asyncio
import collections
import contextvars
import json
import logging
import os
import re
import time
from dataclasses import dataclass, field

from .pool import ParentResult, Pool, atomic_write_json
from .select import Adapter, TableSelector, TreeAdapterSelector

logger = logging.getLogger(__name__)


# The running job's external id ('<block>:<incarnation>:<job>'), visible inside Expander.expand (set by the worker;
# a retried job is a new dispatch with a new id; the incarnation rises on every start). The Inkling shim keys its
# rollout groups by it.
JOB_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar('momo_job_id', default=None)
# The job's draw number (Pool.step_base + its sequence number), set with JOB_ID. Read only by a rollout whose env has
# the validate_parents hook (Jane Street v4: the parent State's js_step, the cut-off of its "Already tried" list).
JOB_STEP: contextvars.ContextVar[int | None] = contextvars.ContextVar('momo_job_step', default=None)


class Expander:
    """Generate `children` completions per parent with `adapter`, grade them, return the graded children."""
    trainable = False          # MOMO-train: train() / train_state() / restore_train_state() are implemented

    async def expand(self, adapter: Adapter, parents: list[dict], children: int) -> list[ParentResult]:
        raise NotImplementedError

    async def aclose(self) -> None:
        """Release what the expander holds (e.g. end its ingress phases); called when the run ends."""

    version = 0                # MOMO-train: updates applied to the adapter expand() samples now

    def job_version(self, ext: str) -> int | None:
        """MOMO-train: the version that sampled job `ext` (recorded by expand(); forgotten once read)."""
        return None

    async def train(self, job_ids: list[str]) -> dict:
        """One RL update on the data of `job_ids` (external ids, all sampled by the current version); jobs started
        afterwards sample the new adapter, jobs in flight finish on the old one. Returns metrics (n_groups, n_datums,
        seconds, state_path / sampler_path ...) or {'skipped': reason} (no trainable datum: adapter kept)."""
        raise NotImplementedError

    def train_state(self) -> dict:
        """What a resume needs to restore the current adapter (JSON)."""
        return {}

    def restore_train_state(self, state: dict) -> None:
        pass

    # MOMO-train v6
    streams_groups = False     # the expander collects and trains per group itself (READY = ready()); otherwise the
                               # runner collects the committed jobs (Inkling: the shim trains on their job ids)

    def setup_v6(self, groups_per_update: int, inflight_fb: int, notify, drain_timeout: float = 0.0) -> None:
        """Called once by a v6 runner. notify(): 'maybe READY now' (a streaming expander calls it when its trained-group
        count reaches groups_per_update or its stream failed)."""

    def ready(self) -> bool:
        """Streaming expanders: groups_per_update groups of the current version are trained, or the stream failed
        (train() then raises, which stops the run)."""
        return False

    def v6_stats(self) -> dict:
        """Streaming expanders: counters of the current version (graded, constant, stale, trained, queue_max ...)."""
        return dict(stale=0, queue_max=0)

    # MOMO v7-train (units of an AdapterSetExpander)
    def commit_job(self, ext: str) -> None:
        """The batch `ext` of this adapter belongs to a job that has just committed: its groups may be trained on."""

    def drop_job(self, ext: str) -> None:
        """The batch `ext` failed (it is retried under a new id): forget whatever was kept for it."""


class AdapterSetExpander(Expander):
    """MOMO v7-train: one trainable model = one unit expander per adapter (`units`: adapter name -> Expander with the
    MOMO-train interface). expand() goes to the adapter's unit; the runner trains each unit on its own."""
    trainable = True

    def __init__(self, units: dict[str, Expander]):
        self.units = dict(units)

    def prepare(self):
        """Build the env class once per model spec (science envs connect to Ray) and share it between the units."""
        built: dict[int, object] = {}
        for u in self.units.values():
            if not hasattr(u, 'prepare'):
                continue
            key = id(getattr(u, 'spec', u))
            if key in built and getattr(u, '_env_type', None) is None:
                u._env_type = built[key]
            built[key] = u.prepare()

    async def expand(self, adapter: Adapter, parents: list[dict], children: int) -> list[ParentResult]:
        if adapter.name not in self.units:
            raise ValueError(f'no unit expander for adapter {adapter.name}')
        return await self.units[adapter.name].expand(adapter, parents, children)

    async def aclose(self) -> None:
        await asyncio.gather(*(u.aclose() for u in self.units.values()), return_exceptions=True)


@dataclass
class Job:
    job_id: str
    adapter: Adapter
    parents: list[dict]
    writers: list[str]
    programs: int
    dispatched_at: float = field(default_factory=time.time)
    task: asyncio.Future | None = None   # the running expand()
    superseded: bool = False             # cancelled because its model published new weights (refunded)
    ext: str = ''                        # external id '<block>:<incarnation>:<job>' (JOB_ID, train())
    adapters: list | None = None         # v7: the adapter of each parent slot (adapter is None then)
    phase: str = ''                      # v7: 'A' | 'B' | 'C'
    plan: tuple | None = None            # v7 phases A/B: (tree, index in the tree's current step)
    drawn_at: float = field(default_factory=time.time)   # v7: parents + adapters fixed (dispatched_at: batches started)
    wait_seconds: float = 0.0            # v7: draw -> dispatch (waiting for room / a model's backoff)
    batch_ext: dict = field(default_factory=dict)   # v7-train: trainable adapter name -> its batch's id
    # commit 'group' (MOMO v8): per parent slot, whether its group is committed and that group's record (what the
    # job's row and the checkpoint need of it); None in commit 'job'
    slot_done: list | None = None
    slot_rec: list | None = None
    slot_started: list | None = None     # per slot: wall clock when it started (None while it waits for room)
    slot_drawn: list | None = None       # per slot: wall clock of its draw (a refilled slot: of its re-draw)
    slot_known: list | None = None       # per slot: the pool's code set at its draw (novelty of its children)
    started: bool = False                # its first slot has started (dispatched_at / wait_seconds are set then)
    explore: bool = False                # v8-fast: an exploration job (explore_every)
    slot_redraw: list | None = None      # v8-fast fill_idle: per slot, its adapter is a redraw (its pick's model full)


class _Hooks:
    """Passed to Expander.train. before_publish(): the new weights are ready; hold the model's queued jobs and cancel
    its jobs still running (they sample the old weights). after_publish(): the new version is live; held jobs start
    on it and its jobs count toward the next update."""
    def __init__(self, runner: 'MomoRunner', model: str):
        self.runner, self.model = runner, model

    async def before_publish(self):
        if self.runner.v6:
            return 0      # v6: nothing is held or cancelled (a TPU expander restarts its own generating parents)
        self.runner.open[self.model].clear()
        return await self.runner._supersede(self.model)

    async def after_publish(self):
        self.runner.published[self.model] = True
        self.runner.unpublished_since.pop(self.model, None)
        self.runner.open[self.model].set()
        self.runner._note_pause()          # v5: the last unpublished update has published -> dispatch resumes
        self.runner.changed.set()


@dataclass
class RunConfig:
    budget_programs: int                 # e.g. 39 steps x 512 = 19,968
    parents_per_job: int = 8
    children: int = 32
    eps: float = 0.0                     # win margin on the VALUE scale: the re-grade noise floor (Erdos 1e-9;
                                         # circuit 4e-3 cost ~ 1e-3 in value = 1/(1+cost) at cost ~1)
    max_outstanding: int = 16            # queued + running jobs; keep ~ total slots so parents stay fresh
    max_waiting_per_model: int = 1       # queue depth per model; a pick for a full queue makes dispatch wait (0 = no limit)
    max_block_seconds: float = 600.0     # a pick waits at most this long for its busy model, then the selector re-picks
                                         # among the others (0 = wait forever: strict fairness)
    max_failures: int = 50               # failed jobs (refunded) before the run aborts
    checkpoint_every: int = 4
    checkpoint_path: str | None = None
    log_path: str | None = None          # jsonl, one row per finished job
    job_timeout: float | None = 3 * 3600.0   # one job (generate + grade); a hung job is cancelled and refunded
    backoff_base: float = 30.0           # a model's first wait after a failure; doubles per further failure
    backoff_max: float = 1800.0
    max_identical_failures: int = 8      # consecutive identical failures of one model (a burst counts once) -> abort
    # MOMO-train (module docstring); train_every_jobs = K jobs of a model per update of that model, 0 = off
    train_every_jobs: int = 0
    train_frozen: bool = False           # the same schedule with updates skipped (control arm)
    update_timeout: float | None = 7200.0  # one model's update (train + publish + writeback); then the run stops
    job_prefix: str = ''                 # external job ids '<prefix>:<job>' (JOB_ID, train())
    updates_path: str | None = None      # jsonl, one row per update
    # v5 pause-on-update: from a model's K-th commit until its new weights are live, NO model starts a new job
    # (jobs already running finish; the updating model's queued jobs wait and start on the new weights)
    pause_on_update: bool = False
    pause_deadline: float | None = None  # one pause longer than this stops the run (fail fast); None = no limit
    # fail-fast health: a model whose last `health_zero_valid_jobs` committed jobs all had 0 valid children, or
    # whose valid rate over its last `health_window` jobs is below health_min_valid[model], stops the run
    health_zero_valid_jobs: int = 0      # 0 = off
    health_window: int = 4
    health_min_valid: dict = field(default_factory=dict)
    # MOMO-train mode: 'v3' (legacy: train_every_jobs, v3 publish cancel, v5 pause), 'v6' or 'v7' (per-adapter
    # units under the tree_adapter_ts selector) (module docstring)
    train_mode: str = 'v3'
    groups_per_update: int = 16          # v6 / v7: G trained groups (TPU) / spread groups (Inkling) per update
    dispatch_fallback_seconds: float = 0.0   # v6: after the strict v2 rule blocked this long, free-slot models dispatch
    drain_timeout: float = 0.0           # v6 TPU: > 0 = drain in-flight generations before a publish (then kill leftovers)
    inflight_fb: int = 2                 # v6 TPU: forward_backwards in flight on the trainer
    # MOMO v7 (module docstring)
    tree_schedule: dict | None = None    # {warmup_steps, keep_value, keep_gain, phase_b_steps, parents_per_step}
    max_parents_per_adapter: int = 0     # parents in flight per adapter (0 = 2 x parents_per_job)
    adapter_caps: dict = field(default_factory=dict)   # adapter name -> its own cap (model-level ingress adapters)
    # MOMO v8 (module docstring, "commit 'group'"): 'job' = a job commits when its last group is back (v6 / v7);
    # 'group' = every parent group commits as soon as it is graded. v7 selector without a tree_schedule only.
    commit: str = 'job'
    groups_path: str | None = None       # commit 'group': groups.jsonl, one row per committed group
    # commit 'group' draw gate (in PARENT SLOTS, _may_draw): a new job is drawn only while fewer than this many
    # drawn slots wait for room (so picks are made from a fresh pool) and waiting + running slots stay below the
    # models' total capacity + this. max_outstanding is then only a safety bound on open job records.
    max_waiting_slots: int = 8
    # MOMO v8-fast, commit 'group' only (module docstring): fill_idle = per-model waiting quotas replace
    # max_waiting_slots and a parent's pick for a model at its quota is redrawn among the models below theirs;
    # fill_idle_waiting: model -> its quota in waiting parent slots (absent: slots x parents_per_job)
    fill_idle: bool = False
    fill_idle_waiting: dict = field(default_factory=dict)
    # models whose picks are never redrawn to another model (their slots wait for room / backoff instead): a slow
    # or briefly unavailable model keeps the share the selector gives it (qubit 12-12: Tinker outages sent
    # Inkling's parents to Gemma/Qwen). While such a model's waiting slots are at its fill_idle quota no job is
    # drawn (qubit 12-14: with no bound, all 144 jobs were drawn in 3 h from the early pool and ~730 Inkling slots
    # queued behind them). Empty = v8-fast as before, bit for bit.
    fill_idle_no_redirect: frozenset = frozenset()
    explore_every: int = 0               # every N-th drawn job is a late-bloomer exploration job (0 = off)


def error_signature(exc: BaseException) -> str:
    """Type + message with digits blanked (ports, ids, counts), so 'the same error' survives incidental numbers."""
    return f'{type(exc).__name__}: {re.sub(r"[0-9]+", "#", str(exc))[:200]}'


TREE_SCHEDULE_DEFAULTS = dict(warmup_steps=3, keep_value=3, keep_gain=1, phase_b_steps=2, parents_per_step=16)


def grading_record(results: list[ParentResult]) -> dict:
    """jobs.jsonl: where each parent's children were graded: counts by host class, and the farm / host class of the
    best valid child. {} when no child carries a grading record (older expanders / shims, local grading)."""
    if not any(c.grading for pr in results for c in pr.children):
        return {}
    counts, farms, classes = [], [], []
    for pr in results:
        counts.append(dict(collections.Counter((c.grading.get('grading_host_class') or 'unknown')
                                               for c in pr.children if c.grading)))
        valid = [c for c in pr.children if c.value is not None]
        g = (max(valid, key=lambda c: c.value).grading or {}) if valid else {}
        farms.append(g.get('grading_farm'))
        classes.append(g.get('grading_host_class'))
    return dict(grading_per_parent=counts, best_child_farm=farms, best_child_host_class=classes)


TIMING_KEYS = ('t_dispatch', 't_gen_done', 't_graded')


def timing_record(results: list[ParentResult]) -> dict:
    """jobs.jsonl, logging only: per parent (aligned with `parents`) the wall-clock epoch seconds its group was
    submitted (t_dispatch), its last child finished generating (t_gen_done) and its last grade landed (t_graded),
    plus the job's commit time t_commit. A job commits when its slowest group is graded, so t_commit - t_graded[i]
    is how long parent i's finished group waited (the straggler gap). None where an expander cannot know a time (the
    Inkling shim: no t_gen_done). {} when no result carries timing (fake / older expanders): the row is then exactly
    the earlier one."""
    if not any(getattr(pr, 'timing', None) for pr in results):
        return {}
    def at(pr, key):
        v = (getattr(pr, 'timing', None) or {}).get(key)
        return round(float(v), 3) if isinstance(v, (int, float)) else None
    return dict({key: [at(pr, key) for pr in results] for key in TIMING_KEYS}, t_commit=round(time.time(), 3))


def _has_spread(pr: ParentResult) -> bool:
    """v6 (runner-collected models): the parent's children differ in value (None = invalid is one value), i.e. the
    group is not constant-reward and the shim can train on it."""
    return len({c.value for c in pr.children}) > 1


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
        # Jane Street v4 (set by the CLI from env_type.validate_parents, backends.parent_validator; None = every
        # other problem, nothing changes): callable(parents, step) -> dict(graded, failed=[ids], validation={id:
        # grade}). A draw whose parents lack a validation grade is not dispatched: the dispatcher grades them
        # (_validate_pending) and draws again; a failed rule is no candidate from then on (Pool.validation_failed).
        self.validate_parents = None
        self._unvalidated: list[dict] = []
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
        if cfg.train_mode not in ('v3', 'v6', 'v7'):
            raise ValueError(f'train_mode must be v3, v6 or v7, got {cfg.train_mode!r}')
        self.v7t = cfg.train_mode == 'v7'        # v7-train: the training unit is the adapter
        self.v6 = cfg.train_mode in ('v6', 'v7')  # the v6 update rules (v7-train applies them per adapter)
        self.train_on = bool(cfg.train_every_jobs) or self.v6
        if self.v7t != (self.train_on and isinstance(selector, TreeAdapterSelector)):
            raise ValueError("train_mode 'v7' and the tree_adapter_ts selector go together: that selector runs frozen "
                             "adapters (no train block) or MOMO v7-train")
        if self.v6 and (cfg.train_frozen or cfg.pause_on_update or cfg.groups_per_update < 1 or cfg.inflight_fb < 1):
            raise ValueError('train_mode v6 needs groups_per_update >= 1 and inflight_fb >= 1, and has no frozen '
                             'control or pause_on_update')
        # Training units: unit name -> its expander. v3 / v6: the model. v7-train: the adapter.
        self.unit_exp: dict[str, Expander] = {}
        self.unit_model: dict[str, str] = {}
        if self.v7t:
            for a in selector.adapters:
                e = expanders[a.model]
                if getattr(e, 'trainable', False):
                    units = getattr(e, 'units', None)
                    if units is None or a.name not in units:
                        raise ValueError(f'train_mode v7: trainable model {a.model} needs an AdapterSetExpander with '
                                         f'a unit for adapter {a.name}')
                    self.unit_exp[a.name], self.unit_model[a.name] = units[a.name], a.model
        elif self.train_on:
            self.unit_exp = {m: e for m, e in expanders.items() if getattr(e, 'trainable', False)}
            self.unit_model = {m: m for m in self.unit_exp}
        self.trainable = sorted(self.unit_exp)
        # pending: committed current-version jobs not yet trained; spread (v6, runner-collected models): job -> its
        # parent groups with reward spread; groups: graded parent groups committed (v6 summary)
        self.train = {m: dict(update=0, pending=[], updates=[], state={}, stale=0, spread={}, groups=0)
                      for m in self.trainable}
        if self.v6:
            for m in self.trainable:
                self.unit_exp[m].setup_v6(cfg.groups_per_update, cfg.inflight_fb, lambda m=m: self._maybe_update(m),
                                          drain_timeout=cfg.drain_timeout)
        self.updating: dict[str, asyncio.Task] = {}   # model -> its running update
        self.open = {m: asyncio.Event() for m in self.trainable}   # cleared while the model updates: starts held
        for e in self.open.values():
            e.set()
        self.superseded = 0                      # jobs cancelled + refunded at a publish of their model
        self.published: dict[str, bool] = {}     # model -> its running update has published the new version
        self.blocked: str | None = None          # the selector picked this model while its queue was full
        self.blocked_since = 0.0
        self.block_lapses = 0                    # picks given to another model after max_block_seconds
        self.v2_blocked_since: float | None = None   # v6: the strict v2 rule has blocked dispatch since (monotonic)
        self.fallback_dispatches: dict[str, int] = {}  # v6: jobs dispatched by the fallback, per model
        self.stopping = False
        self.paused_since: float | None = None   # v5: monotonic start of the current pause
        self.unpublished_since: dict[str, float] = {}   # model -> start of its update not yet published (deadline)
        self.pause_seconds = 0.0
        self.pauses = 0
        self.zero_valid = {m: 0 for m in expanders}
        self.recent_valid = {m: collections.deque(maxlen=max(1, cfg.health_window)) for m in expanders}
        self.inflight: dict[str, Job] = {}
        self.incarnation = 1                     # +1 per resume (MOMO-train checkpoints persist it)
        # MOMO v7
        self.v7 = isinstance(selector, TreeAdapterSelector)
        if cfg.tree_schedule is not None and not self.v7:
            raise ValueError('tree_schedule needs the tree_adapter_ts selector')
        self.sched: dict | None = None           # tree-schedule state (checkpointed); None = phase C throughout
        if self.v7 and cfg.tree_schedule is not None:
            ts = dict(TREE_SCHEDULE_DEFAULTS, **cfg.tree_schedule)
            trees = list(dict.fromkeys(selector.tree_owner))        # spec order
            self.sched = dict(cfg=ts, phase='A', kept=None, cut=None, best0={t: pool.tree_best(t) for t in trees},
                              trees={t: dict(step=0, plan=None) for t in trees})
        if self.v7 and min([cfg.max_parents_per_adapter or 2 * cfg.parents_per_job,
                            *cfg.adapter_caps.values()]) < cfg.parents_per_job:
            raise ValueError('max_parents_per_adapter must be >= parents_per_job (all parents of a job may draw one '
                             'adapter; the job could then never be dispatched)')
        self.plan_inflight: set[tuple] = set()   # (tree, index) of the current steps' jobs drawn (waiting or in flight)
        self.waiting: list[Job] = []             # drawn jobs waiting for room on their adapters, oldest first
        self.job_tasks: set[asyncio.Task] = set()
        self.out_model = {m: 0 for m in expanders}                     # parents in flight per model / adapter
        self.out_adapter = {a.name: 0 for a in selector.adapters}
        self.model_parents: dict[str, int] = {}  # committed parents per model / adapter (summary)
        self.adapter_parents: dict[str, int] = {}
        # MOMO v8: per-group commit
        if cfg.commit not in ('job', 'group'):
            raise ValueError(f"commit must be 'job' or 'group', got {cfg.commit!r}")
        self.group = cfg.commit == 'group'
        if self.group and (not self.v7 or cfg.tree_schedule is not None):
            raise ValueError("commit 'group' needs the tree_adapter_ts selector without a tree_schedule (merged pool "
                             'from job 1)')
        self.groups_done = 0                     # committed parent groups (checkpointed)
        self.open_jobs: dict[str, Job] = {}      # jobs with some but not all groups committed (checkpointed)
        self.refill: list[Job] = []              # --resume: such jobs, whose uncommitted slots are drawn again first
        self.wait_slots: list[tuple[Job, int]] = []   # drawn parent slots waiting for room, oldest first
        self.running_slots = 0                   # parent slots started and not back yet
        if self.group and cfg.max_waiting_slots < 1:
            raise ValueError('max_waiting_slots must be >= 1')
        # commit 'group': failures that count toward max_failures. One slot = one expand there, so a single ingress
        # hiccup fails every slot of the model in flight at once: such a burst counts ONCE (self.failures still
        # counts every failed expand, for the summary).
        self.failure_bursts = 0
        self.update_started_at_group: dict[str, int] = {}   # unit -> its committed groups when its last update began
        self.burst_sig: dict[str, str] = {}
        # MOMO v8-fast (module docstring)
        if (cfg.fill_idle or cfg.explore_every) and not self.group:
            raise ValueError("fill_idle and explore_every need commit 'group'")
        if cfg.explore_every < 0:
            raise ValueError('explore_every must be >= 0')
        if cfg.fill_idle:
            q = self._fill_quota()
            if any(int(v) < 1 for v in q.values()) or sum(q.values()) < cfg.parents_per_job:
                raise ValueError(f'fill_idle quotas {q}: each must be >= 1 and together >= parents_per_job (a job '
                                 'could never be drawn)')
        self.own_adapter: dict[str, Adapter] = {}   # explore_every: tree -> its own adapter '<tree_id>-a12'
        if cfg.explore_every:
            for t, owner in selector.tree_owner.items():
                a = selector.by_name.get(f'{t}-a12')
                if a is None or a.model != owner:
                    raise ValueError(f'explore_every: tree {t} (owner {owner}) has no own adapter {t}-a12 of model '
                                     f'{owner}')
                self.own_adapter[t] = a
        self.tree_groups: dict[str, int] = {}    # committed parent groups per tree (explore ranking; checkpointed)

    def ext_id(self, job_id: str) -> str:
        base = f'{self.incarnation}:{job_id}'
        return f'{self.cfg.job_prefix}:{base}' if self.cfg.job_prefix else base

    # ------------------------------------------------------------------ dispatch
    def _job_step(self, job: 'Job') -> int:
        return self.pool.step_base + int(job.job_id[1:])

    def _gate(self, parents: list[dict]) -> list[dict]:
        """parents, or [] (and they are noted for _validate_pending) when validate_parents is on and one of them has
        no validation grade yet. Called before any adapter draw, so a gated draw leaves no trace."""
        if self.validate_parents is None:
            return parents
        todo = [p for p in parents if not p.get('validation')]
        if not todo:
            return parents
        self._unvalidated = todo
        return []

    async def _validate_pending(self) -> None:
        """Grade the validation stretch of the states the last draw wanted (in a thread: the grades go to the farms),
        copy the grades into the pool. The hook raises when a start rule fails (the run stops)."""
        todo = list({p['id']: p for p in self._unvalidated
                     if not p.get('validation') and p['id'] in self.pool.by_id}.values())
        self._unvalidated = []
        if not todo:
            return
        step = self.pool.step_base + self._seq + 1          # the step of the job being drawn
        started = time.monotonic()
        out = await asyncio.to_thread(self.validate_parents, [dict(p) for p in todo], step)
        self.pool.apply_validation(out.get('validation') or {}, out.get('failed') or ())
        missing = [p['id'] for p in todo if p['id'] in self.pool.by_id and not self.pool.by_id[p['id']].get('validation')]
        if missing:
            raise RuntimeError(f'parent validation returned no grade for {missing}')
        logger.info('parent validation (step %d): %d states, %d graded, failed %s, %.0f s', step, len(todo),
                    out.get('graded', 0), list(out.get('failed') or ()), time.monotonic() - started)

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
        if self.v7:
            return self._dispatch_v7(k)
        if self.v6:
            return self._dispatch_v2(k)
        healthy = self._available()
        if not healthy:
            return False
        skip = None                                 # a model whose pick waited too long: re-pick among the others
        if self.blocked is not None:
            if self.blocked not in healthy:
                self.blocked = None                 # it went into backoff or is held: the pick lapses
            elif self.queues[self.blocked].qsize() >= self._queue_cap(self.blocked):
                if not self._block_expired():
                    return False                    # still full: wait (the pick is not given to another model)
                skip, self.blocked = self.blocked, None
                self.block_lapses += 1
                logger.info('pick for %s waited %.0f s: re-picking among the other models', skip,
                            time.monotonic() - self.blocked_since)
        parents = self._gate(self.pool.select(k))
        if not parents:
            return False
        writers = [self.pool.writer.get(p['id'], '?') for p in parents]
        if self.blocked is not None:
            model = self.blocked
            self.blocked = None
        else:
            choices = healthy - {skip} if skip else healthy
            if not choices:
                return False
            model = self.sel.choose_model(writers, allowed_models=choices)
            if self.queues[model].qsize() >= self._queue_cap(model):
                self.blocked = model                # fair: dispatch waits until this model has queue room
                self.blocked_since = time.monotonic()
                return False
        self._enqueue(self.sel.next_adapter(model), parents, writers)
        return True

    def _dispatch_v2(self, k: int) -> bool:
        """v6 (= the v2 rule): the selector picks among the healthy models, whatever their free slots; _room_v2 stops
        dispatch while any healthy model's queue is full. Fallback (dispatch_fallback_seconds > 0): once dispatch has
        been blocked that long by a full queue (a model stuck, e.g. an external sampler queue), the selector picks
        among the healthy models whose queue has room; the strict rule is back as soon as no queue is full."""
        healthy = self._healthy()
        if not healthy:
            return False
        fallback = self._fallback_active()
        allowed = self._with_room(healthy) if fallback else healthy
        if not allowed:
            return False
        parents = self._gate(self.pool.select(k))
        if not parents:
            return False
        writers = [self.pool.writer.get(p['id'], '?') for p in parents]
        adapter = self.sel.choose(writers, allowed_models=allowed)
        if fallback:
            self.fallback_dispatches[adapter.model] = self.fallback_dispatches.get(adapter.model, 0) + 1
            logger.info('fallback dispatch to %s (strict v2 rule blocked %.0f s by a full queue of %s)', adapter.model,
                        time.monotonic() - self.v2_blocked_since, sorted(healthy - allowed))
        self._enqueue(adapter, parents, writers)
        return True

    # ------------------------------------------------------------------ MOMO v7 dispatch
    def _free_v7(self) -> dict[str, int]:
        """Adapter name -> parents it may still take now (its own cap and its model's; models in backoff: none)."""
        ppj = self.cfg.parents_per_job
        cap_a = self.cfg.max_parents_per_adapter or 2 * ppj
        healthy = self._healthy()
        caps = self.cfg.adapter_caps
        return {a.name: max(0, min(caps.get(a.name, cap_a) - self.out_adapter[a.name],
                                   self.slots.get(a.model, 1) * ppj - self.out_model[a.model]))
                if a.model in healthy else 0 for a in self.sel.adapters}

    def _capacity_v7(self) -> int:
        """Parents the healthy models can take now (per model: its free parents, at most its adapters' together)."""
        free, ppj = self._free_v7(), self.cfg.parents_per_job
        total = 0
        for m in self._healthy():
            total += min(self.slots.get(m, 1) * ppj - self.out_model[m],
                         sum(free[a.name] for a in self.sel.adapters if a.model == m))
        return total

    def _advance_phase(self) -> None:
        s = self.sched
        ts = s['cfg']
        if s['phase'] == 'A' and all(st['step'] >= ts['warmup_steps'] for st in s['trees'].values()):
            trees = list(s['trees'])
            best = {t: self.pool.tree_best(t) for t in trees}
            fin = lambda x: x == x and abs(x) != float('inf')
            gain = {t: best[t] - s['best0'][t] if fin(best[t]) and fin(s['best0'][t]) else float('-inf') for t in trees}
            by_value = sorted(trees, key=lambda t: best[t], reverse=True)[:ts['keep_value']]      # stable: spec order
            by_gain = sorted((t for t in trees if t not in by_value), key=lambda t: gain[t],
                             reverse=True)[:ts['keep_gain']]
            s.update(phase='B', kept=by_value + by_gain,
                     cut=dict(by_value=by_value, by_gain=by_gain, best=best, gain=gain, jobs_done=self.jobs_done))
            logger.info('tree schedule: cut after %d jobs: kept by value %s, by gain %s', self.jobs_done, by_value,
                        by_gain)
        if s['phase'] == 'B' and all(s['trees'][t]['step'] >= ts['warmup_steps'] + ts['phase_b_steps']
                                     for t in s['kept']):
            s['phase'] = 'C'
            logger.info('tree schedule: phase C (merged pool) after %d jobs', self.jobs_done)

    def _next_parents_v7(self, k: int) -> tuple[list[dict], str, tuple | None]:
        """The next job's parents: (parents, phase, plan). Phases A/B: the next job, not in flight, of a tree's
        current step; [] while every active tree waits for its step to commit."""
        s = self.sched
        while s is not None and s['phase'] != 'C':
            self._advance_phase()
            if s['phase'] == 'C':
                break
            ts, phase = s['cfg'], s['phase']
            target = ts['warmup_steps'] + (ts['phase_b_steps'] if phase == 'B' else 0)
            skipped = False                # a tree or job with nothing to expand was passed over: look again
            for tree in (list(s['trees']) if phase == 'A' else s['kept']):
                st = s['trees'][tree]
                if st['step'] >= target:
                    continue
                if st['plan'] is None:     # every job of the tree's previous step has committed: select the next
                    jobs = self.pool.select_tree_step(tree, ts['parents_per_step'], self.cfg.parents_per_job)
                    if not jobs:
                        logger.warning('tree schedule: %s has no selectable state, its remaining steps are skipped',
                                       tree)
                        st['step'], skipped = target, True
                        continue
                    st['plan'] = [dict(ids=[p['id'] for p in j], done=False) for j in jobs]
                for i, c in enumerate(st['plan']):
                    if c['done'] or (tree, i) in self.plan_inflight:
                        continue
                    c['ids'] = [x for x in c['ids'] if x in self.pool.by_id          # [:k]: the budget's last job
                                and not self.pool.validation_failed(self.pool.by_id[x])][:k]
                    if c['ids']:
                        return [self.pool.by_id[x] for x in c['ids']], phase, (tree, i)
                    c['done'], skipped = True, True
                self._step_done(tree)
            if not skipped:
                return [], phase, None
        return self.pool.select(k), 'C', None

    def _step_done(self, tree: str) -> None:
        st = self.sched['trees'][tree]
        if st['plan'] is not None and all(c['done'] for c in st['plan']):
            st['step'] += 1
            st['plan'] = None

    def _fits_v7(self, job: Job) -> bool:
        """Every adapter of the job and every model has room for its parents now (a model in backoff has none)."""
        free, ppj = self._free_v7(), self.cfg.parents_per_job
        todo = self._todo(job)
        need_a = collections.Counter(job.adapters[i].name for i in todo)
        need_m = collections.Counter(job.adapters[i].model for i in todo)
        return all(free[n] >= c for n, c in need_a.items()) and \
            all(self.slots.get(m, 1) * ppj - self.out_model[m] >= c for m, c in need_m.items())

    @staticmethod
    def _todo(job: Job) -> list[int]:
        """The job's parent slots still to run: all of them, or (commit 'group') the ones not committed yet."""
        return [i for i in range(len(job.parents)) if job.slot_done is None or not job.slot_done[i]]

    def _start_waiting_v7(self) -> None:
        """Start every waiting job that fits now, oldest first (a job that does not fit never blocks a later one).
        commit 'group': every waiting parent SLOT whose own adapter and model have room now (and whose model is not
        in backoff), oldest first; the other slots of its job keep waiting on their own."""
        if self.group:
            if not self.wait_slots:
                return
            free, ppj = self._free_v7(), self.cfg.parents_per_job
            room_m = {m: self.slots.get(m, 1) * ppj - self.out_model[m] for m in self.exp}
            still = []
            for job, i in self.wait_slots:
                a = job.adapters[i]
                if free[a.name] > 0 and room_m[a.model] > 0:
                    free[a.name] -= 1
                    room_m[a.model] -= 1
                    self._start_slot(job, i)
                else:
                    still.append((job, i))
            self.wait_slots = still
            return
        for job in list(self.waiting):
            if self._fits_v7(job):
                self.waiting.remove(job)
                self._start_v7(job)

    def _dispatch_v7(self, k: int) -> bool:
        """Draw the next job (parents, then one unrestricted Thompson draw per parent) and queue it; it starts at
        once when its adapters have room, else it waits as drawn (module docstring)."""
        if self._capacity_v7() <= 0:           # nothing could start anyway: do not select parents early
            return False
        if self.refill:                        # commit 'group', after --resume: finish the partial jobs first
            return self._refill_v7()
        explore = bool(self.cfg.explore_every) and (self._seq + 1) % self.cfg.explore_every == 0
        parents = self._explore_parents(k) if explore else []
        if parents and not self._gate(parents):
            return False                       # (validate_parents: grade the picks first, then draw again)
        redraw = None
        if parents:                            # v8-fast exploration job: each tree's own adapter, no draw
            phase, plan = 'C', None
            adapters = [self.own_adapter[self.pool.tree[p['id']]] for p in parents]
        else:
            explore = False                    # (no tree has a selectable state: a normal job)
            parents, phase, plan = self._next_parents_v7(k)
            parents = self._gate(parents)
            if not parents:
                return False
            if self.cfg.fill_idle:
                drawn = self._draw_fill_idle(parents)
                if drawn is None:
                    return False               # no model has waiting room for all its parents: nothing drawn
                adapters, redraw = drawn
            else:
                adapters = [self.sel.choose(self.pool.tree.get(p['id'], '?')) for p in parents]
        self.pool.reserve([p['id'] for p in parents])
        self.max_pending_seen = max(self.max_pending_seen, max(self.pool.pending.values()))
        programs = len(parents) * self.cfg.children
        self.charged += programs
        self._seq += 1
        job = Job(f'j{self._seq:05d}', None, parents, [self.pool.writer.get(p['id'], '?') for p in parents], programs,
                  adapters=adapters, phase=phase, plan=plan, explore=explore,
                  slot_redraw=redraw or ([False] * len(parents) if self.cfg.fill_idle else None))
        if explore:
            logger.info('explore %s: %s', job.job_id, [a.name for a in adapters])
        if self.group:
            job.slot_done, job.slot_rec = [False] * len(parents), [None] * len(parents)
            job.slot_started = [None] * len(parents)
            known = frozenset(self.pool._codes)        # one snapshot for the job's slots (they are drawn together)
            job.slot_drawn, job.slot_known = [job.drawn_at] * len(parents), [known] * len(parents)
        job.ext = self.ext_id(job.job_id)
        self.outstanding += 1
        self.inflight[job.job_id] = job
        if plan:
            self.plan_inflight.add(plan)
        if self.group:                         # every slot starts on its own, as soon as its adapter has room
            self.wait_slots += [(job, i) for i in range(len(parents))]
            self._start_waiting_v7()
            return True
        self.waiting.append(job)
        self._start_waiting_v7()
        if job in self.waiting:
            logger.info('drawn %s phase %s%s: %s waits for room (%d waiting)', job.job_id, phase,
                        f' tree {plan[0]}' if plan else '', dict(collections.Counter(a.name for a in adapters)),
                        len(self.waiting))
        return True

    def _refill_v7(self) -> bool:
        """commit 'group', --resume: the oldest job that stopped with some groups committed gets its uncommitted
        slots drawn again (parents selected from the live pool, one Thompson draw each: what v7 does on --resume
        for every job that had not committed) and is queued like a new job. Its committed groups are not touched."""
        job = self.refill[0]
        need = self._todo(job)
        # the job's lineage rule (one parent per lineage within a job) also holds against the groups it has already
        # committed: their parents, those parents' ancestors and every descendant (their new children included)
        blocked: set[str] = set()
        for i in range(len(job.parents)):
            if job.slot_done[i]:
                kept = self.pool.by_id.get(job.parents[i]['id'])
                blocked |= self.pool.blocks(kept) if kept is not None else {job.parents[i]['id']}
        parents = self._gate(self.pool.select(len(need), blocked=blocked))
        if len(parents) < len(need):
            return False                       # not enough selectable parents right now: wait, as for a new job
        if self.cfg.fill_idle:
            drawn = self._draw_fill_idle(parents)
            if drawn is None:
                return False                   # no waiting room for all of them yet: wait
            adapters, redraw = drawn
        else:
            adapters = [self.sel.choose(self.pool.tree.get(p['id'], '?')) for p in parents]
        for n, (i, p) in enumerate(zip(need, parents)):
            job.parents[i], job.writers[i] = p, self.pool.writer.get(p['id'], '?')
            job.adapters[i] = adapters[n]
            if self.cfg.fill_idle:
                job.slot_redraw[i] = redraw[n]
        self.refill.pop(0)
        self.pool.reserve([p['id'] for p in parents])
        self.max_pending_seen = max(self.max_pending_seen, max(self.pool.pending.values()))
        self.charged += len(need) * self.cfg.children
        job.programs = len(job.parents) * self.cfg.children
        job.ext, job.drawn_at = self.ext_id(job.job_id), time.time()
        job.started = False
        known = frozenset(self.pool._codes)
        for i in need:
            job.slot_started[i] = None
            job.slot_drawn[i], job.slot_known[i] = job.drawn_at, known
        self.outstanding += 1
        self.inflight[job.job_id] = job
        self.wait_slots += [(job, i) for i in need]
        logger.info('resume %s: %d of its %d groups are committed, %d drawn again', job.job_id,
                    len(job.parents) - len(need), len(job.parents), len(need))
        self._start_waiting_v7()
        return True

    # ------------------------------------------------------------------ MOMO v8-fast: fill_idle, explore_every
    def _fill_quota(self) -> dict[str, int]:
        """fill_idle: model -> its quota of waiting parent slots (fill_idle_waiting, else slots x parents_per_job)."""
        ppj = self.cfg.parents_per_job
        return {m: int(self.cfg.fill_idle_waiting.get(m, self.slots.get(m, 1) * ppj)) for m in self.exp}

    def _waiting_by_model(self) -> collections.Counter:
        return collections.Counter(job.adapters[i].model for job, i in self.wait_slots)

    def _draw_fill_idle(self, parents: list[dict]) -> tuple[list[Adapter], list[bool]] | None:
        """fill_idle: per parent, the selector's normal draw; when its model is not allowed (in backoff, or its
        waiting slots, counting the ones this job already took, are at its quota) one more draw restricted to the
        allowed models' adapters. None (nothing reserved or charged) when some parent has no allowed model.
        fill_idle_no_redirect: a listed model's pick is never redrawn (not in backoff, not at quota); when its waiting
        slots are already at its quota the job is not drawn now (None), so draws follow that model's own pace instead
        of piling its picks up behind the other models' free capacity."""
        quota, waiting, healthy = self._fill_quota(), self._waiting_by_model(), self._healthy()
        adapters, redraw = [], []
        for p in parents:
            tree = self.pool.tree.get(p['id'], '?')
            allowed = {m for m in healthy if waiting[m] < quota[m]}
            keep = self.cfg.fill_idle_no_redirect
            if not allowed and not keep:
                return None
            a = self.sel.choose(tree)
            again = False
            if a.model in keep:                    # a no-redirect model's pick is never redrawn to another model:
                if waiting[a.model] >= quota[a.model]:     # with its waiting slots full the job is not drawn now
                    return None                    # (drawn again later, from the live pool): draws keep its pace
            else:                                  # (backoff alone does not hold it: its picks wait out an outage)
                if not allowed:
                    return None
                again = a.model not in allowed
                if again:
                    a = self.sel.choose(tree, allowed_models=allowed)
            waiting[a.model] += 1
            adapters.append(a)
            redraw.append(again)
        return adapters, redraw

    def _explore_parents(self, k: int) -> list[dict]:
        """explore_every: one parent per tree for up to k trees, least expanded first (committed + drawn-but-not-
        committed parent groups of the tree's lineage; ties in spec tree order, rotated by one tree per explore
        turn): the tree's best state by its OWN PUCT that is below the pending cap and outside the lineages already
        taken by this job. Trees with no such state are passed over. [] = no tree has one."""
        trees = list(self.sel.tree_owner)
        drawn = collections.Counter(self.pool.tree.get(job.parents[i]['id'], '?')
                                    for job in self.inflight.values() for i in self._todo(job))
        turn = self._seq // self.cfg.explore_every
        order = trees[turn % len(trees):] + trees[:turn % len(trees)]
        order.sort(key=lambda t: self.tree_groups.get(t, 0) + drawn[t])          # stable: the rotated order breaks ties
        picked, blocked = [], set()
        for t in order:
            if len(picked) >= k:
                break
            for _, _, s in self.pool.scores(t):
                if s['id'] in blocked or self.pool.pending.get(s['id'], 0) >= self.pool.pending_cap:
                    continue
                picked.append(s)
                blocked |= self.pool.blocks(s)
                break
        return picked

    def _start_slot(self, job: Job, i: int) -> None:
        """commit 'group': start ONE parent slot of a drawn job (its adapter and model have room)."""
        a = job.adapters[i]
        self.out_adapter[a.name] += 1
        self.out_model[a.model] += 1
        self.running_slots += 1
        now = time.time()
        if not getattr(job, 'started', False):
            job.started, job.dispatched_at, job.wait_seconds = True, now, now - job.drawn_at
        job.slot_started[i] = now
        task = asyncio.create_task(self._slot_group(job, i), name=f'momo-{job.job_id}.p{i}')
        self.job_tasks.add(task)
        task.add_done_callback(self.job_tasks.discard)

    def _start_v7(self, job: Job) -> None:
        todo = self._todo(job)
        for i in todo:
            self.out_adapter[job.adapters[i].name] += 1
            self.out_model[job.adapters[i].model] += 1
        job.dispatched_at = time.time()
        job.wait_seconds = job.dispatched_at - job.drawn_at
        logger.info('dispatch %s phase %s%s after %.0f s: %s', job.job_id, job.phase,
                    f' tree {job.plan[0]}' if job.plan else '', job.wait_seconds,
                    dict(collections.Counter(job.adapters[i].name for i in todo)))
        task = asyncio.create_task(self._job_v7(job), name=f'momo-{job.job_id}')
        self.job_tasks.add(task)
        task.add_done_callback(self.job_tasks.discard)

    async def _job_v7(self, job: Job):
        ids = [p['id'] for p in job.parents]
        batches: dict[str, list[dict]] = {}
        for p, a in zip(job.parents, job.adapters):
            batches.setdefault(a.name, []).append(p)
        tasks = [asyncio.ensure_future(self._batch_v7(job, self.sel.by_name[name], ps)) for name, ps in batches.items()]
        try:
            try:
                parts = await asyncio.gather(*tasks)
            except asyncio.CancelledError:
                raise
            except Exception as exc:       # a batch gave up because the run is stopping (fatal is set)
                logger.warning('job %s not committed: %s', job.job_id, exc)
                return
            try:
                results = [pr for part in parts for pr in part]
                self.pool.check_results(results, ids)
                self._finish_v7(job, results)
            except Exception as exc:
                # v7 never refunds a job: its batches succeeded, so this is a bookkeeping failure -> stop the run.
                logger.exception('job %s: bookkeeping failed', job.job_id)
                if not self.fatal:
                    self.fatal = RuntimeError(f'job {job.job_id}: results could not be committed: {exc!r}')
        finally:
            for t in tasks:
                if not t.done():
                    t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            for a in job.adapters:
                self.out_adapter[a.name] -= 1
                self.out_model[a.model] -= 1
            self.pool.release(ids)
            if self.inflight.pop(job.job_id, None) is not None:
                self.outstanding -= 1
            self.plan_inflight.discard(job.plan)
            self.changed.set()

    async def _batch_v7(self, job: Job, adapter: Adapter, parents: list[dict], slot: int | None = None,
                        ids: dict | None = None) -> list[ParentResult]:
        """One adapter's parents of a job: expand, retried in place after the model's backoff until it succeeds or
        the run stops. commit 'group': one parent slot (`slot`), with its own id '<job ext>.p<slot>' (the id of
        the attempt that succeeded is left in ids[slot])."""
        model = adapter.model
        unit = self.unit_exp.get(adapter.name) if self.v7t else None
        attempt = 0
        while True:
            wait = self.backoff_until[model] - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
            if self.fatal:
                raise RuntimeError(f'batch {adapter.name} dropped: the run is stopping')
            started = time.monotonic()
            # v7-train: a retried batch of a trainable adapter gets a new id (the failed attempt's groups may sit in
            # the Inkling shim's store under the old one)
            base = job.ext if slot is None else f'{job.ext}.p{slot}'
            bid = f'{base}~r{attempt}' if unit is not None and attempt else base
            try:
                token, step_token = JOB_ID.set(bid), JOB_STEP.set(self._job_step(job))
                try:
                    task = asyncio.ensure_future(self.exp[model].expand(adapter, parents, self.cfg.children))
                finally:
                    JOB_ID.reset(token)
                    JOB_STEP.reset(step_token)
                results = await _expand_within(task, self.cfg.job_timeout)
                self.pool.check_results(results, [p['id'] for p in parents])
                if slot is not None:
                    # commit 'group': a group is charged `children` programs and adds that many visits, so it must
                    # hold exactly that many children (invalid ones included); anything else is a failed attempt
                    short = [(pr.parent_id, len(pr.children)) for pr in results
                             if len(pr.children) != self.cfg.children]
                    if short:
                        raise ValueError(f'group result has {short[0][1]} children for parent {short[0][0]}, '
                                         f'expected {self.cfg.children}')
            except Exception as exc:
                if unit is not None:
                    unit.job_version(bid)          # forget the attempt
                    unit.drop_job(bid)
                attempt += 1
                self._failed(job, model, exc, started, refund=False, name=adapter.name)
                self.changed.set()
                continue
            self.fail_streak[model], self.same_error[model] = 0, ('', 0)
            if slot is not None:
                ids[slot] = bid
            elif unit is not None:
                job.batch_ext[adapter.name] = bid
            return results

    # ------------------------------------------------------------------ MOMO v8: commit 'group'
    async def _slot_group(self, job: Job, i: int) -> None:
        """commit 'group': one parent slot of a job, started on its own (_start_slot): expand (retried in place),
        then commit at once (_commit_group). The slot that commits last writes the job's row."""
        ids: dict = {}
        try:
            try:
                results = await self._batch_v7(job, job.adapters[i], [job.parents[i]], slot=i, ids=ids)
            except asyncio.CancelledError:
                raise
            except Exception as exc:       # the slot gave up because the run is stopping (fatal is set)
                logger.warning('job %s group %d not committed: %s', job.job_id, i, exc)
                return
            try:                           # (no await from here to the end)
                self._commit_group(job, i, results[0], ids[i])
                if all(job.slot_done):
                    self._finish_job_group(job)
                    if self.inflight.pop(job.job_id, None) is not None:
                        self.outstanding -= 1
            except Exception as exc:
                # the group was graded, so this is a bookkeeping failure -> stop the run (nothing is refunded)
                logger.exception('job %s group %d: bookkeeping failed', job.job_id, i)
                if not self.fatal:
                    self.fatal = RuntimeError(f'job {job.job_id} group {i}: results could not be committed: {exc!r}')
        finally:
            self.running_slots -= 1
            if not job.slot_done[i]:       # (a committed group gave its room and its parent's mark back at once)
                self.out_adapter[job.adapters[i].name] -= 1
                self.out_model[job.adapters[i].model] -= 1
                self.pool.release([job.parents[i]['id']])
            self.changed.set()

    def _commit_group(self, job: Job, i: int, pr: ParentResult, bid: str) -> None:
        """Commit ONE parent group (its children are all graded): pool (Pool.commit of this one result: top-k
        children, n / T / m / tree_T, dedup), the selector's win / loss for (tree, adapter), the parent's pending
        mark and the group's room. From here on every draw sees it."""
        a, parent = job.adapters[i], job.parents[i]
        pid = parent['id']
        self.pool.check_results([pr], [pid])
        # Novelty against the pool's codes as of this slot's DRAW (not of this commit): two groups that find the
        # same new program both win, as two parents of one job did under commit 'job'; a group is not a loss because
        # a faster group committed the same code a moment earlier. The pool itself still keeps one copy (dedup).
        known = job.slot_known[i] if job.slot_known and job.slot_known[i] is not None else set(self.pool._codes)
        pv = parent.get('value')
        tree = self.pool.tree.get(pid, '?')
        added = self.pool.commit([pr], writer_model=a.model, job_id=job.job_id)
        valid = [c.value for c in pr.children if c.value is not None]
        new = [c.value for c in pr.children if c.value is not None and not (c.code and c.code in known)]
        win = bool(new) and pv is not None and max(new) > float(pv) + self.cfg.eps
        self.sel.record(tree, a, win)
        self.tree_groups[tree] = self.tree_groups.get(tree, 0) + 1
        self.model_parents[a.model] = self.model_parents.get(a.model, 0) + 1
        self.adapter_parents[a.name] = self.adapter_parents.get(a.name, 0) + 1
        self.completed_programs += self.cfg.children
        self.groups_done += 1
        version, touched = self._commit_train_group(a, pr, bid)
        now = time.time()
        timing = getattr(pr, 'timing', None) or {}
        stamp = lambda key: round(float(timing[key]), 3) if isinstance(timing.get(key), (int, float)) else None
        started = job.slot_started[i]
        drawn = job.slot_drawn[i] if job.slot_drawn and job.slot_drawn[i] else job.drawn_at
        rec = dict(parent=pid, tree=tree, model=a.model, adapter=a.name, writer=job.writers[i], win=int(win),
                   t_drawn=round(drawn, 3), t_started=round(started, 3) if started else None,
                   # how long the drawn slot waited for room (the age of its pick when it started), and how deep the
                   # parent sits in its lineage (number of ancestors)
                   start_wait_seconds=round(started - drawn, 3) if started else None,
                   parent_depth=len(parent.get('parents') or []),
                   valid=len(valid), children=len(pr.children), added=len(added), version=version,
                   batch=bid if a.name in self.train else None, grading=grading_record([pr]),
                   **{key: stamp(key) for key in TIMING_KEYS}, t_committed=round(now, 3))
        if self.cfg.fill_idle:
            rec['fill_redraw'] = bool(job.slot_redraw[i])
        if self.cfg.explore_every:
            rec['explore'] = job.explore
        job.slot_rec[i], job.slot_done[i] = rec, True
        self.open_jobs[job.job_id] = job
        self.pool.release([pid])
        self.out_adapter[a.name] -= 1
        self.out_model[a.model] -= 1
        if self.cfg.groups_path:
            row = dict(group=self.groups_done, job=job.job_id, slot=i, **{k: v for k, v in rec.items() if k != 'grading'},
                       parent_value=float(pv) if pv is not None else None,
                       child_values=[c.value for c in pr.children],
                       added_states=[[s['id'], s['value']] for s in added], best=self.pool._value(self.pool.best()),
                       best_depth=len(self.pool.best().get('parents') or []),
                       completed_programs=self.completed_programs, job_ext=job.ext, **rec['grading'])
            with open(self.cfg.groups_path, 'a') as f:
                f.write(json.dumps(row) + '\n')
        every = self.cfg.checkpoint_every * self.cfg.parents_per_job
        if self.cfg.checkpoint_path and self.groups_done % every == 0:
            self.checkpoint()
        for name in touched:
            self._maybe_update(name)
        self.changed.set()

    def _commit_train_group(self, a: Adapter, pr: ParentResult, bid: str) -> tuple[int | None, list[str]]:
        """v7-train, at a group's commit (_commit_train_v7 for one group): the adapter that generated it may train
        on it now. Returns (the adapter version that generated it, None = frozen adapter; the units touched)."""
        if a.name not in self.train:
            return None, []
        st, unit = self.train[a.name], self.unit_exp[a.name]
        st['groups'] = st.get('groups', 0) + 1
        v = unit.job_version(bid)
        if unit.streams_groups:            # TPU: the unit held the graded group; it drops an older version's itself
            unit.commit_job(bid)
            return getattr(pr, 'v6_version', v), [a.name]
        if v is not None and v == unit.version and (a.name not in self.updating or self.published.get(a.name)):
            st['pending'].append(bid)
            st['spread'][bid] = int(_has_spread(pr))
        else:
            st['stale'] = st.get('stale', 0) + 1
        return v, [a.name]

    def _finish_job_group(self, job: Job) -> None:
        """commit 'group': the job's last group has committed. Its jobs.jsonl row (the job-commit row's fields, from
        the groups' records) and the per-job counters; the pool and the selector already have every group."""
        recs = job.slot_rec
        self.open_jobs.pop(job.job_id, None)
        self.jobs_done += 1
        models = sorted({r['model'] for r in recs})
        tag = '+'.join(models)
        self.model_jobs[tag] = self.model_jobs.get(tag, 0) + 1
        for m in models:
            self._health(m, sum(r['valid'] for r in recs if r['model'] == m),
                         sum(r['children'] for r in recs if r['model'] == m))
        if not self.cfg.log_path:
            return
        now = time.time()
        row = dict(job=job.job_id, adapter='+'.join(sorted({r['adapter'] for r in recs})), model=tag,
                   parents=[r['parent'] for r in recs], writers=[r['writer'] for r in recs],
                   wins=sum(r['win'] for r in recs), added=sum(r['added'] for r in recs),
                   valid=sum(r['valid'] for r in recs), children=sum(r['children'] for r in recs),
                   valid_per_parent=[r['valid'] for r in recs], children_per_parent=[r['children'] for r in recs],
                   best=self.pool._value(self.pool.best()), seconds=round(now - job.dispatched_at, 1),
                   completed_programs=self.completed_programs, wait_seconds=round(job.wait_seconds, 1),
                   phase=job.phase, tree=None, tree_step=None, trees=[r['tree'] for r in recs],
                   models=[r['model'] for r in recs], adapters=[r['adapter'] for r in recs],
                   win_per_parent=[r['win'] for r in recs], commit='group')
        if self.cfg.fill_idle:
            row['fill_redraw'] = [bool(r.get('fill_redraw')) for r in recs]
        if self.cfg.explore_every:
            row['explore'] = any(r.get('explore') for r in recs)
        if any(r['grading'] for r in recs):
            g = [r['grading'] or {} for r in recs]
            row.update(grading_per_parent=[(x.get('grading_per_parent') or [{}])[0] for x in g],
                       best_child_farm=[(x.get('best_child_farm') or [None])[0] for x in g],
                       best_child_host_class=[(x.get('best_child_host_class') or [None])[0] for x in g])
        if any(r.get(key) is not None for r in recs for key in TIMING_KEYS):
            row.update({key: [r.get(key) for r in recs] for key in TIMING_KEYS})
        row.update(t_started=[r.get('t_started') for r in recs], t_committed=[r['t_committed'] for r in recs],
                   t_commit=round(now, 3))
        if self.v7t:
            row.update(versions=[r['version'] for r in recs], batch_ids=[r['batch'] for r in recs], job_ext=job.ext)
        with open(self.cfg.log_path, 'a') as f:
            f.write(json.dumps(row) + '\n')

    def _finish_v7(self, job: Job, results: list[ParentResult]):
        """Commit one v7 job (all its batches are back and passed Pool.check_results)."""
        by = {pr.parent_id: pr for pr in results}
        results = [by[p['id']] for p in job.parents]
        known = set(self.pool._codes)
        added = self.pool.commit(results, writer_model={p['id']: a.model for p, a in zip(job.parents, job.adapters)},
                                 job_id=job.job_id)
        trees, win_per_parent, valid_per_parent, children_per_parent = [], [], [], []
        per_model: dict[str, list[int]] = {}
        for pr, a in zip(results, job.adapters):
            parent = self.pool.by_id.get(pr.parent_id)
            pv = parent.get('value') if parent else None
            tree = self.pool.tree.get(pr.parent_id, '?')
            valid = [c.value for c in pr.children if c.value is not None]
            new = [c.value for c in pr.children if c.value is not None and not (c.code and c.code in known)]
            win = bool(new) and pv is not None and max(new) > float(pv) + self.cfg.eps
            self.sel.record(tree, a, win)
            trees.append(tree); win_per_parent.append(int(win))
            valid_per_parent.append(len(valid)); children_per_parent.append(len(pr.children))
            pm = per_model.setdefault(a.model, [0, 0])
            pm[0] += len(valid); pm[1] += len(pr.children)
            self.model_parents[a.model] = self.model_parents.get(a.model, 0) + 1
            self.adapter_parents[a.name] = self.adapter_parents.get(a.name, 0) + 1
        self.completed_programs += job.programs
        self.jobs_done += 1
        models = sorted({a.model for a in job.adapters})
        tag = '+'.join(models)
        self.model_jobs[tag] = self.model_jobs.get(tag, 0) + 1
        for m, (v, c) in per_model.items():
            self._health(m, v, c)
        versions, touched = self._commit_train_v7(job, results) if self.v7t else (None, [])
        tree_step = None
        if job.plan:
            tree, i = job.plan
            st = self.sched['trees'][tree]
            tree_step = st['step'] + 1         # the tree-step this job belongs to (1 = the first after the start tree)
            if st['plan'] is not None and i < len(st['plan']):
                st['plan'][i]['done'] = True
            self._step_done(tree)
        if self.cfg.log_path:
            row = dict(job=job.job_id, adapter='+'.join(sorted({a.name for a in job.adapters})), model=tag,
                       parents=[p['id'] for p in job.parents], writers=job.writers, wins=sum(win_per_parent),
                       added=len(added), valid=sum(valid_per_parent), children=sum(children_per_parent),
                       valid_per_parent=valid_per_parent, children_per_parent=children_per_parent,
                       best=self.pool._value(self.pool.best()),
                       seconds=round(time.time() - job.dispatched_at, 1), completed_programs=self.completed_programs,
                       wait_seconds=round(job.wait_seconds, 1), phase=job.phase, tree=job.plan[0] if job.plan else None,
                       tree_step=tree_step,
                       trees=trees, models=[a.model for a in job.adapters], adapters=[a.name for a in job.adapters],
                       win_per_parent=win_per_parent, **grading_record(results), **timing_record(results))
            if versions is not None:           # v7-train: off-policy accounting
                row.update(versions=versions, batches=dict(job.batch_ext), job_ext=job.ext)
            with open(self.cfg.log_path, 'a') as f:
                f.write(json.dumps(row) + '\n')
        if self.cfg.checkpoint_path and self.jobs_done % self.cfg.checkpoint_every == 0:
            self.checkpoint()
        for name in touched:
            self._maybe_update(name)

    def _commit_train_v7(self, job: Job, results: list[ParentResult]) -> tuple[list, list[str]]:
        """v7-train, at a job's commit: hand each trainable adapter ITS OWN parent groups of the job. Returns (per
        parent: the adapter version that generated its group, None for a frozen adapter; the units touched)."""
        versions: list = [None] * len(results)
        slots: dict[str, list[int]] = {}
        for i, a in enumerate(job.adapters):
            if a.name in self.train:
                slots.setdefault(a.name, []).append(i)
        for name, idx in slots.items():
            st, unit, bid = self.train[name], self.unit_exp[name], job.batch_ext.get(name, job.ext)
            st['groups'] = st.get('groups', 0) + len(idx)
            v = unit.job_version(bid)
            if unit.streams_groups:
                # TPU: the unit kept the batch's graded groups; now that the job is in the pool they may be trained
                # on (the unit drops the ones an older version generated).
                for i in idx:
                    versions[i] = getattr(results[i], 'v6_version', v)
                unit.commit_job(bid)
                continue
            for i in idx:
                versions[i] = v
            # Inkling (the shim trains): current = sampled by the version the unit serves now, and not committed
            # while that version is being replaced (as in v6, per adapter)
            if v is not None and v == unit.version and (name not in self.updating or self.published.get(name)):
                st['pending'].append(bid)
                st['spread'][bid] = sum(1 for i in idx if _has_spread(results[i]))
            else:
                st['stale'] = st.get('stale', 0) + 1
        return versions, list(slots)

    def _with_room(self, models: set[str]) -> set[str]:
        lim = self.cfg.max_waiting_per_model
        return {m for m in models if not lim or self.queues[m].qsize() < lim}

    def _strict_room(self) -> bool:
        healthy = self._healthy()
        return self._with_room(healthy) == healthy

    def _fallback_active(self) -> bool:
        lim = self.cfg.dispatch_fallback_seconds
        return bool(lim) and self.v2_blocked_since is not None and time.monotonic() - self.v2_blocked_since >= lim

    def _fallback_wait(self) -> float | None:
        """Seconds until the fallback opens (None: not blocked, fallback off, or already open)."""
        lim = self.cfg.dispatch_fallback_seconds
        if not lim or self.v2_blocked_since is None or self._fallback_active():
            return None
        return max(0.01, lim - (time.monotonic() - self.v2_blocked_since))

    def _room_v2(self) -> bool:
        if self._strict_room():
            self.v2_blocked_since = None
            return True
        if self.v2_blocked_since is None:
            self.v2_blocked_since = time.monotonic()
        return self._fallback_active() and bool(self._with_room(self._healthy()))

    def _enqueue(self, adapter: Adapter, parents: list[dict], writers: list[str]):
        self.pool.reserve([p['id'] for p in parents])
        self.max_pending_seen = max(self.max_pending_seen, max(self.pool.pending.values()))
        programs = len(parents) * self.cfg.children
        self.charged += programs
        self._seq += 1
        job = Job(f'j{self._seq:05d}', adapter, parents, writers, programs)
        logger.info('dispatch %s -> %s (%d parents, writers %s)', job.job_id, adapter.model, len(parents),
                    ','.join(sorted(set(writers))))
        job.ext = self.ext_id(job.job_id)
        self.outstanding += 1
        self.inflight[job.job_id] = job
        self.queues[adapter.model].put_nowait(job)

    def _queue_cap(self, model: str) -> int:
        """Jobs a model may hold waiting for a free slot: max_waiting_per_model (0 = no limit)."""
        return self.cfg.max_waiting_per_model or 1 << 30

    def _block_expired(self) -> bool:
        lim = self.cfg.max_block_seconds
        return bool(lim) and time.monotonic() - self.blocked_since >= lim

    def _block_wait(self) -> float | None:
        """Seconds until a waiting pick expires (None if none waits or strict fairness)."""
        if self.blocked is None or not self.cfg.max_block_seconds or self.paused_since is not None:
            return None                     # (during a pause the pick does not age: see _note_pause)
        return max(0.01, self.cfg.max_block_seconds - (time.monotonic() - self.blocked_since))

    def _room(self) -> bool:
        """Fair dispatch: the selector picks among all healthy models; a job for a busy model waits in its queue (up
        to max_waiting_per_model). When the picked model's queue is full, dispatch WAITS for it instead of giving the
        job to another model, so each model's share of jobs (and updates) follows the selector, not model speed.
        v6: the v2 rule (_room_v2)."""
        if self.v7:
            return bool(self._healthy())       # (capacity is checked per job in _dispatch_v7)
        if self.v6:
            return self._room_v2()
        if self.blocked is not None:
            return self.queues[self.blocked].qsize() < self._queue_cap(self.blocked) \
                or self.blocked not in self._available() or self._block_expired()
        return bool(self._available())

    def _available(self) -> set[str]:
        """Models the selector may pick: healthy and not held (a model replaying an interrupted update, or inside
        its short publish, is skipped until its new version is live; a pick waiting on it lapses). v5: none while
        any update has not published yet (pause_on_update)."""
        if self._paused():
            return set()
        return {m for m in self._healthy() if m not in self.open or self.open[m].is_set()}

    def _paused(self) -> bool:
        return self.cfg.pause_on_update and any(not self.published.get(m) for m in self.updating)

    def _note_pause(self):
        """Track pause start / end (pause_seconds, pauses in the summary; the deadline is checked by the dispatcher)."""
        now = time.monotonic()
        if self._paused():
            if self.paused_since is None:
                self.paused_since = now
                self.pauses += 1
                logger.info('pause #%d: dispatch paused while %s update(s)', self.pauses, sorted(self.updating))
        elif self.paused_since is not None:
            dt = now - self.paused_since
            self.pause_seconds += dt
            self.paused_since = None
            if self.blocked is not None:
                self.blocked_since += dt       # a fair-dispatch pick does not age while nothing may dispatch
            logger.info('dispatch resumed after a %.0f s pause', dt)

    def _pause_wait(self) -> float | None:
        """v5: seconds until an update holding the pause hits pause_deadline (sets fatal when one has). The deadline
        is per update (overlapping updates of several models do not add up); a replay at resume is exempt."""
        if self.paused_since is None:
            return None
        now = time.monotonic()
        held = {m: t for m, t in self.unpublished_since.items() if m in self.updating and not self.published.get(m)}
        if not self.cfg.pause_deadline or not held:
            return 60.0
        m, t = min(held.items(), key=lambda kv: kv[1])
        left = self.cfg.pause_deadline - (now - t)
        if left <= 0 and not self.fatal:
            self.fatal = RuntimeError(f'the update of {m} held dispatch for {self.cfg.pause_deadline:.0f} s '
                                      f'(pause_deadline) without publishing: stopping the run')
        return max(0.01, left)

    async def _dispatcher(self):
        while True:
            self._note_pause()
            pw = self._pause_wait()
            if self.fatal:
                raise self.fatal
            if self.v7:
                self._start_waiting_v7()       # room freed or a backoff ended: waiting jobs first, as drawn
            while self._may_draw() and self._room() and self._dispatch_one():
                pass
            if self._unvalidated:              # validate_parents: the draw's picks get their grade, then draw again
                await self._validate_pending()
                continue
            wait = self._backoff_wait()
            if self.waiting and len(self.waiting) == self.outstanding and wait is None:
                raise RuntimeError(f'{len(self.waiting)} drawn jobs wait but nothing is in flight or in backoff')
            if self.wait_slots and not self.running_slots and wait is None:
                raise RuntimeError(f'{len(self.wait_slots)} drawn groups wait but nothing is in flight or in backoff')
            for w in (self._block_wait(), pw, self._fallback_wait() if self.v6 else None):
                if w is not None:
                    wait = w if wait is None else min(wait, w)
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

    def _may_draw(self) -> bool:
        """May another job be drawn now? commit 'job': fewer than max_outstanding jobs waiting or in flight.
        commit 'group': counted in PARENT SLOTS, because a job with seven groups committed and one slow group still
        running must not stop new draws while the other models sit idle: draw while (a) fewer than
        max_waiting_slots drawn slots wait for room (few picks ever age in a queue) and (b) waiting + running slots
        are below the models' total capacity (sum of slots x parents_per_job) + max_waiting_slots; max_outstanding
        only bounds the open job records."""
        if not self.group:
            return self.outstanding < self.cfg.max_outstanding
        capacity = sum(self.slots.get(m, 1) for m in self.exp) * self.cfg.parents_per_job
        if self.cfg.fill_idle:             # v8-fast: per-model waiting quotas instead of max_waiting_slots
            quota, waiting = self._fill_quota(), self._waiting_by_model()
            return (any(waiting[m] < quota[m] for m in self._healthy())
                    and self.running_slots + len(self.wait_slots) < capacity + sum(quota.values())
                    and self.outstanding < self.cfg.max_outstanding)
        w = self.cfg.max_waiting_slots
        return (len(self.wait_slots) < w and self.running_slots + len(self.wait_slots) < capacity + w
                and self.outstanding < self.cfg.max_outstanding)

    # ------------------------------------------------------------------ updates (MOMO-train)
    def _maybe_update(self, model: str):
        """Start the model's update when it has K pending jobs, none runs, and budget is left to sample the result."""
        st = self.train[model]
        if self.stopping or model in self.updating or self.fatal or self._remaining() < self.cfg.children:
            return
        if not (self._ready_v6(model) if self.v6 else len(st['pending']) >= self.cfg.train_every_jobs):
            return
        self.published[model] = False  # v3: the model keeps sampling its old weights while it trains
        if self.cfg.pause_on_update and not self.cfg.train_frozen:
            self.open[model].clear()   # v5: its queued jobs wait and start on the new weights
        self.update_started_at_group[model] = st.get('groups', 0)   # (summary: the frozen tail)
        task = asyncio.create_task(self._update_task(model))
        self.updating[model] = task
        self.unpublished_since[model] = time.monotonic()
        self._note_pause()

    def _ready_v6(self, model: str) -> bool:
        """v6 READY: the streaming expander says so (G trained groups), or the model's committed current-version jobs
        hold >= G groups with reward spread (Inkling)."""
        if self.unit_exp[model].streams_groups:
            return self.unit_exp[model].ready()
        st = self.train[model]
        return sum(st['spread'].get(j, 0) for j in st['pending']) >= self.cfg.groups_per_update

    async def _update_task(self, model: str):
        try:
            await self._update(model)
        except asyncio.CancelledError:
            if asyncio.current_task().cancelling():      # the run itself is stopping
                raise
            exc = RuntimeError('update cancelled from inside train()')
            logger.error('update of %s failed: %r', model, exc)
            if not self.fatal:
                self.fatal = RuntimeError(f'update failed for {model}: {error_signature(exc)}')
        except Exception as exc:
            logger.error('update of %s failed: %r', model, exc)
            # Earlier updates are checkpointed; this model keeps its pending jobs and its train intent, so --resume
            # replays the same update before dispatching.
            if not self.fatal:
                self.fatal = RuntimeError(f'update failed for {model}: {error_signature(exc)}')
        finally:
            self.updating.pop(model, None)
            self.unpublished_since.pop(model, None)
            self.open[model].set()         # whatever happened, held workers are released (fatal stops them)
            self._note_pause()
            self.changed.set()
            self._maybe_update(model)      # v+1 jobs may already be K (committed during the writeback wait)

    def _replay_intents(self):
        """--resume: finish the updates a previous incarnation started (train intent in the checkpoint), with the same
        job ids, as ordinary background updates: only the replaying model is held (none of its jobs start before the
        replayed update publishes, so no job samples an adapter the trainer has already replaced); the other models
        dispatch at once. A failed replay is fatal like any update."""
        todo = [m for m in self.trainable if self.train[m].get('intent')]
        if not todo:
            return
        logger.warning('replaying interrupted updates of %s (held until they publish; others dispatch)', todo)
        for m in todo:
            self.published[m] = False
            if not self.cfg.train_frozen and not self.v6:     # v6: no hold (its jobs meanwhile are stale)
                self.open[m].clear()       # held until the replay publishes: its jobs would only wait in the
            self.updating[m] = asyncio.create_task(self._update_task(m))   # trainer re-stream, then be cancelled
        self._note_pause()

    async def _update(self, model: str):
        st = self.train[model]
        streams = self.v6 and self.unit_exp[model].streams_groups   # v6 TPU: the expander holds the update's groups
        jobs = [] if streams else list(st['intent']['jobs']) if st.get('intent') else list(st['pending'])
        t0 = time.time()
        stale0 = st.get('stale', 0)
        if self.cfg.train_frozen:
            info = dict(frozen=True)
        else:
            if not streams:   # (v6 TPU: no intent; a resume re-streams the version's persisted groups instead)
                st['intent'] = dict(jobs=jobs, expected_update=st['update'] + 1, base=dict(st['state']))
                self.checkpoint()      # before train(): a lost reply or a kill replays these job ids on --resume
            try:
                info = await asyncio.wait_for(self.unit_exp[model].train(jobs, _Hooks(self, model)),
                                              self.cfg.update_timeout) or {}
            finally:
                self.open[model].set()
            info = json.loads(json.dumps(info, default=str))     # goes into the JSON checkpoint
            if info.get('skipped'):
                logger.warning('update of %s skipped (%s): its %d jobs are dropped, the adapter is kept', model,
                               info['skipped'], len(jobs))
            else:
                st['update'] += 1
            st['state'] = self.unit_exp[model].train_state()
        # v7-train: `model` is the unit (adapter name); the row names its model and the adapter
        row = dict(model=self.unit_model[model], **(dict(adapter=model) if self.v7t else {}), update=st['update'],
                   jobs=jobs, seconds=round(time.time() - t0, 1), completed_programs=self.completed_programs, **info)
        row.setdefault('n_groups', None)
        if self.v7t:
            row.setdefault('version', st['state'].get('version') if not self.cfg.train_frozen else None)
            row.setdefault('n_datums', None)
        if self.v6:
            row['ended_unix'] = round(time.time(), 1)
            if not streams:     # Inkling: jobs committed stale while it trained; nothing is killed
                row.update(stale_dropped=st.get('stale', 0) - stale0, killed_generations=0,
                           killed_generation_seconds=0.0,
                           spread_groups=sum(st['spread'].get(j, 0) for j in jobs))
        st['updates'].append(row)
        done = set(jobs)
        st['pending'] = [j for j in st['pending'] if j not in done]
        st['spread'] = {j: n for j, n in st.get('spread', {}).items() if j not in done}
        st.pop('intent', None)
        self.checkpoint()              # each update is durable as soon as it finishes
        if self.cfg.updates_path:
            with open(self.cfg.updates_path, 'a') as f:
                f.write(json.dumps(row, default=str) + '\n')
        logger.info('update %s #%d on %d jobs: %s', model, st['update'], len(jobs),
                    {k: v for k, v in info.items() if k != 'metrics'})

    async def _supersede(self, model: str, timeout: float = 120.0) -> int:
        """Cancel every in-flight job of `model` (its new weights are about to be published) and wait until they have
        unwound (their farm / grading requests cancelled); the workers refund them."""
        jobs = [j for j in self.inflight.values()
                if j.adapter.model == model and j.task is not None and not j.task.done()]
        for j in jobs:
            j.superseded = True
            j.task.cancel()
        if jobs:
            done, pending = await asyncio.wait([j.task for j in jobs], timeout=timeout)
            if pending:
                logger.warning('%s: %d cancelled jobs still unwinding after %.0f s', model, len(pending), timeout)
            logger.info('%s: %d in-flight jobs cancelled for the publish (refunded)', model, len(jobs))
        return len(jobs)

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
                if model in self.open:
                    await self.open[model].wait()    # the model is updating: start on the new weights
                started = time.monotonic()
                try:
                    token, step_token = JOB_ID.set(job.ext), JOB_STEP.set(self._job_step(job))
                    try:
                        job.task = asyncio.ensure_future(
                            self.exp[model].expand(job.adapter, job.parents, self.cfg.children))
                    finally:
                        JOB_ID.reset(token)
                        JOB_STEP.reset(step_token)
                    try:
                        results = await _expand_within(job.task, self.cfg.job_timeout)
                    except asyncio.CancelledError:
                        if not job.superseded or asyncio.current_task().cancelling():
                            raise
                        self.charged -= job.programs          # superseded by a publish: refund, not a failure
                        self.superseded += 1
                        self.exp[model].job_version(job.ext)
                        continue
                    self.pool.check_results(results, ids)      # nothing is mutated before this passes
                except Exception as exc:   # generation/grading failure, timeout or bad results: refund, re-select later
                    if model in self.train:
                        self.exp[model].job_version(job.ext)     # forget it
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

    def _failed(self, job: Job, model: str, exc: Exception, started: float, refund: bool = True,
                name: str | None = None):
        if refund:                       # (v7 retries the batch in place: the job stays charged)
            self.charged -= job.programs
        self.failures += 1
        now = time.monotonic()
        sig = error_signature(exc)
        if started > self.last_fail_at[model] or sig != self.burst_sig.get(model):
            self.failure_bursts += 1     # (commit 'group': a burst = the model's attempts already in flight at its
        self.burst_sig[model] = sig      # last failure that fail with the same error; it counts once)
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
                       name or job.adapter.name, sig, model, max(0.0, self.backoff_until[model] - now),
                       self.fail_streak[model], same)
        if self.group and self.failure_bursts > self.cfg.max_failures:
            self.fatal = RuntimeError(f'{self.failure_bursts} failure bursts ({self.failures} failed group attempts; '
                                      f'max_failures {self.cfg.max_failures}); last: {sig}')
        elif not self.group and self.failures > self.cfg.max_failures:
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
        self._health(model, sum(valid_per_parent), sum(children_per_parent))
        version = None
        streams = False
        if model in self.train:
            st = self.train[model]
            version = self.exp[model].job_version(job.ext)
            streams = self.v6 and self.exp[model].streams_groups
            st['groups'] = st.get('groups', 0) + len(results)
            if streams:
                pass               # v6 TPU: its groups were queued for training per parent by the expander
            # current = sampled by the version the expander serves now, and not committed while that version is
            # being replaced (an update that has not published yet: its data is already cut). After the publish,
            # v+1 jobs count for the next update even while the writeback wait still runs.
            elif (version is not None and version == self.exp[model].version
                    and (model not in self.updating or self.published.get(model))):
                st['pending'].append(job.ext)
                if self.v6:
                    st['spread'][job.ext] = sum(1 for pr in results if _has_spread(pr))
            else:                  # sampled by an older version, or committed while the model updates: search only
                st['stale'] = st.get('stale', 0) + 1
        if self.cfg.log_path:
            row = dict(job=job.job_id, adapter=job.adapter.name, model=model, parents=[p['id'] for p in job.parents],
                       writers=job.writers, wins=wins, added=len(added),
                       valid=sum(valid_per_parent), children=sum(children_per_parent),
                       valid_per_parent=valid_per_parent, children_per_parent=children_per_parent, best=self.pool._value(self.pool.best()),
                       seconds=round(time.time() - job.dispatched_at, 1), completed_programs=self.completed_programs,
                       **grading_record(results), **timing_record(results))
            if model in self.train:
                row['update'] = version                          # the adapter version that sampled this job
                if not streams:            # (v6 TPU: training is per group, decided after the commit)
                    row['trained'] = job.ext in self.train[model]['pending']
                row['job_ext'] = job.ext
            with open(self.cfg.log_path, 'a') as f:
                f.write(json.dumps(row) + '\n')
        if self.cfg.checkpoint_path and self.jobs_done % self.cfg.checkpoint_every == 0:
            self.checkpoint()
        if model in self.train:
            self._maybe_update(model)

    def _health(self, model: str, valid: int, children: int):
        """Fail fast (v3 ran for hours on garbage Inkling samples): stop the run, never refund-and-continue."""
        self.zero_valid[model] = self.zero_valid[model] + 1 if valid == 0 else 0
        n = self.cfg.health_zero_valid_jobs
        if n and self.zero_valid[model] >= n and not self.fatal:
            self.fatal = RuntimeError(f'health: {model} had 0 valid children in {n} consecutive jobs: stopping')
        q = self.recent_valid[model]
        q.append((valid, children))
        floor = self.cfg.health_min_valid.get(model)
        if floor is not None and len(q) == q.maxlen and not self.fatal:
            rate = sum(v for v, _ in q) / max(1, sum(c for _, c in q))
            if rate < floor:
                self.fatal = RuntimeError(f'health: {model} valid rate {rate:.2f} over its last {len(q)} jobs is '
                                          f'below {floor:.2f}: stopping')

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
                                     **(dict(sched=self.sched, model_parents=self.model_parents,
                                             adapter_parents=self.adapter_parents) if self.v7 else {}),
                                     **(dict(commit='group', groups_done=self.groups_done,
                                             failure_bursts=self.failure_bursts,
                                             update_started_at_group=self.update_started_at_group,
                                             **(dict(tree_groups=self.tree_groups) if self.cfg.explore_every else {}),
                                             open_jobs=[dict(job=j.job_id, phase=j.phase, slots=list(j.slot_rec))
                                                        for j in self.open_jobs.values()])
                                        if self.group else {}),
                                     **(dict(train=self.train, train_frozen=self.cfg.train_frozen,
                                             train_every_jobs=self.cfg.train_every_jobs, incarnation=self.incarnation,
                                             train_mode=self.cfg.train_mode)
                                        if self.train_on else {}),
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
        if d.get('commit', 'job') != cfg.commit:
            raise ValueError(f"checkpoint was written with commit {d.get('commit', 'job')!r}, this run has commit "
                             f'{cfg.commit!r}; the spec must match to resume')
        if r.v7:
            r._restore_v7(d)
        if r.group:
            r._restore_groups(d)
        if d.get('train_mode') == 'v7' and not r.v7t:
            raise ValueError('checkpoint is from a MOMO v7-train run (per-adapter versions and updates): resume it '
                             "with its train block (train.mode 'v7')")
        if r.train_on:
            r._restore_train(d)
        return r

    def _restore_v7(self, d: dict):
        """Phase state: the phase, the cut, each tree's step and its current step's parent lists (jobs of that step
        that had not committed are dispatched again). The spec's tree_schedule must be the checkpoint's."""
        saved = d.get('sched')
        mine = self.sched['cfg'] if self.sched else None
        if (saved['cfg'] if saved else None) != mine:
            raise ValueError(f"checkpoint tree_schedule {saved['cfg'] if saved else None} differs from this run's "
                             f'{mine}')
        if saved and (set(saved['trees']) != set(self.sched['trees']) or self.pool.tree_T is None):
            raise ValueError('checkpoint tree_schedule state does not match the spec trees')
        if saved:
            self.sched = saved
        self.model_parents = dict(d.get('model_parents') or {})
        self.adapter_parents = dict(d.get('adapter_parents') or {})

    def _restore_groups(self, d: dict):
        """commit 'group': the groups committed before the stop are in the pool, the selector and the budget
        (completed_programs). A job that stopped with only some of its groups committed comes back with those; its
        other slots are drawn again before any new job (_refill_v7), so every job still ends with its full set of
        groups and one row, and no group is counted twice or lost."""
        self.groups_done = int(d.get('groups_done', 0))
        self.failure_bursts = int(d.get('failure_bursts', 0))
        self.update_started_at_group = {m: int(v) for m, v in (d.get('update_started_at_group') or {}).items()}
        if 'tree_groups' in d:
            self.tree_groups = {t: int(v) for t, v in d['tree_groups'].items()}
        else:                              # (a checkpoint from before explore_every: one selector trial per group)
            for (t, _), (_, n) in self.sel.raw.items():
                self.tree_groups[t] = self.tree_groups.get(t, 0) + int(n)
        for o in d.get('open_jobs') or []:
            recs = [dict(x) if x else None for x in o['slots']]
            if not any(recs):
                continue
            job = Job(o['job'], None, [({'id': x['parent']} if x else None) for x in recs],
                      [(x['writer'] if x else None) for x in recs], len(recs) * self.cfg.children,
                      adapters=[(self.sel.by_name[x['adapter']] if x else None) for x in recs],
                      phase=o.get('phase') or 'C')
            job.slot_done, job.slot_rec = [x is not None for x in recs], recs
            job.slot_started = [None] * len(recs)
            job.slot_drawn, job.slot_known = [None] * len(recs), [None] * len(recs)
            # (job.explore stays False: its uncommitted slots get normal draws; committed groups keep their `explore`)
            if self.cfg.fill_idle:
                job.slot_redraw = [bool(x.get('fill_redraw')) if x else False for x in recs]
            self.open_jobs[job.job_id] = job
            if all(job.slot_done):         # stopped between its last group's commit and its row: write the row now
                self._finish_job_group(job)
            else:
                self.refill.append(job)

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
        if 'barriers' in d:
            raise ValueError('checkpoint is from the barrier MOMO-train (v1): not resumable by the per-model runner')
        if d.get('train_mode', 'v3') != self.cfg.train_mode:
            raise ValueError(f"checkpoint train mode {d.get('train_mode', 'v3')} differs from this run's "
                             f'{self.cfg.train_mode}')
        self.incarnation = int(d.get('incarnation', 0)) + 1
        for m, st in saved.items():
            if m not in self.train:
                continue
            self.train[m] = dict(update=int(st['update']), pending=list(st['pending']), updates=list(st['updates']),
                                 state=dict(st.get('state') or {}), stale=int(st.get('stale', 0)),
                                 spread=dict(st.get('spread') or {}), groups=int(st.get('groups', 0)))
            if st.get('intent'):
                self.train[m]['intent'] = dict(st['intent'])
                # Jobs committed after the interrupted publish were sampled by a version the replay re-makes
                # (different weights): search-only now, never trained.
                keep = set(st['intent']['jobs'])
                lost = [j for j in self.train[m]['pending'] if j not in keep]
                if lost:
                    logger.warning('%s: %d jobs sampled by the interrupted update\'s version are dropped from '
                                   'training', m, len(lost))
                    self.train[m]['pending'] = [j for j in self.train[m]['pending'] if j in keep]
                    self.train[m]['stale'] += len(lost)
            if self.train[m]['state']:
                self.unit_exp[m].restore_train_state(self.train[m]['state'])

    def _train_stats(self) -> dict:
        """v6 summary per trainable model: graded / trained groups, stale groups or jobs, killed generations, queue
        length, update intervals (s between update ends), the model's job share."""
        out = {}
        for m, st in self.train.items():
            rows = [u for u in st['updates'] if not u.get('skipped')]
            trained = sum(int(u.get('n_groups') or 0) for u in rows)
            ends = [u['ended_unix'] for u in st['updates'] if u.get('ended_unix') is not None]
            s = dict(graded_groups=st.get('groups', 0), trained_groups=trained,
                     trained_fraction=round(trained / st['groups'], 4) if st.get('groups') else None,
                     killed_generations=sum(int(u.get('killed_generations') or 0) for u in st['updates']),
                     killed_generation_seconds=round(sum(float(u.get('killed_generation_seconds') or 0)
                                                         for u in st['updates']), 1),
                     update_intervals=[round(b - a, 1) for a, b in zip(ends, ends[1:])],
                     job_share=self.model_jobs.get(m, 0) / self.jobs_done if self.jobs_done else None)
            if self.v7t:                   # a unit is an adapter: its share of the committed parents
                total = sum(self.adapter_parents.values())
                s.update(job_share=None, model=self.unit_model[m],
                         parent_share=self.adapter_parents.get(m, 0) / total if total else None,
                         version=st['state'].get('version', 0))
            if self.unit_exp[m].streams_groups:
                cur = self.unit_exp[m].v6_stats()     # the current version's groups (since the last update)
                s.update(stale_groups=sum(int(u.get('stale_groups') or 0) for u in st['updates']) + cur['stale'],
                         queue_max=max([int(u.get('queue_max') or 0) for u in st['updates']] + [cur['queue_max']]),
                         current=cur)
            else:
                s.update(stale_jobs=st.get('stale', 0),
                         spread_groups_pending=sum(st['spread'].get(j, 0) for j in st['pending']))
            out[m] = s
        return out

    # ------------------------------------------------------------------ main
    async def run(self) -> dict:
        """Run to the budget. However it ends (done, fatal error, cancelled on SIGTERM), unfinished jobs are cancelled
        (refunded: they are not in the checkpoint) and a final checkpoint is written."""
        workers = [] if self.v7 else \
            [asyncio.create_task(self._worker(m)) for m, n in self.slots.items() if m in self.exp for _ in range(n)]
        try:
            if self.train_on:
                self.checkpoint()                  # persist this incarnation before any job id is handed out
                self._replay_intents()
                for m in self.trainable:           # a resumed model may already hold K pending jobs
                    self._maybe_update(m)
            await self._dispatcher()
            if self.updating:          # updates started before the budget ran out: finish them (consistent state)
                await asyncio.gather(*self.updating.values(), return_exceptions=True)
                if self.fatal:
                    raise self.fatal
            for m in self.trainable:   # v6: a training stream that failed after the last update still fails the run
                err = getattr(self.unit_exp[m], '_error', None) if self.v6 else None
                if err is not None:
                    raise RuntimeError(f'{m}: training stream failed: {err!r}') from err
            if not self.v7:
                for m, n in self.slots.items():
                    if m in self.exp:
                        for _ in range(n):
                            self.queues[m].put_nowait(None)
            await asyncio.gather(*workers)
        finally:
            self.stopping = True               # no new update while shutting down (a cancelled one must not respawn)
            for t in list(self.updating.values()):
                t.cancel()
            await asyncio.gather(*self.updating.values(), return_exceptions=True)
            for w in workers:
                if not w.done():
                    w.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
            for t in list(self.job_tasks):               # v7: jobs in flight (their own cleanup releases the parents)
                t.cancel()
            await asyncio.gather(*list(self.job_tasks), return_exceptions=True)
            for job, i in self.wait_slots:               # commit 'group': drawn slots that never started
                self.pool.release([job.parents[i]['id']])
                self.charged -= self.cfg.children
            self.wait_slots = []
            for job in list(self.inflight.values()):     # dispatched but never taken by a worker (still queued)
                if self.group:                           # (its slots released their own marks, above or in the task)
                    self.outstanding -= 1
                    continue
                self.pool.release([p['id'] for p in job.parents])
                self.charged -= job.programs
                self.outstanding -= 1
            self.inflight.clear()
            self.waiting.clear()               # (v7 waiting jobs were in inflight: released and refunded above)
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
                    **(dict(commit='group', groups_done=self.groups_done, failure_bursts=self.failure_bursts,
                            # MOMO-train: updates stop starting once the whole budget is drawn (as v6 / v7), so each
                            # adapter's last groups train nobody: groups it committed after its last update began
                            **(dict(frozen_tail={m: st.get('groups', 0) - self.update_started_at_group.get(m, 0)
                                                 for m, st in self.train.items()}) if self.train_on else {}))
                       if self.group else {}),
                    model_jobs=dict(self.model_jobs),
                    **(dict(model_parents=dict(self.model_parents), adapter_parents=dict(self.adapter_parents),
                            tree_schedule=self.sched) if self.v7 else {}),
                    **(dict(updates={m: st['updates'] for m, st in self.train.items()},
                            stale_jobs={m: st.get('stale', 0) for m, st in self.train.items()},
                            superseded_jobs=self.superseded,
                            block_lapses=self.block_lapses, fallback_dispatches=dict(self.fallback_dispatches),
                            pauses=self.pauses, pause_seconds=round(self.pause_seconds, 1),
                            train_frozen=self.cfg.train_frozen, incarnation=self.incarnation,
                            train_mode=self.cfg.train_mode,
                            **(dict(train_stats=self._train_stats()) if self.v6 else {}))
                       if self.train_on else {}),
                    model_share={m: n / self.jobs_done for m, n in sorted(self.model_jobs.items())} if self.jobs_done else {})
