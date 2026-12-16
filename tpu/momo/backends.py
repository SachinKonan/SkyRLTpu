"""Expander backends: turn one MOMO job (adapter + parents) into graded children.

FarmExpander  TPU models (Gemma / Qwen / Muse) through one remote-only ingress per adapter (local_notrain --driver
              ingress), the tvg frozen-adapter path: the ingress commits the HF-PEFT tar (frozen-<sha16>); MOMO keeps
              a borrowing phase open while the adapter has jobs (ingress.IngressSession), samples with
              ttt_discover's DirectBaseSamplingClient, rolls out + grades each parent's group with the client's own
              do_group_rollout_and_filter_constant_reward (per-model two-phase completer, env.step parsing, grading
              transport). Children are captured by a per-call sampler shim instead of a PUCT sampler.
TinkerExpander Inkling-2-Mini on Tinker: calls a per-job sampling function supplied by the train-ink client
              (`inkling_sample`), then grades with the same env.step path.

AdapterTrainExpander  MOMO v7-train: one trainable adapter of a TPU model that shares its trainer with the model's
              other adapters (multi-adapter trainer, TUNIX_SAMPLER_PUBLISH=export) and is served by its own frozen
              ingress; see the class.

Both import ttt_discover / tinker lazily, so the core (pool, select, runner) stays testable without them.
NOT YET RUN ON HARDWARE. See DESIGN.md for what each piece needs.
"""
from __future__ import annotations

import asyncio
import contextvars
import dataclasses
import hashlib
import heapq
import itertools
import json
import logging
import os
import shutil
import time
from dataclasses import dataclass, field

from .pool import ChildResult, ParentResult
from .runner import Expander
from .select import Adapter

logger = logging.getLogger(__name__)


class CaptureSampler:
    """Stands in for the PUCT sampler inside env.step: records valid children, ignores visit accounting
    (the MOMO pool does its own on commit)."""
    def __init__(self):
        self.children: list = []

    def update_states(self, states, parent_states, save=False, step=None):
        self.children.extend(states)

    def record_failed_rollout(self, parent) -> None:
        pass

    def sample_states(self, n):
        raise RuntimeError('MOMO selects parents itself')

    def flush(self, step=None):
        pass


@dataclass
class ModelSpec:
    """Per-model rollout settings, taken from that model's tvg profile client_env."""
    model_name: str                 # HF id, e.g. 'google/gemma-4-31B-it'
    renderer_name: str
    env_module: str                 # e.g. 'tpu.science.training_env'
    env_class: str                  # e.g. 'PlacementTrainingEnv'
    problem_type: str = ''
    phase1_max_tokens: int = 22528
    context_window: int = 28672
    temperature: float = 1.0
    eval_timeout: int = 1100
    # how long a rollout waits for its children's grades (TTD_GRADE_WAIT_TIMEOUT of the frozen runs). Past it the
    # dataset builder scores the child 0.0 as if invalid, so starved grading lanes would silently zero children
    # (JS b2, 12-16: 152 of 192). 8000 = ttt_discover's default, used when the client env does not set it.
    grade_wait_timeout: float = 8000.0
    num_cpus_per_task: int = 2
    eval_backend: str = 'local'     # TTD_EVAL_BACKEND of the frozen runs (run_ttd_ensemble's default is 'local')
    log_path: str = '/tmp/momo'
    answer_family: str = ''         # TTD_ANSWER_MODEL_FAMILY of this model ('gemma' | 'qwen' | 'muse')
    extra: dict = field(default_factory=dict)

    def env_type(self):
        import importlib
        mod = importlib.import_module(self.env_module)
        if self.env_module == 'tpu.science.training_env':
            from tpu.science.training_env import connect
            connect()
        return answer_family_env(getattr(mod, self.env_class), self.answer_family)


def answer_family_env(base, family: str):
    """Env subclass whose step() parses answers with THIS model's family.

    ttt_discover's env.step reads TTD_ANSWER_MODEL_FAMILY from os.environ (answer_only_code), a process-wide
    setting, but one MOMO process steps envs of several models. Setting the variable right before awaiting the
    base step is safe in single-threaded asyncio: the base step reads it in its first synchronous segment
    (renderer.parse_response -> answer_only_code), before any await could switch to another model's step."""
    if not family:
        return base

    class FamilyEnv(base):
        async def step(self, action, step_idx):
            os.environ['TTD_ANSWER_MODEL_FAMILY'] = family
            return await super().step(action, step_idx)

    FamilyEnv.__name__ = f'{base.__name__}[{family}]'
    FamilyEnv.__qualname__ = FamilyEnv.__name__
    return FamilyEnv


class _Tags:
    """Stands in for an EnvGroupBuilder after a reload: prepare_minibatch only calls logging_tags() on builders."""
    def __init__(self, tags):
        self.tags = list(tags)

    def logging_tags(self):
        return self.tags


@dataclass
class TrainGroup:
    """One parent's rollout group as the trainer needs it: the TrajectoryGroup returned by
    do_group_rollout_and_filter_constant_reward and its EnvGroupBuilder. Pickled per streamed group (TrainableFarmExpander, for resume)
    WITHOUT the builder (it holds the renderer, tokenizer and capture sampler); after a reload `env_group_builder()`
    returns a stand-in with the same logging tags, the only thing prepare_minibatch reads from builders."""
    group: object
    builder: object = None
    tags: list = field(default_factory=list)
    parent_id: str = ''

    def __getstate__(self):
        return {'group': self.group, 'builder': None, 'tags': list(self.tags), 'parent_id': self.parent_id}

    def env_group_builder(self):
        return self.builder if self.builder is not None else _Tags(self.tags)


GRADING_KEYS = ('grading_farm', 'grading_host_class', 'grading_cpu_model')
# Per parent rollout: [[grading dict, child state or None], ...], one entry per graded child (filled by _grading_env).
_GRADES: contextvars.ContextVar[list | None] = contextvars.ContextVar('momo_grades', default=None)
_GRADING_ENVS: dict = {}


def grading_of(metrics) -> dict | None:
    """The grading result's farm / host class / CPU model (tpu.swarm.ray_train.grading_service metadata; in step
    metrics under 'science/<key>'), or None when the result carries none (local grading, Erdős)."""
    if not isinstance(metrics, dict):
        return None
    g = {k: metrics.get(k, metrics.get('science/' + k)) for k in GRADING_KEYS}
    g = {k: str(v) for k, v in g.items() if v not in (None, '')}
    return g or None


def _grading_env(env_type):
    """env_type with two read-only taps (nothing else changes): check_answer notes where the child was graded,
    _create_next_state stamps a valid child's state with it. Any failure in a tap is swallowed. Anything that is not
    an env class with both methods is returned as it is."""
    if not (isinstance(env_type, type) and hasattr(env_type, 'check_answer')
            and hasattr(env_type, '_create_next_state')):
        return env_type
    if env_type not in _GRADING_ENVS:
        class _Tapped(env_type):
            async def check_answer(self, parsed_code, step):
                outs = await super().check_answer(parsed_code, step)
                try:
                    g, grades = grading_of(getattr(outs, 'metrics', None)), _GRADES.get()
                    self._momo_grade = [g, None]
                    if g and grades is not None:
                        grades.append(self._momo_grade)
                except Exception:
                    pass
                return outs

            def _create_next_state(self, step_idx, parsed_code, outs):
                state = super()._create_next_state(step_idx, parsed_code, outs)
                try:
                    entry = getattr(self, '_momo_grade', None)
                    if entry and entry[0]:
                        entry[1] = state
                        state._momo_grading = entry[0]
                except Exception:
                    pass
                return state
        _Tapped.__name__, _Tapped.__qualname__ = env_type.__name__, env_type.__qualname__
        _Tapped.__module__ = env_type.__module__
        _GRADING_ENVS[env_type] = _Tapped
    return _GRADING_ENVS[env_type]


def _to_children(captured, n_samples: int, grades: list | None = None) -> list[ChildResult]:
    kids = [ChildResult(code=getattr(s, 'code', '') or '', value=float(s.value),
                        construction=getattr(s, 'construction', None), observation=getattr(s, 'observation', '') or '',
                        timestep=getattr(s, 'timestep', None), grading=getattr(s, '_momo_grading', None))
            for s in captured if getattr(s, 'value', None) is not None]
    # invalid children that were graded keep where (jobs.jsonl counts by host class); the rest: invalid / no state
    lost = [g for g, s in (grades or []) if g and (s is None or getattr(s, 'value', None) is None)]
    kids += [ChildResult(code='', value=None, grading=g) for g in lost[:max(0, n_samples - len(kids))]]
    kids += [ChildResult(code='', value=None)] * max(0, n_samples - len(kids))   # invalid / no state
    return kids


class _GenClock:
    """Logging only: the sampling client as one parent rollout sees it, noting the wall-clock time each of its
    sample_async calls returned (the last one = the group's last child finished generating). Every other attribute
    is the client's; arguments, results and exceptions pass through untouched."""
    def __init__(self, client):
        self._client, self.last_done = client, None

    def __getattr__(self, name):
        return getattr(self._client, name)

    async def sample_async(self, *args, **kwargs):
        out = await self._client.sample_async(*args, **kwargs)
        self.last_done = time.time()
        return out


async def _rollout_parent(spec: ModelSpec, env_type, sampling_client, parent: dict, n: int, step_idx: int):
    clock, t_dispatch = _GenClock(sampling_client), time.time()
    out = await _rollout_parent_untimed(spec, env_type, clock, parent, n, step_idx)
    # jobs.jsonl per-parent timestamps: group submitted / last child generated / last grade landed (the rollout
    # returns once every child is graded)
    out.timing = dict(t_dispatch=t_dispatch, t_gen_done=clock.last_done, t_graded=time.time())
    return out


async def _rollout_parent_untimed(spec: ModelSpec, env_type, sampling_client, parent: dict, n: int, step_idx: int):
    from ttt_discover.tinker_utils.dataset_builder import DatasetConfig, SingleProblemDataset
    from ttt_discover.tinker_utils import renderers
    from ttt_discover.tinker_utils.misc_utils import get_tokenizer
    from ttt_discover.tinker_utils.state import state_from_dict
    from ttt_discover.rl.train import do_group_rollout_and_filter_constant_reward

    cap = CaptureSampler()
    grades: list = []
    _GRADES.set(grades)          # filled only by a tapped env (_grading_env); the env steps run in child tasks of
                                 # this coroutine, so they see this parent's list
    cfg = DatasetConfig(problem_type=spec.problem_type, env_type=env_type, batch_size=1,
                        model_name_for_tokenizer=spec.model_name, renderer_name=spec.renderer_name, group_size=n,
                        num_cpus_per_task=spec.num_cpus_per_task, eval_timeout=spec.eval_timeout,
                        eval_backend=spec.eval_backend, log_path=spec.log_path, member_tag=None,
                        timeout=spec.grade_wait_timeout)
    renderer = renderers.get_renderer(spec.renderer_name, tokenizer=get_tokenizer(spec.model_name))
    ds = SingleProblemDataset(config=cfg, renderer=renderer, sampler=cap)
    state = state_from_dict(parent, state_type=env_type.state_type)
    hook = getattr(env_type, 'validate_parents', None)       # Jane Street v4 only (None: nothing changes)
    if hook is not None:
        n_tried = _enter_validated(hook, state, parent)
    builder = ds._make_env_group_builder(state, n)
    try:
        group = await do_group_rollout_and_filter_constant_reward(
            sampling_client, builder, spec.temperature, False, step_idx=step_idx, model_name=spec.model_name,
            phase1_max_tokens=spec.phase1_max_tokens, context_window=spec.context_window)
    except ValueError as exc:
        # The parent's prompt does not fit this model's context (e.g. a long Inkling-written circuit program for
        # Gemma/Qwen at 22.5k context): the model cannot expand this state. Count its n children as invalid (a loss
        # for cell (model, writer)) instead of failing the whole job, which would be refunded and re-picked unchanged.
        if not str(exc).startswith('Prompt length'):
            raise
        logger.warning('%s cannot expand parent %s: %s', spec.model_name, parent.get('id'), exc)
        return ParentResult(parent['id'], _to_children([], n))
    out = ParentResult(parent['id'], _to_children(cap.children, n, grades))
    if hook is not None:       # the entries env.step appended to THIS State object; Pool.commit adds them to the pool
        out.tried = [dict(e) for e in (getattr(state, 'tried', None) or [])[n_tried:]]
    if group is not None:      # kept for MOMO-train (runner persists it per job); ignored by the pool
        try:
            tags = list(builder.logging_tags())
        except Exception:
            tags = []
        out.trajectory = TrainGroup(group, builder, tags, parent['id'])
    return out


def _enter_validated(hook, state, parent: dict) -> int:
    """Jane Street v4, before the parent's prompts are built: the runner has graded this parent's validation stretch
    (MomoRunner._gate; the grade came with the pool dict), so the hook grades nothing here and only sets the State's
    transient js_step to the job's step. Returns how many "Already tried" entries the pool dict holds (the State's
    list beyond them is this rollout's)."""
    from .runner import JOB_STEP
    step = JOB_STEP.get()
    if step is None:
        raise RuntimeError('this env validates its parents (validate_parents) but the rollout has no job step')
    if not parent.get('validation') or not getattr(state, 'validation', None):
        # (the second: a ttt_discover whose State does not carry 'validation' / 'tried', i.e. older than 2ec425a)
        raise RuntimeError(f'parent {parent.get("id")} reached a rollout without a validation grade')
    out = hook([state], step)
    if out.get('failed'):
        raise RuntimeError(f'parent {parent.get("id")} failed its validation stretch but was selected')
    return len(parent.get('tried') or [])


def parent_validator(env_type):
    """MomoRunner.validate_parents for an env with the validate_parents hook (Jane Street v4), else None.
    The callable takes pool states (dicts; it does not change them) and the step, runs the hook on States built from
    them (it grades the validation stretch once per rule) and returns dict(graded, failed=[ids], validation={id:
    grade}); the runner copies the grades into the pool (Pool.apply_validation). Blocking: call it in a thread."""
    hook = getattr(env_type, 'validate_parents', None)
    if hook is None:
        return None

    def validate(parents: list[dict], step: int) -> dict:
        from ttt_discover.tinker_utils.state import state_from_dict
        states = [state_from_dict(p, state_type=env_type.state_type) for p in parents]
        out = hook(states, step)
        return dict(graded=out['graded'], failed=list(out['failed']),
                    validation={s.id: dict(s.validation) for s in states if getattr(s, 'validation', None)})
    return validate


async def gather_or_cancel(coros) -> list:
    """asyncio.gather that cancels (and awaits) the other tasks as soon as one fails or the caller is cancelled
    (job timeout), so a failed job leaves no rollouts generating or grading behind; re-raises the first failure."""
    tasks = [asyncio.ensure_future(c) for c in coros]
    try:
        await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
        for t in tasks:
            if t.done() and not t.cancelled() and t.exception() is not None:
                raise t.exception()
        return [t.result() for t in tasks]
    finally:
        for t in tasks:
            if not t.done():
                t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


class FarmExpander(Expander):
    """One remote-only ingress per (model, adapter) (local_notrain --driver ingress; ingress_for: adapter.name ->
    url). Per adapter an ingress.IngressSession checks the adapter is committed (lora name frozen-<sha16>, uploaded
    only if missing) and keeps one borrowing phase open while any job of the adapter is in flight; without a phase the
    ingress leases no farm and serves nothing. Each parent's group is rolled out and graded concurrently; one failure
    cancels the job's other groups."""

    def __init__(self, spec: ModelSpec, ingress_for: dict[str, str], *, phase_namespace: str = 'momo',
                 linger: float = 120.0):
        self.spec = spec
        self.ingress_for = ingress_for          # adapter.name -> ingress base url
        self.phase_namespace = phase_namespace  # the block's out_dir: phase ids stay stable across restarts
        self.linger = linger
        self.sessions: dict[str, object] = {}
        self.clients: dict[str, object] = {}
        self._env_type = None
        self.step_idx = 12

    def session(self, adapter: Adapter, children: int):
        if adapter.name not in self.sessions:
            from .ingress import IngressSession, phase_prefix
            self.sessions[adapter.name] = IngressSession(
                self.ingress_for[adapter.name], adapter.ref, prefix=phase_prefix(self.phase_namespace, adapter.name),
                expected_n=children, linger=self.linger)
        return self.sessions[adapter.name]

    def _client(self, adapter: Adapter, lora_name: str):
        if adapter.name not in self.clients:
            from ttt_discover.rl.ensemble import DirectBaseSamplingClient
            self.clients[adapter.name] = DirectBaseSamplingClient(self.ingress_for[adapter.name].rstrip('/'), lora_name)
        return self.clients[adapter.name]

    def prepare(self):
        """Build the env class (science envs: ray.init via training_env.connect). Called by the CLI before it
        installs its signal handlers, so Ray's driver SIGTERM handler cannot replace them mid-run."""
        if self._env_type is None:
            self._env_type = self.spec.env_type()
        return self._env_type

    async def expand(self, adapter, parents, children):
        self.prepare()
        async with self.session(adapter, children).job() as lora_name:
            client = self._client(adapter, lora_name)
            env_type = _grading_env(self._env_type)   # (frozen MOMO only: MOMO-train rollouts are untouched)
            return await gather_or_cancel([
                _rollout_parent(self.spec, env_type, client, p, children, self.step_idx) for p in parents])

    async def aclose(self):
        await asyncio.gather(*(s.aclose() for s in self.sessions.values()), return_exceptions=True)


class ModelIngressExpander(FarmExpander):
    """One MODEL-level ingress for all of the model's adapters (spec models.<m>.ingress 'model'; local_notrain
    --driver ingress --adapter-tars): every farm the ingress leases holds all the adapters, so any farm serves any
    of them and the ingress balances requests over its farms. A job still runs on exactly the adapter MOMO drew for
    it: its requests name that adapter's lora. One ingress.ModelIngressSession (one phase) is shared by the
    adapters; rollouts and grading are FarmExpander's."""

    def __init__(self, spec: ModelSpec, url: str, tars: dict[str, str], *, phase_namespace: str = 'momo',
                 linger: float = 120.0):
        super().__init__(spec, {name: url for name in tars}, phase_namespace=phase_namespace, linger=linger)
        self.url = url
        self.tars = dict(tars)                  # adapter.name -> tar
        self._session = None

    def session(self, adapter: Adapter, children: int):
        if self._session is None:
            from .ingress import ModelIngressSession, phase_prefix
            self._session = ModelIngressSession(
                self.url, self.tars, prefix=phase_prefix(self.phase_namespace, 'model:' + self.spec.model_name),
                expected_n=children, linger=self.linger)
        return self._session

    async def expand(self, adapter, parents, children):
        self.prepare()
        if adapter.name not in self.tars or adapter.ref != self.tars[adapter.name]:
            raise RuntimeError(f'adapter {adapter.name} is not one of this model ingress\'s adapters')
        async with self.session(adapter, children).job(adapter.name) as lora_name:
            client = self._client(adapter, lora_name)      # one client per adapter: its requests name its lora
            env_type = _grading_env(self._env_type)
            return await gather_or_cancel([
                _rollout_parent(self.spec, env_type, client, p, children, self.step_idx) for p in parents])

    async def aclose(self):
        if self._session is not None:
            await self._session.aclose()


FB_RETRIEVE_TIMEOUT = float(os.environ.get('MOMO_FB_RETRIEVE_TIMEOUT', 3600))


@dataclass(eq=False)
class _Live:
    """MOMO-train v6: one parent rollout of a trainable TPU model in progress."""
    version: int                      # the version whose sampling client it uses
    task: asyncio.Future | None = None
    active: int = 0                   # sample_async calls in flight: the parent is generating now
    started: float | None = None      # its first sample_async call (monotonic)
    killed: bool = False              # cancelled by a publish (restarts on the new version)


class _GenTracker:
    """MOMO-train v6: the sampling client as one parent rollout sees it. Counts the rollout's sample_async calls in
    flight; a call made once a publish has begun (or a newer version is live) kills the rollout instead, so no
    generation runs on replaced weights (the parent restarts on the new ones). Every other attribute is the client's."""
    def __init__(self, client, live: _Live, exp: 'TrainableFarmExpander'):
        self._client, self._live, self._exp = client, live, exp

    def __getattr__(self, name):
        return getattr(self._client, name)

    async def sample_async(self, *args, **kwargs):
        lv, exp = self._live, self._exp
        if lv.killed or exp._publishing or lv.version != exp.version:
            exp._kill(lv)
            raise asyncio.CancelledError()
        lv.active += 1
        if lv.started is None:
            lv.started = time.monotonic()
        try:
            return await self._client.sample_async(*args, **kwargs)
        finally:
            lv.active -= 1


@dataclass
class _Queued:
    """MOMO-train v6: a graded group with reward spread waiting for its forward_backward."""
    version: int
    gid: str                          # '<ext>_<index>' (its pickle name)
    tg: object                        # TrainGroup


@dataclass
class TrainSettings:
    """A trainable farm model's trainer and optimizer settings (spec models.<m> of kind 'farm_train')."""
    trainer_url: str                 # the model's trainer (Tinker-compatible API, TINKER_BASE_URL of a tvg trainer)
    state_path: str                  # step-12 TRAINING state, loaded WITH the optimizer (opaque trainer path)
    learning_rate: float             # per model (tvg profiles: Gemma 4e-5, Qwen 1.5e-4)
    ingress_url: str = ''            # borrowing phases (/skyrl/v1/borrowing/*); default trainer_url
    loss_fn: str = 'importance_sampling'
    adv_estimator: str = 'piecewise_valid_entropic_centered_adaptive'
    adv_estimator_beta: float = 2.0
    kl_penalty_coef: float = 0.0
    lora_rank: int = 32
    train_max_seq: int = 22528       # trainer fb ceiling: longer datums leave the gradient only
    start_step: int = 12             # the state's step; update k saves checkpoint start_step + k
    log_path: str = '/tmp/momo-train'   # checkpoints.jsonl of this model's updates
    # gs://.../ray-training/<run>/tinker-backup.db: the trainer uploads its DB every ~60 s; a checkpoint is only
    # restorable after a trainer loss once an upload taken AFTER its save has landed. '' = no wait (tests, dry runs).
    backup_db: str = ''
    writeback_timeout: float = 240.0
    writeback_poll: float = 10.0


class TrainableFarmExpander(FarmExpander):
    """MOMO-train, one trainable adapter of a TPU model, served by its trainer's own remote-only ingress
    (inference.routing=ingress, external_pool_updates): a training client resumed WITH optimizer from
    `settings.state_path`, a current sampling client, and a borrowing phase on the trainer's ingress in no-upload
    mode (the trainer commits the adapter; ingress.IngressSession).

    Version v = updates applied. expand() samples the CURRENT sampling client and records v for the job; each parent's
    group, as soon as it is graded, is STREAMED to the trainer (prepare_minibatch on that group alone, then
    forward_backward; gradients accumulate engine-side), exactly as the tvg ensemble's v2 dataflow does: constant-
    reward groups are skipped (no gradient), advantages are centered within the group, so the summed per-group fbs
    equal one whole-batch fb. A group is streamed only while its job's version is the current one and no update has
    cut the version; each streamed group is first pickled to <log_path>/stream/v<version>/ so a resume rebuilds the
    accumulated gradient exactly (re-streams the files of the current version on the new training client).
    train(job_ids, hooks): cut (no more streaming of v) -> optim_step after the queued fbs -> hooks.before_publish()
    (the runner cancels this model's in-flight jobs, so the trainer's ingress is idle) -> save state + sampler
    (commits v+1 to the farms) -> swap the sampling client -> hooks.after_publish() (queued jobs start on v+1) ->
    wait for the trainer DB writeback (GCS) -> metrics. First use (or resume): load the state, save for the sampler
    ONCE so a fresh trainer ingress has a committed adapter, then re-stream the persisted groups of the version.
    The tinker ServiceClient (and its session heartbeat) is kept for the whole run: the trainer unloads a model
    whose session is silent for 1800 s.

    MOMO-train v6 (setup_v6; the runner's train_mode 'v6'), instead of streaming every graded group:
    - every graded group of the CURRENT version with reward spread goes into a priority queue (max-heap on (best
      child value - parent value, reward spread); no valid child or no parent value = lowest gain);
    - a feeder keeps at most inflight_fb groups' forward_backward in flight, always the best queued group: prepare ->
      pickle (stream/v<version>/) -> enqueue fb -> consume it in the background (the trainer runs queued fbs eagerly;
      consuming only retrieves); feeding stops when trained + in flight = groups_per_update (G);
    - READY (ready()) once G fbs have completed; train(): wait for in-flight fbs -> optim_step -> KILL every parent
      of this model generating right now (a sample_async call in flight; one that calls sample_async later on the old
      version is killed then) -> save state + sampler (commit v+1) -> swap, version + 1, queued old-version groups
      dropped (stale) -> the killed parents restart from scratch inside their jobs on the new weights -> after_publish
      -> writeback wait. Parents already grading finish on the old version: their children reach the pool, their
      groups are stale. A job is never cancelled or refunded at a publish.
    - resume: the version's persisted groups re-stream on the new training client and count toward G (queued but
      never fed groups are lost); no train intent is needed (the update is re-made on the same groups)."""
    trainable = True
    streams_groups = True

    def __init__(self, spec: ModelSpec, settings: TrainSettings, adapter_name: str, *, phase_namespace: str = 'momo',
                 linger: float = 120.0):
        if float(settings.kl_penalty_coef or 0) != 0:
            raise ValueError('streamed MOMO-train needs kl_penalty_coef 0 (a KL pass needs the whole batch)')
        super().__init__(spec, {adapter_name: settings.ingress_url or settings.trainer_url},
                         phase_namespace=phase_namespace, linger=linger)
        self.settings = settings
        self.adapter_name = adapter_name
        self.state_path = settings.state_path
        self.sampler_path: str | None = None
        self.version = 0                 # updates applied
        self.service = self.training = self.sampling = None
        self._lock = asyncio.Lock()      # orders fb enqueues against the optim_step
        self._opened = None              # asyncio.Task: open + first sampler save + re-stream (once)
        self._versions: dict[str, int] = {}   # job ext -> version that sampled it
        # MOMO-train v6 (setup_v6)
        self.v6 = False
        self.groups_per_update, self.inflight_fb, self._notify = 16, 2, None
        self._gate = asyncio.Event()     # cleared during a publish: parent rollouts wait to start on the new weights
        self._gate.set()
        self._publishing = False
        self._live: set[_Live] = set()   # parent rollouts in progress
        self._heap: list = []            # (-gain, -spread, seq, _Queued)
        self._seq = itertools.count()
        self._feeds: set = set()         # feeder / consume tasks (each one fb in flight)
        self._inflight = 0
        self._error: BaseException | None = None   # a failed fb: ready() turns True and train() raises it
        self._closing = False
        self.kills = dict(n=0, seconds=0.0)        # killed generations (cumulative)
        self._kills_reported = dict(self.kills)
        self._reset_stream()

    def _reset_stream(self):
        self.cut = False                 # True from train() start until the swap: v's groups are no longer streamed
        self._futs: list = []            # fb futures of the current version
        self._trained: list[str] = []    # v6: ids of the current version's groups whose fb completed
        self.stream_stats = dict(groups=0, datums=0, constant=0, stale=0, too_long=0, errors=0, files=0, graded=0,
                                 queue_max=0)

    # ------------------------------------------------------------------ trainer calls (overridden by tests)
    async def _open_training_client(self, state_path: str):
        import tinker
        service = tinker.ServiceClient(base_url=self.settings.trainer_url)
        training = await service.create_training_client_from_state_with_optimizer_async(state_path)
        return service, training

    async def _sampler_for_current_weights(self):
        from ttt_discover.rl.train import _sampling_retry_config
        return await self.training.save_weights_and_get_sampling_client_async(retry_config=_sampling_retry_config())

    async def _prepare(self, tg) -> tuple[list, dict]:
        """One group's training datums (the tvg recipe: advantages, TTD_REJECT_TRUNCATED, train_max_seq / OOV drops),
        in a worker thread with its own loop (CPU work; no Tinker call with KL 0), so sampling coroutines keep going."""
        from ttt_discover.rl.train import prepare_minibatch
        from ttt_discover.tinker_utils.misc_utils import get_tokenizer
        s = self.settings

        def run():
            return asyncio.run(prepare_minibatch(
                [tg.env_group_builder()], [tg.group], get_tokenizer(self.spec.model_name), self.service,
                model_name=self.spec.model_name, kl_penalty_coef=0.0, log_path=None,
                train_step=s.start_step + self.version, adv_estimator=s.adv_estimator,
                adv_estimator_beta=s.adv_estimator_beta, train_max_seq=s.train_max_seq,
                context_window=self.spec.context_window))
        return await asyncio.to_thread(run)

    async def _enqueue_fb(self, data):
        from ttt_discover.rl.train import enqueue_forward_backward
        return await enqueue_forward_backward(self.training, data, self.settings.loss_fn)

    async def _consume_fb(self, fut) -> None:
        """v6: retrieve one enqueued forward_backward (the trainer already runs it). Bounded: a future that never
        completes (trainer hang, lost request) becomes a stream error (fatal at the next update) instead of a feeder
        stalled below groups_per_update forever."""
        from ttt_discover.rl.train import consume_forward_backward
        try:
            await asyncio.wait_for(consume_forward_backward(fut), FB_RETRIEVE_TIMEOUT)
        except asyncio.TimeoutError:
            raise TimeoutError(f'forward_backward not retrieved within {FB_RETRIEVE_TIMEOUT:.0f} s') from None

    async def _optim(self, futs) -> None:
        """optim_step after every queued fb (enqueue first: the server advances its queue on retrieve)."""
        from ttt_discover.rl.train import consume_forward_backward, consume_optim_step, enqueue_optim_step
        optim = await enqueue_optim_step(self.training, self.settings.learning_rate)
        for f in futs:
            await consume_forward_backward(f)
        await consume_optim_step(optim)

    async def _save(self, step: int):
        """(sampling client on the new weights, {state_path, sampler_path}): save state + sampler as checkpoint
        `step`; saving for the sampler commits the adapter on the trainer's ingress."""
        from ttt_discover.rl.train import save_checkpoint_and_get_sampling_client
        from ttt_discover.tinker_utils.misc_utils import get_last_checkpoint
        os.makedirs(self.settings.log_path, exist_ok=True)
        sampling, _ = await save_checkpoint_and_get_sampling_client(self.training, step, self.settings.log_path, 1)
        return sampling, get_last_checkpoint(self.settings.log_path) or {}

    async def _backup_generation(self) -> str | None:
        """GCS generation of settings.backup_db (changes on every upload); None if it cannot be read."""
        try:
            proc = await asyncio.create_subprocess_exec(
                'gcloud', 'storage', 'objects', 'describe', self.settings.backup_db, '--format=value(generation)',
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        except OSError as exc:      # gcloud missing / not executable (PATH): the wait warns and goes on, never fails
            logger.warning('%s: cannot run gcloud for %s: %s', self.adapter_name, self.settings.backup_db, exc)
            return None
        try:
            out, err = await asyncio.wait_for(proc.communicate(), 60)
        except asyncio.TimeoutError:
            proc.kill()
            return None
        if proc.returncode:
            logger.warning('%s: cannot read %s: %s', self.adapter_name, self.settings.backup_db, err.decode()[-200:])
            return None
        return out.decode().strip() or None

    async def _wait_for_writeback(self) -> dict:
        """Hold until the trainer's DB backup holds the checkpoint just saved, so a trainer lost mid-run restores
        it. The baseline is read after the save; an upload that finishes after that read may still have copied the
        DB before the save, but the NEXT upload started after it finished (the trainer syncs sequentially every
        ~60 s). So: two generation changes after the baseline (~1-2 min). On timeout warn and go on."""
        import time as _time
        s = self.settings
        if not s.backup_db:
            return {}
        t0 = _time.monotonic()
        deadline, base, changes = t0 + s.writeback_timeout, None, 0
        while True:
            g = await self._backup_generation()
            if g is not None:
                if base is None:
                    base = g
                elif g != base:
                    base, changes = g, changes + 1
                    if changes >= 2:
                        return dict(writeback_seconds=round(_time.monotonic() - t0, 1))
            if _time.monotonic() + s.writeback_poll > deadline:
                logger.warning('%s: update %d: %s did not show 2 uploads after the save within %.0f s (saw %d); '
                               'a trainer lost now would restore the previous checkpoint', self.adapter_name,
                               self.version, s.backup_db, s.writeback_timeout, changes)
                return dict(writeback_seconds=round(_time.monotonic() - t0, 1), writeback_timeout=True)
            await asyncio.sleep(s.writeback_poll)

    # ------------------------------------------------------------------ streaming
    def _stream_dir(self, version: int) -> str:
        return os.path.join(self.settings.log_path, 'stream', f'v{version:04d}')

    async def _stream(self, version: int, ext: str, index: int, tg) -> None:
        if version != self.version or self.cut:
            self.stream_stats['stale'] += 1
            return
        rewards = tg.group.get_total_rewards()
        if len(set(rewards)) <= 1:
            self.stream_stats['constant'] += 1   # zero advantage everywhere: no gradient (tvg skips its fb too)
            return
        try:
            data, metrics = await self._prepare(tg)
        except ValueError as exc:                # the estimator refused this group: deterministic, skip it
            logger.warning('%s: group %s_%d not trainable: %s', self.adapter_name, ext, index, exc)
            self.stream_stats['errors'] += 1
            return
        self.stream_stats['too_long'] += int(metrics.get('train/dropped_too_long', 0) or 0)
        if not data:
            return
        # Persist + enqueue run as their own task: a job cancelled meanwhile (sibling failure, timeout, publish)
        # cannot leave a pickle without its fb or an fb the trainer holds but nobody retrieves.
        await asyncio.shield(asyncio.ensure_future(self._persist_and_enqueue(version, ext, index, tg, data)))

    async def _persist_and_enqueue(self, version, ext, index, tg, data):
        async with self._lock:
            st = self.stream_stats
            if version != self.version or self.cut:
                st['stale'] += 1
                return
            path = os.path.join(self._stream_dir(version), f'{ext.replace(":", "_")}_{index:02d}.pkl')
            await asyncio.to_thread(_save_pickle, path, tg)
            self._futs.append(await self._enqueue_fb(data))
            st['groups'] += 1
            st['datums'] += len(data)
            st['files'] += 1

    async def _restream(self) -> None:
        """Resume: the accumulated gradient of the current version = its persisted groups, streamed again."""
        d = self._stream_dir(self.version)
        files = sorted(f for f in os.listdir(d) if f.endswith('.pkl')) if os.path.isdir(d) else []   # not *.tmp
        for name in files:
            tg = await asyncio.to_thread(_load_pickle, os.path.join(d, name))
            data, _ = await self._prepare(tg)
            if not data:
                continue
            while self.v6 and self._inflight >= self.inflight_fb and self._error is None:
                await asyncio.sleep(0.2)     # v6: the re-stream keeps the feeder's in-flight bound
            fut = await self._enqueue_fb(data)
            if self.v6:                  # counts toward G once retrieved, like a fed group
                self._spawn(self._consume(fut, name[:-len('.pkl')], len(data)))
            else:
                self._futs.append(fut)
                self.stream_stats['groups'] += 1
                self.stream_stats['datums'] += len(data)
        if files:
            logger.info('%s: re-streamed %d persisted groups of version %d', self.adapter_name, len(files),
                        self.version)

    async def _ensure_open(self):
        if self._opened is None:
            self._opened = asyncio.ensure_future(self._open())
        try:
            await asyncio.shield(self._opened)
        except Exception:
            self._opened = None              # a failed open is retried by the next caller
            raise

    def _model_id_file(self) -> str:
        return os.path.join(self.settings.log_path, 'momo_trainer_model_id')

    async def _unload_model(self, model_id: str) -> None:
        """Free a training model this run created earlier on the trainer (a previous incarnation's, left loaded when
        the runner stopped): two models of a 27B LoRA do not fit next to each other (Erdős Qwen OOM 2026-11-30)."""
        import httpx
        try:
            async with httpx.AsyncClient(timeout=30.0) as http:
                r = await http.post(self.settings.trainer_url.rstrip('/') + '/api/v1/unload_model',
                                    json={'model_id': model_id})
            logger.info('%s: unload of stale trainer model %s -> %s', self.adapter_name, model_id, r.status_code)
        except Exception as exc:  # noqa: BLE001  (best effort: a missing / already unloaded model is fine)
            logger.warning('%s: unload of stale trainer model %s failed: %r', self.adapter_name, model_id, exc)

    def _record_model_id(self) -> None:
        mid = getattr(self.training, 'model_id', None)
        if isinstance(mid, str) and mid:
            os.makedirs(self.settings.log_path, exist_ok=True)
            with open(self._model_id_file(), 'w') as f:
                f.write(mid)

    async def _open(self):
        if self.training is None:            # a failed first sampler save reuses this client on the next try
            try:
                stale = open(self._model_id_file()).read().strip()
            except OSError:
                stale = ''
            if stale:                        # this run's model from before a restart: free it first
                await self._unload_model(stale)
            self.service, self.training = await self._open_training_client(self.state_path)
            self._record_model_id()
        self.sampling = await self._sampler_for_current_weights()
        logger.info('%s: training client from %s (version %d), sampler saved', self.adapter_name, self.state_path,
                    self.version)
        async with self._lock:
            try:
                await self._restream()
            except BaseException:
                # some groups may already sit in this client's gradient: drop it, the retry starts from the state
                self.service = self.training = self.sampling = None
                self._futs = []
                for t in list(self._feeds):          # v6: re-streamed fbs being retrieved
                    t.cancel()
                self._trained = []
                raise
        self._pump()                             # v6: groups queued while the client was not open

    # ------------------------------------------------------------------ v6: priority queue, feeder, kill + restart
    def setup_v6(self, groups_per_update, inflight_fb, notify, drain_timeout: float = 0.0):
        self.v6 = True
        self.groups_per_update, self.inflight_fb, self._notify = int(groups_per_update), int(inflight_fb), notify
        # > 0: at an update, no new parent starts and the generations in flight FINISH (on v, search-only) before the
        # publish; only those still generating after drain_timeout are killed. 0: kill them at once (restart on v+1).
        self.drain_timeout = float(drain_timeout or 0.0)

    def ready(self):
        return self._error is not None or len(self._trained) >= self.groups_per_update

    def v6_stats(self):
        return dict(self.stream_stats, trained=len(self._trained), queued=len(self._heap), inflight=self._inflight)

    def _offer(self, version: int, gid: str, parent: dict, res: ParentResult) -> None:
        """A graded group: queue it for training if the current version sampled it and its rewards differ."""
        st = self.stream_stats
        st['graded'] += 1
        if version != self.version or self.cut:
            st['stale'] += 1          # an older version's (or graded after this version's cut): search only
            return
        rewards = list(res.trajectory.group.get_total_rewards())
        if len(set(rewards)) <= 1:
            st['constant'] += 1       # zero advantage everywhere: no gradient
            return
        valid = [c.value for c in res.children if c.value is not None]
        pv = parent.get('value')
        gain = max(valid) - float(pv) if valid and pv is not None else float('-inf')
        heapq.heappush(self._heap, (-gain, -(max(rewards) - min(rewards)), next(self._seq),
                                    _Queued(version, gid, res.trajectory)))
        st['queue_max'] = max(st['queue_max'], len(self._heap))
        self._pump()

    def _pump(self) -> None:
        """Feed the best queued groups while fewer than inflight_fb fbs are in flight and trained + in flight < G."""
        if not self.v6:
            return
        while (self._heap and not self.cut and not self._closing and self._error is None
               and self.training is not None and self._inflight < self.inflight_fb
               and len(self._trained) + self._inflight < self.groups_per_update):
            q = heapq.heappop(self._heap)[-1]
            if q.version != self.version:
                self.stream_stats['stale'] += 1
                continue
            self._spawn(self._feed(q))

    def _spawn(self, coro) -> None:
        self._inflight += 1
        t = asyncio.ensure_future(self._tracked(coro))
        self._feeds.add(t)
        t.add_done_callback(self._feeds.discard)

    async def _tracked(self, coro) -> None:
        """One fb in flight. A failure (enqueue / retrieve) stops training: ready() turns True, train() raises it."""
        try:
            await coro
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.error('%s: training stream failed: %r', self.adapter_name, exc)
            if self._error is None:
                self._error = exc
        finally:
            self._inflight -= 1
            if self.ready() and self._notify is not None and not self._closing:
                self._notify()
            self._pump()

    async def _feed(self, q: _Queued) -> None:
        st = self.stream_stats
        try:
            data, metrics = await self._prepare(q.tg)
        except ValueError as exc:                # the estimator refused this group: deterministic, skip it
            logger.warning('%s: group %s not trainable: %s', self.adapter_name, q.gid, exc)
            st['errors'] += 1
            return
        st['too_long'] += int(metrics.get('train/dropped_too_long', 0) or 0)
        if not data:
            return
        async with self._lock:                   # ordered against the update's cut
            if q.version != self.version or self.cut:
                st['stale'] += 1
                return
            await asyncio.to_thread(_save_pickle, os.path.join(self._stream_dir(q.version), f'{q.gid}.pkl'), q.tg)
            fut = await self._enqueue_fb(data)
            st['files'] += 1
        await self._consume(fut, q.gid, len(data))

    async def _consume(self, fut, gid: str, n_datums: int) -> None:
        await self._consume_fb(fut)
        self._trained.append(gid)
        self.stream_stats['groups'] += 1
        self.stream_stats['datums'] += n_datums

    def _kill(self, lv: _Live) -> None:
        if lv.killed:
            return
        lv.killed = True
        if lv.started is not None:               # it had generated: count the generation thrown away
            self.kills['n'] += 1
            self.kills['seconds'] += time.monotonic() - lv.started
        if lv.task is not None and not lv.task.done():
            lv.task.cancel()

    async def _rollout_v6(self, ext: str, index: int, parent: dict, children: int) -> ParentResult:
        """One parent's rollout + grade on the current version. Killed by a publish while generating: wait for the
        new weights and start again from scratch. Any other cancellation (job timeout, SIGTERM, sibling failure)
        propagates as before."""
        while True:
            await self._gate.wait()
            lv = _Live(self.version)
            lv.task = asyncio.ensure_future(_rollout_parent(
                self.spec, self._env_type, _GenTracker(self.sampling, lv, self), parent, children,
                self.settings.start_step + lv.version))
            self._live.add(lv)
            try:
                res = await lv.task
            except asyncio.CancelledError:
                if asyncio.current_task().cancelling() or not lv.killed:
                    raise
                logger.info('%s: parent %s of %s killed by the publish of version %d: restarting', self.adapter_name,
                            parent.get('id'), ext, lv.version + 1)
                continue
            finally:
                self._live.discard(lv)
            self._versions[ext] = max(self._versions.get(ext, 0), lv.version)
            res.v6_version = lv.version          # offered by expand() once the whole job succeeded
            return res

    async def _train_v6(self, hooks) -> dict:
        t0 = time.monotonic()
        if self._error is not None:
            raise RuntimeError(f'{self.adapter_name}: training stream failed: {self._error!r}') from self._error
        async with self._lock:
            self.cut = True                      # no fb of this version starts any more
        await asyncio.gather(*list(self._feeds), return_exceptions=True)
        if self._error is not None:
            raise RuntimeError(f'{self.adapter_name}: training stream failed: {self._error!r}') from self._error
        groups = list(self._trained)
        if not groups:                           # (not READY: nothing to step on) keep the version, feed again
            self.cut = False
            self._pump()
            return dict(skipped='no trained group', **_pre(self.stream_stats))
        await self._optim([])                    # every fb was retrieved already
        t_optim = time.monotonic()
        drained, t_drain = 0, time.monotonic()
        if getattr(self, 'drain_timeout', 0.0):
            # drain: no new parent starts; generations in flight finish on v (their groups are search-only, the farm
            # swap at the save would otherwise cancel them); two quiet checks in a row (a parent between its two
            # sample_async phases is briefly idle) or the timeout end it
            self._gate.clear()
            drained = sum(1 for lv in self._live if lv.active > 0 and not lv.killed)
            quiet = 0
            while quiet < 2 and time.monotonic() - t_drain < self.drain_timeout:
                quiet = quiet + 1 if not any(lv.active > 0 and not lv.killed for lv in self._live) else 0
                await asyncio.sleep(0.5 if quiet < 2 else 0)
            if drained:
                logger.info('%s: drained %d in-flight generations in %.0f s before the publish', self.adapter_name,
                            drained, time.monotonic() - t_drain)
        t_drained = time.monotonic()
        # kill + restart: from here no parent generates on version v (the tracker kills late callers too)
        self._publishing = True
        self._gate.clear()
        victims = [lv for lv in self._live if lv.active > 0 and not lv.killed]
        for lv in victims:
            self._kill(lv)
        try:
            if victims:
                _, pending = await asyncio.wait([lv.task for lv in victims], timeout=120.0)
                if pending:
                    logger.warning('%s: %d killed generations still unwinding after 120 s', self.adapter_name,
                                   len(pending))
            t_kill = time.monotonic()
            step = self.settings.start_step + self.version + 1
            sampling, ckpt = await self._save(step)
            if not ckpt.get('state_path'):
                raise RuntimeError(f'{self.adapter_name}: update saved no state (checkpoints.jsonl in '
                                   f'{self.settings.log_path})')
            # groups an earlier incarnation persisted for v+1 (it crashed after this publish): not this run's
            await asyncio.to_thread(shutil.rmtree, self._stream_dir(self.version + 1), True)
            stats, dropped = dict(self.stream_stats), len(self._heap)
            self._heap = []                      # old-version groups never fed: search-only
            self.sampling = sampling
            self.version += 1
            self.state_path, self.sampler_path = ckpt['state_path'], ckpt.get('sampler_path')
            self._reset_stream()
        finally:
            self._publishing = False
            self._gate.set()                     # killed parents restart on the new weights (or, failed, the old)
        for s in self.sessions.values():
            s.recheck()                          # the trainer's save ended the phase: reopen it now
        t_pub = time.monotonic()
        await hooks.after_publish()
        kills = dict(n=self.kills['n'] - self._kills_reported['n'],
                     seconds=self.kills['seconds'] - self._kills_reported['seconds'])
        self._kills_reported = dict(self.kills)
        wb = await self._wait_for_writeback()    # before MOMO's checkpoint names this state
        return _pre(stats) | dict(
            **wb, n_groups=len(groups), groups=groups, version=self.version, step=step,
            optim_seconds=round(t_optim - t0, 1), kill_seconds=round(t_kill - t_optim, 1),
            save_seconds=round(t_pub - t_kill, 1), publish_seconds=round(t_pub - t0, 1),
            killed_generations=kills['n'], killed_generation_seconds=round(kills['seconds'], 1),
            drained_generations=drained, drain_seconds=round(t_drained - t_drain, 1),
            stale_dropped=dropped, stale_groups=stats['stale'] + dropped, queue_max=stats['queue_max'],
            state_path=self.state_path, sampler_path=self.sampler_path)

    # ------------------------------------------------------------------ MOMO
    def session(self, adapter, children):
        if adapter.name not in self.sessions:
            from .ingress import IngressSession, phase_prefix
            self.sessions[adapter.name] = IngressSession(
                self.ingress_for[adapter.name], None, prefix=phase_prefix(self.phase_namespace, adapter.name),
                expected_n=children, linger=self.linger)
        return self.sessions[adapter.name]

    def job_version(self, ext):
        return self._versions.pop(ext, None)

    async def expand(self, adapter, parents, children):
        from .runner import JOB_ID
        if adapter.name != self.adapter_name:
            raise ValueError(f'trainable expander for {self.adapter_name} got adapter {adapter.name}')
        self.prepare()
        await self._ensure_open()                  # before the phase: begin needs a committed adapter
        ext = JOB_ID.get() or ''
        version, client = self.version, self.sampling
        self._versions[ext] = version
        if self.v6:
            async with self.session(adapter, children).job():
                results = await gather_or_cancel([self._rollout_v6(ext, i, p, children) for i, p in enumerate(parents)])
            # Only a job that succeeded as a whole feeds the trainer (a failed / timed-out job is refunded and its
            # children never reach the pool, so its groups must not reach the gradient either).
            for i, (p, res) in enumerate(zip(parents, results)):
                if res.trajectory is not None:
                    self._offer(getattr(res, 'v6_version', -1), f'{ext.replace(":", "_")}_{i:02d}', p, res)
            return results

        async def one(i, p):
            res = await _rollout_parent(self.spec, self._env_type, client, p, children,
                                        self.settings.start_step + version)
            if res.trajectory is not None:
                await self._stream(version, ext, i, res.trajectory)
            return res
        async with self.session(adapter, children).job():
            return await gather_or_cancel([one(i, p) for i, p in enumerate(parents)])

    async def train(self, job_ids, hooks):
        import time as _time
        self.prepare()
        await self._ensure_open()
        if self.v6:
            return await self._train_v6(hooks)
        t0 = _time.monotonic()
        async with self._lock:
            self.cut = True
            futs = list(self._futs)
        if not futs:
            stats = dict(self.stream_stats)
            self._reset_stream()
            return dict(skipped='no streamed datum (constant / dropped groups)', n_jobs=len(job_ids), **_pre(stats))
        await self._optim(futs)
        t_optim = _time.monotonic()
        await hooks.before_publish()             # this model's in-flight jobs cancelled: the ingress is idle
        t_cancel = _time.monotonic()
        step = self.settings.start_step + self.version + 1
        sampling, ckpt = await self._save(step)
        if not ckpt.get('state_path'):
            raise RuntimeError(f'{self.adapter_name}: update saved no state (checkpoints.jsonl in '
                               f'{self.settings.log_path})')
        self.sampling = sampling
        self.version += 1
        self.state_path, self.sampler_path = ckpt['state_path'], ckpt.get('sampler_path')
        stats = dict(self.stream_stats)          # incl. groups graded during the update (stale: not streamed)
        self._reset_stream()
        await asyncio.to_thread(shutil.rmtree, self._stream_dir(self.version), True)
        t_pub = _time.monotonic()
        await hooks.after_publish()              # queued jobs start on the new version
        wb = await self._wait_for_writeback()    # before MOMO's checkpoint names this state
        return dict(**wb, n_jobs=len(job_ids), **_pre(stats), version=self.version, step=step,
                    optim_seconds=round(t_optim - t0, 1), cancel_seconds=round(t_cancel - t_optim, 1),
                    save_seconds=round(t_pub - t_cancel, 1), publish_seconds=round(t_pub - t0, 1),
                    state_path=self.state_path, sampler_path=self.sampler_path)

    def train_state(self):
        return dict(version=self.version, state_path=self.state_path, sampler_path=self.sampler_path)

    def restore_train_state(self, state):
        """Resume: the next use loads `state_path` with its optimizer, saves it for the sampler once and re-streams
        the persisted groups of this version."""
        self.version = int(state.get('version', 0))
        self.state_path = state.get('state_path') or self.settings.state_path
        self.sampler_path = state.get('sampler_path')
        self.service = self.training = self.sampling = None
        self._opened = None
        self._heap = []
        self._reset_stream()

    async def aclose(self):
        self._closing = True
        feeds = list(self._feeds)
        for t in feeds:
            t.cancel()
        await asyncio.gather(*feeds, return_exceptions=True)
        await super().aclose()


class IngressPublisher:
    """MOMO v7-train, where a trained adapter version is served: THAT adapter's own ingress (one ingress per adapter,
    max_loras == 1; the path MOMO-gen already uses). publish() uploads the new PEFT tar there; the ingress replaces its
    committed adapter and the adapter's leased farms get the new one at the next phase (ingress.IngressSession.replace).
    Pluggable: a publisher for multi-LoRA engines (one farm pool serving all adapters, upload with
    previous_lora_name) only has to provide publish() and sampling_client()."""

    def session(self, exp: 'AdapterTrainExpander'):
        """The ingress session exp's jobs hold their phase with (job(), recheck(), replace(tar, digest), aclose())."""
        from .ingress import IngressSession, phase_prefix
        return IngressSession(exp.ingress_for[exp.adapter_name], exp.tar_path,
                              prefix=phase_prefix(exp.phase_namespace, exp.adapter_name), expected_n=exp._children,
                              linger=exp.linger)

    async def publish(self, exp: 'AdapterTrainExpander', tar_path: str, digest: str | None = None) -> str:
        """Make `tar_path` (sha256 `digest`) the served version of exp's adapter; return the lora name to sample."""
        return await exp.ingress_session().replace(tar_path, digest)

    def sampling_client(self, exp: 'AdapterTrainExpander', lora_name: str):
        from ttt_discover.rl.ensemble import DirectBaseSamplingClient
        return DirectBaseSamplingClient(exp.ingress_for[exp.adapter_name].rstrip('/'), lora_name)


class _AdapterIngress:
    """One adapter's side of its model's shared ingress.ModelIngressSession: the session surface
    AdapterTrainExpander uses (job, recheck, replace, aclose), bound to that adapter."""

    def __init__(self, shared, adapter_name: str):
        self.shared, self.adapter_name = shared, adapter_name

    def job(self):
        return self.shared.job(self.adapter_name)

    def recheck(self):
        self.shared.recheck()

    async def replace(self, tar_path: str, digest: str | None = None) -> str:
        return await self.shared.replace(self.adapter_name, tar_path, digest)

    async def aclose(self):
        await self.shared.aclose()


class ModelIngressPublisher(IngressPublisher):
    """MOMO v7-train on a MODEL-level ingress (spec models.<m>.ingress 'model' on a farm_train model; MOMO-gen's
    multi-LoRA serving): ONE ingress, one phase and one farm pool for all of the model's adapters; every leased farm
    holds all of them. One publisher per model, shared by its AdapterTrainExpanders (register()).

    publish() of adapter X uploads its new tar to the model ingress with previous_lora_name = X's served version
    (ingress.ModelIngressSession.replace): the ingress swaps X's slot on every leased farm and nothing else. The
    model's other adapters keep their phase, their requests and their versions. X's own generations were drained or
    killed by its expander before (the v6 kill window, as on the per-adapter path). On an ingress with a spare LoRA
    slot the swap is make-before-break (DESIGN.md): the farms load the new version next to the old one, an old-version
    request whose caller still waits finishes on the old version, and only those whose caller is gone (the killed
    ones) are cancelled; without a spare slot whatever of X's old version is still on the ingress is cancelled there
    and each farm drains before it swaps. The guarantees are AdapterTrainExpander's, unchanged: journal before
    the upload, adoption on restart if the ingress serves the journalled name, a sampling client on the new name,
    job versions.

    Before every phase open the session asks sync(): each adapter not yet open looks at its publish journal (an
    interrupted publish the ingress serves is adopted BEFORE the commit check, which would otherwise upload the
    older version over it), and every adapter's current tar is handed to the session."""

    def __init__(self, url: str, base_tars: dict[str, str], *, model_name: str, phase_namespace: str = 'momo',
                 linger: float = 120.0):
        self.url, self.base_tars = url, dict(base_tars)        # adapter name -> its step-12 tar (the ingress's own)
        self.model_name, self.phase_namespace, self.linger = model_name, phase_namespace, linger
        self.exps: dict[str, 'AdapterTrainExpander'] = {}
        self.shared = None

    def register(self, exp: 'AdapterTrainExpander') -> None:
        if exp.adapter_name not in self.base_tars:
            raise ValueError(f'{exp.adapter_name} is not an adapter of the model ingress {self.url}')
        self.exps[exp.adapter_name] = exp

    async def sync(self) -> None:
        for exp in self.exps.values():
            if exp.training is None:
                await exp._recover_publish()
            await asyncio.to_thread(self.shared.set_adapter, exp.adapter_name, exp.tar_path)

    def session(self, exp: 'AdapterTrainExpander'):
        if self.shared is None:
            from .ingress import ModelIngressSession, phase_prefix
            self.shared = ModelIngressSession(
                self.url, self.base_tars, prefix=phase_prefix(self.phase_namespace, 'model:' + self.model_name),
                expected_n=exp._children, linger=self.linger, before_ensure=self.sync)
        self.shared.set_adapter(exp.adapter_name, exp.tar_path)
        return _AdapterIngress(self.shared, exp.adapter_name)


class AdapterTrainExpander(TrainableFarmExpander):
    """MOMO v7-train: ONE trainable adapter of a TPU model. The model's adapters (its block seeds) share one trainer
    (multi-adapter trainer, rq4-local/nextgen/DESIGN_MULTILORA_TRAINER_20261203.md: K LoRA slots on one base,
    TUNIX_SAMPLER_PUBLISH=export) and each keeps its own frozen ingress for sampling. One of these per adapter, each
    with its own training client, stream directory and log path (out/train/<model>/<adapter>); a
    runner.AdapterSetExpander groups a model's.

    What differs from TrainableFarmExpander (v6 rules otherwise: priority queue, feeder, G trained groups, drain /
    kill + restart at the publish):
    - state: the adapter's step-12 TRAINING state comes from its own seed run. `source` ({model_id, checkpoint_id,
      archive_uri?, lora_seed?, lora_alpha?}) is registered on the shared trainer with POST /api/v1/import_checkpoint
      (idempotent) before the training client is created from it WITH optimizer; or `settings.state_path` names a
      state the trainer already knows.
    - sampling: never through the trainer (export mode refuses it). Version 0 is the adapter's step-12 tar on its
      ingress (committed by the ingress runner, exactly MOMO-gen's); the sampling client is a
      DirectBaseSamplingClient on that ingress with the current version's lora name.
    - where it is served: `publisher`. Default IngressPublisher: the adapter's OWN ingress. ModelIngressPublisher: the
      model's ONE model-level ingress (multi-LoRA serving), where a publish swaps only this adapter's slot.
    - publish (inside the v6 kill window, so nothing of this adapter generates): trainer save (state + sampler; the
      trainer writes <checkpoint>.peft.tar and pushes nothing) -> GET .../training_runs/<model_id>/checkpoints/<id>/peft
      into <log_path>/peft/ (sha256 checked) -> journal -> publisher.publish (upload to the adapter's ingress) -> new
      sampling client. Version v+1 = update v+1's tar; train_state() carries (version, state_path, sampler_path,
      peft_tar, lora_name).
    - serialized trainer steps: optim_step and save + export take `trainer_lock`, shared by the model's adapters, so
      two adapters never step or save at the same time on the trainer. The drain of an adapter's own generations and
      its ingress upload are outside the lock (they do not touch the trainer). forward_backwards of the adapters
      interleave; the trainer keeps one gradient accumulator per adapter.
    - committed groups only: expand() keeps a batch's graded groups; commit_job(ext) (the runner, when the batch's
      job commits) offers them to the queue; drop_job(ext) forgets them.
    - interrupted publish: the journal (<log_path>/publish.json) is written before the upload. A (re)start that finds
      the journal one version ahead of its own asks the ingress: if it serves the journal's adapter the update is
      adopted (version, state, tar; the old name is retired on the ingress and could not be sampled again), else the
      update is re-made from the persisted groups as in v6."""

    def __init__(self, spec: ModelSpec, settings: TrainSettings, adapter_name: str, *, ingress_url: str, tar_path: str,
                 trainer_lock: asyncio.Lock, source: dict | None = None, base_model: str | None = None,
                 publisher: IngressPublisher | None = None, phase_namespace: str = 'momo', linger: float = 120.0):
        if not source and not settings.state_path:
            raise ValueError(f'{adapter_name}: needs a state_path or an import source')
        super().__init__(spec, dataclasses.replace(settings, ingress_url=ingress_url), adapter_name,
                         phase_namespace=phase_namespace, linger=linger)
        self.source = dict(source) if source else None
        self.base_model = base_model or spec.model_name
        self.trainer_lock = trainer_lock
        self.publisher = publisher or IngressPublisher()
        if hasattr(self.publisher, 'register'):
            self.publisher.register(self)
        self._recover_lock = asyncio.Lock()              # _recover_publish: this adapter's open vs the publisher's sync
        self.base_tar = self.tar_path = tar_path      # the tar of the version expand() samples now
        self.lora_name: str | None = None
        self.state_path = settings.state_path or None    # None: imported at the first open
        self._children = 32
        self._held: dict[str, list] = {}                 # batch id -> graded groups waiting for their job's commit
        self.adopted = 0
        self.lock_wait_seconds = 0.0

    # ------------------------------------------------------------------ serving
    def ingress_session(self):
        if self.adapter_name not in self.sessions:
            self.sessions[self.adapter_name] = self.publisher.session(self)
        return self.sessions[self.adapter_name]

    def session(self, adapter, children):
        self._children = children
        return self.ingress_session()

    async def _sampler_for_current_weights(self):
        """The current version is served by the adapter's ingress (nothing is saved on the trainer for it)."""
        from .ingress import adapter_identity
        self.lora_name = (await asyncio.to_thread(adapter_identity, self.tar_path))[0]
        return self.publisher.sampling_client(self, self.lora_name)

    async def _ingress_committed(self) -> set[str]:
        import httpx
        async with httpx.AsyncClient() as http:
            r = await http.get(self.ingress_for[self.adapter_name].rstrip('/') + '/status', timeout=30.0)
            r.raise_for_status()
            st = r.json()
        return set(st.get('committed_adapters') or []) | ({st['committed']} if st.get('committed') else set())

    # ------------------------------------------------------------------ trainer calls (overridden by tests)
    async def _import_state(self) -> str:
        """Register the adapter's source state on the shared trainer; returns its tinker path."""
        import httpx
        src = self.source
        body = dict(model_id=src['model_id'], checkpoint_id=src['checkpoint_id'], base_model=self.base_model,
                    lora_rank=int(self.settings.lora_rank), lora_seed=int(src.get('lora_seed', 0)))
        if src.get('lora_alpha') is not None:
            body['lora_alpha'] = float(src['lora_alpha'])
        if src.get('archive_uri'):
            body['archive_uri'] = src['archive_uri']
        async with httpx.AsyncClient(timeout=httpx.Timeout(1900.0, connect=30.0)) as http:
            r = await http.post(self.settings.trainer_url.rstrip('/') + '/api/v1/import_checkpoint', json=body)
        if r.status_code >= 400:
            raise RuntimeError(f'{self.adapter_name}: import_checkpoint {src["model_id"]}/{src["checkpoint_id"]} '
                               f'refused {r.status_code}: {r.text[:300]}')
        out = r.json()
        logger.info('%s: imported %s (created %s, archive %s)', self.adapter_name, out.get('path'), out.get('created'),
                    out.get('archive'))
        return out['path']

    async def _fetch_peft(self, sampler_path: str, dest: str) -> str:
        """Download the PEFT tar the trainer exported for `sampler_path` (tinker://<model_id>/sampler_weights/<id>)
        to `dest`; returns its sha256 (checked against the trainer's X-Adapter-SHA256)."""
        import httpx
        model_id, checkpoint_id = _parse_sampler_path(sampler_path)
        url = (f'{self.settings.trainer_url.rstrip("/")}/api/v1/training_runs/{model_id}/checkpoints/{checkpoint_id}'
               '/peft')
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        tmp, h = dest + '.partial', hashlib.sha256()
        async with httpx.AsyncClient(timeout=httpx.Timeout(1800.0, connect=30.0)) as http:
            async with http.stream('GET', url) as r:
                if r.status_code >= 400:
                    await r.aread()
                    raise RuntimeError(f'{self.adapter_name}: no exported adapter at {url}: {r.status_code} '
                                       f'{r.text[:300]} (trainer without TUNIX_SAMPLER_PUBLISH=export?)')
                want = r.headers.get('x-adapter-sha256')
                with open(tmp, 'wb') as f:
                    async for chunk in r.aiter_bytes(1 << 20):
                        h.update(chunk)
                        f.write(chunk)
        if want and want != h.hexdigest():
            os.unlink(tmp)
            raise RuntimeError(f'{self.adapter_name}: adapter download from {url} is corrupt (sha256 mismatch)')
        os.replace(tmp, dest)
        return h.hexdigest()

    async def _save_state(self, step: int) -> dict:
        """Trainer: save state + sampler as checkpoint `step` (export mode: writes the PEFT tar, pushes nothing)."""
        _, ckpt = await TrainableFarmExpander._save(self, step)
        return ckpt

    async def _trainer_optim(self, futs) -> None:
        await TrainableFarmExpander._optim(self, futs)

    async def _optim(self, futs) -> None:
        t0 = time.monotonic()
        async with self.trainer_lock:
            self.lock_wait_seconds += time.monotonic() - t0
            await self._trainer_optim(futs)

    def _journal(self) -> str:
        return os.path.join(self.settings.log_path, 'publish.json')

    def _tar_for(self, version: int) -> str:
        return os.path.join(self.settings.log_path, 'peft', f'v{version:04d}.tar')

    async def _save(self, step: int):
        """The v7-train publish (called by _train_v6 inside its kill window): save + export on the trainer, fetch the
        tar, journal, upload to the adapter's ingress; returns (sampling client on the new version, checkpoint)."""
        version = self.version + 1
        t0 = time.monotonic()
        async with self.trainer_lock:
            self.lock_wait_seconds += time.monotonic() - t0
            ckpt = dict(await self._save_state(step))
            if not ckpt.get('state_path') or not ckpt.get('sampler_path'):
                raise RuntimeError(f'{self.adapter_name}: update saved no state / sampler (checkpoints.jsonl in '
                                   f'{self.settings.log_path})')
            tar = self._tar_for(version)
            sha = await self._fetch_peft(ckpt['sampler_path'], tar)
        t_fetch = time.monotonic()
        lora_name = f'frozen-{sha[:16]}'       # ingress.adapter_identity's name for this tar
        await asyncio.to_thread(_write_json, self._journal(), dict(
            version=version, step=step, state_path=ckpt['state_path'], sampler_path=ckpt['sampler_path'],
            peft_tar=tar, lora_name=lora_name, sha256=sha))
        served = await self.publisher.publish(self, tar, sha)
        self.tar_path, self.lora_name = tar, served
        self._last_publish = dict(peft_tar=tar, lora_name=served, adapter_sha256=sha,
                                  export_seconds=round(t_fetch - t0, 1),
                                  upload_seconds=round(time.monotonic() - t_fetch, 1))
        if version >= 3:                 # keep the served tar and the one before it (~0.8 GiB each)
            await asyncio.to_thread(_unlink, self._tar_for(version - 2))
        return self.publisher.sampling_client(self, served), ckpt

    async def _recover_publish(self) -> None:
        """An update whose publish was journalled but not checkpointed by the runner (module / class docstring)."""
        async with self._recover_lock:
            await self._recover_publish_locked()

    async def _recover_publish_locked(self) -> None:
        try:
            j = await asyncio.to_thread(_read_json, self._journal())
        except (OSError, ValueError):
            return
        if int(j.get('version', -1)) != self.version + 1 or not os.path.isfile(j.get('peft_tar') or ''):
            return
        if j.get('lora_name') not in await self._ingress_committed():
            logger.warning('%s: update %d was saved on the trainer but its adapter never reached the ingress: the '
                           'update is re-made from the persisted groups', self.adapter_name, j['version'])
            return
        logger.warning('%s: adopting update %d published before the last stop (ingress serves %s)', self.adapter_name,
                       j['version'], j['lora_name'])
        self.version = int(j['version'])
        self.state_path, self.sampler_path = j['state_path'], j.get('sampler_path')
        self.tar_path = j['peft_tar']
        self.adopted += 1
        self.sessions.pop(self.adapter_name, None)       # (not opened yet) rebuilt on the adopted tar
        self._reset_stream()

    async def _open(self):
        if self.training is None:
            await self._recover_publish()
            if self.source and self.version == 0:
                # (again at every start while the adapter is at its step-12 state: the call is idempotent, and a
                # trainer restarted without its database needs the registration back)
                self.state_path = await self._import_state()
        await super()._open()

    # ------------------------------------------------------------------ committed groups only
    def _offer(self, version, gid, parent, res) -> None:
        from .runner import JOB_ID
        self._held.setdefault(JOB_ID.get() or '', []).append((version, gid, parent, res))

    def commit_job(self, ext: str) -> None:
        for item in self._held.pop(ext, []):
            super()._offer(*item)

    def drop_job(self, ext: str) -> None:
        self._held.pop(ext, None)

    # ------------------------------------------------------------------ MOMO
    async def train(self, job_ids, hooks):
        self._last_publish, w0 = {}, self.lock_wait_seconds
        info = await super().train(job_ids, hooks)
        return dict(info, **self._last_publish,
                    trainer_lock_wait_seconds=round(self.lock_wait_seconds - w0, 1))

    def train_state(self):
        return dict(super().train_state(), peft_tar=None if self.tar_path == self.base_tar else self.tar_path,
                    lora_name=self.lora_name, source=self.source)

    def restore_train_state(self, state):
        super().restore_train_state(state)
        self.state_path = state.get('state_path') or self.settings.state_path or None
        self.tar_path = state.get('peft_tar') or self.base_tar
        if not os.path.isfile(self.tar_path):
            raise ValueError(f'{self.adapter_name}: the checkpoint names adapter tar {self.tar_path} (version '
                             f'{self.version}) but the file is gone')
        self.lora_name = None
        self.sessions.pop(self.adapter_name, None)
        self._held = {}


def _parse_sampler_path(path: str) -> tuple[str, str]:
    """tinker://<model_id>/sampler_weights/<checkpoint_id> or tinker://<model_id>/<checkpoint_id> (what the trainer
    returns with TUNIX_SAMPLER_PUBLISH=export; the API's load path accepts both) -> (model_id, checkpoint_id)."""
    rest = path.split('://', 1)[-1].strip('/').split('/')
    if len(rest) == 3 and rest[1] == 'sampler_weights' or len(rest) == 2:
        if all(rest):
            return rest[0], rest[-1]
    raise ValueError(f'not a sampler path: {path!r}')


def _write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f'{path}.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _read_json(path: str):
    with open(path) as f:
        return json.load(f)


def _unlink(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


def _pre(stats: dict) -> dict:
    return {f'stream_{k}': v for k, v in stats.items()} | dict(n_groups=stats['groups'], n_datums=stats['datums'])


def _save_pickle(path: str, obj) -> None:
    import pickle
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f'{path}.tmp'
    with open(tmp, 'wb') as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def _load_pickle(path: str):
    import pickle
    with open(path, 'rb') as f:
        return pickle.load(f)


class TinkerExpander(Expander):
    """Inkling-2-Mini via Tinker. `inkling_sample(parent_states, sampler_path, api_key, n)` is the per-job wrapper
    from the train-ink client: returns, per parent, a list of n graded children as
    (code, value_or_None, construction, observation). Adapter.ref = tinker sampler_path;
    Adapter.extra['api_key_env'] names the env var holding the key of the org that trained it."""

    def __init__(self, inkling_sample):
        self.inkling_sample = inkling_sample

    async def expand(self, adapter, parents, children):
        key = os.environ.get(adapter.extra.get('api_key_env', 'TINKER_API_KEY'), '')
        rows = await self.inkling_sample(parents, adapter.ref, key, children)
        out = []
        for p, kids in zip(parents, rows):
            out.append(ParentResult(p['id'], [ChildResult(code=c[0] or '', value=c[1], construction=c[2],
                                                          observation=c[3] or '') for c in kids]))
        return out


class HttpTinkerExpander(Expander):
    """Inkling-2-Mini via train-ink's HTTP shim (tpu/tinker_inkling/inkling_sample.py `serve <problem> <port>` on
    della-vis1, bound to 127.0.0.1, reached over an SSH tunnel). POST /sample with JSON
    {parent_states, sampler_path, api_key, n, job_id} -> {children: [[[code, value, construction, observation], ...], ...]}.
    api_key is a key NAME ('1', '2', '3', 'TAI', 'HARISH') resolved on vis1; raw keys never cross HTTP.
    Adapter.ref = tinker sampler_path; Adapter.extra['key_name'] = the org that trained the adapter.
    Values follow the tree convention (higher = better; None = invalid); children come back graded; a child dropped
    by grading infrastructure comes back as (None, None, None, '[dropped: ...]') and counts as invalid.
    job_id = runner.JOB_ID ('<block>:<job>'; a retried job is a new dispatch with a new id): the shim keeps each
    job's rollout groups under it.

    MOMO-train (train_url set, one trainable adapter): /sample sends the CURRENT sampler_path (the adapter's step-12
    sampler until the first update; recorded per job with its version) and the job_id (only then: v1/v2 payloads are
    unchanged); train(job_ids, hooks) POSTs {adapter, job_ids, base_sampler_path, expected_update} to train_url + '/train' and reads {update,
    sampler_path, state_path, n_streamed_groups, n_datums, n_stale/late/constant/refused_groups, seconds}. The shim
    streams fb per graded group (its own Tinker training client) and /train is cut + optim + save + publish. The shim is idempotent per job_ids, so a lost
    reply (transport error, 5xx, 429) is retried IN PLACE with the same job ids for up to train_retry_seconds; any
    other 4xx (409 guards, 404 unknown jobs, 400 bad body) is fatal. skipped: true or 0 groups = a skipped update
    (sampler and version kept). /sample keeps running during /train (old version); when the reply arrives the new
    sampler is ready: hooks.before_publish() (the runner cancels Inkling's in-flight jobs), swap, hooks.after_publish().
    MOMO-train v6: unchanged here; the runner calls train() once its committed current-version Inkling jobs hold
    >= groups_per_update groups with reward spread, and its before_publish cancels nothing: jobs in flight at the
    publish finish on the old sampler and are search-only (the shim marks their groups stale)."""

    def __init__(self, url: str, timeout: float = 3 * 3600.0 + 300, *, train_url: str | None = None,
                 train_adapter: str | None = None, train_ref: str | None = None, train_retry_seconds: float = 1800.0,
                 retry_delay: float = 5.0, send_adapter: bool = False):   # timeout >= the runner's job timeout
        self.url = url.rstrip('/') + '/sample'
        self.timeout = timeout
        # MOMO v7-train (one of these per trainable Inkling adapter): /sample also names the adapter, so one shim
        # process may train several adapters (rq4-local/nextgen/SHIM_MULTIADAPTER_TRAIN_API.md). Off: v6 payloads.
        self.send_adapter = send_adapter
        self.train_url = train_url.rstrip('/') + '/train' if train_url else None
        self.train_adapter = train_adapter
        self.train_ref = train_ref                   # the trainable adapter's step-12 sampler_path
        self.train_retry_seconds, self.retry_delay = train_retry_seconds, retry_delay
        self.trainable = bool(train_url)
        self.sampler_path: str | None = None       # newest trained sampler (None = the adapter's own ref)
        self.state_path: str | None = None
        self.version = 0
        self._versions: dict[str, int] = {}

    def job_version(self, ext):
        return self._versions.pop(ext, None)

    async def expand(self, adapter, parents, children):
        # An async client, so a job timeout or SIGTERM cancels the call at once (closing the connection). The earlier
        # urllib-in-a-thread call could not be cancelled: on SIGTERM the run waited for it and was SIGKILLed (11-27).
        import httpx
        from .runner import JOB_ID
        key_name = adapter.extra.get('key_name')
        if not key_name:
            raise ValueError(f'adapter {adapter.name}: extra.key_name (Tinker org key name) is required')
        if self.trainable and adapter.name != self.train_adapter:
            raise ValueError(f'trainable inkling expander for {self.train_adapter} got adapter {adapter.name}')
        payload = {'parent_states': parents, 'sampler_path': self.sampler_path or adapter.ref, 'api_key': key_name,
                   'n': children}
        if self.trainable and JOB_ID.get():
            payload['job_id'] = JOB_ID.get()
            self._versions[JOB_ID.get()] = self.version
            if self.send_adapter:
                payload['adapter'] = self.train_adapter
        t_dispatch = time.time()
        async with httpx.AsyncClient(timeout=httpx.Timeout(self.timeout, connect=30.0)) as http:
            r = await http.post(self.url, json=payload)
            r.raise_for_status()
            out = r.json()
        rows = out['children']
        if len(rows) != len(parents):
            raise RuntimeError(f'inkling shim returned {len(rows)} rows for {len(parents)} parents')
        # jobs.jsonl timestamps: the shim generates and grades the whole batch behind one call, so every parent of
        # the batch has the call's times and no generation-done time
        timing = dict(t_dispatch=t_dispatch, t_gen_done=None, t_graded=time.time())
        # a 5th element (shims from momo-v7gen on) = where the child was graded; older shims send 4
        return [ParentResult(p['id'], [ChildResult(code=c[0] or '', value=c[1], construction=c[2],
                                                   observation=c[3] or '',
                                                   grading=grading_of(c[4]) if len(c) > 4 else None) for c in kids],
                             timing=dict(timing))
                for p, kids in zip(parents, rows)]

    async def train(self, job_ids, hooks):
        import httpx
        if not self.train_url:
            raise RuntimeError('inkling expander has no train_url')
        import time as _time
        payload = {'adapter': self.train_adapter, 'job_ids': list(job_ids),
                   'base_sampler_path': self.sampler_path or self.train_ref, 'expected_update': self.version + 1}
        deadline, delay = _time.monotonic() + self.train_retry_seconds, self.retry_delay
        async with httpx.AsyncClient(timeout=httpx.Timeout(self.timeout, connect=30.0)) as http:
            while True:
                try:
                    r = await http.post(self.train_url, json=payload)
                    if r.status_code < 400:
                        out = r.json()
                        break
                    if r.status_code != 429 and r.status_code < 500:
                        raise RuntimeError(f'inkling /train refused {r.status_code}: {r.text[:300]}')
                    reason = f'{r.status_code} {r.text[:200]}'
                except (httpx.TransportError, ValueError) as exc:     # lost reply: same job ids again
                    reason = f'{type(exc).__name__}: {exc}'
                if _time.monotonic() + delay > deadline:
                    raise RuntimeError(f'inkling /train for {len(job_ids)} jobs failed: {reason}')
                logger.warning('inkling /train: %s; retrying the same %d job ids in %.0f s', reason, len(job_ids),
                               delay)
                await asyncio.sleep(delay)
                delay = min(60.0, delay * 2)
        n_groups = out.get('n_streamed_groups', out.get('n_groups'))
        if out.get('skipped') or not n_groups:   # no step, no new version
            return dict(skipped=str(out.get('reason') or 'shim trained on 0 groups'), n_groups=n_groups or 0,
                        n_datums=out.get('n_datums'), shim_update=out.get('update'), version=self.version)
        if not out.get('sampler_path'):
            raise RuntimeError(f'inkling /train returned no sampler_path: {str(out)[:300]}')
        await hooks.before_publish()             # Inkling's in-flight jobs (old version) cancelled
        self.sampler_path = out['sampler_path']
        self.state_path = out.get('state_path') or self.state_path
        self.version += 1
        await hooks.after_publish()              # queued Inkling jobs start on the new sampler
        return dict(n_groups=n_groups, n_datums=out.get('n_datums'), stream_constant=out.get('n_constant_groups'),
                    stream_stale=out.get('n_stale_groups'), stream_late=out.get('n_late_groups'),
                    stream_refused=out.get('n_refused_groups'),
                    trainer_seconds=out.get('seconds'), shim_update=out.get('update'), version=self.version,
                    state_path=self.state_path, sampler_path=self.sampler_path)

    def train_state(self):
        return dict(version=self.version, sampler_path=self.sampler_path, state_path=self.state_path)

    def restore_train_state(self, state):
        self.version = int(state.get('version', 0))
        self.sampler_path = state.get('sampler_path')
        self.state_path = state.get('state_path')
