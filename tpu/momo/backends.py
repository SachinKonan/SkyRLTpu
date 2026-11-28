"""Expander backends: turn one MOMO job (adapter + parents) into graded children.

FarmExpander  TPU models (Gemma / Qwen / Muse) through one remote-only ingress per adapter (local_notrain --driver
              ingress), the tvg frozen-adapter path: the ingress commits the HF-PEFT tar (frozen-<sha16>); MOMO keeps
              a borrowing phase open while the adapter has jobs (ingress.IngressSession), samples with
              ttt_discover's DirectBaseSamplingClient, rolls out + grades each parent's group with the client's own
              do_group_rollout_and_filter_constant_reward (per-model two-phase completer, env.step parsing, grading
              transport). Children are captured by a per-call sampler shim instead of a PUCT sampler.
TinkerExpander Inkling-2-Mini on Tinker: calls a per-job sampling function supplied by the train-ink client
              (`inkling_sample`), then grades with the same env.step path.

Both import ttt_discover / tinker lazily, so the core (pool, select, runner) stays testable without them.
NOT YET RUN ON HARDWARE. See DESIGN.md for what each piece needs.
"""
from __future__ import annotations

import asyncio
import logging
import os
import shutil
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


def _to_children(captured, n_samples: int) -> list[ChildResult]:
    kids = [ChildResult(code=getattr(s, 'code', '') or '', value=float(s.value),
                        construction=getattr(s, 'construction', None), observation=getattr(s, 'observation', '') or '',
                        timestep=getattr(s, 'timestep', None))
            for s in captured if getattr(s, 'value', None) is not None]
    kids += [ChildResult(code='', value=None)] * max(0, n_samples - len(kids))   # invalid / no state
    return kids


async def _rollout_parent(spec: ModelSpec, env_type, sampling_client, parent: dict, n: int, step_idx: int):
    from ttt_discover.tinker_utils.dataset_builder import DatasetConfig, SingleProblemDataset
    from ttt_discover.tinker_utils import renderers
    from ttt_discover.tinker_utils.misc_utils import get_tokenizer
    from ttt_discover.tinker_utils.state import state_from_dict
    from ttt_discover.rl.train import do_group_rollout_and_filter_constant_reward

    cap = CaptureSampler()
    cfg = DatasetConfig(problem_type=spec.problem_type, env_type=env_type, batch_size=1,
                        model_name_for_tokenizer=spec.model_name, renderer_name=spec.renderer_name, group_size=n,
                        num_cpus_per_task=spec.num_cpus_per_task, eval_timeout=spec.eval_timeout,
                        eval_backend=spec.eval_backend, log_path=spec.log_path, member_tag=None)
    renderer = renderers.get_renderer(spec.renderer_name, tokenizer=get_tokenizer(spec.model_name))
    ds = SingleProblemDataset(config=cfg, renderer=renderer, sampler=cap)
    state = state_from_dict(parent, state_type=env_type.state_type)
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
    out = ParentResult(parent['id'], _to_children(cap.children, n))
    if group is not None:      # kept for MOMO-train (runner persists it per job); ignored by the pool
        try:
            tags = list(builder.logging_tags())
        except Exception:
            tags = []
        out.trajectory = TrainGroup(group, builder, tags, parent['id'])
    return out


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
            return await gather_or_cancel([
                _rollout_parent(self.spec, self._env_type, client, p, children, self.step_idx) for p in parents])

    async def aclose(self):
        await asyncio.gather(*(s.aclose() for s in self.sessions.values()), return_exceptions=True)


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
    whose session is silent for 1800 s."""
    trainable = True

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
        self._reset_stream()

    def _reset_stream(self):
        self.cut = False                 # True from train() start until the swap: v's groups are no longer streamed
        self._futs: list = []            # fb futures of the current version
        self.stream_stats = dict(groups=0, datums=0, constant=0, stale=0, too_long=0, errors=0, files=0)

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
            if data:
                self._futs.append(await self._enqueue_fb(data))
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

    async def _open(self):
        if self.training is None:            # a failed first sampler save reuses this client on the next try
            self.service, self.training = await self._open_training_client(self.state_path)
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
                raise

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
        self._reset_stream()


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
    sampler is ready: hooks.before_publish() (the runner cancels Inkling's in-flight jobs), swap, hooks.after_publish()."""

    def __init__(self, url: str, timeout: float = 3 * 3600.0 + 300, *, train_url: str | None = None,
                 train_adapter: str | None = None, train_ref: str | None = None, train_retry_seconds: float = 1800.0,
                 retry_delay: float = 5.0):   # timeout >= the runner's job timeout
        self.url = url.rstrip('/') + '/sample'
        self.timeout = timeout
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
        async with httpx.AsyncClient(timeout=httpx.Timeout(self.timeout, connect=30.0)) as http:
            r = await http.post(self.url, json=payload)
            r.raise_for_status()
            out = r.json()
        rows = out['children']
        if len(rows) != len(parents):
            raise RuntimeError(f'inkling shim returned {len(rows)} rows for {len(parents)} parents')
        return [ParentResult(p['id'], [ChildResult(code=c[0] or '', value=c[1], construction=c[2],
                                                   observation=c[3] or '') for c in kids])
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
