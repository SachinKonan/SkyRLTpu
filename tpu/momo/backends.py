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
    do_group_rollout_and_filter_constant_reward and its EnvGroupBuilder. Pickled per job (runner.save_groups)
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

    expand(): sample with the CURRENT sampling client (tinker SamplingClient of the trainer) inside the phase.
    train(groups): end the phase (save_weights_for_sampler ends it and waits for active == 0 anyway; begin is
    refused while updating), ttt_discover's do_train_step_and_get_sampling_client (prepare_minibatch: advantages,
    TTD_REJECT_TRUNCATED, train_max_seq drop; forward_backward + optim_step; save state + sampler, save_every=1),
    swap in the returned sampling client; the next job opens a new phase. First use (or resume): load the state,
    then save_weights_and_get_sampling_client ONCE so a fresh trainer ingress has a committed adapter.
    The tinker ServiceClient (and its session heartbeat) is kept for the whole run: the trainer unloads a model
    whose session is silent for 1800 s."""
    trainable = True

    def __init__(self, spec: ModelSpec, settings: TrainSettings, adapter_name: str, *, phase_namespace: str = 'momo',
                 linger: float = 120.0):
        super().__init__(spec, {adapter_name: settings.ingress_url or settings.trainer_url},
                         phase_namespace=phase_namespace, linger=linger)
        self.settings = settings
        self.adapter_name = adapter_name
        self.state_path = settings.state_path
        self.sampler_path: str | None = None
        self.version = 0                 # updates applied
        self.service = self.training = self.sampling = None
        self.train_cfg = None
        self._lock = asyncio.Lock()

    # ------------------------------------------------------------------ trainer calls (overridden by tests)
    async def _open_training_client(self, state_path: str):
        import tinker
        service = tinker.ServiceClient(base_url=self.settings.trainer_url)
        training = await service.create_training_client_from_state_with_optimizer_async(state_path)
        return service, training

    async def _sampler_for_current_weights(self):
        from ttt_discover.rl.train import _sampling_retry_config
        return await self.training.save_weights_and_get_sampling_client_async(retry_config=_sampling_retry_config())

    def _config(self):
        from ttt_discover.rl.train import Config
        from ttt_discover.tinker_utils.dataset_builder import DatasetConfig, get_single_problem_dataset_builder
        s, m = self.settings, self.spec
        os.makedirs(s.log_path, exist_ok=True)
        dcfg = DatasetConfig(problem_type=m.problem_type, env_type=self._env_type, batch_size=1,
                             model_name_for_tokenizer=m.model_name, renderer_name=m.renderer_name, group_size=1,
                             num_cpus_per_task=m.num_cpus_per_task, eval_timeout=m.eval_timeout,
                             eval_backend=m.eval_backend, log_path=s.log_path, member_tag=None)
        return Config(env_type=self._env_type, problem_type=m.problem_type, learning_rate=s.learning_rate,
                      dataset_builder=get_single_problem_dataset_builder(dcfg), model_name=m.model_name,
                      lora_rank=s.lora_rank, temperature=m.temperature, kl_penalty_coef=s.kl_penalty_coef,
                      log_path=s.log_path, save_every=1, loss_fn=s.loss_fn, adv_estimator=s.adv_estimator,
                      adv_estimator_beta=s.adv_estimator_beta, remove_constant_reward_groups=False,
                      phase1_max_tokens=m.phase1_max_tokens, context_window=m.context_window,
                      train_max_seq=s.train_max_seq, tinker_base_url=s.trainer_url)

    async def _train_step(self, i_batch: int, groups: list):
        """(new sampling client, metrics, checkpoint row {state_path, sampler_path}) after one RL step."""
        from ttt_discover.rl.train import do_train_step_and_get_sampling_client
        from ttt_discover.tinker_utils.misc_utils import get_last_checkpoint, get_tokenizer
        if self.train_cfg is None:
            self.train_cfg = self._config()
        sampling, metrics = await do_train_step_and_get_sampling_client(
            self.train_cfg, i_batch, self.training, self.service, get_tokenizer(self.spec.model_name),
            [g.env_group_builder() for g in groups], [g.group for g in groups])
        return sampling, metrics, get_last_checkpoint(self.settings.log_path) or {}

    async def _count_datums(self, groups: list) -> tuple[int, dict]:
        """The datums prepare_minibatch would train on (advantages, TTD_REJECT_TRUNCATED, train_max_seq and OOV
        drops), without the KL pass. 0 -> the update is skipped instead of sending an empty forward_backward."""
        from ttt_discover.rl.train import prepare_minibatch
        from ttt_discover.tinker_utils.misc_utils import get_tokenizer
        s = self.settings
        data, metrics = await prepare_minibatch(
            [g.env_group_builder() for g in groups], [g.group for g in groups], get_tokenizer(self.spec.model_name),
            self.service, model_name=self.spec.model_name, kl_penalty_coef=0.0, log_path=None, train_step=None,
            adv_estimator=s.adv_estimator, adv_estimator_beta=s.adv_estimator_beta, train_max_seq=s.train_max_seq,
            context_window=self.spec.context_window)
        return len(data), metrics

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

    # ------------------------------------------------------------------ MOMO
    def session(self, adapter, children):
        if adapter.name not in self.sessions:
            from .ingress import IngressSession, phase_prefix
            self.sessions[adapter.name] = IngressSession(
                self.ingress_for[adapter.name], None, prefix=phase_prefix(self.phase_namespace, adapter.name),
                expected_n=children, linger=self.linger)
        return self.sessions[adapter.name]

    async def _current_sampler(self):
        async with self._lock:
            if self.training is None:          # a failed first sampler save reuses this client on the next try
                self.service, self.training = await self._open_training_client(self.state_path)
            if self.sampling is None:
                self.sampling = await self._sampler_for_current_weights()
                logger.info('%s: training client from %s (update %d), sampler saved', self.adapter_name,
                            self.state_path, self.version)
            return self.sampling

    async def expand(self, adapter, parents, children):
        if adapter.name != self.adapter_name:
            raise ValueError(f'trainable expander for {self.adapter_name} got adapter {adapter.name}')
        self.prepare()
        client = await self._current_sampler()          # before the phase: begin needs a committed adapter
        async with self.session(adapter, children).job():
            return await gather_or_cancel([
                _rollout_parent(self.spec, self._env_type, client, p, children, self.settings.start_step + self.version)
                for p in parents])

    async def train(self, job_ids, groups):
        import time as _time
        self.prepare()
        await self._current_sampler()
        # No phase while the weights change: save_weights_for_sampler ends it anyway and begin is refused (409)
        # while the trainer updates; the next job opens a new phase on the new adapter.
        await asyncio.gather(*(s.aclose() for s in self.sessions.values()), return_exceptions=True)
        t0 = _time.monotonic()
        n_traj = sum(len(getattr(g.group, 'trajectories_G', ()) or ()) for g in groups)
        # Only groups with a reward spread are trained, as in the tvg runs (EnsembleConfig.remove_constant_reward_groups
        # = True): constant groups have zero centered advantage, cost forward_backward time and dilute the mean loss.
        live = [g for g in groups if len(set(g.group.get_total_rewards())) > 1] if groups and \
            hasattr(groups[0].group, 'get_total_rewards') else groups
        if not live:
            return dict(skipped='no group with a reward spread', n_groups=len(groups), n_trajectories=n_traj)
        try:
            n_datums, _ = await self._count_datums(live)
        except ValueError as exc:      # deterministic estimator failure on these groups: retrying cannot help
            logger.warning('%s: advantage estimator refused the batch: %s', self.adapter_name, exc)
            return dict(skipped=f'estimator: {exc}'[:300], n_groups=len(groups), n_trajectories=n_traj)
        if not n_datums:
            return dict(skipped='no datum left (truncation / train_max_seq / constant groups)', n_groups=len(groups),
                        n_trajectories=n_traj, n_datums=0)
        i_batch = self.settings.start_step + self.version
        sampling, metrics, ckpt = await self._train_step(i_batch, live)
        if not ckpt.get('state_path'):
            raise RuntimeError(f'{self.adapter_name}: update saved no state (checkpoints.jsonl in '
                               f'{self.settings.log_path})')
        self.sampling = sampling
        self.version += 1
        self.state_path, self.sampler_path = ckpt['state_path'], ckpt.get('sampler_path')
        num = {k: float(v) for k, v in (metrics or {}).items() if isinstance(v, (int, float))}
        wb = await self._wait_for_writeback()     # before MOMO's checkpoint names this state
        return dict(**wb, n_groups=len(groups), n_live_groups=len(live), n_trajectories=n_traj, n_datums=n_datums,
                    dropped_too_long=num.get('train/dropped_too_long', 0.0), dropped_oov=num.get('train/dropped_oov', 0.0),
                    seconds=round(_time.monotonic() - t0, 1), version=self.version, step=i_batch + 1,
                    state_path=self.state_path, sampler_path=self.sampler_path, metrics=num)

    def train_state(self):
        return dict(version=self.version, state_path=self.state_path, sampler_path=self.sampler_path)

    def restore_train_state(self, state):
        """Resume: the next use loads `state_path` with its optimizer and saves it for the sampler once."""
        self.version = int(state.get('version', 0))
        self.state_path = state.get('state_path') or self.settings.state_path
        self.sampler_path = state.get('sampler_path')
        self.service = self.training = self.sampling = None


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

    MOMO-train (train_url set, one trainable adapter): /sample always sends the NEWEST sampler_path (the adapter's
    step-12 sampler until the first update) and the job_id (only then: v1/v2 payloads are unchanged); train(job_ids)
    POSTs {adapter, job_ids, base_sampler_path, expected_update} to train_url + '/train' and reads {update,
    sampler_path, state_path, n_groups, n_datums, n_dropped, seconds}. The shim is idempotent per job_ids, so a lost
    reply (transport error, 5xx, 429) is retried IN PLACE with the same job ids for up to train_retry_seconds; any
    other 4xx (409 guards, 404 unknown jobs, 400 bad body) is fatal. skipped: true or 0 groups = a skipped update
    (sampler and version kept)."""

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

    async def train(self, job_ids, groups):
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
        if out.get('skipped') or not out.get('n_groups'):   # no step, no new version (n_groups may be > 0 on a skip)
            return dict(skipped=str(out.get('reason') or 'shim trained on 0 groups'), n_groups=out.get('n_groups', 0),
                        n_datums=out.get('n_datums'), shim_update=out.get('update'), version=self.version)
        if not out.get('sampler_path'):
            raise RuntimeError(f'inkling /train returned no sampler_path: {str(out)[:300]}')
        self.sampler_path = out['sampler_path']
        self.state_path = out.get('state_path') or self.state_path
        self.version += 1
        # the shim's n_dropped = constant-reward groups (no learning signal), not over-length sequences
        return dict(n_groups=out.get('n_groups'), n_datums=out.get('n_datums'), constant_reward_dropped=out.get('n_dropped'),
                    trainer_seconds=out.get('seconds'), shim_update=out.get('update'), version=self.version,
                    state_path=self.state_path, sampler_path=self.sampler_path)

    def train_state(self):
        return dict(version=self.version, sampler_path=self.sampler_path, state_path=self.state_path)

    def restore_train_state(self, state):
        self.version = int(state.get('version', 0))
        self.sampler_path = state.get('sampler_path')
        self.state_path = state.get('state_path')
