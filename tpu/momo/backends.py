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
    {parent_states, sampler_path, api_key, n} -> {children: [[[code, value, construction, observation], ...], ...]}.
    api_key is a key NAME ('1', '2', '3', 'TAI', 'HARISH') resolved on vis1; raw keys never cross HTTP.
    Adapter.ref = tinker sampler_path; Adapter.extra['key_name'] = the org that trained the adapter.
    Values follow the tree convention (higher = better; None = invalid); children come back graded."""

    def __init__(self, url: str, timeout: float = 3 * 3600.0 + 300):   # >= the runner's job timeout
        self.url = url.rstrip('/') + '/sample'
        self.timeout = timeout

    async def expand(self, adapter, parents, children):
        # An async client, so a job timeout or SIGTERM cancels the call at once (closing the connection). The earlier
        # urllib-in-a-thread call could not be cancelled: on SIGTERM the run waited for it and was SIGKILLed (11-27).
        import httpx
        key_name = adapter.extra.get('key_name')
        if not key_name:
            raise ValueError(f'adapter {adapter.name}: extra.key_name (Tinker org key name) is required')
        payload = {'parent_states': parents, 'sampler_path': adapter.ref, 'api_key': key_name, 'n': children}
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
