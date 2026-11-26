"""Expander backends: turn one MOMO job (adapter + parents) into graded children.

FarmExpander  TPU models (Gemma / Qwen / Muse) through a remote-only ingress (the one local_notrain runs), exactly the
              tvg frozen-adapter path: upload the HF-PEFT tar to /skyrl/v1/upload_lora_adapter, sample with
              ttt_discover's DirectBaseSamplingClient, roll out + grade each parent's group with the client's own
              do_group_rollout_and_filter_constant_reward (per-model two-phase completer, env.step parsing, grading
              transport). Children are captured by a per-call sampler shim instead of a PUCT sampler.
TinkerExpander Inkling-2-Mini on Tinker: calls a per-job sampling function supplied by the train-ink client
              (`inkling_sample`), then grades with the same env.step path.

Both import ttt_discover / tinker lazily, so the core (pool, select, runner) stays testable without them.
NOT YET RUN ON HARDWARE. See DESIGN.md for what each piece needs.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import os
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
    num_cpus_per_task: int = 2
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
                        log_path=spec.log_path, member_tag=None)
    renderer = renderers.get_renderer(spec.renderer_name, tokenizer=get_tokenizer(spec.model_name))
    ds = SingleProblemDataset(config=cfg, renderer=renderer, sampler=cap)
    state = state_from_dict(parent, state_type=env_type.state_type)
    builder = ds._make_env_group_builder(state, n)
    await do_group_rollout_and_filter_constant_reward(
        sampling_client, builder, spec.temperature, False, step_idx=step_idx, model_name=spec.model_name,
        phase1_max_tokens=spec.phase1_max_tokens, context_window=spec.context_window)
    return ParentResult(parent['id'], _to_children(cap.children, n))


class FarmExpander(Expander):
    """One remote-only ingress per model; adapters uploaded once (lora_name frozen-<sha16>, as the tvg runs).
    The ingress must allow as many adapters as this model has (inference.max_loras >= 3), or run one ingress per
    adapter and pass urls per adapter (ingress_for)."""

    def __init__(self, spec: ModelSpec, ingress_for: dict[str, str]):
        self.spec = spec
        self.ingress_for = ingress_for          # adapter.name -> ingress base url
        self.clients: dict[str, object] = {}
        self._env_type = None
        self._lock = asyncio.Lock()
        self.step_idx = 12

    async def _client(self, adapter: Adapter):
        async with self._lock:
            if adapter.name in self.clients:
                return self.clients[adapter.name]
            import httpx
            from ttt_discover.rl.ensemble import DirectBaseSamplingClient
            url = self.ingress_for[adapter.name].rstrip('/')
            with open(adapter.ref, 'rb') as f:
                digest = hashlib.file_digest(f, 'sha256').hexdigest()
            name = f'frozen-{digest[:16]}'

            async def chunks():
                with open(adapter.ref, 'rb') as stream:
                    while chunk := await asyncio.to_thread(stream.read, 1024 ** 2):
                        yield chunk
            async with httpx.AsyncClient(timeout=1800.0) as http:
                r = await http.post(url + '/skyrl/v1/upload_lora_adapter', params={'lora_name': name},
                                    headers={'X-Adapter-SHA256': digest, 'Content-Type': 'application/x-tar'},
                                    content=chunks())
                if r.status_code >= 400:
                    raise RuntimeError(f'adapter upload {adapter.name} -> {url}: {r.status_code} {r.text[:300]}')
            self.clients[adapter.name] = DirectBaseSamplingClient(url, name)
            return self.clients[adapter.name]

    async def expand(self, adapter, parents, children):
        if self._env_type is None:
            self._env_type = self.spec.env_type()
        client = await self._client(adapter)
        return list(await asyncio.gather(*[
            _rollout_parent(self.spec, self._env_type, client, p, children, self.step_idx) for p in parents]))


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

    def __init__(self, url: str, timeout: float = 7200.0):
        self.url = url.rstrip('/') + '/sample'
        self.timeout = timeout

    def _post(self, payload: dict) -> dict:
        import json
        import urllib.request
        req = urllib.request.Request(self.url, data=json.dumps(payload).encode(),
                                     headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    async def expand(self, adapter, parents, children):
        key_name = adapter.extra.get('key_name')
        if not key_name:
            raise ValueError(f'adapter {adapter.name}: extra.key_name (Tinker org key name) is required')
        out = await asyncio.to_thread(self._post, {'parent_states': parents, 'sampler_path': adapter.ref,
                                                   'api_key': key_name, 'n': children})
        rows = out['children']
        if len(rows) != len(parents):
            raise RuntimeError(f'inkling shim returned {len(rows)} rows for {len(parents)} parents')
        return [ParentResult(p['id'], [ChildResult(code=c[0] or '', value=c[1], construction=c[2],
                                                   observation=c[3] or '') for c in kids])
                for p, kids in zip(parents, rows)]
