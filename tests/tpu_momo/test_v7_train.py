"""MOMO v7-train on CPU (fake trainer, fake ingresses, fake Inkling shim): every adapter of a trainable model is a
training unit. Per-adapter grouping and update trigger (own COMMITTED groups only), trainer steps of one model's
adapters serialized, publish = trainer export -> that adapter's own ingress, version tracking (jobs.jsonl `versions`,
updates.jsonl), Inkling per-adapter /sample + /train, resume (pending groups, train intents, an interrupted publish),
K = 1 equivalence with the v6 expander, spec keys + dry run, and old specs (v6-train, v7-gen) pinned."""
import asyncio
import hashlib
import json
from collections import Counter
from pathlib import Path

import httpx
import pytest

from tpu.momo import backends, cli
from tpu.momo.backends import AdapterTrainExpander, HttpTinkerExpander, IngressPublisher, ModelSpec, TrainSettings
from tpu.momo.pool import Pool
from tpu.momo.runner import JOB_ID, AdapterSetExpander, MomoRunner, RunConfig
from tpu.momo.select import Adapter, TreeAdapterSelector

from test_cli import block, v6_spec   # noqa: E402,F401  (same directory; `block` is a fixture)
from test_ingress import FakeIngress   # noqa: E402
from test_train_v6 import Hooks, Sampler, World, tpu, until   # noqa: E402
from test_v7 import Fake, sources, v7_spec   # noqa: E402

TRAINER = 'http://trainer-gemma:24802'
SHIM = 'http://shim:8831'
SEEDS = (1, 2, 3)
HP = {'gemma': 0.45, 'muse': 0.30, 'inkling': 0.55}


def names(model):
    return [f'{model}-s{s}-a12' for s in SEEDS]


def ingress_url(name):
    return f'http://ing-{name}:31800'


# ---------------------------------------------------------------- fakes: one HTTP world (trainer, ingresses, shim)

class FakeTrainer:
    """The multi-adapter trainer's two new endpoints: import_checkpoint and the PEFT download (export mode)."""
    def __init__(self):
        self.imports = []
        self.downloads = []
        self.tars: dict[tuple[str, str], bytes] = {}       # (model_id, checkpoint_id) -> exported tar

    def export(self, model_id, checkpoint_id, data: bytes):
        self.tars[(model_id, checkpoint_id)] = data

    async def __call__(self, request):
        path = request.url.path
        if path == '/api/v1/import_checkpoint':
            body = json.loads(request.content)
            self.imports.append(body)
            return httpx.Response(200, json={'path': f"tinker://{body['model_id']}/weights/{body['checkpoint_id']}",
                                             'created': True, 'archive': body.get('archive_uri') or 'local'})
        parts = path.strip('/').split('/')
        if parts[:3] == ['api', 'v1', 'training_runs'] and parts[-1] == 'peft':
            key = (parts[3], parts[5])
            self.downloads.append(key)
            if key not in self.tars:
                return httpx.Response(404, text='no exported PEFT adapter')
            data = self.tars[key]
            return httpx.Response(200, content=data, headers={'X-Adapter-SHA256': hashlib.sha256(data).hexdigest()})
        return httpx.Response(404)


class FakeShim:
    """A multi-adapter Inkling training shim (SHIM_MULTIADAPTER_TRAIN_API.md): per adapter an update counter and
    a newest sampler; /sample stores the job under (adapter, job_id) with the sampler that generated it."""
    def __init__(self, base: dict[str, str]):
        self.base = dict(base)
        self.update = {a: 0 for a in base}
        self.newest = dict(base)
        self.jobs: dict[tuple[str, str], str] = {}
        self.samples, self.trains = [], []
        self.train_gate: asyncio.Event | None = None       # set: /train blocks on it
        self.applied: dict[tuple, dict] = {}

    async def __call__(self, request):
        path = request.url.path
        if path == '/status':
            a = request.url.params.get('adapter')
            return httpx.Response(200, json={'update': self.update[a], 'newest_sampler': self.newest[a],
                                             'jobs_stored': sum(1 for k in self.jobs if k[0] == a), 'tag': 't'})
        body = json.loads(request.content)
        if path == '/sample':
            self.samples.append(body)
            a = body['adapter']
            self.jobs[(a, body['job_id'])] = body['sampler_path']
            rows = []
            for i, p in enumerate(body['parent_states']):
                pv = float(p.get('value') or 0.0)
                rows.append([[f"ink:{a}:{body['job_id']}:{p['id']}:{c}", pv + 1e-5 * (c - 1), None, '']
                             for c in range(body['n'])])
            return httpx.Response(200, json={'children': rows})
        if path == '/train':
            self.trains.append(body)
            a = body['adapter']
            key = (a, tuple(sorted(body['job_ids'])))
            if key in self.applied:
                return httpx.Response(200, json=self.applied[key])
            if self.train_gate is not None:
                await self.train_gate.wait()
            if body['expected_update'] != self.update[a] + 1 or body['base_sampler_path'] != self.newest[a]:
                return httpx.Response(409, text='guard')
            missing = [j for j in body['job_ids'] if (a, j) not in self.jobs]
            if missing:
                return httpx.Response(404, text=f'no job record {missing}')
            if any(self.jobs[(a, j)] != self.newest[a] for j in body['job_ids']):
                return httpx.Response(409, text='stale jobs')
            self.update[a] += 1
            self.newest[a] = f'tinker://{a}/sampler_weights/u{self.update[a]:03d}'
            out = dict(update=self.update[a], sampler_path=self.newest[a], state_path=f'tinker://{a}/weights/u',
                       adapter=a, n_streamed_groups=2 * len(body['job_ids']), n_datums=7, seconds=0.1)
            self.applied[key] = out
            return httpx.Response(200, json=out)
        return httpx.Response(404)


class Net:
    """Routes the mocked httpx by host: ingresses (one FakeIngress per adapter), the trainer, the shim."""
    def __init__(self):
        self.trainer = FakeTrainer()
        self.ingress: dict[str, FakeIngress] = {}
        self.shim: FakeShim | None = None

    def add_ingress(self, name, tar):
        from tpu.momo.ingress import adapter_identity
        self.ingress[f'ing-{name}'] = FakeIngress(committed=[adapter_identity(tar)[0]])
        return self.ingress[f'ing-{name}']

    async def __call__(self, request):
        host = request.url.host
        if host in self.ingress:
            return await self.ingress[host](request)
        if host == 'shim':
            return await self.shim(request)
        return await self.trainer(request)


@pytest.fixture
def net(monkeypatch):
    n = Net()
    real = httpx.AsyncClient

    class Client(real):
        def __init__(self, *a, **k):
            k['transport'] = httpx.MockTransport(n)
            super().__init__(*a, **k)
    monkeypatch.setattr(httpx, 'AsyncClient', Client)
    monkeypatch.setenv('SKYRL_BORROWING_HEARTBEAT_SECONDS', '0.02')
    return n


class Client(Sampler):
    """The sampling client on an adapter's ingress: remembers the lora name it samples."""
    def __init__(self, world, model, lora_name):
        super().__init__(world, model, lora_name)
        self.lora_name = lora_name


class Publisher(IngressPublisher):
    """The real publish (IngressSession.replace on the adapter's ingress); only the sampling client is a fake."""
    def __init__(self, world):
        self.world = world

    def sampling_client(self, exp, lora_name):
        return Client(self.world, exp.adapter_name, lora_name)


def unit(world, net, tmp_path, name, lock, *, model='gemma', run='run', source=True, deferred=True):
    """A real AdapterTrainExpander for one adapter: trainer calls faked at the tinker boundary; import, PEFT download
    and the ingress upload go through the mocked HTTP."""
    tar = tmp_path / f'{name}.tar'
    if not tar.exists():
        tar.write_bytes(f'step-12 adapter {name}'.encode() * 50)
        net.add_ingress(name, str(tar))
    spec = ModelSpec(model_name=name, renderer_name='r', env_module='x', env_class='y')
    src = dict(model_id=f'model_{name}', checkpoint_id='000012', archive_uri=f'gs://seed/{name}/000012.tar.gz',
               lora_seed=3) if source else None
    settings = TrainSettings(trainer_url=TRAINER, state_path='' if source else f'tinker://own_{name}/weights/000012',
                             learning_rate=1e-5, log_path=str(tmp_path / run / 'train' / model / name))
    exp = AdapterTrainExpander(spec, settings, name, ingress_url=ingress_url(name), tar_path=str(tar),
                               trainer_lock=lock, source=src, base_model='org/base', publisher=Publisher(world),
                               phase_namespace='/out/b1', linger=0.05)
    exp._env_type = object()
    w = world

    async def open_client(state_path):
        w.log.append(('open', name, state_path))
        return 'service', ('training', state_path)

    async def prepare(tg):
        return [('datum', tg.parent_id)] * 2, {}

    async def enqueue(data):
        w.log.append(('fb', name, data[0][1], exp.version))
        return data[0][1]

    async def consume(fut):
        await asyncio.sleep(w.fb)
        w.log.append(('fb_done', name, fut))

    async def optim(futs):
        assert futs == []
        w.log.append(('optim', name, exp.version))
        if w.optim_hook:
            await w.optim_hook(name)
        await asyncio.sleep(w.optim)
        w.log.append(('optim_done', name, exp.version))

    async def save_state(step):
        w.log.append(('save', name, step))
        mid = f'trained_{name}'
        net.trainer.export(mid, f'{step:06d}', f'{name} adapter after step {step}'.encode() * 40)
        await asyncio.sleep(w.optim)
        w.log.append(('save_done', name, step))
        return {'state_path': f'tinker://{mid}/weights/{step:06d}',
                'sampler_path': f'tinker://{mid}/{step:06d}'}   # export-mode form (no sampler_weights segment)
    exp._open_training_client, exp._prepare, exp._enqueue_fb, exp._consume_fb = open_client, prepare, enqueue, consume
    exp._trainer_optim, exp._save_state = optim, save_state
    if not deferred:
        exp._offer = lambda *a: backends.TrainableFarmExpander._offer(exp, *a)
    return exp


def batch(exp, ext, parents, n=2):
    token = JOB_ID.set(ext)
    try:
        return asyncio.ensure_future(exp.expand(Adapter(exp.adapter_name, 'gemma', ''), parents, n))
    finally:
        JOB_ID.reset(token)


def P(*ids):
    return [{'id': i, 'value': 0.5} for i in ids]


def lora_of(data: bytes) -> str:
    return 'frozen-' + hashlib.sha256(data).hexdigest()[:16]


# ---------------------------------------------------------------- units: grouping, trigger, serialization, publish

def test_an_adapter_trains_only_on_its_own_committed_groups_and_updates_after_g_of_them(tmp_path, monkeypatch, net):
    world = World()
    monkeypatch.setattr(backends, '_rollout_parent', world.rollout)
    lock = asyncio.Lock()
    a, b = (unit(world, net, tmp_path, n, lock) for n in names('gemma')[:2])
    ready = []

    async def main():
        a.setup_v6(3, 2, lambda: ready.append('a'))
        b.setup_v6(3, 2, lambda: ready.append('b'))
        await batch(a, 'b1:1:j1', P('a1', 'a2'))                 # graded, the job has not committed yet
        await batch(b, 'b1:1:j1', P('b1'))
        await asyncio.sleep(0.05)
        assert not [e for e in world.log if e[0] == 'fb'] and a.v6_stats()['graded'] == 0   # nothing trained on yet
        a.commit_job('b1:1:j1')
        await until(lambda: len(a._trained) == 2)
        assert not a.ready() and not b._trained                   # 2 of its own < G; b's batch is b's, uncommitted
        await batch(a, 'b1:1:j2', P('a3', 'a4'))
        a.drop_job('b1:1:j2')                                     # the batch failed its job: never trained
        a.commit_job('b1:1:j2')
        await batch(a, 'b1:1:j3', P('a5'))
        b.commit_job('b1:1:j1')
        a.commit_job('b1:1:j3')
        await until(a.ready)
        await until(lambda: len(b._trained) == 1)
        assert ready == ['a'] and not b.ready()                   # a: 3 of ITS OWN groups; b: 1
        await asyncio.gather(a.aclose(), b.aclose())
    asyncio.run(main())
    fbs = [(e[1], e[2]) for e in world.log if e[0] == 'fb']
    assert sorted(fbs) == [(a.adapter_name, 'a1'), (a.adapter_name, 'a2'), (a.adapter_name, 'a5'),
                           (b.adapter_name, 'b1')]
    # each adapter's state was imported from its own seed run, then opened with the optimizer
    assert [(i['model_id'], i['archive_uri'], i['base_model'], i['lora_rank'], i['lora_seed'])
            for i in net.trainer.imports] == [(f'model_{u.adapter_name}', f'gs://seed/{u.adapter_name}/000012.tar.gz',
                                               'org/base', 32, 3) for u in (a, b)]
    assert [e[1:] for e in world.log if e[0] == 'open'] == [(u.adapter_name, f'tinker://model_{u.adapter_name}'
                                                             f'/weights/000012') for u in (a, b)]


def test_trainer_steps_of_one_models_adapters_never_overlap(tmp_path, monkeypatch, net):
    world = World(optim=0.03)
    monkeypatch.setattr(backends, '_rollout_parent', world.rollout)
    lock = asyncio.Lock()
    units = [unit(world, net, tmp_path, n, lock) for n in names('gemma')]

    async def main():
        for u in units:
            u.setup_v6(1, 2, lambda: None)
            await batch(u, 'b1:1:j1', P(f'{u.adapter_name}-p'))
            u.commit_job('b1:1:j1')
        await until(lambda: all(u.ready() for u in units))
        infos = await asyncio.gather(*(u.train([], Hooks([])) for u in units))   # the runner starts them together
        await asyncio.gather(*(u.aclose() for u in units))
        return infos
    infos = asyncio.run(main())
    assert [i['version'] for i in infos] == [1, 1, 1]
    # optim and save + export are critical sections on the shared trainer: begin/end pairs never interleave
    steps = [(e[0], e[1]) for e in world.log if e[0] in ('optim', 'optim_done', 'save', 'save_done')]
    assert len(steps) == 12
    for i in range(0, 12, 2):
        assert steps[i][1] == steps[i + 1][1] and steps[i + 1][0] == steps[i][0] + '_done', steps
    assert sum(i['trainer_lock_wait_seconds'] for i in infos) > 0          # somebody waited for the trainer
    # separate trainers (another model) do not wait for each other
    assert units[0].trainer_lock is units[1].trainer_lock is lock


def test_publish_uploads_the_exported_tar_to_that_adapters_own_ingress(tmp_path, monkeypatch, net):
    world = World()
    monkeypatch.setattr(backends, '_rollout_parent', world.rollout)
    lock = asyncio.Lock()
    a, b = (unit(world, net, tmp_path, n, lock) for n in names('gemma')[:2])
    ia, ib = net.ingress[f'ing-{a.adapter_name}'], net.ingress[f'ing-{b.adapter_name}']
    v0 = next(iter(ia.committed))

    async def main():
        for u in (a, b):
            u.setup_v6(2, 2, lambda: None)
        res0 = await batch(a, 'b1:1:j1', P('a1', 'a2'))
        await batch(b, 'b1:1:j1', P('b1'))
        a.commit_job('b1:1:j1')
        await until(a.ready)
        log = []
        info = await a.train([], Hooks(log))
        res1 = await batch(a, 'b1:1:j2', P('a3'))
        resb = await batch(b, 'b1:1:j2', P('b2'))
        state = a.train_state()
        await asyncio.gather(a.aclose(), b.aclose())
        return res0, res1, resb, info, log, state
    res0, res1, resb, info, log, state = asyncio.run(main())
    tar = net.trainer.tars[(f'trained_{a.adapter_name}', '000013')]
    name = lora_of(tar)
    # the trainer exported update 1 (checkpoint 13); MOMO fetched exactly that tar and uploaded it to a's ingress
    assert net.trainer.downloads == [(f'trained_{a.adapter_name}', '000013')]
    assert ia.calls('upload') == [name] and ia.committed == {name} and name != v0
    assert ib.calls('upload') == [] and len(ib.committed) == 1            # b's ingress keeps b's step-12 adapter
    assert Path(info['peft_tar']).read_bytes() == tar and info['lora_name'] == name
    assert info['version'] == 1 and info['step'] == 13
    assert info['state_path'] == f'tinker://trained_{a.adapter_name}/weights/000013'
    assert log == [('after_publish',)]
    # the upload ended a's phase; it was reopened and later draws of a sample the new version
    assert len(ia.calls('begin')) >= 2
    samples = [(e[2], e[3]) for e in world.log if e[0] == 'sample' and e[1] == a.adapter_name]
    assert samples == [('a1', v0), ('a2', v0), ('a3', name)]
    assert [r.v6_version for r in res0] == [0, 0] and res1[0].v6_version == 1 and resb[0].v6_version == 0
    assert state == dict(version=1, state_path=info['state_path'], sampler_path=info['sampler_path'],
                         peft_tar=info['peft_tar'], lora_name=name, source=a.source)
    # the journal names the published version (read at a restart)
    j = json.loads((Path(a.settings.log_path) / 'publish.json').read_text())
    assert (j['version'], j['lora_name'], j['peft_tar']) == (1, name, info['peft_tar'])


def test_a_parent_drawn_during_the_swap_waits_for_the_new_version_and_training_delays_nobody(tmp_path, monkeypatch,
                                                                                            net):
    """The documented rule: a drawn batch samples the adapter's CURRENT version and never waits for training; only
    the swap (drain / kill + upload) holds new parents, which then start on the new version."""
    world = World(optim=0.05)
    monkeypatch.setattr(backends, '_rollout_parent', world.rollout)
    a = unit(world, net, tmp_path, names('gemma')[0], asyncio.Lock())
    v0 = next(iter(net.ingress[f'ing-{a.adapter_name}'].committed))
    in_optim, go = asyncio.Event(), asyncio.Event()

    async def optim_hook(name):
        in_optim.set()
        await go.wait()
    world.optim_hook = optim_hook

    async def main():
        a.setup_v6(1, 2, lambda: None)
        await batch(a, 'b1:1:j1', P('a1'))
        a.commit_job('b1:1:j1')
        await until(a.ready)
        upd = asyncio.ensure_future(a.train([], Hooks([])))
        await in_optim.wait()                                 # the update is training (optim on the trainer) ...
        during = await batch(a, 'b1:1:j2', P('a2'))           # ... a batch drawn now runs at once, on version 0
        go.set()
        info = await upd
        after = await batch(a, 'b1:1:j3', P('a3'))
        await a.aclose()
        return during, after, info
    during, after, info = asyncio.run(main())
    assert during[0].v6_version == 0 and after[0].v6_version == 1
    assert [(e[2], e[3]) for e in world.log if e[0] == 'sample'] == [('a1', v0), ('a2', v0), ('a3', info['lora_name'])]


# ---------------------------------------------------------------- the runner: rows, versions, checkpoint

def adapters_for(tmp_path):
    out = []
    for m in ('gemma', 'muse', 'inkling'):
        for n in names(m):
            ref = f'tinker://{n}/sampler_weights/000012' if m == 'inkling' else str(tmp_path / f'{n}.tar')
            out.append(Adapter(n, m, ref, {'key_name': 'K'} if m == 'inkling' else {}))
    return out


def build(tmp_path, net, world, *, jobs=10, G=2, children=3, resume=False, run='run', max_out=4, seed=0):
    """gemma: 3 trainable TPU adapters on one trainer; inkling: 3 trainable adapters on one shim; muse: frozen."""
    srcs = sources(tmp_path) if not resume else None
    lock = asyncio.Lock()
    gemma = AdapterSetExpander({n: unit(world, net, tmp_path, n, lock, run=run) for n in names('gemma')})
    if net.shim is None:
        net.shim = FakeShim({n: f'tinker://{n}/sampler_weights/000012' for n in names('inkling')})
    inkling = AdapterSetExpander({n: HttpTinkerExpander(SHIM, train_url=SHIM, train_adapter=n,
                                                        train_ref=f'tinker://{n}/sampler_weights/000012',
                                                        send_adapter=True, retry_delay=0.01)
                                  for n in names('inkling')})
    exps = {'gemma': gemma, 'muse': Fake('muse', []), 'inkling': inkling}
    cfg = RunConfig(budget_programs=jobs * 8 * children, parents_per_job=8, children=children, eps=1e-7,
                    max_outstanding=max_out, checkpoint_every=1, checkpoint_path=str(tmp_path / f'{run}-ck.json'),
                    log_path=str(tmp_path / f'{run}-jobs.jsonl'), updates_path=str(tmp_path / f'{run}-updates.jsonl'),
                    backoff_base=0.0, train_mode='v7', groups_per_update=G, inflight_fb=2, job_prefix='b1')
    trees = json.loads((tmp_path / 'trees.json').read_text()) if resume else {s.tree_id: s.owner for s in srcs}
    (tmp_path / 'trees.json').write_text(json.dumps(trees))
    sel = TreeAdapterSelector(adapters_for(tmp_path), HP, trees, seed=seed)
    slots = {m: 4 for m in exps}
    if resume:
        return MomoRunner.resume(cfg.checkpoint_path, sel, exps, slots, cfg), cfg
    return MomoRunner(Pool.from_trees(srcs, pending_cap=2), sel, exps, slots, cfg), cfg


def jsonl(path):
    p = Path(path)
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def test_runner_trains_every_adapter_on_its_own_groups_and_records_versions(tmp_path, monkeypatch, net):
    world = World(gen=0.001, grade=0.001, fb=0.001)
    monkeypatch.setattr(backends, '_rollout_parent', world.rollout)
    r, cfg = build(tmp_path, net, world, jobs=24)
    assert r.v7t and r.v6 and r.trainable == sorted(names('gemma') + names('inkling'))
    out = asyncio.run(asyncio.wait_for(r.run(), 60))
    rows, ups = jsonl(cfg.log_path), jsonl(cfg.updates_path)
    assert out['completed_programs'] == cfg.budget_programs and len(rows) == 24      # budget = graded programs
    assert ups and {u['adapter'] for u in ups} <= set(r.trainable)
    by_adapter: dict[str, list] = {}
    for u in ups:
        # one row per update: model, adapter, version, groups, datums, seconds
        assert u['model'] == r.unit_model[u['adapter']] and u['seconds'] >= 0
        assert u['n_groups'] >= 2 and u['n_datums'] and u['version'] == u['update']
        by_adapter.setdefault(u['adapter'], []).append(u['version'])
    assert all(v == list(range(1, len(v) + 1)) for v in by_adapter.values())          # +1 per update, per adapter
    assert {r.unit_model[a] for a in by_adapter} == {'gemma', 'inkling'}
    # every parent group records the adapter version that generated it; frozen (muse) parents record None
    seen: dict[str, int] = {}
    for row in rows:
        assert len(row['versions']) == len(row['adapters']) == 8 and row['job_ext'].startswith('b1:1:')
        assert set(row['batches']) == {a for a in row['adapters'] if a in r.trainable}
        for a, m, v in zip(row['adapters'], row['models'], row['versions']):
            assert (v is None) == (m == 'muse')
            if v is not None:
                assert 0 <= v <= len(by_adapter.get(a, []))
                seen[a] = max(seen.get(a, 0), v)
    assert any(v > 0 for v in seen.values())                 # later draws of an updated adapter sample its new version
    # TPU: an update's groups are groups of jobs in which THAT adapter was drawn, generated by the version it replaced
    drawn = {(row['batches'][a].replace(':', '_'), a) for row in rows for a in row['batches']}
    version_of = {}                                   # group id '<batch>_<index in the batch>' -> generating version
    for row in rows:
        for a in row['batches']:
            mine = [v for b, v in zip(row['adapters'], row['versions']) if b == a]
            version_of.update({(f"{row['batches'][a].replace(':', '_')}_{i:02d}", a): v for i, v in enumerate(mine)})
    for u in ups:
        if u['model'] != 'gemma':
            assert all(j in {row['batches'].get(u['adapter']) for row in rows} for j in u['jobs'])
            continue
        assert len(u['groups']) == u['n_groups'] == 2
        for gid in u['groups']:
            assert (gid.rsplit('_', 1)[0], u['adapter']) in drawn
            assert version_of[(gid, u['adapter'])] == u['version'] - 1        # on-policy for the update
        assert net.ingress[f"ing-{u['adapter']}"].calls('upload')[u['version'] - 1] == u['lora_name']
    # every publish went to its own adapter's ingress, nothing to anybody else's
    for n in names('gemma'):
        assert len(net.ingress[f'ing-{n}'].calls('upload')) == len(by_adapter.get(n, []))
    # checkpoint + summary are per adapter
    ck = json.loads(Path(cfg.checkpoint_path).read_text())
    assert ck['train_mode'] == 'v7' and set(ck['train']) == set(r.trainable)
    for n in r.trainable:
        assert ck['train'][n]['update'] == len(by_adapter.get(n, [])) == ck['train'][n]['state'].get('version', 0)
    assert set(out['updates']) == set(r.trainable) and out['train_mode'] == 'v7'
    stats = out['train_stats']
    assert sum(s['graded_groups'] for s in stats.values()) == sum(out['adapter_parents'].get(n, 0) for n in r.trainable)
    assert abs(sum(s['parent_share'] for s in stats.values()) + out['model_parents']['muse'] / (24 * 8) - 1) < 1e-9


def test_inkling_adapters_sample_and_train_per_adapter(tmp_path, monkeypatch, net):
    world = World(gen=0.001, grade=0.001, fb=0.001)
    monkeypatch.setattr(backends, '_rollout_parent', world.rollout)
    r, cfg = build(tmp_path, net, world, jobs=24)
    asyncio.run(asyncio.wait_for(r.run(), 60))
    shim, rows = net.shim, jsonl(cfg.log_path)
    assert shim.trains and {t['adapter'] for t in shim.trains} <= set(names('inkling'))
    batches = {a: [row['batches'][a] for row in rows if a in row['batches']] for a in names('inkling')}
    count: dict[str, int] = Counter()
    for t in shim.trains:
        a = t['adapter']
        count[a] += 1
        # /train names the adapter, only ITS committed batches, the sampler they were sampled from, the next update
        assert t['expected_update'] == count[a] and set(t['job_ids']) <= set(batches[a])
        assert t['base_sampler_path'] == (f'tinker://{a}/sampler_weights/000012' if count[a] == 1 else
                                          f'tinker://{a}/sampler_weights/u{count[a] - 1:03d}')
    # /sample: the adapter, the batch id and that adapter's CURRENT sampler (another adapter's update changes nothing)
    newest = {a: f'tinker://{a}/sampler_weights/000012' for a in names('inkling')}
    trains = iter(shim.trains)
    for s in shim.samples:
        assert s['adapter'] in newest and s['job_id'].startswith('b1:1:j') and s['api_key'] == 'K'
        assert s['sampler_path'].startswith(f"tinker://{s['adapter']}/sampler_weights/")
    final = {a: shim.newest[a] for a in names('inkling')}
    for a in names('inkling'):
        unit_ = r.unit_exp[a]
        assert unit_.version == count[a] and (unit_.sampler_path or newest[a]) == final[a]
        mine = [s['sampler_path'] for s in shim.samples if s['adapter'] == a]
        assert mine == sorted(mine, key=lambda p: (p.endswith('000012') and -1) or int(p[-3:]))   # versions only rise
        if count[a]:
            assert mine[0].endswith('000012')
    ups = [u for u in jsonl(cfg.updates_path) if u['model'] == 'inkling']
    assert [(u['adapter'], u['version']) for u in ups] == [(u['adapter'], u['update']) for u in ups]
    assert all(u['spread_groups'] >= 2 and u['sampler_path'].startswith(f"tinker://{u['adapter']}/") for u in ups)
    del trains


def test_a_failed_batch_is_retried_under_a_new_id_and_its_groups_are_never_trained(tmp_path, monkeypatch, net):
    world = World(gen=0.001, grade=0.001, fb=0.001)
    monkeypatch.setattr(backends, '_rollout_parent', world.rollout)
    r, cfg = build(tmp_path, net, world, jobs=6, G=100)                 # (never READY: only the group flow matters)
    failed = []
    for n in names('gemma'):
        u, real = r.unit_exp[n], r.unit_exp[n].expand

        async def expand(adapter, parents, children, u=u, real=real):
            out = await real(adapter, parents, children)
            if not failed and JOB_ID.get():
                failed.append((u, JOB_ID.get(), len(parents)))
                assert u._held[JOB_ID.get()]                             # graded and kept for the commit ...
                raise RuntimeError('grading transport lost')             # ... but the batch fails as a whole
            return out
        u.expand = expand
    out = asyncio.run(asyncio.wait_for(r.run(), 60))
    u, bid, n_parents = failed[0]
    rows = jsonl(cfg.log_path)
    row = next(x for x in rows if x['job_ext'] == bid)
    assert row['batches'][u.adapter_name] == bid + '~r1' and out['failed_jobs'] == 1
    assert out['completed_programs'] == cfg.budget_programs              # retried in place, no refund
    assert bid not in u._held and not u._held                            # the failed attempt's groups were dropped
    fed = [e[2] for e in world.log if e[0] == 'fb' and e[1] == u.adapter_name]
    assert len(fed) == len(set(fed))                                     # no group twice in the gradient
    # offered to the trainer queue: exactly the committed parents of that adapter, once (not the failed attempt's)
    assert u.v6_stats()['graded'] == out['adapter_parents'][u.adapter_name] >= n_parents
    inkling_ids = [s['job_id'] for s in net.shim.samples]
    assert len(inkling_ids) == len(set(zip(inkling_ids, (s['adapter'] for s in net.shim.samples))))


# ---------------------------------------------------------------- resume

def test_resume_replays_an_interrupted_inkling_update_and_keeps_pending_groups(tmp_path, monkeypatch, net):
    world = World(gen=0.001, grade=0.001, fb=0.001)
    monkeypatch.setattr(backends, '_rollout_parent', world.rollout)
    r, cfg = build(tmp_path, net, world, jobs=24)
    net.shim.train_gate = asyncio.Event()                      # the first Inkling /train never answers

    async def first():
        task = asyncio.ensure_future(r.run())
        await until(lambda: bool(net.shim.trains), timeout=30)
        await asyncio.sleep(0.05)
        task.cancel()                                          # SIGTERM inside the update
        with pytest.raises(asyncio.CancelledError):
            await task
    asyncio.run(asyncio.wait_for(first(), 60))
    ck = json.loads(Path(cfg.checkpoint_path).read_text())
    hung = {t['adapter']: t for t in net.shim.trains}          # every adapter whose /train was cut off
    for a, t in hung.items():
        st = ck['train'][a]
        assert st['intent']['jobs'] == t['job_ids'] and st['intent']['expected_update'] == 1 and st['update'] == 0
    assert not any('intent' in ck['train'][n] for n in ck['train'] if n not in hung)
    pending_before = {n: list(s['pending']) for n, s in ck['train'].items()}
    versions_before = {n: s['state'].get('version', 0) for n, s in ck['train'].items()}
    tars_before = {n: s['state'].get('peft_tar') for n, s in ck['train'].items() if n in names('gemma')}
    done_before, n_trains = ck['jobs_done'], len(net.shim.trains)
    assert done_before < 24

    net.shim.train_gate = None
    r2, cfg2 = build(tmp_path, net, world, jobs=24, resume=True)
    assert r2.incarnation == 2
    for n in r2.trainable:                                     # per-adapter state is back
        assert r2.train[n]['update'] == ck['train'][n]['update']
        assert r2.unit_exp[n].version == versions_before[n]
        if n not in hung:
            assert r2.train[n]['pending'] == pending_before[n]
        else:
            assert r2.train[n]['intent']['jobs'] == hung[n]['job_ids']
    for n, t in tars_before.items():
        assert r2.unit_exp[n].tar_path == (t or str(tmp_path / f'{n}.tar'))
    out = asyncio.run(asyncio.wait_for(r2.run(), 60))
    # the interrupted update was replayed first, with the SAME batch ids, and applied once
    replays = net.shim.trains[n_trains:n_trains + len(hung)]
    assert sorted((t['adapter'], t['job_ids'], t['expected_update']) for t in replays) == \
        sorted((a, t['job_ids'], 1) for a, t in hung.items())
    assert out['completed_programs'] == cfg2.budget_programs and out['jobs_done'] == 24
    ups = jsonl(cfg2.updates_path)
    for a, t in hung.items():
        first_of = [u for u in ups if u['adapter'] == a][0]
        assert first_of['jobs'] == t['job_ids'] and first_of['version'] == 1
    assert all(row['job_ext'].split(':')[1] in ('1', '2') for row in jsonl(cfg2.log_path))


def test_tpu_unit_resume_restreams_its_groups_and_restores_its_published_tar(tmp_path, monkeypatch, net):
    world = World()
    monkeypatch.setattr(backends, '_rollout_parent', world.rollout)
    name = names('gemma')[0]
    a = unit(world, net, tmp_path, name, asyncio.Lock())
    ing = net.ingress[f'ing-{name}']

    async def first():
        a.setup_v6(3, 2, lambda: None)
        await batch(a, 'b1:1:j1', P('a1', 'a2', 'a0'))
        a.commit_job('b1:1:j1')
        await until(a.ready)
        info = await a.train([], Hooks([]))                   # version 1 published
        await batch(a, 'b1:1:j2', P('a3', 'a4'))
        a.commit_job('b1:1:j2')
        await until(lambda: len(a._trained) == 2)             # 2 of G = 3 of version 1 trained, then the crash
        state = a.train_state()
        await a.aclose()
        return info, state
    info, state = asyncio.run(first())
    n_trained = len(a._trained)
    a2 = unit(world, net, tmp_path, name, asyncio.Lock())
    a2.restore_train_state(state)
    assert a2.version == 1 and a2.tar_path == info['peft_tar'] and a2.state_path == info['state_path']

    async def again():
        a2.setup_v6(3, 2, lambda: None)
        res = await batch(a2, 'b1:2:j1', P('a5'))
        a2.commit_job('b1:2:j1')
        await until(a2.ready)                                 # 2 re-streamed + 1 new
        info2 = await a2.train([], Hooks([]))
        await a2.aclose()
        return res, info2
    res, info2 = asyncio.run(again())
    opens = [e[2] for e in world.log if e[0] == 'open' and e[1] == name]
    assert opens == [f'tinker://model_{name}/weights/000012', info['state_path']]     # no second import at version 1
    assert len(net.trainer.imports) == 1
    assert res[0].v6_version == 1 and info2['version'] == 2 and info2['step'] == 14
    assert info2['n_groups'] == 3 and n_trained == 2
    assert sorted(g.split('_')[-2] for g in info2['groups']) == ['j1', 'j2', 'j2']       # persisted + new
    assert ing.calls('upload') == [info['lora_name'], info2['lora_name']]             # v1 was not uploaded again
    # sampled with version 1's name after the restart
    assert [e[3] for e in world.log if e[0] == 'sample' and e[2] == 'a5'] == [info['lora_name']]


@pytest.mark.parametrize('uploaded', [True, False])
def test_an_interrupted_publish_is_adopted_only_if_the_ingress_serves_it(tmp_path, monkeypatch, net, uploaded):
    world = World()
    monkeypatch.setattr(backends, '_rollout_parent', world.rollout)
    name = names('gemma')[0]
    a = unit(world, net, tmp_path, name, asyncio.Lock())
    ing = net.ingress[f'ing-{name}']
    v0 = next(iter(ing.committed))

    class Crash(Publisher):
        async def publish(self, exp, tar, digest=None):
            if uploaded:
                await super().publish(exp, tar, digest)        # the ingress took it ...
            raise RuntimeError('MOMO died')                    # ... but the runner never checkpointed the update

    async def first():
        a.publisher = Crash(world)
        a.setup_v6(2, 2, lambda: None)
        await batch(a, 'b1:1:j1', P('a1', 'a2'))
        a.commit_job('b1:1:j1')
        await until(a.ready)
        state = a.train_state()                                # what the runner's checkpoint holds: version 0
        with pytest.raises(RuntimeError, match='MOMO died'):
            await a.train([], Hooks([]))
        await a.aclose()
        return state
    state = asyncio.run(first())
    assert state['version'] == 0 and a.version == 0
    a2 = unit(world, net, tmp_path, name, asyncio.Lock())
    a2.restore_train_state(state)

    async def again():
        a2.setup_v6(2, 2, lambda: None)
        res = await batch(a2, 'b1:2:j1', P('a3'))
        a2.commit_job('b1:2:j1')
        if not uploaded:
            await until(a2.ready)                              # the 2 persisted groups re-streamed: update re-made
            info = await a2.train([], Hooks([]))
        else:
            info = None
        await a2.aclose()
        return res, info
    res, info = asyncio.run(again())
    tar13 = net.trainer.tars[(f'trained_{name}', '000013')]
    if uploaded:
        # the ingress serves update 1 (version 0's name is retired there): adopt it, sample it, train on from it
        assert a2.adopted == 1 and a2.version == 1 and res[0].v6_version == 1
        assert a2.state_path == f'tinker://trained_{name}/weights/000013'
        assert [e[3] for e in world.log if e[0] == 'sample' and e[2] == 'a3'] == [lora_of(tar13)]
        assert ing.calls('upload') == [lora_of(tar13)]
        assert [e[2] for e in world.log if e[0] == 'open'][-1] == a2.state_path
    else:
        assert a2.adopted == 0 and res[0].v6_version == 0
        assert [e[3] for e in world.log if e[0] == 'sample' and e[2] == 'a3'] == [v0]
        assert sorted(g.split('_')[-2] for g in info['groups']) == ['j1', 'j1'] and info['version'] == 1
        assert ing.calls('upload') == [lora_of(tar13)]


# ---------------------------------------------------------------- K = 1: the v6 expander's behaviour

def test_k1_unit_trains_exactly_like_the_v6_expander(tmp_path, monkeypatch, net):
    """One adapter, same graded groups: the trainer sees the same calls in the same order from the v6
    TrainableFarmExpander and from a v7-train unit (the publish target is the only difference)."""
    def run(make):
        world = World(seed=5)
        monkeypatch.setattr(backends, '_rollout_parent', world.rollout)
        exp = make(world)
        ready = []

        async def main():
            exp.setup_v6(3, 1, lambda: ready.append(len(exp._trained)))
            infos = []
            for j, ids in enumerate((('p1', 'p2'), ('p3',), ('p4', 'p5'), ('p6', 'p7', 'p8'))):
                await batch(exp, f'b1:1:j{j}', P(*ids))
                exp.commit_job(f'b1:1:j{j}')
                await until(lambda: not exp._inflight and (exp.ready() or not exp._heap))
                if exp.ready():
                    infos.append(await exp.train([], Hooks([])))
            await exp.aclose()
            return infos
        infos = asyncio.run(main())
        calls = [(e[0], *e[2:]) for e in world.log if e[0] in ('fb', 'fb_done', 'optim', 'save')]
        keep = ('n_groups', 'n_datums', 'groups', 'version', 'step', 'stale_groups', 'stale_dropped',
                'killed_generations', 'stream_graded', 'stream_constant', 'stream_stale')
        return calls, [{k: i[k] for k in keep} for i in infos], ready

    def v6(world):
        exp = tpu(world, 'gemma', tmp_path / 'v6')
        prepare = exp._prepare

        async def by_parent(tg):                               # (name the datum by parent, as the unit fake does)
            data, m = await prepare(tg)
            return [('datum', tg.parent_id)] * len(data), m
        exp._prepare = by_parent
        return exp
    a = run(v6)
    b = run(lambda world: unit(world, net, tmp_path, 'gemma-a', asyncio.Lock()))
    assert a[0] and a[1] and a == b


# ---------------------------------------------------------------- CLI: spec keys, wiring, dry run, templates

def v7train_spec(spec, tmp_path):
    """gemma: farm_train, both adapters trainable on one trainer; qwen stays frozen."""
    s = v7_spec(spec)
    s['models']['gemma'] = {'kind': 'farm_train', 'slots': 2, 'client_env': s['models']['gemma']['client_env'],
                            'trainer_url': TRAINER, 'learning_rate': 4e-5, 'train_max_seq': 22528, 'start_step': 12,
                            'backup_db': 'gs://b/ray-training/momo-v7t-gemma/tinker-backup.db'}
    for a in s['adapters']:
        if a['model'] == 'gemma':
            a['import'] = {'model_id': f"model_{a['name']}", 'checkpoint_id': '000012',
                           'archive_uri': f"gs://b/{a['name']}/000012.tar.gz"}
    s['train'] = {'mode': 'v7', 'update_groups': 8, 'inflight_fb': 2, 'drain_timeout_seconds': 600}
    return s


def test_v7_train_spec_validation(block, tmp_path, capsys):
    spec, write = block
    s = v7train_spec(spec, tmp_path)
    assert cli.load_spec(write(s))['train']['update_groups'] == 8
    assert cli.trainable_models(s) == ['gemma'] and cli.v7_train(s)
    assert cli.main([write(s), '--validate-only', '--static']) == 0
    assert 'train v7: every adapter of [\'gemma\'] updates after 8 of its own groups' in capsys.readouterr().out
    minimal = json.loads(json.dumps(s))
    minimal['train'] = {'mode': 'v7'}
    assert cli.load_spec(write(minimal, 'min.json'))
    own = json.loads(json.dumps(s))                           # a state the trainer already knows instead of an import
    own['adapters'][0].pop('import')
    own['adapters'][0]['state_path'] = 'tinker://model_x/weights/000012'
    assert cli.load_spec(write(own, 'own.json'))
    for mutate, msg in [
            (lambda d: d['train'].update(groups_per_update=8), 'unknown keys'),        # the v7 knob is update_groups
            (lambda d: d['train'].update(every_jobs=2), 'unknown keys'),
            (lambda d: d['train'].update(update_groups=0), 'train.update_groups'),
            (lambda d: d['train'].update(mode='v6'), 'missing keys|does not apply'),
            (lambda d: d.pop('train'), 'missing keys|unknown keys|no train block'),
            (lambda d: d['models']['gemma'].update(state_path='tinker://m/weights/000012'), 'unknown keys'),
            (lambda d: d['models']['gemma'].update(ingress_url='http://x'), "needs models.gemma.ingress 'model'"),
            (lambda d: d['models']['gemma'].pop('trainer_url'), 'missing keys'),
            (lambda d: d['models']['gemma'].update(trainer_url='TBD'), 'not filled in'),
            (lambda d: d['adapters'][0].pop('import'), 'exactly one of state_path / import'),
            (lambda d: d['adapters'][0].update(state_path='tinker://m/weights/000012'), 'exactly one'),
            (lambda d: d['adapters'][0]['import'].pop('model_id'), 'missing keys'),
            (lambda d: d['adapters'][0]['import'].update(archive_uri='TBD'), 'not filled in'),
            (lambda d: d['adapters'][0]['import'].update(bucket='x'), 'unknown keys'),
            (lambda d: d['adapters'][0].pop('tar'), 'missing keys'),
            (lambda d: d['adapters'][0].pop('ingress_ready'), 'exactly one of ingress_ready'),
            (lambda d: d['adapters'][2].update(state_path='tinker://m/w/1'), 'unknown keys'),   # a frozen (qwen) adapter
            (lambda d: d['models'].update(qwen=dict(d['models']['qwen'], kind='farm_train')), 'missing keys')]:
        d = json.loads(json.dumps(s))
        mutate(d)
        with pytest.raises(cli.SpecError, match=msg):
            cli.load_spec(write(d, name='bad.json'))
    # mode v7 is refused under the table rule; a frozen v7 spec still refuses farm_train / train_url
    old = v6_spec(spec)
    old['train'] = {'mode': 'v7'}
    with pytest.raises(cli.SpecError, match="train.mode 'v7' needs"):
        cli.load_spec(write(old, 'old.json'))
    with pytest.raises(SystemExit):
        cli.main([write(s), '--dry-run', '--frozen-control'])


def test_v7_train_inkling_spec_urls(block, tmp_path):
    spec, write = block
    s = v7_spec(spec)
    s['models']['qwen'] = {'kind': 'tinker', 'slots': 2, 'shim_url': 'http://127.0.0.1:8831'}
    qwen = [a for a in s['adapters'] if a['model'] == 'qwen']
    for i, a in enumerate(qwen):
        for k in ('tar', 'ingress_ready'):
            a.pop(k)
        a.update(sampler_path=f'tinker://q{i}/sampler_weights/000012', key_name='K')
    s['train'] = {'mode': 'v7'}
    with pytest.raises(cli.SpecError, match='no model is trainable'):
        cli.load_spec(write(s))
    one = json.loads(json.dumps(s))                           # one single-adapter shim per adapter
    for i, a in enumerate(a for a in one['adapters'] if a['model'] == 'qwen'):
        a['train_url'] = f'http://127.0.0.1:{8840 + i}'
    one = cli.load_spec(write(one, 'one.json'))
    assert cli.trainable_models(one) == ['qwen']
    assert [cli.tinker_urls(one, a) for a in one['adapters'] if a['model'] == 'qwen'] == \
        [('http://127.0.0.1:8840', 'http://127.0.0.1:8840'), ('http://127.0.0.1:8841', 'http://127.0.0.1:8841')]
    part = json.loads(json.dumps(one))
    next(a for a in part['adapters'] if a['model'] == 'qwen').pop('train_url')
    with pytest.raises(cli.SpecError, match='every adapter of it needs a train_url'):
        cli.load_spec(write(part, 'part.json'))
    multi = json.loads(json.dumps(s))                         # one multi-adapter shim for the model
    multi['models']['qwen']['train_url'] = 'http://127.0.0.1:8850'
    multi = cli.load_spec(write(multi, 'multi.json'))
    assert {cli.tinker_urls(multi, a) for a in multi['adapters'] if a['model'] == 'qwen'} == \
        {('http://127.0.0.1:8850', 'http://127.0.0.1:8850')}        # sampled through the shim that trains it


def test_v7_train_dry_run_end_to_end_and_resume(block, tmp_path):
    spec, write = block
    s = v7train_spec(spec, tmp_path)
    s['train']['update_groups'] = 4
    out = Path(s['out_dir'])
    runner, cfg = cli.build(cli.load_spec(write(s)), dry_run=True)
    gemma = [a['name'] for a in s['adapters'] if a['model'] == 'gemma']
    assert (cfg.train_mode, cfg.groups_per_update) == ('v7', 4) and runner.trainable == sorted(gemma)
    assert isinstance(runner.exp['gemma'], AdapterSetExpander) and not hasattr(runner.exp['qwen'], 'units')
    summary = asyncio.run(runner.run())
    rows = jsonl(out / 'jobs.jsonl')
    assert summary['completed_programs'] == 20 * 8 * 4 and len(rows) == 20
    ups = jsonl(out / 'updates.jsonl')
    assert ups and {u['adapter'] for u in ups} <= set(gemma) and all(u['model'] == 'gemma' for u in ups)
    assert all(u['spread_groups'] >= 4 for u in ups)
    for n in gemma:
        mine = [u['version'] for u in ups if u['adapter'] == n]
        assert mine == list(range(1, len(mine) + 1))
    ck = json.loads((out / 'checkpoint.json').read_text())
    assert ck['train_mode'] == 'v7' and set(ck['train']) == set(gemma)
    assert all('versions' in x and 'batches' in x for x in rows)
    del runner
    cli._OUT_DIR_LOCKS.clear()
    assert cli.main([write(s), '--dry-run', '--resume']) == 0
    assert len(jsonl(out / 'jobs.jsonl')) == 20 and len(jsonl(out / 'updates.jsonl')) == len(ups)
    frozen = v7_spec(spec)                                    # a v7-gen spec cannot resume a v7-train out_dir
    with pytest.raises((cli.SpecError, ValueError)):
        cli.main([write(frozen, 'frozen.json'), '--dry-run', '--resume'])


def test_train_client_env_overlays_only_the_estimator_keys(block, tmp_path):
    spec, write = block
    s = v7train_spec(spec, tmp_path)
    trained = tmp_path / 'trained-env.json'
    trained.write_text(json.dumps({'TTD_REJECT_TRUNCATED': '1', 'TTD_ADV_ESTIMATOR': 'e', 'LEARNING_RATE': '4e-5',
                                   'TTD_SAMPLING_PROGRESS_TIMEOUT': '7200', 'RAY_ADDRESS': 'trainer:6379',
                                   'TTD_ENV': 'erdos_min_overlap', 'SKYRL_GRADING_URL': 'http://trainer'}))
    s['models']['gemma']['train_client_env'] = str(trained)
    envs = cli.load_client_envs(cli.load_spec(write(s)))
    base = json.loads(Path(s['models']['gemma']['client_env']).read_text())
    assert envs['gemma'] == dict(base, TTD_REJECT_TRUNCATED='1', TTD_ADV_ESTIMATOR='e', LEARNING_RATE='4e-5',
                                 TTD_SAMPLING_PROGRESS_TIMEOUT='7200')                # routing stays the ingress run's
    assert envs['qwen'] == json.loads(Path(s['models']['qwen']['client_env']).read_text())
    s['models']['gemma']['train_client_env'] = str(tmp_path / 'missing.json')
    with pytest.raises(cli.SpecError, match='missing train_client_env'):
        cli.load_client_envs(s)


def test_v7train_template_from_a_v7gen_and_a_v6_spec(block, tmp_path):
    from tpu.momo import v7train_spec as T
    spec, write = block
    gen = v7_spec(spec)
    gen.update(block='test-b1-v7gen', out_dir=str(tmp_path / 'out-v7gen'))
    v6 = v6_spec(spec)                                         # trains gemma seed 1 (adapter gemma-s1-train)
    v6['models']['gemma'].update(state_path='tinker://model_aa11/weights/000012',
                                 backup_db='gs://b/ray-training/momo-train-gemma-s1/tinker-backup.db')
    v6['train']['drain_timeout_seconds'] = 1800
    t = T.v7train_spec(gen, v6, update_groups=8)
    assert (t['block'], t['out_dir']) == ('test-b1-v7train', str(tmp_path / 'out-v7train'))
    assert t['train'] == {'mode': 'v7', 'update_groups': 8, 'inflight_fb': 2, 'drain_timeout_seconds': 1800,
                          'update_timeout_seconds': 3600}
    for k in ('trees', 'budget', 'selection', 'tree_schedule', 'seed', 'eps', 'pending_cap'):
        assert t[k] == gen[k]                                  # the v7-gen run, unchanged
    g = t['models']['gemma']
    assert g['kind'] == 'farm_train' and g['client_env'] == gen['models']['gemma']['client_env']
    assert g['train_client_env'] == v6['models']['gemma']['client_env']
    assert (g['learning_rate'], g['train_max_seq']) == (4e-5, 22528) and 'state_path' not in g
    assert t['models']['qwen'] == gen['models']['qwen']        # frozen in the v6 spec: stays frozen
    a1, a2 = (a for a in t['adapters'] if a['model'] == 'gemma')
    strip = lambda a: {k: v for k, v in a.items() if k != 'import'}
    assert [strip(a) for a in t['adapters']] == gen['adapters']     # same adapters, tars and ingresses
    assert a1['import']['model_id'] == 'model_aa11' and a1['import']['checkpoint_id'] == '000012'
    assert 'momo-train-gemma-s1/checkpoints/model_aa11/000012.tar.gz' in a1['import']['archive_uri']
    assert a2['import']['model_id'].startswith('TBD') and a2['import']['checkpoint_id'] == '000012'
    assert T.seed_key('erdos-muse-s3-a12-mtrain') == 'erdos-muse-s3' and T.seed_key('ahc-gemma-s5-a12') == 'ahc-gemma-s5'
    with pytest.raises(cli.SpecError, match='not filled in|backup_db must be'):   # a template: refused until filled
        cli.load_spec(write(t, 'template.json'))
    t['models']['gemma'].update(trainer_url=TRAINER, backup_db='gs://b/ray-training/new/tinker-backup.db')
    t['models']['gemma'].pop('train_client_env')
    for a in (a1, a2):
        a['import'] = {'model_id': 'model_x', 'checkpoint_id': '000012', 'archive_uri': 'gs://b/x/000012.tar.gz'}
    assert cli.v7_train(cli.load_spec(write(t, 'filled.json')))
    with pytest.raises(ValueError, match='v7-gen spec'):
        T.v7train_spec(v6, v6)


# ---------------------------------------------------------------- old specs stay identical (v6-train, v7-gen)

def run_digest(out: Path) -> str:
    """sha256 over a dry run's jobs.jsonl / updates.jsonl rows (without wall-clock fields), the final pool and the
    checkpoint's selector + train state."""
    def rows(name):
        out_rows = jsonl(out / name)
        for x in out_rows:
            for k in ('seconds', 'wait_seconds', 'ended_unix'):
                x.pop(k, None)
        return out_rows
    pool = json.loads((out / 'pool_final.json').read_text())
    ck = json.loads((out / 'checkpoint.json').read_text())
    ck['records'].pop('adapters')                             # (holds the tmp tar paths)
    for st in (ck.get('train') or {}).values():
        for u in st['updates']:
            for k in ('seconds', 'ended_unix'):
                u.pop(k, None)
    blob = dict(jobs=rows('jobs.jsonl'), updates=rows('updates.jsonl'),
                states=[[s['id'], s['value'], s.get('origin'), s['code']] for s in pool['states']],
                n=pool['puct_n'], m=pool['puct_m'], T=pool['puct_T'], records=ck['records'], train=ck.get('train'),
                sched=ck.get('sched'), keys=sorted(k for k in ck if k != 'saved_unix'), rng=ck['selector_rng'])
    return hashlib.sha256(json.dumps(blob, sort_keys=True).encode()).hexdigest()


# Computed with the code at f17fc212 (momo-v7gen, before v7-train) on these exact specs, one job at a time (the run
# is then a pure function of the spec): v6-train and v7-gen specs must keep producing them.
V6_TRAIN_DIGEST = 'adc3ad46d8d49fd3d19d1c9ab01db13d5681912179e7edc3e6001a7f6cce9e9e'
V7_GEN_DIGEST = 'a5ad9b54875fa222cbb30ed4028c301d7d60c6854e89d50f0853f013c5c64b94'


def pinned_specs(spec):
    v6 = v6_spec(spec)
    v6['budget']['jobs'] = 12
    v6['max_outstanding'] = 1
    v7 = v7_spec(spec)
    v7['max_outstanding'] = 1
    return v6, v7


def test_v6_train_and_v7_gen_specs_behave_exactly_as_before(block):
    spec, write = block
    v6, v7 = pinned_specs(spec)
    for s, name, want in ((v6, 'v6', V6_TRAIN_DIGEST), (v7, 'v7', V7_GEN_DIGEST)):
        s['out_dir'] = str(Path(spec['out_dir']).with_name(f'out-{name}'))
        assert cli.main([write(s, f'{name}.json'), '--dry-run']) == 0
        assert run_digest(Path(s['out_dir'])) == want, name
    rows = jsonl(Path(v7['out_dir']) / 'jobs.jsonl')
    assert not {'versions', 'batches', 'job_ext'} & set().union(*rows)        # no v7-train keys in v7-gen rows
    ck = json.loads((Path(v7['out_dir']) / 'checkpoint.json').read_text())
    assert not {'train', 'train_mode', 'incarnation'} & set(ck)
    assert json.loads((Path(v6['out_dir']) / 'checkpoint.json').read_text())['train_mode'] == 'v6'
    assert all('adapter' not in u for u in jsonl(Path(v6['out_dir']) / 'updates.jsonl'))


def test_sampler_path_parser_accepts_both_trainer_forms():
    # export mode (TUNIX_SAMPLER_PUBLISH=export) returns tinker://<model>/<id>; the classic save returns
    # tinker://<model>/sampler_weights/<id>. The 2026-12-05 v5p smoke died on the first form.
    assert backends._parse_sampler_path('tinker://model_68bc8087/000013') == ('model_68bc8087', '000013')
    assert backends._parse_sampler_path('tinker://m/sampler_weights/000013') == ('m', '000013')
    for bad in ('tinker://m/weights/000013', 'tinker://m', 'tinker://m/a/b/c', 'tinker:///000013'):
        with pytest.raises(ValueError):
            backends._parse_sampler_path(bad)
