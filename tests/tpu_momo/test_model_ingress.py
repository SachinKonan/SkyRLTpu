"""MOMO with a MODEL-level ingress (spec models.<m>.ingress 'model'): one ingress and one phase for all of a model's
adapters, every adapter committed before the phase opens, each job's requests naming the adapter MOMO drew for it;
the spec keys, the per-adapter capacity default, and digests showing that old specs, v7 specs and the draws are
unchanged. Fakes only (the farm side is tests/tpu_swarm/test_multi_adapter_leases.py)."""
import asyncio
import hashlib
import json
import os
from pathlib import Path

import httpx
import pytest

from tpu.momo import backends, cli
from tpu.momo.backends import FarmExpander, ModelIngressExpander, ModelSpec
from tpu.momo.ingress import IngressSession, ModelIngressSession, adapter_identity, phase_prefix
from tpu.momo.pool import ChildResult, ParentResult, Pool
from tpu.momo.runner import MomoRunner, RunConfig
from tpu.momo.select import Adapter

from test_cli import block   # noqa: E402,F401  (same directory; `block` is a fixture)
from test_ingress import FakeIngress, until   # noqa: E402
from test_v7 import Fake, MODELS, sources, v7_adapters, v7_selector, v7_spec   # noqa: E402

URL = 'http://127.0.0.1:31800'


class FakeModelIngress(FakeIngress):
    """A model-level ingress (inference.max_loras = 3): uploads ADD an adapter (409 past three) and end the phase."""
    def __init__(self, committed=(), max_loras=3, **kw):
        super().__init__(committed=committed, **kw)
        self.max_loras = max_loras

    async def __call__(self, request: httpx.Request):
        if request.url.path == '/skyrl/v1/upload_lora_adapter':
            body = await request.aread()
            name = request.url.params['lora_name']
            self.log.append(('upload', name))
            code = self.upload_codes.pop(0) if self.upload_codes else 200
            if code != 200:
                return httpx.Response(code, text='busy')
            assert hashlib.sha256(body).hexdigest() == request.headers['x-adapter-sha256']
            if name not in self.committed and len(self.committed) >= self.max_loras:
                return httpx.Response(409, text='adapter capacity reached; specify previous_lora_name')
            self.phase = None
            self.committed.add(name)
            return httpx.Response(200, json={'sha256': request.headers['x-adapter-sha256'], 'lora_name': name})
        return await super().__call__(request)


@pytest.fixture
def ingress(monkeypatch):
    holder = {}
    real = httpx.AsyncClient

    class Client(real):
        def __init__(self, *a, **k):
            k['transport'] = httpx.MockTransport(holder['fake'])
            super().__init__(*a, **k)
    monkeypatch.setattr(httpx, 'AsyncClient', Client)
    monkeypatch.setenv('SKYRL_BORROWING_HEARTBEAT_SECONDS', '0.02')

    def make(**kw):
        holder['fake'] = FakeModelIngress(**kw)
        return holder['fake']
    return make


@pytest.fixture
def tars(tmp_path):
    out = {}
    for seed in (1, 3, 4):
        p = tmp_path / f'ahc-muse-s{seed}-a12.tar'
        p.write_bytes(b'muse lora %d ' % seed * 500)
        out[f'muse-s{seed}-a12'] = str(p)
    return out


def session(tars, **kw):
    kw.setdefault('linger', 0.1)
    kw.setdefault('check_seconds', 0.03)
    kw.setdefault('retry_delay', 0.01)
    return ModelIngressSession(URL, tars, prefix=phase_prefix('/out/b2', 'model:muse'), expected_n=32, **kw)


# ---------------------------------------------------------------- session: one phase, every adapter committed

def test_all_adapters_are_committed_before_the_one_shared_phase_opens(ingress, tars):
    fake = ingress()                                     # the ingress has none of them yet
    s = session(tars)
    loras = {name: adapter_identity(tar)[0] for name, tar in tars.items()}
    seen = {}

    async def job(name, hold):
        async with s.job(name) as lora:
            seen[name] = lora
            assert fake.phase == s.phase_id and fake.committed == set(loras.values()), 'all three before any job runs'
            await asyncio.sleep(hold)

    async def main():
        await asyncio.gather(job('muse-s1-a12', 0.1), job('muse-s3-a12', 0.15), job('muse-s4-a12', 0.05),
                             job('muse-s1-a12', 0.02))
        await until(lambda: fake.phase is None)
    asyncio.run(main())
    assert seen == loras, 'each job gets the lora of the adapter it named'
    kinds = [k for k, _ in fake.log if k in ('upload', 'begin')]
    assert kinds == ['upload'] * 3 + ['begin'], 'three uploads, then ONE phase for the jobs of all adapters'
    assert fake.calls('upload') == list(loras.values())
    assert fake.calls('begin') == fake.calls('end') == [s.prefix + '-1'] and fake.expected_n == [32]


def test_committed_adapters_are_not_uploaded_again_and_missing_ones_are(ingress, tars):
    loras = {name: adapter_identity(tar)[0] for name, tar in tars.items()}
    fake = ingress(committed={loras['muse-s1-a12'], loras['muse-s4-a12']})
    s = session(tars)

    async def main():
        async with s.job('muse-s3-a12') as lora:
            assert lora == loras['muse-s3-a12']
        await s.aclose()
    asyncio.run(main())
    assert fake.calls('upload') == [loras['muse-s3-a12']] and s.uploads == 1
    fake2 = ingress(committed=set(loras.values()))       # launched with --adapter-tars: nothing to upload
    s2 = session(tars)

    async def again():
        async with s2.job('muse-s1-a12'):
            pass
        await s2.aclose()
    asyncio.run(again())
    assert fake2.calls('upload') == [] and fake2.calls('begin') == [s2.prefix + '-1']


def test_restarted_ingress_gets_every_adapter_again_before_the_phase_reopens(ingress, tars):
    loras = {name: adapter_identity(tar)[0] for name, tar in tars.items()}
    fake = ingress(committed=set(loras.values()))
    s = session(tars, linger=30.0)

    async def main():
        async with s.job('muse-s4-a12'):
            first = s.phase_id
            fake.phase, fake.committed = None, set()     # the ingress restarted: no phase, no adapters
            await until(lambda: s.phase_id not in (None, first))
            assert fake.committed == set(loras.values()) and fake.phase == s.phase_id
        await s.aclose()
    asyncio.run(main())
    assert sorted(fake.calls('upload')) == sorted(loras.values())


def test_an_ingress_without_room_for_the_adapters_fails_the_jobs(ingress, tars):
    fake = ingress(committed={'frozen-other1', 'frozen-other2', 'frozen-other3'})   # another block's adapters
    s = session(tars, upload_deadline=0.05)

    async def main():
        with pytest.raises(RuntimeError, match='not committed'):
            async with s.job('muse-s1-a12'):
                pass
    asyncio.run(main())
    assert fake.calls('begin') == []


def test_model_session_refuses_one_tar_under_two_names(tars):
    same = dict(tars, **{'muse-s9-a12': tars['muse-s1-a12']})
    with pytest.raises(ValueError, match='same tar'):
        session(same)


# ---------------------------------------------------------------- expander: batches name their adapter

def model_expander(monkeypatch, tars, rollout):
    spec = ModelSpec(model_name='muse/muse-glimmer-30b', renderer_name='muse', env_module='x', env_class='y')
    exp = ModelIngressExpander(spec, URL, tars, phase_namespace='/out/b2', linger=0.05)
    exp._env_type = object()
    monkeypatch.setattr(exp, '_client', lambda adapter, lora: ('client', adapter.name, lora))
    monkeypatch.setattr(backends, '_rollout_parent', rollout)
    return exp


def test_expander_sends_each_batch_through_the_model_ingress_naming_its_adapter(ingress, tars, monkeypatch):
    loras = {name: adapter_identity(tar)[0] for name, tar in tars.items()}
    fake = ingress(committed=set(loras.values()))
    calls = []

    async def rollout(spec, env_type, client, parent, n, step_idx):
        calls.append((client, parent['id'], fake.phase))
        await asyncio.sleep(0.03)
        return ParentResult(parent['id'], [ChildResult(code='c', value=1.0)])
    exp = model_expander(monkeypatch, tars, rollout)
    adapters = {name: Adapter(name, 'muse', tar) for name, tar in tars.items()}

    async def main():
        results = await asyncio.gather(
            exp.expand(adapters['muse-s1-a12'], [{'id': 'p1'}, {'id': 'p2'}], 32),
            exp.expand(adapters['muse-s3-a12'], [{'id': 'p3'}], 32),
            exp.expand(adapters['muse-s4-a12'], [{'id': 'p4'}], 32))
        assert [[r.parent_id for r in rs] for rs in results] == [['p1', 'p2'], ['p3'], ['p4']]
        await exp.aclose()
    asyncio.run(main())
    by_parent = {pid: client for client, pid, _ in calls}
    assert by_parent == {'p1': ('client', 'muse-s1-a12', loras['muse-s1-a12']),
                         'p2': ('client', 'muse-s1-a12', loras['muse-s1-a12']),
                         'p3': ('client', 'muse-s3-a12', loras['muse-s3-a12']),
                         'p4': ('client', 'muse-s4-a12', loras['muse-s4-a12'])}, 'the drawn adapter, never another'
    assert len({phase for _, _, phase in calls}) == 1 and len(fake.calls('begin')) == 1, 'one phase for all adapters'
    assert set(exp.ingress_for.values()) == {URL} and fake.calls('upload') == []
    assert fake.calls('cancel') == fake.calls('begin'), 'aclose ends the shared phase'


def test_expander_refuses_an_adapter_that_is_not_the_model_ingress_s(ingress, tars, monkeypatch):
    ingress()
    exp = model_expander(monkeypatch, tars, None)
    with pytest.raises(RuntimeError, match='not one of'):
        asyncio.run(exp.expand(Adapter('muse-s2-a12', 'muse', '/elsewhere.tar'), [{'id': 'p'}], 32))
    with pytest.raises(RuntimeError, match='not one of'):      # the name of one, the tar of another
        asyncio.run(exp.expand(Adapter('muse-s1-a12', 'muse', tars['muse-s3-a12']), [{'id': 'p'}], 32))


def test_real_clients_are_one_per_adapter_on_the_one_url(tars, monkeypatch):
    import sys
    import types
    made = []

    class Client:
        def __init__(self, url, lora):
            made.append((url, lora))
    mod = types.ModuleType('ttt_discover.rl.ensemble')
    mod.DirectBaseSamplingClient = Client
    for name in ('ttt_discover', 'ttt_discover.rl'):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, 'ttt_discover.rl.ensemble', mod)
    spec = ModelSpec(model_name='m', renderer_name='r', env_module='x', env_class='y')
    exp = ModelIngressExpander(spec, URL + '/', tars)
    a, b = (Adapter(n, 'muse', tars[n]) for n in ('muse-s1-a12', 'muse-s3-a12'))
    assert exp._client(a, 'frozen-a') is exp._client(a, 'frozen-a') is not exp._client(b, 'frozen-b')
    assert made == [(URL, 'frozen-a'), (URL, 'frozen-b')]


# ---------------------------------------------------------------- spec

def model_ingress_spec(spec, tmp_path, models=('gemma', 'qwen'), cap=None):
    """The v7 block spec with `models` moved to a model-level ingress (distinct tars, one ready file per model)."""
    s = v7_spec(spec)
    for m in models:
        ready = tmp_path / f'{m}-model-ingress-ready.json'
        ready.write_text(json.dumps({'url': f'http://127.0.0.1:{9000 + len(m)}'}))
        s['models'][m].update(ingress='model', ingress_ready=str(ready))
        if cap:
            s['models'][m]['max_parents_per_adapter'] = cap
    for a in s['adapters']:
        if a['model'] in models:
            a.pop('ingress_ready')
    return s


def test_model_ingress_spec_validation(block, tmp_path, capsys):
    spec, write = block
    s = model_ingress_spec(spec, tmp_path, models=('gemma',))
    loaded = cli.load_spec(write(s))
    assert cli.model_ingress(loaded['models']['gemma']) and not cli.model_ingress(loaded['models']['qwen'])
    assert cli.main([write(s), '--validate-only']) == 0
    for mutate, msg in [
            (lambda d: d['models']['gemma'].update(ingress='farm'), "must be 'adapter'"),
            (lambda d: d['models']['gemma'].pop('ingress_ready'), 'exactly one of'),
            (lambda d: d['models']['gemma'].update(ingress_url='http://127.0.0.1:1'), 'exactly one of'),
            (lambda d: d['models']['gemma'].update(ingress_ready='/nowhere/ready.json'), 'missing ingress_ready'),
            (lambda d: d['models']['gemma'].update(max_parents_per_adapter=0), 'positive integer'),
            (lambda d: d['models']['gemma'].update(max_parents_per_adapter=4), '>= parents_per_job'),
            (lambda d: d['adapters'][0].update(ingress_url='http://127.0.0.1:2'), 'model-level ingress'),
            # the model keys need ingress 'model'
            (lambda d: d['models']['qwen'].update(ingress_url='http://127.0.0.1:3'), "needs models.qwen.ingress"),
            (lambda d: d['models']['qwen'].update(max_parents_per_adapter=16), "needs models.qwen.ingress"),
            (lambda d: d['adapters'][2].pop('ingress_ready'), 'exactly one of')]:
        d = json.loads(json.dumps(s))
        mutate(d)
        with pytest.raises(cli.SpecError, match=msg):
            cli.load_spec(write(d, name='bad.json'))
    # --static skips the ready file, as for adapter ingresses
    d = json.loads(json.dumps(s))
    d['models']['gemma']['ingress_ready'] = '/not/yet/ready.json'
    assert cli.load_spec(write(d, name='static.json'), runtime_files=False)
    # the table rule (v6 specs) takes a model ingress too, but no per-adapter parent cap
    old = json.loads(json.dumps(spec))
    old['models']['gemma'].update(ingress='model', ingress_url='http://127.0.0.1:4')
    for a in old['adapters']:
        if a['model'] == 'gemma':
            a.pop('ingress_ready')
    assert cli.load_spec(write(old, name='old.json'))
    old['models']['gemma']['max_parents_per_adapter'] = 16
    with pytest.raises(cli.SpecError, match='tree_adapter_ts'):
        cli.load_spec(write(old, name='old.json'))


def test_model_ingress_adapters_default_to_the_models_whole_capacity(block, tmp_path):
    spec, write = block
    s = model_ingress_spec(spec, tmp_path, models=('gemma',))
    s['models']['gemma']['slots'] = 6
    _, cfg = cli.build(cli.load_spec(write(s)), dry_run=True)
    assert cfg.adapter_caps == {'gemma-s1-a12': 48, 'gemma-s2-a12': 48}      # slots x parents_per_job
    assert cfg.max_parents_per_adapter == 0                                   # qwen (adapter ingresses): 2 x ppj
    s['models']['gemma']['max_parents_per_adapter'] = 24
    s['out_dir'] = str(tmp_path / 'out2')
    _, cfg = cli.build(cli.load_spec(write(s)), dry_run=True)
    assert cfg.adapter_caps == {'gemma-s1-a12': 24, 'gemma-s2-a12': 24}
    plain = v7_spec(spec)
    plain['out_dir'] = str(tmp_path / 'out3')
    _, cfg = cli.build(cli.load_spec(write(plain)), dry_run=True)
    assert cfg.adapter_caps == {}, 'a spec without a model ingress has no per-adapter overrides'


def test_runner_capacity_uses_the_adapter_caps(tmp_path):
    srcs = sources(tmp_path)
    log = []
    exps = {m: Fake(m, log) for m in MODELS}
    muse = [a.name for a in v7_adapters() if a.model == 'muse']
    cfg = RunConfig(budget_programs=64, parents_per_job=8, children=4, eps=1e-4,
                    checkpoint_path=str(tmp_path / 'ck.json'), log_path=str(tmp_path / 'jobs.jsonl'),
                    adapter_caps={name: 48 for name in muse})
    r = MomoRunner(Pool.from_trees(srcs, pending_cap=2), v7_selector(srcs), exps, {m: 6 for m in MODELS}, cfg)
    free = r._free_v7()
    assert all(free[name] == 48 for name in muse), 'one adapter may take the whole model (6 slots x 8 parents)'
    assert all(free[a.name] == 16 for a in v7_adapters() if a.model != 'muse'), 'others: 2 x parents_per_job'
    r.out_adapter[muse[0]] = r.out_model['muse'] = 40
    free = r._free_v7()
    assert free[muse[0]] == 8 and free[muse[1]] == 8, 'the per-model in-flight cap still binds'
    with pytest.raises(ValueError, match='max_parents_per_adapter'):
        MomoRunner(Pool.from_trees(srcs, pending_cap=2), v7_selector(srcs), exps, {m: 6 for m in MODELS},
                   RunConfig(budget_programs=64, parents_per_job=8, adapter_caps={muse[0]: 4}))


def test_real_build_makes_one_model_ingress_expander(block, tmp_path, monkeypatch):
    from test_cli_env import _envs
    spec, write = block
    s = model_ingress_spec(spec, tmp_path, models=('gemma',))
    saved = dict(os.environ)
    monkeypatch.setenv('MOMO_GRADING_PREFLIGHT', '0')   # (fake /R registry; the preflight has its own tests)
    try:
        for m, env in _envs().items():
            Path(s['models'][m]['client_env']).write_text(json.dumps(env))
        digests = {}
        for a in s['adapters']:
            if a['model'] == 'gemma':
                Path(a['tar']).write_bytes(a['name'].encode())             # distinct adapters
                digests[a['name']] = hashlib.sha256(a['name'].encode()).hexdigest()
        ready = Path(s['models']['gemma']['ingress_ready'])
        info = dict(json.loads(ready.read_text()), pid=os.getpid(), instance='inst-model',
                    adapters=[dict(lora_name=f'frozen-{d[:16]}', sha256=d) for d in digests.values()])
        ready.write_text(json.dumps(info))
        instances = {info['url']: 'inst-model'}
        for a in s['adapters']:
            if a['model'] == 'qwen':
                one = json.loads(Path(a['ingress_ready']).read_text())
                instances[one['url']] = None
        monkeypatch.setattr(cli, '_status', lambda url, timeout=10.0: {'instance': instances[url]})
        monkeypatch.setattr(FarmExpander, 'prepare', lambda self: None)
        runner, cfg = cli.build(cli.load_spec(write(s)))
        gemma, qwen = runner.exp['gemma'], runner.exp['qwen']
        assert isinstance(gemma, ModelIngressExpander) and gemma.url == info['url']
        assert gemma.tars == {a['name']: a['tar'] for a in s['adapters'] if a['model'] == 'gemma'}
        assert type(qwen) is FarmExpander and len(set(qwen.ingress_for.values())) == 2, 'qwen: one ingress per adapter'
        assert cfg.adapter_caps == {'gemma-s1-a12': 16, 'gemma-s2-a12': 16}  # 2 slots x 8
        runner.pool = None
        # a spec tar that the model ingress did not commit is refused before anything runs
        Path(s['adapters'][0]['tar']).write_bytes(b'another adapter')
        s['out_dir'] = str(tmp_path / 'out-b')
        with pytest.raises(cli.SpecError, match='not one of the adapters committed'):
            cli.build(cli.load_spec(write(s)))
    finally:
        os.environ.clear()
        os.environ.update(saved)


# ---------------------------------------------------------------- unchanged behaviour: digests

# sha256 over a v7 dry run (jobs.jsonl rows without `seconds`, final pool states, selector records and RNG state),
# computed with the code at f17fc212 (the live momo-v7gen, before the model-level ingress) on this exact spec:
# current v7gen specs must keep producing it.
V7_SPEC_DIGEST = '9f914115595caef303195822c9887a902f8f55699696bacaddd4781207109bdc'


def v7_digest(out: Path) -> str:
    rows = [json.loads(x) for x in (out / 'jobs.jsonl').read_text().splitlines()]
    for x in rows:
        x.pop('seconds')
    pool = json.loads((out / 'pool_final.json').read_text())
    ck = json.loads((out / 'checkpoint.json').read_text())
    ck['records'].pop('adapters', None)      # (holds the tmp tar paths)
    blob = dict(rows=rows, states=[[s['id'], s['value'], s.get('origin'), s['code']] for s in pool['states']],
                n=pool['puct_n'], m=pool['puct_m'], T=pool['puct_T'], writer=pool['writer'], tree=pool['tree'],
                records=ck['records'], sched=ck.get('sched'), rng=ck['selector_rng'])
    return hashlib.sha256(json.dumps(blob, sort_keys=True).encode()).hexdigest()


def deterministic(s):
    s = json.loads(json.dumps(s))
    s['max_outstanding'] = 1                 # one job at a time: the run is a pure function of the spec
    return s


def test_v7_specs_behave_exactly_as_before(block):
    spec, write = block
    s = deterministic(v7_spec(spec))
    assert cli.main([write(s), '--dry-run']) == 0
    assert v7_digest(Path(s['out_dir'])) == V7_SPEC_DIGEST


def test_model_ingress_does_not_change_the_draws(block, tmp_path):
    """Same spec, the models moved to model-level ingresses: every draw (tree, parents, model, adapter per parent),
    every commit and the selector state are identical. Only where the requests are sent differs."""
    spec, write = block
    s = deterministic(model_ingress_spec(spec, tmp_path))
    assert cli.main([write(s), '--dry-run']) == 0
    assert v7_digest(Path(s['out_dir'])) == V7_SPEC_DIGEST
    rows = [json.loads(x) for x in (Path(s['out_dir']) / 'jobs.jsonl').read_text().splitlines()]
    assert len(rows) == 20 and {a for x in rows for a in x['adapter'].split('+')} <= {a['name'] for a in s['adapters']}
