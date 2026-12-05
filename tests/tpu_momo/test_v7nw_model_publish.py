"""MOMO v7-train on a MODEL-level ingress (models.<m>.ingress 'model' on a farm_train model): a trained version of
one adapter replaces THAT adapter's slot on the model's one ingress (upload with previous_lora_name; the phase and
the other adapters untouched), with the per-adapter path's guarantees: journal, adoption on restart only if the
ingress serves the journalled version, sampling on the new name, job versions. Fakes only: the real ingress side is
tests/tpu_swarm/test_model_ingress_farms.py (hot swap against fake farms)."""
import asyncio
import hashlib
import json
from pathlib import Path

import httpx
import pytest

from tpu.momo import backends, cli
from tpu.momo.backends import ModelIngressPublisher
from tpu.momo.ingress import ModelIngressSession, adapter_identity, phase_prefix

from test_cli import block   # noqa: E402,F401  (same directory; `block` is a fixture)
from test_ingress import FakeIngress   # noqa: E402
from test_train_v6 import Hooks, World, until   # noqa: E402
from test_v7_train import Client, P, batch, lora_of, names, net, unit, v7train_spec   # noqa: E402,F401

MODEL_URL = 'http://ing-model:31800'


class FakeHotIngress(FakeIngress):
    """serving.Ingress of a model-level ingress as MOMO sees it: `max_loras` committed adapters; an upload naming
    previous_lora_name replaces that one adapter and leaves the phase open (hot swap); an upload without it adds an
    adapter (409 past the slots) and ends the phase, as before.

    MAKE_BEFORE_BREAK (an ingress with a spare LoRA slot, momo-v8-mbb): the same contract for MOMO. The replace
    answers with make_before_break / first_farm_serves, /status reports adapter_spare_slots and the replaced names
    still draining (adapter_draining), and the replaced name is no longer committed (new requests naming it: 409)."""
    MAKE_BEFORE_BREAK = False

    def __init__(self, committed=(), max_loras=3, hot_swap=True):
        super().__init__(committed=committed)
        self.max_loras, self.hot_swap = max_loras, hot_swap
        self.replaced = []                      # (previous, new)
        self.draining = {}                      # replaced name -> requests still in flight on it (mbb)
        self.phase_at_upload = []

    async def __call__(self, request: httpx.Request):
        path = request.url.path
        if path == '/status':
            r = await super().__call__(request)
            extra = {'adapter_hot_swap': True} if self.hot_swap else {}
            if self.hot_swap and self.MAKE_BEFORE_BREAK:
                extra.update(adapter_spare_slots=max(0, self.max_loras + 1 - len(self.committed)),
                             adapter_draining=dict(self.draining))
            return httpx.Response(200, json=dict(r.json(), **extra))
        if path == '/skyrl/v1/upload_lora_adapter':
            body = await request.aread()
            name, previous = request.url.params['lora_name'], request.url.params.get('previous_lora_name')
            self.log.append(('upload', name))
            self.phase_at_upload.append(self.phase)
            assert hashlib.sha256(body).hexdigest() == request.headers['x-adapter-sha256']
            if previous:
                assert self.hot_swap
                if previous not in self.committed and name not in self.committed:
                    return httpx.Response(409, text='previous adapter is not committed')
                self.committed.discard(previous)
                self.committed.add(name)
                self.replaced.append((previous, name))
                if self.MAKE_BEFORE_BREAK:
                    self.draining[previous] = 1
                    return httpx.Response(200, json={
                        'sha256': request.headers['x-adapter-sha256'], 'lora_name': name, 'loaded': [],
                        'hot_swap': True, 'previous_lora_name': previous, 'make_before_break': True,
                        'first_farm_serves': True, 'first_farm_seconds': 8.2})
            else:
                if name not in self.committed and len(self.committed) >= self.max_loras:
                    return httpx.Response(409, text='adapter capacity reached; specify previous_lora_name')
                self.phase = None
                self.committed.add(name)
            return httpx.Response(200, json={'sha256': request.headers['x-adapter-sha256'], 'lora_name': name})
        return await super().__call__(request)


class Publisher(ModelIngressPublisher):
    """The real model-ingress publish; only the sampling client is a fake (it remembers the lora name)."""
    def __init__(self, world, *a, **k):
        super().__init__(*a, **k)
        self.world = world

    def sampling_client(self, exp, lora_name):
        return Client(self.world, exp.adapter_name, lora_name)


def model(world, net, tmp_path, *, run='run', ingress=None, G=2):
    """Three real AdapterTrainExpanders of one model on ONE model-level ingress (a fresh publisher per call, as a
    restarted MOMO builds them)."""
    tars = {}
    for n in names('gemma'):
        tar = tmp_path / f'{n}.tar'
        if not tar.exists():
            tar.write_bytes(f'step-12 adapter {n}'.encode() * 50)
        tars[n] = str(tar)
    if ingress is not None:
        net.ingress['ing-model'] = ingress
    elif 'ing-model' not in net.ingress:
        net.ingress['ing-model'] = FakeHotIngress(committed=[adapter_identity(t)[0] for t in tars.values()])
    pub = Publisher(world, MODEL_URL, tars, model_name='gemma', phase_namespace='/out/b1', linger=0.05)
    lock, units = asyncio.Lock(), []
    for n in names('gemma'):
        u = unit(world, net, tmp_path, n, lock, run=run)
        u.ingress_for, u.publisher = {n: MODEL_URL}, pub      # what cli.build passes (ingress_url=, publisher=)
        pub.register(u)
        u.setup_v6(G, 2, lambda: None)
        units.append(u)
    return units, pub, net.ingress['ing-model'], {n: adapter_identity(t)[0] for n, t in tars.items()}


async def train_once(u, ext, parents):
    await batch(u, ext, parents)
    u.commit_job(ext)
    await until(u.ready)
    return await u.train([], Hooks([]))


# ---------------------------------------------------------------- publish: one slot, phase and peers untouched

def test_publish_replaces_only_that_adapters_slot_on_the_model_ingress(tmp_path, monkeypatch, net):
    world = World()
    monkeypatch.setattr(backends, '_rollout_parent', world.rollout)
    (a, b, c), pub, ing, v0 = model(world, net, tmp_path)
    hold = {}

    async def gen_hook(sampler, parent):
        if parent['id'] == 'b-long':                       # a generation of adapter b that spans a's whole publish
            hold['started'].set()
            await hold['release'].wait()
        else:
            await asyncio.sleep(0.005)
    world.gen_hook = gen_hook

    async def main():
        hold['started'], hold['release'] = asyncio.Event(), asyncio.Event()
        long_b = batch(b, 'b1:1:j0', P('b-long'))
        await hold['started'].wait()
        phase = ing.phase
        info = await train_once(a, 'b1:1:j1', P('a1', 'a2'))
        assert not long_b.done() and ing.phase == phase, "b's generation and the model's phase survive a's publish"
        assert not world.cancelled
        res_a = await batch(a, 'b1:1:j2', P('a3'))
        res_c = await batch(c, 'b1:1:j2', P('c1'))
        hold['release'].set()
        res_b = await long_b
        state = a.train_state()
        await asyncio.gather(a.aclose(), b.aclose(), c.aclose())
        return info, res_a, res_b, res_c, state, phase
    info, res_a, res_b, res_c, state, phase = asyncio.run(main())
    new = lora_of(net.trainer.tars[(f'trained_{a.adapter_name}', '000013')])
    # ONE upload: a's new tar, sent as the replacement of a's step-12 adapter, while the phase was open
    assert ing.calls('upload') == [new] and ing.replaced == [(v0[a.adapter_name], new)]
    assert ing.phase_at_upload == [phase] and ing.calls('begin') == [phase], 'one phase, never ended by the publish'
    assert ing.committed == {new, v0[b.adapter_name], v0[c.adapter_name]}, 'b and c keep their versions'
    assert pub.shared.replaced == 1 and pub.shared.uploads == 1
    # sampling: a's later parents use the new name, b and c their own step-12 names
    by_parent = {e[2]: e[3] for e in world.log if e[0] == 'sample'}
    assert by_parent == {'b-long': v0[b.adapter_name], 'a1': v0[a.adapter_name], 'a2': v0[a.adapter_name],
                         'a3': new, 'c1': v0[c.adapter_name]}
    assert res_a[0].v6_version == 1 and res_b[0].v6_version == 0 and res_c[0].v6_version == 0
    assert (b.version, c.version) == (0, 0)
    # the per-adapter path's records: update info, checkpoint state, journal
    assert info['version'] == 1 and info['lora_name'] == new and Path(info['peft_tar']).is_file()
    assert state == dict(version=1, state_path=info['state_path'], sampler_path=info['sampler_path'],
                         peft_tar=info['peft_tar'], lora_name=new, source=a.source)
    j = json.loads((Path(a.settings.log_path) / 'publish.json').read_text())
    assert (j['version'], j['lora_name'], j['peft_tar']) == (1, new, info['peft_tar'])


def test_second_update_replaces_the_first_and_two_adapters_publish_independently(tmp_path, monkeypatch, net):
    world = World()
    monkeypatch.setattr(backends, '_rollout_parent', world.rollout)
    (a, b, c), pub, ing, v0 = model(world, net, tmp_path)

    async def main():
        i1 = await train_once(a, 'b1:1:j1', P('a1', 'a2'))
        ib = await train_once(b, 'b1:1:j1', P('b1', 'b2'))
        i2 = await train_once(a, 'b1:1:j2', P('a3', 'a4'))
        await asyncio.gather(a.aclose(), b.aclose(), c.aclose())
        return i1, ib, i2
    i1, ib, i2 = asyncio.run(main())
    assert ing.replaced == [(v0[a.adapter_name], i1['lora_name']), (v0[b.adapter_name], ib['lora_name']),
                            (i1['lora_name'], i2['lora_name'])]
    assert ing.committed == {i2['lora_name'], ib['lora_name'], v0[c.adapter_name]}
    assert (a.version, b.version, c.version) == (2, 1, 0) and len(ing.calls('begin')) == 1


def test_an_ingress_without_hot_swap_is_refused_before_anything_is_uploaded(tmp_path, monkeypatch, net):
    world = World()
    monkeypatch.setattr(backends, '_rollout_parent', world.rollout)
    tars = {n: tmp_path / f'{n}.tar' for n in names('gemma')}
    for n, t in tars.items():
        t.write_bytes(f'step-12 adapter {n}'.encode() * 50)
    old = FakeHotIngress(committed=[adapter_identity(str(t))[0] for t in tars.values()], hot_swap=False)
    (a, b, c), pub, ing, v0 = model(world, net, tmp_path, ingress=old)

    async def main():
        await batch(a, 'b1:1:j1', P('a1', 'a2'))
        a.commit_job('b1:1:j1')
        await until(a.ready)
        with pytest.raises(RuntimeError, match='adapter_hot_swap'):
            await a.train([], Hooks([]))
        await asyncio.gather(a.aclose(), b.aclose(), c.aclose())
    asyncio.run(main())
    assert ing.calls('upload') == [] and ing.committed == set(v0.values()) and a.version == 0


# ---------------------------------------------------------------- resume

def test_resume_samples_the_published_version_and_a_restarted_ingress_gets_it_back(tmp_path, monkeypatch, net):
    world = World()
    monkeypatch.setattr(backends, '_rollout_parent', world.rollout)
    (a, b, c), pub, ing, v0 = model(world, net, tmp_path)

    async def first():
        info = await train_once(a, 'b1:1:j1', P('a1', 'a2'))
        states = [u.train_state() for u in (a, b, c)]
        await asyncio.gather(a.aclose(), b.aclose(), c.aclose())
        return info, states
    info, states = asyncio.run(first())
    new = info['lora_name']

    # (1) MOMO restarts, the ingress kept running: nothing is uploaded, a samples its version 1
    units2, pub2, _, _ = model(world, net, tmp_path)
    for u, st in zip(units2, states):
        u.restore_train_state(st)

    async def again(units, ext):
        res_b = await batch(units[1], ext, P('b9'))        # b's job opens the phase: every adapter is checked
        res_a = await batch(units[0], ext, P('a9'))
        await asyncio.gather(*(u.aclose() for u in units))
        return res_a, res_b
    res_a, res_b = asyncio.run(again(units2, 'b1:2:j1'))
    assert ing.calls('upload') == [new] and pub2.shared.uploads == 0
    assert res_a[0].v6_version == 1 and res_b[0].v6_version == 0
    assert [e[3] for e in world.log if e[0] == 'sample' and e[2] == 'a9'] == [new]

    # (2) the ingress restarted too: it serves the three step-12 tars again; a's version 1 replaces a's step-12 one
    fresh = FakeHotIngress(committed=list(v0.values()))
    units3, pub3, ing3, _ = model(world, net, tmp_path, ingress=fresh)
    for u, st in zip(units3, states):
        u.restore_train_state(st)
    world.log.clear()
    res_a, res_b = asyncio.run(again(units3, 'b1:3:j1'))
    assert ing3.replaced == [(v0[units3[0].adapter_name], new)] and ing3.calls('upload') == [new]
    assert ing3.committed == {new, v0[units3[1].adapter_name], v0[units3[2].adapter_name]}
    assert ing3.phase_at_upload == [None], 'before the phase opens'
    assert [e[3] for e in world.log if e[0] == 'sample' and e[2] == 'a9'] == [new]
    assert [e[3] for e in world.log if e[0] == 'sample' and e[2] == 'b9'] == [v0[units3[1].adapter_name]]


@pytest.mark.parametrize('uploaded', [True, False])
def test_interrupted_publish_on_the_model_ingress_is_adopted_only_if_it_is_served(tmp_path, monkeypatch, net,
                                                                                    uploaded):
    world = World()
    monkeypatch.setattr(backends, '_rollout_parent', world.rollout)
    (a, b, c), pub, ing, v0 = model(world, net, tmp_path)
    real = pub.publish

    async def crash(exp, tar, digest=None):
        if uploaded:
            await real(exp, tar, digest)                   # the ingress took it ...
        raise RuntimeError('MOMO died')                    # ... but the runner never checkpointed the update
    pub.publish = crash

    async def first():
        await batch(a, 'b1:1:j1', P('a1', 'a2'))
        a.commit_job('b1:1:j1')
        await until(a.ready)
        states = [u.train_state() for u in (a, b, c)]      # what the checkpoint holds: a at version 0
        with pytest.raises(RuntimeError, match='MOMO died'):
            await a.train([], Hooks([]))
        await asyncio.gather(a.aclose(), b.aclose(), c.aclose())
        return states
    states = asyncio.run(first())
    tar13 = lora_of(net.trainer.tars[(f'trained_{a.adapter_name}', '000013')])
    assert ing.committed == ({tar13} if uploaded else {v0[a.adapter_name]}) | {v0[b.adapter_name], v0[c.adapter_name]}
    (a2, b2, c2), pub2, _, _ = model(world, net, tmp_path)
    for u, st in zip((a2, b2, c2), states):
        u.restore_train_state(st)
    uploads_before = list(ing.calls('upload'))

    async def again():
        # ANOTHER adapter's job opens the phase first: the commit check must not put a's version 0 back over the
        # served version 1 (it could not anyway: the old name is retired), nor wait for a to be drawn
        res_b = await batch(b2, 'b1:2:j1', P('b1'))
        res_a = await batch(a2, 'b1:2:j1', P('a3'))
        a2.commit_job('b1:2:j1')
        info = None
        if not uploaded:
            await until(a2.ready)                          # the 2 persisted groups re-streamed: the update re-made
            info = await a2.train([], Hooks([]))
        await asyncio.gather(a2.aclose(), b2.aclose(), c2.aclose())
        return res_a, res_b, info
    res_a, res_b, info = asyncio.run(again())
    assert res_b[0].v6_version == 0
    if uploaded:
        assert a2.adopted == 1 and a2.version == 1 and res_a[0].v6_version == 1
        assert ing.calls('upload') == uploads_before, 'nothing uploaded at the restart'
        assert [e[3] for e in world.log if e[0] == 'sample' and e[2] == 'a3'] == [tar13]
        assert a2.state_path == f'tinker://trained_{a.adapter_name}/weights/000013'
    else:
        assert a2.adopted == 0 and res_a[0].v6_version == 0 and info['version'] == 1
        assert [e[3] for e in world.log if e[0] == 'sample' and e[2] == 'a3'] == [v0[a.adapter_name]]
        assert ing.replaced == [(v0[a.adapter_name], tar13)]
    assert ing.committed == {tar13, v0[b.adapter_name], v0[c.adapter_name]}


# ---------------------------------------------------------------- session

def test_session_replace_is_idempotent_and_knows_what_an_upload_replaces(tmp_path, net):
    tars = {}
    for i in (1, 2, 3):
        p = tmp_path / f's{i}.tar'
        p.write_bytes(b'lora %d ' % i * 300)
        tars[f's{i}'] = str(p)
    v0 = {n: adapter_identity(t)[0] for n, t in tars.items()}
    ing = net.ingress['ing-model'] = FakeHotIngress(committed=list(v0.values()))
    s = ModelIngressSession(MODEL_URL, tars, prefix=phase_prefix('/out', 'model:m'), expected_n=4, linger=0.05,
                            check_seconds=0.03, retry_delay=0.01)
    new1, new2 = tmp_path / 's2-v1.tar', tmp_path / 's2-v2.tar'
    new1.write_bytes(b'v1 ' * 300)
    new2.write_bytes(b'v2 ' * 300)

    async def main():
        n1 = await s.replace('s2', str(new1))
        assert await s.replace('s2', str(new1)) == n1      # the same tar again: committed already, no upload
        n2 = await s.replace('s2', str(new2))
        async with s.job('s2') as lora:
            assert lora == n2
        async with s.job('s1') as lora:
            assert lora == v0['s1']
        await s.aclose()
        return n1, n2
    n1, n2 = asyncio.run(main())
    assert ing.replaced == [(v0['s2'], n1), (n1, n2)] and ing.calls('upload') == [n1, n2]
    assert s.earlier['s2'] == [n1, v0['s2']] and s.earlier['s1'] == []
    assert ing.committed == {v0['s1'], n2, v0['s3']}
    with pytest.raises(ValueError, match='same tar as another adapter'):
        s.set_adapter('s1', str(new2))


# ---------------------------------------------------------------- make-before-break ingress (momo-v8-mbb)
@pytest.mark.parametrize('case', ['test_publish_replaces_only_that_adapters_slot_on_the_model_ingress',
                                  'test_second_update_replaces_the_first_and_two_adapters_publish_independently',
                                  'test_resume_samples_the_published_version_and_a_restarted_ingress_gets_it_back'])
def test_publisher_contract_is_the_same_on_a_make_before_break_ingress(case, tmp_path, monkeypatch, net):
    """What the publisher waits for is unchanged by make-before-break: the upload's receipt (name + sha256) and the
    new name in committed_adapters. Publish, the second update, and resume run as on the in-place ingress."""
    monkeypatch.setattr(FakeHotIngress, 'MAKE_BEFORE_BREAK', True)
    globals()[case](tmp_path, monkeypatch, net)
    assert any(isinstance(i, FakeHotIngress) and i.draining for i in net.ingress.values()), 'a replace happened'


@pytest.mark.parametrize('served', [True, False])
def test_interrupted_publish_is_adopted_only_if_served_on_a_make_before_break_ingress(served, tmp_path, monkeypatch,
                                                                                      net):
    monkeypatch.setattr(FakeHotIngress, 'MAKE_BEFORE_BREAK', True)
    test_interrupted_publish_on_the_model_ingress_is_adopted_only_if_it_is_served(tmp_path, monkeypatch, net, served)


# ---------------------------------------------------------------- spec

def model_train_spec(spec, tmp_path):
    """The v7-train block spec with gemma (farm_train) moved to a model-level ingress."""
    s = v7train_spec(spec, tmp_path)
    ready = tmp_path / 'model-gemma-ready.json'
    ready.write_text(json.dumps({'url': MODEL_URL}))
    s['models']['gemma'].update(ingress='model', ingress_ready=str(ready))
    for a in s['adapters']:
        if a['model'] == 'gemma':
            a.pop('ingress_ready', None)
            a.pop('ingress_url', None)
    return s


def test_v7_train_spec_takes_a_model_level_ingress(block, tmp_path, capsys):
    spec, write = block
    s = model_train_spec(spec, tmp_path)
    loaded = cli.load_spec(write(s))
    assert cli.model_ingress(loaded['models']['gemma']) and cli.v7_train(loaded)
    assert cli.main([write(s), '--validate-only', '--static']) == 0
    # a model-ingress adapter defaults to the model's whole capacity; models.<m>.max_parents_per_adapter sets it
    ppj = s['budget']['parents_per_job']
    gemma = [a['name'] for a in s['adapters'] if a['model'] == 'gemma']
    assert cli.adapter_caps(loaded) == {n: s['models']['gemma']['slots'] * ppj for n in gemma}
    capped = json.loads(json.dumps(s))
    capped['models']['gemma']['max_parents_per_adapter'] = 2 * ppj
    assert cli.adapter_caps(cli.load_spec(write(capped, 'cap.json'))) == {n: 2 * ppj for n in gemma}

    def bad(change, message, name='bad.json'):
        d = json.loads(json.dumps(s))
        change(d)
        with pytest.raises(cli.SpecError, match=message):
            cli.load_spec(write(d, name))
    bad(lambda d: d['adapters'][0].update(ingress_url='http://127.0.0.1:2'), 'model-level ingress')
    bad(lambda d: d['models']['gemma'].pop('ingress_ready'), 'exactly one of ingress_ready / ingress_url')
    bad(lambda d: d['models']['gemma'].update(ingress_ready='TBD: the model ingress'), 'not filled in')
    bad(lambda d: d['models']['gemma'].update(ingress='farm'), "must be 'adapter'")
    # a legacy (non-v7) trainable model cannot have one
    legacy = json.loads(json.dumps(s))
    legacy['train'] = {'mode': 'v6'}
    with pytest.raises(cli.SpecError):
        cli.load_spec(write(legacy, 'legacy.json'))
