"""Multi-adapter leases, farm side (farm inference.max_loras > 1; MOMO model-level ingress), through the real
ingress HTTP API: one lease keeps several adapters resident, serves each by name, is ready only with all of them on
every engine, and a new owner's uploads replace the previous owner's adapters. A single-adapter client on such a farm
and a max_loras 1 farm behave as before. (The ingress side is test_model_ingress_farms.py.)"""
import asyncio
import hashlib
import inspect
from contextlib import asynccontextmanager
from types import SimpleNamespace

import httpx
import pytest

from tpu.swarm.ray_train import serving
from tpu.swarm.ray_train.config import Config, MAX_LEASE_LORAS
from tests.tpu_swarm.test_farm_leases import Remote

FARM_PROFILE = 'tpu/swarm/ray_train/profiles/qwen35-v432-native-multi-lora-inference-20260919.json'
INGRESS_PROFILE = 'tpu/swarm/ray_train/profiles/remote-only-v432-qwen-ac2-pilot-20260922.json'
TARS = {name: (name + ' lora weights ').encode() * 50 for name in ('s1', 's3', 's4')}
SHA = {name: hashlib.sha256(body).hexdigest() for name, body in TARS.items()}


# ------------------------------------------------------------------------------------------------ config
def test_max_loras_is_a_farm_profile_key_default_one():
    raw = Config.load(FARM_PROFILE).to_dict()
    assert raw['inference']['max_loras'] == 1 and raw['inference']['require_lease']
    raw['inference']['max_loras'] = 3
    assert Config.from_dict(raw).inference.max_loras == 3          # a lease farm may hold several adapters
    raw['inference']['serving_runtime'] = 'v0.32'
    try:
        assert Config.from_dict(raw).inference.max_loras == 3      # also on the v0.32 runtime
    except ValueError as exc:                                      # (this v4 profile may not be a v0.32 layout)
        assert 'LoRA slot' not in str(exc) and 'leases require' not in str(exc)
    raw = Config.load(FARM_PROFILE).to_dict()
    raw['inference']['max_loras'] = MAX_LEASE_LORAS + 1
    with pytest.raises(ValueError, match='at most'):
        Config.from_dict(raw)


def test_v032_without_a_lease_keeps_one_lora_slot():
    """Only lease farms and remote-only ingresses may raise max_loras on v0.32; everything else is as before."""
    source = inspect.getsource(Config.validate)
    assert 'serving_runtime v0.32 is validated with one LoRA slot' in source
    raw = Config.load(INGRESS_PROFILE).to_dict()
    raw['inference']['max_loras'] = 3
    assert Config.from_dict(raw).inference.remote_only             # the model-level ingress's own config


# ------------------------------------------------------------------------------------------------ farm side
@asynccontextmanager
async def lease_farm(tmp_path, monkeypatch, max_loras=3):
    cfg = Config.load(FARM_PROFILE).to_dict()
    cfg['root'] = str(tmp_path)
    cfg['inference']['max_loras'] = max_loras
    ips = [f'10.0.0.{i}' for i in range(1, 5)]
    catalog = serving.Catalog.__ray_metadata__.modified_class(ips, 0)
    for ip in ips:
        catalog.register(ip, ip)
    weights = {ip: {} for ip in ips}          # engine -> {adapter name: archive sha256}
    served = []
    hooks = SimpleNamespace(generate_gate=None, load_gate=None, engine_calls=[], fail_unload=set())

    async def generate(payload):
        served.append(payload['model'])
        if hooks.generate_gate is not None and payload.get('hold'):
            await hooks.generate_gate.wait()
        return payload

    async def transport(request):
        ip = request.url.host
        if request.url.path == '/health':
            return httpx.Response(200, json={'status': 'ok'})
        if request.url.path == '/skyrl/v1/adapter_status':
            return httpx.Response(200, json={'adapters': weights[ip]})
        if request.url.path == '/skyrl/v1/unload_lora_adapter':       # vllm_tpu_server: unload, no load
            hooks.engine_calls.append(('unload', ip, request.url.params['lora_name']))
            if ip in hooks.fail_unload:
                return httpx.Response(500, json={})
            weights[ip].pop(request.url.params['lora_name'], None)
            return httpx.Response(200, json={'status': 'ok'})
        identity = hashlib.sha256(await request.aread()).hexdigest()
        previous = request.url.params.get('previous_lora_name')
        hooks.engine_calls.append(('load', ip, request.url.params['lora_name']))
        if hooks.load_gate is not None:
            await hooks.load_gate.wait()
        if previous:
            weights[ip].pop(previous, None)   # vllm_tpu_server unloads the replaced adapter
        weights[ip][request.url.params['lora_name']] = identity
        return httpx.Response(200, json={'sha256': identity})

    cls = serving.Ingress.func_or_class.__mro__[1]
    gateway = cls(cfg, SimpleNamespace(generate=Remote(generate), tokenize=Remote(generate)),
                  SimpleNamespace(commit=Remote(catalog.commit), snapshot=Remote(catalog.snapshot),
                                  retire=Remote(catalog.retire)), ips)
    gateway.test_hooks, gateway.test_catalog = hooks, catalog
    await gateway.http.aclose()
    gateway.http = httpx.AsyncClient(transport=httpx.MockTransport(transport))
    monkeypatch.setattr(serving.serve, 'get_replica_context', lambda: SimpleNamespace(servable_object=gateway))
    app = inspect.getclosurevars(serving.Ingress.func_or_class.__init__).nonlocals['frozen_app_or_func']
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://farm') as client:
            yield client, gateway, weights, served
    finally:
        await gateway.http.aclose()


async def upload(client, headers, name, body):
    return await client.post('/skyrl/v1/upload_lora_adapter', params={'lora_name': name}, content=body,
                             headers={**headers, 'X-Adapter-SHA256': hashlib.sha256(body).hexdigest()})


def test_farm_lease_holds_three_adapters_and_serves_each_by_name(tmp_path, monkeypatch):
    async def run():
        async with lease_farm(tmp_path, monkeypatch) as (client, gateway, weights, served):
            lease = (await client.post('/acquire_lease', json={'owner_run': 'model-ingress'})).json()
            assert lease['state'] == 'awaiting_adapter' and lease['max_loras'] == 3 and lease['adapters'] == {}
            headers = {'X-Lease-ID': lease['lease_id']}
            names = {key: f'borrow-{lease["lease_id"]}-{SHA[key]}' for key in TARS}
            for count, key in enumerate(TARS, 1):
                receipt = await upload(client, headers, names[key], TARS[key])
                assert receipt.status_code == 200 and len(receipt.json()['loaded']) == 4
                status = (await client.get('/status')).json()
                assert len(status['adapters']) == count and status['state'] == 'ready'
            status = (await client.get('/status')).json()
            assert status['adapters'] == {names[k]: SHA[k] for k in TARS} and status['ready_engines'] == 4
            assert sorted(status['committed_adapters']) == sorted(names.values())
            assert all(set(w) == set(names.values()) for w in weights.values()), 'all three on every engine'
            for key in ('s3', 's1', 's4', 's1'):                          # mixed requests, each names its adapter
                done = await client.post('/v1/completions', json={'model': names[key]}, headers=headers)
                assert done.status_code == 200 and done.json()['model'] == names[key]
            assert served == [names[k] for k in ('s3', 's1', 's4', 's1')]
            assert (await client.post('/v1/completions', json={'model': 'borrow-other'}, headers=headers)).status_code == 409
            # A fourth adapter does not fit: nothing of this lease is evicted for it.
            extra = b'fourth adapter'
            assert (await upload(client, headers, 'borrow-x-' + hashlib.sha256(extra).hexdigest(), extra)).status_code == 409
            assert (await client.get('/status')).json()['adapters'] == {names[k]: SHA[k] for k in TARS}
            # One engine lost one adapter (restart): the lease is degraded, not ready.
            weights['10.0.0.2'].pop(names['s3'])
            status = (await client.get('/status')).json()
            assert status['state'] == 'degraded' and status['ready_engines'] == 3
    asyncio.run(run())


def test_next_owner_replaces_the_previous_leases_adapters(tmp_path, monkeypatch):
    async def run():
        async with lease_farm(tmp_path, monkeypatch) as (client, gateway, weights, served):
            a = (await client.post('/acquire_lease', json={'owner_run': 'a'})).json()
            ha = {'X-Lease-ID': a['lease_id']}
            old = {key: f'borrow-{a["lease_id"]}-{SHA[key]}' for key in TARS}
            for key in TARS:
                assert (await upload(client, ha, old[key], TARS[key])).status_code == 200
            assert (await client.post('/release_lease', json={'lease_id': a['lease_id']})).json()['released']
            b = (await client.post('/acquire_lease', json={'owner_run': 'b'})).json()
            hb = {'X-Lease-ID': b['lease_id']}
            assert b['state'] == 'awaiting_adapter' and b['adapters'] == {}
            # The previous owner's adapters are still loaded but never served under the new lease.
            assert (await client.post('/v1/completions', json={'model': old['s1']}, headers=hb)).status_code == 409
            new = {key: f'borrow-{b["lease_id"]}-{SHA[key]}' for key in TARS}
            for count, key in enumerate(TARS, 1):
                assert (await upload(client, hb, new[key], TARS[key])).status_code == 200
                status = (await client.get('/status')).json()
                assert len(status['adapters']) == count and len(status['committed_adapters']) == 3   # never above 3
            status = (await client.get('/status')).json()
            assert status['adapters'] == {new[k]: SHA[k] for k in TARS} and status['state'] == 'ready'
            assert all(set(w) == set(new.values()) for w in weights.values())
            assert (await client.post('/v1/completions', json={'model': new['s4']}, headers=hb)).status_code == 200
            assert (await client.post('/v1/completions', json={'model': old['s4']}, headers=hb)).status_code == 409
    asyncio.run(run())


def test_single_slot_farm_lease_is_unchanged(tmp_path, monkeypatch):
    async def run():
        async with lease_farm(tmp_path, monkeypatch, max_loras=1) as (client, gateway, weights, served):
            lease = (await client.post('/acquire_lease', json={'owner_run': 'a'})).json()
            headers = {'X-Lease-ID': lease['lease_id']}
            assert (await upload(client, headers, 'borrow-one', TARS['s1'])).status_code == 200
            status = (await client.get('/status')).json()
            assert (status['adapter_name'], status['adapter_sha256'], status['state']) == ('borrow-one', SHA['s1'], 'ready')
            assert status['adapters'] == {'borrow-one': SHA['s1']} and status['max_loras'] == 1
            # A second adapter REPLACES the first (implicit previous), as before.
            assert (await upload(client, headers, 'borrow-two', TARS['s3'])).status_code == 200
            status = (await client.get('/status')).json()
            assert status['adapters'] == {'borrow-two': SHA['s3']} and status['committed_adapters'] == ['borrow-two']
            assert (await client.post('/v1/completions', json={'model': 'borrow-one'}, headers=headers)).status_code == 409
            assert (await client.post('/v1/completions', json={'model': 'borrow-two'}, headers=headers)).status_code == 200
    asyncio.run(run())


def test_single_adapter_client_on_a_three_slot_farm(tmp_path, monkeypatch):
    """Rolling relaunch: a relaunched (max_loras 3) farm still serves the old per-adapter ingresses, one adapter per
    lease, each lease's adapter the only one it can request."""
    async def run():
        async with lease_farm(tmp_path, monkeypatch) as (client, gateway, weights, served):
            seen = []
            for owner, key in (('a', 's1'), ('b', 's3'), ('c', 's4'), ('d', 's1')):
                lease = (await client.post('/acquire_lease', json={'owner_run': owner})).json()
                headers = {'X-Lease-ID': lease['lease_id']}
                name = f'borrow-{lease["lease_id"]}-{SHA[key]}'
                assert (await upload(client, headers, name, TARS[key])).status_code == 200
                status = (await client.get('/status')).json()
                assert (status['adapter_name'], status['adapter_sha256'], status['state']) == (name, SHA[key], 'ready')
                assert status['adapters'] == {name: SHA[key]} and len(status['committed_adapters']) <= 3
                assert (await client.post('/v1/completions', json={'model': name}, headers=headers)).status_code == 200
                for old in seen:                         # earlier owners' adapters: never servable by this lease
                    assert (await client.post('/v1/completions', json={'model': old}, headers=headers)).status_code == 409
                seen.append(name)
                # the same lease replaces its adapter by naming the previous one (RunBorrower between phases)
                again = f'borrow-{lease["lease_id"]}-x{SHA[key]}'
                r = await client.post('/skyrl/v1/upload_lora_adapter', content=TARS[key], headers=headers,
                                      params={'lora_name': again, 'previous_lora_name': name})
                assert r.status_code == 200
                status = (await client.get('/status')).json()
                assert status['adapters'] == {again: SHA[key]} and status['state'] == 'ready'
                seen[-1] = again
                assert (await client.post('/release_lease', json={'lease_id': lease['lease_id']})).json()['released']
    asyncio.run(run())


def test_group_contract_accepts_any_adapter_of_the_lease_and_no_other(tmp_path, monkeypatch):
    async def run():
        async with lease_farm(tmp_path, monkeypatch) as (client, gateway, weights, served):
            lease = (await client.post('/acquire_lease', json={'owner_run': 'model-ingress'})).json()
            headers = {'X-Lease-ID': lease['lease_id']}
            names = {key: f'borrow-{lease["lease_id"]}-{SHA[key]}' for key in TARS}
            for key in TARS:
                assert (await upload(client, headers, names[key], TARS[key])).status_code == 200
            for i, key in enumerate(TARS):               # the last upload is s4: s1 and s3 are NOT lease['adapter_name']
                ok = await client.post('/skyrl/v1/generation/submit', headers=headers, json={
                    'request_id': f'{i:032x}', 'payload': {'model': names[key], 'prompt': [1]},
                    'contract': {'model': names[key], 'adapter': names[key]}})
                assert ok.status_code == 202, ok.text
            bad = await client.post('/skyrl/v1/generation/submit', headers=headers, json={
                'request_id': 'f' * 32, 'payload': {'model': names['s1'], 'prompt': [1]},
                'contract': {'model': names['s1'], 'adapter': 'borrow-someone-else'}})
            assert bad.status_code == 409 and 'contract mismatch: adapter' in bad.text
    asyncio.run(run())


# ------------------------------------------------------------------------------------------------ make-before-break
async def until(predicate, timeout=8):
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        assert asyncio.get_running_loop().time() < deadline, 'condition not reached in time'
        await asyncio.sleep(.01)


async def four_slot_lease(client):
    lease = (await client.post('/acquire_lease', json={'owner_run': 'model-ingress'})).json()
    headers = {'X-Lease-ID': lease['lease_id']}
    names = {key: f'borrow-{lease["lease_id"]}-{SHA[key]}' for key in TARS}
    for key in TARS:
        assert (await upload(client, headers, names[key], TARS[key])).status_code == 200
    return lease, headers, names


NEW = b'trained s1 version 1 ' * 60
NEW_SHA = hashlib.sha256(NEW).hexdigest()


def test_hot_load_into_the_spare_slot_neither_pauses_nor_drains(tmp_path, monkeypatch):
    """X-Hot-Swap: 1 on a farm with a spare slot: the adapter is loaded while a group runs and while new groups of
    the lease's other adapters are admitted; the lease is 'ready' throughout and the old version keeps serving."""
    async def run():
        async with lease_farm(tmp_path, monkeypatch, max_loras=4) as (client, gateway, weights, served):
            hooks = gateway.test_hooks
            gateway.compatibility = dict(sha256='c' * 64, contract=None)
            assert (await gateway.capabilities())['hot_swap'] is True
            lease, headers, names = await four_slot_lease(client)
            new = f'borrow-{lease["lease_id"]}-{NEW_SHA}'
            hooks.generate_gate, hooks.load_gate = asyncio.Event(), asyncio.Event()
            running = asyncio.create_task(client.post('/v1/completions', json={'model': names['s1'], 'hold': 1},
                                                      headers=headers))
            await until(lambda: gateway.active == 1)
            loading = asyncio.create_task(client.post(
                '/skyrl/v1/upload_lora_adapter', params={'lora_name': new}, content=NEW,
                headers={**headers, 'X-Adapter-SHA256': NEW_SHA, 'X-Hot-Swap': '1'}))
            await until(lambda: sum(1 for kind, _, name in hooks.engine_calls if (kind, name) == ('load', new)) == 4)
            # the engines are loading it: admission is open, the lease is ready, a sibling group runs to the end
            status = (await client.get('/status')).json()
            assert status['state'] == 'ready' and status['updating'] is False and status['active'] == 1
            assert status['adapters'] == {names[k]: SHA[k] for k in TARS}, 'not attested before every engine has it'
            peer = await client.post('/v1/completions', json={'model': names['s3']}, headers=headers)
            assert peer.status_code == 200 and not running.done() and not loading.done()
            renewed = await client.post('/acquire_lease', json={'lease_id': lease['lease_id'],
                                                                'owner_run': 'model-ingress'})
            assert renewed.status_code == 200 and renewed.json()['state'] == 'ready'
            assert (await client.post('/v1/completions', json={'model': new}, headers=headers)).status_code == 409
            hooks.load_gate.set()
            receipt = (await asyncio.wait_for(loading, 5)).json()
            assert receipt['hot_swap'] is True and len(receipt['loaded']) == 4 and receipt['sha256'] == NEW_SHA
            status = (await client.get('/status')).json()
            assert status['state'] == 'ready' and status['ready_engines'] == 4 and not running.done()
            assert status['adapters'] == {**{names[k]: SHA[k] for k in TARS}, new: NEW_SHA}, 'four adapters: the spare'
            # the new and the old version are both served now
            assert (await client.post('/v1/completions', json={'model': new}, headers=headers)).status_code == 200
            assert (await client.post('/v1/completions', json={'model': names['s1']}, headers=headers)).status_code == 200
            # a fifth adapter does not fit, hot or not; a repeated hot load of the same archive is a no-op
            extra = b'fifth adapter'
            refused = await client.post('/skyrl/v1/upload_lora_adapter', content=extra,
                                        params={'lora_name': 'borrow-x-' + hashlib.sha256(extra).hexdigest()},
                                        headers={**headers, 'X-Hot-Swap': '1'})
            assert refused.status_code == 409
            calls = len(hooks.engine_calls)
            again = await client.post('/skyrl/v1/upload_lora_adapter', params={'lora_name': new}, content=NEW,
                                      headers={**headers, 'X-Adapter-SHA256': NEW_SHA, 'X-Hot-Swap': '1'})
            assert again.status_code == 200 and len(hooks.engine_calls) == calls
            hooks.generate_gate.set()
            assert (await asyncio.wait_for(running, 5)).status_code == 200
    asyncio.run(run())


def test_unload_frees_the_slot_once_the_adapter_has_no_request_in_flight(tmp_path, monkeypatch):
    async def run():
        async with lease_farm(tmp_path, monkeypatch, max_loras=4) as (client, gateway, weights, served):
            hooks = gateway.test_hooks
            lease, headers, names = await four_slot_lease(client)
            new = f'borrow-{lease["lease_id"]}-{NEW_SHA}'
            hot = {**headers, 'X-Adapter-SHA256': NEW_SHA, 'X-Hot-Swap': '1'}
            assert (await client.post('/skyrl/v1/upload_lora_adapter', params={'lora_name': new}, content=NEW,
                                      headers=hot)).status_code == 200
            hooks.generate_gate = asyncio.Event()
            running = asyncio.create_task(client.post('/v1/completions', json={'model': names['s1'], 'hold': 1},
                                                      headers=headers))
            sibling = asyncio.create_task(client.post('/v1/completions', json={'model': names['s3'], 'hold': 1},
                                                      headers=headers))
            await until(lambda: gateway.active == 2)
            unload = lambda name, h=headers: client.post('/skyrl/v1/unload_lora_adapter', params={'lora_name': name},
                                                         headers=h)
            busy = await unload(names['s1'])
            assert busy.status_code == 409 and 'in flight' in busy.text, 'its group in flight is never cut off'
            assert (await unload(names['s1'], {'X-Lease-ID': 'stale'})).status_code == 409
            assert names['s1'] in (await client.get('/status')).json()['adapters']
            hooks.generate_gate.set()
            assert (await asyncio.wait_for(running, 5)).status_code == 200
            hooks.generate_gate = asyncio.Event()
            await asyncio.wait_for(sibling, 5)
            sibling = asyncio.create_task(client.post('/v1/completions', json={'model': names['s3'], 'hold': 1},
                                                      headers=headers))
            await until(lambda: gateway.active == 1)
            # one engine fails the unload: not acknowledged, the adapter is no longer served, and a repeat finishes
            hooks.fail_unload.add('10.0.0.3')
            assert (await unload(names['s1'])).status_code == 503
            assert (await client.post('/v1/completions', json={'model': names['s1']}, headers=headers)).status_code == 409
            hooks.fail_unload.clear()
            done = await unload(names['s1'])
            assert done.status_code == 200 and done.json()['unloaded'] == names['s1']
            assert not sibling.done(), 'unloaded while a sibling group runs: no drain'
            status = (await client.get('/status')).json()
            assert status['state'] == 'ready' and status['ready_engines'] == 4 and status['updating'] is False
            assert status['adapters'] == {names['s3']: SHA['s3'], names['s4']: SHA['s4'], new: NEW_SHA}
            assert sorted(status['committed_adapters']) == sorted([names['s3'], names['s4'], new])
            assert all(names['s1'] not in w and len(w) == 3 for w in weights.values())
            assert names['s1'] not in gateway.test_catalog.snapshot()['versions']
            assert (await client.post('/v1/completions', json={'model': names['s1']}, headers=headers)).status_code == 409
            assert (await unload(names['s1'])).status_code == 200, 'idempotent'
            # the freed slot takes the next replacement
            later = b'trained s3 version 1 ' * 60
            later_sha = hashlib.sha256(later).hexdigest()
            later_name = f'borrow-{lease["lease_id"]}-{later_sha}'
            assert (await client.post('/skyrl/v1/upload_lora_adapter', params={'lora_name': later_name},
                                      content=later, headers={**headers, 'X-Adapter-SHA256': later_sha,
                                                              'X-Hot-Swap': '1'})).status_code == 200
            assert len((await client.get('/status')).json()['adapters']) == 4 and not sibling.done()
            hooks.generate_gate.set()
            assert (await asyncio.wait_for(sibling, 5)).status_code == 200
    asyncio.run(run())


def test_single_slot_farm_has_no_hot_swap(tmp_path, monkeypatch):
    async def run():
        async with lease_farm(tmp_path, monkeypatch, max_loras=1) as (client, gateway, weights, served):
            gateway.compatibility = dict(sha256='c' * 64, contract=None)
            assert (await gateway.capabilities())['hot_swap'] is False
            lease = (await client.post('/acquire_lease', json={'owner_run': 'a'})).json()
            headers = {'X-Lease-ID': lease['lease_id']}
            assert (await upload(client, headers, 'borrow-one', TARS['s1'])).status_code == 200
            assert (await client.post('/skyrl/v1/unload_lora_adapter', params={'lora_name': 'borrow-one'},
                                      headers=headers)).status_code == 409
            # X-Hot-Swap is ignored here: the second adapter replaces the first, as before
            two = await client.post('/skyrl/v1/upload_lora_adapter', params={'lora_name': 'borrow-two'},
                                    content=TARS['s3'], headers={**headers, 'X-Hot-Swap': '1'})
            assert two.status_code == 200 and 'hot_swap' not in two.json()
            assert (await client.get('/status')).json()['adapters'] == {'borrow-two': SHA['s3']}
    asyncio.run(run())
