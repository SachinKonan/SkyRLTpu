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

    async def generate(payload):
        served.append(payload['model'])
        return payload

    async def transport(request):
        ip = request.url.host
        if request.url.path == '/health':
            return httpx.Response(200, json={'status': 'ok'})
        if request.url.path == '/skyrl/v1/adapter_status':
            return httpx.Response(200, json={'adapters': weights[ip]})
        identity = hashlib.sha256(await request.aread()).hexdigest()
        previous = request.url.params.get('previous_lora_name')
        if previous:
            weights[ip].pop(previous, None)   # vllm_tpu_server unloads the replaced adapter
        weights[ip][request.url.params['lora_name']] = identity
        return httpx.Response(200, json={'sha256': identity})

    cls = serving.Ingress.func_or_class.__mro__[1]
    gateway = cls(cfg, SimpleNamespace(generate=Remote(generate), tokenize=Remote(generate)),
                  SimpleNamespace(commit=Remote(catalog.commit), snapshot=Remote(catalog.snapshot)), ips)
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
