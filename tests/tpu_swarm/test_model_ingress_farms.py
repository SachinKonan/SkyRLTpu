"""MOMO model-level ingress, ingress side (remote-only ingress with inference.max_loras > 1): the real remote-only
ingress against fake multi-adapter lease farms. Every committed adapter is published on each leased farm, a farm
serves only after all of them are attested there, a request is routed by its adapter name, groups are balanced over
the farms, a lost farm is re-leased and gets all adapters again, and a farm that advertises fewer LoRA slots is never
leased. A max_loras 1 ingress hands the borrower one archive, as before. (Farm side: test_multi_adapter_leases.py.)"""
import asyncio
import hashlib
import inspect
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import httpx

from tpu.swarm.ray_train import serving
from tpu.swarm.ray_train.config import Config
from tpu.swarm.ray_train.multi_borrowing import MultiRunBorrower
from tests.tpu_swarm.test_farm_leases import Remote
from tests.tpu_swarm.test_remote_only import MultiFarm, until

INGRESS_PROFILE = 'tpu/swarm/ray_train/profiles/remote-only-v432-qwen-ac2-pilot-20260922.json'
TARS = {name: (name + ' lora weights ').encode() * 50 for name in ('s1', 's3', 's4')}
SHA = {name: hashlib.sha256(body).hexdigest() for name, body in TARS.items()}


class MultiLoraFarm(MultiFarm):
    """Fake lease farms that keep several adapters per lease (the farm contract above)."""

    def __init__(self):
        super().__init__()
        self.max_loras = {}            # host -> advertised LoRA slots (default 3)
        self.uploads = []              # (host, farm adapter name)
        self.completions = []          # (host, farm adapter name)
        self.upload_gate = {}          # host -> Event the host's LAST (third) upload waits for
        self.generation_gate = None
        self.poll = False              # acknowledged, polled generation (what the real farms speak)
        self.jobs = {}
        self.contracts = []

    def status(self, lease):
        held = lease.setdefault('adapters', {})
        engines = self.engines.get(self.current_host, 4)
        return dict(self.identity(lease), state='ready' if held else 'awaiting_adapter', adapters=dict(held),
                    **({'generation_protocol': 1} if self.poll else {}),
                    adapter_name=lease.get('adapter_name'), adapter_sha256=lease.get('adapter_sha256'),
                    expected_engines=engines, ready_engines=engines if held else 0)

    async def __call__(self, request):
        host, path = request.url.host, request.url.path
        self.current_host = host
        if host in self.down:
            raise httpx.ConnectError('offline', request=request)
        if path == '/status' and 'X-Lease-ID' not in request.headers:
            return httpx.Response(200, json={'instance': self.incarnation, 'capabilities': {
                'compatibility_sha256': self.capabilities[host], 'max_loras': self.max_loras.get(host, 3)}})
        if path.endswith('/upload_lora_adapter'):
            lease = self.owners[host]
            assert request.headers['X-Lease-ID'] == lease['lease_id']
            body = await request.aread()
            sha, name = hashlib.sha256(body).hexdigest(), request.url.params['lora_name']
            assert sha == request.headers['X-Adapter-SHA256'] and name == f'borrow-{lease["lease_id"]}-{sha}'
            held = lease.setdefault('adapters', {})
            if name not in held and len(held) >= self.max_loras.get(host, 3):
                return httpx.Response(409, text='adapter capacity reached; specify previous_lora_name')
            if len(held) == 2 and host in self.upload_gate:
                await self.upload_gate[host].wait()
            held[name] = sha
            lease.update(adapter_name=name, adapter_sha256=sha)
            self.uploads.append((host, name))
            return httpx.Response(200, json={'sha256': sha, 'lora_name': name, 'loaded': ['0', '1', '2', '3']})
        if path == '/skyrl/v1/generation/submit':
            lease = self.owners[host]
            assert request.headers['X-Lease-ID'] == lease['lease_id']
            body = json.loads(request.content)
            payload, contract = body['payload'], body['contract']
            self.contracts.append(contract)
            # serving.check_generation_payload / check_generation_contract of a multi-adapter lease farm
            if payload['model'] not in lease['adapters'] or contract.get('model') != payload['model']:
                return httpx.Response(409, text='adapter has not been verified for this lease')
            if contract.get('adapter') not in lease['adapters']:
                return httpx.Response(409, text='contract mismatch: adapter')
            self.completions.append((host, payload['model']))
            self.jobs[body['request_id']] = payload
            return httpx.Response(202, json={'request_id': body['request_id'], 'state': 'queued'})
        if path.startswith('/skyrl/v1/generation/result/'):
            request_id = path.rsplit('/', 1)[1]
            if request_id not in self.jobs:
                return httpx.Response(404, json={})
            payload = self.jobs.pop(request_id)
            return httpx.Response(200, json={'request_id': request_id, 'state': 'done', 'result': {'choices': [
                {'index': i, 'text': payload['model'], 'token_ids': [3], 'finish_reason': 'stop'}
                for i in range(payload.get('n', 1))]}})
        if path == '/v1/completions':
            lease = self.owners[host]
            assert request.headers['X-Lease-ID'] == lease['lease_id']
            payload = json.loads(request.content)
            assert payload['model'] in lease['adapters'], 'the farm serves only adapters loaded under this lease'
            self.completions.append((host, payload['model']))
            if self.generation_gate:
                await self.generation_gate.wait()
            return httpx.Response(200, json={'choices': [{'index': i, 'text': payload['model'], 'token_ids': [3]}
                                                         for i in range(payload.get('n', 1))]})
        return await super().__call__(request)


@asynccontextmanager
async def model_ingress(tmp_path, monkeypatch, urls=('http://farm1', 'http://farm2'), **inference):
    raw = Config.load(INGRESS_PROFILE).to_dict()
    raw['root'] = str(tmp_path)
    raw['inference'].update(external_pool_urls={raw['model']: list(urls)}, max_loras=3,
                            external_pool_admission_lease=False, external_pool_target_leases=2,
                            external_pool_heartbeat_seconds=1, external_pool_rpc_timeout=1,
                            external_pool_health_grace_seconds=1, external_pool_lease_seconds=30,
                            external_pool_prepare_timeout=20, external_pool_max_concurrent_requests=4)
    raw['inference'].update(inference)
    cfg = Config.from_dict(raw)
    snapshot = dict(fatal_error=None, version=None, versions=[], expected=[], replicas=[], starts={}, exhausted=[])
    catalog = SimpleNamespace(snapshot=Remote(lambda: snapshot), commit=Remote(lambda *a: None))
    gateway = serving.Ingress.func_or_class.__mro__[1](cfg.to_dict(), [], catalog, [])
    farm = MultiLoraFarm()
    events = []
    client = httpx.AsyncClient(transport=httpx.MockTransport(farm))
    await gateway.http.aclose()
    gateway.http = client
    gateway.borrower = MultiRunBorrower(cfg, client, lambda event, **fields: events.append((event, fields)))
    gateway.scheduler.farms = gateway.borrower.eligible_pools
    scheduler = gateway.scheduler
    gateway.borrower.demand = lambda: len(scheduler.waiters) + scheduler.snapshot()['remote_active']
    gateway.borrower.completed = lambda: sum(v for k, v in scheduler.completed.items() if k != 'local')
    monkeypatch.setattr(serving.serve, 'get_replica_context', lambda: SimpleNamespace(servable_object=gateway))
    app = inspect.getclosurevars(serving.Ingress.func_or_class.__init__).nonlocals['frozen_app_or_func']
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://local') as http:
            yield http, gateway, farm, events, cfg
    finally:
        await gateway.borrower.close()
        await client.aclose()


async def commit_all(http):
    """What local_notrain --adapter-tars (or tpu.momo's ModelIngressSession) does: commit every adapter."""
    names = {}
    for key, body in TARS.items():
        names[key] = f'frozen-{SHA[key][:16]}'
        r = await http.post('/skyrl/v1/upload_lora_adapter', params={'lora_name': names[key]}, content=body,
                            headers={'X-Adapter-SHA256': SHA[key]})
        assert r.status_code == 200, r.text
    return names


async def begin(http, gateway, cfg, phase='phase1'):
    reserved = await http.post('/skyrl/v1/borrowing/reservation',
                               json=dict(run_id=cfg.run_id, instance=gateway.borrowing_instance, action='acquire'))
    assert reserved.status_code == 200 and reserved.json()['held'] == [], 'no farm is leased outside a phase'
    opened = await http.post('/skyrl/v1/borrowing/begin', json={'phase_id': phase, 'expected_n': 2})
    assert opened.status_code == 200 and opened.json()['phase'] == phase


def test_model_ingress_keeps_three_adapters_committed(tmp_path, monkeypatch):
    async def run():
        async with model_ingress(tmp_path, monkeypatch) as (http, gateway, farm, events, cfg):
            names = await commit_all(http)
            status = (await http.get('/status')).json()
            assert status['committed_adapters'] == sorted(names.values()) and status['capabilities']['max_loras'] == 3
            # A fourth does not fit (and never silently retires one of the three).
            extra = b'another adapter'
            r = await http.post('/skyrl/v1/upload_lora_adapter', params={'lora_name': 'frozen-' + 'f' * 16},
                                content=extra, headers={'X-Adapter-SHA256': hashlib.sha256(extra).hexdigest()})
            assert r.status_code == 409 and 'capacity' in r.text
            assert (await http.get('/status')).json()['committed_adapters'] == sorted(names.values())
    asyncio.run(run())


def test_farm_joins_only_after_all_adapters_load_then_routes_by_name_and_balances(tmp_path, monkeypatch):
    async def run():
        async with model_ingress(tmp_path, monkeypatch) as (http, gateway, farm, events, cfg):
            names = await commit_all(http)
            farm.upload_gate = {'farm1': asyncio.Event(), 'farm2': asyncio.Event()}
            await begin(http, gateway, cfg)
            payload = lambda key, i=0: dict(model=names[key], prompt=[1, 2, i], n=2, max_tokens=4)
            first = asyncio.create_task(http.post('/v1/completions', json=payload('s3')))
            # Two of three adapters are on the farm: it is leased but serves NOTHING yet.
            await until(lambda: len(farm.uploads) == 2)
            await asyncio.sleep(.2)
            assert gateway.borrower.eligible_pools() == [] and farm.completions == [] and not first.done()
            leases = (await http.get('/status')).json()['leases']
            assert len(leases) == 1 and not leases[0]['ready'] and len(leases[0]['adapters']) == 2
            for gate in farm.upload_gate.values():
                gate.set()
            done = await asyncio.wait_for(first, 10)
            assert done.status_code == 200
            host, served = farm.completions[0]
            assert served == f'borrow-lease-{host}-{SHA["s3"]}', 'the request names its adapter; the farm got that one'
            assert done.json()['choices'][0]['text'] == served
            assert sorted(n for h, n in farm.uploads if h == host) == sorted(f'borrow-lease-{host}-{sha}'
                                                                             for sha in SHA.values())

            # Mixed concurrent groups for all three adapters: both farms are used, each up to its group cap, and
            # every group lands on the adapter its request named.
            farm.generation_gate = asyncio.Event()
            keys = ['s1', 's3', 's4', 's1', 's3', 's4', 's1', 's3']
            tasks = [asyncio.create_task(http.post('/v1/completions', json=payload(k, i))) for i, k in enumerate(keys, 1)]
            await until(lambda: len(farm.completions) == 9)
            assert len(gateway.borrower.held()) == 2
            for owner in farm.owners.values():
                assert len(owner['adapters']) == 3, 'all three adapters on every leased farm'
            busy = gateway.scheduler.snapshot()['farms']
            assert sorted(busy.values()) == [4, 4], 'groups are balanced over the farms'
            farm.generation_gate.set()
            results = await asyncio.gather(*tasks)
            assert all(r.status_code == 200 for r in results)
            for key, result in zip(keys, results):
                assert result.json()['choices'][0]['text'].endswith(SHA[key]), 'never another adapter than the one named'
            by_host = {h: {m.rsplit('-', 1)[1] for hh, m in farm.completions if hh == h} for h in ('farm1', 'farm2')}
            assert all(len(shas) >= 2 for shas in by_host.values()), 'any farm serves any adapter'
            # An adapter that is not committed on the ingress is refused, not rerouted to another adapter.
            assert (await http.post('/v1/completions', json=dict(model='frozen-' + '0' * 16, prompt=[1], n=2))).status_code == 409
            assert (await http.post('/skyrl/v1/borrowing/end', json={'phase_id': 'phase1'})).status_code == 200
            await until(lambda: farm.owners == {})
    asyncio.run(run())


def test_lost_farm_is_released_and_gets_all_adapters_again(tmp_path, monkeypatch):
    async def run():
        async with model_ingress(tmp_path, monkeypatch, urls=('http://farm1',),
                                 external_pool_target_leases=1) as (http, gateway, farm, events, cfg):
            names = await commit_all(http)
            await begin(http, gateway, cfg)
            payload = lambda key, i=0: dict(model=names[key], prompt=[1, 2, i], n=2, max_tokens=4)
            assert (await http.post('/v1/completions', json=payload('s1'))).status_code == 200
            assert [h for h, _ in farm.uploads] == ['farm1'] * 3
            # The farm restarts: its lease and adapters are gone.
            farm.down.add('farm1')
            await until(lambda: gateway.borrower.eligible_pools() == [], 15)
            farm.owners.clear()
            pending = asyncio.create_task(http.post('/v1/completions', json=payload('s4', 1)))
            await asyncio.sleep(.3)
            assert not pending.done(), 'the group waits for a farm; it is not failed or sent elsewhere'
            farm.down.clear()
            done = await asyncio.wait_for(pending, 20)
            assert done.status_code == 200 and done.json()['choices'][0]['text'].endswith(SHA['s4'])
            assert [h for h, _ in farm.uploads] == ['farm1'] * 6, 're-lease uploads all three again'
            assert {n.rsplit('-', 1)[1] for _, n in farm.uploads[3:]} == set(SHA.values())
    asyncio.run(run())


def test_farm_with_fewer_lora_slots_is_never_leased(tmp_path, monkeypatch):
    async def run():
        async with model_ingress(tmp_path, monkeypatch) as (http, gateway, farm, events, cfg):
            names = await commit_all(http)
            farm.max_loras['farm1'] = 1                       # an old single-adapter farm
            await begin(http, gateway, cfg)
            payload = lambda key, i=0: dict(model=names[key], prompt=[1, 2, i], n=2, max_tokens=4)
            # Six groups against a per-farm cap of four: the ingress wants a second farm while they are outstanding.
            farm.generation_gate = asyncio.Event()
            tasks = [asyncio.create_task(http.post('/v1/completions', json=payload(k, i)))
                     for i, k in enumerate(['s1', 's3', 's4', 's1', 's3', 's4'])]
            await until(lambda: any(e == 'borrow_insufficient_lora_slots' for e, _ in events), 15)
            await until(lambda: len(farm.completions) == 4)
            assert len(gateway.borrower.held()) == 1, 'the one-slot farm is not leased even with groups waiting'
            farm.generation_gate.set()
            results = await asyncio.gather(*tasks)
            assert all(r.status_code == 200 for r in results)
            assert {h for h, _ in farm.completions} == {'farm2'} and {h for h, _ in farm.uploads} == {'farm2'}
            assert 'farm1' not in farm.acquires
            assert any(e == 'borrow_insufficient_lora_slots' and f['service'] == 'http://farm1' for e, f in events)
    asyncio.run(run())


def test_single_adapter_ingress_still_publishes_one_archive(tmp_path, monkeypatch):
    """max_loras 1 (every existing ingress): begin hands the borrower ONE archive path, never the adapter map."""
    async def run():
        async with model_ingress(tmp_path, monkeypatch, max_loras=1) as (http, gateway, farm, events, cfg):
            seen = []
            real = gateway.borrower.begin

            async def spy(phase, model, archive=None, **kw):
                seen.append((model, archive))
                return await real(phase, model, archive, **kw)
            gateway.borrower.begin = spy
            body = TARS['s1']
            name = f'frozen-{SHA["s1"][:16]}'
            assert (await http.post('/skyrl/v1/upload_lora_adapter', params={'lora_name': name}, content=body,
                                    headers={'X-Adapter-SHA256': SHA['s1']})).status_code == 200
            assert all(m._lora_slots_needed() == 1 for m in gateway.borrower.members.values())
            assert (await http.post('/skyrl/v1/borrowing/begin', json={'phase_id': 'p', 'expected_n': 2})).status_code == 200
            assert seen == [(name, gateway.archives / (name + '.tar'))]
            await http.post('/skyrl/v1/borrowing/end', json={'phase_id': 'p'})
    asyncio.run(run())


def test_polled_groups_name_their_adapter_in_the_group_contract(tmp_path, monkeypatch):
    """The production protocol (submit + poll): each group's contract names the farm adapter it must run on."""
    async def run():
        async with model_ingress(tmp_path, monkeypatch) as (http, gateway, farm, events, cfg):
            farm.poll = True
            names = await commit_all(http)
            await begin(http, gateway, cfg)
            keys = ['s1', 's3', 's4', 's3', 's1', 's4']
            results = await asyncio.gather(*(http.post('/v1/completions', json=dict(
                model=names[k], prompt=[1, 2, i], n=2, max_tokens=4)) for i, k in enumerate(keys)))
            assert [r.status_code for r in results] == [200] * 6
            for key, result in zip(keys, results):
                assert result.json()['choices'][0]['text'].endswith(SHA[key])
            assert len(farm.contracts) == 6
            for contract in farm.contracts:
                assert contract['adapter'] == contract['model'] and contract['model'].startswith('borrow-lease-farm')
            assert {c['model'].rsplit('-', 1)[1] for c in farm.contracts} == set(SHA.values())
    asyncio.run(run())
