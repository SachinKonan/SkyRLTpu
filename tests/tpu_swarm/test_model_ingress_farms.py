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
        self.replaced = []             # (host, previous farm name, new farm name)
        self.cancel_events, self.cancel_calls, self.no_cancel = {}, [], set()
        self.running = {}              # host -> {farm adapter name: /v1/completions in flight}
        self.hot_uploads = []          # (host, farm name, previous, requests in flight on the host at that moment)
        self.unloads = []              # (host, farm name, requests in flight on the host at that moment)
        self.released = set()
        self.release_short = -1        # groups with max_tokens <= this finish although the gate is closed
        self.no_hot_swap = set()       # hosts running a farm bundle without the make-before-break endpoints
        self.hot_gate = {}             # host -> Event a hot load on that host waits for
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
                'compatibility_sha256': self.capabilities[host], 'max_loras': self.max_loras.get(host, 3),
                'hot_swap': host not in self.no_hot_swap}})
        if path.endswith('/unload_lora_adapter'):          # serving.unload_adapter of a multi-adapter lease farm
            lease = self.owners[host]
            assert request.headers['X-Lease-ID'] == lease['lease_id']
            name, held = request.url.params['lora_name'], lease.setdefault('adapters', {})
            if self.running.get(host, {}).get(name):
                return httpx.Response(409, text='adapter has requests in flight; retry when they are done')
            self.unloads.append((host, name, sum(self.running.get(host, {}).values())))
            held.pop(name, None)
            if lease.get('adapter_name') == name:
                current = sorted(held)[-1]
                lease.update(adapter_name=current, adapter_sha256=held[current])
            return httpx.Response(200, json={'unloaded': name, 'adapters': sorted(held)})
        if path.endswith('/upload_lora_adapter'):
            lease = self.owners[host]
            assert request.headers['X-Lease-ID'] == lease['lease_id']
            body = await request.aread()
            sha, name = hashlib.sha256(body).hexdigest(), request.url.params['lora_name']
            assert sha == request.headers['X-Adapter-SHA256'] and name == f'borrow-{lease["lease_id"]}-{sha}'
            held = lease.setdefault('adapters', {})
            previous = request.url.params.get('previous_lora_name')
            hot = request.headers.get('X-Hot-Swap') == '1'     # serving.load_adapter_hot: no drain, no pause
            if hot:
                assert host not in self.no_hot_swap, 'X-Hot-Swap is sent only to farms that advertise hot_swap'
                self.hot_uploads.append((host, name, previous, sum(self.running.get(host, {}).values())))
                if host in self.hot_gate:
                    await self.hot_gate[host].wait()
                if previous and self.running.get(host, {}).get(previous):
                    return httpx.Response(409, text='previous adapter has requests in flight; retry when they are done')
            if previous:                # explicit replacement (serving.upload_adapter of a multi-adapter lease farm)
                if previous not in held and name not in held:
                    return httpx.Response(409, text='previous adapter is not committed')
                held.pop(previous, None)
                self.replaced.append((host, previous, name))
            if name not in held and len(held) >= self.max_loras.get(host, 3):
                return httpx.Response(409, text='adapter capacity reached; specify previous_lora_name')
            if len(held) == 2 and host in self.upload_gate:
                await self.upload_gate[host].wait()
            held[name] = sha
            lease.update(adapter_name=name, adapter_sha256=sha)
            self.uploads.append((host, name))
            return httpx.Response(200, json={'sha256': sha, 'lora_name': name, 'loaded': ['0', '1', '2', '3'],
                                             **({'hot_swap': True} if hot else {})})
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
            running = self.running.setdefault(host, {})
            running[payload['model']] = running.get(payload['model'], 0) + 1
            try:
                return await self._complete(host, payload)
            finally:
                running[payload['model']] -= 1
        return await super().__call__(request)

    async def _complete(self, host, payload):
        if True:
            # (released: archive sha256s whose groups finish although the gate is closed)
            while (self.generation_gate and not self.generation_gate.is_set()
                   and payload['model'].rsplit('-', 1)[-1] not in self.released
                   and payload.get('max_tokens', 0) > self.release_short):
                await asyncio.sleep(.02)
            return httpx.Response(200, json={'choices': [{'index': i, 'text': payload['model'], 'token_ids': [3]}
                                                         for i in range(payload.get('n', 1))]})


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
    gateway.borrower.pending_for = gateway.requests_naming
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


# ---------------------------------------------------------------- per-adapter hot swap (tpu.momo MOMO-train publish)

NEW = b'trained s1 version 1 ' * 60
NEW_SHA = hashlib.sha256(NEW).hexdigest()
NEW_NAME = f'frozen-{NEW_SHA[:16]}'


async def replace(http, previous, body=NEW, name=NEW_NAME):
    return await http.post('/skyrl/v1/upload_lora_adapter', params={'lora_name': name, 'previous_lora_name': previous},
                           content=body, headers={'X-Adapter-SHA256': hashlib.sha256(body).hexdigest()})


def test_hot_swap_replaces_one_adapter_and_leaves_the_phase_and_the_other_adapters_alone(tmp_path, monkeypatch):
    async def run():
        async with model_ingress(tmp_path, monkeypatch) as (http, gateway, farm, events, cfg):
            names = await commit_all(http)
            assert (await http.get('/status')).json()['adapter_hot_swap'] is True
            await begin(http, gateway, cfg)
            payload = lambda model, i=0: dict(model=model, prompt=[1, 2, i], n=2, max_tokens=4)
            # In flight when the new version arrives, four groups on each farm (three adapters on both): seven of
            # the other adapters and one of s1.
            farm.generation_gate = asyncio.Event()
            others = [asyncio.create_task(http.post('/v1/completions', json=payload(names[k], 10 + i)))
                      for i, k in enumerate(['s3', 's4', 's3', 's4', 's3', 's4', 's3'])]
            old = asyncio.create_task(http.post('/v1/completions', json=payload(names['s1'], 20)))
            await until(lambda: len(farm.completions) == 8)
            assert len(gateway.borrower.held()) == 2
            acquires, lease_ids = dict(farm.acquires), {h: o['lease_id'] for h, o in farm.owners.items()}
            uploads = len(farm.uploads)
            assert uploads == 6

            swapped = await replace(http, names['s1'])
            assert swapped.status_code == 200, swapped.text
            assert swapped.json() == dict(lora_name=NEW_NAME, loaded=[], sha256=NEW_SHA, hot_swap=True,
                                          previous_lora_name=names['s1'], make_before_break=False)
            status = (await http.get('/status')).json()
            assert status['borrowing']['phase'] == 'phase1' and not status['updating'], 'the phase stays open'
            assert status['committed_adapters'] == sorted([NEW_NAME, names['s3'], names['s4']])
            # Only the retired adapter's request was cancelled; a new one naming it is refused.
            cancelled = await asyncio.wait_for(old, 5)
            assert cancelled.status_code == 409 and 'replaced by' in cancelled.text
            assert (await http.post('/v1/completions', json=payload(names['s1'], 21))).status_code == 409
            assert not any(t.done() for t in others), "the other adapter's groups keep running"
            # The farms swap only after their groups in flight finish: until then nothing new is sent to them, the
            # new version's request waits, and nothing was uploaded.
            fresh = [asyncio.create_task(http.post('/v1/completions', json=payload(NEW_NAME, 30 + i))) for i in range(3)]
            peers = [asyncio.create_task(http.post('/v1/completions', json=payload(names['s4'], 40 + i))) for i in range(3)]
            await asyncio.sleep(.3)
            assert gateway.borrower.eligible_pools() == [] and farm.replaced == [] and len(farm.uploads) == uploads
            assert not any(t.done() for t in fresh + peers)
            assert set(gateway.borrower.phase_archive) == {NEW_NAME, names['s3'], names['s4']}

            farm.generation_gate.set()
            done = await asyncio.wait_for(asyncio.gather(*others), 10)
            assert [r.status_code for r in done] == [200] * 7
            assert all(r.json()['choices'][0]['text'].endswith(SHA[k])
                       for r, k in zip(done, ['s3', 's4', 's3', 's4', 's3', 's4', 's3']))
            got = await asyncio.wait_for(asyncio.gather(*fresh), 15)
            got_peers = await asyncio.wait_for(asyncio.gather(*peers), 15)
            assert all(r.status_code == 200 and r.json()['choices'][0]['text'].endswith(NEW_SHA) for r in got)
            assert all(r.status_code == 200 and r.json()['choices'][0]['text'].endswith(SHA['s4']) for r in got_peers)
            # Each farm: ONE upload, the new tar over the old s1, under the SAME lease; nothing else uploaded again.
            assert sorted(farm.replaced) == sorted((h, f'borrow-lease-{h}-{SHA["s1"]}', f'borrow-lease-{h}-{NEW_SHA}')
                                                   for h in ('farm1', 'farm2'))
            assert len(farm.uploads) == uploads + 2 and farm.acquires == acquires
            assert {h for h, m in farm.completions[8:] if m.endswith(NEW_SHA)} <= {'farm1', 'farm2'}
            assert not any(m.endswith(SHA['s1']) for _, m in farm.completions[8:]), 'the old version is never served again'
            assert [f for e, f in events if e == 'borrow_adapter_replaced'][0]['swapping'] == 2
            assert not any(e in ('borrow_remote_group_requeued', 'remote_group_requeued') for e, _ in events)
            # The same upload again (its answer was lost): accepted, nothing swapped twice.
            again = await replace(http, names['s1'])
            assert again.status_code == 200 and again.json()['hot_swap'] is True
            assert len(farm.uploads) == uploads + 2 and (await http.get('/status')).json()['borrowing']['phase'] == 'phase1'
            del lease_ids
            # A previous the ingress does not have is refused; nothing changes.
            other = b'some other tar ' * 40
            bad = await replace(http, 'frozen-' + '0' * 16, body=other,
                                name='frozen-' + hashlib.sha256(other).hexdigest()[:16])
            assert bad.status_code == 409
            assert (await http.get('/status')).json()['committed_adapters'] == sorted([NEW_NAME, names['s3'], names['s4']])
    asyncio.run(run())


def test_farm_leased_after_a_hot_swap_gets_the_new_set_and_a_phase_begun_later_too(tmp_path, monkeypatch):
    async def run():
        async with model_ingress(tmp_path, monkeypatch) as (http, gateway, farm, events, cfg):
            names = await commit_all(http)
            await begin(http, gateway, cfg)
            payload = lambda model, i=0: dict(model=model, prompt=[1, 2, i], n=2, max_tokens=4)
            farm.generation_gate = asyncio.Event()
            one = asyncio.create_task(http.post('/v1/completions', json=payload(names['s3'])))
            await until(lambda: len(farm.completions) == 1)
            assert len(gateway.borrower.held()) == 1, 'one group: one farm'
            first = gateway.borrower.held()[0].url.rsplit('/', 1)[1]
            assert (await replace(http, names['s1'])).status_code == 200
            # Demand for a second farm while the first waits for its group: it is leased with the NEW set from the
            # start (no replacement there) and serves at once.
            tasks = [asyncio.create_task(http.post('/v1/completions', json=payload(m, i)))
                     for i, m in enumerate([NEW_NAME, names['s3'], names['s4'], NEW_NAME, names['s3'], names['s4']], 1)]
            await until(lambda: len(farm.completions) >= 5, 15)
            second = next(h for h in farm.owners if h != first)
            assert {h for h, _ in farm.completions[1:]} == {second} and farm.replaced == []
            assert {n.rsplit('-', 1)[1] for h, n in farm.uploads if h == second} == {NEW_SHA, SHA['s3'], SHA['s4']}
            farm.generation_gate.set()
            results = await asyncio.wait_for(asyncio.gather(one, *tasks), 15)
            assert all(r.status_code == 200 for r in results)
            assert results[1].json()['choices'][0]['text'].endswith(NEW_SHA)
            assert all(h == first for h, _, _ in farm.replaced)
            # Phase ends (farms released), a replace outside a phase, then a new phase: its farms get the current set.
            assert (await http.post('/skyrl/v1/borrowing/end', json={'phase_id': 'phase1'})).status_code == 200
            await until(lambda: farm.owners == {})
            newer = b'trained s3 version 1 ' * 60
            newer_sha = hashlib.sha256(newer).hexdigest()
            r = await replace(http, names['s3'], body=newer, name=f'frozen-{newer_sha[:16]}')
            assert r.status_code == 200 and r.json()['hot_swap'] is True
            before = len(farm.uploads)
            opened = await http.post('/skyrl/v1/borrowing/begin', json={'phase_id': 'phase2', 'expected_n': 2})
            assert opened.status_code == 200
            got = await http.post('/v1/completions', json=payload(f'frozen-{newer_sha[:16]}', 50))
            assert got.status_code == 200 and got.json()['choices'][0]['text'].endswith(newer_sha)
            host = farm.completions[-1][0]
            assert {n.rsplit('-', 1)[1] for h, n in farm.uploads[before:] if h == host} == {NEW_SHA, newer_sha, SHA['s4']}
    asyncio.run(run())


def test_hot_swap_during_a_farms_first_publication_ends_with_the_new_set_under_the_same_lease(tmp_path, monkeypatch):
    async def run():
        async with model_ingress(tmp_path, monkeypatch, urls=('http://farm1',),
                                 external_pool_target_leases=1) as (http, gateway, farm, events, cfg):
            names = await commit_all(http)
            farm.upload_gate = {'farm1': asyncio.Event()}
            await begin(http, gateway, cfg)
            payload = lambda model, i=0: dict(model=model, prompt=[1, 2, i], n=2, max_tokens=4)
            waiting = asyncio.create_task(http.post('/v1/completions', json=payload(names['s3'])))
            await until(lambda: len(farm.uploads) == 2)        # the farm's third upload is in progress
            assert (await replace(http, names['s1'])).status_code == 200
            fresh = asyncio.create_task(http.post('/v1/completions', json=payload(NEW_NAME, 1)))
            await asyncio.sleep(.2)
            assert gateway.borrower.eligible_pools() == [] and not waiting.done()
            farm.upload_gate.pop('farm1').set()
            a, b = await asyncio.wait_for(asyncio.gather(waiting, fresh), 15)
            assert a.status_code == 200 and a.json()['choices'][0]['text'].endswith(SHA['s3'])
            assert b.status_code == 200 and b.json()['choices'][0]['text'].endswith(NEW_SHA)
            assert farm.acquires == {'farm1': 1}, 'the lease was kept'
            assert not any(e == 'borrow_unavailable' for e, _ in events)
    asyncio.run(run())


def test_single_adapter_ingress_does_not_hot_swap(tmp_path, monkeypatch):
    """max_loras 1 (every per-adapter ingress): no adapter_hot_swap in /status; an upload replaces the committed
    adapter the old way (the phase ends)."""
    async def run():
        async with model_ingress(tmp_path, monkeypatch, max_loras=1) as (http, gateway, farm, events, cfg):
            name = f'frozen-{SHA["s1"][:16]}'
            assert (await http.post('/skyrl/v1/upload_lora_adapter', params={'lora_name': name}, content=TARS['s1'],
                                    headers={'X-Adapter-SHA256': SHA['s1']})).status_code == 200
            assert 'adapter_hot_swap' not in (await http.get('/status')).json()
            assert (await http.post('/skyrl/v1/borrowing/begin', json={'phase_id': 'p', 'expected_n': 2})).status_code == 200
            r = await replace(http, name)
            assert r.status_code == 200 and 'hot_swap' not in r.json()
            status = (await http.get('/status')).json()
            assert status['borrowing']['phase'] is None and status['committed_adapters'] == [NEW_NAME]
    asyncio.run(run())


# ---------------------------------------------------------------- make-before-break (a spare LoRA slot)

def spare_ingress(tmp_path, monkeypatch, **kw):
    """A model ingress started with --adapter-spare-slots 1 (max_loras 4 for 3 adapters) on farms with 4 slots."""
    return model_ingress(tmp_path, monkeypatch, max_loras=4, **kw)


def farm_names(farm, host):
    """{archive sha256 -> farm adapter name} of what ``host`` holds under its lease."""
    return {sha: name for name, sha in farm.owners[host]['adapters'].items()}


def test_make_before_break_loads_the_new_version_with_no_drain_and_no_pause(tmp_path, monkeypatch):
    async def run():
        async with spare_ingress(tmp_path, monkeypatch) as (http, gateway, farm, events, cfg):
            farm.max_loras.update(farm1=4, farm2=4)
            names = await commit_all(http)
            status = (await http.get('/status')).json()
            assert status['adapter_hot_swap'] is True and status['adapter_spare_slots'] == 1
            await begin(http, gateway, cfg)
            payload = lambda model, i=0: dict(model=model, prompt=[1, 2, i], n=2, max_tokens=4)
            farm.generation_gate = asyncio.Event()
            try:
                # in flight when the new version arrives: three groups per farm, two of them (one per farm at most)
                # on s1, the adapter that is replaced
                keys = ['s3', 's4', 's1', 's3', 's4', 's1']
                held = [asyncio.create_task(http.post('/v1/completions', json=payload(names[k], 10 + i)))
                        for i, k in enumerate(keys)]
                await until(lambda: len(farm.completions) == 6)
                assert len(gateway.borrower.held()) == 2 and len(farm.uploads) == 6
                acquires = dict(farm.acquires)
                old_s1 = {h: farm_names(farm, h)[SHA['s1']] for h in ('farm1', 'farm2')}
                busy_s1 = {h for h, model in farm.completions if model == old_s1.get(h)}

                swapped = await asyncio.wait_for(replace(http, names['s1']), 10)
                receipt = swapped.json()
                assert swapped.status_code == 200 and receipt['make_before_break'] is True
                # the replace answered once a farm served the new version: with NO request drained, cancelled or
                # paused (every group in flight still runs, the OLD s1 ones too)
                assert receipt['first_farm_serves'] is True and receipt['first_farm_seconds'] < 5
                assert not any(t.done() for t in held), 'no request was cancelled, the old version\'s included'
                assert len(gateway.borrower.eligible_pools()) == 2, 'no farm left the scheduler'
                assert farm.cancel_calls == [] and farm.replaced == []
                # the new version was loaded next to the old one on a farm WITH groups in flight (hot upload)
                await until(lambda: len(farm.uploads) == 8)
                assert all(prev is None and busy >= 1 for _, _, prev, busy in farm.hot_uploads), 'loaded under load'
                assert {h for h, _, _, _ in farm.hot_uploads} == {'farm1', 'farm2'}
                # a farm keeps the OLD version loaded while a group of it runs there (four adapters: the spare slot)
                for host in busy_s1:
                    assert set(farm.owners[host]['adapters'].values()) == {SHA['s1'], SHA['s3'], SHA['s4'], NEW_SHA}
                assert busy_s1 and not any(h in busy_s1 for h, _, _ in farm.unloads)
                st = (await http.get('/status')).json()
                assert st['borrowing']['phase'] == 'phase1' and not st['updating']
                assert st['committed_adapters'] == sorted([NEW_NAME, names['s3'], names['s4']])
                # /status: per farm the current names, and the old name still draining there with its groups
                assert st['adapter_draining'] == {names['s1']: 2}
                for lease in st['leases']:
                    host = lease['url'].rsplit('/', 1)[1]
                    assert lease['adapters'] == sorted([NEW_NAME, names['s3'], names['s4']])
                    assert lease['loading_adapters'] == [] and lease['make_before_break'] is True
                    assert lease['draining_adapters'] == ({names['s1']: 1} if host in busy_s1 else {})
                # new groups are admitted at once while the old ones still run: a sibling's and the new version's
                peer = asyncio.create_task(http.post('/v1/completions', json=payload(names['s4'], 30)))
                fresh = asyncio.create_task(http.post('/v1/completions', json=payload(NEW_NAME, 31)))
                await until(lambda: len(farm.completions) == 8, 10)
                assert farm.completions[6:] and {m.rsplit('-', 1)[1] for _, m in farm.completions[6:]} == \
                    {SHA['s4'], NEW_SHA}
                # a NEW request naming the old version is refused (its client moved on); the ones in flight go on
                assert (await http.post('/v1/completions', json=payload(names['s1'], 32))).status_code == 409
                assert not any(t.done() for t in held)
                # the old version's groups finish (the siblings' still run): every farm unloads it, under load,
                # and the spare slot is free again
                farm.released.add(SHA['s1'])
                old = await asyncio.wait_for(asyncio.gather(held[2], held[5]), 10)
                assert all(r.status_code == 200 and r.json()['choices'][0]['text'].endswith(SHA['s1']) for r in old), \
                    'old-version groups finished on the OLD version'
                await until(lambda: {(h, n) for h, n, _ in farm.unloads} == set(old_s1.items()), 10)
                assert all(busy >= 1 for _, _, busy in farm.unloads), 'unloaded while the siblings run'
                for owner in farm.owners.values():
                    assert set(owner['adapters'].values()) == {SHA['s3'], SHA['s4'], NEW_SHA}
                await until(lambda: all(m.syncing is None for m in gateway.borrower.members.values()))
                st = (await http.get('/status')).json()
                assert st['adapter_draining'] == {} and all(l['draining_adapters'] == {} for l in st['leases'])
                assert len(gateway.borrower.eligible_pools()) == 2 and not any(t.done() for t in held[:2] + held[3:5])
                # after the unload the old name is refused exactly as before (409)
                assert (await http.post('/v1/completions', json=payload(names['s1'], 33))).status_code == 409
            finally:
                farm.generation_gate.set()
            done = await asyncio.wait_for(asyncio.gather(*held, peer, fresh), 15)
            assert [r.status_code for r in done] == [200] * 8
            for key, r in zip(keys, done[:6]):
                assert r.json()['choices'][0]['text'].endswith(SHA[key])
            assert done[7].json()['choices'][0]['text'].endswith(NEW_SHA)
            assert farm.acquires == acquires and len(farm.uploads) == 8, 'same leases, one upload per farm'
            first = [f for e, f in events if e == 'borrow_adapter_replaced'][0]
            assert first['make_before_break'] is True and first['swapping'] == 2
            assert farm.replaced == [] and farm.cancel_calls == []
            assert not any(e in ('borrow_adapter_swap_draining', 'borrow_unavailable', 'borrow_heartbeat_failed')
                           for e, _ in events)
    asyncio.run(run())


def test_second_replace_waits_for_the_spare_slot_without_draining(tmp_path, monkeypatch):
    """The spare slot holds the old s1 and a group of it still runs when s3 is replaced too (a group of the old s3
    runs as well): the new s3 waits for a slot. Nothing is drained, cancelled or paused meanwhile; when a replaced
    version's last group is done it is unloaded, and the new s3 loads into the freed slot."""
    async def run():
        async with spare_ingress(tmp_path, monkeypatch, urls=('http://farm1',),
                                 external_pool_target_leases=1) as (http, gateway, farm, events, cfg):
            farm.max_loras.update(farm1=4)
            names = await commit_all(http)
            await begin(http, gateway, cfg)
            payload = lambda model, i=0: dict(model=model, prompt=[1, 2, i], n=2, max_tokens=4)
            farm.generation_gate = asyncio.Event()
            newer = b'trained s3 version 1 ' * 60
            newer_sha = hashlib.sha256(newer).hexdigest()
            newer_name = f'frozen-{newer_sha[:16]}'
            try:
                held = [asyncio.create_task(http.post('/v1/completions', json=payload(names[k], 10 + i)))
                        for i, k in enumerate(['s1', 's3'])]
                await until(lambda: len(farm.completions) == 2)
                first = await replace(http, names['s1'])
                assert first.status_code == 200 and first.json()['first_farm_serves'] is True
                assert len(farm.hot_uploads) == 1                         # the new s1, into the spare slot
                # the second replace is committed at once and QUEUES: its answer waits for a farm to serve it
                second = asyncio.create_task(replace(http, names['s3'], body=newer, name=newer_name))
                await until(lambda: any(e == 'borrow_adapter_swap_waiting_slot' for e, _ in events), 10)
                waiting = [f for e, f in events if e == 'borrow_adapter_swap_waiting_slot'][0]
                assert waiting['busy'] == {names['s1']: 1, names['s3']: 1}, 'both replaced versions still run a group'
                st = (await http.get('/status')).json()
                assert st['committed_adapters'] == sorted([NEW_NAME, newer_name, names['s4']])
                assert st['leases'][0]['loading_adapters'] == [newer_name]
                assert st['leases'][0]['draining_adapters'] == {names['s1']: 1, names['s3']: 1}
                assert st['leases'][0]['adapters'] == sorted([NEW_NAME, names['s4']])
                assert farm.replaced == [] and farm.cancel_calls == [] and farm.unloads == []
                assert not any(t.done() for t in held) and not second.done()
                assert len(gateway.borrower.eligible_pools()) == 1, 'the farm keeps serving'
                # groups of the other adapters are admitted meanwhile; the new s3's wait for the slot, not failed
                peer = asyncio.create_task(http.post('/v1/completions', json=payload(names['s4'], 30)))
                again = asyncio.create_task(http.post('/v1/completions', json=payload(NEW_NAME, 31)))
                fresh = asyncio.create_task(http.post('/v1/completions', json=payload(newer_name, 32)))
                await until(lambda: len(farm.completions) == 4, 10)
                await asyncio.sleep(.5)
                assert not fresh.done() and len(farm.completions) == 4 and len(farm.hot_uploads) == 1
                # the old s1's group ends (the old s3's and the siblings' still run): old s1 is unloaded, the new
                # s3 loads into the freed slot and is served; the old s3 goes when its own group is done
                farm.released.add(SHA['s1'])
                assert (await asyncio.wait_for(held[0], 10)).json()['choices'][0]['text'].endswith(SHA['s1'])
                await until(lambda: len(farm.hot_uploads) == 2, 10)
                assert [n.rsplit('-', 1)[1] for _, n, _ in farm.unloads] == [SHA['s1']], 'unload first, then load'
                assert farm.hot_uploads[1][1].endswith(newer_sha) and farm.hot_uploads[1][3] >= 2, 'under load'
                assert (await asyncio.wait_for(second, 10)).json()['first_farm_serves'] is True
                farm.released.add(newer_sha)
                assert (await asyncio.wait_for(fresh, 10)).json()['choices'][0]['text'].endswith(newer_sha)
                assert not held[1].done() and not peer.done()
                farm.released.add(SHA['s3'])
                assert (await asyncio.wait_for(held[1], 10)).json()['choices'][0]['text'].endswith(SHA['s3'])
                await until(lambda: len(farm.unloads) == 2, 10)
                assert set(farm.owners['farm1']['adapters'].values()) == {NEW_SHA, newer_sha, SHA['s4']}
            finally:
                farm.generation_gate.set()
            done = await asyncio.wait_for(asyncio.gather(*held, peer, again, fresh, second), 30)
            assert [x.status_code for x in done] == [200] * 6
            assert {n.rsplit('-', 1)[1] for _, n, _ in farm.unloads} == {SHA['s1'], SHA['s3']}
            assert len(farm.hot_uploads) == 2 and farm.replaced == [] and farm.cancel_calls == []
            assert farm.acquires == {'farm1': 1}
            assert not any(e in ('borrow_adapter_swap_draining', 'borrow_unavailable') for e, _ in events)
    asyncio.run(run())


def test_farm_leased_after_a_make_before_break_replace_gets_the_current_set(tmp_path, monkeypatch):
    async def run():
        async with spare_ingress(tmp_path, monkeypatch) as (http, gateway, farm, events, cfg):
            farm.max_loras.update(farm1=4, farm2=4)
            names = await commit_all(http)
            await begin(http, gateway, cfg)
            payload = lambda model, i=0: dict(model=model, prompt=[1, 2, i], n=2, max_tokens=4)
            farm.generation_gate = asyncio.Event()
            try:
                one = asyncio.create_task(http.post('/v1/completions', json=payload(names['s3'])))
                await until(lambda: len(farm.completions) == 1)
                first = gateway.borrower.held()[0].url.rsplit('/', 1)[1]
                assert (await replace(http, names['s1'])).status_code == 200
                tasks = [asyncio.create_task(http.post('/v1/completions', json=payload(m, i)))
                         for i, m in enumerate([NEW_NAME, names['s3'], names['s4'], NEW_NAME, names['s3']], 1)]
                await until(lambda: len(gateway.borrower.eligible_pools()) == 2, 15)
                second = next(h for h in farm.owners if h != first)
                assert {n.rsplit('-', 1)[1] for h, n in farm.uploads if h == second} == {NEW_SHA, SHA['s3'], SHA['s4']}
                assert set(farm.owners[second]['adapters'].values()) == {NEW_SHA, SHA['s3'], SHA['s4']}
                assert not any(h == second for h, _, _, _ in farm.hot_uploads), 'a fresh lease publishes the set'
            finally:
                farm.generation_gate.set()
            results = await asyncio.wait_for(asyncio.gather(one, *tasks), 15)
            assert all(r.status_code == 200 for r in results) and farm.replaced == []
            # a phase begun later publishes the current set too
            assert (await http.post('/skyrl/v1/borrowing/end', json={'phase_id': 'phase1'})).json()['ended']
            await until(lambda: not gateway.borrower.held(), 10)
            uploads = len(farm.uploads)
            opened = await http.post('/skyrl/v1/borrowing/begin', json={'phase_id': 'phase2', 'expected_n': 2})
            assert opened.status_code == 200
            again = await asyncio.wait_for(http.post('/v1/completions', json=payload(NEW_NAME, 50)), 15)
            assert again.status_code == 200 and again.json()['choices'][0]['text'].endswith(NEW_SHA)
            assert {n.rsplit('-', 1)[1] for _, n in farm.uploads[uploads:]} == {NEW_SHA, SHA['s3'], SHA['s4']}
    asyncio.run(run())


def test_group_of_the_new_version_goes_to_a_farm_that_already_loaded_it(tmp_path, monkeypatch):
    """farm2 is still loading the new version: it keeps serving its sibling groups, and every group naming the new
    version is served by farm1 (which has it), whatever farm the scheduler picked."""
    async def run():
        async with spare_ingress(tmp_path, monkeypatch) as (http, gateway, farm, events, cfg):
            farm.max_loras.update(farm1=4, farm2=4)
            names = await commit_all(http)
            await begin(http, gateway, cfg)
            payload = lambda model, i=0: dict(model=model, prompt=[1, 2, i], n=2, max_tokens=4)
            farm.generation_gate = asyncio.Event()
            farm.hot_gate['farm2'] = asyncio.Event()
            try:
                held = [asyncio.create_task(http.post('/v1/completions', json=payload(names[k], 10 + i)))
                        for i, k in enumerate(['s3', 's4', 's3', 's4', 's3', 's4'])]
                await until(lambda: len(farm.completions) == 6)
                swapped = await asyncio.wait_for(replace(http, names['s1']), 10)
                assert swapped.json()['first_farm_serves'] is True
                await until(lambda: SHA['s1'] not in farm.owners['farm1']['adapters'].values())   # (idle: unloaded)
                loading = [l for l in (await http.get('/status')).json()['leases'] if l['loading_adapters']]
                assert [l['url'] for l in loading] == ['http://farm2'] and loading[0]['ready'], 'farm2 still serves'
                assert len(gateway.borrower.eligible_pools()) == 2
                farm.released.add(NEW_SHA)
                fresh = await asyncio.wait_for(asyncio.gather(
                    *(http.post('/v1/completions', json=payload(NEW_NAME, 20 + i)) for i in range(2))), 15)
                assert all(r.status_code == 200 and r.json()['choices'][0]['text'].endswith(NEW_SHA) for r in fresh)
                assert {h for h, m in farm.completions if m.endswith(NEW_SHA)} == {'farm1'}
                assert not any(t.done() for t in held), 'the siblings on both farms were not touched'
                farm.hot_gate['farm2'].set()
                await until(lambda: NEW_SHA in farm.owners['farm2']['adapters'].values()
                            and SHA['s1'] not in farm.owners['farm2']['adapters'].values(), 10)
            finally:
                farm.hot_gate['farm2'].set()
                farm.generation_gate.set()
            assert all(r.status_code == 200 for r in await asyncio.wait_for(asyncio.gather(*held), 15))
            assert not any(e in ('borrow_unavailable', 'remote_group_requeued') for e, _ in events)
    asyncio.run(run())


def test_replaced_versions_request_whose_caller_is_gone_is_cancelled_and_frees_the_spare(tmp_path, monkeypatch):
    """tpu.momo kills an adapter's generations before it publishes: their HTTP callers are gone. Those requests are
    cancelled at the replace (nobody takes their result), so the old version is unloaded at once; a request of the
    old version whose caller still waits is NOT touched."""
    async def run():
        async with spare_ingress(tmp_path, monkeypatch, urls=('http://farm1',),
                                 external_pool_target_leases=1) as (http, gateway, farm, events, cfg):
            farm.max_loras.update(farm1=4)
            names = await commit_all(http)
            await begin(http, gateway, cfg)
            payload = lambda model, i=0: dict(model=model, prompt=[1, 2, i], n=2, max_tokens=4)
            farm.generation_gate = asyncio.Event()
            try:
                gone = asyncio.create_task(http.post('/v1/completions', json=payload(names['s1'], 1)))
                peer = asyncio.create_task(http.post('/v1/completions', json=payload(names['s3'], 2)))
                await until(lambda: len(farm.completions) == 2)
                gone.cancel()
                await asyncio.gather(gone, return_exceptions=True)
                await until(lambda: len(gateway.abandoned) == 1)
                assert gateway.requests_naming(names['s1']) == 1, 'the abandoned request still runs (drain accounting)'
                swapped = await asyncio.wait_for(replace(http, names['s1']), 10)
                assert swapped.status_code == 200 and swapped.json()['first_farm_serves'] is True
                await until(lambda: len(farm.unloads) == 1, 10)
                assert farm.unloads[0][1].endswith(SHA['s1']) and not peer.done()
                assert set(farm.owners['farm1']['adapters'].values()) == {NEW_SHA, SHA['s3'], SHA['s4']}
            finally:
                farm.generation_gate.set()
            assert (await asyncio.wait_for(peer, 10)).status_code == 200
    asyncio.run(run())


def test_farm_without_hot_swap_capability_swaps_in_place_as_before(tmp_path, monkeypatch):
    """A farm on an older bundle (no capabilities.hot_swap) never gets X-Hot-Swap or an unload: it drains and
    replaces in place, as without a spare slot."""
    async def run():
        async with spare_ingress(tmp_path, monkeypatch, urls=('http://farm1',),
                                 external_pool_target_leases=1) as (http, gateway, farm, events, cfg):
            farm.max_loras.update(farm1=4)
            farm.no_hot_swap.add('farm1')
            names = await commit_all(http)
            await begin(http, gateway, cfg)
            payload = lambda model, i=0: dict(model=model, prompt=[1, 2, i], n=2, max_tokens=4)
            farm.generation_gate = asyncio.Event()
            one = asyncio.create_task(http.post('/v1/completions', json=payload(names['s3'], 1)))
            await until(lambda: len(farm.completions) == 1)
            swapping = asyncio.create_task(replace(http, names['s1']))
            await until(lambda: any(e == 'borrow_adapter_swap_draining' for e, _ in events), 10)
            farm.generation_gate.set()
            assert (await asyncio.wait_for(one, 10)).status_code == 200
            assert (await asyncio.wait_for(swapping, 15)).status_code == 200   # (served, or the idle farm was released)
            done = await asyncio.wait_for(http.post('/v1/completions', json=payload(NEW_NAME, 2)), 15)
            assert done.status_code == 200 and done.json()['choices'][0]['text'].endswith(NEW_SHA)
            assert farm.hot_uploads == [] and farm.unloads == [] and farm.acquires['farm1'] >= 1
    asyncio.run(run())


# ---------------------------------------------------------------- a farm member never left stuck (2026-12-06)

def held_on_demand(gateway):
    """Drive the borrower's demand by hand: groups outstanding, and groups completed (once the phase generated one,
    a farm with nothing outstanding is surplus)."""
    demand = dict(outstanding=1, completed=0)
    gateway.borrower.demand = lambda: demand['outstanding']
    gateway.borrower.completed = lambda: demand['completed']
    return demand


def test_publication_cancelled_before_it_ran_does_not_leave_the_farm_stuck_preparing(tmp_path, monkeypatch):
    """The reconcile pass that hands an idle farm back can run in the same event-loop step that created the farm's
    publication task (an in-place hot swap: replace_phase_archive). end() then cancels a task that never started, so
    _prepare's finally never cleared ``preparing``: the farm was unleased on the farm side but skipped by every later
    acquire pass, with groups queued."""
    async def run():
        async with model_ingress(tmp_path, monkeypatch, urls=('http://farm1',),
                                 external_pool_target_leases=1) as (http, gateway, farm, events, cfg):
            names = await commit_all(http)
            demand = held_on_demand(gateway)
            await begin(http, gateway, cfg)
            borrower, member = gateway.borrower, gateway.borrower.members['http://farm1']
            await until(lambda: borrower.eligible_pools() != [], 10)
            # Demand drops to zero while an in-place swap starts; reconcile runs before the swap's first step.
            demand.update(outstanding=0, completed=1)
            assert member.replace_phase_archive(dict(borrower.phase_archive), borrower.model)
            assert member.preparing is not None
            await borrower._reconcile_once()
            await asyncio.sleep(0)
            assert 'farm1' not in farm.owners, 'the idle farm was handed back'
            assert member.preparing is None, 'a publication that never ran must not keep the member preparing'
            assert any(e == 'borrow_task_cancelled_before_start' and f['task'] == 'preparing' for e, f in events)
            # Work arrives again: the same farm is leased and serves the current set.
            demand['outstanding'] = 1
            borrower.wake.set()
            await until(lambda: borrower.eligible_pools() != [], 10)
            assert farm.acquires['farm1'] == 2
            done = await asyncio.wait_for(http.post('/v1/completions', json=dict(
                model=names['s1'], prompt=[1, 2], n=2, max_tokens=4)), 10)
            assert done.status_code == 200 and done.json()['choices'][0]['text'].endswith(SHA['s1'])
    asyncio.run(run())


def test_adapter_sync_cancelled_before_it_ran_does_not_block_later_hot_swaps(tmp_path, monkeypatch):
    """Make-before-break: the same race on the _sync_adapters task left ``syncing`` set forever, so the member never
    loaded a later version (needs_sync / _start_sync both wait for syncing to be None)."""
    async def run():
        async with spare_ingress(tmp_path, monkeypatch, urls=('http://farm1',),
                                 external_pool_target_leases=1) as (http, gateway, farm, events, cfg):
            farm.max_loras.update(farm1=4)
            names = await commit_all(http)
            demand = held_on_demand(gateway)
            await begin(http, gateway, cfg)
            borrower, member = gateway.borrower, gateway.borrower.members['http://farm1']
            await until(lambda: borrower.eligible_pools() != [], 10)
            first, second = tmp_path / 'v1.tar', tmp_path / 'v2.tar'
            first.write_bytes(NEW)
            second.write_bytes(b'trained s1 version 2 ' * 60)
            demand.update(outstanding=0, completed=1)
            assert borrower.replace_adapter(names['s1'], NEW_NAME, str(first), model=NEW_NAME, spare=True) == 1
            assert member.syncing is not None
            await borrower._reconcile_once()
            await asyncio.sleep(0)
            assert 'farm1' not in farm.owners and member.syncing is None
            demand['outstanding'] = 1
            borrower.wake.set()
            await until(lambda: borrower.eligible_pools() != [], 10)
            assert farm.hot_uploads == [], 're-leased with the current set (a full publication, not a hot load)'
            # The next version is loaded make-before-break on the re-leased farm.
            assert borrower.replace_adapter(NEW_NAME, 'frozen-v2', str(second), model='frozen-v2', spare=True) == 1
            sha = hashlib.sha256(second.read_bytes()).hexdigest()
            await until(lambda: any(name.endswith(sha) for _, name, _, _ in farm.hot_uploads), 10)
            await until(lambda: borrower.serving('frozen-v2') != [], 10)
    asyncio.run(run())


def test_ambiguous_acquire_is_reconciled_instead_of_fencing_the_farm_forever(tmp_path, monkeypatch):
    """Two ingresses race for one free farm: the farm queues the loser's acquire behind the winner's upload and the
    loser's request times out (an ambiguous acquire: fenced until the farm acknowledges /cancel_acquire). Only
    reserve() asked for that acknowledgement, and the acquire loop never called reserve() on a fenced member: the farm
    stayed fenced forever, unleased and idle. Now every pass asks; once acknowledged the farm is leased again."""
    real = MultiLoraFarm.__call__
    lose = {'farm1'}

    async def acquire_protocol(farm, request):
        host, path = request.url.host, request.url.path
        if path == '/cancel_acquire':
            body = json.loads(request.content)
            farm.cancel_calls.append(host)
            if farm.owners.get(host, {}).get('acquire_id') == body['acquire_id']:
                del farm.owners[host]                      # the queued grant is withdrawn
            return httpx.Response(200, json={'cancelled': True, 'acquire_id': body['acquire_id'],
                                             'instance': farm.incarnation})
        response = await real(farm, request)
        if path == '/status' and 'X-Lease-ID' not in request.headers:
            return httpx.Response(200, json={**response.json(), 'acquire_protocol': 1})
        if path == '/acquire_lease' and not json.loads(request.content).get('lease_id') and host in lose:
            lose.discard(host)
            raise httpx.ReadTimeout('acquire queued behind another run', request=request)
        return response
    monkeypatch.setattr(MultiLoraFarm, '__call__', acquire_protocol)

    async def run():
        async with model_ingress(tmp_path, monkeypatch, urls=('http://farm1',),
                                 external_pool_target_leases=1) as (http, gateway, farm, events, cfg):
            names = await commit_all(http)
            held_on_demand(gateway)
            await begin(http, gateway, cfg)
            borrower, member = gateway.borrower, gateway.borrower.members['http://farm1']
            await until(lambda: farm.acquires.get('farm1') == 1, 10)
            await until(lambda: farm.cancel_calls != [], 10)
            await until(lambda: borrower.eligible_pools() != [], 10)
            assert member.pending_acquire is None and member.uncertain_until == 0 and farm.acquires['farm1'] == 2
            assert any(e == 'borrow_acquire_reconciled' for e, _ in events)
            done = await asyncio.wait_for(http.post('/v1/completions', json=dict(
                model=names['s3'], prompt=[1, 2], n=2, max_tokens=4)), 10)
            assert done.status_code == 200
    asyncio.run(run())


def test_a_second_reconcile_pass_never_cancels_an_acquire_still_in_flight(tmp_path, monkeypatch):
    """MultiRunBorrower.reserve() runs a reconcile pass next to the loop's own. While one pass's acquire is in flight
    (member lock held, pending_acquire set), the other must not send /cancel_acquire for it: a grant already on its
    way would be dropped by the farm under the pass installing it."""
    real = MultiLoraFarm.__call__
    gate, in_flight, cancels = asyncio.Event(), set(), []

    async def acquire_protocol(farm, request):
        host, path = request.url.host, request.url.path
        if path == '/cancel_acquire':
            body = json.loads(request.content)
            cancels.append((body['acquire_id'], body['acquire_id'] in in_flight))
            return httpx.Response(200, json={'cancelled': True, 'acquire_id': body['acquire_id'],
                                             'instance': farm.incarnation})
        if path == '/acquire_lease' and not json.loads(request.content).get('lease_id'):
            acquire_id = json.loads(request.content)['acquire_id']
            in_flight.add(acquire_id)
            try:
                await gate.wait()                      # queued on the farm behind other work
                return await real(farm, request)
            finally:
                in_flight.discard(acquire_id)
        response = await real(farm, request)
        if path == '/status' and 'X-Lease-ID' not in request.headers:
            return httpx.Response(200, json={**response.json(), 'acquire_protocol': 1})
        return response
    monkeypatch.setattr(MultiLoraFarm, '__call__', acquire_protocol)

    async def run():
        async with model_ingress(tmp_path, monkeypatch, urls=('http://farm1',),
                                 external_pool_target_leases=1) as (http, gateway, farm, events, cfg):
            await commit_all(http)
            held_on_demand(gateway)
            await begin(http, gateway, cfg)
            borrower, member = gateway.borrower, gateway.borrower.members['http://farm1']
            await until(lambda: bool(in_flight) and member.pending_acquire is not None, 10)
            second = asyncio.create_task(borrower._reconcile_once())   # e.g. the controller's admission poll
            await asyncio.sleep(.2)
            gate.set()
            await asyncio.wait_for(second, 10)
            assert cancels == [], 'no /cancel_acquire for an acquire whose reply is still on its way'
            await until(lambda: borrower.eligible_pools() != [], 10)
            assert farm.acquires['farm1'] == 1 and member.pending_acquire is None
    asyncio.run(run())
