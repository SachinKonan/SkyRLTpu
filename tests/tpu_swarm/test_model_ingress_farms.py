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
            previous = request.url.params.get('previous_lora_name')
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
        if path == '/skyrl/v1/lease/cancel_work':
            if host in self.no_cancel:
                return httpx.Response(404, json={})
            lease = self.owners[host]
            assert request.headers['X-Lease-ID'] == lease['lease_id']
            self.cancel_calls.append((host, json.loads(request.content).get('reason')))
            self.cancel_events.setdefault(host, asyncio.Event()).set()
            return httpx.Response(200, json={'cancelled': 1, 'lease_id': lease['lease_id'], 'active': 0})
        if path == '/v1/completions':
            lease = self.owners[host]
            assert request.headers['X-Lease-ID'] == lease['lease_id']
            payload = json.loads(request.content)
            assert payload['model'] in lease['adapters'], 'the farm serves only adapters loaded under this lease'
            self.completions.append((host, payload['model']))
            if self.generation_gate:
                # (a farm told to cancel this lease's work fails the group; serving.lease_cancel_work)
                gate = asyncio.ensure_future(self.generation_gate.wait())
                cancel = asyncio.ensure_future(self.cancel_events.setdefault(host, asyncio.Event()).wait())
                done, pending = await asyncio.wait({gate, cancel}, return_when=asyncio.FIRST_COMPLETED)
                for task in pending:
                    task.cancel()
                if cancel in done:
                    self.cancel_events[host] = asyncio.Event()
                    return httpx.Response(409, json={'detail': 'cancelled by the lease owner'})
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
                                          previous_lora_name=names['s1'])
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


def test_hot_swap_drain_is_bounded_then_the_sibling_groups_are_cancelled_there_and_generated_again(tmp_path,
                                                                                                    monkeypatch):
    """A sibling adapter's group that outlives SKYRL_ADAPTER_SWAP_DRAIN_SECONDS (a long or hung generation) no
    longer holds the swap: the farm cancels it, the swap goes through under the same lease, and the ingress
    generates that group again; its client sees one (later) 200."""
    async def run():
        monkeypatch.setenv('SKYRL_ADAPTER_SWAP_DRAIN_SECONDS', '0.5')
        async with model_ingress(tmp_path, monkeypatch, urls=('http://farm1',),
                                 external_pool_target_leases=1) as (http, gateway, farm, events, cfg):
            names = await commit_all(http)
            await begin(http, gateway, cfg)
            payload = lambda model, i=0: dict(model=model, prompt=[1, 2, i], n=2, max_tokens=4)
            farm.generation_gate = asyncio.Event()             # not set: the sibling group would run forever
            sibling = asyncio.create_task(http.post('/v1/completions', json=payload(names['s3'], 1)))
            try:
                await until(lambda: len(farm.completions) == 1)
                assert (await replace(http, names['s1'])).status_code == 200
                fresh = asyncio.create_task(http.post('/v1/completions', json=payload(NEW_NAME, 2)))
                await until(lambda: farm.replaced, 15)         # the bound passed, the group was cancelled, the swap ran
                assert farm.cancel_calls and 'adapter swap' in farm.cancel_calls[0][1]
                assert any(e == 'borrow_adapter_swap_drain_timeout' for e, _ in events)
                assert not sibling.done(), 'the client of the cancelled group is not failed: its group is requeued'
                await until(lambda: len(farm.completions) == 3, 15)    # the sibling again + the new adapter's group
            finally:
                farm.generation_gate.set()
            a, b = await asyncio.wait_for(asyncio.gather(sibling, fresh), 15)
            assert a.status_code == 200 and a.json()['choices'][0]['text'].endswith(SHA['s3'])
            assert b.status_code == 200 and b.json()['choices'][0]['text'].endswith(NEW_SHA)
            assert [m.rsplit('-', 1)[1] for _, m in farm.completions].count(SHA['s3']) == 2, 'generated again, whole'
            assert farm.acquires == {'farm1': 1}, 'the lease was kept'
    asyncio.run(run())


def test_hot_swap_drain_timeout_on_a_farm_that_cannot_cancel_gives_the_farm_up(tmp_path, monkeypatch):
    """A farm that does not answer lease/cancel_work: the swap gives that lease up (it is leased again later with
    the new set, as any lost farm); nothing is uploaded over running groups and the group's client is not failed."""
    async def run():
        monkeypatch.setenv('SKYRL_ADAPTER_SWAP_DRAIN_SECONDS', '0.5')
        async with model_ingress(tmp_path, monkeypatch, urls=('http://farm1',),
                                 external_pool_target_leases=1) as (http, gateway, farm, events, cfg):
            names = await commit_all(http)
            farm.no_cancel.add('farm1')
            await begin(http, gateway, cfg)
            payload = lambda model, i=0: dict(model=model, prompt=[1, 2, i], n=2, max_tokens=4)
            farm.generation_gate = asyncio.Event()
            sibling = asyncio.create_task(http.post('/v1/completions', json=payload(names['s3'], 1)))
            try:
                await until(lambda: len(farm.completions) == 1)
                assert (await replace(http, names['s1'])).status_code == 200
                await until(lambda: any(e == 'borrow_adapter_swap_drain_timeout' for e, _ in events), 15)
                await until(lambda: any(e == 'borrow_unavailable' for e, _ in events), 15)   # that lease is given up
                cancelled = [f for e, f in events if e == 'borrow_adapter_swap_groups_cancelled']
                assert cancelled and cancelled[0]['cancelled'] is None, 'the farm could not be told'
                assert farm.replaced == [], 'nothing was loaded over the running group under the old lease'
                assert not (sibling.done() and sibling.result().status_code != 200), 'its client is not failed'
            finally:
                farm.generation_gate.set()
                sibling.cancel()
                await asyncio.gather(sibling, return_exceptions=True)
                # (the client is gone: end the phase with its queued generation, as tpu.momo does at a stop)
                await http.post('/skyrl/v1/borrowing/end', json={'phase_id': 'phase1', 'cancel_generation': True})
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
