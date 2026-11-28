"""inference.cancel_inflight_on_commit: an adapter commit cancels in-flight generation instead of draining it.

MOMO-train cancels a model's in-flight jobs before the trainer broadcasts new weights. Without this flag the commit's
drain (trainer ingress active == 0, borrowed leases active == 0, then each farm's own drain at re-publication) waits
for every abandoned group to finish, because tracked work is shielded from client disconnects by design."""
import asyncio
import hashlib
import json
from dataclasses import replace

import httpx
import pytest

from tpu.swarm.ray_train.config import Config
from tpu.swarm.ray_train.generation_jobs import GenerationJobs
from tests.tpu_swarm.test_farm_leases import farm
from tests.tpu_swarm import test_remote_only as base
from tests.tpu_swarm.test_generation_protocol import PollFarm
from tests.tpu_swarm.test_remote_only import PAYLOAD, eligible, until

PROFILE = 'tpu/swarm/ray_train/profiles/qwen35-v432-native-multi-lora-inference-20260919.json'


def with_flag(monkeypatch):
    """Make the farm fixture's profile opt in."""
    original = Config.load.__func__

    def load(cls, path):
        cfg = original(cls, path)
        return replace(cfg, inference=replace(cfg.inference, cancel_inflight_on_commit=True))
    monkeypatch.setattr(Config, 'load', classmethod(load))


# -- config ---------------------------------------------------------------------------------------------------------

def test_flag_is_absent_unless_set_and_validates():
    cfg = Config.load(PROFILE)
    assert 'cancel_inflight_on_commit' not in cfg.to_dict()['inference']  # existing fingerprints unchanged
    raw = cfg.to_dict()
    raw['inference']['cancel_inflight_on_commit'] = True
    assert Config.from_dict(raw).to_dict()['inference']['cancel_inflight_on_commit'] is True
    raw['inference']['cancel_inflight_on_commit'] = 1
    with pytest.raises(ValueError, match='cancel_inflight_on_commit must be boolean'):
        Config.from_dict(raw)


def test_flag_refuses_the_fencing_single_lease_borrower():
    raw = Config.load(PROFILE).to_dict()
    raw['inference'].update(cancel_inflight_on_commit=True, external_pool_updates=True, remote_only=False,
                            external_pool_target_leases=1)
    with pytest.raises(ValueError, match='multi-farm borrower'):
        Config.from_dict(raw)


def test_cancel_all_cancels_every_unfinished_group():
    async def run():
        jobs = GenerationJobs()

        async def forever(mark_running):
            mark_running()
            await asyncio.Event().wait()

        async def quick(mark_running):
            return {'choices': []}
        jobs.submit('a', dict(lease_id='x'), forever)
        jobs.submit('b', dict(run='r', token='t'), forever)
        jobs.submit('c', dict(lease_id='x'), quick)
        await asyncio.sleep(0.01)
        assert jobs.cancel_all('adapter commit v2') == 2
        a = await jobs.result('a', dict(lease_id='x'), wait=1)
        b = await jobs.result('b', dict(run='r', token='t'), wait=1)
        assert a['state'] == b['state'] == 'cancelled' and a['error']['detail'] == 'adapter commit v2'
        assert (await jobs.result('c', dict(lease_id='x')))['state'] == 'done'
        assert jobs.cancel_all('again') == 0
    asyncio.run(run())


# -- farm ingress (real HTTP app, fake engines) -----------------------------------------------------------------------

async def leased_with_adapter(client, name=b'weights-A', lora='A'):
    lease = (await client.post('/acquire_lease', json={'owner_run': 'trainer'})).json()
    headers = {'X-Lease-ID': lease['lease_id']}
    response = await client.post(f'/skyrl/v1/upload_lora_adapter?lora_name={lora}', content=name, headers=headers)
    assert response.status_code == 200, response.text
    return headers


def test_commit_cancels_inflight_generation_instead_of_draining_it(tmp_path, monkeypatch):
    with_flag(monkeypatch)

    async def run():
        async with farm(tmp_path, monkeypatch) as (client, gateway, weights, _, entered, finish):
            assert gateway.config.inference.cancel_inflight_on_commit
            headers = await leased_with_adapter(client)
            direct = asyncio.create_task(client.post('/v1/completions', json={'model': 'A', 'block': True},
                                                     headers=headers))
            await asyncio.wait_for(entered.wait(), 1)
            entered.clear()
            submitted = await client.post('/skyrl/v1/generation/submit', headers=headers,
                                          json={'request_id': 'g1', 'payload': {'model': 'A', 'block': True}})
            assert submitted.status_code == 202
            await asyncio.wait_for(entered.wait(), 1)
            assert gateway.active == 2
            # The commit returns at once: the blocked groups are cancelled, never finished (finish is never set).
            committed = await asyncio.wait_for(client.post(
                '/skyrl/v1/upload_lora_adapter?lora_name=B&previous_lora_name=A', content=b'weights-B',
                headers=headers), 3)
            assert committed.status_code == 200, committed.text
            assert gateway.active == 0 and gateway.version == 'B'
            cancelled = await direct
            assert cancelled.status_code == 409 and 'adapter commit B' in cancelled.json()['detail']
            polled = (await client.get('/skyrl/v1/generation/result/g1', headers=headers, params={'wait': 1})).json()
            assert polled['state'] == 'cancelled' and 'adapter commit B' in polled['error']['detail']
            # v is retired: nothing may name it after the commit; v+1 serves.
            assert (await client.post('/v1/completions', json={'model': 'A'}, headers=headers)).status_code == 409
            assert (await client.post('/v1/completions', json={'model': 'B'}, headers=headers)).status_code == 200
            assert set(weights['10.0.0.1']) == {'B'}
            assert not finish.is_set()
    asyncio.run(run())


def test_without_the_flag_a_commit_still_drains(tmp_path, monkeypatch):
    async def run():
        async with farm(tmp_path, monkeypatch) as (client, gateway, _, __, entered, finish):
            assert not gateway.config.inference.cancel_inflight_on_commit
            headers = await leased_with_adapter(client)
            generation = asyncio.create_task(client.post('/v1/completions', json={'model': 'A', 'block': True},
                                                         headers=headers))
            await asyncio.wait_for(entered.wait(), 1)
            commit = asyncio.create_task(client.post(
                '/skyrl/v1/upload_lora_adapter?lora_name=B&previous_lora_name=A', content=b'weights-B',
                headers=headers))
            await asyncio.sleep(0.3)
            assert not commit.done() and gateway.updating  # waiting for the in-flight group
            finish.set()
            assert (await generation).status_code == 200
            assert (await asyncio.wait_for(commit, 2)).status_code == 200
    asyncio.run(run())


def test_lease_owner_cancels_its_work_without_touching_another_lease(tmp_path, monkeypatch):
    async def run():
        async with farm(tmp_path, monkeypatch) as (client, gateway, _, __, entered, finish):
            headers = await leased_with_adapter(client)
            generation = asyncio.create_task(client.post('/v1/completions', json={'model': 'A', 'block': True},
                                                         headers=headers))
            await asyncio.wait_for(entered.wait(), 1)
            assert (await client.post('/skyrl/v1/lease/cancel_work', headers={'X-Lease-ID': 'stale'},
                                      json={'reason': 'x'})).status_code == 409
            assert gateway.active == 1
            response = await client.post('/skyrl/v1/lease/cancel_work', headers=headers,
                                         json={'reason': 'trainer commit v13'})
            assert response.status_code == 200 and response.json()['cancelled'] == 1
            cancelled = await asyncio.wait_for(generation, 2)
            assert cancelled.status_code == 409 and 'trainer commit v13' in cancelled.json()['detail']
            await until(lambda: gateway.active == 0, 2)
            # The lease survives: the owner keeps the farm across its commit.
            assert (await client.post('/v1/completions', json={'model': 'A'}, headers=headers)).status_code == 200
    asyncio.run(run())


# -- trainer side: multi-farm borrower ---------------------------------------------------------------------------------

class CancelFarm(PollFarm):
    """PollFarm that answers the owner's lease/cancel_work (farm2 is an old farm without the route)."""

    def __init__(self):
        super().__init__()
        self.cancel_work = []

    async def __call__(self, request):
        if request.url.path.startswith('/skyrl/v1/generation/result/') and self.mode.get(request.url.host) == 'queued':
            await asyncio.sleep(0.05)  # a real farm long-polls; an instant 'queued' reply would spin the client's poll loop
        if request.url.path == '/skyrl/v1/lease/cancel_work':
            self.cancel_work.append((request.url.host, request.headers.get('x-lease-id'), json.loads(request.content)))
            if request.url.host == 'farm2':
                return httpx.Response(404, json={})
            return httpx.Response(200, json={'cancelled': 3})
        return await super().__call__(request)


def test_multi_borrower_tells_every_held_farm_to_cancel(tmp_path):
    async def operation(borrower, farm, archive, events):
        await borrower.reserve()
        await borrower.begin('phase-1', 'Qwen/Qwen3.5-27B', archive, expected_n=2)
        await until(lambda: len(eligible(borrower)) == 2)
        result = await borrower.cancel_remote_work('adapter commit v13')
        assert result == {'http://farm1': 3, 'http://farm2': None}  # farm2 could not be told: its drain waits
        tokens = {m.url.split('//')[1]: m.lease.headers['X-Lease-ID'] for m in borrower.held()}
        assert sorted(farm.cancel_work) == sorted((h, tokens[h], {'reason': 'adapter commit v13'})
                                                  for h in ('farm1', 'farm2'))
        assert any(e == 'borrow_remote_cancel_refused' for e, _ in events)
    original = base.MultiFarm
    base.MultiFarm = CancelFarm
    try:
        base.multi_case(tmp_path, operation)
    finally:
        base.MultiFarm = original


def test_cancelled_polled_group_releases_the_lease_count_and_keeps_the_lease(tmp_path):
    async def operation(borrower, farm, archive, events):
        await borrower.reserve()
        await borrower.begin('phase-1', 'Qwen/Qwen3.5-27B', archive, expected_n=2)
        await until(lambda: len(eligible(borrower)) == 2)
        farm.mode['farm1'] = 'queued'  # acknowledged, never finishes
        member = borrower.members['http://farm1']
        task = asyncio.create_task(borrower.generate(PAYLOAD, farm='http://farm1'))
        await until(lambda: member.lease.active == 1)
        task.cancel()
        await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 5)
        assert member.lease.active == 0 and not member.lease.lost.is_set()  # 'probe' policy: no fence
        await until(lambda: any(h == 'farm1' for h, _ in farm.cancels))  # the farm was asked to drop the group
    original = base.MultiFarm
    base.MultiFarm = CancelFarm
    try:
        base.multi_case(tmp_path, operation)
    finally:
        base.MultiFarm = original
