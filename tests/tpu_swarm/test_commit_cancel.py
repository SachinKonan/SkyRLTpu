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


# -- hardening (review follow-up) -------------------------------------------------------------------------------------

def events_of(gateway, name):
    path = gateway.run / 'inference-events.jsonl'
    lines = path.read_text().splitlines() if path.exists() else []
    return [e for e in map(json.loads, lines) if e['event'] == name]


def with_multi_farm(farm_type, tmp_path, operation):
    original = base.MultiFarm
    base.MultiFarm = farm_type
    try:
        base.multi_case(tmp_path, operation)
    finally:
        base.MultiFarm = original


def test_stale_owner_or_invalid_upload_cancels_nothing(tmp_path, monkeypatch):
    with_flag(monkeypatch)

    async def run():
        async with farm(tmp_path, monkeypatch) as (client, gateway, _, __, entered, finish):
            headers = await leased_with_adapter(client)
            generation = asyncio.create_task(client.post('/v1/completions', json={'model': 'A', 'block': True},
                                                         headers=headers))
            await asyncio.wait_for(entered.wait(), 1)
            baseline = len(events_of(gateway, 'commit_cancelled_generation'))  # A's own commit
            attempts = [
                ({'X-Lease-ID': 'stale'}, 'lora_name=B&previous_lora_name=A', 409),     # not the lease owner
                (headers, 'lora_name=A&previous_lora_name=A', 400),                   # previous == version
                (headers, 'lora_name=C&previous_lora_name=Z', 409),                   # previous not committed
                ({**headers, 'X-Adapter-SHA256': 'f' * 64}, 'lora_name=B&previous_lora_name=A', 400),  # bad archive
            ]
            for request_headers, query, status in attempts:
                response = await client.post(f'/skyrl/v1/upload_lora_adapter?{query}', content=b'weights-B',
                                             headers=request_headers)
                assert response.status_code == status, (query, response.text)
                assert gateway.active == 1 and not generation.done() and not gateway.updating
            assert len(events_of(gateway, 'commit_cancelled_generation')) == baseline
            finish.set()
            assert (await generation).status_code == 200
    asyncio.run(run())


def test_cancel_before_the_first_step_releases_active_and_ends_the_job(tmp_path, monkeypatch):
    with_flag(monkeypatch)

    async def run():
        async with farm(tmp_path, monkeypatch) as (client, gateway, _, __, entered, finish):
            headers = await leased_with_adapter(client)
            async with gateway.condition:
                gateway.active += 1  # admitted, as /v1/completions does
            op = asyncio.ensure_future(gateway.finish_admitted('generate', {'model': 'A', 'block': True},
                                                               lease_id=headers['X-Lease-ID']))
            await asyncio.sleep(0)  # op created the tracked task; the task has not run its first step
            (task,) = gateway.generation_tasks
            assert gateway.cancel_tasks_once([task], 'adapter commit B') == 1
            assert gateway.cancel_tasks_once([task], 'again') == 0  # each task is cancelled once
            with pytest.raises(Exception) as raised:
                await asyncio.wait_for(op, 2)
            assert raised.value.status_code == 409 and 'adapter commit B' in raised.value.detail
            await until(lambda: gateway.active == 0, 2)
            assert not entered.is_set()

        # GenerationJobs: a job cancelled before body() ever ran reaches a terminal state.
        jobs = GenerationJobs()

        async def never(mark_running):
            raise AssertionError('must not run')
        jobs.submit('q', dict(lease_id='x'), never)
        assert jobs.cancel_all('adapter commit B') == 1  # before the loop ran the task
        view = await jobs.result('q', dict(lease_id='x'), wait=1)
        assert view['state'] == 'cancelled' and view['error']['detail'] == 'adapter commit B'
    asyncio.run(run())


def test_double_cancel_and_a_finish_racing_the_cancel_keep_the_counts_exact(tmp_path, monkeypatch):
    with_flag(monkeypatch)

    async def run():
        async with farm(tmp_path, monkeypatch) as (client, gateway, _, __, entered, finish):
            headers = await leased_with_adapter(client)
            generation = asyncio.create_task(client.post('/v1/completions', json={'model': 'A', 'block': True},
                                                         headers=headers))
            await asyncio.wait_for(entered.wait(), 1)
            finish.set()  # the group finishes while two cancels race it
            results = await asyncio.gather(gateway.cancel_generation_for_commit('adapter commit B'),
                                           gateway.cancel_generation_for_commit('adapter commit B'),
                                           client.post('/skyrl/v1/lease/cancel_work', headers=headers, json={}))
            assert results[0]['requests'] + results[1]['requests'] <= 1
            assert (await generation).status_code in (200, 409)
            await until(lambda: gateway.active == 0 and not gateway.inflight, 2)
            await asyncio.sleep(0.05)
            assert gateway.active == 0
    asyncio.run(run())


def test_borrower_double_cancel_still_releases_the_lease_count(tmp_path):
    async def operation(borrower, farm, archive, events):
        await borrower.reserve()
        await borrower.begin('phase-1', 'Qwen/Qwen3.5-27B', archive, expected_n=2)
        await until(lambda: len(eligible(borrower)) == 2)
        farm.mode['farm1'] = 'queued'
        member = borrower.members['http://farm1']
        task = asyncio.create_task(borrower.generate(PAYLOAD, farm='http://farm1'))
        await until(lambda: member.lease.active == 1)
        task.cancel()
        await asyncio.sleep(0)  # the task is now in generate()'s finally, waiting for its request task
        task.cancel()           # a second cancel lands there
        await asyncio.gather(task, return_exceptions=True)
        await until(lambda: member.lease.active == 0, 2)
    with_multi_farm(CancelFarm, tmp_path, operation)


def test_handoff_during_cancel_work_never_cancels_the_new_owner(tmp_path, monkeypatch):
    from tests.tpu_swarm.test_farm_leases import Remote

    async def run():
        async with farm(tmp_path, monkeypatch) as (client, gateway, _, __, entered, finish):
            gateway.config = replace(gateway.config, inference=replace(gateway.config.inference,
                                                                       farm_cancel_grace_seconds=600))
            seen = []

            async def cancel_inflight(epoch=None):
                seen.append(gateway.lease['owner_run'] if gateway.lease else None)
                await asyncio.sleep(0.1)  # a slow engine: the waiting acquire must not slip in meanwhile
                return {'cancelled': 1}
            gateway.engines[0].cancel_inflight = Remote(cancel_inflight)
            headers = await leased_with_adapter(client)
            old_lease = gateway.lease
            generation = asyncio.create_task(client.post('/v1/completions', json={'model': 'A', 'block': True},
                                                         headers=headers))
            await asyncio.wait_for(entered.wait(), 1)
            entered.clear()
            gateway.lease['deadline'] = 0  # expired: a new owner's acquire waits for the drain
            acquire = asyncio.create_task(client.post('/acquire_lease', json={'owner_run': 'next-trainer'}))
            await asyncio.sleep(0.1)
            assert not acquire.done()
            response = await client.post('/skyrl/v1/lease/cancel_work', headers=headers, json={'reason': 'commit v2'})
            assert response.status_code == 200 and response.json()['cancelled'] == 1
            assert seen == ['trainer']  # the engines were told while the old lease still held the farm
            assert (await generation).status_code == 409
            granted = (await asyncio.wait_for(acquire, 2)).json()
            assert gateway.lease['owner_run'] == 'next-trainer'
            new = asyncio.create_task(client.post('/v1/completions', json={'model': gateway.config.model,
                                                                           'block': True},
                                                  headers={'X-Lease-ID': granted['lease_id']}))
            await asyncio.wait_for(entered.wait(), 1)
            # A late engine cancel for the old lease (e.g. its cancel_work arrived after the handoff) is skipped.
            assert await gateway.cancel_engines(old_lease) == 0
            assert seen == ['trainer'] and not new.done() and events_of(gateway, 'engine_cancel_skipped')
            assert (await client.post('/skyrl/v1/lease/cancel_work', headers=headers, json={})).status_code == 409
            finish.set()
            assert (await new).status_code == 200
    asyncio.run(run())


def test_stalled_engine_cancel_is_bounded(tmp_path, monkeypatch):
    from tests.tpu_swarm.test_farm_leases import Remote

    async def run():
        async with farm(tmp_path, monkeypatch) as (client, gateway, _, __, entered, finish):
            gateway.engine_cancel_timeout_s = 0.2
            gateway.engines[0].cancel_inflight = Remote(lambda epoch=None: asyncio.Event().wait())  # never answers
            headers = await leased_with_adapter(client)
            response = await asyncio.wait_for(client.post('/skyrl/v1/lease/cancel_work', headers=headers, json={}), 2)
            assert response.status_code == 200
            assert events_of(gateway, 'engine_cancel_timeout')
            # The condition lock is free again: admission works.
            assert (await client.post('/v1/completions', json={'model': 'A'}, headers=headers)).status_code == 200
    asyncio.run(run())


def test_drain_timeout_fails_loudly_and_reopens_admission(tmp_path, monkeypatch):
    with_flag(monkeypatch)

    async def run():
        async with farm(tmp_path, monkeypatch) as (client, gateway, _, __, entered, finish):
            gateway.commit_drain_timeout_s = 0.3
            headers = await leased_with_adapter(client)
            # Tokenization is not generation: a commit does not cancel it, so it holds the drain.
            tokenize = asyncio.create_task(client.post('/tokenize', json={'model': gateway.config.model,
                                                                         'block': True}, headers=headers))
            await asyncio.wait_for(entered.wait(), 1)
            commit = await asyncio.wait_for(client.post(
                '/skyrl/v1/upload_lora_adapter?lora_name=B&previous_lora_name=A', content=b'weights-B',
                headers=headers), 3)
            assert commit.status_code == 503 and 'commit drain timed out' in commit.text
            assert not gateway.updating and gateway.version == 'A' and gateway.versions == {'A'}
            assert events_of(gateway, 'commit_drain_timeout')[0]['stage'] == 'ingress'
            assert (await client.post('/v1/completions', json={'model': 'A'}, headers=headers)).status_code == 200
            finish.set()
            assert (await tokenize).status_code == 200
            retry = await client.post('/skyrl/v1/upload_lora_adapter?lora_name=B&previous_lora_name=A',
                                      content=b'weights-B', headers=headers)
            assert retry.status_code == 200 and gateway.version == 'B'
    asyncio.run(run())


def test_borrower_drain_timeout_fails_loudly_and_does_not_orphan_end(tmp_path, monkeypatch):
    from types import SimpleNamespace
    with_flag(monkeypatch)

    async def run():
        async with farm(tmp_path, monkeypatch) as (client, gateway, _, __, entered, finish):
            gateway.commit_drain_timeout_s = 0.3
            headers = await leased_with_adapter(client)
            ended = []

            async def end():
                try:
                    await asyncio.Event().wait()  # a borrowed group that never drains
                finally:
                    ended.append('cancelled')
            gateway.borrower = SimpleNamespace(end=end)
            commit = await asyncio.wait_for(client.post(
                '/skyrl/v1/upload_lora_adapter?lora_name=B&previous_lora_name=A', content=b'weights-B',
                headers=headers), 3)
            assert commit.status_code == 503 and 'borrowed generation' in commit.text
            assert ended == ['cancelled'] and not gateway.updating and gateway.version == 'A'
            assert events_of(gateway, 'commit_drain_timeout')[0]['stage'] == 'borrower'
            gateway.borrower = None
    asyncio.run(run())


def test_cancel_work_leaves_grading_and_tokenize_running(tmp_path, monkeypatch):
    from types import SimpleNamespace

    async def run():
        async with farm(tmp_path, monkeypatch) as (client, gateway, _, __, entered, finish):
            graded = []

            async def cancel_all(reason):
                graded.append(reason)
            headers = await leased_with_adapter(client)
            tokenize = asyncio.create_task(client.post('/tokenize', json={'model': gateway.config.model,
                                                                         'block': True}, headers=headers))
            await asyncio.wait_for(entered.wait(), 1)
            entered.clear()
            generation = asyncio.create_task(client.post('/v1/completions', json={'model': 'A', 'block': True},
                                                         headers=headers))
            await asyncio.wait_for(entered.wait(), 1)
            gateway.grading = SimpleNamespace(cancel_all=cancel_all, running=lambda **kw: False)
            response = await client.post('/skyrl/v1/lease/cancel_work', headers=headers, json={'reason': 'v2'})
            assert response.status_code == 200 and response.json()['cancelled'] == 1
            assert (await generation).status_code == 409
            await asyncio.sleep(0.1)
            assert graded == [] and not tokenize.done() and gateway.active == 1
            gateway.grading = None
            finish.set()
            assert (await tokenize).status_code == 200
    asyncio.run(run())


def test_engine_error_inside_the_cancel_window_is_not_an_engine_failure(tmp_path, monkeypatch):
    from tests.tpu_swarm.test_farm_leases import Remote

    class TaskCancelledError(Exception):
        pass

    async def run():
        async with farm(tmp_path, monkeypatch) as (client, gateway, _, __, entered, finish):
            failures = []
            gateway.catalog.fail = Remote(lambda reason: failures.append(reason))
            killed = asyncio.Event()
            gateway.engines[0].cancel_inflight = Remote(lambda epoch=None: killed.set() or {'cancelled': 1})

            async def generate(payload):
                if payload.get('block'):
                    entered.set()
                    await killed.wait()
                    raise RuntimeError('request aborted')  # what our engine cancel looks like through Ray
                if payload.get('named'):
                    raise TaskCancelledError('not ours')
                raise RuntimeError('engine died')
            gateway.engines[0].generate = Remote(generate)
            headers = await leased_with_adapter(client)
            # No cancel issued: every engine error is an engine failure, whatever its name (as before the flag).
            with pytest.raises(TaskCancelledError):
                await client.post('/v1/completions', json={'model': 'A', 'named': True}, headers=headers)
            assert failures == ['local generation failed']
            # A request admitted before our engine cancel and killed by it: a clean 409, no catalog.fail.
            generation = asyncio.create_task(client.post('/v1/completions', json={'model': 'A', 'block': True},
                                                         headers=headers))
            await asyncio.wait_for(entered.wait(), 1)
            assert await gateway.cancel_engines(gateway.lease) == 1  # the engine cancel races the task cancel
            response = await generation
            assert response.status_code == 409 and failures == ['local generation failed']
            # Admitted after the cancel, inside the window: still an engine failure (restart_limit 0 is fatal).
            with pytest.raises(RuntimeError):
                await client.post('/v1/completions', json={'model': 'A'}, headers=headers)
            assert failures == ['local generation failed'] * 2
    asyncio.run(run())


def test_lost_lease_409_text_is_unchanged_without_the_flag(tmp_path, monkeypatch):
    async def run():
        async with farm(tmp_path, monkeypatch) as (client, gateway, _, __, entered, finish):
            assert not gateway.config.inference.cancel_inflight_on_commit
            headers = await leased_with_adapter(client)
            generation = asyncio.create_task(client.post('/v1/completions', json={'model': 'A', 'block': True},
                                                         headers=headers))
            await asyncio.wait_for(entered.wait(), 1)
            await gateway.cancel_lease_work(gateway.lease, 'lease expired with in-flight work')
            response = await generation
            assert response.status_code == 409 and response.json()['detail'] == 'lease expired; request cancelled'
    asyncio.run(run())


# -- trainer side: commit cancels are not farm failures; the trainer ingress drives it end to end ----------------------

class CancellingFarm(CancelFarm):
    """cancel_work ends every group the farm holds for that lease 'cancelled' (409), as a real farm's
    cancel_lease_work does; groups submitted afterwards stay queued."""

    def __init__(self):
        super().__init__()
        self.on_cancel_work = None
        self.cancelled = set()

    def cancel_host(self, host):
        self.cancelled |= {request_id for request_id, (h, _) in self.jobs.items() if h == host}

    async def __call__(self, request):
        host, path = request.url.host, request.url.path
        if path == '/skyrl/v1/lease/cancel_work':
            self.cancel_work.append((host, request.headers.get('x-lease-id'), json.loads(request.content)))
            self.cancel_host(host)
            if self.on_cancel_work is not None:
                await self.on_cancel_work(host)
            return httpx.Response(200, json={'cancelled': 1})
        request_id = path.rsplit('/', 1)[1]
        if path.startswith('/skyrl/v1/generation/result/') and request_id in self.cancelled:
            await asyncio.sleep(0.05)
            self.cancelled.discard(request_id)
            self.jobs.pop(request_id, None)
            return httpx.Response(200, json={'request_id': request_id, 'state': 'cancelled',
                                             'error': {'detail': 'adapter commit v2; request cancelled',
                                                       'status': 409}})
        return await super().__call__(request)


def test_trainer_does_not_charge_a_commit_cancelled_group_to_the_farm(tmp_path):
    async def operation(borrower, farm, archive, events):
        await borrower.reserve()
        await borrower.begin('phase-1', 'Qwen/Qwen3.5-27B', archive, expected_n=2)
        await until(lambda: len(eligible(borrower)) == 2)
        farm.mode['farm1'] = farm.mode['farm2'] = 'queued'
        member = borrower.members['http://farm1']
        group = asyncio.create_task(borrower.generate(PAYLOAD, farm='http://farm1'))
        await until(lambda: member.lease.active == 1)
        await borrower.cancel_remote_work('adapter commit v2')
        assert await asyncio.wait_for(group, 5) is None  # rerouted by the caller, not a farm failure
        assert member.lease.active == 0 and member.lease.ready and not member.lease.lost.is_set()
        assert any(e.endswith('generation_commit_cancelled') for e, _ in events)
        assert not any(e.endswith('health_paused') or e.endswith('heartbeat_failed') for e, _ in events)
        # A group started AFTER the acknowledged cancel is charged as before (409: the lease is dropped).
        charged = asyncio.create_task(member.generate(PAYLOAD, 0, 0, prefer_remote=True))
        await until(lambda: any(h == 'farm1' for h, _ in farm.jobs.values()))
        farm.cancel_host('farm1')  # the farm cancels it, but we never asked: a farm failure
        assert await asyncio.wait_for(charged, 5) is None
        assert member.lease.lost.is_set()
    with_multi_farm(CancellingFarm, tmp_path, operation)


def test_only_requests_an_acknowledged_cancel_covered_go_uncharged(tmp_path):
    async def operation(borrower, farm, archive, events):
        await borrower.reserve()
        await borrower.begin('phase-1', 'Qwen/Qwen3.5-27B', archive, expected_n=2)
        await until(lambda: len(eligible(borrower)) == 2)
        farm.mode['farm1'] = farm.mode['farm2'] = 'queued'
        farm1, farm2 = borrower.members['http://farm1'], borrower.members['http://farm2']
        groups = [asyncio.create_task(borrower.generate(PAYLOAD, farm=url)) for url in ('http://farm1', 'http://farm2')]
        await until(lambda: farm1.lease.active == 1 and farm2.lease.active == 1)
        assert await borrower.cancel_remote_work('adapter commit v2') == {'http://farm1': 3, 'http://farm2': None}
        # farm1 acknowledged: exactly its in-flight request is ours; farm2 answered 404: nothing is exempt.
        assert farm1.commit_cancelled == set(farm1.requests_in_flight) and len(farm1.commit_cancelled) == 1
        assert farm2.commit_cancelled == set()
        for group in groups:
            group.cancel()
        await asyncio.gather(*groups, return_exceptions=True)
        assert farm1.commit_cancelled == set() and farm1.requests_in_flight == {}
    with_multi_farm(CancelFarm, tmp_path, operation)


def test_a_group_failing_before_the_cancel_ack_is_not_charged(tmp_path):
    async def operation(borrower, farm, archive, events):
        await borrower.reserve()
        await borrower.begin('phase-1', 'Qwen/Qwen3.5-27B', archive, expected_n=2)
        await until(lambda: len(eligible(borrower)) == 2)
        farm.mode['farm1'] = farm.mode['farm2'] = 'queued'
        member = borrower.members['http://farm1']
        group = asyncio.create_task(borrower.generate(PAYLOAD, farm='http://farm1'))
        await until(lambda: member.lease.active == 1)

        async def fail_first(host):
            if host == 'farm1':
                await until(group.done, 3)  # the farm fails the group and generate() sees it BEFORE the 200
        farm.on_cancel_work = fail_first
        await borrower.cancel_remote_work('adapter commit v2')
        assert group.result() is None and member.lease.ready and not member.lease.lost.is_set()
        assert not any(e.endswith('health_paused') or e.endswith('heartbeat_failed') for e, _ in events)
        assert member.commit_cancelled == set()
    with_multi_farm(CancellingFarm, tmp_path, operation)


def test_reopen_never_strands_a_member_while_another_end_runs(tmp_path):
    async def operation(borrower, farm, archive, events):
        await borrower.reserve()
        await borrower.begin('phase-1', 'Qwen/Qwen3.5-27B', archive, expected_n=2)
        await until(lambda: len(eligible(borrower)) == 2)
        farm.mode['farm1'] = 'queued'
        member = borrower.members['http://farm1']
        stuck = asyncio.create_task(borrower.generate(PAYLOAD, farm='http://farm1'))
        await until(lambda: member.lease.active == 1)
        client_end = asyncio.create_task(borrower.end('phase-1'))  # the client ends the phase; blocked on farm1
        await asyncio.sleep(0.1)
        saved = borrower.phase_state()
        commit_end = asyncio.create_task(borrower.end())  # the commit's end(), cut off by its drain timeout
        await asyncio.sleep(0.1)
        commit_end.cancel()
        await asyncio.gather(commit_end, return_exceptions=True)
        assert borrower.reopen_phase(saved) is False  # another end() is closing the phase
        farm.mode['farm1'] = 'ok'
        await asyncio.wait_for(asyncio.gather(stuck, client_end), 10)
        assert borrower.phase is None and all(m.phase is None for m in borrower.members.values())
        # A member reopened anyway (e.g. just before the client's end()) is cleared by that end().
        await borrower.begin('phase-2', 'Qwen/Qwen3.5-27B', archive, expected_n=2)
        await until(lambda: len(eligible(borrower)) == 2)
        saved = borrower.phase_state()
        borrower.members['http://farm1'].phase = None  # as a cut-off end() leaves it
        assert borrower.reopen_phase(saved) is True and borrower.members['http://farm1'].phase == 'phase-2'
        await borrower.end('phase-2')
        assert all(m.phase is None for m in borrower.members.values())
        await borrower.begin('phase-3', 'Qwen/Qwen3.5-27B', archive, expected_n=2)
        assert not any(e.endswith('member_begin_failed') for e, _ in events)
    with_multi_farm(CancelFarm, tmp_path, operation)


def test_late_engine_cancel_never_reaches_a_successor_lease(tmp_path, monkeypatch):
    """A detached cancel RPC (its caller timed out, the engine runs it later) is fenced inside the engine."""
    from types import SimpleNamespace
    from tpu.swarm.ray_train import serving
    from tests.tpu_swarm.test_farm_leases import Remote

    async def run():
        async with farm(tmp_path, monkeypatch) as (client, gateway, _, __, entered, finish):
            gateway.config = replace(gateway.config, inference=replace(gateway.config.inference,
                                                                       farm_cancel_grace_seconds=600))
            gateway.engine_cancel_timeout_s = 0.2
            vllm_started, release = asyncio.Event(), asyncio.Event()

            async def vllm(request):
                vllm_started.set()
                await release.wait()
                return httpx.Response(200, json={'choices': [{'text': 'x'}]})
            # The real Engine methods over a fake vLLM.
            engine = object.__new__(serving.Engine.func_or_class)
            engine.retiring, engine.url, engine.key = False, 'http://vllm', 'engine-0'
            engine.http = httpx.AsyncClient(transport=httpx.MockTransport(vllm))

            async def ensure_adapter(model):
                pass
            engine.ensure_adapter = ensure_adapter
            late = []

            class Detached:
                def remote(self, *args):
                    # The engine runs the cancel 0.5 s later; the caller never hears back.
                    async def later():
                        await asyncio.sleep(0.5)
                        late.append(await engine.cancel_inflight(*args))
                    late_task = asyncio.get_running_loop().create_task(later())
                    gateway._late_cancel = late_task
                    return asyncio.Event().wait()
            gateway.engines[0] = SimpleNamespace(generate=Remote(engine.generate), tokenize=gateway.engines[0].tokenize,
                                                 cancel_inflight=Detached())
            headers = await leased_with_adapter(client)
            gateway.lease['deadline'] = 0  # expired: the next owner may take over once the old work drained
            response = await client.post('/skyrl/v1/lease/cancel_work', headers=headers, json={})
            assert response.status_code == 200 and events_of(gateway, 'engine_cancel_timeout')
            granted = (await client.post('/acquire_lease', json={'owner_run': 'next-trainer'})).json()
            successor = asyncio.create_task(client.post('/v1/completions', json={'model': gateway.config.model},
                                                        headers={'X-Lease-ID': granted['lease_id']}))
            await asyncio.wait_for(vllm_started.wait(), 1)
            await asyncio.wait_for(gateway._late_cancel, 2)
            assert late == [{'key': 'engine-0', 'cancelled': 0}]  # the late cancel found nothing of its epoch
            assert not successor.done()
            release.set()
            assert (await successor).status_code == 200
            await engine.http.aclose()
    asyncio.run(run())


def test_borrower_stage_timeout_reopens_the_real_borrowers_phase(tmp_path, monkeypatch):
    async def run():
        async with trainer_ingress(tmp_path, monkeypatch, CancelFarm) as (http, gateway, farm, events):
            gateway.commit_drain_timeout_s = 0.5
            farm.mode['farm1'] = farm.mode['farm2'] = 'queued'
            # A group the commit cannot cancel (not tracked by this ingress) holds farm1's end() past the bound.
            stuck = asyncio.create_task(gateway.borrower.generate(
                dict(model=gateway.config.model, prompt=[1, 2], n=2, max_tokens=4), farm='http://farm1'))
            await until(lambda: gateway.borrower.members['http://farm1'].lease.active == 1)
            commit = await asyncio.wait_for(http.post('/skyrl/v1/upload_lora_adapter?lora_name=v2',
                                                      content=b'adapter v2'), 5)
            assert commit.status_code == 503 and 'borrowed generation' in commit.text
            # The cut-off end() is undone: the phase and every member serve again, admission is open.
            assert gateway.borrower.phase == 'phase1' and not gateway.updating and gateway.version is None
            assert all(m.phase == 'phase1' for m in gateway.borrower.held())
            assert len(gateway.borrower.eligible_members()) == 2
            assert any(e == 'borrow_phase_reopened' or e == 'phase_reopened' for e, _ in events)
            farm.mode['farm1'] = farm.mode['farm2'] = 'ok'
            served = await asyncio.wait_for(http.post('/v1/completions', json=dict(
                model=gateway.config.model, prompt=[1, 2], n=2, max_tokens=4)), 10)
            assert served.status_code == 200
            assert (await asyncio.wait_for(stuck, 5))['choices']
            retry = await asyncio.wait_for(http.post('/skyrl/v1/upload_lora_adapter?lora_name=v2',
                                                     content=b'adapter v2'), 10)
            assert retry.status_code == 200 and gateway.version == 'v2'
    asyncio.run(run())


def test_a_cancelled_upload_reopens_admission_it_closed(tmp_path, monkeypatch):
    async def run():
        async with farm(tmp_path, monkeypatch) as (client, gateway, _, __, entered, finish):
            assert not gateway.config.inference.cancel_inflight_on_commit
            headers = await leased_with_adapter(client)
            generation = asyncio.create_task(client.post('/v1/completions', json={'model': 'A', 'block': True},
                                                         headers=headers))
            await asyncio.wait_for(entered.wait(), 1)
            before = set(gateway.inflight)
            upload = asyncio.create_task(client.post('/skyrl/v1/upload_lora_adapter?lora_name=B&previous_lora_name=A',
                                                     content=b'weights-B', headers=headers))
            await until(lambda: gateway.updating, 2)  # draining behind the generation
            (task,) = set(gateway.inflight) - before
            task.cancel()
            assert (await upload).status_code != 200
            assert not gateway.updating and gateway.version == 'A'
            assert (await client.post('/v1/completions', json={'model': 'A'}, headers=headers)).status_code == 200
            finish.set()
            assert (await generation).status_code == 200
    asyncio.run(run())


def test_a_farm_that_could_not_be_told_is_asked_again(tmp_path, monkeypatch):
    from types import SimpleNamespace

    async def run():
        async with farm(tmp_path, monkeypatch) as (client, gateway, _, __, entered, finish):
            answers = [{'http://farm1': 1, 'http://farm2': None}, {'http://farm1': 0, 'http://farm2': 2}]
            asked = []

            async def cancel_remote_work(reason):
                asked.append(reason)
                return answers[len(asked) - 1]
            gateway.borrower = SimpleNamespace(cancel_remote_work=cancel_remote_work)
            for _ in range(3):
                await gateway.cancel_generation_for_commit('adapter commit v2')
            assert asked == ['adapter commit v2'] * 2  # again on the next round, then not once all were told
            gateway.borrower = None
    asyncio.run(run())


from contextlib import asynccontextmanager


@asynccontextmanager
async def trainer_ingress(tmp_path, monkeypatch, farm_type):
    """A remote-only trainer ingress with the flag on, the real MultiRunBorrower, two fake farms, phase begun."""
    import inspect
    from types import SimpleNamespace
    from tpu.swarm.ray_train import serving
    from tpu.swarm.ray_train.multi_borrowing import MultiRunBorrower
    from tests.tpu_swarm.test_farm_leases import Remote
    raw = Config.load(base.PROFILE).to_dict()
    raw['root'] = str(tmp_path)
    raw['inference'].update(external_pool_urls={raw['model']: ['http://farm1', 'http://farm2']},
                            external_pool_heartbeat_seconds=1, external_pool_rpc_timeout=2,
                            external_pool_health_grace_seconds=1, external_pool_lease_seconds=30,
                            external_pool_prepare_timeout=20, cancel_inflight_on_commit=True)
    cfg = Config.from_dict(raw)
    snapshot = dict(fatal_error=None, version=None, versions=[], expected=[], replicas=[], starts={}, exhausted=[])
    catalog = SimpleNamespace(snapshot=Remote(lambda: snapshot), commit=Remote(lambda *a: None))
    gateway = serving.Ingress.func_or_class.__mro__[1](cfg.to_dict(), [], catalog, [])
    farm = farm_type()
    events = []
    client = httpx.AsyncClient(transport=httpx.MockTransport(farm))
    await gateway.http.aclose()
    gateway.http = client
    gateway.borrower = MultiRunBorrower(cfg, client, lambda event, **fields: events.append((event, fields)))
    gateway.scheduler.farms = gateway.borrower.eligible_pools
    gateway.scheduler.report = lambda event, **fields: events.append((event, fields))
    monkeypatch.setattr(serving.serve, 'get_replica_context', lambda: SimpleNamespace(servable_object=gateway))
    app = inspect.getclosurevars(serving.Ingress.func_or_class.__init__).nonlocals['frozen_app_or_func']
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://local') as http:
            assert (await http.post('/skyrl/v1/borrowing/reservation', json=dict(
                run_id=cfg.run_id, instance=gateway.borrowing_instance, action='acquire'))).status_code == 200
            assert (await http.post('/skyrl/v1/borrowing/begin',
                    json={'phase_id': 'phase1', 'bootstrap': True, 'expected_n': 2})).status_code == 200
            await until(lambda: len(gateway.borrower.eligible_members()) == 2)
            yield http, gateway, farm, events
    finally:
        await gateway.borrower.close()
        await client.aclose()


def test_trainer_ingress_commit_cancels_borrowed_groups_and_stragglers(tmp_path, monkeypatch):
    import inspect
    from types import SimpleNamespace
    from tpu.swarm.ray_train import serving
    from tpu.swarm.ray_train.multi_borrowing import MultiRunBorrower
    from tests.tpu_swarm.test_farm_leases import Remote

    async def run():
        raw = Config.load(base.PROFILE).to_dict()
        raw['root'] = str(tmp_path)
        raw['inference'].update(external_pool_urls={raw['model']: ['http://farm1', 'http://farm2']},
                                external_pool_heartbeat_seconds=1, external_pool_rpc_timeout=2,
                                external_pool_health_grace_seconds=1, external_pool_lease_seconds=30,
                                external_pool_prepare_timeout=20, cancel_inflight_on_commit=True)
        cfg = Config.from_dict(raw)
        snapshot = dict(fatal_error=None, version=None, versions=[], expected=[], replicas=[], starts={}, exhausted=[])
        commits = []
        catalog = SimpleNamespace(snapshot=Remote(lambda: snapshot), commit=Remote(lambda *a: commits.append(a)))
        gateway = serving.Ingress.func_or_class.__mro__[1](cfg.to_dict(), [], catalog, [])
        farm = CancellingFarm()
        events = []
        client = httpx.AsyncClient(transport=httpx.MockTransport(farm))
        await gateway.http.aclose()
        gateway.http = client
        gateway.borrower = MultiRunBorrower(cfg, client, lambda event, **fields: events.append((event, fields)))
        gateway.scheduler.farms = gateway.borrower.eligible_pools
        gateway.scheduler.report = lambda event, **fields: events.append((event, fields))
        monkeypatch.setattr(serving.serve, 'get_replica_context', lambda: SimpleNamespace(servable_object=gateway))
        app = inspect.getclosurevars(serving.Ingress.func_or_class.__init__).nonlocals['frozen_app_or_func']
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://local') as http:
                reservation = await http.post('/skyrl/v1/borrowing/reservation',
                    json=dict(run_id=cfg.run_id, instance=gateway.borrowing_instance, action='acquire'))
                assert reservation.status_code == 200
                assert (await http.post('/skyrl/v1/borrowing/begin',
                        json={'phase_id': 'phase1', 'bootstrap': True, 'expected_n': 2})).status_code == 200
                await until(lambda: len(gateway.borrower.eligible_members()) == 2)
                farm.mode['farm1'] = farm.mode['farm2'] = 'queued'  # acknowledged, never finish
                payload = dict(model=cfg.model, prompt=[1, 2], n=2, max_tokens=4)
                groups = [asyncio.create_task(http.post('/v1/completions', json=payload)) for _ in range(2)]
                await until(lambda: sum(m.lease.active for m in gateway.borrower.held()) == 2)
                stragglers = []

                def submits():
                    return sum(1 for _, p in farm.requests if p == '/skyrl/v1/generation/submit')

                async def admit_straggler(host):
                    # A group admitted after the first cancel, before end() closes remote admission.
                    if stragglers:
                        return
                    before = submits()
                    stragglers.append(asyncio.create_task(http.post('/v1/completions', json=payload)))
                    await until(lambda: submits() > before, 1)
                farm.on_cancel_work = admit_straggler
                commit = await asyncio.wait_for(http.post('/skyrl/v1/upload_lora_adapter?lora_name=v2',
                                                          content=b'adapter v2'), 15)
                assert commit.status_code == 200, commit.text
                assert gateway.version == 'v2' and gateway.active == 0 and commits == [('v2',)]
                for response in await asyncio.gather(*groups, *stragglers):
                    assert response.status_code == 409 and 'adapter commit v2' in response.json()['detail']
                assert len(farm.cancel_work) >= 3  # first round on both farms, then again for the straggler
                assert {r['reason'] for _, _, r in farm.cancel_work} == {'adapter commit v2'}
                assert not any(e.endswith('health_paused') or e.endswith('heartbeat_failed') for e, _ in events)
                assert len(events_of(gateway, 'commit_cancelled_generation')) >= 2
        finally:
            await gateway.borrower.close()
            await client.aclose()
    asyncio.run(run())


def test_cancel_epoch_is_monotonic_across_an_ingress_restart(tmp_path, monkeypatch):
    """An abandoned cancel_inflight(epoch) RPC from a previous ingress incarnation, run late by the still-alive engine,
    must not cancel the new incarnation's requests: the epoch is seeded from the clock, not restarted at 0."""
    import time as _time
    from tpu.swarm.ray_train import serving

    async def run():
        before = _time.time_ns()
        async with farm(tmp_path, monkeypatch) as (_, old, __, ___, ____, _____):
            assert old.engine_epoch >= before
            stale = old.engine_epoch            # the epoch an abandoned cancel of the old incarnation targets
        async with farm(tmp_path, monkeypatch) as (_, new, __, ___, ____, _____):
            assert new.engine_epoch > stale     # restart: every new admission epoch is later
            engine = object.__new__(serving.Engine.func_or_class)
            blocker = asyncio.Event()
            request = asyncio.get_running_loop().create_task(blocker.wait())
            engine.pending, engine.key = {request: new.engine_epoch}, 'engine-0'
            # The engine fences by epoch: the stale cancel spares the new incarnation's request...
            assert await engine.cancel_inflight(stale) == {'key': 'engine-0', 'cancelled': 0}
            assert not request.done()
            # ...and a current cancel still reaches it.
            assert await engine.cancel_inflight(new.engine_epoch) == {'key': 'engine-0', 'cancelled': 1}
    asyncio.run(run())
