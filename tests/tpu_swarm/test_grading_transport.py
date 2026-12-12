"""Client-side grading transport: local + farm pools, retries, first-result-wins."""
import asyncio
import hashlib
import json
import re
import threading
import time

import httpx
import pytest

from tpu.science import grading_transport as gt

FAMILIES = {'math': {'slots_per_host': 2, 'cpus': 2, 'memory_gib': 4}}


class GradingFarm:
    """Fake farm grading endpoints keyed by host; each host has its own registry."""

    def __init__(self, capacity=4):
        self.capacity = capacity
        self.entries = {}
        self.down = set()
        self.submits = []
        self.busy = set()
        self.cancels = []
        self.outcomes = {}  # host -> callable(request_id) -> view dict
        self.batch_polls = 0
        self.mismatch = set()  # hosts whose graders differ from the client's
        self.retry_after = 0.01
        self.latency = 0.0  # seconds per HTTP round trip
        self.refusals = []  # (host, time) of every 429

    async def __call__(self, request):
        await asyncio.sleep(self.latency)  # A real HTTP round trip yields to the loop.
        host, path = request.url.host, request.url.path
        if host in self.down:
            raise httpx.ConnectError('offline', request=request)
        assert request.headers['X-Lease-ID'] == f'token-{host}'
        if path == '/skyrl/v1/grading/capacity':
            return httpx.Response(200, json={'ready': True, 'hosts': 1, 'families': {
                'math': dict(FAMILIES['math'], total=self.capacity, running=0, queued=0)}})
        if path == '/skyrl/v1/grading/submit':
            body = json.loads(request.content)
            if not re.fullmatch(r'[0-9a-f]{32}', body['request_id']):
                return httpx.Response(400, json={'detail': 'request_id must be a 32-character hex id'})
            if host in self.mismatch:
                return httpx.Response(409, json={'detail': 'grader version mismatch: request x, farm y'})
            if host in self.busy:
                self.refusals.append((host, time.monotonic()))
                return httpx.Response(429, json={'detail': 'busy', 'retry_after': self.retry_after})
            self.submits.append((host, body['request_id']))
            self.entries[(host, body['request_id'])] = body
            return httpx.Response(202, json={'request_id': body['request_id'], 'state': 'queued'})
        if path == '/skyrl/v1/grading/results':
            self.batch_polls += 1
            views = {}
            for request_id in json.loads(request.content)['ids']:
                if (host, request_id) not in self.entries:
                    views[request_id] = None
                    continue
                outcome = self.outcomes.get(host)
                views[request_id] = outcome(request_id) if outcome else {'request_id': request_id, 'state': 'running'}
            return httpx.Response(200, json={'views': views})
        if path.startswith('/skyrl/v1/grading/result/'):
            request_id = path.rsplit('/', 1)[1]
            if (host, request_id) not in self.entries:
                return httpx.Response(404, json={'detail': 'unknown'})
            outcome = self.outcomes.get(host)
            view = outcome(request_id) if outcome else {'request_id': request_id, 'state': 'running'}
            return httpx.Response(200, json=view)
        if path.startswith('/skyrl/v1/grading/cancel/'):
            self.cancels.append((host, path.rsplit('/', 1)[1]))
            return httpx.Response(200, json={'state': 'cancelled'})
        raise AssertionError(path)


def retry_id(request_id, attempt):
    return hashlib.sha256(f'{request_id}:{attempt}'.encode()).hexdigest()[:32]


def done(result):
    return lambda request_id: {'request_id': request_id, 'state': 'done', 'result': result, 'error': None}


def failed(detail):
    return lambda request_id: {'request_id': request_id, 'state': 'failed', 'result': None,
                               'error': {'class': 'infrastructure', 'detail': detail}}


class FakeLocal(gt.LocalRayPool):
    def __init__(self, capacity, outcome):
        super().__init__(FAMILIES, capacity)
        self.outcome = outcome
        self.calls = []

    def dispatch(self, request):
        self.calls.append(request.request_id)
        future = asyncio.get_running_loop().create_future()
        outcome = self.outcome
        asyncio.get_running_loop().call_soon(lambda: future.done() or (
            future.set_exception(outcome) if isinstance(outcome, Exception) else future.set_result(outcome)))
        return future


def make_transport(farm, farms, *, local=None, loop=None, refresh_seconds=.05, paused=(), **kwargs):
    """``farms`` is a live list: mutate it to change what the fake ingress lists.

    ``paused`` is a live set of hosts the ingress lists as ineligible (a health pause)."""
    async def route(request):
        if request.url.host == 'head':
            assert request.url.path == '/skyrl/v1/grading/farms'
            return httpx.Response(200, json={'instance': 'x', 'farms': [
                dict(farm_id=host, url=f'http://{host}', token=f'token-{host}', eligible=host not in paused, capacity=4)
                for host in farms]})
        return await farm(request)
    http = httpx.AsyncClient(transport=httpx.MockTransport(route))
    kwargs.setdefault('retry_jitter_s', 0)
    t = gt.GradingTransport(families=FAMILIES, local_capacity=0, farm_url='http://head', http=http,
                            loop=loop, long_poll_seconds=0, poll_seconds=.01, refresh_seconds=refresh_seconds, **kwargs)
    t.local = local
    t.reports = []
    t.report = lambda event, **fields: t.reports.append((event, fields))
    return t


def transport(farm, farms, **kwargs):
    return make_transport(farm, farms, loop=asyncio.get_running_loop(), **kwargs)


def request(**spec):
    return gt.GradingRequest(task='math', spec=dict(program_code='x', function_name='construct_function',
                                                   eval_timeout_seconds=1105, **spec), admission_timeout_s=1100)


def test_local_and_farm_pools_share_candidates_by_predicted_admission():
    async def run():
        farm = GradingFarm(capacity=4)
        farm.outcomes['a'] = done({'result': [1.0], 'error': None, 'metrics': {'admission_wait_seconds': 0}})
        farm.outcomes['b'] = done({'result': [2.0], 'error': None, 'metrics': {}})
        local = FakeLocal(2, {'result': [0.0], 'error': None, 'metrics': {}})
        t = transport(farm, ['a', 'b'], local=local)
        try:
            await t._ensure_started()
            assert t.directory.pools['a'].capacity_for('math') == 4
            results = await asyncio.gather(*(t.grade(request()) for _ in range(12)))
            assert len(results) == 12 and all('result' in r for r in results)
            pools = {f['pool'] for e, f in t.reports if e == 'grading_dispatched'}
            assert pools == {'local', 'a', 'b'}
            assert len(t.results) == 12 and local.running == 0
            assert all(p.running == 0 and p.queued == 0 for p in t.pools())
            assert any(e == 'grading_farms_changed' and sorted(f['added']) == ['a', 'b'] for e, f in t.reports)
        finally:
            await t.close()
    asyncio.run(run())


def test_farm_loss_mid_grade_reroutes_elsewhere_under_a_new_id_uncharged():
    async def run():
        farm = GradingFarm()
        farm.outcomes['b'] = done({'result': [2.0], 'error': None, 'metrics': {}})
        t = transport(farm, ['a', 'b'])
        try:
            await t._ensure_started()
            t.directory.pools['b'].unhealthy_until = time.monotonic() + .3  # 'a' first, then 'b'.
            req = request()
            task = asyncio.create_task(t.grade(req))
            for _ in range(50):
                if ('a', req.request_id) in farm.entries:
                    break
                await asyncio.sleep(.01)
            farm.down.add('a')
            result = await asyncio.wait_for(task, 10)
            assert result['result'] == [2.0]
            assert [h for h, _ in farm.submits] == ['a', 'b']
            assert farm.submits[0][1] == req.request_id and farm.submits[1][1] == retry_id(req.request_id, 1)
            # Request protocol: consecutive failed polls -> resubmitted elsewhere, not a charged retry.
            reroutes = [f for e, f in t.reports if e == 'grading_reroute']
            assert reroutes and reroutes[0]['pool'] == 'a' and reroutes[0]['kind'] == 'poll_miss'
            assert not any(e in ('grading_retry', 'grading_infra_failure') for e, _ in t.reports)
            assert not t.directory.pools['a'].healthy(time.monotonic())
        finally:
            await t.close()
    asyncio.run(run())


def test_first_result_wins_for_duplicate_ids_and_cancel_reaches_the_farm():
    async def run():
        farm = GradingFarm()
        farm.outcomes['a'] = done({'result': [1.0], 'error': None, 'metrics': {}})
        t = transport(farm, ['a'])
        try:
            req = request()
            first = await t.grade(req)
            again = await t.grade(gt.GradingRequest(task='math', spec=req.spec, request_id=req.request_id))
            assert first is again and len(farm.submits) == 1
            assert any(e == 'grading_duplicate_request' for e, _ in t.reports)
            # A cancelled in-flight grade is cancelled on the farm too.
            farm.outcomes['a'] = None
            slow = asyncio.create_task(t.grade(request()))
            for _ in range(50):
                if len(farm.submits) == 2:
                    break
                await asyncio.sleep(.01)
            slow.cancel()
            await asyncio.gather(slow, return_exceptions=True)
            assert farm.cancels == [('a', farm.submits[1][1])]
            assert t.directory.pools['a'].running == 0 and t.directory.pools['a'].queued == 0
        finally:
            await t.close()
    asyncio.run(run())


def test_candidate_failure_is_not_retried_and_infra_failure_escalates():
    async def run():
        farm = GradingFarm()
        farm.outcomes['a'] = done({'result': None, 'error': 'Process timed out after 1105 seconds', 'metrics': {}})
        t = transport(farm, ['a'], max_infra_retries=1)
        try:
            result = await t.grade(request())
            assert 'timed out' in result['error'] and not any(e == 'grading_retry' for e, _ in t.reports)
            farm.outcomes['a'] = failed('WorkerCrashedError: node lost')
            with pytest.raises(gt.GradingInfrastructureError) as info:
                await t.grade(gt.GradingRequest(task='math', spec=request().spec, deadline_s=2))
            assert getattr(info.value, 'abort_training_step') is True
            failures = [f for e, f in t.reports if e == 'grading_infra_failure']
            assert failures and failures[0]['attempts'] >= 1
            assert [f['attempt'] for e, f in t.reports if e == 'grading_retry'] == [1]
        finally:
            await t.close()
    asyncio.run(run())


def test_429_reschedules_without_counting_a_retry():
    async def run():
        farm = GradingFarm()
        farm.busy.add('a')
        farm.outcomes['a'] = done({'result': [1.0], 'error': None, 'metrics': {}})
        t = transport(farm, ['a'])
        try:
            task = asyncio.create_task(t.grade(request()))
            await asyncio.sleep(.05)
            # A refusal is not an ACK: the client waits and tries again; nothing was accepted on 'a'.
            assert not task.done() and not farm.submits
            assert any(e == 'grading_farm_busy' for e, _ in t.reports)
            farm.busy.discard('a')
            result = await asyncio.wait_for(task, 5)
            assert result['result'] == [1.0] and not any(e == 'grading_retry' for e, _ in t.reports)
        finally:
            await t.close()
    asyncio.run(run())


def test_no_pool_waits_without_deadline_then_uses_a_late_farm():
    async def run():
        farm = GradingFarm()
        farm.outcomes['late'] = done({'result': [3.0], 'error': None, 'metrics': {}})
        farms = []
        t = transport(farm, farms)
        try:
            task = asyncio.create_task(t.grade(request()))
            await asyncio.sleep(.3)
            assert not task.done() and any(e == 'grading_no_pool' for e, _ in t.reports)
            farms.append('late')
            result = await asyncio.wait_for(task, 10)
            assert result['result'] == [3.0]
        finally:
            await t.close()
    asyncio.run(run())


def test_lease_loss_retires_pool_and_refresh_replaces_it():
    async def run():
        farm = GradingFarm()
        farms = ['a']
        t = transport(farm, farms, refresh_seconds=.02)
        try:
            await t._ensure_started()
            assert set(t.directory.pools) == {'a'}
            farms.clear()
            for _ in range(50):
                await asyncio.sleep(.02)
                if 'a' not in t.directory.pools:
                    break
            assert 'a' not in t.directory.pools
            farms.append('a')
            for _ in range(50):
                await asyncio.sleep(.02)
                if 'a' in t.directory.pools:
                    break
            assert t.directory.pools['a'].healthy(time.monotonic())
            assert any(e == 'grading_farms_changed' and f['removed'] == ['a'] for e, f in t.reports)
        finally:
            await t.close()
    asyncio.run(run())


def test_grade_sync_from_worker_threads_uses_the_background_loop():
    farm = GradingFarm()
    farm.outcomes['a'] = done({'result': [4.0], 'error': None, 'metrics': {}})
    t = make_transport(farm, ['a'])
    results = []

    def worker():
        results.append(t.grade_sync(request(), timeout=10))
    threads = [threading.Thread(target=worker) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(15)
    assert [r['result'] for r in results] == [[4.0]] * 3
    asyncio.run_coroutine_threadsafe(t.close(), t.loop).result(5)
    shutdown(t)


def shutdown(t):
    t.loop.call_soon_threadsafe(t.loop.stop)
    t.thread.join(5)
    t.loop.close()


def test_from_environment_reads_launcher_settings(monkeypatch):
    monkeypatch.setenv('SKYRL_GRADING_FAMILIES', json.dumps(FAMILIES))
    monkeypatch.setenv('SKYRL_GRADING_LOCAL_SLOTS', '8')
    monkeypatch.setenv('SKYRL_GRADING_URL', 'http://head:24800')
    monkeypatch.setenv('SKYRL_GRADING_MAX_INFRA_RETRIES', '2')
    monkeypatch.setenv('SKYRL_GRADING_LOCAL_SYSTEMD', '0')
    monkeypatch.setenv('SCIENCE_WORKER_ROOT', '/code')
    t = gt.GradingTransport.from_environment()
    try:
        assert t.local.capacity == 8 and t.local.root == '/code' and t.local.systemd is False
        assert t.farm_url == 'http://head:24800' and t.max_infra_retries == 2
    finally:
        shutdown(t)


def test_is_infrastructure_classification():
    assert gt.is_infrastructure(httpx.ConnectError('x'))
    assert gt.is_infrastructure(RuntimeError('Routing grader infrastructure failed: y'))
    assert gt.is_infrastructure(TimeoutError('admission timed out'))
    assert not gt.is_infrastructure(ValueError('bad candidate'))


def test_farm_requests_queue_for_a_connection_instead_of_failing():
    # ~1000 grades in flight each hold a long poll; a full pool must queue.
    from tpu.science import grading_transport as gt
    timeout = gt.wait_for_connection(50)
    assert timeout.pool is None and timeout.read == 50 and timeout.connect == 50
    assert gt.FARM_CONNECTIONS >= 256


def test_health_pause_keeps_in_flight_grades_and_a_retry_is_not_answered_by_a_cancelled_id(monkeypatch):
    # The test clears the farm's unhealthy mark by writing unhealthy_until directly, which no wake-up sees, so the parked
    # retry re-checks at its safety-net timeout: keep that short so the 10 s wait below is never at the edge.
    monkeypatch.setattr(gt, 'SLOT_WAIT_S', (0.2, 0.4))

    async def run():
        farm = GradingFarm()
        paused = set()
        t = transport(farm, ['a'], paused=paused, refresh_seconds=.02)
        try:
            # A brief ineligibility (health pause) must not fail grades the farm is running.
            farm.outcomes['a'] = None
            task = asyncio.create_task(t.grade(request()))
            for _ in range(50):
                if farm.submits:
                    break
                await asyncio.sleep(.01)
            paused.add('a')
            await asyncio.sleep(.2)
            paused.discard('a')
            farm.outcomes['a'] = done({'result': [1.0], 'error': None, 'metrics': {}})
            assert (await asyncio.wait_for(task, 5))['result'] == [1.0]
            assert not any(e == 'grading_retry' for e, _ in t.reports) and not farm.cancels

            # The farm keeps a cancelled id as cancelled; the retry submits a fresh id and succeeds.
            req = request()
            farm.outcomes['a'] = lambda rid: ({'request_id': rid, 'state': 'cancelled', 'result': None,
                                               'error': {'class': 'cancelled', 'detail': 'cancelled'}}
                                              if rid == req.request_id else
                                              {'request_id': rid, 'state': 'done', 'error': None,
                                               'result': {'result': [2.0], 'error': None, 'metrics': {}}})
            task = asyncio.create_task(t.grade(req))
            for _ in range(200):
                if any(e == 'grading_retry' for e, _ in t.reports):
                    break
                await asyncio.sleep(.01)
            t.directory.pools['a'].unhealthy_until = 0
            assert (await asyncio.wait_for(task, 10))['result'] == [2.0]
            assert [rid for _, rid in farm.submits[-2:]] == [req.request_id, retry_id(req.request_id, 1)]
            assert farm.cancels == [('a', req.request_id)]
        finally:
            await t.close()
    asyncio.run(run())


def test_waiting_grades_do_not_flood_a_failing_farm_directory():
    async def run():
        calls = []

        async def route(request):
            calls.append(request.url.path)
            raise httpx.ConnectTimeout('ingress busy', request=request)
        http = httpx.AsyncClient(transport=httpx.MockTransport(route))
        t = gt.GradingTransport(families=FAMILIES, local_capacity=0, farm_url='http://head', http=http,
                                loop=asyncio.get_running_loop(), long_poll_seconds=0, poll_seconds=.01,
                                refresh_seconds=3600)
        t.report = lambda event, **fields: None
        try:
            waiters = [asyncio.create_task(t.grade(request())) for _ in range(200)]
            await asyncio.sleep(2.5)
            # One refresh at start plus at most one per 5 s window, not one per waiter per second.
            assert len(calls) <= 3, len(calls)
            for task in waiters:
                task.cancel()
            await asyncio.gather(*waiters, return_exceptions=True)
        finally:
            await t.close()
    asyncio.run(run())


def test_a_farm_never_sees_more_than_the_http_concurrency_cap(monkeypatch):
    monkeypatch.setattr(gt, 'FARM_HTTP_CONCURRENCY', 3)
    async def run():
        farm = GradingFarm(capacity=64)
        open_now = [0]
        peak = [0]
        inner = farm.__call__

        async def counting(request):
            open_now[0] += 1
            peak[0] = max(peak[0], open_now[0])
            try:
                await asyncio.sleep(0.01)
                return await inner(request)
            finally:
                open_now[0] -= 1
        farm.outcomes['a'] = done({'result': [1.0], 'error': None, 'metrics': {}})
        t = transport(counting, ['a'])
        try:
            results = await asyncio.wait_for(asyncio.gather(*(t.grade(request()) for _ in range(20))), 20)
            assert len(results) == 20
            assert peak[0] <= 3 + 1  # +1: the directory's own farm-list request is not a farm call
        finally:
            await t.close()
    asyncio.run(run())



def test_legacy_infrastructure_zero_retried_not_published():
    async def run():
        farm=GradingFarm()
        farm.outcomes['good']=done({'reward':0.5,'correctness':1,'metrics':{}})
        local=FakeLocal(2,{'reward':0,'correctness':0,'msg':"FileNotFoundError: '/bad/.science/candidate-venv/bin/python'",'metrics':{}})
        t=transport(farm,['good'],local=local)
        try:
            r=request();result=await t.grade(r)
            assert result['reward']==0.5
            assert t.results[r.request_id]['correctness']==1
            assert any(e=='grading_retry' for e,_ in t.reports)
            assert local.calls==[r.request_id]
        finally:await t.close()
    asyncio.run(run())


def test_always_full_farms_see_a_bounded_submission_rate():
    """Many waiting grades never rush a full farm together: about one probe per farm per retry_after."""
    async def run():
        farm = GradingFarm()
        farm.retry_after = 0.2
        farm.latency = 0.02  # a 429 takes a round trip, as through a tunnel
        hosts = ['a', 'b', 'c']
        farm.busy.update(hosts)
        t = transport(farm, hosts, max_infra_retries=0)
        try:
            waiters = [asyncio.create_task(t.grade(request())) for _ in range(300)]
            # Before the first 429 is back each grade may try a farm once; let that first wave pass.
            await asyncio.sleep(1.5)
            before = len(farm.refusals)
            await asyncio.sleep(2.0)
            # Then each farm takes one submission per (jittered) retry_after, not one per waiting grade
            # (the old client sent every waiting grade each time a farm's retry_after ran out: ~600 here).
            settled = len(farm.refusals) - before
            assert settled <= len(hosts) * (2.0 / farm.retry_after + 2), settled
            assert not any(task.done() for task in waiters)
            # A busy refusal is never a charged infrastructure retry (the cap here is 0).
            assert not any(e in ('grading_retry', 'grading_infra_failure') for e, _ in t.reports)
            for task in waiters:
                task.cancel()
            await asyncio.gather(*waiters, return_exceptions=True)
        finally:
            await t.close()
    asyncio.run(run())


def test_grades_flow_to_a_farm_with_room_while_another_stays_full():
    async def run():
        farm = GradingFarm()
        farm.retry_after = 0.2
        farm.busy.add('full')
        farm.outcomes['room'] = done({'result': [1.0], 'error': None, 'metrics': {}})
        t = transport(farm, ['full', 'room'], max_infra_retries=0)
        try:
            results = await asyncio.wait_for(asyncio.gather(*(t.grade(request()) for _ in range(100))), 20)
            assert all(r['result'] == [1.0] for r in results)
            assert {host for host, _ in farm.submits} == {'room'} and len(farm.submits) == 100
            assert len(farm.refusals) <= 100 + 20, len(farm.refusals)
        finally:
            await t.close()
    asyncio.run(run())


def test_a_full_farm_takes_every_waiting_grade_once_it_has_room():
    async def run():
        farm = GradingFarm()
        farm.retry_after = 0.05
        farm.busy.add('a')
        farm.outcomes['a'] = done({'result': [2.0], 'error': None, 'metrics': {}})
        t = transport(farm, ['a'], max_infra_retries=0)
        try:
            waiters = [asyncio.create_task(t.grade(request())) for _ in range(200)]
            await asyncio.sleep(1.0)
            farm.busy.discard('a')
            results = await asyncio.wait_for(asyncio.gather(*waiters), 20)
            assert all(r['result'] == [2.0] for r in results) and len(farm.submits) == 200
            # One probe at a time while full, then each ACK widens the window again.
            assert t.directory.pools['a'].window > 1
            assert not any(e in ('grading_retry', 'grading_infra_failure') for e, _ in t.reports)
        finally:
            await t.close()
    asyncio.run(run())


class HeldLocal(gt.LocalRayPool):
    """A local pool whose grades finish only when the test releases them."""

    def __init__(self, capacity):
        super().__init__(FAMILIES, capacity)
        self.calls, self.futures = [], []

    def dispatch(self, request):
        self.calls.append(request.request_id)
        self.futures.append(asyncio.get_running_loop().create_future())
        return self.futures[-1]

    def release(self, value=0.0):
        for future in self.futures:
            if not future.done():
                future.set_result({'result': [value], 'error': None, 'metrics': {}})


async def until(condition, seconds=5):
    for _ in range(int(seconds / .01)):
        if condition():
            return
        await asyncio.sleep(.01)
    raise AssertionError('condition not reached')


@pytest.mark.parametrize('frees', ['local', 'farm'])
def test_busy_local_and_full_farms_wait_for_the_first_pool_that_frees(frees):
    async def run():
        farm = GradingFarm()
        farm.busy.add('a')
        farm.outcomes['a'] = done({'result': [2.0], 'error': None, 'metrics': {}})
        local = HeldLocal(1)
        t = transport(farm, ['a'], local=local, max_infra_retries=0)
        try:
            first = asyncio.create_task(t.grade(request()))
            await until(lambda: local.running == 1)
            waiting = asyncio.create_task(t.grade(request()))
            await asyncio.sleep(1.5)
            # Never queued on the busy local pool, and no tight probe loop on the full farm.
            assert not waiting.done() and len(local.calls) == 1 and local.queued == 0
            assert any(e == 'grading_no_pool' for e, _ in t.reports) and len(farm.refusals) <= 4
            if frees == 'local':
                local.release()
                # The freed slot goes straight to the parked request (no 1 s poll in between), so the local pool
                # is busy again at once; the next line checks that the waiting request took it.
                assert (await first)['result'] == [0.0]
                await until(lambda: len(local.calls) == 2)
                local.release(1.0)
                assert (await asyncio.wait_for(waiting, 5))['result'] == [1.0] and not farm.submits
            else:
                farm.busy.discard('a')
                assert (await asyncio.wait_for(waiting, 5))['result'] == [2.0]
                assert len(local.calls) == 1 and len(farm.submits) == 1
                local.release()
                await first
            assert all(p.running == 0 and p.queued == 0 for p in t.pools())
        finally:
            await t.close()
    asyncio.run(run())


def test_a_free_local_slot_is_chosen_before_farms_with_room():
    async def run():
        farm = GradingFarm()
        local = HeldLocal(2)
        t = transport(farm, ['a', 'b'], local=local)
        try:
            tasks = [asyncio.create_task(t.grade(request())) for _ in range(2)]
            await until(lambda: local.running == 2)
            assert not farm.submits and len(local.calls) == 2
            local.release()
            assert all(r['result'] == [0.0] for r in await asyncio.gather(*tasks))
        finally:
            await t.close()
    asyncio.run(run())


def test_busy_local_sends_new_grades_to_farms_with_room():
    async def run():
        farm = GradingFarm(capacity=4)
        for host in ('a', 'b'):
            farm.outcomes[host] = done({'result': [2.0], 'error': None, 'metrics': {}})
        local = HeldLocal(1)
        t = transport(farm, ['a', 'b'], local=local)
        try:
            held = asyncio.create_task(t.grade(request()))
            await until(lambda: local.running == 1)
            results = await asyncio.wait_for(asyncio.gather(*(t.grade(request()) for _ in range(6))), 5)
            assert all(r['result'] == [2.0] for r in results)
            assert len(local.calls) == 1 and {host for host, _ in farm.submits} == {'a', 'b'}
            assert not any(e == 'grading_no_pool' for e, _ in t.reports)
            local.release()
            await held
        finally:
            await t.close()
    asyncio.run(run())


def test_disk_full_case_result_retries_on_another_farm_and_benches_the_farm():
    # 2026-12-11: routing cases that hit ENOSPC on a full qfarm disk came back as correctness 0 and were scored.
    async def run():
        farm = GradingFarm()
        full = {'reward': 0.0, 'correctness': 0.0, 'raw_score': 0.0, 'metrics': {},
                'msg': "Error: [('/a/router-target/x.d', '/b/x.d', \"[Errno 28] No space left on device: '/a/x.d'\")]"}
        good = {'reward': 0.0, 'correctness': 1.0, 'raw_score': 0.0, 'metrics': {}, 'msg': 'ok'}
        farm.outcomes['a'] = done(full)
        farm.outcomes['b'] = done(good)
        t = transport(farm, ['a', 'b'], max_infra_retries=2)
        try:
            result = await t.grade(request())
            assert result['correctness'] == 1.0
            retries = [f for e, f in t.reports if e == 'grading_retry']
            assert retries and 'disk full' in retries[0]['reason'] and retries[0]['from_pool'].endswith('a')
            bench = {p.name: p.unhealthy_until - time.monotonic() for p in t.pools()}
            assert max(bench.values()) > gt.DISK_FULL_BACKOFF_S - 60
        finally:
            await t.close()
    asyncio.run(run())


def test_disk_full_markers_only_on_failed_results():
    assert gt.disk_full_result({'correctness': 0.0, 'msg': 'RuntimeError: isolated process exited 101: No space left on device'})
    assert not gt.disk_full_result({'correctness': 0.0, 'msg': 'RuntimeError: isolated process exited 101: error[E0425]'})
    assert not gt.disk_full_result({'correctness': 1, 'msg': 'No space left on device'})
