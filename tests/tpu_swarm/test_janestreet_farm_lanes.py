"""Jane Street farm grading admits and dispatches per episode (lane), not against the family's 4 generic slots.

Every chip of a JS farm host serves one practice episode (Ray token grading_janestreet_<episode>, 1 per host), so
a grade for p997 can only run on the host's p997 chip. Admitting against the family slots let a host fill with
one episode (3 grades waiting in Ray for its single chip) while its other chips idled and grades for their
episodes were refused 429 (JS v2 run, 2026-12-11)."""
import asyncio

import pytest
from types import SimpleNamespace
import uuid

from tpu.swarm.ray_train.config import Grading, JANESTREET_CPUS, JANESTREET_GIB, JANESTREET_SLOTS
from tpu.swarm.ray_train.grading_service import GradingService, LANE_RETRY_AFTER_S

OPEN = dict(lease_id=None, owner_run='trained', token='t')
LEASED = dict(lease_id='lease-1', owner_run='trained')
FAMILIES = {'janestreet': dict(slots_per_host=JANESTREET_SLOTS, cpus=JANESTREET_CPUS, memory_gib=JANESTREET_GIB)}
EPISODES = ('p997', 'p1097', 'p1197', 'p1297')


@pytest.fixture(autouse=True)
def four_episode_host(monkeypatch):
    """These lane tests use the v2/v3 host layout (one chip per practice episode); v4's per-host map is tested
    below with its own layouts."""
    monkeypatch.setenv('JANESTREET_CHIP_WINDOWS', ','.join(EPISODES))


def service(hosts=1):
    config = SimpleNamespace(grading=Grading(), grading_families=FAMILIES, accelerator='tpu-v6e-128', run_id='f')
    grading = GradingService(config, [f'10.0.0.{i}' for i in range(1, hosts + 1)], warmup=False)
    grading.ready = True
    futures = []

    def dispatch(task, spec):
        future = asyncio.get_running_loop().create_future()
        future.window = spec['window']
        futures.append(future)
        return future
    grading.dispatch, grading.cancel_ref = dispatch, lambda ref: ref.cancel()
    return grading, futures


def body(grading, window, run='trained'):
    return dict(request_id=uuid.uuid4().hex, task='janestreet', owner_run=run,
                spec=dict(source='x', window=window, family_sha256=grading.janestreet_sha256()))


async def settle():
    for _ in range(5):
        await asyncio.sleep(0)


def running_by_episode(futures):
    return sorted(f.window for f in futures if not f.done())


def test_one_episode_cannot_fill_a_host_and_shut_out_the_others():
    async def run():
        grading, futures = service()
        statuses = [(await grading.submit(OPEN, body(grading, 'p997')))[0] for _ in range(6)]
        # One running on the p997 chip + one queued behind it; the rest are refused quickly (not 5-10 s).
        assert statuses == [202, 202, 429, 429, 429, 429]
        status, view = await grading.submit(OPEN, body(grading, 'p997'))
        assert status == 429 and view['retry_after'] == LANE_RETRY_AFTER_S and view['lane'] == 'p997'
        assert view['lane_load'] == dict(total=1, running=1, queued=1, open_limit=2)
        await settle()
        assert running_by_episode(futures) == ['p997']  # never 4 p997 grades holding the family's slots
        # The other chips' episodes are admitted and start at once.
        for episode in EPISODES[1:]:
            assert (await grading.submit(OPEN, body(grading, episode)))[0] == 202
        await settle()
        assert running_by_episode(futures) == sorted(EPISODES)
        await grading.close()
    asyncio.run(run())


def test_a_queued_grade_waits_for_its_own_chip_not_behind_another_episode():
    async def run():
        grading, futures = service()
        for episode in ('p997', 'p997', 'p1197'):
            assert (await grading.submit(OPEN, body(grading, episode)))[0] == 202
        await settle()
        # The second p997 waits for the p997 chip; the p1197 grade behind it in FIFO order is not blocked.
        assert running_by_episode(futures) == ['p1197', 'p997']
        assert grading.capacity(None)['families']['janestreet']['lanes']['p997'] == dict(
            total=1, running=1, queued=1, open_limit=2)
        next(f for f in futures if f.window == 'p1197').set_result({'correctness': 1, 'metrics': {}})
        await settle()
        assert running_by_episode(futures) == ['p997']  # p1197's free chip does not take the p997 grade
        futures[0].set_result({'correctness': 1, 'metrics': {}})
        await settle()
        assert running_by_episode(futures) == ['p997'] and len(futures) == 3  # the queued p997 got its chip
        await grading.close()
    asyncio.run(run())


def test_runs_round_robin_within_free_lanes():
    async def run():
        grading, futures = service()
        for window, owner in (('p997', 'a'), ('p997', 'a'), ('p997', 'b'), ('p1097', 'b')):
            identity = dict(OPEN, owner_run=owner, token=owner)
            await grading.submit(identity, body(grading, window, run=owner))
        await settle()
        # Run b's p997 is refused (lane full: a holds 1 running + 1 queued); its p1097 still runs.
        assert running_by_episode(futures) == ['p1097', 'p997']
        await grading.close()
    asyncio.run(run())


def test_leased_queue_factor_and_hosts_scale_each_lane():
    async def run():
        grading, futures = service(hosts=2)
        statuses = [(await grading.submit(LEASED, body(grading, 'p1297')))[0] for _ in range(5)]
        assert statuses == [202] * 4 + [429]  # 2 hosts x 1 chip x queue_factor 2
        await settle()
        assert running_by_episode(futures) == ['p1297', 'p1297']
        lanes = grading.capacity(None)['families']['janestreet']['lanes']
        assert sorted(lanes) == sorted(EPISODES) and lanes['p997']['total'] == 2
        await grading.close()
    asyncio.run(run())


def test_other_families_are_not_laned():
    config = SimpleNamespace(grading=Grading(), grading_families={'kakeya': dict(slots_per_host=4, cpus=1, memory_gib=1)},
                             accelerator='tpu', run_id='f')
    grading = GradingService.__new__(GradingService)
    grading.families, grading.ips = config.grading_families, ['h']
    assert grading.lane('kakeya', dict(window='p997')) is None and grading.lanes('kakeya') == {}
    assert grading.lanes('janestreet') == {e: 1 for e in EPISODES}


def test_v4_host_without_the_validation_chip_refuses_it_with_429_so_the_client_moves_on(monkeypatch):
    """v4 per-host map: a practice episode this host has no chip for is admitted to an empty lane -> 429 with a short
    retry_after (the transport then tries another farm), never 400 (which would fail the candidate)."""
    monkeypatch.setenv('JANESTREET_CHIP_WINDOWS', 'p1097,p1097,p1197,p1197')     # an even v4 host

    async def run():
        grading, futures = service()
        status, view = await grading.submit(OPEN, body(grading, 'p1297'))
        assert status == 429 and view['lane'] == 'p1297' and view['retry_after'] == LANE_RETRY_AFTER_S
        assert view['lane_load']['total'] == 0
        assert grading.lanes('janestreet') == {'p1097': 2, 'p1197': 2}
        statuses = [(await grading.submit(OPEN, body(grading, 'p1097')))[0] for _ in range(4)]
        assert statuses == [202, 202, 202, 429]  # two p1097 chips x open queue factor 1.5
        await settle()
        assert running_by_episode(futures) == ['p1097', 'p1097']
        status, _ = await grading.submit(OPEN, body(grading, 'search'))
        assert status == 400                    # not a practice episode at all: a bad request
        await grading.close()
    asyncio.run(run())


def test_v4_validation_host_serves_p1297_on_one_chip(monkeypatch):
    from tpu.science.janestreet import settings as S
    monkeypatch.delenv('JANESTREET_CHIP_WINDOWS')
    monkeypatch.setenv('JANESTREET_HOST_INDEX', '7')
    assert S.chip_windows() == ('p1297', 'p1197', 'p1097', 'p1197')

    async def run():
        grading, futures = service()
        assert grading.lanes('janestreet') == {'p1297': 1, 'p1197': 2, 'p1097': 1}
        assert (await grading.submit(OPEN, body(grading, 'p1297')))[0] == 202
        await settle()
        assert running_by_episode(futures) == ['p1297']
        await grading.close()
    asyncio.run(run())


def test_validation_diagnostics_flag_reaches_grade_py(monkeypatch):
    """12-13 bug: validate_janestreet rebuilt the spec without 'diagnostics', so v4 validation grades ran plain. The
    flag must survive admission and reach grade.grade_janestreet's spec (which puts it in the worker request)."""
    monkeypatch.setenv('JANESTREET_CHIP_WINDOWS', 'p1297,p1097,p1197,p1097')
    service = GradingService.__new__(GradingService)
    assert service.validate_janestreet(dict(source='x', window='p1297', diagnostics=True))['diagnostics'] is True
    assert service.validate_janestreet(dict(source='x', window='p1097'))['diagnostics'] is False
    import pytest as _pt
    with _pt.raises(ValueError, match='diagnostics'):
        service.validate_janestreet(dict(source='x', window='p1297', diagnostics='yes'))
    from tpu.science.janestreet import grade as G
    sent = []

    class Remote:
        def options(self, **kw):
            return SimpleNamespace(remote=lambda spec, *a, **k: sent.append(spec) or 'ref')
    monkeypatch.setattr(G, 'grade_janestreet', Remote())
    service.families, service.worker_root = {}, '/tmp'

    async def run():
        grading, futures = service_with_dispatch(monkeypatch)
        status, _ = await grading.submit(OPEN, dict(body(grading, 'p1297'), spec=dict(source='x', window='p1297',
                                         diagnostics=True, family_sha256=grading.janestreet_sha256())))
        await settle()
        assert status == 202 and futures and futures[0].spec.get('diagnostics') is True
        await grading.close()
    asyncio.run(run())


def service_with_dispatch(monkeypatch):
    grading, futures = service()

    def dispatch(task, spec):
        future = asyncio.get_running_loop().create_future()
        future.window, future.spec = spec['window'], spec
        futures.append(future)
        return future
    grading.dispatch = dispatch
    return grading, futures
