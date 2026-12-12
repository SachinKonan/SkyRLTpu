"""Requests waiting for a grading slot park and are woken by slot events instead of polling every second.

Reproduces the 2026-12-10 qubit client load: tens of thousands of case requests against farms that refuse when full,
so most requests wait in GradingTransport._choose. The old loop woke every waiting request once a second and scanned
every pool (~30k wake-ups/s on a real client, ~100% CPU). Parked requests are woken one per freed slot / ACK, all at a
directory change, and by a jittered timeout only as a safety net; none may be stranded.
"""
import asyncio
import random
import resource
import time

import tpu.science.grading_transport as gt
from tpu.science.grading_transport import GradingRequest, GradingTransport, Pool
from tpu.swarm.ray_train.request_protocol import Refused


class FakeFarm(Pool):
    """Takes `limit` requests at once (slots + queue) and answers 'full' beyond that, like a farm's 429."""
    kind = 'farm'

    def __init__(self, name, limit, seconds, refuse_until=0.0, retry_after=0.05):
        super().__init__(name, limit)
        self.limit, self.seconds, self.refuse_until, self.accepted = limit, seconds, refuse_until, 0
        self.retry_after = retry_after

    async def run(self, request, on_started, attempt=0, alternative=lambda: True, report=None, resume=None):
        if self.accepted >= self.limit or time.monotonic() < self.refuse_until:
            raise Refused(f'{self.name} full', retry_after=self.retry_after)
        self.accepted += 1
        on_started(self, None)
        try:
            await asyncio.sleep(self.seconds)
        finally:
            self.accepted -= 1
        return dict(correctness=1, reward=1.0, raw_score=1.0, msg='', metrics={})


POLL_S = 1.0     # the pre-fix poll interval (scaled down with everything else in the comparison test)


async def _polling_choose(self, request, attempts=0):
    """The pre-fix _choose: re-check every pool once per POLL_S."""
    while True:
        pool = self.scheduler.choose(self.pools(), time.monotonic(), request.task)
        if pool is not None:
            return pool
        await asyncio.sleep(POLL_S)


def _run(n, farms, polling=False, timeout=180):
    transport = GradingTransport(families={}, local_capacity=0, retry_jitter_s=0, max_infra_retries=3)
    transport.pools = lambda: farms
    if polling:
        transport._choose = _polling_choose.__get__(transport)
    calls = [0]
    choose = transport.scheduler.choose

    def counted(*args, **kwargs):
        calls[0] += 1
        return choose(*args, **kwargs)
    transport.scheduler.choose = counted
    usage = resource.getrusage(resource.RUSAGE_SELF)
    cpu0, t0 = usage.ru_utime + usage.ru_stime, time.monotonic()
    futures = [transport.submit(GradingRequest(task='routing', spec={})) for _ in range(n)]
    results = [f.result(timeout=timeout) for f in futures]
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return dict(wall=time.monotonic() - t0, cpu=usage.ru_utime + usage.ru_stime - cpu0, choose_calls=calls[0],
                completed=sum(r['correctness'] == 1 for r in results), parked_left=len(transport._slot_waiters))


def _farms(count=10, limit=80, seconds=0.05, refuse_until=0.0, retry_after=0.05):
    return [FakeFarm(f'farm-{i:02d}', limit, seconds, refuse_until, retry_after) for i in range(count)]


def test_twenty_thousand_waiting_requests_complete_without_polling():
    random.seed(0)
    n = 20_000
    stats = _run(n, _farms())
    ideal = n * 0.05 / (10 * 80)                       # 1.25 s if every slot were refilled instantly
    print('parked, 20k requests:', {k: round(v, 2) if isinstance(v, float) else v for k, v in stats.items()},
          f'ideal {ideal:.2f} s')
    assert stats['completed'] == n                      # nobody stranded
    assert stats['wall'] < 6 * ideal                    # freed slots are refilled at once, not on the next poll
    assert stats['choose_calls'] < 6 * n                # a few passes per request, not one per second per request


def test_waiting_costs_far_less_than_one_second_polling(monkeypatch):
    # The pathology is the cost of WAITING: on real farms a request waits minutes for a slot, and the old loop scanned
    # every pool for every waiting request once a second. Here every farm refuses for 2 s so all 2,000 requests wait,
    # then everything drains. Times are scaled 10x down together (old poll 0.1 s, new safety-net wait 0.5-1.0 s) so
    # the old loop stays below CPU saturation and the two can be compared.
    monkeypatch.setattr(gt, 'SLOT_WAIT_S', (0.5, 1.0))
    monkeypatch.setitem(globals(), 'POLL_S', 0.1)
    random.seed(0)
    n = 2_000
    # 70 farms like the qubit list (12 requests each), so each scheduler pass costs what it costs on a real client.
    # A farm's 'full' asks for ~5 s: 0.5 s at this scale.
    old = _run(n, _farms(70, 12, seconds=0.2, refuse_until=time.monotonic() + 2.0, retry_after=0.5), polling=True)
    new = _run(n, _farms(70, 12, seconds=0.2, refuse_until=time.monotonic() + 2.0, retry_after=0.5))
    print('2k waiting 2 s  polling:', {k: round(v, 2) for k, v in old.items()},
          '\n                parked:', {k: round(v, 2) for k, v in new.items()})
    assert old['completed'] == new['completed'] == n and new['parked_left'] == 0
    assert new['choose_calls'] < old['choose_calls'] / 3
    # Scheduler passes are the polling cost (on a real client with ~30k waiting requests they dominated the loop);
    # here per-request submit/refusal work is a large share of the CPU, so CPU only has to drop, and dispatch
    # latency (wall time) must not get worse.
    assert new['cpu'] < old['cpu']
    assert new['wall'] <= old['wall'] * 1.1


def test_recovery_by_time_alone_strands_nothing(monkeypatch):
    # Every farm refuses for the first second and nothing completes meanwhile, so no slot event ever wakes the
    # parked requests: only the timeout safety net can, and every request must still finish.
    monkeypatch.setattr(gt, 'SLOT_WAIT_S', (0.2, 0.4))
    random.seed(0)
    n = 2_000
    stats = _run(n, _farms(refuse_until=time.monotonic() + 1.0), timeout=60)
    print('time-only recovery:', {k: round(v, 2) if isinstance(v, float) else v for k, v in stats.items()})
    assert stats['completed'] == n
    assert stats['parked_left'] == 0


def test_open_directory_change_wakes_parked_requests_at_once(monkeypatch, tmp_path):
    # A request parks because the only open farm is not ready yet. The farm then turns ready, which the open
    # directory notices in its OWN refresh loop (no slot event, no refresh from _choose). With a 30 s safety-net wait,
    # only the directory's on_change wake can get the request graded within a few seconds.
    import json as _json
    from tpu.science.grading_transport import OpenFarmPool
    monkeypatch.setattr(gt, 'SLOT_WAIT_S', (30.0, 31.0))
    state = {'ready': False}

    async def probe(self):
        self.capacities = {'routing': 4}
        self.advertised = {'open': True, 'families': {'routing': {'total': 4, 'running': 0, 'queued': 0}}}
        self.supported = self.ready = state['ready']
        return self.supported

    async def run(self, request, on_started, attempt=0, alternative=lambda: True, report=None, resume=None):
        on_started(self, None)
        return dict(correctness=1, reward=1.0, raw_score=1.0, msg='', metrics={})
    monkeypatch.setattr(OpenFarmPool, 'probe_capacity', probe)
    monkeypatch.setattr(OpenFarmPool, 'run', run)
    registry = tmp_path / 'registry.json'
    registry.write_text(_json.dumps(dict(time=time.time(), farms=[dict(
        name='farm-a', url='http://127.0.0.1:9', ok=True, tunnel_ok=True, health='healthy')])))
    transport = GradingTransport(families={}, local_capacity=0, retry_jitter_s=0, open_registry=str(registry),
                                 open_k=1, refresh_seconds=0.1)
    future = transport.submit(GradingRequest(task='routing', spec={}))
    time.sleep(1.0)
    assert not future.done() and len(transport._slot_waiters) == 1          # parked: no ready farm
    t0 = time.monotonic()
    state['ready'] = True                                                  # seen by the directory's next refresh
    assert future.result(timeout=10)['correctness'] == 1
    assert time.monotonic() - t0 < 5                                       # woken by on_change, not the 30 s timeout
