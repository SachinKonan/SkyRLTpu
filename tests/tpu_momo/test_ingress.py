"""tpu.momo farm path against a fake remote-only ingress: one refcounted borrowing phase per adapter (begin on the
first job, heartbeat while jobs run, end after the last), adapter committed once (upload only if missing, 409/503
retried), lost / stale phases, and sibling rollouts cancelled when one fails or the job times out."""
import asyncio
import hashlib
import json

import httpx
import pytest

from tpu.momo import backends
from tpu.momo.backends import FarmExpander, ModelSpec, gather_or_cancel
from tpu.momo.ingress import IngressSession, adapter_identity, phase_prefix
from tpu.momo.pool import ChildResult, ParentResult
from tpu.momo.select import Adapter

URL = 'http://127.0.0.1:31800'


class FakeIngress:
    """The endpoints of serving.Ingress that MOMO uses, with the same phase / upload semantics."""
    def __init__(self, committed=(), upload_codes=()):
        self.committed = set(committed)
        self.phase = None
        self.upload_codes = list(upload_codes)
        self.log = []                       # (endpoint, phase_id or lora name)
        self.expected_n = []
        self.refuse_begins = 0              # next N begins answer 503 (ingress restarting)
        self.begin_no_phase = 0             # next N begins answer 200 without opening a phase

    async def __call__(self, request: httpx.Request):
        path = request.url.path
        if path == '/status':
            return httpx.Response(200, json={'instance': 'i1', 'committed': next(iter(self.committed), None),
                                             'committed_adapters': sorted(self.committed),
                                             'borrowing': {'phase': self.phase}})
        if path == '/skyrl/v1/upload_lora_adapter':
            body = await request.aread()
            name = request.url.params['lora_name']
            self.log.append(('upload', name))
            code = self.upload_codes.pop(0) if self.upload_codes else 200
            if code != 200:
                return httpx.Response(code, text='adapter update in progress' if code == 409 else 'busy')
            assert hashlib.sha256(body).hexdigest() == request.headers['x-adapter-sha256']
            self.phase = None               # the real upload ends the active phase
            self.committed = {name}
            return httpx.Response(200, json={'sha256': request.headers['x-adapter-sha256'], 'lora_name': name})
        body = json.loads(request.content)
        pid = body.get('phase_id')
        if path == '/skyrl/v1/borrowing/begin':
            self.log.append(('begin', pid))
            self.expected_n.append(body.get('expected_n'))
            if self.refuse_begins:
                self.refuse_begins -= 1
                return httpx.Response(503, text='restarting')
            if self.begin_no_phase:
                self.begin_no_phase -= 1
                return httpx.Response(200, json={'enabled': True, 'ready': False, 'reason': 'no committed adapter'})
            if self.phase and self.phase != pid:
                return httpx.Response(409, text='another sampling phase is active')
            self.phase = pid
            return httpx.Response(200, json={'phase': pid})
        if path == '/skyrl/v1/borrowing/heartbeat':
            self.log.append(('heartbeat', pid))
            return httpx.Response(200, json={'renewed': pid == self.phase})
        if path == '/skyrl/v1/borrowing/end':
            self.log.append(('end', pid))
            if body.get('cancel_generation') is True:
                self.log.append(('cancel', pid))
            ended = pid == self.phase
            if ended:
                self.phase = None
            return httpx.Response(200, json={'ended': ended})
        return httpx.Response(404)

    def calls(self, kind):
        return [x for k, x in self.log if k == kind]


@pytest.fixture
def ingress(monkeypatch):
    holder = {}
    real = httpx.AsyncClient

    class Client(real):
        def __init__(self, *a, **k):
            k['transport'] = httpx.MockTransport(holder['fake'])
            super().__init__(*a, **k)
    monkeypatch.setattr(httpx, 'AsyncClient', Client)
    monkeypatch.setenv('SKYRL_BORROWING_HEARTBEAT_SECONDS', '0.02')

    def make(**kw):
        holder['fake'] = FakeIngress(**kw)
        return holder['fake']
    return make


@pytest.fixture
def tar(tmp_path):
    p = tmp_path / 'circuit-gemma-s1-a12.tar'
    p.write_bytes(b'lora weights ' * 1000)
    return str(p)


def session(tar, **kw):
    kw.setdefault('linger', 0.1)
    kw.setdefault('check_seconds', 0.03)
    kw.setdefault('retry_delay', 0.01)
    return IngressSession(URL, tar, prefix=phase_prefix('/out/b1', 'gemma-s1'), expected_n=32, **kw)


async def until(pred, timeout=5.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while not pred():
        assert asyncio.get_running_loop().time() < deadline, 'condition not reached'
        await asyncio.sleep(0.005)


def test_one_phase_for_overlapping_jobs_ended_after_the_last(ingress, tar):
    name, _ = adapter_identity(tar)
    fake = ingress(committed={name})
    s = session(tar)

    async def job(hold):
        async with s.job() as lora:
            assert lora == name and fake.phase == s.phase_id
            await asyncio.sleep(hold)

    async def main():
        a = asyncio.create_task(job(0.15))
        await asyncio.sleep(0.05)
        await job(0.2)                         # overlaps a, outlives it
        await a
        assert fake.phase is not None          # lingering
        await until(lambda: fake.phase is None)
        assert s.holder.done()
    asyncio.run(main())
    assert fake.calls('upload') == [], 'adapter already committed by the ingress runner: no upload'
    assert fake.calls('begin') == [s.prefix + '-1'] and fake.calls('end') == [s.prefix + '-1']
    assert fake.calls('cancel') == [], 'a linger end must not ask the ingress to cancel generation'
    assert fake.expected_n == [32] and len(fake.calls('heartbeat')) >= 3
    assert s.prefix.startswith('momo-') and s.prefix == phase_prefix('/out/b1', 'gemma-s1')


def test_aclose_ends_the_open_phase_with_cancel(ingress, tar):
    name, _ = adapter_identity(tar)
    fake = ingress(committed={name})
    s = session(tar, linger=30.0)

    async def main():
        async with s.job():
            pass
        pid = s.phase_id
        assert pid and fake.phase == pid                       # lingering
        await s.aclose()                                       # run over: orphaned generation is cancelled
        assert fake.phase is None and fake.calls('cancel') == [pid]
    asyncio.run(main())


def test_job_arriving_at_phase_end_waits_for_the_next_phase(ingress, tar):
    # Review of 53424ae0: _opened stayed set while the end POST ran, so a job could send requests into the phase
    # being ended. Now it is cleared first and the job runs in the reopened phase.
    name, _ = adapter_identity(tar)
    fake = ingress(committed={name})
    s = session(tar, linger=0.05)
    seen = []
    real = fake.__call__

    async def slow_end(request):
        if request.url.path == '/skyrl/v1/borrowing/end':
            await asyncio.sleep(0.1)
        return await real(request)
    holder_fake = fake
    holder_fake.__class__ = type('SlowEnd', (FakeIngress,), {'__call__': lambda self, r: slow_end(r)})

    async def main():
        async with s.job():
            pass
        await until(lambda: s.phase_id is None and fake.phase is not None)   # end in progress
        async with s.job():
            seen.append((s.phase_id, fake.phase))
        await s.aclose()
    asyncio.run(main())
    assert seen and seen[0][0] == s.prefix + '-2' and seen[0][1] == s.prefix + '-2'


def test_new_job_after_the_phase_ended_opens_a_new_one(ingress, tar):
    name, _ = adapter_identity(tar)
    fake = ingress(committed={name})
    s = session(tar, linger=0.0)

    async def main():
        for _ in range(2):
            async with s.job():
                await asyncio.sleep(0.01)
            await until(lambda: fake.phase is None)
    asyncio.run(main())
    assert fake.calls('begin') == [s.prefix + '-1', s.prefix + '-2']


def test_missing_adapter_uploaded_once_with_409_and_503_retried(ingress, tar):
    name, digest = adapter_identity(tar)
    fake = ingress(upload_codes=[409, 503, 200])

    async def main():
        s = session(tar)
        async with s.job():
            assert fake.committed == {name} and fake.phase == s.phase_id
        async with s.job():                    # same phase still open: no second upload or begin
            pass
        await s.aclose()
        return s
    s = asyncio.run(main())
    assert fake.calls('upload') == [name] * 3 and s.uploads == 3
    assert [k for k, _ in fake.log if k in ('upload', 'begin')] == ['upload'] * 3 + ['begin'], 'upload before begin'
    # aclose ends the open phase with cancel_generation; the holder's own end afterwards is a no-op
    assert fake.phase is None and set(fake.calls('end')) == {s.prefix + '-1'} and fake.calls('cancel') == [s.prefix + '-1']


def test_rejected_upload_fails_the_job_and_the_next_job_retries(ingress, tar):
    name, _ = adapter_identity(tar)
    fake = ingress(upload_codes=[400])
    s = session(tar)

    async def main():
        with pytest.raises(RuntimeError, match='rejected 400'):
            async with s.job():
                pass
        assert fake.calls('begin') == []
        async with s.job():
            assert fake.phase == s.phase_id
        await s.aclose()
    asyncio.run(main())
    assert fake.calls('upload') == [name, name]


def test_lost_phase_is_reopened_while_jobs_run(ingress, tar):
    name, _ = adapter_identity(tar)
    fake = ingress(committed={name})
    s = session(tar)

    async def main():
        async with s.job():
            first = fake.phase
            fake.phase = None                  # ingress restarted (or a concurrent upload ended the phase)
            await until(lambda: fake.phase is not None and fake.phase != first)
        await s.aclose()
    asyncio.run(main())
    assert fake.calls('begin') == [s.prefix + '-1', s.prefix + '-2']


def test_recheck_reopens_a_phase_ended_by_the_trainer_without_waiting_for_the_heartbeat(ingress, tar):
    # MOMO-train v6: the trainer's save ends the phase while the adapter's jobs stay in flight
    name, _ = adapter_identity(tar)
    fake = ingress(committed={name})
    s = session(tar, check_seconds=60.0)

    async def main():
        async with s.job():
            first = fake.phase
            fake.phase = None
            await asyncio.sleep(0.05)
            assert fake.phase is None                  # the next heartbeat check is a minute away
            s.recheck()
            await until(lambda: fake.phase is not None and fake.phase != first, timeout=2.0)
        await s.aclose()
    asyncio.run(main())
    assert fake.calls('begin') == [s.prefix + '-1', s.prefix + '-2']


def test_failed_reopen_is_retried_while_jobs_run(ingress, tar):
    # Review of 4a00adb6: a strict reopen that fails must not leave running jobs without a phase.
    name, _ = adapter_identity(tar)
    fake = ingress(committed={name})
    s = session(tar)

    async def main():
        async with s.job():
            first = fake.phase
            fake.refuse_begins = 3
            fake.phase = None
            await until(lambda: fake.phase is not None and fake.phase != first)
            assert s.error is None and not s.holder.done()
        await s.aclose()
    asyncio.run(main())
    assert len(fake.calls('begin')) == 5      # first open, 3 refused reopens, then the reopen that succeeds


def test_stale_phase_of_an_earlier_incarnation_is_ended_first(ingress, tar):
    name, _ = adapter_identity(tar)
    fake = ingress(committed={name})
    s = session(tar)
    fake.phase = s.prefix + '-7'               # left open by a MOMO process that was killed

    async def main():
        async with s.job():
            assert fake.phase == s.prefix + '-1'
        await s.aclose()
    asyncio.run(main())
    assert fake.log[:3] == [('end', s.prefix + '-7'), ('cancel', s.prefix + '-7'), ('begin', s.prefix + '-1')]


def test_foreign_phase_is_left_alone(ingress, tar):
    name, _ = adapter_identity(tar)
    fake = ingress(committed={name})
    fake.phase = 'other-driver-phase'
    s = session(tar)

    async def main():
        # A refused begin fails the job (refunded by the runner) instead of running it on an unopened phase.
        with pytest.raises(RuntimeError, match='not opened'):
            async with s.job():
                pass
        assert fake.phase == 'other-driver-phase'
        await s.aclose()
    asyncio.run(main())
    assert 'other-driver-phase' not in fake.calls('end')


# ---------------------------------------------------------------- FarmExpander: sibling cancellation

def test_gather_or_cancel_cancels_siblings_on_failure():
    cancelled = []

    async def slow(i):
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled.append(i)
            raise

    async def boom():
        await asyncio.sleep(0.02)
        raise ValueError('grading transport down')

    async def main():
        t0 = asyncio.get_running_loop().time()
        with pytest.raises(ValueError, match='grading transport down'):
            await gather_or_cancel([slow(0), boom(), slow(2)])
        assert asyncio.get_running_loop().time() - t0 < 1

    async def ok():
        return await gather_or_cancel([asyncio.sleep(0, result=i) for i in range(3)])
    asyncio.run(main())
    assert sorted(cancelled) == [0, 2]
    assert asyncio.run(ok()) == [0, 1, 2]


def farm_expander(monkeypatch, tar, rollout):
    spec = ModelSpec(model_name='google/gemma-4-31B-it', renderer_name='gemma4', env_module='x', env_class='y')
    exp = FarmExpander(spec, {'gemma-s1': URL}, phase_namespace='/out/b1', linger=0.05)
    exp._env_type = object()
    monkeypatch.setattr(exp, '_client', lambda adapter, lora: ('client', lora))
    monkeypatch.setattr(backends, '_rollout_parent', rollout)
    return exp, Adapter('gemma-s1', 'gemma', tar)


def test_farm_expander_one_failed_group_cancels_the_rest_and_releases_the_phase(ingress, tar, monkeypatch):
    name, _ = adapter_identity(tar)
    fake = ingress(committed={name})
    cancelled = []

    async def rollout(spec, env_type, client, parent, n, step_idx):
        assert client == ('client', name) and fake.phase is not None
        if parent['id'] == 'p1':
            await asyncio.sleep(0.02)
            raise RuntimeError('farm lost mid-group')
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled.append(parent['id'])
            raise
    exp, adapter = farm_expander(monkeypatch, tar, rollout)

    async def main():
        with pytest.raises(RuntimeError, match='farm lost'):
            await exp.expand(adapter, [{'id': f'p{i}'} for i in range(8)], 32)
        await until(lambda: fake.phase is None)       # last job gone: phase ended after the linger
    asyncio.run(main())
    assert sorted(cancelled) == [f'p{i}' for i in range(8) if i != 1]
    assert fake.calls('begin') == fake.calls('end') and len(fake.calls('begin')) == 1


def test_farm_expander_timeout_cancels_every_group(ingress, tar, monkeypatch):
    name, _ = adapter_identity(tar)
    fake = ingress(committed={name})
    cancelled = []

    async def rollout(spec, env_type, client, parent, n, step_idx):
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled.append(parent['id'])
            raise
    exp, adapter = farm_expander(monkeypatch, tar, rollout)

    async def main():
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(exp.expand(adapter, [{'id': f'p{i}'} for i in range(8)], 32), 0.2)
        await exp.aclose()
        assert fake.phase is None
    asyncio.run(main())
    assert len(cancelled) == 8


def test_farm_expander_returns_results_in_parent_order(ingress, tar, monkeypatch):
    name, _ = adapter_identity(tar)
    ingress(committed={name})

    async def rollout(spec, env_type, client, parent, n, step_idx):
        await asyncio.sleep(0.01 * (8 - int(parent['id'][1:])))
        return ParentResult(parent['id'], [ChildResult(code='x', value=1.0)] * n)
    exp, adapter = farm_expander(monkeypatch, tar, rollout)

    async def main():
        out = await exp.expand(adapter, [{'id': f'p{i}'} for i in range(8)], 4)
        await exp.aclose()
        return out
    out = asyncio.run(main())
    assert [r.parent_id for r in out] == [f'p{i}' for i in range(8)] and all(len(r.children) == 4 for r in out)


def test_strict_begin_needs_the_phase_opened(ingress, tar):
    # Codex review of 53424ae0: a 200 that opened no phase must fail the job, not run it without a phase.
    name, _ = adapter_identity(tar)
    fake = ingress(committed={name})
    fake.begin_no_phase = 1
    s = session(tar)

    async def main():
        with pytest.raises(RuntimeError, match='not opened'):
            async with s.job():
                pass
        async with s.job():                    # the next job opens a phase normally
            assert fake.phase == s.phase_id
        await s.aclose()
    asyncio.run(main())


@pytest.mark.parametrize('msg,fails', [('Prompt length 30000 exceeds phase1_max_tokens 16384.', False),
                                       ('some other ValueError', True)])
def test_prompt_too_long_is_a_loss_not_a_job_failure(monkeypatch, msg, fails):
    # Pre-launch review: long Inkling-written circuit parents exceed Gemma/Qwen's 22.5k context. That parent's
    # children count as invalid (a loss for the cell) instead of failing, refunding and re-picking the whole job.
    import sys
    import types
    from types import SimpleNamespace

    async def rollout(*a, **k):
        raise ValueError(msg)
    mods = {
        'ttt_discover': types.ModuleType('ttt_discover'),
        'ttt_discover.tinker_utils': types.ModuleType('ttt_discover.tinker_utils'),
        'ttt_discover.tinker_utils.dataset_builder': SimpleNamespace(
            DatasetConfig=lambda **k: SimpleNamespace(**k),
            SingleProblemDataset=lambda **k: SimpleNamespace(_make_env_group_builder=lambda st, n: None)),
        'ttt_discover.tinker_utils.renderers': SimpleNamespace(get_renderer=lambda *a, **k: None),
        'ttt_discover.tinker_utils.misc_utils': SimpleNamespace(get_tokenizer=lambda *a: None),
        'ttt_discover.tinker_utils.state': SimpleNamespace(state_from_dict=lambda d, state_type=None: d),
        'ttt_discover.rl': types.ModuleType('ttt_discover.rl'),
        'ttt_discover.rl.train': SimpleNamespace(do_group_rollout_and_filter_constant_reward=rollout),
    }
    mods['ttt_discover.tinker_utils'].renderers = mods['ttt_discover.tinker_utils.renderers']
    for k, v in mods.items():
        monkeypatch.setitem(sys.modules, k, v)
    spec = ModelSpec(model_name='g', renderer_name='r', env_module='m', env_class='E')
    env = SimpleNamespace(state_type=None)
    coro = backends._rollout_parent(spec, env, None, {'id': 'p1', 'code': 'x'}, 32, 12)
    if fails:
        with pytest.raises(ValueError):
            asyncio.run(coro)
    else:
        res = asyncio.run(coro)
        assert res.parent_id == 'p1' and len(res.children) == 32 and all(c.value is None for c in res.children)
