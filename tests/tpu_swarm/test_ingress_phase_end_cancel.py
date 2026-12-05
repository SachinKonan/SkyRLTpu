"""Ingress.end_borrowing with an external driver (admission lease off): generation still queued or running when the
driver ends its phase belongs to a dead client and is cancelled, so the farms can be released (MOMO smoke 2026-11-26:
a core-dumped MOMO left queued groups holding 10 farm leases after its phases were ended)."""
import asyncio
import types
from types import SimpleNamespace

import pytest

pytest.importorskip('ray')
pytest.importorskip('fastapi')


def _gateway(tmp_path, admission_lease, phase='p1'):
    from tpu.swarm.ray_train import serving
    base = serving.Ingress.func_or_class.__mro__[1]

    class Borrower:
        def __init__(self):
            self.phase, self.ended, self.wake = phase, [], asyncio.Event()

        async def end(self, p):
            self.ended.append(p)
            return p == self.phase

    gw = SimpleNamespace(borrower=Borrower(), scheduler=None, inflight=set(), generation_tasks=set(), generation_models={}, cancel_reasons={},
                         inflight_leases={}, run=tmp_path,
                         config=SimpleNamespace(inference=SimpleNamespace(external_pool_admission_lease=admission_lease)))
    for name in ('track_operation', 'cancel_generation', 'cancel_tasks_once', 'end_borrowing'):
        setattr(gw, name, types.MethodType(getattr(base, name), gw))
    return gw


class _Request:
    def __init__(self, body):
        self.body = body

    async def json(self):
        return self.body


@pytest.mark.parametrize('admission_lease,phase_id,flag,cancels', [
    (False, 'p1', True, True),        # external driver asks at run end / for an earlier process's phase
    (False, 'p1', False, False),      # an ordinary end (linger, strict-begin cleanup, reopen): never cancels
    (True, 'p1', True, False),        # training runs (admission lease on): never cancels
    (False, 'stale', True, False)])   # not the current phase: never cancels
def test_phase_end_cancels_dead_client_generation(tmp_path, admission_lease, phase_id, flag, cancels):
    async def main():
        gw = _gateway(tmp_path, admission_lease)
        gen = asyncio.create_task(gw.track_operation(asyncio.sleep(30), generation=True))
        upload = asyncio.create_task(gw.track_operation(asyncio.sleep(30)))
        await asyncio.sleep(0.05)
        body = {'phase_id': phase_id, **({'cancel_generation': True} if flag else {})}
        result = await gw.end_borrowing(_Request(body))
        await asyncio.sleep(0.05)
        assert gw.borrower.ended == [phase_id]
        assert result.get('generation_cancelled', 0) == (1 if cancels else 0)
        assert gen.done() is cancels
        assert not upload.done()            # adapter uploads are never cancelled by a phase end
        for t in (gen, upload):
            t.cancel()
        await asyncio.gather(gen, upload, return_exceptions=True)
    asyncio.run(main())
