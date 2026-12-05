"""Client-side sampling boundary; optional and independent of training algorithms."""
from contextlib import asynccontextmanager
import asyncio
import functools
import logging
import os
import uuid

import httpx

log = logging.getLogger(__name__)


@asynccontextmanager
async def sampling_phase(url=None, *, bootstrap=False, expected_n=None, metrics=None, phase_id=None, strict=False):
    """begin / heartbeat / end one sampling phase on the ingress at ``url``. ``phase_id`` (default: a fresh
    uuid) lets an external driver (tpu.momo) recognise and end its own phase after a restart. ``strict``: a
    failed or refused begin raises (after the matching end) instead of falling back to local engines; a
    remote-only ingress has none, so an external driver must not run its job on an unopened phase."""
    url = url or os.environ.get('SKYRL_BORROWING_URL', '')
    if not url:
        yield
        return
    # A no-LoRA client samples the base model: own the farms without an adapter.
    bootstrap = bootstrap or os.environ.get('SKYRL_BORROWING_BASE_MODEL') == '1'
    phase = phase_id or uuid.uuid4().hex
    prepare = float(os.environ.get('SKYRL_BORROWING_PREPARE_TIMEOUT', '130'))
    release = float(os.environ.get('SKYRL_BORROWING_RELEASE_TIMEOUT', '20'))
    interval = float(os.environ.get('SKYRL_BORROWING_HEARTBEAT_SECONDS', '30'))
    expected_n = expected_n if expected_n is not None else int(os.environ.get('GROUP_SIZE', '32'))
    async with httpx.AsyncClient() as client:
        async def keep_alive():
            while True:
                await asyncio.sleep(interval)
                try:
                    response = await client.post(url + '/skyrl/v1/borrowing/heartbeat',
                        json={'phase_id': phase}, timeout=5)
                    response.raise_for_status()
                except httpx.HTTPError:
                    log.warning('Borrowed inference client heartbeat failed; local routing remains available')
        heartbeat = asyncio.create_task(keep_alive())
        try:
            try:
                response = await client.post(url + '/skyrl/v1/borrowing/begin',
                    json={'phase_id': phase, 'bootstrap': bootstrap, 'expected_n': expected_n}, timeout=prepare)
                response.raise_for_status()
            except httpx.HTTPError as exc:
                if strict:
                    detail = exc.response.text[:200] if isinstance(exc, httpx.HTTPStatusError) else str(exc)
                    raise RuntimeError(f'sampling phase {phase} not opened: {type(exc).__name__}: {detail}') from exc
                log.warning('External inference preparation unavailable (%s); using local engines', type(exc).__name__)
            else:
                if strict:
                    # A 200 can still mean "no phase" ({'enabled': False}, {'ready': False, 'reason': 'no committed
                    # adapter'}): require the ingress to report OUR phase as the open one (farms may still be
                    # unready; they are acquired after begin).
                    try:
                        opened = response.json().get('phase')
                    except ValueError:
                        opened = None
                    if opened != phase:
                        raise RuntimeError(f'sampling phase {phase} not opened: ingress answered '
                                           f'{response.text[:200]}')
            yield
        finally:
            heartbeat.cancel()
            await asyncio.gather(heartbeat, return_exceptions=True)
            # A lost begin acknowledgement can still have reserved a farm.
            # Always send matching phase cleanup; never end a newer phase.
            try:
                response = await client.post(url + '/skyrl/v1/borrowing/end',
                    json={'phase_id': phase}, timeout=release)
                response.raise_for_status()
                counts = response.json()
                if isinstance(metrics, dict) and isinstance(counts, dict):
                    for name in ('groups_regenerated', 'groups_dropped'):
                        if isinstance(counts.get(name), int):
                            metrics['infra/' + name] = counts[name]
                    if counts.get('groups_regenerated') or counts.get('groups_dropped'):
                        log.warning('Sampling phase regenerated %s and dropped %s group(s) after farm failures',
                                    counts.get('groups_regenerated'), counts.get('groups_dropped'))
            except httpx.HTTPError as exc:
                log.warning('External inference release unconfirmed (%s); server lease expiry will clean up', type(exc).__name__)


def install(ensemble, cfg):
    if not os.environ.get('SKYRL_BORROWING_URL'):
        return
    if not cfg.pipeline_dataflow or cfg.distill_enabled or cfg.num_substeps != 1 or cfg.pooled_multi_lora:
        raise ValueError('external inference borrowing requires the single-adapter pipelined sampling boundary')
    original = ensemble._pipelined_sampling_phase
    if getattr(original, '_borrowing_hook', False):
        return

    @functools.wraps(original)
    async def wrapped(*args, **kwargs):
        # _pipelined_sampling_phase(cfg, plans, i_batch, metrics, service_client)
        metrics = kwargs.get('metrics', args[3] if len(args) > 3 else None)
        base = getattr(cfg, 'group_size', 32)
        try:  # the largest group size this run can issue (TTD_GROUP_SIZE_SCHEDULE), so a wide step is admitted
            from ttt_discover.rl.ensemble import group_size_schedule
            widest = max([base] + [size for size, _ in group_size_schedule(base)])
        except ImportError:
            widest = base
        async with sampling_phase(expected_n=widest, metrics=metrics):
            return await original(*args, **kwargs)
    wrapped._borrowing_hook = True
    ensemble._pipelined_sampling_phase = wrapped
