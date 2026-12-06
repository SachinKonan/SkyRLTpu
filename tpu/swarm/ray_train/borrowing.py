"""Optional, exclusive HTTP inference borrowing. No dependency on a remote Ray cluster.

Farm contract: INFERENCE_BORROWING.md (multi-LoRA farm lease API). An unmodified serving farm is deliberately
ineligible: ordinary /v1/models is not evidence of ownership or adapter identity.
"""
import asyncio
from dataclasses import dataclass, field, replace
import hashlib
import json
import os
from pathlib import Path
import time
import uuid

import httpx

from .generation_journal import group_key
from .request_protocol import _CANCELS, Config

# Shared request-protocol thresholds (env SKYRL_REQ_*), the same ones grading uses.
PROTOCOL = Config.from_env()

# Server-side long poll per generation result request (seconds).
LONG_POLL_S = 20


class BorrowingProtocolError(RuntimeError):
    pass


class FarmBusy(Exception):
    """The farm refused to acknowledge a group (no capacity); the lease stays valid."""


class GenerationFailed(Exception):
    """An acknowledged group ended failed on the farm, or the farm stopped answering polls."""

    def __init__(self, reason, status_code=None, *, dead=False):
        super().__init__(reason)
        self.status_code = status_code
        self.dead = dead


class RemoteRequestRejected(Exception):
    """The farm refused one request (4xx) while the lease itself stays valid."""

    def __init__(self, status_code, detail):
        super().__init__(f'{status_code}: {detail}')
        self.status_code = status_code
        self.detail = detail


@dataclass
class Lease:
    url: str
    lease_id: str
    token: str = field(repr=False)
    adapter: str = ''
    digest: str | None = None
    # Multi-adapter lease (model-level ingress, farm max_loras > 1): the client's adapter name -> (name on the
    # farm, archive sha256) of every adapter published under this lease. Empty for a single-adapter lease.
    adapters: dict = field(default_factory=dict)
    # Requests in flight under this lease per client adapter name (make-before-break: a replaced adapter is
    # unloaded only once none of its groups runs here).
    active_by: dict = field(default_factory=dict)
    # Make-before-break: replaced adapters whose unload was sent to the farm and is not acknowledged yet (client
    # name -> (name on the farm, sha256)); they still take a LoRA slot there. hot_swap: the farm advertised that it
    # loads / unloads one adapter without pausing the others (capabilities.hot_swap).
    retiring: dict = field(default_factory=dict)
    hot_swap: bool = False
    valid_until: float = 0
    ready: bool = False
    attested: bool = False
    draining: bool = False
    health_deadline: float = float('inf')
    engines: int = 0
    max_requests: int = 0
    max_n: int = 0
    active: int = 0
    # The farm acknowledges groups and is polled for them (/skyrl/v1/generation/*).
    generation_poll: bool = False
    heartbeat: asyncio.Task | None = field(default=None, repr=False)
    lost: asyncio.Event = field(default_factory=asyncio.Event, repr=False)
    deadline_changed: asyncio.Event = field(default_factory=asyncio.Event, repr=False)
    # Set after a failed request so the heartbeat re-attests immediately.
    probe: asyncio.Event = field(default_factory=asyncio.Event, repr=False)

    @property
    def headers(self):
        return {'X-Lease-ID': self.token}

    @property
    def path(self):
        return self.url


def archive_digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class Borrower:
    # 'fence': any failed request loses the lease (local engines take over).
    # 'probe': a failed request pauses the lease until the next attested
    # renewal; only lease rejection, loss or expiry sets lost (remote-only).
    request_failure_policy = 'fence'

    def __init__(self, config, http, report=lambda *a, **kw: None):
        self.config = config
        self.settings = config.inference
        self.urls = self.settings.external_pool_urls.get(config.model, [])
        self.http = http
        self.report = report
        self.owner = config.run_id + ':' + uuid.uuid4().hex
        self.phase = None
        self.model = None
        self.lease = None
        self.lock = asyncio.Lock()
        self.changed = asyncio.Condition()
        self.uncertain_until = 0
        self.pending_acquire = None
        self.next_url = 0
        self.phase_deadline = 0
        self.phase_watchdog = None
        self.required_contract = None
        # cancel_inflight_on_commit: requests in flight here (request id -> lease), and those a farm acknowledged
        # cancelling for us (cancel_remote_work). Only those are uncharged when they fail.
        self.requests_in_flight = {}
        self.commit_cancelled = set()

    def update_urls(self, model, urls):
        if not self.settings.external_pool_updates:
            raise BorrowingProtocolError('service list updates are disabled')
        if model != self.config.model:
            raise BorrowingProtocolError('service list model mismatch')
        # Reuse the profile's origin/count validation; do not mutate the active
        # lease or the configuration used to validate already admitted requests.
        settings = replace(self.settings, external_pool_urls={model: urls})
        replace(self.config, inference=settings).validate()
        self.urls = list(urls)

    def _event(self, event, **fields):
        # Never serialize a Lease or transport exception: both can expose tokens.
        try:
            self.report('borrow_' + event, **fields)
        except Exception:
            pass  # Optional telemetry must not break the local fallback path.

    def snapshot(self):
        lease = self.lease
        return dict(phase=self.phase, ready=bool(lease and self._eligible(lease)),
                    service=lease.url if lease else None,
                    adapter_sha256=lease.digest if lease else None,
                    engines=lease.engines if lease else 0,
                    active=lease.active if lease else 0)

    def _eligible(self, lease):
        return (lease.ready and not lease.draining and not lease.lost.is_set()
                and time.monotonic() < self._deadline(lease))

    def _deadline(self, lease):
        return min(lease.valid_until, lease.health_deadline, self.phase_deadline)

    def _expiry(self, response, sent):
        # Use the request's send time and requested TTL, avoiding clock skew
        # against the farm's informational wall-clock expires_at field.
        expires = response.get('expires_at')
        if type(expires) not in (int, float) or not 0 < expires < float('inf'):
            raise BorrowingProtocolError('invalid lease expiration acknowledgement')
        return sent + self.settings.external_pool_lease_seconds - 1

    def _identity(self, lease, body):
        if body.get('lease_id') != lease.lease_id or body.get('owner_run') != self.owner:
            raise BorrowingProtocolError('lease identity mismatch')

    def _accept_engines(self, body):
        """Engine count this lease must attest on every later status.

        Legacy profiles retain their configured size. Multi-farm members and
        opted-in hybrid jobs pin the advertised size for the whole lease,
        allowing two-engine v6e-8 and four-engine v5p-32 farms.
        """
        if self.request_failure_policy != 'probe' and not self.settings.external_pool_dynamic_engines:
            return self.settings.external_pool_engines
        count = body.get('expected_engines')
        if type(count) is not int or not 1 <= count <= 64:
            raise BorrowingProtocolError('farm did not advertise its engine count')
        return count

    def _farm_engines(self, lease):
        return lease.engines or self.settings.external_pool_engines

    def _attestation(self, lease, body):
        """Identity must hold even while an engine's health probe is uncertain."""
        self._identity(lease, body)
        engines = self._farm_engines(lease)
        if body.get('expected_engines') != engines:
            raise BorrowingProtocolError('unexpected farm size')
        if lease.digest is not None:
            if lease.adapters:
                # Every adapter of the lease, by the farm's own per-lease record (name -> archive sha256).
                offered = body.get('adapters')
                if not isinstance(offered, dict) or any(offered.get(name) != sha for name, sha in lease.adapters.values()):
                    raise BorrowingProtocolError('adapter identity mismatch')
            elif (body.get('adapter_sha256') != lease.digest
                    or body.get('adapter_name') != lease.adapter):
                raise BorrowingProtocolError('adapter identity mismatch')
            if body.get('state') not in ('ready', 'degraded'):
                raise BorrowingProtocolError('adapter no longer serving under this lease')
            count = body.get('ready_engines')
            if type(count) is not int or not 0 <= count <= engines:
                raise BorrowingProtocolError('invalid engine readiness count')
            return body['state'] == 'ready' and count == engines
        elif body.get('state') != 'awaiting_adapter':
            raise BorrowingProtocolError('base bootstrap lease is not available')
        return True

    def _verify(self, lease, body):
        if not self._attestation(lease, body):
            raise BorrowingProtocolError('adapter not verified on every engine')
        # The current farm API does not advertise validated sampling limits.
        # These are explicit client-side acceptance settings, not inferred from
        # max_num_sequences or from having a single resident adapter.
        lease.engines = self._farm_engines(lease)
        lease.max_requests = self.settings.external_pool_max_concurrent_requests
        if self.settings.external_pool_requests_per_engine:
            lease.max_requests = min(lease.max_requests,
                                     lease.engines * self.settings.external_pool_requests_per_engine)
        lease.max_n = self.settings.external_pool_max_n

    def _pause(self, lease, reason, **fields):
        lease.ready = False
        if lease.health_deadline == float('inf'):
            lease.health_deadline = time.monotonic() + self.settings.external_pool_health_grace_seconds
            lease.deadline_changed.set()
            self._event('health_paused', service=lease.url, reason=reason,
                        grace_seconds=self.settings.external_pool_health_grace_seconds, **fields)

    def _resume(self, lease):
        recovering = lease.health_deadline != float('inf')
        lease.health_deadline = float('inf')
        lease.ready = not lease.draining
        lease.deadline_changed.set()
        if recovering:
            self._event('health_recovered', service=lease.url)

    def _lose(self, lease, reason):
        lease.ready = False
        if lease.lost.is_set():
            return
        lease.lost.set()
        self._event('heartbeat_failed', service=lease.url, reason=reason)

    def _contract_accepted(self, sha):
        return bool(self.required_contract) and sha == self.required_contract

    def _lora_slots_needed(self):
        """LoRA slots a farm must advertise to be leased: a remote-only ingress's own inference.max_loras (the
        model-level ingress publishes that many adapters per farm); 1 for every other client."""
        return self.settings.max_loras if self.settings.remote_only else 1

    def _serves(self, lease, model):
        """The name to request on the leased farm for the client's ``model``, or None when the lease's phase does
        not serve it."""
        if lease.adapters:
            return lease.adapters[model][0] if model in lease.adapters else None
        return lease.adapter if model == self.model else None

    def _contract_claim(self, sha):
        return self.required_contract

    def _request_failed(self, lease, exc):
        """Probe policy: classify one failed request without fencing the lease."""
        status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
        if isinstance(exc, GenerationFailed):
            status = exc.status_code
            if exc.dead:
                self._lose(lease, str(exc))
                self._event('generation_failed', service=lease.url, reason=str(exc))
                return
        if lease.lost.is_set() or time.monotonic() >= self._deadline(lease):
            self._lose(lease, 'lost during request')
        elif status in (409, 410):
            self._lose(lease, 'lease rejected')
        elif status in (400, 404, 413, 422):
            detail = exc.response.text[:512] if isinstance(exc, httpx.HTTPStatusError) else str(exc)
            self._event('generation_rejected', service=lease.url, http_status=status)
            raise RemoteRequestRejected(status, detail) from None
        else:
            self._pause(lease, 'generation_failed', error=type(exc).__name__,
                        **({'http_status': status} if status else {}))
            lease.probe.set()
        self._event('generation_failed', service=lease.url, reason=type(exc).__name__)

    def touch(self, phase):
        if phase != self.phase:
            return False
        self.phase_deadline = time.monotonic() + self.settings.external_pool_lease_seconds
        return True

    async def _watch_phase(self, phase):
        while self.phase == phase:
            remaining = self.phase_deadline - time.monotonic()
            if remaining <= 0:
                if self.lease:
                    self.lease.ready = False
                    self.lease.lost.set()
                await self.end(phase)
                return
            await asyncio.sleep(min(remaining, self.settings.external_pool_heartbeat_seconds))

    async def begin(self, phase, model, archive=None, *, expected_n=1):
        async with self.lock:
            if self.phase:
                if self.phase != phase:
                    raise BorrowingProtocolError('another sampling phase is active')
                return self.snapshot()
            self.phase, self.model = phase, model
            self.touch(phase)
            self.phase_watchdog = asyncio.create_task(self._watch_phase(phase))
            await self._reconcile_acquire()
            if (not self.urls or time.monotonic() < self.uncertain_until
                    or expected_n > self.settings.external_pool_max_n):
                return self.snapshot()
            # Bound all remote preparation, including streamed upload/status, as a
            # single operation. Local publication never waits on external hosts.
            try:
                async with asyncio.timeout(self.settings.external_pool_prepare_timeout):
                    digest = await asyncio.to_thread(archive_digest, archive) if archive else None
                    await self._acquire(phase, digest, archive)
            except (Exception, asyncio.CancelledError) as exc:
                self._event('unavailable', reason=type(exc).__name__)
                if self.lease:
                    await self._release(self.lease)
                    self.lease = None
                if isinstance(exc, asyncio.CancelledError):
                    raise
            return self.snapshot()

    async def _reconcile_acquire(self):
        pending = self.pending_acquire
        if not pending:
            return
        url, identity = pending
        try:
            async with asyncio.timeout(self.settings.external_pool_rpc_timeout):
                response = await self.http.post(url + '/cancel_acquire',
                    json=identity, timeout=self.settings.external_pool_rpc_timeout)
                response.raise_for_status()
                body = response.json()
                if (body.get('cancelled') is not True or body.get('acquire_id') != identity['acquire_id']
                        or body.get('instance') != identity['farm_instance']):
                    raise BorrowingProtocolError('acquire cancellation not acknowledged')
            if self.pending_acquire is pending:  # a newer acquire keeps its own fence
                self.pending_acquire = None
                self.uncertain_until = 0
            self._event('acquire_reconciled', service=url)
        except Exception as exc:
            # Never infer cancellation from elapsed TTL or an unreachable/new
            # ingress: the old acquire may still be queued behind server work.
            self._event('acquire_pending', service=url, reason=type(exc).__name__)

    async def _acquire(self, phase, digest, archive):
        candidates = list(self.urls)  # Pin this attempt across live list updates.
        count = len(candidates)
        if not count:
            return
        urls = [candidates[(self.next_url + i) % count] for i in range(count)]
        self.next_url = (self.next_url + 1) % count
        for url in urls:
            try:
                response = await self.http.get(url + '/health', timeout=self.settings.external_pool_rpc_timeout)
                response.raise_for_status()
                response = await self.http.get(url + '/v1/models', timeout=self.settings.external_pool_rpc_timeout)
                response.raise_for_status()
                if self.config.model not in {m['id'] for m in response.json()['data']}:
                    continue
                response = await self.http.get(url + '/status', timeout=self.settings.external_pool_rpc_timeout)
                response.raise_for_status()
                descriptor = response.json()
                offered = None
                if self.settings.external_pool_attestation:
                    offered = (descriptor.get('capabilities') or {}).get('compatibility_sha256')
                    if not offered or not self._contract_accepted(offered):
                        self._event('incompatible_runtime', service=url)
                        continue
                slots = self._lora_slots_needed()
                if slots > 1:
                    # A model-level ingress keeps all its adapters on every farm: lease only farms that advertise
                    # that many LoRA slots (capabilities.max_loras; an old farm advertises 1 or nothing).
                    advertised = (descriptor.get('capabilities') or {}).get('max_loras')
                    if type(advertised) is not int or advertised < slots:
                        self._event('insufficient_lora_slots', service=url, advertised=advertised, needed=slots)
                        continue
            except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
                continue
            # Once an acquire is sent, ambiguous failure must not claim a second
            # machine. A timed-out acquire could still be queued server-side,
            # so its eventual lease TTL cannot be inferred from our send time.
            sent = time.monotonic()
            self.uncertain_until = float('inf')
            identity = {}
            if descriptor.get('acquire_protocol') == 1 and descriptor.get('instance'):
                identity = dict(acquire_id=uuid.uuid4().hex, farm_instance=descriptor['instance'], owner_run=self.owner)
                self.pending_acquire = (url, identity)
            response = await self.http.post(url + '/acquire_lease', json=dict(
                owner_run=self.owner, ttl_seconds=self.settings.external_pool_lease_seconds,
                compatibility_sha256=self._contract_claim(offered) if self.settings.external_pool_attestation else None,
                **{k: v for k, v in identity.items() if k != 'owner_run'}),
                timeout=self.settings.external_pool_rpc_timeout)
            if response.status_code in (409, 423, 404, 410):
                # Explicit refusal/no lease API is safe to try on another URL.
                self.uncertain_until = 0
                self.pending_acquire = None
                continue
            response.raise_for_status()
            body = response.json()
            lease_id = body.get('lease_id')
            token = lease_id
            if (not isinstance(lease_id, str) or not lease_id or len(lease_id) > 128
                    or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in lease_id)
                    or not isinstance(token, str) or not token):
                raise BorrowingProtocolError('malformed reservation acknowledgement')
            lease = Lease(url, lease_id, token, digest=digest)
            lease.hot_swap = (descriptor.get('capabilities') or {}).get('hot_swap') is True
            lease.generation_poll = body.get('generation_protocol') == 1
            self.lease = lease
            self._identity(lease, body)
            lease.engines = self._accept_engines(body)
            lease.valid_until = self._expiry(body, sent)
            self.uncertain_until = 0
            self.pending_acquire = None
            lease.adapter = ('borrow-' + lease_id) if archive else self.config.model
            lease.heartbeat = asyncio.create_task(self._heartbeat(lease))
            if archive:
                async def chunks():
                    with Path(archive).open('rb') as stream:
                        while chunk := await asyncio.to_thread(stream.read, 1024**2):
                            yield chunk
                response = await self.http.post(lease.path + '/skyrl/v1/upload_lora_adapter', headers=dict(lease.headers, **{'X-Adapter-SHA256': digest}),
                    params={'lora_name': lease.adapter}, content=chunks(),
                    timeout=self.settings.external_pool_prepare_timeout)
                response.raise_for_status()
                receipt = response.json()
                if (receipt.get('sha256') != digest or receipt.get('lora_name') != lease.adapter
                        or len(set(receipt.get('loaded', []))) != self._farm_engines(lease)):
                    raise BorrowingProtocolError('incomplete or mismatched upload acknowledgement')
            # Status must attest every engine's actual loaded content, not merely
            # repeat an adapter name supplied in our acquire request.
            while time.monotonic() < lease.valid_until:
                response = await self.http.get(lease.path + '/status', headers=lease.headers,
                                              timeout=self.settings.external_pool_rpc_timeout)
                response.raise_for_status()
                status = response.json()
                self._identity(lease, status)
                if lease.lost.is_set():
                    raise BorrowingProtocolError('lease lost during preparation')
                if status.get('state') not in ('updating', 'transitioning'):
                    self._verify(lease, status)
                    if time.monotonic() >= self._deadline(lease):
                        raise BorrowingProtocolError('lease expired during preparation')
                    lease.attested = True
                    self._resume(lease)
                    self._event('ready', service=url, phase=phase, sha256=digest, engines=lease.engines)
                    return
                await asyncio.sleep(.2)
            raise BorrowingProtocolError('lease expired during loading')

    async def _heartbeat(self, lease):
        try:
            while True:
                interval = max(0, min(self.settings.external_pool_heartbeat_seconds,
                                      self._deadline(lease) - time.monotonic()))
                try:
                    # A failed request wakes the renewal early; a renewal is the
                    # farm health probe (identity, adapter and engine readiness).
                    await asyncio.wait_for(lease.probe.wait(), timeout=interval)
                except (TimeoutError, asyncio.TimeoutError):
                    pass
                lease.probe.clear()
                if lease.lost.is_set():
                    return
                if time.monotonic() >= self._deadline(lease):
                    self._lose(lease, 'lease, phase or health grace expired')
                    return
                sent = time.monotonic()
                try:
                    response = await self.http.post(lease.path + '/acquire_lease', headers=lease.headers,
                        json={'lease_id': lease.lease_id, 'owner_run': self.owner,
                              'ttl_seconds': self.settings.external_pool_lease_seconds},
                        timeout=self.settings.external_pool_rpc_timeout)
                    response.raise_for_status()
                except httpx.RequestError as exc:
                    self._pause(lease, type(exc).__name__)
                    continue  # No acknowledgement: never extend the lease deadline.
                except httpx.HTTPStatusError as exc:
                    if exc.response.status_code in (408, 429) or exc.response.status_code >= 500:
                        self._pause(lease, 'renewal temporarily unavailable', http_status=exc.response.status_code)
                        continue
                    raise BorrowingProtocolError('lease renewal rejected') from None
                body = response.json()
                if not isinstance(body, dict):
                    raise BorrowingProtocolError('invalid renewal acknowledgement')
                self._identity(lease, body)
                healthy = self._attestation(lease, body) if lease.attested else True
                renewed_until = self._expiry(body, sent)
                # An acknowledgement arriving after loss/expiry cannot revive
                # a lease, even if no generation watchdog happened to run first.
                if lease.lost.is_set() or time.monotonic() >= min(self._deadline(lease), renewed_until):
                    self._lose(lease, 'renewal arrived after lease or grace expired')
                    return
                lease.valid_until = renewed_until
                lease.deadline_changed.set()
                if not healthy:
                    self._pause(lease, 'engine readiness uncertain', state=body['state'],
                                ready_engines=body['ready_engines'], expected_engines=body['expected_engines'])
                elif lease.attested:
                    self._resume(lease)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._lose(lease, str(exc) if isinstance(exc, BorrowingProtocolError) else type(exc).__name__)

    async def _wait_lost(self, lease):
        while not lease.lost.is_set():
            lease.deadline_changed.clear()
            remaining = self._deadline(lease) - time.monotonic()
            if remaining <= 0:
                self._lose(lease, 'lease, phase or health grace expired')
                break
            lost = asyncio.create_task(lease.lost.wait())
            changed = asyncio.create_task(lease.deadline_changed.wait())
            try:
                # Wake immediately on confirmed loss or a changed deadline.
                await asyncio.wait((lost, changed), timeout=remaining,
                                   return_when=asyncio.FIRST_COMPLETED)
            finally:
                for task in (lost, changed):
                    if not task.done():
                        task.cancel()
                await asyncio.gather(lost, changed, return_exceptions=True)

    async def generate(self, payload, local_active, local_engines, *, prefer_remote=False):
        lease = self.lease
        if (not lease or not self._eligible(lease) or self._serves(lease, payload.get('model')) is None
                or type(payload.get('n', 1)) is not int or not 1 <= payload.get('n', 1) <= lease.max_n
                or lease.active >= lease.max_requests
                or (not prefer_remote and lease.active / lease.engines > local_active / max(1, local_engines))):
            return None  # Caller uses its unchanged local path.
        lease.active += 1
        named = payload.get('model')
        lease.active_by[named] = lease.active_by.get(named, 0) + 1
        request_id = uuid.uuid4().hex
        self.requests_in_flight[request_id] = lease
        request = watcher = None
        try:
            body = dict(payload, model=self._serves(lease, payload.get('model')))
            request = asyncio.create_task(
                self._polled_generation(lease, body, request_id, key=group_key(payload)) if lease.generation_poll
                else self._direct_generation(lease, body))
            watcher = asyncio.create_task(self._wait_lost(lease))
            done, _ = await asyncio.wait((request, watcher), return_when=asyncio.FIRST_COMPLETED)
            if watcher in done or lease.lost.is_set() or time.monotonic() >= self._deadline(lease):
                raise BorrowingProtocolError('borrowed service lost or lease expired')
            result = await request
            # Admission is token-fenced by the farm and weights cannot change
            # during an admitted request. Preserve the native response verbatim.
            if (not isinstance(result, dict) or not isinstance(result.get('choices'), list)
                    or len(result['choices']) != payload.get('n', 1)):
                raise BorrowingProtocolError('completion shape mismatch')
            # vLLM answers 200 with finish_reason 'abort' when its engine shuts
            # down (a spot preemption did this mid-step): retry the group, never
            # hand partial sequences to the batch.
            if any(isinstance(c, dict) and c.get('finish_reason') == 'abort' for c in result['choices']):
                raise BorrowingProtocolError('aborted completion')
            self._event('generated', service=lease.url, phase=self.phase, request_id=request_id)
            return result
        except asyncio.CancelledError:
            if self.request_failure_policy == 'fence':
                lease.ready = False
                lease.lost.set()
            raise
        except FarmBusy:
            # Refused before any work started: reroute the group (uncharged), keep the lease.
            from .hybrid_scheduler import REFUSED
            self._event('generation_refused', service=lease.url, request_id=request_id)
            return REFUSED
        except Exception as exc:
            if self.request_failure_policy == 'fence':
                lease.ready = False
                lease.lost.set()
                self._event('generation_failed', service=lease.url, reason=type(exc).__name__)
                return None
            if request_id in self.commit_cancelled:
                # The farm acknowledged cancelling this very request for us (cancel_remote_work): not a farm failure.
                self._event('generation_commit_cancelled', service=lease.url, request_id=request_id,
                            reason=type(exc).__name__)
                return None
            self._request_failed(lease, exc)
            return None
        finally:
            for pending in (request, watcher):
                if pending is not None and not pending.done():
                    pending.cancel()
            try:
                await asyncio.gather(*(t for t in (request, watcher) if t is not None), return_exceptions=True)
            finally:
                # Always released, even when a second cancel interrupts the wait above: a skipped decrement would
                # hold every lease.active == 0 drain (end(), _release) forever. Notify without awaiting the lock.
                self.requests_in_flight.pop(request_id, None)
                self.commit_cancelled.discard(request_id)
                lease.active -= 1
                lease.active_by[named] = lease.active_by.get(named, 1) - 1
                if lease.active_by[named] <= 0:
                    lease.active_by.pop(named, None)
                self._notify_soon()

    def _notify_soon(self):
        async def notify():
            async with self.changed:
                self.changed.notify_all()
        task = asyncio.get_running_loop().create_task(notify())
        _CANCELS.add(task)  # keep a reference until it ran
        task.add_done_callback(_CANCELS.discard)

    async def _direct_generation(self, lease, body):
        # REMOVE once every farm advertises generation_protocol 1 (rollout fallback for old farms).
        response = await self.http.post(lease.url + '/v1/completions', json=body, headers=lease.headers,
                                        timeout=self.settings.request_timeout)
        response.raise_for_status()
        return response.json()

    def _generation_log(self, event, key, **fields):
        journal = getattr(self, 'journal', None)
        if journal is not None:
            journal.record(event, key, **fields)
        else:
            self._event('generation_' + event, key=key, **fields)

    def _generation_headers(self, lease):
        journal = getattr(self, 'journal', None)
        return {**lease.headers, **(journal.headers if journal is not None else {})}

    def _generation_contract(self, lease, body):
        """What this group must be generated with; the farm refuses a mismatch."""
        contract = dict(model=body.get('model'),
                        adapter=(body.get('model') if lease.adapters else lease.adapter) if lease.digest else None,
                        compatibility_sha256=getattr(self, 'offered_contract', None) or self.required_contract,
                        renderer_date=os.environ.get('TTD_RENDERER_DATE') or None)
        return {k: v for k, v in contract.items() if v is not None}

    async def _polled_generation(self, lease, body, request_id, key=None, resume=False):
        """One group through the shared request protocol (request_protocol.drive, its Ticket and Config).

        REFUSED (farm full) is rerouted uncharged; LOST (polls failing and confirm_lost says the farm, not our
        path, is gone), a contract refusal, FAILED_INFRA or CANCELLED are charged as infrastructure failures.
        Generation groups are never moved for being queued: a farm admits at most the client's group cap.
        Request ids are fresh per attempt, so a late result from an abandoned farm is never taken.
        """
        from .request_protocol import Lost, Refused, State, Ticket, drive
        rpc = self.settings.external_pool_rpc_timeout
        key = key or request_id
        headers = self._generation_headers(lease)
        report = lambda event, **f: self._generation_log(event.replace('request_', ''), key, url=lease.url, **f)

        async def submit():
            response = await self.http.post(lease.url + '/skyrl/v1/generation/submit', headers=headers,
                                            json={'request_id': request_id, 'payload': body,
                                                  'contract': self._generation_contract(lease, body)},
                                            timeout=max(rpc, 30))
            if response.status_code in (429, 503):
                raise Refused(f'farm full ({response.status_code})')
            if response.status_code == 409 and 'contract mismatch' in response.text:
                raise Refused(f'farm refused the group contract: {response.text[:200]}', 3600, banned=True)
            response.raise_for_status()

        async def poll():
            response = await self.http.get(lease.url + f'/skyrl/v1/generation/result/{request_id}',
                                           headers=headers, params={'wait': LONG_POLL_S},
                                           timeout=LONG_POLL_S + max(rpc, 10))
            if response.status_code == 404:
                return None
            response.raise_for_status()
            return response.json()

        async def cancel():
            try:
                await self.http.post(lease.url + f'/skyrl/v1/generation/cancel/{request_id}', headers=headers,
                                     timeout=rpc)
            except Exception:
                pass  # best effort: the farm's request TTL cancels it anyway

        async def confirm_lost():
            """True only for a farm failure: it does not answer /health and discovery does not see it healthy."""
            try:
                if (await self.http.get(lease.url + '/health', timeout=rpc)).status_code == 200:
                    return False
            except Exception:
                pass
            check = getattr(self, 'path_check', None)
            return not (check and check(lease.url) == 'farm_ok')

        ticket = Ticket(request_id, lease.url)
        try:
            view = await drive(ticket, submit, poll, cancel, config=PROTOCOL, confirm_lost=confirm_lost,
                               resume=resume, report=report,
                               on_accept=lambda: report('acknowledged', request_id=request_id), poll_interval_s=min(5, self.settings.external_pool_heartbeat_seconds))
        except Refused as exc:
            if exc.banned:
                raise GenerationFailed(str(exc), 409, dead=True) from None
            raise FarmBusy(str(exc)) from None
        except Lost as exc:
            raise GenerationFailed(str(exc), dead=exc.kind != 'resume_unknown') from None
        except asyncio.CancelledError:
            task = asyncio.ensure_future(cancel())  # once, never awaited
            _CANCELS.add(task)
            task.add_done_callback(_CANCELS.discard)
            report('abandoned', reason='caller cancelled')
            raise
        if ticket.state == State.DONE:
            result = view.get('result')
            # Which farm and layout generated the group (each completion also carries it, next to its logprobs).
            stamps = {json.dumps(c.get('served_by'), sort_keys=True) for c in (result or {}).get('choices') or []
                      if isinstance(c, dict) and c.get('served_by')}
            report('served', request_id=request_id, served_by=[json.loads(stamp) for stamp in sorted(stamps)])
            return result
        error = view.get('error') or {}
        raise GenerationFailed(f'farm {ticket.state.value} the group: {error.get("detail")}', error.get('status'))

    async def _release(self, lease):
        lease.draining = True
        lease.ready = False
        acknowledged = False
        try:
            async with asyncio.timeout(self.settings.external_pool_release_timeout):
                async with self.changed:
                    await self.changed.wait_for(lambda: lease.active == 0)
                response = await self.http.post(lease.path + '/release_lease', headers=lease.headers,
                                               json={'lease_id': lease.lease_id}, timeout=self.settings.external_pool_release_timeout)
                response.raise_for_status()
                body = response.json()
                if body.get('state') != 'unleased' or body.get('released') is not True:
                    raise BorrowingProtocolError('release not acknowledged')
                acknowledged = True
        except Exception as exc:
            self._event('release_pending', service=lease.url, reason=type(exc).__name__)
        finally:
            if lease.heartbeat:
                lease.heartbeat.cancel()
                await asyncio.gather(lease.heartbeat, return_exceptions=True)
            if not acknowledged:
                self.uncertain_until = max(self.uncertain_until,
                    time.monotonic() + self.settings.external_pool_lease_seconds + self.settings.external_pool_rpc_timeout)
            self._event('released', service=lease.url, acknowledged=acknowledged)

    async def cancel_remote_work(self, reason):
        """Ask the leased farm to cancel every generation admitted under this lease (cancel_inflight_on_commit,
        before a commit drains). Best effort: returns the farm's count, or None when it could not be told (the
        drain then waits as before)."""
        lease = self.lease
        if lease is None or lease.lost.is_set():
            return 0
        # Mark the requests in flight on this lease BEFORE asking: the farm may fail them (and generate() see it)
        # before its 200 arrives. Unmarked again unless the farm acknowledges.
        marked = {rid for rid, held in self.requests_in_flight.items() if held is lease} - self.commit_cancelled
        self.commit_cancelled |= marked
        acknowledged = False
        try:
            response = await self.http.post(lease.url + '/skyrl/v1/lease/cancel_work', headers=lease.headers,
                                            json={'reason': reason}, timeout=self.settings.external_pool_rpc_timeout)
            if response.status_code == 200:
                # The farm cancelled everything it held under this lease (those submitted meanwhile included): the
                # requests in flight on it fail because of us, and generate() must not charge them to the farm.
                acknowledged = True
                self.commit_cancelled |= {rid for rid, held in self.requests_in_flight.items() if held is lease}
                return response.json().get('cancelled', 0)
            self._event('remote_cancel_refused', service=lease.url, status=response.status_code)
        except Exception as exc:
            self._event('remote_cancel_failed', service=lease.url, reason=type(exc).__name__)
        finally:
            if not acknowledged:
                self.commit_cancelled -= marked
        return None

    async def end(self, phase=None):
        async with self.lock:
            if phase is not None and self.phase != phase:
                return False  # Delayed cleanup must not end a newer phase.
            if self.lease:
                await self._release(self.lease)
            if self.phase_watchdog and self.phase_watchdog is not asyncio.current_task():
                self.phase_watchdog.cancel()
                await asyncio.gather(self.phase_watchdog, return_exceptions=True)
            self.phase_watchdog = None
            self.phase = self.model = self.lease = None
            return True
