"""Run-scoped ownership with independently committed sampling versions.

The controller heartbeat owns the reservation. Sampling-phase completion only
drains generation; it does not hand the farm to a different experiment.
"""
import asyncio
import time

from .borrowing import Borrower, BorrowingProtocolError, archive_digest


SWAP_CANCEL_GRACE_SECONDS = 120.0


def swap_drain_seconds() -> float:
    """How long a leased farm's groups in flight may run on before a per-adapter hot swap cancels them
    (SKYRL_ADAPTER_SWAP_DRAIN_SECONDS, default 900; 0 or less = wait without limit)."""
    import os
    try:
        return float(os.environ.get('SKYRL_ADAPTER_SWAP_DRAIN_SECONDS', '900'))
    except ValueError:
        return 900.0


class RunBorrower(Borrower):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.run_deadline = 0
        self.preparing = None
        self.run_watchdog = None
        self.closed = False
        self.phase_archive = None
        self.phase_expected_n = 1

    def retry_preparation(self):
        """Retry discovery/loss during a phase without delaying local requests."""
        if (self.closed or not self.phase or not self.urls or self.preparing is not None
                or self.phase_expected_n > self.settings.external_pool_max_n):
            return
        lease = self.lease
        if (lease and not lease.lost.is_set() and lease.attested
                and time.monotonic() < self._deadline(lease)):
            return
        self.preparing = asyncio.create_task(
            self._prepare(self.phase, self.model, self.phase_archive))

    def update_urls(self, model, urls):
        super().update_urls(model, urls)
        self.retry_preparation()

    def touch_run(self):
        if self.closed:
            return False
        self.run_deadline = time.monotonic() + self.settings.external_pool_lease_seconds
        if self.run_watchdog is None:
            self.run_watchdog = asyncio.create_task(self._watch_run())
        return True

    def _deadline(self, lease):
        return min(lease.valid_until, lease.health_deadline, self.run_deadline)

    def _eligible(self, lease):
        return (self.phase is not None and self.preparing is None
                # A reservation acquired during an adapted phase still serves
                # base weights until _prepare publishes and attests the adapter.
                and (self.model == self.config.model or lease.digest is not None)
                and super()._eligible(lease))

    def snapshot(self):
        result = super().snapshot()
        result.update(scope='run', owner_run=self.owner,
                      reserved=bool(self.lease and not self.lease.lost.is_set()
                                    and time.monotonic() < self._deadline(self.lease)),
                      preparing=self.preparing is not None)
        return result

    async def _watch_run(self):
        try:
            while not self.closed:
                remaining = self.run_deadline - time.monotonic()
                if remaining <= 0:
                    await self.close()
                    return
                self.retry_preparation()
                await asyncio.sleep(min(remaining, self.settings.external_pool_heartbeat_seconds))
        finally:
            self.run_watchdog = None

    async def reserve(self):
        """Called before trainers start, and again at a later phase after loss."""
        async with self.lock:
            if self.closed:
                return self.snapshot()
            self.touch_run()
            if self.lease and not self.lease.lost.is_set() and time.monotonic() < self._deadline(self.lease):
                return self.snapshot()
            if self.lease:
                await self._release(self.lease)
                self.lease = None
            await self._reconcile_acquire()
            if time.monotonic() < self.uncertain_until or not self.urls:
                return self.snapshot()
            try:
                async with asyncio.timeout(self.settings.external_pool_prepare_timeout):
                    await self._acquire('reservation', None, None)
            except (Exception, asyncio.CancelledError) as exc:
                self._event('unavailable', reason=type(exc).__name__)
                if self.lease:
                    await self._release(self.lease)
                    self.lease = None
                if isinstance(exc, asyncio.CancelledError):
                    raise
            return self.snapshot()

    async def begin(self, phase, model, archive=None, *, expected_n=1):
        async with self.lock:
            if self.closed:
                raise BorrowingProtocolError('reservation controller heartbeat expired')
            if self.phase:
                if self.phase != phase or self.model != model:
                    raise BorrowingProtocolError('another sampling phase is active')
                return self.snapshot()
            self.phase, self.model = phase, model
            self.phase_archive, self.phase_expected_n = archive, expected_n
            self.touch(phase)
            if expected_n <= self.settings.external_pool_max_n:
                # Local requests need not wait for cross-region upload/compile.
                self.preparing = asyncio.create_task(self._prepare(phase, model, archive))
            return self.snapshot()

    def replace_phase_archive(self, archives, model):
        """Model-level ingress hot swap: the open phase now publishes ``archives`` ({adapter name: tar}). A lease
        held here swaps at once (the member is ineligible while ``preparing``); a publication already running picks
        the new set up when it finishes (_prepare). Returns True when a swap was started here."""
        self.phase_archive, self.model = archives, model
        lease = self.lease
        if (self.closed or not self.phase or self.preparing is not None or lease is None or lease.lost.is_set()):
            return False
        self.preparing = asyncio.create_task(self._prepare(self.phase, model, archives))
        return True

    async def _prepare(self, phase, model, archive):
        try:
            await self.reserve()
            lease = self.lease
            if not lease or lease.lost.is_set() or self.phase != phase:
                return
            while True:
                if isinstance(archive, dict) and lease.adapters and not set(lease.adapters) <= set(archive):
                    # Hot swap of a multi-adapter lease (an adapter it holds was replaced): no new group is sent
                    # here (preparing), and the groups in flight finish first. The farm waits for them too before
                    # it loads an adapter, but its 'updating' window refuses requests and the upload below has a
                    # short timeout, so the wait is done here. It is BOUNDED (swap_drain_seconds): the groups still
                    # running then are the model's OTHER adapters' (the ingress cancelled the replaced adapter's at
                    # the replace), and a farm cannot load an adapter while any group runs, so they are cancelled
                    # on this farm only and the ingress scheduler generates them again, whole, on a farm that
                    # serves (one infra retry each; their client just waits longer). A farm that cannot be told
                    # is given up (lease lost, leased again with the new set).
                    lease.ready = lease.attested = False
                    self._event('adapter_swap_draining', service=lease.url, active=lease.active)
                    drained = lambda: lease.active == 0 or lease.lost.is_set() or self.phase != phase

                    async def drain():
                        async with self.changed:
                            await self.changed.wait_for(drained)
                    limit = swap_drain_seconds()
                    try:
                        await asyncio.wait_for(drain(), limit if limit > 0 else None)
                    except (TimeoutError, asyncio.TimeoutError):
                        reason = f'adapter swap: groups still running after {limit:.0f} s'
                        self._event('adapter_swap_drain_timeout', service=lease.url, active=lease.active,
                                    seconds=limit)
                        cancelled = await self.cancel_remote_work(reason)
                        self._event('adapter_swap_groups_cancelled', service=lease.url, cancelled=cancelled)
                        if cancelled is None:
                            raise BorrowingProtocolError('adapter swap drain timed out and the farm could not be '
                                                         'told to cancel') from None
                        try:
                            await asyncio.wait_for(drain(), SWAP_CANCEL_GRACE_SECONDS)
                        except (TimeoutError, asyncio.TimeoutError):
                            raise BorrowingProtocolError('adapter swap: cancelled groups did not unwind') from None
                    if lease.lost.is_set() or self.phase != phase:
                        raise BorrowingProtocolError('reservation lost during the adapter swap')
                    if isinstance(self.phase_archive, dict) and self.phase_archive is not archive:
                        archive = self.phase_archive        # replaced again while draining
                        continue
                await self._publish_phase(lease, phase, archive)
                current = self.phase_archive
                if (isinstance(archive, dict) and isinstance(current, dict) and current is not archive
                        and self.phase == phase and not lease.lost.is_set()):
                    archive = current                       # the phase's adapters changed during the publication
                    continue
                return
        except asyncio.CancelledError:
            if self.lease:
                self._lose(self.lease, 'publication cancelled')
            raise
        except Exception as exc:
            if self.lease:
                self._lose(self.lease, 'publication failed')
            self._event('unavailable', reason=type(exc).__name__)
        finally:
            self.preparing = None

    async def _publish_phase(self, lease, phase, archive):
        """Publish the phase's adapter(s) on the leased farm and attest them (one pass of _prepare)."""
        # A multi-adapter phase (archive: {adapter name: tar}) uploads its adapters one after another.
        budget = self.settings.external_pool_prepare_timeout * (len(archive) if isinstance(archive, dict) else 1)
        async with asyncio.timeout(budget):
            if isinstance(archive, dict):
                if await self._publish_adapters(lease, archive):
                    return
                if isinstance(self.phase_archive, dict) and self.phase_archive is not archive:
                    return  # an adapter was replaced meanwhile: _prepare publishes the new set before attesting
            elif archive:
                digest = await asyncio.to_thread(archive_digest, archive)
                if lease.digest == digest and lease.attested:
                    return
                lease.adapters = {}
                previous = lease.adapter if lease.digest is not None else None
                # Suppress heartbeat attestation during a version transition,
                # while continuing to renew ownership through compilation.
                lease.ready = lease.attested = False
                lease.digest = digest
                lease.adapter = 'borrow-' + lease.lease_id + '-' + digest
                params = {'lora_name': lease.adapter}
                if previous:
                    params['previous_lora_name'] = previous

                async def chunks():
                    with open(archive, 'rb') as stream:
                        while chunk := await asyncio.to_thread(stream.read, 1024**2):
                            yield chunk

                response = await self.http.post(lease.url + '/skyrl/v1/upload_lora_adapter',
                    params=params, headers={**lease.headers, 'X-Adapter-SHA256': digest},
                    content=chunks(), timeout=self.settings.external_pool_prepare_timeout)
                response.raise_for_status()
                receipt = response.json()
                if (receipt.get('sha256') != digest or receipt.get('lora_name') != lease.adapter
                        or len(set(receipt.get('loaded', []))) != self._farm_engines(lease)):
                    raise BorrowingProtocolError('incomplete adapter upload acknowledgement')
            elif lease.digest is not None:
                # Never treat an already-adapted reservation as a fresh base
                # bootstrap lease. Recovery must reconstruct the correct phase.
                raise BorrowingProtocolError('base bootstrap after adapter publication')
            response = await self.http.get(lease.url + '/status', headers=lease.headers,
                                           timeout=self.settings.external_pool_rpc_timeout)
            response.raise_for_status()
            self._verify(lease, response.json())
            if self.phase != phase or lease.lost.is_set() or time.monotonic() >= self._deadline(lease):
                raise BorrowingProtocolError('reservation lost during publication')
            lease.attested = True
            self._resume(lease)
            self._event('ready', service=lease.url, phase=phase, sha256=lease.digest,
                        engines=lease.engines)

    async def _publish_adapters(self, lease, archives):
        """Model-level ingress: publish EVERY adapter of the phase on the leased farm (farm max_loras >= their
        number), sequentially, each under the farm name 'borrow-<lease>-<sha256>'. The lease stays unattested, so
        it serves nothing, until the caller's /status check finds all of them on every engine. Returns True when
        the lease already holds exactly these adapters, attested.

        Hot swap: an adapter the lease holds that the phase no longer names was replaced on the ingress
        (replace_phase_archive). Each missing adapter is then uploaded with previous_lora_name = one such stale
        adapter's farm name, so the farm unloads the old version and the lease never holds more than its slots; the
        other adapters of the lease are not uploaded again. (_prepare let the lease's groups finish first.) A lease
        whose set cannot be reached that way (a single-adapter lease, or more stale adapters than new ones) is
        refused: the caller loses it and a fresh lease starts clean."""
        import hashlib
        digests = {name: await asyncio.to_thread(archive_digest, path) for name, path in archives.items()}
        wanted = {name: ('borrow-' + lease.lease_id + '-' + digest, digest) for name, digest in digests.items()}
        if lease.adapters == wanted and lease.attested:
            return True
        stale = sorted(name for name, held in lease.adapters.items() if wanted.get(name) != held)
        missing = [name for name in archives if lease.adapters.get(name) != wanted[name]]
        if (lease.digest is not None and not lease.adapters) or len(stale) > len(missing):
            raise BorrowingProtocolError('adapter set changed under a multi-adapter lease')
        lease.ready = lease.attested = False
        lease.adapter = ''
        lease.digest = hashlib.sha256('\n'.join(sorted(digests.values())).encode()).hexdigest()
        for name in missing:
            if isinstance(self.phase_archive, dict) and self.phase_archive is not archives:
                return False  # replaced meanwhile (its archive may be gone): the caller starts over on the new set
            path = archives[name]
            farm_name, digest = wanted[name]
            previous = stale.pop(0) if stale else None
            params = {'lora_name': farm_name}
            if previous is not None:
                params['previous_lora_name'] = lease.adapters[previous][0]

            async def chunks(path=path):
                with open(path, 'rb') as stream:
                    while chunk := await asyncio.to_thread(stream.read, 1024**2):
                        yield chunk

            response = await self.http.post(lease.url + '/skyrl/v1/upload_lora_adapter',
                params=params, headers={**lease.headers, 'X-Adapter-SHA256': digest},
                content=chunks(), timeout=self.settings.external_pool_prepare_timeout)
            response.raise_for_status()
            receipt = response.json()
            if (receipt.get('sha256') != digest or receipt.get('lora_name') != farm_name
                    or len(set(receipt.get('loaded', []))) != self._farm_engines(lease)):
                raise BorrowingProtocolError('incomplete adapter upload acknowledgement')
            if previous is not None:
                del lease.adapters[previous]
            lease.adapters[name] = wanted[name]
            self._event('adapter_published', service=lease.url, adapter=name, sha256=digest,
                        published=len(lease.adapters), of=len(wanted),
                        **({'replaced': previous} if previous is not None else {}))
        return False

    async def end(self, phase=None):
        """Stop this phase, retaining exclusive ownership across optimizer steps."""
        if phase is not None and phase != self.phase:
            return False
        # Cancel outside the lock: reserve() in the preparation task uses it.
        pending = self.preparing
        if pending and pending is not asyncio.current_task():
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
        async with self.lock:
            if phase is not None and phase != self.phase:
                return False
            self.phase = self.model = None  # Closes new remote admission first.
            self.phase_archive = None
            lease = self.lease
            if lease:
                async with self.changed:
                    await self.changed.wait_for(lambda: lease.active == 0)
            return True

    async def close(self):
        self.closed = True
        if self.lease:
            self._lose(self.lease, 'run closed')
        await self.end()
        async with self.lock:
            if self.lease:
                await self._release(self.lease)
                self.lease = None
        if self.run_watchdog and self.run_watchdog is not asyncio.current_task():
            self.run_watchdog.cancel()
            await asyncio.gather(self.run_watchdog, return_exceptions=True)
