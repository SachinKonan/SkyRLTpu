"""Run-scoped ownership with independently committed sampling versions.

The controller heartbeat owns the reservation. Sampling-phase completion only
drains generation; it does not hand the farm to a different experiment.
"""
import asyncio
import time

from .borrowing import Borrower, BorrowingProtocolError, archive_digest


class RunBorrower(Borrower):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.run_deadline = 0
        self.preparing = None
        self.run_watchdog = None
        self.closed = False
        self.phase_archive = None
        self.phase_expected_n = 1
        self.syncing = None          # make-before-break: the task loading a replaced adapter's new version

    def retry_preparation(self):
        """Retry discovery/loss during a phase without delaying local requests."""
        if (self.closed or not self.phase or not self.urls or self.preparing is not None
                or self.phase_expected_n > self.settings.external_pool_max_n):
            return
        lease = self.lease
        if (lease and not lease.lost.is_set() and lease.attested
                and time.monotonic() < self._deadline(lease)):
            return
        self.preparing = self._start_task('preparing', self._prepare(self.phase, self.model, self.phase_archive))

    def _start_task(self, slot, coroutine):
        """Run ``coroutine`` as this borrower's ``slot`` task ('preparing' or 'syncing').

        _prepare / _sync_adapters clear their slot in their own finally, but a task cancelled before its first step
        never runs its body: end() reached in the event-loop step that created the task (the reconcile pass handing
        an idle farm back, release_idle) left the slot set to a finished task, and every later acquire, publication
        and sync skipped the member for good. The done callback clears it then, and a publication that never ran
        loses the lease exactly as _prepare's own CancelledError handler does (the farm is released and leased
        again with the current set)."""
        task = asyncio.create_task(coroutine)

        def done(task):
            if getattr(self, slot) is not task:
                return                      # the coroutine ran: its finally cleared the slot
            setattr(self, slot, None)
            self._event('task_cancelled_before_start', service=getattr(self, 'url', None), task=slot)
            if slot == 'preparing' and self.lease:
                self._lose(self.lease, 'publication cancelled')
        task.add_done_callback(done)
        return task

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
                self.preparing = self._start_task('preparing', self._prepare(phase, model, archive))
            return self.snapshot()

    def replace_phase_archive(self, archives, model, spare=False):
        """Model-level ingress hot swap: the open phase now publishes ``archives`` ({adapter name: tar}).

        spare (the ingress, and so the farm, has a LoRA slot beyond the adapters, and the farm advertised
        capabilities.hot_swap): MAKE-BEFORE-BREAK. The lease keeps serving, nothing waits; _sync_adapters loads
        what is missing next to what is there and unloads a replaced version once its groups are done. Returns True
        when that was started here.
        Otherwise the lease swaps in place (the member is ineligible while ``preparing``: _prepare lets its groups
        finish, then replaces the adapter). A publication already running picks the new set up when it finishes, in
        both cases."""
        self.phase_archive, self.model = archives, model
        lease = self.lease
        if (self.closed or not self.phase or self.preparing is not None or lease is None or lease.lost.is_set()):
            return False
        if spare and lease.attested and self._make_before_break(lease, archives):
            self._start_sync()
            return True
        self.preparing = self._start_task('preparing', self._prepare(self.phase, model, archives))
        return True

    def _make_before_break(self, lease, archive):
        """This lease swaps adapters without a drain: the farm loads / unloads one adapter while it serves the
        others (capabilities.hot_swap) and the ingress keeps a LoRA slot beyond the phase's adapters."""
        return bool(lease.hot_swap and isinstance(archive, dict) and self._lora_slots_needed() > len(archive))

    def _start_sync(self):
        if self.syncing is None and self.lease is not None and self.phase:
            self.syncing = self._start_task('syncing', self._sync_adapters(self.lease, self.phase))

    def needs_sync(self):
        """make-before-break: the attested lease lacks an adapter the phase names, or still holds a replaced one
        (and no sync is running)."""
        lease, archive = self.lease, self.phase_archive
        if not (self.phase and lease and lease.attested and not lease.lost.is_set() and lease.adapters
                and self.preparing is None and self.syncing is None and self._make_before_break(lease, archive)):
            return False
        return bool(lease.retiring or set(archive) != set(lease.adapters))

    def _adapter_unwanted(self, name):
        """Hook: no request naming the (replaced) adapter ``name`` still waits for a farm (FarmBorrower asks its
        parent; a single borrower has no queue of its own)."""
        return True

    def _adapter_served(self, name):
        """Hook: this lease now serves ``name`` (FarmBorrower tells its parent)."""

    async def _upload_hot(self, lease, name, path):
        """Load one adapter on the leased farm, marked X-Hot-Swap: the farm neither pauses admission nor waits for
        its groups. Returns (name on the farm, sha256, receipt)."""
        digest = await asyncio.to_thread(archive_digest, path)
        farm_name = 'borrow-' + lease.lease_id + '-' + digest

        async def chunks():
            with open(path, 'rb') as stream:
                while chunk := await asyncio.to_thread(stream.read, 1024**2):
                    yield chunk

        response = await self.http.post(
            lease.url + '/skyrl/v1/upload_lora_adapter', params={'lora_name': farm_name}, content=chunks(),
            headers={**lease.headers, 'X-Adapter-SHA256': digest, 'X-Hot-Swap': '1'},
            timeout=self.settings.external_pool_prepare_timeout)
        response.raise_for_status()
        receipt = response.json()
        if (receipt.get('sha256') != digest or receipt.get('lora_name') != farm_name
                or receipt.get('hot_swap') is not True
                or len(set(receipt.get('loaded', []))) != self._farm_engines(lease)):
            raise BorrowingProtocolError('incomplete adapter upload acknowledgement')
        return farm_name, digest, receipt

    async def _unload_retiring(self, lease, name):
        """Ask the farm to unload the replaced adapter ``name`` (already out of lease.adapters, so no group is
        sent to it). True when it is gone; False when the farm still runs a request of it (it serves again and is
        asked later). The farm's answer is idempotent, so an unanswered call is simply repeated."""
        farm_name = lease.retiring[name][0]
        response = await self.http.post(lease.url + '/skyrl/v1/unload_lora_adapter', params={'lora_name': farm_name},
                                        headers=lease.headers, timeout=self.settings.external_pool_prepare_timeout)
        if response.status_code == 409 and 'in flight' in response.text:
            lease.adapters[name] = lease.retiring.pop(name)
            return False
        response.raise_for_status()
        if response.json().get('unloaded') != farm_name:
            raise BorrowingProtocolError('adapter unload not acknowledged')
        del lease.retiring[name]
        self._event('adapter_unloaded', service=lease.url, adapter=name, held=len(lease.adapters))
        return True

    async def _sync_adapters(self, lease, phase):
        """MAKE-BEFORE-BREAK on one leased farm (farm LoRA slots = the phase's adapters + a spare). The lease stays
        eligible throughout and nothing is drained, paused or cancelled:

          1. a replaced adapter (held, no longer named by the phase) keeps serving its groups in flight; once none
             runs on this lease and none waits for a farm, it leaves lease.adapters and the farm unloads it: its
             slot is free again;
          2. an adapter the phase names that the lease lacks is loaded into a free slot (X-Hot-Swap: the farm does
             not pause) and is served here from the farm's acknowledgement on;
          3. with no free slot (the spare still holds a replaced version whose groups run) a load WAITS for step 1:
             a later replacement of any adapter queues behind the occupied spare.

        Failed calls are retried; after three failures in a row the lease is given up (leased again with the
        current set)."""
        failures, waiting = 0, None
        slots = self._lora_slots_needed()
        try:
            while self.lease is lease and not lease.lost.is_set() and self.phase == phase:
                archive = self.phase_archive
                if not isinstance(archive, dict):
                    return
                try:
                    for name in sorted(n for n in lease.adapters if n not in archive):
                        if not lease.active_by.get(name) and self._adapter_unwanted(name):
                            lease.retiring[name] = lease.adapters.pop(name)
                    busy = False
                    for name in sorted(lease.retiring):
                        busy = not await self._unload_retiring(lease, name) or busy
                    stale = sorted(n for n in lease.adapters if n not in archive)
                    missing = [n for n in archive if n not in lease.adapters]
                    if not missing and not stale and not lease.retiring:
                        return
                    if missing and len(lease.adapters) + len(lease.retiring) < slots:
                        name, started = missing[0], time.monotonic()
                        farm_name, digest, receipt = await self._upload_hot(lease, name, archive[name])
                        lease.adapters[name] = (farm_name, digest)
                        failures, waiting = 0, None
                        self._event('adapter_published', service=lease.url, adapter=name, sha256=digest,
                                    published=len(lease.adapters), of=len(archive), hot_swap=True,
                                    seconds=round(time.monotonic() - started, 1))
                        self._adapter_served(name)
                        continue
                    failures = 0
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    failures += 1
                    self._event('adapter_sync_failed', service=lease.url, reason=type(exc).__name__,
                                failures=failures)
                    if failures >= 3:
                        raise
                    await asyncio.sleep(2)
                    continue
                state = (tuple(missing), tuple(stale))
                if missing and state != waiting:
                    waiting = state
                    self._event('adapter_swap_waiting_slot', service=lease.url, adapter=missing[0],
                                busy={n: lease.active_by.get(n, 0) for n in stale})
                # Woken by every request that ends on this lease; the poll covers requests waiting for a farm,
                # the farm still unwinding a request (busy) and a phase / archive change.
                async with self.changed:
                    try:
                        await asyncio.wait_for(self.changed.wait(), 2.0 if busy else 0.5)
                    except (TimeoutError, asyncio.TimeoutError):
                        pass
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if self.lease is lease:
                self._lose(lease, 'adapter sync failed')
            self._event('unavailable', reason=type(exc).__name__)
        finally:
            self.syncing = None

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
                    # short timeout, so the wait is done here, unbounded (the groups' own protocol bounds them).
                    lease.ready = lease.attested = False
                    self._event('adapter_swap_draining', service=lease.url, active=lease.active)
                    async with self.changed:
                        await self.changed.wait_for(lambda: lease.active == 0 or lease.lost.is_set()
                                                    or self.phase != phase)
                    if lease.lost.is_set() or self.phase != phase:
                        raise BorrowingProtocolError('reservation lost during the adapter swap')
                    if isinstance(self.phase_archive, dict) and self.phase_archive is not archive:
                        archive = self.phase_archive        # replaced again while draining
                        continue
                await self._publish_phase(lease, phase, archive)
                current = self.phase_archive
                if (isinstance(archive, dict) and isinstance(current, dict) and current is not archive
                        and self.phase == phase and not lease.lost.is_set()):
                    if lease.attested and self._make_before_break(lease, current):
                        return                              # it serves already: _sync_adapters loads the rest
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
        stale = sorted(name for name, held in lease.adapters.items() if wanted.get(name) != held)
        missing = [name for name in archives if lease.adapters.get(name) != wanted[name]]
        slots = max(self._lora_slots_needed(), len(archives))
        if not missing and lease.attested and len(lease.adapters) <= slots:
            return True    # (a replaced version may still sit in the spare slot: _sync_adapters unloads it later)
        if (lease.digest is not None and not lease.adapters) or len(lease.adapters) - len(stale) + len(missing) > slots:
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
        syncing = self.syncing
        if syncing and syncing is not asyncio.current_task():
            syncing.cancel()
            await asyncio.gather(syncing, return_exceptions=True)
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
