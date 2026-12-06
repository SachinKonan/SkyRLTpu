"""Generation-scoped leases on several farms for hybrid and remote-only clients.

One ``FarmBorrower`` (a ``RunBorrower`` pinned to a single URL) per candidate
farm keeps the existing acquire, heartbeat, adapter publication, health-grace
and release logic per lease. ``MultiRunBorrower`` presents the ``RunBorrower``
surface to the ingress.

Lease state machine, per farm (farm side, serving.py)::

    FREE --acquire(run)--> LEASED(run, adapter) --release | TTL expiry--> FREE

A run holds farms only while it has groups to generate: the number of leases
wanted follows outstanding generation work (``demand()``, set by the ingress),
capped by ``external_pool_target_leases``.

Invariants:
  * one member per URL; at most ``target`` leases held; acquisition is
    sequential, so at most one acquire is in flight at a time;
  * a farm serves only after the current adapter is attested on it
    (``RunBorrower._eligible``); a failed request never loses a lease
    (``request_failure_policy = 'probe'``);
  * a member holding a live lease survives candidate-list updates;
  * ``close()`` releases every lease; tokens are never serialized.

Nothing is acquired outside a sampling phase except the one admission lease
``reserve()`` takes at startup (none with ``external_pool_admission_lease`` off). Once a phase has generated at
least one group and no generation is outstanding, idle leases are released at
once (grading never needs a lease), and every lease is released at phase end.
A farm that returns or appears mid-phase is acquired as soon as demand exceeds
the held leases; the scheduler reroutes the groups of a farm that dies.
"""
import math
import random
import asyncio
import time

from .borrowing import BorrowingProtocolError, RemoteRequestRejected
from .generation_journal import group_key
from .run_borrowing import RunBorrower


class FarmBorrower(RunBorrower):
    request_failure_policy = 'probe'

    def __init__(self, parent, url):
        super().__init__(parent.config, parent.http, parent.report)
        self.parent = parent
        self.url = url
        self.urls = [url]
        self.owner = parent.owner
        self.offered_contract = None

    @property
    def journal(self):
        return self.parent.journal

    @property
    def path_check(self):
        return self.parent.path_check

    def update_urls(self, model, urls):
        raise BorrowingProtocolError('farm members are pinned to one URL')

    def _contract_accepted(self, sha):
        if self.parent.accepts(sha):
            self.offered_contract = sha
            return True
        return False

    def _contract_claim(self, sha):
        return sha

    def _eligible(self, lease):
        # A fresh base reservation must never serve an adapter phase.
        if self.phase_archive is not None and lease.digest is None:
            return False
        return super()._eligible(lease)

    def needs_publication(self):
        lease = self.lease
        return bool(self.phase and self.phase_archive is not None and lease and lease.digest is None
                    and not lease.lost.is_set() and self.preparing is None)

    def retry_preparation(self):
        # Only the parent's reconcile loop acquires; members retry publication
        # on a lease they already hold.
        if not self.parent.may_prepare(self):
            return
        if self.needs_publication():
            self.preparing = self._start_task('preparing', self._prepare(self.phase, self.model, self.phase_archive))
            return
        super().retry_preparation()

    def prepare_for_phase(self):
        """Acquire (if needed) and publish the phase adapter; awaited by reconcile."""
        if self.closed or not self.phase or self.preparing is not None:
            return None
        self.preparing = self._start_task('preparing', self._prepare(self.phase, self.model, self.phase_archive))
        return self.preparing

    async def release_idle(self, reason):
        """End this member's phase and hand the farm back (only when no group is running on it)."""
        lease = self.lease
        if lease is None or lease.active:
            return False
        await self.end()
        async with self.lock:
            lease = self.lease
            if lease is None or lease.active:
                return False
            await self._release(lease)
            self.lease = None
        self._event('member_released', service=self.url, reason=reason)
        return True

    def _lose(self, lease, reason):
        was_lost = lease.lost.is_set()
        super()._lose(lease, reason)
        if not was_lost:
            self.parent.wake.set()

    def _event(self, event, **fields):
        super()._event(event, **fields)
        if event == 'ready':
            self.parent._on_ready(self)
            self.parent.served.set()

    def _adapter_served(self, name):
        self.parent.served.set()
        self.parent.wake.set()

    def _adapter_unwanted(self, name):
        return self.parent.undispatched(name) == 0


class MultiRunBorrower:
    request_failure_policy = 'probe'

    def __init__(self, config, http, report=lambda *a, **kw: None):
        self.config = config
        self.settings = config.inference
        self.http = http
        self.report = report
        self.owner = config.run_id + ':' + __import__('uuid').uuid4().hex
        self.target = self.settings.external_pool_target_leases
        self.accepted = set(self.settings.external_pool_required_compatibility)
        self.learning = not self.accepted
        self.order = list(self.settings.external_pool_urls.get(config.model, []))
        self.members = {}
        for url in self.order:
            self.members[url] = FarmBorrower(self, url)
        self.phase = None
        self.model = None
        self.phase_archive = None
        self.phase_expected_n = 1
        self.closed = False
        self.ending = 0  # end() calls in progress (reopen_phase never races one)
        self.lock = asyncio.Lock()
        self.wake = asyncio.Event()
        self.served = asyncio.Event()        # set when a member starts serving a (new) adapter
        self.reconcile_task = None
        self.run_deadline = 0
        self.run_watchdog = None
        self.acquiring = None
        # Set by the ingress: () -> groups queued or running remotely, and () -> groups completed.
        self.demand = None
        self.completed = None
        # Set by the ingress: (adapter name) -> its generation requests on the ingress, queued or running
        # (make-before-break: a replaced adapter stays loaded while one of them still waits for a farm).
        self.pending_for = None
        self.phase_completed_at_begin = 0
        self.phases_begun = 0
        # Set by the ingress: GenerationJournal (restart reclaim, transition log) and
        # path_check(url) -> 'farm_ok' | 'farm_down' | 'unknown' from discovery.
        self.journal = None
        self.path_check = None
        self.reclaim_task = None
        # Low-priority (yielding) runs: farm url -> monotonic deadline. A yielded farm gets no new
        # groups and is not re-acquired; it is released once idle, or released with its in-flight
        # groups cancelled at the deadline (they reroute to other farms or wait). Set by the
        # supervisor through POST /skyrl/v1/borrowing/services {"yield": [...]}; normal trainers never
        # receive it, so their behaviour is unchanged.
        self.yielding = {}
        self.yield_supervised_at = None  # last supervisor update; None = not a low-priority run
        # Fair acquisition: each run starts its candidate walk at a different farm and
        # retries with jitter, so runs released together do not race for the same farm.
        self.rng = random.Random(self.owner)

    # -- surface shared with RunBorrower ----------------------------------
    @property
    def urls(self):
        return list(self.order)

    @property
    def required_contract(self):
        return next(iter(self.accepted)) if len(self.accepted) == 1 else None

    @required_contract.setter
    def required_contract(self, value):
        # The ingress learns the local serving identity from its engines; a
        # remote-only ingress has none, so only configured/learned hashes count.
        if value and not self.accepted:
            self.accepted.add(value)

    @property
    def lease(self):
        for member in self.members.values():
            if member.lease and member._eligible(member.lease):
                return member.lease
        for member in self.held():
            return member.lease
        return None

    @property
    def preparing(self):
        return next((m.preparing for m in self.members.values() if m.preparing is not None), None)

    def _eligible(self, lease):
        return any(m.lease is lease and m._eligible(lease) for m in self.members.values())

    def accepts(self, sha):
        return sha in self.accepted or (self.learning and not self.accepted)

    def held(self):
        return [m for m in self.members.values() if m.lease and not m.lease.lost.is_set()
                and time.monotonic() < m._deadline(m.lease)]

    def eligible_members(self):
        return [m for m in self.members.values() if m.lease and m._eligible(m.lease)]

    def eligible_pools(self):
        # The scheduler routes groups by this list: a farm being handed back gets no new groups.
        return [(m.url, m.lease.max_requests) for m in self.eligible_members() if m.url not in self.yielding]

    def farm_leases(self):
        """Per-farm lease view for the grading transport (tokens included)."""
        result = []
        for member in self.members.values():
            lease = member.lease
            if not lease or lease.lost.is_set():
                continue
            result.append(dict(farm_id=member.url, url=member.url, token=lease.token,
                               eligible=member._eligible(lease), capacity=lease.max_requests))
        return result

    def may_prepare(self, member):
        return member in self.held()

    def _event(self, event, **fields):
        try:
            self.report('borrow_' + event, **fields)
        except Exception:
            pass

    def _on_ready(self, member):
        sha = member.offered_contract
        if not sha:
            return
        if self.learning and not self.accepted:
            self.accepted.add(sha)
            self._event('contract_learned', service=member.url, compatibility_sha256=sha)
        elif sha not in self.accepted and member.lease:
            member._lose(member.lease, 'incompatible contract learned')

    def snapshot(self):
        held = self.held()
        eligible = self.eligible_members()
        first = eligible[0].lease if eligible else (held[0].lease if held else None)
        leases = []
        for member in self.members.values():
            lease = member.lease
            if not lease:
                continue
            archive = self.phase_archive if isinstance(self.phase_archive, dict) else None
            current = lambda name: archive is None or name in archive
            leases.append(dict(url=member.url, ready=lease.ready, attested=lease.attested,
                               preparing=member.preparing is not None, lost=lease.lost.is_set(),
                               draining=lease.draining, active=lease.active,
                               # adapters: the CURRENT versions this farm serves. draining_adapters: replaced
                               # versions still loaded there (make-before-break) -> their groups in flight on it.
                               # loading_adapters: current versions it does not hold yet.
                               adapters=sorted(n for n in lease.adapters if current(n)),
                               draining_adapters={n: lease.active_by.get(n, 0)
                                                  for n in sorted({*lease.adapters, *lease.retiring})
                                                  if n in lease.retiring or not current(n)},
                               loading_adapters=sorted(n for n in (archive or {}) if n not in lease.adapters)
                               if lease.adapters else [],
                               make_before_break=member._make_before_break(lease, archive),
                               valid_for=max(0, round(member._deadline(lease) - time.monotonic(), 1))))
        return dict(phase=self.phase, ready=bool(eligible), service=first.url if first else None,
                    adapter_sha256=first.digest if first else None,
                    engines=sum(m.lease.engines for m in eligible), active=sum(m.lease.active for m in held),
                    scope='run', owner_run=self.owner, reserved=bool(held),
                    preparing=any(m.preparing is not None for m in self.members.values()),
                    remote_only=self.settings.remote_only, target=self.target, held=[m.url for m in held],
                    candidates=list(self.order), accepted_compatibility=sorted(self.accepted),
                    leases=leases)

    def update_urls(self, model, urls):
        if not self.settings.external_pool_updates:
            raise BorrowingProtocolError('service list updates are disabled')
        if model != self.config.model:
            raise BorrowingProtocolError('service list model mismatch')
        from dataclasses import replace
        settings = replace(self.settings, external_pool_urls={model: urls})
        replace(self.config, inference=settings).validate()
        self.order = list(urls)
        for url in urls:
            if url not in self.members:
                self.members[url] = FarmBorrower(self, url)
        for url in list(self.members):
            member = self.members[url]
            if url in self.order or member in self.held() or member.preparing is not None:
                continue
            del self.members[url]
        self.wake.set()

    YIELD_SUPERVISOR_TIMEOUT = 90.0

    def yield_farms(self, urls, grace_seconds):
        """Mark farms another run needs; an empty list withdraws every earlier yield."""
        now, urls = time.monotonic(), set(urls or [])
        self.yield_supervised_at = now
        for url in list(self.yielding):
            if url not in urls:
                del self.yielding[url]
        for url in urls:
            self.yielding.setdefault(url, now + max(0.0, float(grace_seconds)))
        self.wake.set()

    async def _yield_one(self, member, deadline):
        lease = member.lease
        if lease is None:
            return
        busy = lease.active
        if busy and time.monotonic() < deadline:
            return  # let in-flight groups finish until the grace runs out
        if not busy:
            await member.release_idle('yielded to another run')
            self._event('member_yielded', service=member.url, cancelled_groups=0)
            return
        # The farm's release cancels this lease's generations (they requeue here), waits for them to drain
        # and only then frees the farm: a clean hand-back, no expiry or quarantine. Not acknowledged ->
        # keep the lease (heartbeats continue) and retry on the next reconcile tick.
        try:
            response = await self.http.post(lease.path + '/release_lease', headers=lease.headers,
                                            json={'lease_id': lease.lease_id}, timeout=60)
            response.raise_for_status()
            if response.json().get('released') is not True:
                raise BorrowingProtocolError('release not acknowledged')
        except Exception as exc:
            self._event('member_yield_release_failed', service=member.url, reason=type(exc).__name__)
            return
        member._lose(lease, 'yielded to another run')
        await member.end()
        member.lease = None
        self._event('member_yielded', service=member.url, cancelled_groups=busy)

    async def _yield_held(self):
        if (self.yield_supervised_at is not None
                and time.monotonic() - self.yield_supervised_at > self.YIELD_SUPERVISOR_TIMEOUT):
            # Dead-man switch: the supervisor that decides what we may hold went quiet. Hand everything back.
            now = time.monotonic()
            for member in self.held():
                self.yielding.setdefault(member.url, now)
            self._event('yield_supervisor_lost', held=[m.url for m in self.held()])
        jobs = [self._yield_one(m, self.yielding[m.url]) for m in list(self.held()) if m.url in self.yielding]
        await asyncio.gather(*jobs, return_exceptions=True)

    def touch(self, phase):
        return any([m.touch(phase) for m in self.members.values()]) or phase == self.phase

    def touch_run(self):
        if self.closed:
            return False
        self.run_deadline = time.monotonic() + self.settings.external_pool_lease_seconds
        for member in self.members.values():
            member.touch_run()
        if self.run_watchdog is None:
            self.run_watchdog = asyncio.create_task(self._watch_run())
        if self.reconcile_task is None:
            self.reconcile_task = asyncio.create_task(self._reconcile_loop())
        return True

    async def _watch_run(self):
        try:
            while not self.closed:
                remaining = self.run_deadline - time.monotonic()
                if remaining <= 0:
                    self._event('run_expired')
                    await self.close()
                    return
                await asyncio.sleep(min(remaining, self.settings.external_pool_heartbeat_seconds))
        finally:
            self.run_watchdog = None

    # -- reconciliation ---------------------------------------------------
    async def _reconcile_loop(self):
        try:
            while not self.closed:
                self.wake.clear()
                try:
                    await self._reconcile_once()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    self._event('reconcile_error', reason=type(exc).__name__)
                try:
                    await asyncio.wait_for(self.wake.wait(), timeout=self.settings.external_pool_heartbeat_seconds
                                           * self.rng.uniform(.8, 1.2))
                except (TimeoutError, asyncio.TimeoutError):
                    pass
        finally:
            self.reconcile_task = None

    def outstanding(self):
        return self.demand() if self.demand else None

    def generated_this_phase(self):
        return self.completed() - self.phase_completed_at_begin if self.completed else 0

    def wanted(self):
        """Leases to hold now: one for admission before the first phase (unless
        external_pool_admission_lease is off), none between phases, and inside a phase enough for the
        outstanding groups."""
        if self.phase is None:
            admission = getattr(self.settings, 'external_pool_admission_lease', True)
            return 0 if self.phases_begun or not admission else 1
        outstanding = self.outstanding()
        if outstanding is None:
            return self.target
        if outstanding == 0:
            # Before the first group of the phase is generated, keep one farm ready.
            return 0 if self.generated_this_phase() > 0 else 1
        per_farm = max(1, self.settings.external_pool_max_concurrent_requests)
        # Farms differ in size (requests_per_engine x engines: v6e-8 4, v4-32 8), so count what the held leases
        # really take, largest first, and size any missing farms like the smallest one held.
        caps = sorted((max(1, getattr(m.lease, 'max_requests', None) or per_farm) for m in self.held()), reverse=True)
        need = covered = 0
        for cap in caps:
            if covered >= outstanding:
                break
            covered += cap
            need += 1
        if covered < outstanding:
            need += math.ceil((outstanding - covered) / (min(caps) if caps else per_farm))
        return min(self.target, max(1, need))

    async def _release_surplus(self):
        held = self.held()
        surplus = len(held) - self.wanted()
        if surplus <= 0:
            return
        # Release idle farms only; a farm still generating keeps its lease until its groups finish.
        for member in sorted(held, key=lambda m: m.lease.active)[:surplus]:
            if member.lease and not member.lease.active:
                await member.release_idle('generation finished' if self.phase else 'no sampling phase')

    async def _reconcile_once(self):
        if self.closed:
            return
        for member in self.held():
            member.touch_run()
            if self.phase is not None and member.phase == self.phase and member.url not in self.yielding:
                member.retry_preparation()
                if member.needs_sync():        # make-before-break: load a new version / unload a replaced one
                    member._start_sync()
        await self._yield_held()
        await self._release_surplus()
        order = list(self.order)
        if order:
            shift = self.rng.randrange(len(order))
            order = order[shift:] + order[:shift]
        for url in order:
            if self.closed or len(self.held()) >= self.wanted():
                break
            member = self.members.get(url)
            if (member is None or member in self.held() or member.preparing is not None
                    or member.closed or url in self.yielding):
                continue
            if time.monotonic() < member.uncertain_until:
                # An ambiguous acquire (no reply in time: e.g. the farm queued it behind another run's upload)
                # fences the farm until the farm acknowledges /cancel_acquire. Only reserve() asked for that, and
                # this loop never reached reserve() for a fenced member: it stayed fenced forever. Ask every pass,
                # under the member lock that reserve() holds around its acquire: a locked member's acquire may be
                # in flight in an overlapping pass (reserve() runs one next to this loop), never cancel that one.
                if not member.pending_acquire or member.lock.locked():
                    continue
                async with member.lock:
                    await member._reconcile_acquire()
                if time.monotonic() < member.uncertain_until:
                    continue
            self.acquiring = url
            try:
                if self.phase is not None and member.phase == self.phase:
                    # Lost mid-phase: re-acquire and republish through _prepare,
                    # exactly as a single RunBorrower recovers.
                    pending = member.prepare_for_phase()
                    if pending is not None:
                        await asyncio.gather(pending, return_exceptions=True)
                else:
                    await member.reserve()
            finally:
                self.acquiring = None
            if member.lease and not member.lease.lost.is_set():
                self._event('member_acquired', service=url, held=len(self.held()), target=self.target)
                if self.phase is not None and not self.closed and member.phase != self.phase:
                    try:
                        await member.begin(self.phase, self.model, self.phase_archive,
                                           expected_n=self.phase_expected_n)
                    except BorrowingProtocolError as exc:
                        self._event('member_begin_failed', service=url, reason=str(exc))
        self._event('reconcile', held=[m.url for m in self.held()], target=self.target, wanted=self.wanted(),
                    candidates=len(self.order), eligible=[m.url for m in self.eligible_members()],
                    preparing=[m.url for m in self.members.values() if m.preparing is not None])

    async def reserve(self):
        async with self.lock:
            if self.closed:
                return self.snapshot()
            self.touch_run()
        await self._reconcile_once()  # admission before the first phase; current demand inside one
        return self.snapshot()

    # -- sampling phases ----------------------------------------------------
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
            self.phases_begun += 1
            self.phase_completed_at_begin = self.completed() if self.completed else 0
            for member in self.held():
                try:
                    await member.begin(phase, model, archive, expected_n=expected_n)
                except BorrowingProtocolError as exc:
                    self._event('member_begin_failed', service=member.url, reason=str(exc))
            self.wake.set()
            return self.snapshot()

    def replace_adapter(self, previous, version, archive, *, model, spare=False):
        """Model-level ingress, per-adapter hot swap (serving.Ingress.replace_adapter_hot): the committed adapter
        ``previous`` became ``version`` (archive path). The open phase keeps its id; from now on it publishes the
        new set. A farm leased later gets the new set from the start. Outside a phase nothing is done: the next
        begin publishes the committed set. Returns the number of members that started loading / swapping.

        spare (make-before-break): every member loads ``version`` next to what it serves and stays eligible
        (RunBorrower._sync_adapters); ``previous`` stays loaded there for its groups in flight and is unloaded as
        soon as they are done, which frees the spare slot. A request is routed to a farm that serves the adapter it
        names (generate).
        No spare (or a farm without capabilities.hot_swap): the member swaps in place (leaves the scheduler's farm list, lets its groups in
        flight finish, uploads ``version`` over ``previous``, rejoins when the farm attests the new set)."""
        if self.phase is None or not isinstance(self.phase_archive, dict):
            return 0
        archives = {name: path for name, path in self.phase_archive.items() if name != previous}
        archives[version] = archive
        self.phase_archive, self.model = archives, model
        swapping = 0
        for member in self.members.values():
            if member.phase == self.phase:
                swapping += bool(member.replace_phase_archive(archives, model, spare))
        self.wake.set()
        self._event('adapter_replaced', phase=self.phase, previous=previous, adapter=version, swapping=swapping,
                    make_before_break=bool(spare))
        return swapping

    def serving(self, name):
        """Eligible members whose lease serves the client adapter ``name`` now."""
        return [m for m in self.eligible_members()
                if m.url not in self.yielding and m._serves(m.lease, name) is not None]

    def undispatched(self, name):
        """Requests naming ``name`` that the ingress holds and no farm runs yet (queued, or between two farms)."""
        if self.pending_for is None:
            return 0
        running = sum(m.lease.active_by.get(name, 0) for m in self.members.values() if m.lease)
        return max(0, self.pending_for(name) - running)

    # How long a group whose adapter the scheduler's farm does not hold waits here for a farm that does (it keeps
    # the scheduler slot it was given, and nothing queues behind it) before it goes back to the queue's head.
    ROUTE_WAIT_SECONDS = 20.0

    async def _route(self, member, named):
        """Make-before-break: the farm the scheduler picked may not hold the adapter this group names (a new
        version it is still loading, or a replaced one it never had or already unloaded). Return a farm that does
        and has room; None after ROUTE_WAIT_SECONDS without one (the group is handed back uncharged). A replaced
        adapter that no leased farm holds any more is refused (409), exactly as a retired one is on admission."""
        deadline, phase = time.monotonic() + self.ROUTE_WAIT_SECONDS, self.phase
        while True:
            if member.lease and member._eligible(member.lease) and member._serves(member.lease, named) is not None:
                return member
            others = [m for m in self.serving(named) if m.lease.active < m.lease.max_requests]
            if others:
                return min(others, key=lambda m: m.lease.active / max(1, m.lease.max_requests))
            held = any(m.lease and not m.lease.lost.is_set() and named in m.lease.adapters
                       for m in self.members.values())
            if not held and isinstance(self.phase_archive, dict) and named not in self.phase_archive:
                raise RemoteRequestRejected(409, f'adapter {named} was replaced and is no longer loaded on any farm')
            if time.monotonic() >= deadline or self.phase != phase or self.closed:
                return None
            self.served.clear()
            try:
                await asyncio.wait_for(self.served.wait(), 0.25)
            except (TimeoutError, asyncio.TimeoutError):
                pass

    async def wait_served(self, name, timeout):
        """True as soon as one eligible farm serves ``name``. False after ``timeout`` seconds, at the phase's end,
        or when no farm is leased any more (nothing is loading it: a farm leased later gets it with its set)."""
        deadline, phase = time.monotonic() + timeout, self.phase
        while not self.serving(name):
            if (time.monotonic() >= deadline or self.phase != phase or self.closed
                    or not any(m.phase == phase for m in self.held())):
                return False
            self.served.clear()
            try:
                await asyncio.wait_for(self.served.wait(), min(2.0, max(0.05, deadline - time.monotonic())))
            except (TimeoutError, asyncio.TimeoutError):
                pass
        return True

    async def cancel_remote_work(self, reason):
        """cancel_inflight_on_commit: every held farm cancels the work admitted under our lease. Returns
        {farm url: cancelled count, or None when that farm could not be told}."""
        members = self.held()
        counts = await asyncio.gather(*(m.cancel_remote_work(reason) for m in members), return_exceptions=True)
        return {m.url: (None if isinstance(c, BaseException) else c) for m, c in zip(members, counts)}

    def phase_state(self):
        """What reopen_phase needs to undo a cut-off end()."""
        return self.phase, {url: (m.phase, m.model, m.phase_archive, m.phase_expected_n)
                            for url, m in self.members.items()}

    def reopen_phase(self, saved):
        """Undo an end() that was cancelled part-way (cancel_inflight_on_commit: a commit drain timed out).

        RunBorrower.end closes each member's remote admission (phase = None) before it waits for the member's
        groups, so a cancelled end() leaves this phase open with closed members: every group would get None until
        the next successful commit. Reopen the members that end() closed, for the phase that is still open; a phase
        whose end() completed stays ended (the client's next begin reopens it). Nothing is reopened while another
        end() is in progress (it is closing the phase anyway), and closed or yielding members stay closed."""
        phase, members = saved
        if phase is None or self.phase != phase or self.ending or self.closed:
            return False
        for url, (member_phase, model, archive, expected_n) in members.items():
            member = self.members.get(url)
            if (member is not None and member_phase == phase and member.phase is None and not member.closed
                    and url not in self.yielding):
                member.phase, member.model = member_phase, model
                member.phase_archive, member.phase_expected_n = archive, expected_n
                member.touch(member_phase)
        self.wake.set()  # reconcile retries any publication end() cancelled
        self._event('phase_reopened', phase=phase)
        return True

    async def end(self, phase=None):
        if phase is not None and phase != self.phase:
            return False
        self.ending += 1
        try:
            await asyncio.gather(*(m.end(phase) for m in list(self.members.values())), return_exceptions=True)
            async with self.lock:
                if phase is not None and phase != self.phase:
                    return False
                ended, self.phase, self.model = self.phase, None, None
                self.phase_archive = None
                # A member reopened meanwhile (reopen_phase) must not keep the ended phase: the next begin would
                # find it 'another sampling phase'.
                for member in self.members.values():
                    if ended is not None and member.phase == ended:
                        member.phase = member.model = member.phase_archive = None
        finally:
            self.ending -= 1
        await asyncio.gather(*(m.release_idle('sampling phase ended') for m in list(self.members.values())),
                             return_exceptions=True)
        if self.journal is not None and self.reclaim_task is None:
            self.journal.discard_unused()
        return True

    async def close(self):
        self.closed = True
        for task in (self.reconcile_task, self.run_watchdog):
            if task and task is not asyncio.current_task():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        await asyncio.gather(*(m.close() for m in list(self.members.values())), return_exceptions=True)
        self._event('closed', released=[m.url for m in self.members.values()])

    # -- generation ---------------------------------------------------------
    def _choose(self, farm):
        if farm is not None:
            member = self.members.get(farm)
            if farm in self.yielding:
                return None
            return member if member and member.lease and member._eligible(member.lease) else None
        eligible = [m for m in self.eligible_members() if m.url not in self.yielding]
        return min(eligible, key=lambda m: m.lease.active / max(1, m.lease.max_requests)) if eligible else None

    async def reclaim(self):
        """After a restart: re-poll groups the previous incarnation left on farms (drive(resume=True), run identity)."""
        journal = self.journal
        if journal is None or not journal.open:
            return 0
        from .borrowing import LONG_POLL_S, PROTOCOL
        from .request_protocol import Lost, State, Ticket, drive

        async def one(key, entry):
            url, request_id = entry.get('url'), entry.get('request_id')

            async def poll():
                response = await self.http.get(url + f'/skyrl/v1/generation/result/{request_id}',
                                               headers=journal.headers, params={'wait': LONG_POLL_S},
                                               timeout=LONG_POLL_S + 10)
                if response.status_code == 404:
                    return None
                response.raise_for_status()
                return response.json()

            async def nothing():
                pass
            ticket = Ticket(request_id, url)
            try:
                view = await drive(ticket, nothing, poll, nothing, config=PROTOCOL, resume=True, poll_interval_s=2)
            except Lost as exc:
                journal.record('reclaim_missing', key, url=url, request_id=request_id, reason=exc.kind)
                return
            if ticket.state == State.DONE:
                journal.reclaimed(key, view.get('result'), url=url, request_id=request_id)
            else:
                journal.record('reclaim_missing', key, url=url, request_id=request_id, reason=ticket.state.value)

        pending = dict(journal.open)
        await asyncio.gather(*(one(k, e) for k, e in pending.items()), return_exceptions=True)
        return len(pending)

    def start_reclaim(self):
        if self.journal is not None and self.journal.open and self.reclaim_task is None:
            async def run():
                try:
                    await self.reclaim()
                finally:
                    self.reclaim_task = None
            self.reclaim_task = asyncio.create_task(run())
        return self.reclaim_task

    async def generate(self, payload, local_active=0, local_engines=0, *, prefer_remote=True, farm=None):
        key = group_key(payload)
        if self.journal is not None:
            cached = self.journal.take_cached(key)
            if cached is not None:
                return cached  # finished on a farm while the previous client incarnation was down
        member = self._choose(farm)
        if member is None:
            return None
        named = payload.get('model')
        if member.lease.adapters and member._serves(member.lease, named) is None:
            member = await self._route(member, named)
            if member is None:
                from .hybrid_scheduler import REFUSED
                return REFUSED
        try:
            result = await member.generate(payload, 0, 0, prefer_remote=True)
            if isinstance(result, dict) and self.journal is not None:
                self.journal.deliver(key, url=member.url)
            return result
        except RemoteRequestRejected:
            raise
        finally:
            self.wake.set()  # demand changed: release a finished farm or acquire for a rerouted group
