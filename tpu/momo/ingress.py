"""One MOMO farm adapter's ingress: its committed adapter and a refcounted borrowing phase.

A remote-only ingress (local_notrain --driver ingress) routes /v1/completions to leased farms only inside a sampling
phase that has the committed adapter published on the farm (run_borrowing.RunBorrower._eligible,
multi_borrowing.MultiRunBorrower.begin), and it leases farms only while a phase is open (no admission lease in
ingress mode). A frozen client opens one phase per sampling step through borrowing_phase.sampling_phase; MOMO jobs
for one adapter overlap at random, so this session keeps ONE phase open while any job of the adapter is in flight:

    first job in      -> check the adapter is committed (upload it only if not: an upload ends any open phase),
                         end a stale phase of an earlier MOMO incarnation, then sampling_phase(begin + heartbeat)
    while jobs > 0    -> every heartbeat interval check /status that the phase is still the open one; if the ingress
                         lost it (restart, a concurrent upload) begin a new one
    last job out      -> after `linger` seconds without a job, end the phase (the ingress releases its farms)

Phase ids are '<prefix>-<cycle>' with prefix = momo-<hash(out_dir, adapter)>, stable across MOMO restarts, so a
restarted MOMO recognises and ends a phase its previous incarnation left open.

No-upload mode (tar_path None; MOMO-train's trainable adapters on a trainer's own ingress): the trainer commits the
adapter itself (save_weights_for_sampler pushes it to the farms), and an upload would retire it on a max_loras == 1
ingress. The session never uploads: it waits (up to upload_deadline) for /status to show a committed adapter, and a
refused first begin (409 while the trainer is updating) is retried within the same deadline while jobs wait.

Replace (MOMO v7-train; IngressSession.replace): a trainable adapter keeps ITS OWN frozen ingress and MOMO publishes
each new version there, by the same upload as the first commit: POST /skyrl/v1/upload_lora_adapter?lora_name=
frozen-<sha16 of the new tar>. A max_loras == 1 ingress takes a new name as the replacement of its committed adapter
(serving.Ingress.upload_adapter: previous = the committed version; it ends the open phase, waits until no request is
active, loads the tar, commits, retires the old name for good and deletes its archive). The leased farms get the new
adapter when the next phase begins, so replace() ends with recheck(): the holder sees the phase gone and opens a new
one at once. The caller makes sure nothing of this adapter generates during the upload (backends.AdapterTrainExpander
drains or kills its rollouts first), so the ingress has nothing to wait for.

Model-level ingress (ModelIngressSession; spec models.<m>.ingress 'model'): ONE ingress and ONE phase for all of a
model's adapters (local_notrain --driver ingress --adapter-tars; farm inference.max_loras >= their number). The
phase is open while any job of ANY of the model's adapters is in flight; before it opens the session checks every
adapter is committed on the ingress (uploads the missing ones). The ingress publishes all of them on each farm it
leases and balances requests over its farms; a job only names its adapter (job(adapter_name) yields its lora name).
Which adapter a parent uses is MOMO's draw and is never changed here.

Model-level replace (MOMO v7-train on a model ingress; ModelIngressSession.replace): a new version of ONE adapter is
uploaded with previous_lora_name = the name the ingress serves for that adapter now. A model ingress (its /status
says adapter_hot_swap) swaps just that adapter: the phase stays open, the model's other adapters keep generating,
requests that still name the old version are cancelled, and each leased farm takes the new tar over the old one once
its groups in flight have finished (serving.Ingress.replace_adapter_hot). Requests for the new name queue on the
ingress until a farm holds it. An ingress that was restarted serves the step-12 tars again; the next phase open then
uploads each adapter's current version over whichever of its earlier versions the ingress has.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import time
from contextlib import asynccontextmanager

import httpx

logger = logging.getLogger(__name__)

UPLOAD_RETRY_STATUSES = (409, 429)       # plus every 5xx and transport errors


def adapter_identity(tar_path: str) -> tuple[str, str]:
    """(lora name, sha256) exactly as the frozen client and local_notrain name a saved adapter."""
    h = hashlib.sha256()
    with open(tar_path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    digest = h.hexdigest()
    return f'frozen-{digest[:16]}', digest


def phase_prefix(namespace: str, adapter_name: str) -> str:
    return 'momo-' + hashlib.sha256(f'{namespace}|{adapter_name}'.encode()).hexdigest()[:12]


class IngressSession:
    def __init__(self, url: str, tar_path: str | None, *, prefix: str, expected_n: int, linger: float = 120.0,
                 check_seconds: float | None = None, upload_deadline: float = 1800.0, status_timeout: float = 10.0,
                 retry_delay: float = 5.0):
        self.url = url.rstrip('/')
        self.tar_path = tar_path
        self.no_upload = tar_path is None
        self.lora_name, self.digest = (None, None) if self.no_upload else adapter_identity(tar_path)
        self.prefix = prefix
        self.expected_n = expected_n
        self.linger = linger
        self.check_seconds = check_seconds or float(os.environ.get('SKYRL_BORROWING_HEARTBEAT_SECONDS', '30'))
        self.upload_deadline = upload_deadline
        self.status_timeout = status_timeout
        self.retry_delay = retry_delay
        self.jobs = 0
        self.cycle = 0
        self.phase_id: str | None = None
        self.phases_opened = 0
        self.uploads = 0
        self.holder: asyncio.Task | None = None
        self.error: BaseException | None = None
        self._opened: asyncio.Event | None = None
        self._wake: asyncio.Event | None = None
        self._recheck = False
        self._force_check = False          # replace(): check even with no job in flight (the upload ended the phase)
        self._adapter_lock: asyncio.Lock | None = None    # one _ensure_adapter at a time (holder vs replace)
        self.replaced = 0

    # ------------------------------------------------------------------ jobs
    @asynccontextmanager
    async def job(self):
        """Hold the adapter's phase open for one job. Raises if the adapter cannot be committed."""
        if self._wake is None:
            self._wake, self._opened = asyncio.Event(), asyncio.Event()
        self.jobs += 1
        try:
            if self.holder is None or self.holder.done():
                self.error = None
                self._opened.clear()
                self.holder = asyncio.create_task(self._hold(), name=f'momo-phase-{self.prefix}')
            self._wake.set()
            await self._opened.wait()
            if self.error is not None:
                raise RuntimeError(f'ingress {self.url}: {self.error}') from self.error
            yield self.lora_name
        finally:
            self.jobs -= 1
            self._wake.set()

    def recheck(self):
        """Check the phase at once instead of at the next heartbeat (MOMO-train v6: the trainer's save just ended it
        while this adapter's jobs stay in flight; their restarted parents need it reopened)."""
        self._recheck = True
        if self._wake is not None:
            self._wake.set()

    async def replace(self, tar_path: str, digest: str | None = None) -> str:
        """Commit a NEW version of this adapter (module docstring, Replace) and return its lora name. Idempotent: a
        tar the ingress already has committed is not uploaded again. From here on the session's adapter is the new
        tar (a later reopen checks / uploads that one). digest: the tar's sha256 when the caller already has it."""
        name, digest = (f'frozen-{digest[:16]}', digest) if digest else await asyncio.to_thread(adapter_identity,
                                                                                               tar_path)
        self.tar_path, self.no_upload, self.lora_name, self.digest = tar_path, False, name, digest
        await self._ensure_adapter()
        self.replaced += 1
        # The upload ended the open phase: reopen it now for the jobs in flight. With none in flight the holder ends
        # (the next job opens a phase) instead of believing, until its next heartbeat, in a phase the ingress closed.
        self._force_check = True
        self.recheck()
        return self.lora_name

    async def aclose(self):
        """End the phase now (run finished or stopped). The run's jobs are over (finished or cancelled), so whatever
        generation the ingress still has queued for this phase is orphaned: end it with cancel_generation."""
        if self.phase_id:
            await self._post_end(self.phase_id, cancel=True)
        holder = self.holder
        if holder is not None and not holder.done():
            holder.cancel()
            await asyncio.gather(holder, return_exceptions=True)

    # ------------------------------------------------------------------ phase holder
    async def _hold(self):
        from tpu.swarm.ray_train.borrowing_phase import sampling_phase
        reopening, delay = False, self.retry_delay
        first_until = time.monotonic() + self.upload_deadline     # no-upload mode: retry a refused first begin
        while True:
            try:
                await self._ensure_adapter()
                await self._end_stale_phase()
                self.cycle += 1
                phase_id = f'{self.prefix}-{self.cycle}'
                async with sampling_phase(self.url, expected_n=self.expected_n, phase_id=phase_id, strict=True):
                    self.phase_id = phase_id
                    self.phases_opened += 1
                    reopening, delay = True, self.retry_delay
                    logger.info('phase %s open on %s (%s, %d jobs)', phase_id, self.url, self.lora_name, self.jobs)
                    self._opened.set()
                    lost = await self._watch(phase_id)
                    # Before the end is sent (on leaving this block): a job arriving now waits for the next phase
                    # instead of sending requests into the one being ended.
                    self._opened.clear()
                    self.phase_id = None
                logger.info('phase %s %s on %s', phase_id, 'lost, reopening' if lost else 'ended', self.url)
                if self.jobs == 0:  # (lost with no job in flight: only after replace())
                    return          # synchronous with the task becoming done: job() then starts a new holder
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._opened.clear()
                self.phase_id = None
                if self.jobs > 0 and (reopening or (self.no_upload and time.monotonic() + delay < first_until)):
                    # Jobs already running on this adapter need a phase to be served: keep trying (their job
                    # timeout still bounds the wait) rather than leave them with none until the next job arrives.
                    logger.warning('ingress %s (%s): reopening failed (%s); %d jobs in flight, retrying in %.0f s',
                                   self.url, self.lora_name, exc, self.jobs, delay)
                    await asyncio.sleep(delay)
                    delay = min(60.0, delay * 2)
                    continue
                # First open of this holder (or nothing in flight): fail the waiting jobs, which are refunded.
                logger.warning('ingress %s (%s): %s', self.url, self.lora_name, exc)
                self.error = exc
                self._opened.set()
                return

    async def _watch(self, phase_id: str) -> bool:
        """Return False once no job has been in flight for `linger` s, True if the ingress no longer has the phase."""
        idle_since = None
        next_check = time.monotonic() + self.check_seconds
        while True:
            now = time.monotonic()
            if self.jobs == 0:
                idle_since = now if idle_since is None else idle_since
                if now - idle_since >= self.linger:
                    return False
            else:
                idle_since = None
            if now >= next_check or self._recheck:
                forced, self._recheck, self._force_check = self._recheck and self._force_check, False, False
                next_check = now + self.check_seconds
                if (self.jobs or forced) and not await self._phase_alive(phase_id):
                    return True
                continue
            wait = next_check - now
            if idle_since is not None:
                wait = min(wait, idle_since + self.linger - now)
            self._wake.clear()
            try:
                await asyncio.wait_for(self._wake.wait(), max(0.0, wait))
            except asyncio.TimeoutError:
                pass

    async def _status(self) -> dict:
        async with httpx.AsyncClient() as http:
            r = await http.get(self.url + '/status', timeout=self.status_timeout)
            r.raise_for_status()
            return r.json()

    async def _phase_alive(self, phase_id: str) -> bool:
        try:
            current = ((await self._status()).get('borrowing') or {}).get('phase')
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning('ingress %s status unavailable (%s); keeping phase %s', self.url, type(exc).__name__, phase_id)
            return True
        if current == phase_id:
            return True
        if current is None or current.startswith(self.prefix + '-'):
            logger.warning('ingress %s lost phase %s (now %s)', self.url, phase_id, current)
            return False
        # Another driver's phase (its begin refused ours). Requests are still served if it is this adapter's.
        logger.warning('ingress %s has foreign phase %s open; waiting for it to end', self.url, current)
        return True

    async def _end_stale_phase(self):
        try:
            current = ((await self._status()).get('borrowing') or {}).get('phase')
        except (httpx.HTTPError, ValueError):
            return
        if current and current.startswith(self.prefix + '-'):
            # Only a phase of an EARLIER MOMO process (none opened by this session yet) has orphaned generation to
            # cancel; a leftover phase of this process may still be serving jobs in flight (reopen with jobs > 0).
            first = self.phases_opened == 0
            logger.warning('ending stale phase %s on %s (%s)', current, self.url,
                           'earlier MOMO incarnation, cancelling its generation' if first else 'this run, not cancelling')
            await self._post_end(current, cancel=first)

    async def _post_end(self, phase_id: str, *, cancel: bool):
        """POST /borrowing/end. cancel_generation=True asks a lease-off ingress to cancel the generation still queued
        or running on it first (serving.end_borrowing): only for generation whose client is gone."""
        body = {'phase_id': phase_id}
        if cancel:
            body['cancel_generation'] = True
        try:
            async with httpx.AsyncClient() as http:
                await http.post(self.url + '/skyrl/v1/borrowing/end', json=body,
                                timeout=float(os.environ.get('SKYRL_BORROWING_RELEASE_TIMEOUT', '20')))
        except httpx.HTTPError as exc:
            logger.warning('ending phase %s on %s failed: %s', phase_id, self.url, type(exc).__name__)

    # ------------------------------------------------------------------ adapter
    async def _ensure_adapter(self):
        """The ingress runner committed the adapter at start (--adapter-tar); upload only if it is not committed
        (an upload ends the ingress's open phase and waits for in-flight generation). Transport errors, 409/429 and
        5xx are retried with backoff up to `upload_deadline`; other 4xx fail."""
        if self._adapter_lock is None:
            self._adapter_lock = asyncio.Lock()
        async with self._adapter_lock:
            await self._ensure_adapter_locked()

    async def _ensure_adapter_locked(self):
        await self._ensure_committed(self.lora_name, self.digest, self.tar_path)

    async def _ensure_committed(self, lora_name, digest, tar_path, replaces=()):
        """replaces (model-level ingress only): earlier names of this adapter; the one the ingress has committed is
        sent as previous_lora_name, so the upload replaces it (hot swap) instead of asking for another slot."""
        deadline, delay = time.monotonic() + self.upload_deadline, self.retry_delay
        while True:
            try:
                status = await self._status()
                committed = set(status.get('committed_adapters') or [])
                if status.get('committed'):
                    committed.add(status['committed'])
                if lora_name in committed or (self.no_upload and committed):
                    return
                if self.no_upload:
                    raise ValueError('no committed adapter yet (the trainer saves it for the sampler)')
                params = {'lora_name': lora_name}
                previous = next((name for name in replaces if name in committed), None)
                if previous is not None:
                    if not status.get('adapter_hot_swap'):
                        raise RuntimeError(f'ingress {self.url} cannot replace one adapter of several (no '
                                           'adapter_hot_swap in /status: not a model-level ingress of this package)')
                    params['previous_lora_name'] = previous
                self.uploads += 1
                logger.info('uploading %s (%s) to %s%s', lora_name, tar_path, self.url,
                            f', replacing {previous}' if previous else '')

                async def chunks():
                    with open(tar_path, 'rb') as stream:
                        while chunk := await asyncio.to_thread(stream.read, 1024 ** 2):
                            yield chunk
                async with httpx.AsyncClient(timeout=1800.0) as http:
                    r = await http.post(self.url + '/skyrl/v1/upload_lora_adapter', params=params,
                                        headers={'X-Adapter-SHA256': digest, 'Content-Type': 'application/x-tar'},
                                        content=chunks())
                if r.status_code < 400:
                    receipt = r.json()
                    if receipt.get('sha256') != digest or receipt.get('lora_name') != lora_name:
                        raise RuntimeError(f'ingress acknowledged {receipt!r}, expected {lora_name} / {digest}')
                    return
                if r.status_code not in UPLOAD_RETRY_STATUSES and r.status_code < 500:
                    raise RuntimeError(f'adapter upload {lora_name} rejected {r.status_code}: {r.text[:300]}')
                reason = f'{r.status_code} {r.text[:200]}'
            except httpx.HTTPStatusError as exc:
                reason = f'status {exc.response.status_code}'
            except (httpx.TransportError, ValueError) as exc:
                reason = f'{type(exc).__name__}: {exc}'
            if time.monotonic() + delay > deadline:
                raise RuntimeError(f'adapter {lora_name} not committed on {self.url}: {reason}')
            logger.warning('adapter %s on %s: %s; retrying in %.0f s', lora_name, self.url, reason, delay)
            await asyncio.sleep(delay)
            delay = min(60.0, delay * 2)


class ModelIngressSession(IngressSession):
    """One model-level ingress for all of a model's adapters (`tars`: adapter name -> tar): one refcounted phase
    shared by their jobs, every adapter committed before the phase opens. job(adapter_name) yields that adapter's
    lora name; the request then names it and the ingress routes it to any of its farms (all hold every adapter).

    MOMO v7-train (module docstring, Model-level replace): replace(adapter_name, tar) publishes a new version of one
    adapter; set_adapter() names the version an adapter is at without uploading (resume); before_ensure, when given,
    is awaited before every commit check (the publisher brings every adapter's current version up to date)."""

    def __init__(self, url: str, tars: dict[str, str], *, before_ensure=None, **kw):
        if not tars:
            raise ValueError('a model ingress needs at least one adapter')
        super().__init__(url, None, **kw)
        self.no_upload = False
        self.adapters = {name: adapter_identity(tar) + (tar,) for name, tar in tars.items()}   # (lora, sha256, tar)
        names = [lora for lora, _, _ in self.adapters.values()]
        if len(set(names)) != len(names):
            raise ValueError(f'model ingress {url}: two adapters are the same tar ({sorted(tars)})')
        self.lora_name = '+'.join(sorted(tars))            # logs only
        # adapter name -> the lora names of its EARLIER versions (newest first): what an upload may replace
        self.earlier: dict[str, list[str]] = {name: [] for name in tars}
        self.before_ensure = before_ensure

    @asynccontextmanager
    async def job(self, adapter_name: str):
        async with super().job():
            yield self.adapters[adapter_name][0]           # (read after the wait: the current version's name)

    def set_adapter(self, adapter_name: str, tar_path: str, digest: str | None = None) -> str:
        """`adapter_name` is now at the version in `tar_path` (nothing is uploaded here); returns its lora name."""
        lora, _, tar = self.adapters[adapter_name]
        if tar == tar_path:
            return lora
        new, digest = (f'frozen-{digest[:16]}', digest) if digest else adapter_identity(tar_path)
        if new != lora:
            if any(new == other for name, (other, _, _) in self.adapters.items() if name != adapter_name):
                raise ValueError(f'model ingress {self.url}: {adapter_name} would be the same tar as another adapter')
            self.earlier[adapter_name] = [lora] + [n for n in self.earlier[adapter_name] if n not in (lora, new)]
        self.adapters[adapter_name] = (new, digest, tar_path)
        return new

    async def replace(self, adapter_name: str, tar_path: str, digest: str | None = None) -> str:
        """Commit a NEW version of ONE adapter (hot swap on the model ingress) and return its lora name. Idempotent:
        a tar the ingress already has committed is not uploaded again. The phase is not touched."""
        if digest is None:
            digest = (await asyncio.to_thread(adapter_identity, tar_path))[1]
        if self._adapter_lock is None:
            self._adapter_lock = asyncio.Lock()
        async with self._adapter_lock:
            lora = self.set_adapter(adapter_name, tar_path, digest)
            await self._ensure_committed(lora, digest, tar_path, self.earlier[adapter_name])
        self.replaced += 1
        return lora

    async def _ensure_adapter_locked(self):
        # Before every phase open (first job, reopen after a lost phase): all adapters committed, in a fixed order.
        # Nothing is uploaded while the ingress has them (it committed the step-12 tars at start; a version
        # published since is still there unless the ingress restarted, and then it replaces its earlier version).
        if self.before_ensure is not None:
            await self.before_ensure()
        for name in list(self.adapters):
            lora_name, digest, tar = self.adapters[name]
            await self._ensure_committed(lora_name, digest, tar, self.earlier[name])
