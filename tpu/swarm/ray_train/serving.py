"""One Ray Serve endpoint over independent, role-fenced TPU engines."""
# Keep concrete Request annotations: Ray rewrites the FastAPI method signatures.

import asyncio
import hashlib
import json
import os
from pathlib import Path
import re
import time
import uuid

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
import httpx
import ray
from ray import serve

from .commands import inference_command, inference_environment
from .config import Config
from .events import emit
from .request_protocol import Config as Config_protocol
from .process import Process

# Payload key (popped by Engine.generate, never sent to vLLM): the ingress's cancel epoch at admission. An engine
# cancel_inflight(epoch) cancels only completions admitted at or before that epoch, so a cancel that arrives late
# (its caller timed out) can never reach work admitted after it, e.g. a successor lease's.
CANCEL_EPOCH_KEY = '_skyrl_cancel_epoch'
# One engine's cancel_inflight may take this long; a stalled engine is reported and skipped (the drain bound is the
# backstop).
ENGINE_CANCEL_TIMEOUT_S = 10
# cancel_inflight_on_commit: each commit drain (the borrower's end(), then this ingress's active == 0) fails with a
# 503 after this long instead of holding admission closed behind work that does not stop.
COMMIT_DRAIN_TIMEOUT_S = 120
# Fire-and-forget helper tasks (notify_soon), referenced until they ran.
_BACKGROUND = set()


class GenerationRequestError(Exception):
    """A rejected request, safe to propagate through Ray without killing a farm."""
    def __init__(self, status_code, detail):
        super().__init__(status_code, detail)
        self.status_code, self.detail = status_code, detail


def request_error(exc):
    # RayTaskError carries the original cause even when it cannot subclass it.
    cause = exc.cause if isinstance(exc, ray.exceptions.RayTaskError) else exc
    return cause if isinstance(cause, GenerationRequestError) else None


# Make-before-break replace: how long the upload waits for the FIRST farm to serve the new version before it
# answers (the swap itself goes on in the background on every farm; nothing else waits meanwhile). Long, because a
# replace that finds the spare slot occupied queues until the older version's groups are done; below the client's
# own upload timeout (tpu.momo: 1800 s).
HOT_SWAP_FIRST_FARM_SECONDS = float(os.environ.get('SKYRL_HOT_SWAP_FIRST_FARM_SECONDS', '1500'))


def adapter_name(name):
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", name):
        raise ValueError("invalid adapter name")
    return name


@ray.remote(num_cpus=0)
class Catalog:
    def __init__(self, expected_ips, restart_limit):
        self.expected = set(expected_ips)
        self.replicas = {}
        self.version = None
        self.versions = set()
        self.starts = {}
        self.restart_limit = restart_limit
        self.fatal_error = None

    def fail(self, reason):
        if self.restart_limit == 0 and self.fatal_error is None:
            self.fatal_error = reason

    def quarantine(self, reason):
        self.fatal_error = self.fatal_error or reason

    def claim(self, ip):
        if ip not in self.expected:
            raise RuntimeError("refusing to initialize inference on a trainer host")
        self.starts[ip] = self.starts.get(ip, 0) + 1
        self.replicas.pop(ip, None)
        if self.starts[ip] > self.restart_limit + 1:
            raise RuntimeError(f"inference restart budget exhausted on {ip}")

    def register(self, ip, instance, versions=None):
        if ip not in self.expected:
            raise RuntimeError('retired inference engine cannot register')
        if versions is not None and set(versions) != self.versions:
            return False
        self.replicas[ip] = dict(ip=ip, instance=instance, registered=time.time())
        return True

    def restrict(self, keys):
        keys = set(keys)
        if not keys or not keys <= self.expected:
            raise ValueError('engine transition must retain a nonempty subset')
        self.expected = keys
        self.replicas = {k: v for k, v in self.replicas.items() if k in keys}
        self.starts = {k: v for k, v in self.starts.items() if k in keys}

    def commit(self, version, previous=None):
        self.version = version
        if previous:
            self.versions.discard(previous)
        self.versions.add(version)

    def retire(self, version, current=None):
        """An adapter was unloaded without a replacement (make-before-break: the replaced version's slot is free)."""
        self.versions.discard(version)
        if self.version == version:
            self.version = current

    def snapshot(self):
        return dict(fatal_error=self.fatal_error, version=self.version, versions=sorted(self.versions), expected=sorted(self.expected), replicas=list(self.replicas.values()), starts=self.starts,
                    exhausted=[ip for ip, count in self.starts.items() if count > self.restart_limit+1])


@serve.deployment(num_replicas=1, max_ongoing_requests=32,
                  health_check_period_s=10, health_check_timeout_s=75,   # > check_health's 60 s HTTP timeout
                  ray_actor_options={"num_cpus": 8, "resources": {"TPU": 4}})
class Engine:
    async def __init__(self, raw_config, prepared, catalog, head, slot=0, host_index=None):
        self.config = Config.from_dict(raw_config)
        self.ip = ray.util.get_node_ip_address()
        self.catalog = catalog
        # Training actors reserve their four TPU resources before Serve starts.
        # This second check fails closed even if an unexpected placement occurs.
        if self.ip not in prepared or prepared[self.ip]["role"] != "inference":
            raise RuntimeError("inference was scheduled outside its designated role")
        self.slot = slot
        self.key = self.ip if self.config.engines_per_host == 1 else f"{self.ip}:{self.config.ports.engine + slot}"
        await catalog.claim.remote(self.key)
        info = prepared[self.ip]
        group = list(info.get("group") or [self.ip])
        if group[0] != self.ip:
            raise RuntimeError("engine replica must run on its group's first host")
        self.group = group
        self.root, self.source = Path(info["root"]), Path(info["source"])
        self.run = self.root / "runs" / self.config.run_id
        self.engine_run = self.run / f"engine-slot-{slot}"
        (self.engine_run / "loras").mkdir(parents=True, exist_ok=True)
        self.instance = uuid.uuid4().hex
        self.serving_identity = None
        if self.config.inference.external_pool_attestation:
            from .serving_identity import identity
            self.serving_identity = identity(self.config, self.root, self.source, info['snapshot'])
        self.version = None
        self.lock = asyncio.Lock()
        self.retiring = False
        self.http = httpx.AsyncClient(timeout=self.config.inference.request_timeout)
        self.head = f"http://{head}:{self.config.ports.inference}"
        self.url = f"http://127.0.0.1:{self.config.ports.engine + slot}"
        # Host index for the controlled engine seed: this host's position among the run's inference hosts. deploy()
        # passes it: each engine is bound with only its own host's entry of `prepared`, so counting here gave 0 on
        # every host (all hosts of a multi-host farm repeated the same engine seeds; found 2026-11-16).
        if host_index is None:
            inference_ips = sorted(ip for ip, item in prepared.items() if item.get("role") == "inference")
            host_index = inference_ips.index(self.ip) if self.ip in inference_ips else 0
        command = inference_command(self.config, self.root, self.source, Path(info["snapshot"]), self.engine_run, group=self.group, slot=slot,
                                    host_index=host_index)
        environment = inference_environment(self.config, self.root, self.engine_run, head=head, group=self.group, slot=slot)
        from .launch_contract import write_launch_contract
        write_launch_contract(self.run / f"launch-inference-{slot}.json", command, environment,
                              extra_keys=self.config.inference.engine_env)
        service_cpus = None
        if self.config.grading_pool:
            # Services stay off the shared grading core pool.
            from tpu.science.core_pool import layout
            _, service_cpus, _ = layout(self.config.grading_service_cpus)
        elif self.config.science_routing_evaluator == 'parallel-v2':
            from tpu.science.routing_resources import host_partition
            _, service_cpus = host_partition()
        elif self.config.science_placement_runtime == 'cpu300-4g-v1':
            from tpu.science.placement_resources import partition
            _, service_cpus = partition(self.config.science_placement_slots_per_host,
                                        cpus_per_case=self.config.science_placement_cpus_per_case)
        elif self.config.grading_families:
            from tpu.science.farm_resources import partition
            _, service_cpus = partition(self.config.grading_families)
        if service_cpus is not None:
            command = ['taskset', '--cpu-list', ','.join(map(str, service_cpus)), *command]
        self.process = Process(command, self.run / f"engine-{self.instance}.log", environment, self.source)
        deadline = time.monotonic() + self.config.ready_timeout
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"vLLM exited {self.process.poll()}; see {self.process.log}")
            try:
                result = await self.http.get(self.url + "/v1/models", timeout=5)
                if result.status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            await asyncio.sleep(2)
        else:
            raise RuntimeError("vLLM startup deadline exceeded")
        while True:
            state = await catalog.snapshot.remote()
            versions = state["versions"]
            for version in versions:
                await self.ensure_adapter(version)
            if await catalog.register.remote(self.key, self.instance, versions):
                break
        emit(self.run / "inference-events.jsonl", "engine_ready", ip=self.ip, slot=slot, tp=self.config.inference.tp, instance=self.instance)

    async def identity(self):
        return self.serving_identity

    async def ensure_adapter(self, version):
        if version == self.config.model:
            return
        adapter_name(version)
        async with self.lock:
            # max_loras > 1: requests alternate between a lease's resident adapters; remember each one checked.
            known = self.__dict__.setdefault('known_versions', set())
            if self.version == version or version in known:
                return
            models = await self.http.get(self.url + "/v1/models")
            models.raise_for_status()
            if version not in {m["id"] for m in models.json()["data"]}:
                archive = self.engine_run / f"{version}.reload.tar"
                async with self.http.stream("GET", self.head + f"/adapters/{version}/archive") as response:
                    response.raise_for_status()
                    with archive.open("wb") as output:
                        async for chunk in response.aiter_bytes():
                            output.write(chunk)
                async def chunks():
                    with archive.open("rb") as stream:
                        while chunk := stream.read(1024**2):
                            yield chunk
                response = await self.http.post(self.url + "/skyrl/v1/upload_lora_adapter",
                    params={"lora_name": version}, content=chunks())
                response.raise_for_status()
                archive.unlink()
            self.version = version
            if self.config.inference.max_loras > 1:
                known.add(version)

    async def cancel_inflight(self, epoch=None):
        """Disconnect in-flight completions so vLLM aborts the work: every one, or with ``epoch`` only those the
        ingress admitted at or before that cancel epoch (CANCEL_EPOCH_KEY)."""
        pending = [task for task, tag in list(getattr(self, 'pending', {}).items())
                   if not task.done() and (epoch is None or tag is None or tag <= epoch)]
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        return dict(key=self.key, cancelled=len(pending))

    async def generate(self, payload):
        if self.retiring:
            raise RuntimeError('engine is retired')
        epoch = payload.pop(CANCEL_EPOCH_KEY, None) if isinstance(payload, dict) else None
        await self.ensure_adapter(payload["model"])
        if not hasattr(self, 'pending'):
            self.pending = {}  # in-flight completion task -> its cancel epoch
        request = asyncio.create_task(self.http.post(self.url + "/v1/completions", json=payload))
        self.pending[request] = epoch
        try:
            response = await request
            response.raise_for_status()
        except asyncio.CancelledError:
            request.cancel()
            raise
        except httpx.HTTPError as exc:
            if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in (400, 404, 413, 422, 429):
                raise GenerationRequestError(exc.response.status_code,
                    'Inference engine rejected the generation request') from exc
            # Preserve the local engine error before Ray wraps the exception or
            # the VM disappears. Never include request headers or prompt text.
            detail = dict(ip=self.ip, instance=self.instance, error=str(exc),
                          engine_returncode=self.process.poll())
            if isinstance(exc, httpx.HTTPStatusError):
                detail.update(status_code=exc.response.status_code,
                              response_body=exc.response.text[:4096])
            try:
                with self.process.log.open('rb') as stream:
                    stream.seek(0, 2)
                    stream.seek(max(0, stream.tell() - 8192))
                    detail['engine_log_tail'] = stream.read(8192).decode(errors='replace')
            except OSError as log_error:
                detail['engine_log_error'] = str(log_error)
            message = 'Inference generation failed: ' + json.dumps(detail, sort_keys=True)
            try:
                emit(self.run / 'inference-events.jsonl', 'generation_failed', **detail)
            except OSError:
                print(message, flush=True)
            raise RuntimeError(message) from exc
        finally:
            self.pending.pop(request, None)
        result = response.json()
        # Which run, hardware and engine produced these tokens. A borrower
        # returns a farm's response verbatim, so the trainer can attribute
        # sampler/trainer logprob gaps to the farm that sampled them. The
        # stamp is diagnostic and never fails a generation.
        config = getattr(self, 'config', None)
        if config is not None and isinstance(result, dict):
            identity = getattr(self, 'serving_identity', None) or {}
            served_by = dict(run_id=config.run_id, accelerator=config.accelerator,
                             tp=config.inference.tp, engine=getattr(self, 'key', None),
                             compatibility_sha256=identity.get('sha256'), runtime_sha256=identity.get('runtime_sha256'),
                             runtime=identity.get('runtime'))
            for choice in result.get('choices') or []:
                if isinstance(choice, dict):
                    choice['served_by'] = served_by
        return result

    async def tokenize(self, payload):
        if payload.get("model") != self.config.model:
            raise ValueError("tokenization model does not match engine")
        response = await self.http.post(self.url + "/tokenize", json=payload)
        response.raise_for_status()
        return response.json()

    async def check_health(self):
        if self.retiring:
            return  # Intentional shutdown must not trigger Serve auto-recovery.
        if self.process.poll() is not None:
            raise RuntimeError("vLLM subprocess died")
        # 60 s, not 5: after an n=32 completion with logprobs (~22k tokens per sequence) vLLM's event loop is busy
        # 15-27 s building the response, and 2-3 such stalls in a row made Serve kill a healthy engine; with
        # restart_limit 0 that exited the whole farm (tvg 2026-11-23: v5p h05/h06/6op6-h00/h15). A hung engine is
        # still caught, in ~3-4 min instead of ~30 s.
        response = await self.http.get(self.url + "/health", timeout=60)
        response.raise_for_status()

    async def retire(self):
        self.retiring = True
        await asyncio.to_thread(self.process.stop)
        if self.process.poll() is None:
            raise RuntimeError('retired inference subprocess remains alive')
        return dict(key=self.key, stopped=True)

    def __del__(self):
        if hasattr(self, "process"):
            self.process.stop()


app = FastAPI()


@serve.deployment(num_replicas=1, max_ongoing_requests=1024, ray_actor_options={"num_cpus": 1})
@serve.ingress(app)
class Ingress:
    def __init__(self, raw_config, engines, catalog, inference_ips, engine_models=None, engine_capacities=None):
        self.config = Config.from_dict(raw_config)
        self.engine_capacities = engine_capacities
        self.engines = list(engines) if isinstance(engines, (list, tuple)) else [engines]
        self.next_engine = 0
        self.next_model_engine = {}
        self.engine_models = engine_models
        self.catalog = catalog
        self.ips = inference_ips
        self.engine_urls = [f"http://{s['ip']}:{s['port']}" for s in self.config.engine_slots(inference_ips)]
        self.run = Path(self.config.root).expanduser() / "runs" / self.config.run_id
        self.archives = self.run / "uploads"
        self.archives.mkdir(parents=True, exist_ok=True)
        self.version = None
        self.versions = set()
        self.retired = set()
        self.active = 0
        self.updating = False
        self.condition = asyncio.Condition()
        self.upload_lock = asyncio.Lock()
        self.lease = None
        # Cancellation tombstones live for this ingress incarnation. Expiring
        # them could allow an arbitrarily delayed acquire to grant afterward.
        self.acquire_requests = {}
        self.inflight = set()
        self.inflight_leases = {}
        # Tracked generation tasks (a subset of inflight) and why a tracked task was cancelled, for the error the
        # caller sees (cancel_inflight_on_commit / lease cancel_work).
        self.generation_tasks = set()
        self.generation_models = {}  # generation task -> the model (adapter) its request names
        # Generation tasks whose HTTP caller went away (they keep running: a disconnect must not hide work from the
        # drains). A replaced adapter's are cancelled at once: nobody is left to take a group of retired weights.
        self.abandoned = set()
        # Farm: adapters the lease unloaded whose engine unload is not confirmed on every engine yet (retried).
        self.pending_unloads = set()
        # Each engine cancel we issue targets the current epoch and starts a new one; requests carry their
        # admission epoch to the engine (CANCEL_EPOCH_KEY), so only requests of a cancelled epoch are clean cancels.
        # Seeded from the clock, +1 per cancel: monotonic across ingress restarts, so an abandoned cancel_inflight(epoch)
        # RPC from a previous ingress incarnation that the (still alive) engines run late can't hit the new one's work.
        self.engine_epoch = time.time_ns()
        self.commit_cancel_reason = None
        self.commit_cancel_retry = False  # a farm could not be told: ask again on the next straggler round
        # Bounds (instance attributes: Serve pickles this class with a copy of the module globals).
        self.engine_cancel_timeout_s = ENGINE_CANCEL_TIMEOUT_S
        self.commit_drain_timeout_s = COMMIT_DRAIN_TIMEOUT_S
        self.hot_swap_first_farm_s = HOT_SWAP_FIRST_FARM_SECONDS
        self.cancel_reasons = {}
        from .generation_jobs import GenerationJobs
        # Acknowledged, polled generation (/skyrl/v1/generation/*); same admission as /v1/completions.
        self.generation_jobs = GenerationJobs()
        # Runs refused while the farm was leased, oldest first: the next free lease goes
        # to the run that has waited longest (owner -> [first_seen, last_seen]).
        self.lease_waiters = {}
        self.phase_counters = {}
        self.quarantined = False
        self.compatibility = None
        self.http = httpx.AsyncClient(timeout=self.config.inference.request_timeout)
        self.borrower = None
        self.borrowing_instance = uuid.uuid4().hex
        self.remote_only = self.config.inference.remote_only
        self.multi_farm = self.remote_only or self.config.inference.external_pool_target_leases > 1
        report = lambda event, **fields: emit(self.run / 'inference-events.jsonl', event, **fields)
        if self.config.borrows_inference:
            from .borrowing import Borrower
            from .run_borrowing import RunBorrower
            if self.multi_farm:
                from .multi_borrowing import MultiRunBorrower
                borrower_type = MultiRunBorrower
            else:
                borrower_type = RunBorrower if self.config.inference.external_pool_lease_scope == 'run' else Borrower
            self.borrower = borrower_type(self.config, self.http, report)
        self.lease_watchdog = (asyncio.create_task(self.watch_orphaned_lease())
                               if self.config.inference.require_lease else None)
        self.grading = None
        if self.config.inference_only and self.config.grading_families:
            from .grading_service import GradingService
            self.grading = GradingService(self.config, inference_ips, report)
        elif self.config.trainer_serves_grading:
            # MOMO-train trainer: its hosts' grading pools serve the shared grading list like a farm's.
            from .grading_service import GradingService, grading_node_ips
            self.grading = GradingService(self.config, grading_node_ips(self.config.grading_families), report)
        self.scheduler = None
        if self.config.inference.external_pool_scheduler:
            from .hybrid_scheduler import HybridScheduler
            if self.multi_farm:
                # One pool per eligible farm, alongside any local engines.
                # Hybrid requests retain local fallback on farm failure.
                self.scheduler = HybridScheduler(len(self.engines), 0, lambda: True, report,
                    farms=self.borrower.eligible_pools,
                    alert_seconds=self.config.inference.external_pool_queue_alert_seconds,
                    on_remote_failure=lambda key: report('remote_farm_failed', service=key),
                    max_remote_failures=Config_protocol.from_env().max_infra_retries)
                if hasattr(self.borrower, 'journal'):
                    import os
                    from .generation_journal import GenerationJournal, registry_path_check
                    # Every generation transition is journaled; a restarted client reclaims finished groups.
                    self.borrower.journal = GenerationJournal(self.run, self.config.run_id, report)
                    if os.environ.get('SKYRL_FARM_REGISTRY'):
                        self.borrower.path_check = registry_path_check(os.environ['SKYRL_FARM_REGISTRY'])
                    self.borrower.start_reclaim()
                if hasattr(self.borrower, 'pending_for'):
                    self.borrower.pending_for = self.requests_naming
                if hasattr(self.borrower, 'demand'):
                    # Generation-scoped leases follow outstanding remote generation work.
                    scheduler = self.scheduler
                    self.borrower.demand = lambda: len(scheduler.waiters) + scheduler.snapshot()['remote_active']
                    self.borrower.completed = lambda: sum(v for k, v in scheduler.completed.items() if k != 'local')
            else:
                self.scheduler = HybridScheduler(len(self.engines), self.config.inference.external_pool_max_concurrent_requests,
                    lambda: bool(self.borrower and self.borrower.lease and self.borrower._eligible(self.borrower.lease)),
                    report)

    def requests_naming(self, model):
        """Generation requests on this ingress (queued or running) that name ``model``."""
        return sum(1 for task, named in self.generation_models.items() if named == model and not task.done())

    def require_lease(self, lease_id, *, allow_expired=False):
        if self.quarantined:
            raise HTTPException(503, 'farm quarantined pending owned runtime recycle')
        if not self.config.inference.require_lease:
            return
        lease = self.lease
        if not lease or not lease_id or lease_id != lease["lease_id"]:
            raise HTTPException(409, "missing or stale lease ID")
        if not allow_expired and (lease["releasing"] or time.monotonic() >= lease["deadline"]):
            raise HTTPException(409, "lease is expired or draining")

    def notify_soon(self):
        """Wake condition waiters without awaiting the lock here (safe inside a cancelled task's finally)."""
        async def notify():
            async with self.condition:
                self.condition.notify_all()
        task = asyncio.get_running_loop().create_task(notify())
        _BACKGROUND.add(task)
        task.add_done_callback(_BACKGROUND.discard)

    def cancel_tasks_once(self, tasks, reason=None):
        """Cancel each not-yet-cancelled tracked task once: a second cancel() landing while a task unwinds could
        interrupt its finally. Records the reason for the caller's 409 only when one is given."""
        count = 0
        for task in tasks:
            if task.done() or task.cancelling():
                continue
            if reason is not None:
                self.cancel_reasons[task] = reason
            task.cancel()
            count += 1
        return count

    def engine_cancel_error(self, epoch):
        """True when a request admitted in cancel epoch ``epoch`` failed after an engine cancel_inflight we issued
        for that epoch (lease-expiry cancel, the owner's cancel_work, a commit cancel): a clean cancel, not an engine
        failure, so it never reaches catalog.fail (fatal on restart_limit 0 farms). Requests admitted after the
        cancel are later epochs and fail as before; with no cancel issued this is always False."""
        return epoch < self.engine_epoch

    def engine_payload(self, index, method, payload, epoch):
        """The payload for engine ``index``, tagged with the admission epoch when that engine can be cancelled."""
        if method != 'generate' or getattr(self.engines[index], 'cancel_inflight', None) is None:
            return payload
        return dict(payload, **{CANCEL_EPOCH_KEY: epoch})

    async def cancel_engines(self, lease=None):
        """Disconnect the local engines' in-flight completions admitted so far (this cancel epoch) so vLLM aborts
        them; those requests then count as cancelled, not as engine failures (engine_cancel_error).

        An engine cancel kills ALL of that engine's completions, so with a ``lease`` it runs only while that lease
        still holds the farm, under the condition lock: a handoff (acquire_lease grants under it) and every new
        admission wait until the engines were told, so a new owner's work is never cancelled. The engines are
        told concurrently, so the lock is held at most ENGINE_CANCEL_TIMEOUT_S in total. A call abandoned at that
        bound may still run on the engine later, but it carries this cancel's epoch: work admitted after it (a new
        owner's included) is a later epoch, which Engine.cancel_inflight leaves alone."""
        cancels = [c for c in (getattr(engine, 'cancel_inflight', None) for engine in self.engines) if c is not None]
        if not cancels:
            return 0

        async def one(cancel, epoch):
            try:
                async with asyncio.timeout(self.engine_cancel_timeout_s):
                    await cancel.remote(epoch)
                return 1
            except TimeoutError:
                emit(self.run / 'inference-events.jsonl', 'engine_cancel_timeout',
                     seconds=self.engine_cancel_timeout_s)
            except Exception as exc:
                emit(self.run / 'inference-events.jsonl', 'engine_cancel_failed', reason=type(exc).__name__)
            return 0

        async def tell():
            epoch = self.engine_epoch
            self.engine_epoch += 1  # admitted from now on: not this cancel's (synchronous with the check above)
            return sum(await asyncio.gather(*(one(c, epoch) for c in cancels)))

        if lease is None:
            return await tell()
        async with self.condition:
            if self.lease is not lease:
                emit(self.run / 'inference-events.jsonl', 'engine_cancel_skipped', lease_id=lease['lease_id'],
                     reason='lease changed hands')
                return 0
            return await tell()

    async def cancel_lease_work(self, lease, reason, *, owner=False):
        """Cancel in-flight generation admitted under ``lease`` (uploads finish).

        A lost trainer must not quarantine the farm: cancelling the tracked
        tasks disconnects the engines' HTTP requests so vLLM aborts the work,
        and the admission counters drain through the request's own ``finally``.
        ``owner=True`` (the lease owner's lease/cancel_work before its adapter commit): generation only (not
        tokenize), grading keeps running, and the cancelled requests' 409 names the owner's reason.
        """
        self.generation_jobs.cancel_lease(lease['lease_id'], reason)
        tasks = [task for task, lease_id in list(self.inflight_leases.items())
                 if lease_id == lease['lease_id'] and not task.done() and (not owner or task in self.generation_tasks)]
        count = self.cancel_tasks_once(tasks, reason if owner else None)
        if not owner and self.grading:
            await self.grading.cancel_all(reason)
        engines = await self.cancel_engines(lease)
        emit(self.run / 'inference-events.jsonl', 'lease_inflight_cancelled', lease_id=lease['lease_id'],
             owner_run=lease['owner_run'], requests=count, engines=engines, reason=reason)
        return count

    async def cancel_generation_for_commit(self, reason):
        """cancel_inflight_on_commit: before an adapter commit drains, cancel every in-flight generation on this
        ingress (acknowledged groups and the shielded tasks behind them, which an HTTP disconnect deliberately does
        not stop) and ask every held farm lease to cancel its work, so the drains below return in seconds. The
        cancelled groups end as 'cancelled' (polled) or a 409 naming the reason (direct); their clients have
        already abandoned them. Grading is not touched. Idempotent: a repeat cancels only new stragglers (each task
        once) and does not re-ask the farms unless it cancelled something."""
        groups = self.generation_jobs.cancel_all(reason)
        count = self.cancel_tasks_once(list(self.generation_tasks), reason)
        first = getattr(self, 'commit_cancel_reason', None) != reason
        self.commit_cancel_reason = reason
        remote = None
        cancel_remote = getattr(self.borrower, 'cancel_remote_work', None)
        if cancel_remote is not None and (first or groups or count or self.commit_cancel_retry):
            remote = await cancel_remote(reason)
            told = remote.values() if isinstance(remote, dict) else [remote]
            self.commit_cancel_retry = any(value is None for value in told)
        engines = 0
        if not self.borrower and (first or groups or count):
            # A farm (local engines): make vLLM abort them. A farm commit holds upload_lock under the owner's
            # verified lease, so no handoff can happen meanwhile; the lease guard is a second check.
            engines = await self.cancel_engines(self.lease)
        if first or groups or count:
            emit(self.run / 'inference-events.jsonl', 'commit_cancelled_generation', reason=reason, groups=groups,
                 requests=count, farms=remote, engines=engines)
        return dict(groups=groups, requests=count, farms=remote, engines=engines)

    async def end_borrower_for_commit(self, reason):
        """cancel_inflight_on_commit: the borrower's end() closes remote admission and waits for the borrowed
        requests (lease.active == 0). A group admitted between the first cancel and that close would hold it for a
        whole generation, so keep cancelling stragglers while it drains; fail with a 503 after
        COMMIT_DRAIN_TIMEOUT_S instead of waiting forever. Nothing is committed then, and the cut-off end() is
        undone (MultiRunBorrower.reopen_phase): the members it closed serve the still-open phase again, exactly as
        before the commit was attempted."""
        saved = getattr(self.borrower, 'phase_state', lambda: None)()
        ending = asyncio.ensure_future(self.borrower.end())
        deadline = time.monotonic() + self.commit_drain_timeout_s
        try:
            while not (await asyncio.wait({ending}, timeout=max(0, min(2, deadline - time.monotonic()))))[0]:
                if time.monotonic() >= deadline:
                    emit(self.run / 'inference-events.jsonl', 'commit_drain_timeout', stage='borrower',
                         reason=reason, active=self.active, seconds=self.commit_drain_timeout_s)
                    raise HTTPException(503, f'commit drain timed out: borrowed generation still running after '
                                             f'{self.commit_drain_timeout_s}s; nothing committed')
                await self.cancel_generation_for_commit(reason)
            await ending
        finally:
            if not ending.done():  # timed out, or this upload was cancelled: never leave end() running orphaned
                ending.cancel()
                try:
                    await asyncio.gather(ending, return_exceptions=True)
                finally:
                    reopen = getattr(self.borrower, 'reopen_phase', None)
                    if saved is not None and reopen is not None:
                        reopen(saved)

    async def watch_orphaned_lease(self):
        orphan, started, cancelled = None, None, False
        while True:
            await asyncio.sleep(.5)
            self.generation_jobs.expire()  # TTL: cancel groups whose client stopped polling
            lease = self.lease
            expired = lease and (lease['releasing'] or time.monotonic() >= lease['deadline'])
            busy = (self.active or self.inflight or self.upload_lock.locked()
                    or (self.grading is not None and self.grading.running(leased_only=True)))
            if not expired or not busy:
                orphan, started, cancelled = None, None, False
                continue
            if lease is not orphan:
                orphan, started, cancelled = lease, time.monotonic(), False
            elapsed = time.monotonic() - started
            if not cancelled and elapsed >= self.config.inference.farm_cancel_grace_seconds:
                cancelled = True
                try:
                    await self.cancel_lease_work(lease, 'lease expired with in-flight work')
                except Exception as exc:
                    emit(self.run / 'inference-events.jsonl', 'lease_cancel_failed', reason=type(exc).__name__)
            if elapsed >= self.config.inference.farm_drain_timeout:
                # Do not grant another owner while an engine might still execute
                # abandoned work. The controller tears down its owned runtime;
                # the managed farm job's retry starts a fresh lease namespace.
                self.quarantined = True
                lease['releasing'] = True
                await self.catalog.quarantine.remote('expired farm lease failed to drain')
                return

    async def lease_status(self):
        lease = self.lease
        version = lease["adapter_name"] if lease else None
        identity = lease["adapter_sha256"] if lease else None
        # Every adapter committed under this lease (name -> sha256). A single-adapter lease has exactly
        # {version: identity}; a multi-adapter lease (max_loras > 1) is ready only with ALL of them on every engine.
        wanted = dict(lease.get("adapters") or {}) if lease else {}
        if identity:
            wanted.setdefault(version, identity)

        async def probe(url):
            try:
                response = await self.http.get(url + "/health", timeout=5)
                response.raise_for_status()
                if identity:
                    response = await self.http.get(url + "/skyrl/v1/adapter_status", timeout=5)
                    response.raise_for_status()
                    loaded = response.json().get("adapters", {})
                    return all(loaded.get(name) == sha for name, sha in wanted.items())
                return False
            except (httpx.HTTPError, ValueError, AttributeError):
                return False

        ready = sum(await asyncio.gather(*(probe(url) for url in self.engine_urls)))
        if lease is not self.lease:
            # Do not report a previous owner's hash as ready after reassignment.
            return {"lease_id": None, "owner_run": None, "adapter_sha256": None,
                    "ready_engines": 0, "state": "transitioning"}
        if self.quarantined:
            state = 'quarantined'
        elif not lease:
            state = "unleased"
        elif lease["releasing"]:
            state = "draining"
        elif time.monotonic() >= lease["deadline"]:
            state = "expired"
        elif self.updating or (version, identity) != (lease["adapter_name"], lease["adapter_sha256"]):
            state = "updating"
        elif not identity:
            state = "awaiting_adapter"
        else:
            state = "ready" if ready == len(self.engine_urls) else "degraded"
        return dict(generation_protocol=1, lease_id=lease["lease_id"] if lease else None,
                    owner_run=lease["owner_run"] if lease else None,
                    adapter_name=version, adapter_sha256=identity, adapters=wanted,
                    max_loras=self.config.inference.max_loras,
                    expires_at=lease["expires_at"] if lease else None,
                    ready_engines=ready, expected_engines=len(self.engine_urls), state=state)

    @app.post("/acquire_lease")
    async def acquire_lease(self, request: Request):
        if self.quarantined:
            raise HTTPException(503, 'farm quarantined')
        if not self.config.inference.require_lease:
            raise HTTPException(409, "leases are not enabled on this farm")
        payload = await request.json()
        owner = payload.get("owner_run")
        ttl = payload.get("ttl_seconds", 300)
        if not isinstance(owner, str) or not owner.strip() or len(owner) > 256:
            raise HTTPException(400, "owner_run must be a nonempty string of at most 256 characters")
        if type(ttl) is not int or not 30 <= ttl <= 86400:
            raise HTTPException(400, "ttl_seconds must be an integer between 30 and 86400")
        if payload.get("lease_id"):
            # Renewals must not queue behind a large upload or its first-load
            # compilation; otherwise an active owner could expire mid-upload.
            async with self.condition:
                self.require_lease(payload["lease_id"])
                if owner != self.lease["owner_run"]:
                    raise HTTPException(409, "lease belongs to another run")
                self.lease.update(deadline=time.monotonic() + ttl, expires_at=time.time() + ttl)
            return await self.lease_status()
        acquire_id = payload.get('acquire_id')
        record = None
        if acquire_id is not None:
            self.validate_acquire_identity(payload)
            record = self.acquire_requests.get(acquire_id)
            if record:
                raise HTTPException(410 if record['cancelled'] else 425, 'acquire already submitted')
            record = self.acquire_requests[acquire_id] = dict(owner=owner, cancelled=False)

        def check_cancelled():
            if record and record['cancelled']:
                raise HTTPException(410, 'acquire cancelled')

        try:
            if self.config.inference.external_pool_attestation:
                capabilities = await self.capabilities()
                if payload.get('compatibility_sha256') != capabilities['compatibility_sha256']:
                    raise HTTPException(409, 'compatible serving runtime attestation required')
            async with self.upload_lock:
                async with self.condition:
                    check_cancelled()
                    if self.quarantined:
                        raise HTTPException(503, 'farm quarantined')
                    # The holder asking again (without its lease id) is not waiting for the farm.
                    holder = self.lease and self.lease['owner_run'] == owner
                    queued = 0 if holder else self.lease_queue_position(owner)
                    if self.lease and time.monotonic() < self.lease['deadline']:
                        raise HTTPException(409, f'farm is already leased; provide the lease ID to renew '
                                                 f'(lease queue position {queued})')
                    if queued:
                        raise HTTPException(409, f'lease queue: {queued} run(s) waited longer for this farm')
                    if self.lease:
                        self.lease['releasing'] = True
                        if self.grading:
                            await self.grading.cancel_all('lease taken over after expiry')
                    await self.condition.wait_for(lambda: self.active == 0 or record and record['cancelled'])
                    check_cancelled()
                    self.lease_waiters.pop(owner, None)
                    self.lease = dict(lease_id=uuid.uuid4().hex, owner_run=owner, acquire_id=acquire_id,
                                      adapter_name=None, adapter_sha256=None, adapters={}, releasing=False,
                                      deadline=time.monotonic() + ttl, expires_at=time.time() + ttl)
                return await self.lease_status()
        except HTTPException:
            if record:
                record['cancelled'] = True
            raise

    def validate_acquire_identity(self, payload):
        acquire_id, owner = payload.get('acquire_id'), payload.get('owner_run')
        if not isinstance(acquire_id, str) or not re.fullmatch(r'[a-f0-9]{32}', acquire_id):
            raise HTTPException(400, 'acquire_id must be a UUID hex string')
        if not isinstance(owner, str) or not owner.strip() or len(owner) > 256:
            raise HTTPException(400, 'invalid owner_run')
        if payload.get('farm_instance') != self.borrowing_instance:
            raise HTTPException(409, 'farm incarnation changed')
        record = self.acquire_requests.get(acquire_id)
        if record and record['owner'] != owner:
            raise HTTPException(409, 'acquire belongs to another run')

    @app.post('/cancel_acquire')
    async def cancel_acquire(self, request: Request):
        if not self.config.inference.require_lease:
            raise HTTPException(409, 'leases are not enabled on this farm')
        payload = await request.json()
        self.validate_acquire_identity(payload)
        acquire_id = payload['acquire_id']
        async with self.condition:
            record = self.acquire_requests.setdefault(acquire_id, dict(owner=payload['owner_run']))
            # A queued coroutine holds this same record.
            record['cancelled'] = True
            self.condition.notify_all()
            lease = self.lease
            matched = lease and lease.get('acquire_id') == acquire_id
            if matched:
                lease['releasing'] = True
        if matched and self.grading:
            await self.grading.cancel_all('acquire cancelled')
        if matched:
            # An acknowledged cancellation means both pending grants and any
            # granted work have drained, including uploads and disconnected HTTP.
            async with self.upload_lock:
                async with self.condition:
                    await self.condition.wait_for(lambda: self.active == 0)
                    if self.lease is lease:
                        self.lease = None
                    self.condition.notify_all()
        return dict(cancelled=True, acquire_id=acquire_id, instance=self.borrowing_instance)

    @app.post("/release_lease")
    async def release_lease(self, request: Request):
        if not self.config.inference.require_lease:
            raise HTTPException(409, "leases are not enabled on this farm")
        payload = await request.json()
        async with self.upload_lock:
            async with self.condition:
                self.require_lease(payload.get("lease_id"), allow_expired=True)
                self.lease["releasing"] = True
                self.generation_jobs.cancel_lease(self.lease['lease_id'], 'lease released')
                if self.grading:
                    await self.grading.cancel_all('lease released')
                await self.condition.wait_for(lambda: self.active == 0)
                self.lease = None
                self.condition.notify_all()
        if self.grading:
            await self.grading.drain(15)
        return {"state": "unleased", "released": True}

    @app.get("/status")
    async def status(self):
        result = await self.catalog.snapshot.remote()
        result.update(instance=self.borrowing_instance, active=self.active, updating=self.updating, committed=self.version,
                      committed_adapters=sorted(self.versions))
        if self.borrower:
            result['borrowing'] = self.borrower.snapshot()
        if self.scheduler:
            result['scheduling'] = self.scheduler.snapshot()
        if self.config.inference.require_lease:
            result.update(await self.lease_status())
            result['acquire_protocol'] = 1
        if self.config.inference.external_pool_attestation:
            result['capabilities'] = await self.capabilities()
        if self.hot_swap_ingress():
            result['adapter_hot_swap'] = True
            # > 0: an adapter is replaced make-before-break. Per farm, result['leases'][i] names 'adapters' (the
            # current versions it serves), 'draining_adapters' (replaced versions still loaded there -> groups in
            # flight) and 'loading_adapters'; adapter_draining: replaced versions with requests still on this ingress.
            result['adapter_spare_slots'] = self.spare_lora_slots()
            result['adapter_draining'] = {name: count for name in sorted(self.retired)
                                          if (count := self.requests_naming(name))}
        if self.remote_only:
            result['remote_only'] = True
            result['leases'] = result['borrowing'].get('leases', [])
        if self.grading:
            result['grading'] = self.grading.snapshot()
        # The farm's own address (discovery uses it where no cloud metadata names the host).
        result['url'] = f'http://{self.ips[0]}:{self.config.ports.inference}' if self.ips else None
        # Engines deliberately kept off the head rank (inference_only_ranks without 0, e.g. the on-demand v4-64 farm
        # beside a trainer partition): probes then accept a head that is not one of the engine hosts.
        ranks = self.config.inference_only_ranks
        result['engines_off_head'] = bool(self.config.inference_only and ranks is not None and 0 not in ranks)
        return result

    async def drain_grading(self, seconds):
        """Before the farm stops: dispatched grades may finish for ``seconds``, the rest go back as 'draining'."""
        if not self.grading:
            return dict(handed_back=0)
        deadline = time.monotonic() + seconds
        handed_back = await self.grading.shut_down(deadline, linger=self.config.grading.long_poll_seconds + 5)
        return dict(handed_back=handed_back)

    def lease_queue_position(self, owner):
        """Record ``owner`` as waiting; return how many live waiters are ahead of it.

        A waiter stays live while it keeps retrying (every lease heartbeat); one
        silent for three heartbeats is dropped, so a run that leased elsewhere or
        exited cannot hold the queue.
        """
        now = time.monotonic()
        stale = 3 * self.config.inference.external_pool_heartbeat_seconds
        for name, (_, last) in list(self.lease_waiters.items()):
            if now - last > stale:
                del self.lease_waiters[name]
        first = self.lease_waiters.get(owner, [now, now])[0]
        self.lease_waiters[owner] = [first, now]
        return sum(1 for name, (seen, _) in self.lease_waiters.items() if name != owner and seen < first)

    def check_generation_payload(self, payload, lease_id):
        """Admission checks shared by /v1/completions and /skyrl/v1/generation/submit (call under condition)."""
        if not isinstance(payload, dict):
            raise HTTPException(400, 'payload is required')
        if payload.get("stream"):
            raise HTTPException(400, "training endpoint expects complete generation responses")
        if payload.get("seed") is not None:
            raise HTTPException(400, "TPU backend does not support per-request seeds")
        self.require_lease(lease_id)
        if (self.config.inference.require_lease and payload.get("model") not in self.config.served_models
                and payload.get("model") != self.lease["adapter_name"]
                and payload.get("model") not in (self.lease.get("adapters") or {})):
            raise HTTPException(409, "adapter has not been verified for this lease")
        if self.updating or payload.get("model") not in self.versions | set(self.config.served_models):
            raise HTTPException(409, "adapter update in progress or uncommitted model")
        if not payload.get("model"):
            raise HTTPException(400, "model is required")

    @staticmethod
    def generation_identity(request):
        return dict(lease_id=request.headers.get("x-lease-id"), run=request.headers.get('x-generation-run'),
                    token=request.headers.get('x-generation-token'))

    async def check_generation_contract(self, contract, payload):
        """Every group names what it was generated for; refuse a farm that would serve something else."""
        if contract is None:
            return  # older clients
        if not isinstance(contract, dict):
            raise HTTPException(400, 'contract must be an object')
        if contract.get('model') not in (None, payload.get('model')):
            raise HTTPException(409, 'contract mismatch: model')
        wanted = contract.get('compatibility_sha256')
        if wanted:
            offered = (await self.capabilities()).get('compatibility_sha256')
            if offered != wanted:
                raise HTTPException(409, 'contract mismatch: serving compatibility hash')
        adapter = contract.get('adapter')
        held = self.lease.get('adapters') or {} if self.lease else {}
        if (adapter and self.lease and adapter not in (self.lease.get('adapter_name'), self.lease.get('adapter_sha256'))
                and adapter not in held and adapter not in held.values()):
            raise HTTPException(409, 'contract mismatch: adapter')

    @app.post('/skyrl/v1/generation/submit')
    async def generation_submit(self, request: Request):
        """Acknowledge one group (202 + id) under the caller's lease; poll for the result."""
        body = await request.json()
        if not isinstance(body, dict):
            raise HTTPException(400, 'expected a JSON object')
        identity = self.generation_identity(request)
        lease_id = identity['lease_id']
        payload = body.get('payload')
        contract = body.get('contract')
        async with self.condition:
            self.check_generation_payload(payload, lease_id)
        await self.check_generation_contract(contract, payload)

        async def run(mark_running):
            async with self.condition:
                # Re-check at admission: the lease or adapter may have changed while queued.
                self.check_generation_payload(payload, lease_id)
                self.active += 1
            mark_running()
            return await self.finish_admitted("generate", payload, lease_id=lease_id)

        status, view = self.generation_jobs.submit(body.get('request_id'), identity, run, contract=contract)
        emit(self.run / 'inference-events.jsonl', 'generation_acknowledged' if not view.get('duplicate')
             else 'generation_duplicate_submit', request_id=body.get('request_id'), http_status=status,
             owner_run=identity['run'])
        return JSONResponse(view, status_code=status)

    @app.get('/skyrl/v1/generation/result/{request_id}')
    async def generation_result(self, request: Request, request_id: str, wait: int = 0):
        identity = self.generation_identity(request)
        if not (identity['run'] and identity['token']):
            self.require_lease(identity['lease_id'], allow_expired=True)
        view = await self.generation_jobs.result(request_id, identity, wait=max(0, int(wait)))
        if view is None:
            raise HTTPException(404, 'unknown or expired generation request')
        return view

    @app.post('/skyrl/v1/lease/cancel_work')
    async def lease_cancel_work(self, request: Request):
        """The lease owner cancels all generation admitted under its lease (before it commits a new adapter, with
        cancel_inflight_on_commit). Same path as a lost lease's cancel, without touching grading."""
        lease_id = request.headers.get('x-lease-id')
        try:
            body = await request.json()
        except ValueError:
            body = {}
        reason = str((body or {}).get('reason') or 'cancelled by lease owner')[:200]
        async with self.condition:
            if not self.config.inference.require_lease or not self.lease:
                raise HTTPException(409, 'missing or stale lease ID')
            self.require_lease(lease_id, allow_expired=True)
            lease = self.lease
        cancelled = await self.cancel_lease_work(lease, reason, owner=True)
        return dict(cancelled=cancelled, lease_id=lease_id, active=self.active)

    @app.post('/skyrl/v1/generation/cancel/{request_id}')
    async def generation_cancel(self, request: Request, request_id: str):
        identity = self.generation_identity(request)
        if not (identity['run'] and identity['token']):
            self.require_lease(identity['lease_id'], allow_expired=True)
        view = self.generation_jobs.cancel(request_id, identity)
        if view is None:
            raise HTTPException(404, 'unknown or expired generation request')
        return view

    def grading_lease(self, request, *, allow_expired=False):
        """The lease, or for an open (lease-free) request the run + client token identity."""
        if self.grading is None:
            raise HTTPException(409, 'this farm serves no grading families')
        if not request.headers.get('x-lease-id'):
            run, token = request.headers.get('x-grading-run'), request.headers.get('x-grading-token')
            if run and token:
                return dict(lease_id=None, owner_run=run, token=token)
        self.require_lease(request.headers.get('x-lease-id'), allow_expired=allow_expired)
        return self.lease

    @app.post('/skyrl/v1/grading/submit')
    async def grading_submit(self, request: Request):
        lease = self.grading_lease(request)
        status, payload = await self.grading.submit(lease, await request.json())
        return JSONResponse(payload, status_code=status)

    @app.get('/skyrl/v1/grading/result/{request_id}')
    async def grading_result(self, request: Request, request_id: str, wait: int = 0):
        lease = self.grading_lease(request, allow_expired=True)
        view = await self.grading.result(lease, request_id, wait=max(0, int(wait)))
        if view is None:
            raise HTTPException(404, 'unknown or expired grading request')
        return view

    @app.post('/skyrl/v1/grading/results')
    async def grading_results(self, request: Request):
        """Batch long-poll for many request ids (request protocol); renews each id's TTL."""
        lease = self.grading_lease(request, allow_expired=True)
        body = await request.json()
        ids = [i for i in (body.get('ids') or []) if isinstance(i, str)][:4096]
        return dict(views=await self.grading.results(lease, ids, wait=max(0, int(body.get('wait') or 0))))

    @app.post('/skyrl/v1/grading/cancel/{request_id}')
    async def grading_cancel(self, request: Request, request_id: str):
        lease = self.grading_lease(request, allow_expired=True)
        entry = self.grading.entries.get(request_id)
        if entry is None or not self.grading.owns(entry, lease):
            raise HTTPException(404, 'unknown or expired grading request')
        return await self.grading.cancel(request_id, 'cancelled by owner')

    @app.get('/skyrl/v1/grading/capacity')
    async def grading_capacity(self, request: Request):
        lease = self.grading_lease(request, allow_expired=True)
        return dict(instance=self.borrowing_instance, **self.grading.capacity(lease))

    @app.get('/skyrl/v1/grading/farms')
    async def grading_farms(self):
        """Leases the client-side grading transport may use (tokens included).

        Reachable only on the slice network; lease tokens coordinate trusted
        clients and are not an authentication boundary (LORA_FARM.md).
        """
        if not self.config.grading_farm_transport:
            raise HTTPException(409, 'farm grading transport is disabled')
        leases = self.borrower.farm_leases() if self.borrower and hasattr(self.borrower, 'farm_leases') else []
        if not leases and self.borrower and getattr(self.borrower, 'lease', None):
            lease = self.borrower.lease
            leases = [dict(farm_id=lease.url, url=lease.url, token=lease.token,
                           eligible=self.borrower._eligible(lease), capacity=lease.max_requests)]
        return dict(instance=self.borrowing_instance, farms=leases)

    async def capabilities(self):
        if self.remote_only and not self.engines:
            # No local serving runtime to attest: the accepted farm contracts
            # are configured or learned from the first attested farm.
            accepted = sorted(self.borrower.accepted) if self.borrower else []
            return dict(compatibility_sha256=accepted[0] if len(accepted) == 1 else None,
                        accepted_compatibility=accepted, contract=None, engines=0,
                        max_sequences=self.config.inference.max_sequences,
                        prefix_caching=self.config.inference.prefix_caching,
                        max_loras=self.config.inference.max_loras)
        if self.compatibility is None:
            identities = await asyncio.gather(*(e.identity.remote() for e in self.engines))
            if not identities or any(not item or item != identities[0] for item in identities):
                raise HTTPException(503, 'serving runtime identities disagree')
            self.compatibility = identities[0]
        if self.borrower:
            self.borrower.required_contract = self.compatibility['sha256']
        return dict(compatibility_sha256=self.compatibility['sha256'],
                    contract=self.compatibility['contract'], runtime=self.compatibility.get('runtime'),
                    engines=len(self.engines),
                    max_sequences=self.config.inference.max_sequences,
                    prefix_caching=self.config.inference.prefix_caching,
                    max_loras=self.config.inference.max_loras,
                    hot_swap=bool(self.config.inference.require_lease and self.config.inference.max_loras > 1))

    @app.post('/skyrl/v1/borrowing/reservation')
    async def reservation(self, request: Request):
        if not self.borrower or self.config.inference.external_pool_lease_scope != 'run':
            raise HTTPException(409, 'run reservations are disabled')
        body = await request.json()
        if body.get('run_id') != self.config.run_id or body.get('instance') != self.borrowing_instance:
            raise HTTPException(409, 'stale reservation controller')
        action = body.get('action')
        if action == 'close':
            await self.borrower.close()
        elif action == 'heartbeat':
            self.borrower.touch_run()
        elif action == 'acquire':
            return await self.borrower.reserve()
        else:
            raise HTTPException(400, 'unknown reservation action')
        return self.borrower.snapshot()

    @app.post('/skyrl/v1/borrowing/begin')
    async def begin_borrowing(self, request: Request):
        if not self.borrower:
            return {'enabled': False}
        body = await request.json()
        try:
            phase = adapter_name(body.get('phase_id'))
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        expected_n = body.get('expected_n', 1)
        if type(expected_n) is not int or expected_n <= 0:
            raise HTTPException(400, 'expected_n must be a positive integer')
        async with self.upload_lock:
            if self.updating:
                raise HTTPException(409, 'adapter update in progress')
            # Base-model bootstrap needs ownership but no uploaded adapter.
            model = self.config.model if body.get('bootstrap') else self.version
            if not model:
                return {'enabled': True, 'ready': False, 'reason': 'no committed adapter'}
            archive = None if model == self.config.model else self.archives / (adapter_name(model) + '.tar')
            if archive is not None and self.remote_only and self.config.inference.max_loras > 1:
                # Model-level ingress (max_loras > 1): the phase publishes EVERY committed adapter on each farm it
                # leases, and a farm serves only once all of them are attested there (run_borrowing._prepare).
                # A request names its adapter (payload model); the scheduler picks the farm.
                archive = {name: self.archives / (adapter_name(name) + '.tar') for name in sorted(self.versions)}
            from .borrowing import BorrowingProtocolError
            if self.scheduler is not None:
                self.phase_counters[phase] = (self.scheduler.regenerated, self.scheduler.dropped)
            try:
                return await self.borrower.begin(phase, model, archive, expected_n=expected_n)
            except BorrowingProtocolError as exc:
                raise HTTPException(409, str(exc))

    def discovery_admitted(self, group):
        """A trainer with a discovery group answers only its own supervisor."""
        required = self.config.inference.external_pool_discovery_group
        return not required or group == required

    @app.get('/skyrl/v1/borrowing/services')
    async def borrowing_services(self, group: str | None = None):
        if self.config.inference.external_pool_attestation:
            await self.capabilities()
        accepted = sorted(self.borrower.accepted) if self.multi_farm and self.borrower else []
        # Another supervisor watching the same pool sees this trainer as not
        # opted in and never offers it farms.
        return dict(enabled=self.config.inference.external_pool_updates and self.discovery_admitted(group),
                    discovery_group_required=bool(self.config.inference.external_pool_discovery_group),
                    model=self.config.model, run_id=self.config.run_id,
                    instance=self.borrowing_instance,
                    lease_scope=self.config.inference.external_pool_lease_scope,
                    compatibility_sha256=(self.compatibility['sha256'] if self.compatibility
                                          else accepted[0] if len(accepted) == 1 else None),
                    remote_only=self.remote_only,
                    target_leases=self.config.inference.external_pool_target_leases,
                    candidate_limit=self.config.inference.external_pool_candidate_limit,
                    accepted_compatibility=accepted,
                    workload=('ac2' if self.config.client_env.get('TTD_PROBLEM_TYPE') == 'ac2'
                              else 'rglru' if self.config.is_recurrent_gemma
                              else 'qubit' if self.config.science_task == 'routing' else 'other'),
                    borrowing=self.borrower.snapshot() if self.borrower else None,
                    urls=list(self.borrower.urls) if self.borrower else [])

    @app.post('/skyrl/v1/borrowing/services')
    async def update_borrowing_services(self, request: Request):
        if not self.borrower or not self.config.inference.external_pool_updates:
            raise HTTPException(409, 'service list updates are disabled')
        body = await request.json()
        if not isinstance(body, dict):
            raise HTTPException(409, 'stale or incorrect target service')
        if not self.discovery_admitted(body.get('group')):
            raise HTTPException(403, 'supervisor is not in this trainer discovery group')
        if body.get('run_id') != self.config.run_id or body.get('instance') != self.borrowing_instance:
            raise HTTPException(409, 'stale or incorrect target service')
        from .borrowing import BorrowingProtocolError
        try:
            self.borrower.update_urls(body.get('model'), body.get('urls'))
        except (ValueError, BorrowingProtocolError) as exc:
            raise HTTPException(400, str(exc))
        if 'yield' in body:
            # Low-priority runs only (local_notrain --yield-to-trainers): farms other runs need now.
            if not hasattr(self.borrower, 'yield_farms'):
                raise HTTPException(400, 'yielding needs the multi-farm borrower')
            urls = body.get('yield') or []
            if not isinstance(urls, list) or not all(isinstance(u, str) for u in urls):
                raise HTTPException(400, 'yield must be a list of farm urls')
            self.borrower.yield_farms(urls, body.get('yield_grace_seconds', 120))
        return await self.borrowing_services(body.get('group'))

    @app.post('/skyrl/v1/borrowing/heartbeat')
    async def heartbeat_borrowing(self, request: Request):
        if not self.borrower:
            return {'enabled': False}
        body = await request.json()
        phase = body.get('phase_id')
        if not isinstance(phase, str) or not phase:
            raise HTTPException(400, 'phase_id is required')
        return {'renewed': self.borrower.touch(phase)}

    @app.post('/skyrl/v1/borrowing/end')
    async def end_borrowing(self, request: Request):
        if not self.borrower:
            return {'enabled': False}
        body = await request.json()
        phase = body.get('phase_id')
        if not isinstance(phase, str) or not phase:
            raise HTTPException(400, 'phase_id is required')
        cancelled = 0
        if (body.get('cancel_generation') is True and not self.config.inference.external_pool_admission_lease
                and phase == getattr(self.borrower, 'phase', None)):
            # Only on the external driver's explicit request (tpu.momo: at run end, or ending an earlier MOMO
            # process's phase), only with the admission lease off (local_notrain --driver ingress), only for the
            # current phase: generation still queued or running belongs to a client that is gone (track_operation
            # shields it from the disconnect). Cancel it, so the phase end can hand the farms back.
            cancelled = await self.cancel_generation('sampling phase ended by its driver (client gone)')
        result = {'ended': await self.borrower.end(phase)}
        if cancelled:
            result['generation_cancelled'] = cancelled
            if hasattr(self.borrower, 'wake'):
                self.borrower.wake.set()   # release farms whose cancelled groups drained after end()
        if self.scheduler is not None:
            # Step metrics: groups regenerated after a farm failure, and groups dropped after the cap.
            start = self.phase_counters.pop(phase, (0, 0))
            result.update(groups_regenerated=self.scheduler.regenerated - start[0],
                          groups_dropped=self.scheduler.dropped - start[1])
        return result

    @app.get("/health")
    async def health(self):
        if self.quarantined:
            raise HTTPException(503, 'farm quarantined')
        if not self.engines and self.grading is not None:
            # A farm without engines serves grading only: healthy while its grading is ready and not draining.
            if not self.grading.ready or self.grading.draining:
                raise HTTPException(503, 'grading draining' if self.grading.draining else 'grading not ready')
            return {"status": "ok", "engines": 0}
        if self.remote_only and not self.engines:
            # Control plane only: farm readiness is reported by /status.
            if self.updating:
                raise HTTPException(503, 'adapter update in progress')
            return {"status": "ok", "remote_only": True}
        state = await self.catalog.snapshot.remote()
        if len(state["replicas"]) != len(self.engine_urls) or state["exhausted"]:
            raise HTTPException(503, "inference replicas not ready")
        async def probe(url):
            result = await self.http.get(url + "/health", timeout=5)
            result.raise_for_status()
        results = await asyncio.gather(*(probe(url) for url in self.engine_urls), return_exceptions=True)
        if self.updating or any(isinstance(result, Exception) for result in results):
            raise HTTPException(503, "inference replica unavailable or adapter update in progress")
        return {"status": "ok"}

    @app.get("/v1/models")
    async def models(self):
        names = self.config.served_models + sorted(self.versions)
        return {"object": "list", "data": [{"id": n, "object": "model", "owned_by": "skyrl"} for n in names]}

    @app.get("/adapters/{version}/archive")
    async def archive(self, version: str):
        try:
            path = self.archives / (adapter_name(version) + ".tar")
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        if not path.exists():
            raise HTTPException(404, "unknown adapter")
        return FileResponse(path)

    @app.post("/skyrl/v1/upload_lora_adapter")
    async def upload(self, request: Request, lora_name: str, previous_lora_name: str | None = None):
        # Keep the upload lock until fanout actually finishes, even when the
        # caller disconnects. A successor lease must not race a late load ACK.
        return await self.track_operation(self.upload_then_first_farm(request, lora_name, previous_lora_name))

    def hot_swap_ingress(self):
        """A model-level ingress (remote-only, no engines of its own, inference.max_loras > 1): an upload that names
        previous_lora_name replaces that ONE adapter without ending the sampling phase (replace_adapter_hot)."""
        return bool(self.remote_only and not self.engine_urls and self.config.inference.max_loras > 1
                    and hasattr(self.borrower, 'replace_adapter'))

    def spare_lora_slots(self):
        """Model-level ingress: LoRA slots beyond its committed adapters (local_notrain --adapter-spare-slots). With
        a spare slot a replaced adapter is swapped make-before-break (replace_adapter_hot)."""
        return max(0, self.config.inference.max_loras - len(self.versions)) if self.hot_swap_ingress() else 0

    async def replace_adapter_hot(self, version, previous, target, identity, size):
        """Per-adapter hot swap on a model-level ingress (tpu.momo MOMO-train: one adapter of the model got a new
        version; the model's other adapters keep generating). The sampling phase and admission stay open and the
        other committed adapters' requests are neither cancelled nor refused. From here on ``version`` is the
        adapter new requests may name; ``previous`` is refused for new requests.

        MAKE-BEFORE-BREAK (the ingress has a spare LoRA slot, so its farms have one too): nothing is drained and
        no farm pauses. Each leased farm loads ``version`` into its spare slot while it keeps serving everything,
        the old version included: requests of ``previous`` already on this ingress finish on it (only those whose
        caller is gone are cancelled: nobody can take their result). On each farm the old version is unloaded as
        soon as none of its groups runs there and none waits for a farm, which frees the spare; a later
        replacement that finds the spare occupied waits for that (RunBorrower._sync_adapters). This call returns
        when the first farm serves ``version`` (bounded by HOT_SWAP_FIRST_FARM_SECONDS), so the client's next
        groups do not queue behind the load.

        Without a spare slot (max_loras == the number of adapters): the requests still naming ``previous`` are
        cancelled, and every leased farm stops taking groups, lets its groups in flight finish (bounded) and then
        replaces the adapter in place (RunBorrower._prepare)."""
        spare = self.spare_lora_slots() > 0
        reason = f'adapter {previous} replaced by {version}'
        cancelled = 0
        if not spare:
            deadline = time.monotonic() + self.commit_drain_timeout_s
            while True:
                tasks = [task for task, model in self.generation_models.items()
                         if model == previous and not task.done()]
                if not tasks:
                    break
                if time.monotonic() >= deadline:
                    emit(self.run / 'inference-events.jsonl', 'commit_drain_timeout', stage='hot_swap',
                         version=version, previous=previous, active=len(tasks), seconds=self.commit_drain_timeout_s)
                    raise HTTPException(503, f'hot swap drain timed out: {len(tasks)} request(s) of {previous} still '
                                             f'active after {self.commit_drain_timeout_s}s; nothing committed')
                cancelled += self.cancel_tasks_once(tasks, reason)
                await asyncio.wait(tasks, timeout=2)
        await self.catalog.commit.remote(version, previous)
        async with self.condition:
            self.versions.discard(previous)
            self.retired.add(previous)
            self.versions.add(version)
            self.version = version
            self.condition.notify_all()
        # Not spare: admitted between the last check and the retirement above (none can be admitted from here on).
        # Spare: only the requests nobody waits for any more (track_operation cancels later ones as they are left).
        cancelled += self.cancel_tasks_once(
            [task for task, model in self.generation_models.items()
             if model == previous and (not spare or task in self.abandoned)], reason)
        if getattr(self.borrower, 'pending_for', self) is None:
            self.borrower.pending_for = self.requests_naming
        swapping = self.borrower.replace_adapter(previous, version, target, model=version, spare=spare)
        emit(self.run / "inference-events.jsonl", "adapter_replaced", version=version, previous=previous,
             bytes=size, sha256=identity, requests_cancelled=cancelled, farms_swapping=swapping,
             make_before_break=spare)
        try:
            (self.archives / (previous + ".tar")).unlink(missing_ok=True)
        except OSError as exc:
            emit(self.run / "inference-events.jsonl", "retired_archive_cleanup_error", version=previous,
                 error=str(exc))
        return {"lora_name": version, "loaded": [], "sha256": identity, "hot_swap": True,
                "previous_lora_name": previous, "make_before_break": spare,
                **({"await_first_farm": True} if spare and swapping else {})}

    async def upload_then_first_farm(self, request, lora_name, previous_lora_name):
        """upload_adapter, then (make-before-break replace only, upload lock released) wait until the first leased
        farm serves the new version, so the client's next groups do not queue behind the load. Committed either
        way: the receipt says whether a farm serves it yet (first_farm_serves) and after how long."""
        receipt = await self.upload_adapter(request, lora_name, previous_lora_name)
        if isinstance(receipt, dict) and receipt.pop("await_first_farm", None):
            started = time.monotonic()
            served = await self.borrower.wait_served(receipt["lora_name"], self.hot_swap_first_farm_s)
            receipt.update(first_farm_serves=served, first_farm_seconds=round(time.monotonic() - started, 1))
            emit(self.run / "inference-events.jsonl", "adapter_replacement_served", version=receipt["lora_name"],
                 previous=receipt.get("previous_lora_name"), first_farm_serves=served,
                 first_farm_seconds=receipt["first_farm_seconds"])
        return receipt

    async def load_adapter_hot(self, request, version, validate, receive, target):
        """Lease farm with several LoRA slots, upload marked X-Hot-Swap: 1 (a model-level ingress, make-before-
        break): load the adapter WITHOUT pausing admission and without waiting for the groups in flight; the lease's
        other adapters keep serving throughout. A previous_lora_name is unloaded by the engines in the same call,
        so it must have no request in flight here (409 otherwise: the caller waits and asks again) and is refused
        for new requests from now on."""
        previous = validate()
        identity, size = await receive()
        if version in self.versions and (self.lease.get("adapters") or {}).get(version) == identity:
            return {"lora_name": version, "loaded": list(self.engine_urls), "sha256": identity, "hot_swap": True}
        previous = validate()
        if previous:
            # (validate() names one only when every slot is taken: an EARLIER lease's leftover, which this lease
            # cannot be serving; an explicit previous_lora_name must be idle.)
            if self.requests_naming(previous):
                raise HTTPException(409, "previous adapter has requests in flight; retry when they are done")
            async with self.condition:
                self.versions.discard(previous)        # no new request may name it while the engines unload it
        started = time.monotonic()

        async def load(url):
            async def chunks():
                with target.open("rb") as stream:
                    while chunk := stream.read(1024**2):
                        yield chunk
            params = {"lora_name": version}
            if previous:
                params["previous_lora_name"] = previous
            result = await self.http.post(url + "/skyrl/v1/upload_lora_adapter", params=params, content=chunks(),
                                          timeout=min(300, self.config.ready_timeout))
            result.raise_for_status()
            if result.json().get("sha256") != identity:
                raise ValueError("engine did not acknowledge the expected adapter hash")
            return url
        loaded = await asyncio.gather(*(load(url) for url in self.engine_urls), return_exceptions=True)
        if any(isinstance(result, Exception) for result in loaded):
            raise HTTPException(503, "adapter fanout failed; the adapter is not served under this lease")
        if previous:
            await self.catalog.commit.remote(version, previous)
        else:
            await self.catalog.commit.remote(version)
        async with self.condition:
            self.require_lease(request.headers.get("x-lease-id"))
            if previous:
                self.retired.add(previous)
            self.versions.add(version)
            self.version = version
            self.lease.update(adapter_name=version, adapter_sha256=identity)
            held = self.lease.setdefault("adapters", {})
            held.pop(previous, None)
            held[version] = identity
            self.condition.notify_all()
        emit(self.run / "inference-events.jsonl", "adapter_committed", version=version, bytes=size, sha256=identity,
             hosts=loaded, load_seconds=time.monotonic() - started, hot_swap=True, previous=previous)
        if previous:
            try:
                (self.archives / (previous + ".tar")).unlink(missing_ok=True)
            except OSError:
                pass
        return {"lora_name": version, "loaded": loaded, "sha256": identity, "hot_swap": True}

    @app.post("/skyrl/v1/unload_lora_adapter")
    async def unload(self, request: Request, lora_name: str):
        return await self.track_operation(self.unload_adapter(request, lora_name))

    async def unload_adapter(self, request, lora_name):
        """Lease farm with several LoRA slots: unload ONE adapter of the lease and free its slot (make-before-break:
        the replaced version, once its groups are done), without pausing admission; the lease's other adapters keep
        serving. Refused (409 '... in flight') while a request naming it is queued or running here; from the moment
        it is accepted no new request may name it. Idempotent: an adapter already gone answers 200, and an engine
        that did not confirm is asked again."""
        try:
            name = adapter_name(lora_name)
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        settings = self.config.inference
        if not (settings.require_lease and settings.max_loras > 1 and self.engine_urls):
            raise HTTPException(409, "not a multi-adapter lease farm")
        async with self.upload_lock:
            async with self.condition:
                self.require_lease(request.headers.get("x-lease-id"))
                held = self.lease.setdefault("adapters", {})
                if name in held:
                    if self.requests_naming(name):
                        raise HTTPException(409, "adapter has requests in flight; retry when they are done")
                    if len(held) == 1:
                        raise HTTPException(409, "a lease keeps at least one adapter")
                    del held[name]
                    self.versions.discard(name)
                    self.retired.add(name)
                    self.pending_unloads.add(name)
                    current = self.lease["adapter_name"]
                    if current == name:
                        current = sorted(held)[-1]
                        self.lease.update(adapter_name=current, adapter_sha256=held[current])
                    if self.version == name:
                        self.version = current
                    self.condition.notify_all()
                elif name in self.versions:
                    raise HTTPException(409, "adapter was not loaded under this lease")
            if name in self.pending_unloads:
                async def unload(url):
                    result = await self.http.post(url + "/skyrl/v1/unload_lora_adapter", params={"lora_name": name},
                                                  timeout=60)
                    result.raise_for_status()
                    return url
                done = await asyncio.gather(*(unload(url) for url in self.engine_urls), return_exceptions=True)
                if any(isinstance(result, Exception) for result in done):
                    raise HTTPException(503, "adapter unload fanout failed; it is not served, ask again")
                self.pending_unloads.discard(name)
                await self.catalog.retire.remote(name, self.version)
                emit(self.run / "inference-events.jsonl", "adapter_unloaded", version=name, hosts=done)
                try:
                    (self.archives / (name + ".tar")).unlink(missing_ok=True)
                except OSError:
                    pass
            return {"unloaded": name, "adapters": sorted(self.lease.get("adapters") or {})}

    async def upload_adapter(self, request, lora_name, previous_lora_name):
        if self.engine_models:
            raise HTTPException(400, "multi-model arena is inference-only")
        try:
            version = adapter_name(lora_name)
            if previous_lora_name:
                adapter_name(previous_lora_name)
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        async with self.upload_lock:
            commit_cancel = self.config.inference.cancel_inflight_on_commit

            def validate():
                self.require_lease(request.headers.get("x-lease-id"))
                # Single-adapter clients historically omit the previous name.
                previous = previous_lora_name
                if self.config.inference.max_loras == 1 and version != self.version:
                    previous = previous or self.version
                if version in self.retired:
                    raise HTTPException(409, "retired adapter version cannot be republished")
                if previous == version:
                    raise HTTPException(400, "replacement requires a new version name")
                if (previous is None and self.config.inference.max_loras > 1 and self.config.inference.require_lease
                        and self.lease and version not in self.versions
                        and len(self.versions) >= self.config.inference.max_loras):
                    # Multi-adapter lease farm with every slot taken: adapters of EARLIER leases are not servable
                    # (check_generation_payload admits this lease's only), so the new owner's upload replaces one.
                    stale = sorted(self.versions - set(self.lease.get("adapters") or {}))
                    if stale:
                        previous = stale[0]
                if previous and previous not in self.versions and version not in self.versions:
                    raise HTTPException(409, "previous adapter is not committed")
                if len((self.versions - {previous}) | {version}) > self.config.inference.max_loras:
                    raise HTTPException(409, "adapter capacity reached; specify previous_lora_name")
                return previous

            async def receive():
                stage = target.with_suffix(".partial")
                digest = hashlib.sha256()
                size = 0
                try:
                    with stage.open("wb") as output:
                        async for chunk in request.stream():
                            size += len(chunk)
                            if size > self.config.inference.max_adapter_upload_bytes:
                                raise HTTPException(413, "adapter exceeds configured upload limit")
                            output.write(chunk)
                            digest.update(chunk)
                    identity = digest.hexdigest()
                    expected = request.headers.get("x-adapter-sha256")
                    if expected is not None and expected != identity:
                        raise HTTPException(400, "uploaded archive does not match X-Adapter-SHA256")
                    if target.exists():
                        with target.open("rb") as stream:
                            if hashlib.file_digest(stream, "sha256").hexdigest() != identity:
                                raise HTTPException(409, "adapter version is immutable")
                    else:
                        stage.replace(target)
                finally:
                    stage.unlink(missing_ok=True)
                return identity, size

            target = self.archives / (version + ".tar")
            # One reason for every cancel of this commit: cancel_generation_for_commit re-asks farms and reports
            # only on its first call per reason or when it cancelled something.
            reason = f'adapter commit {version}'
            if (self.config.inference.require_lease and self.config.inference.max_loras > 1 and self.lease
                    and request.headers.get("x-hot-swap") == "1"):
                return await self.load_adapter_hot(request, version, validate, receive, target)
            if previous_lora_name and self.hot_swap_ingress():
                previous = validate()
                identity, size = await receive()
                if version in self.versions:
                    # The replacement is committed already (a repeated upload whose first answer was lost).
                    return {"lora_name": version, "loaded": [], "sha256": identity, "hot_swap": True}
                validate()  # the upload was awaited: previous must still be the committed one
                return await self.replace_adapter_hot(version, previous, target, identity, size)
            if commit_cancel:
                # Authenticate and validate everything (the archive included) BEFORE cancelling anything: a stale
                # owner or an invalid upload must never cancel the current owner's work.
                validate()
                identity, size = await receive()
                self.commit_cancel_reason, self.commit_cancel_retry = None, False
                await self.cancel_generation_for_commit(reason)
                if self.borrower:
                    await self.end_borrower_for_commit(reason)
                previous = validate()  # the lease may have changed hands while the borrower drained
            else:
                if self.borrower:
                    await self.borrower.end()
                previous = validate()
                identity, size = await receive()
            set_updating = False
            try:
                async with self.condition:
                    self.require_lease(request.headers.get("x-lease-id"))
                    set_updating = not self.updating
                    self.updating = True
                    if not commit_cancel:
                        await self.condition.wait_for(lambda: self.active == 0)
                if commit_cancel:
                    # Admission is closed now (updating): cancel whatever was admitted since, then drain (bounded).
                    await self.cancel_generation_for_commit(reason)
                    async with self.condition:
                        try:
                            await asyncio.wait_for(self.condition.wait_for(lambda: self.active == 0),
                                                   self.commit_drain_timeout_s)
                        except (TimeoutError, asyncio.TimeoutError):
                            # Nothing was committed: reopen admission on the old adapter. The borrower's phase
                            # already ended cleanly (its end() completed), so the client's next begin reopens it.
                            if set_updating:
                                self.updating = False
                            self.condition.notify_all()
                            emit(self.run / 'inference-events.jsonl', 'commit_drain_timeout', stage='ingress',
                                 version=version, active=self.active, seconds=self.commit_drain_timeout_s)
                            raise HTTPException(503, f'commit drain timed out: {self.active} request(s) still '
                                                     f'active after {self.commit_drain_timeout_s}s; nothing '
                                                     'committed') from None
            except asyncio.CancelledError:
                # This upload was cancelled while draining, before any fanout: reopen admission on the committed
                # adapter if this upload closed it. (A failed fanout still leaves admission closed on purpose.)
                if set_updating:
                    self.updating = False
                    self.notify_soon()
                raise
            started = time.monotonic()

            async def load(url):
                deadline = time.monotonic() + self.config.ready_timeout
                while True:
                    async def chunks():
                        with target.open("rb") as stream:
                            while chunk := stream.read(1024**2):
                                yield chunk
                    try:
                        params = {"lora_name": version}
                        if previous:
                            params["previous_lora_name"] = previous
                        result = await self.http.post(url + "/skyrl/v1/upload_lora_adapter",
                                                      params=params, content=chunks(),
                                                      timeout=min(300, max(1, deadline-time.monotonic())))
                        result.raise_for_status()
                        if self.config.inference.require_lease and result.json().get("sha256") != identity:
                            raise ValueError("engine did not acknowledge the expected adapter hash")
                        return url
                    except httpx.HTTPError:
                        if time.monotonic() > deadline:
                            raise
                        await asyncio.sleep(5)

            # Failure leaves admission closed, never a mixed adapter version.
            loaded = await asyncio.gather(*(load(url) for url in self.engine_urls), return_exceptions=True)
            if any(isinstance(result, Exception) for result in loaded):
                raise HTTPException(503, "adapter fanout failed; generation remains paused until retry")
            if previous:
                await self.catalog.commit.remote(version, previous)
            else:
                await self.catalog.commit.remote(version)
            async with self.condition:
                if previous:
                    self.versions.discard(previous)
                    self.retired.add(previous)
                self.versions.add(version)
                self.version, self.updating = version, False
                if self.config.inference.require_lease:
                    self.lease.update(adapter_name=version, adapter_sha256=identity)
                    held = self.lease.setdefault("adapters", {})
                    held.pop(previous, None)
                    held[version] = identity
                self.condition.notify_all()
            emit(self.run / "inference-events.jsonl", "adapter_committed", version=version,
                 bytes=size, sha256=identity, hosts=loaded, load_seconds=time.monotonic()-started)
            # The old generation is drained and permanently retired only after
            # successful fanout/catalog commit. Preserve it on a failed update.
            if previous and previous in self.retired:
                try:
                    (self.archives / (previous + ".tar")).unlink(missing_ok=True)
                    import shutil
                    exported = self.run / "loras" / previous
                    if exported.is_dir() and not exported.is_symlink():
                        shutil.rmtree(exported)
                except OSError as exc:
                    emit(self.run / "inference-events.jsonl", "retired_archive_cleanup_error",
                         version=previous, error=str(exc))
            return {"lora_name": version, "loaded": loaded, "sha256": identity}

    def select_engine(self, model, weight=0):
        return self.engines[self.acquire_engine(model, weight)]

    def acquire_engine(self, model, weight=0, session=None):
        """Index of the engine with the fewest in-flight sequences, rotating on ties.

        ``weight`` (the request's ``n``) is added to that engine's load; the
        caller releases it with ``release_engine``. A whole n=32 group goes to
        one engine, so round-robin alone can stack groups on a busy engine
        while another sits idle.

        A ``session`` (``x-session-id``: one agent's turns) sticks to one engine
        chosen by a stable hash, so each turn finds the previous turn's prefix
        in that engine's cache. It falls back to the least loaded engine only
        when its own engine is full (``max_sequences`` in flight) and another
        has room.
        """
        if not self.engines:
            raise HTTPException(503, 'no local inference engines: remote-only ingress')
        load = getattr(self, 'engine_load', None)
        if load is None or len(load) != len(self.engines):
            load = self.engine_load = [0] * len(self.engines)
        if self.engine_models and model not in self.engine_models:
            raise HTTPException(400, "unknown base model")
        if session:
            indices = ([i for i, name in enumerate(self.engine_models) if name == model] if self.engine_models
                       else list(range(len(self.engines))))
            index = indices[int(hashlib.sha256(session.encode()).hexdigest(), 16) % len(indices)]
            caps = getattr(self, 'engine_capacities', None)
            config = getattr(self, 'config', None)
            cap = (lambda i: caps[i]) if caps else (lambda i: config.inference.max_sequences if config else None)
            if not (cap(index) and load[index] >= cap(index) and any(load[i] < cap(i) for i in indices)):
                load[index] += weight
                return index
        if self.engine_models:
            indices = [i for i, name in enumerate(self.engine_models) if name == model]
            cursor = self.next_model_engine.get(model, 0)
            order = [indices[(cursor + k) % len(indices)] for k in range(len(indices))]
            index = min(order, key=lambda i: load[i])
            self.next_model_engine[model] = cursor + 1 + order.index(index)
        else:
            cursor = self.next_engine
            order = [(cursor + k) % len(self.engines) for k in range(len(self.engines))]
            index = min(order, key=lambda i: load[i])
            self.next_engine = cursor + 1 + order.index(index)
        load[index] += weight
        return index

    def release_engine(self, index, weight):
        load = getattr(self, 'engine_load', None)
        if load is not None and index < len(load):
            load[index] = max(0, load[index] - weight)

    async def restrict_engines(self, remaining_ips):
        """Close admission, drain ALL requests, remove retired targets, then stop them.

        Admission stays closed until the controller redeploys the reduced graph.
        Neither adapter fanout nor tokenization can address a retired host.
        """
        async with self.upload_lock:
            if self.borrower:
                if self.config.inference.external_pool_lease_scope == 'run':
                    await self.borrower.close()
                else:
                    await self.borrower.end()
            async with self.condition:
                self.updating = True
                await self.condition.wait_for(lambda: self.active == 0)
            slots = self.config.engine_slots(self.ips)
            keep = [i for i, s in enumerate(slots) if s['ip'] in remaining_ips]
            if not keep or len(keep) != len(self.config.engine_slots(remaining_ips)):
                raise ValueError('invalid remaining engine hosts')
            retired = [e for i, e in enumerate(self.engines) if i not in keep]
            await self.catalog.restrict.remote([slots[i]['key'] for i in keep])
            self.engines = [self.engines[i] for i in keep]
            self.engine_urls = [self.engine_urls[i] for i in keep]
            self.ips = list(remaining_ips)
            self.next_engine = 0
            self.engine_load = [0] * len(self.engines)
            if self.scheduler:
                self.scheduler.local = [None] * len(self.engines)
            return await asyncio.gather(*(e.retire.remote() for e in retired))

    @app.post("/tokenize")
    async def tokenize(self, request: Request):
        payload = await request.json()
        if payload.get("model") not in self.config.served_models:
            raise HTTPException(400, "unknown base model")
        if not self.config.bootstrap_all_hosts and not self.config.inference.require_lease:
            # Preserve legacy tokenization admission when role transitions are
            # disabled. Only expanded bootstrap needs tokenization draining.
            return await self.select_engine(payload["model"]).tokenize.remote(payload)
        async with self.condition:
            self.require_lease(request.headers.get("x-lease-id"))
            if self.updating:
                raise HTTPException(409, 'engine transition or adapter update in progress')
            self.active += 1
        return await self.finish_admitted("tokenize", payload, lease_id=request.headers.get("x-lease-id"))

    async def finish_admitted(self, method, payload, *, local_only=False, lease_id=None, session=None):
        epoch = self.engine_epoch  # the caller admitted this request just now (no await in between)

        async def local(index):
            try:
                return await getattr(self.engines[index], method).remote(
                    self.engine_payload(index, method, payload, epoch))
            except Exception as exc:
                if rejected := request_error(exc):
                    raise HTTPException(rejected.status_code, rejected.detail) from exc
                if self.engine_cancel_error(epoch):
                    raise HTTPException(409, 'request cancelled') from exc
                if method == 'generate' and self.config.inference.restart_limit == 0:
                    await self.catalog.fail.remote('local generation failed')
                raise

        async def remote(key=None):
            from .borrowing import RemoteRequestRejected
            try:
                kwargs = {'farm': key} if self.multi_farm else {}
                return await self.borrower.generate(payload, local_active=0,
                                                   local_engines=len(self.engines), prefer_remote=True, **kwargs)
            except RemoteRequestRejected as exc:
                raise HTTPException(exc.status_code, exc.detail) from None

        async def run():
            from .hybrid_scheduler import GroupDropped
            try:
                return await dispatch()
            except GroupDropped as exc:
                # Infrastructure, not the candidate: the client counts the group failed and keeps the step.
                raise HTTPException(422, str(exc)) from None

        started = False

        async def dispatch():
            nonlocal started
            started = True
            try:
                if method == 'generate' and self.scheduler:
                    return await self.scheduler.run(payload, local, remote,
                                                    local_only=local_only and not self.remote_only)
                if method == "generate" and self.borrower and not local_only:
                    external_active = self.borrower.lease.active if self.borrower.lease else 0
                    result = await self.borrower.generate(payload,
                        local_active=max(0, self.active - external_active - 1), local_engines=len(self.engines))
                    if isinstance(result, dict):
                        return result
                weight = max(1, int(payload.get('n') or 1)) if method == 'generate' else 0
                index = self.acquire_engine(payload["model"], weight, session)
                try:
                    return await getattr(self.engines[index], method).remote(
                        self.engine_payload(index, method, payload, epoch))
                except Exception as exc:
                    if rejected := request_error(exc):
                        raise HTTPException(rejected.status_code, rejected.detail) from exc
                    if self.engine_cancel_error(epoch):
                        raise HTTPException(409, 'request cancelled') from exc
                    if method == "generate" and self.config.inference.restart_limit == 0:
                        await self.catalog.fail.remote('local generation failed')
                    raise
                finally:
                    self.release_engine(index, weight)
            finally:
                # Decrement before any await: a cancel landing while this finally waits for the lock would
                # otherwise skip it and leave every active == 0 drain waiting forever.
                self.active -= 1
                self.notify_soon()

        def never_started(task):
            # The caller counted this request in self.active; a task cancelled before its first step (an adapter
            # commit or a lease cancel right after admission) never runs dispatch()'s finally, so release it here.
            if not started:
                self.active -= 1
                self.notify_soon()

        # An HTTP disconnect must not make a still-running engine request
        # disappear from the drain count and allow a lease handoff underneath it.
        return await self.track_operation(run(), lease_id=lease_id, generation=method == 'generate',
                                          on_done=never_started, model=payload.get('model'))

    async def cancel_generation(self, reason):
        """Cancel every generation request queued or running on this ingress (not adapter uploads); their
        scheduler slots and borrowed-lease counts drain through the requests' own finally blocks."""
        tasks = [task for task in list(self.generation_tasks) if not task.done()]
        # Each task once (a task a commit cancel is already unwinding must not be interrupted in its finally, which
        # would leak its scheduler slot), with the reason for an attached caller's 409 (Codex review 2026-11-30).
        count = self.cancel_tasks_once(tasks, reason)
        await asyncio.gather(*tasks, return_exceptions=True)
        if count:
            emit(self.run / 'inference-events.jsonl', 'generation_cancelled', requests=count, reason=reason)
        return count

    async def track_operation(self, operation, lease_id=None, *, generation=False, on_done=None, model=None):
        task = asyncio.create_task(operation)
        if on_done is not None:
            task.add_done_callback(on_done)
        self.inflight.add(task)
        if generation:
            self.generation_tasks.add(task)
            self.generation_models[task] = model
        if lease_id is not None:
            self.inflight_leases[task] = lease_id

        def done(completed):
            self.inflight.discard(completed)
            self.generation_tasks.discard(completed)
            self.abandoned.discard(completed)
            self.generation_models.pop(completed, None)
            self.inflight_leases.pop(completed, None)
            if completed in self.cancel_reasons:
                # The awaiting caller reads the reason first; drop it afterwards even if no caller is left.
                asyncio.get_running_loop().call_later(5, self.cancel_reasons.pop, completed, None)
            if not completed.cancelled():
                completed.exception()  # Retrieve errors even if the caller disconnected.

        task.add_done_callback(done)
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            reason = self.cancel_reasons.pop(task, None)
            if task.cancelled() and not asyncio.current_task().cancelling():
                # The lease watchdog (or an adapter commit / the lease owner) cancelled the work, not the caller.
                raise HTTPException(409, f'{reason or "lease expired"}; request cancelled') from None
            if generation and not task.done():
                # The caller is gone; the work goes on (drain accounting). A replaced adapter's is cancelled: it
                # would only hold the farms' spare LoRA slot (make-before-break) for a group nobody takes.
                self.abandoned.add(task)
                if model in self.retired:
                    self.cancel_tasks_once([task], f'adapter {model} replaced; its caller is gone')
            raise

    @app.post("/v1/completions")
    async def generate(self, request: Request):
        payload = await request.json()
        async with self.condition:
            self.check_generation_payload(payload, request.headers.get("x-lease-id"))
            self.active += 1
        return await self.finish_admitted("generate", payload,
            local_only=request.headers.get('x-skyrl-local-only') == '1',
            lease_id=request.headers.get("x-lease-id"), session=request.headers.get("x-session-id"))


def engine_version(raw_config, prepared, head, slot=0):
    """Keep unchanged engines alive across a reduced Serve application graph.

    A deployment name alone is insufficient: Serve generates a random code
    version on every run_many() when version is omitted. Include the engine's
    own inputs, not the application's engine list, so retiring its neighbors
    preserves this replica. Changed code or initialization still replaces it.
    """
    inputs = json.dumps([raw_config, prepared, head, slot], sort_keys=True).encode()
    return hashlib.sha256(Path(__file__).read_bytes() + b'\0' + inputs).hexdigest()


def pin_deployment_version(deployment, version):
    # Pinned Ray 2.58 removed options(version=...), but its application client
    # still consumes Deployment._version and otherwise generates a random one.
    # Keep this compatibility access isolated; the real Serve handoff probe
    # verifies that graph rebuilding preserves it through binding/serialization.
    if not hasattr(deployment, '_version'):
        raise RuntimeError('Ray Serve no longer exposes the pinned version contract')
    deployment._version = version
    return deployment


def versioned_engine(*, engine_identity, **options):
    return pin_deployment_version(Engine.options(**options), engine_identity)


def deploy(config, prepared, catalog, head):
    serving = {ip: info for ip, info in prepared.items() if info["role"] == "inference"}
    heads = sorted(ip for ip, info in serving.items() if (info.get("group") or [ip])[0] == ip)
    engine_models = engine_capacities = None
    if config.arena_models:
        engine_models = [serving[ip]["config"]["model"] for ip in heads]
        engine_capacities = [serving[ip]["config"]["inference"]["max_sequences"] for ip in heads]
        engines = [versioned_engine(name=f"arena-engine-{i}", num_replicas=1,
                    engine_identity=engine_version(serving[ip]["config"], {ip: serving[ip]}, head),
                    ray_actor_options={"num_cpus": 8, "resources": {"TPU": 4, f"node:{ip}": 0.01}})
                   .bind(serving[ip]["config"], {ip: serving[ip]}, catalog, head)
                   for i, ip in enumerate(heads)]
    elif config.inference.hosts_per_engine == 1:
        engines = [versioned_engine(name=(f"engine-{s['ip'].replace('.', '-')}-{s['slot']}"
                                       if config.bootstrap_all_hosts else f"engine-{i}"), num_replicas=1,
                   engine_identity=engine_version(config.to_dict(), {s['ip']: serving[s['ip']]}, head, s['slot']),
                   ray_actor_options={"num_cpus": 8, "resources": {"TPU": config.inference.tp, f"node:{s['ip']}": 0.01}})
                   .bind(config.to_dict(), {s["ip"]: serving[s["ip"]]}, catalog, head, slot=s["slot"],
                         host_index=heads.index(s["ip"]))
                   for i, s in enumerate(config.engine_slots(heads))]
    else:
        # One deployment per engine group, pinned to the group's first host and
        # claiming NO TPU: vLLM's Ray executor takes TPU:4 on both hosts of the
        # group through the placement group tpu/vllm_tpu_server.py creates.
        engines = [versioned_engine(name=f"engine-{i}", num_replicas=1,
                                  engine_identity=engine_version(config.to_dict(), serving, head),
                                  ray_actor_options={"num_cpus": 8, "resources": {f"node:{ip}": 0.01}})
                   .bind(config.to_dict(), serving, catalog, head) for i, ip in enumerate(heads)]
    ingress = Ingress.options(ray_actor_options={"num_cpus": 1, "resources": {f"node:{head}": 0.01}})
    serve.start(proxy_location="HeadOnly", http_options={"host": "0.0.0.0", "port": config.ports.inference})
    return serve.run_many([serve.RunTarget(
        target=ingress.bind(config.to_dict(), engines, catalog, heads, engine_models=engine_models,
                            engine_capacities=engine_capacities), name="skyrl-training")],
        wait_for_ingress_deployment_creation=False, wait_for_applications_running=False)[0]
