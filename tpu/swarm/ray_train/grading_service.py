"""Candidate grading on an inference farm's own Ray cluster, leased or open.

Leased: a request carries the farm's lease token, results are retained briefly
for the owning trainer to fetch, and lease release/expiry cancels its work.
Open: any run may grade here without a lease (grading does not depend on the
served model); a request carries ``X-Grading-Run`` and a per-process
``X-Grading-Token`` instead, is admitted only below ``slots * OPEN_QUEUE_FACTOR``
(otherwise 429 with the farm's load), and survives lease changes. Every run has
its own FIFO queue and the queues are dispatched round-robin, at most one Ray
task per family slot, so one run cannot take every slot. The ingress
never executes candidates; it dispatches the same Ray tasks trainer hosts use
(``tpu.science.math_grade.grade_math``, ``tpu.science.ray_cpu.grade``,
``tpu.science.placement_ray.grade_cpu_case``, ``tpu.science.kakeya_grade.grade_kakeya``) with per-family Ray slot tokens
declared by ``bootstrap.workload_resources``.

Failure classes are explicit: ``error.class == 'infrastructure'`` (worker or
node loss, admission timeout, unit died before the candidate started) tells
the trainer to retry elsewhere; a candidate failure is encoded inside the
result and stays a reward-zero grade.

Draining (a short-lived worker reaching its time limit, or SIGTERM): the farm
refuses new grades (429, not ready), lets dispatched grades finish until a
deadline and cancels the rest with ``error.class == 'draining'``, which a
client resubmits elsewhere without charging an infrastructure retry.
"""
import asyncio
from dataclasses import dataclass, field
import hashlib
import math
import os
from pathlib import Path
import re
import socket
import time

from .bootstrap import janestreet_episode_tokens, janestreet_token
from .request_protocol import Config as ProtocolConfig
from tpu.science.core_pool import RAY_CPUS_PER_CORE  # physical-core grades book both threads

REQUEST_ID = re.compile(r'[0-9a-f]{32}')
IDENTIFIER = re.compile(r'[A-Za-z_][A-Za-z0-9_]*')
TERMINAL = ('done', 'failed', 'cancelled')
MAX_PROGRAM_BYTES = 1024 * 1024
REFERENCE_MATH = 'def construct_function():\n    return [1.0] * 1000\n'
# Open (lease-free) requests are admitted only below this many per family slot.
OPEN_QUEUE_FACTOR = 1.5
# retry_after of a refusal because one lane (a Jane Street episode) is full: a client backs off the whole farm
# for retry_after * U(1, 2) s, and the farm's other lanes may have room.
LANE_RETRY_AFTER_S = 1
# Every accepted request expires unless its client keeps polling it (request protocol TTL): covers dead
# clients, requests a client moved elsewhere, and cancels that never arrived.
REQUEST_TTL_S = ProtocolConfig.from_env().request_ttl_s
# tpu/science files that run on the trainer/client, not in the graders.
CLIENT_ONLY = frozenset({'grading_transport.py', 'training_env.py', 'feedback.py', 'grading_dedup.py',
                         'kakeya_env.py'})
# Kakeya candidate budget bounds (seconds): the prompt's run() budget, not the unit lifetime.
KAKEYA_TIMEOUT_RANGE = (1, 900)


def grader_sha256(root=None):
    """Hash of the grading code a farm runs: every tpu/science module but the client-side ones.

    A client and a farm built from the same tree agree on it; a request that names a
    different hash is refused, so a candidate is never scored by another grader version."""
    root = Path(root) if root else Path(__file__).resolve().parents[2] / 'science'
    digest = hashlib.sha256()
    for path in sorted(root.glob('*.py')):
        if path.name not in CLIENT_ONLY:
            digest.update(path.name.encode() + b'\0' + path.read_bytes() + b'\0')
    return digest.hexdigest()


def cpu_model():
    try:
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if line.startswith('model name'):
                return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return 'unknown'


@dataclass
class Entry:
    request_id: str
    task: str
    lease_id: str | None
    owner_run: str
    scope: dict
    # Open requests: the submitting process's token; result/cancel must present it.
    token: str | None = None
    spec: dict | None = field(default=None, repr=False)
    # Admission/dispatch lane within the family (Jane Street: the episode; None: the family's slots are uniform).
    lane: str | None = None
    state: str = 'queued'
    ref: object = None
    waiter: asyncio.Task | None = field(default=None, repr=False)
    # error.class of a cancellation: 'cancelled', or 'draining' when the farm shuts down.
    cancel_kind: str = 'cancelled'
    result: dict | None = None
    error: dict | None = None
    host: str | None = None
    created: float = field(default_factory=time.monotonic)
    # Original submission time (unix) carried across resubmissions: queues serve oldest first.
    age: float = field(default_factory=time.time)
    expires: float = field(default_factory=lambda: time.monotonic() + REQUEST_TTL_S)
    started: float | None = None
    finished: float | None = None
    fetched: float | None = None
    done: asyncio.Event = field(default_factory=asyncio.Event, repr=False)

    def view(self):
        metrics = dict((self.result or {}).get('metrics') or {})
        metrics.setdefault('queued_seconds', round((self.started or self.finished or time.monotonic()) - self.created, 3))
        if self.started and self.finished:
            metrics.setdefault('envelope_seconds', round(self.finished - self.started, 3))
        return dict(request_id=self.request_id, task=self.task, state=self.state, result=self.result,
                    error=self.error, host=self.host, metrics=metrics)


def infrastructure_error(exc):
    """Map a Ray-side exception to (class, detail)."""
    try:
        import ray.exceptions as rx
        if isinstance(exc, rx.TaskCancelledError):
            return 'cancelled', 'cancelled'
        if isinstance(exc, rx.RayTaskError):
            cause = getattr(exc, 'cause', None)
            detail = f'{type(cause).__name__ if cause else "RayTaskError"}: {str(cause or exc)[:800]}'
            return 'infrastructure', detail
        if isinstance(exc, (rx.WorkerCrashedError, rx.RayActorError, rx.NodeDiedError, rx.OwnerDiedError,
                            rx.ObjectLostError, rx.RaySystemError)):
            return 'infrastructure', f'{type(exc).__name__}: {str(exc)[:800]}'
    except ImportError:
        pass
    if isinstance(exc, asyncio.CancelledError):
        return 'cancelled', 'cancelled'
    return 'infrastructure', f'{type(exc).__name__}: {str(exc)[:800]}'


def grading_node_ips(families, nodes=None):
    """IPs of the live Ray nodes that carry a grading token of one of ``families`` (a trainer's hosts)."""
    if nodes is None:
        import ray
        nodes = ray.nodes()
    keys = {f'grading_{name}' for name in families}
    return sorted(n['NodeManagerAddress'] for n in nodes if n.get('Alive') and keys & set(n.get('Resources') or {}))


class GradingService:
    def __init__(self, config, ips, report=lambda *a, **k: None, *, warmup=True):
        self.config = config
        self.settings = config.grading
        self.families = config.grading_families
        self.ips = list(ips)
        self.report = report
        self.entries = {}
        self.ready = False
        self.draining = False
        self.readiness = {}
        self.counters = dict(completed=0, infra_failures=0, candidate_failures=0, cancelled=0)
        self.worker_root = os.environ.get('SCIENCE_WORKER_ROOT')
        # Per-run FIFO queues of admitted, not yet dispatched entries (round-robin by run).
        self.queues = {}
        self.turn = {}
        self.grader_sha256 = grader_sha256()
        self.metadata = dict(grading_host_class=getattr(config, 'accelerator', '') or '',
                             grading_cpu_model=cpu_model(), grading_farm=getattr(config, 'run_id', '') or '',
                             grading_ingress_host=socket.gethostname())
        self.reaper = asyncio.create_task(self._reap_loop())
        self.warmup_task = asyncio.create_task(self._warmup()) if warmup else None

    # -- capacity ---------------------------------------------------------
    def slots_total(self, task):
        return self.families[task]['slots_per_host'] * max(1, len(self.ips))

    def running(self, task=None, *, leased_only=False, lane=None):
        """Admitted and unfinished (queued here or dispatched)."""
        return sum(1 for e in self.entries.values() if e.state in ('queued', 'running')
                   and (task is None or e.task == task) and not (leased_only and e.lease_id is None)
                   and (lane is None or e.lane == lane))

    def dispatched(self, task, lane=None):
        return sum(1 for e in self.entries.values() if e.state == 'running' and e.task == task
                   and (lane is None or e.lane == lane))

    # -- lanes ------------------------------------------------------------
    # A family whose slots are not interchangeable is split into lanes, each admitted and dispatched against its
    # own slots. Jane Street: every TPU chip serves one practice episode (Ray token grading_janestreet_<episode>),
    # so a grade for p997 can only run on a p997 chip. Admitting and dispatching against the family's 4 slots let
    # a host fill with one episode (3 of them waiting in Ray for its one chip) while its other chips idled and
    # requests for their episodes were refused (429).
    @staticmethod
    def lane(task, spec):
        return spec.get('window') if task == 'janestreet' else None

    def lanes(self, task):
        """{lane: slots per host} of a laned family, else {}."""
        if task != 'janestreet':
            return {}
        prefix = janestreet_token('')
        return {token[len(prefix):]: count for token, count in janestreet_episode_tokens().items()}

    def lane_slots(self, task, lane):
        return self.lanes(task).get(lane, 0) * max(1, len(self.ips))

    def lane_free(self, entry):
        """Whether ``entry``'s lane has a slot free to dispatch it now (unlaned entries: always)."""
        return entry.lane is None or self.dispatched(entry.task, entry.lane) < self.lane_slots(entry.task, entry.lane)

    @staticmethod
    def owner_key(identity):
        return ('lease', identity['lease_id']) if identity.get('lease_id') else ('open', identity.get('token'))

    def owns(self, entry, identity):
        return self.owner_key(identity) == (('lease', entry.lease_id) if entry.lease_id else ('open', entry.token))

    def running_by_host(self):
        result = {}
        for entry in self.entries.values():
            if entry.state == 'running':
                result[entry.host or 'pending'] = result.get(entry.host or 'pending', 0) + 1
        return result

    def capacity(self, lease):
        families = {}
        for name, spec in self.families.items():
            families[name] = dict(spec, total=self.slots_total(name), running=self.running(name),
                                  queued=sum(1 for e in self.entries.values() if e.state == 'queued' and e.task == name),
                                  open_limit=int(self.slots_total(name) * OPEN_QUEUE_FACTOR))
            lanes = {lane: self.lane_load(name, lane) for lane in self.lanes(name)}
            if lanes:
                families[name]['lanes'] = lanes
        extra = dict(janestreet_sha256=self.janestreet_sha256()) if 'janestreet' in self.families else {}
        if 'craftax' in self.families:
            extra['craftax_sha256'] = self.craftax_sha256()
        if 'zapbench' in self.families:
            extra['zapbench_sha256'] = self.zapbench_sha256()
        return dict(ready=self.ready and not self.draining, draining=self.draining, hosts=len(self.ips), families=families,
                    lease_id=lease['lease_id'] if lease else None, readiness=self.readiness,
                    open=True, grader_sha256=self.grader_sha256, **extra, **self.metadata)

    def snapshot(self):
        return dict(ready=self.ready, draining=self.draining, families=sorted(self.families), queue_depth=self.running(),
                    running_by_host=self.running_by_host(), retained_results=len(self.entries), **self.counters)

    # -- validation -------------------------------------------------------
    def validate(self, body):
        if not isinstance(body, dict):
            raise ValueError('grading request must be a JSON object')
        request_id, task, spec = body.get('request_id'), body.get('task'), body.get('spec')
        if task == 'ac2':  # older trainers name the math family 'ac2'
            task = body['task'] = 'math'
        if not isinstance(request_id, str) or not REQUEST_ID.fullmatch(request_id):
            raise ValueError('request_id must be a 32-character hex id')
        if task not in self.families:
            raise ValueError(f'grading family {task!r} is not served by this farm')
        if not isinstance(spec, dict):
            raise ValueError('spec must be an object')
        limit = self.settings.stdout_limit_bytes
        if task == 'math':
            code, name = spec.get('program_code'), spec.get('function_name')
            if not isinstance(code, str) or not code or len(code.encode()) > MAX_PROGRAM_BYTES:
                raise ValueError('program_code must be a nonempty string of at most 1 MiB')
            if not isinstance(name, str) or not IDENTIFIER.fullmatch(name):
                raise ValueError('function_name must be a Python identifier')
            timeout = spec.get('eval_timeout_seconds')
            if type(timeout) is not int or not 1 <= timeout <= 7200:
                raise ValueError('eval_timeout_seconds must be an integer in [1,7200]')
            if self.settings.math_max_timeout_s:
                timeout = min(timeout, self.settings.math_max_timeout_s)
            admission = spec.get('admission_timeout_s', timeout)
            if type(admission) is not int or admission < 1:
                raise ValueError('admission_timeout_s must be a positive integer')
            return dict(program_code=code, function_name=name, eval_timeout_seconds=timeout,
                        admission_timeout_s=admission,
                        stdout_limit_bytes=min(limit, int(spec.get('stdout_limit_bytes') or limit)),
                        systemd=bool(self.settings.local_systemd))
        if task == 'kakeya':
            return self.validate_kakeya(spec, limit)
        if task == 'janestreet':
            return self.validate_janestreet(spec)
        if task == 'craftax':
            return self.validate_craftax(spec)
        if task == 'zapbench':
            return self.validate_zapbench(spec)
        source = spec.get('source')
        if not isinstance(source, str) or not source or len(source.encode()) > MAX_PROGRAM_BYTES:
            raise ValueError('source must be a nonempty string of at most 1 MiB')
        admission = spec.get('admission_timeout_s', 2400)
        if type(admission) is not int or admission < 1:
            raise ValueError('admission_timeout_s must be a positive integer')
        slots = spec.get('slots_per_host', self.families[task]['slots_per_host'])
        if type(slots) is not int or slots < 1:
            raise ValueError('slots_per_host must be a positive integer')
        contract = spec.get('resource_contract')
        if contract is not None and not isinstance(contract, dict):
            raise ValueError('resource_contract must be an object or null')
        if task == 'ahc':
            from tpu.science.ahc_resources import SEARCH_SUITES, SUITES, validate as validate_ahc
            validate_ahc(contract)
            if contract['program_cpus'] != self.families['ahc']['cpus']:
                raise ValueError(f"AHC box of {contract['program_cpus']} CPUs differs from this farm's "
                                 f"{self.families['ahc']['cpus']}-CPU AHC slots")
            suite, replica = spec.get('suite', 'search'), spec.get('replica')
            if suite not in SUITES:
                raise ValueError(f'suite must be one of {SUITES}')
            if suite not in SEARCH_SUITES and not spec.get('finalist'):
                raise ValueError('holdout and private suites grade finalists only (finalist: true)')
            if replica is not None and (not isinstance(replica, str) or not re.fullmatch(r'[A-Za-z0-9_.-]{1,64}', replica)):
                raise ValueError('replica must be a short identifier or null')
            return dict(source=source, resource_contract=contract, suite=suite, replica=replica,
                        finalist=bool(spec.get('finalist')), admission_timeout_s=admission)
        if task == 'routing':
            suite = spec.get('routing_suite', 'full')
            if suite not in ('full', 'q20'):
                raise ValueError('routing_suite must be full or q20')
            case = spec.get('case')  # parallel-v3: one suite case per request (ray_cpu.grade checks it)
            if case is not None and (not isinstance(case, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', case)):
                raise ValueError('case must be a short identifier or null')
            return dict(source=source, routing_suite=suite, resource_contract=contract,
                        slots_per_host=slots, admission_timeout_s=admission, **({'case': case} if case else {}))
        case = spec.get('case')
        if not isinstance(case, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', case):
            raise ValueError('case must be a short identifier')
        helper = spec.get('helper', 'none')
        if helper not in ('none', 'fast_proxy_v1'):
            raise ValueError('unknown placement helper')
        if contract is not None:
            from tpu.science.placement_resources import validate
            validate(contract)
        return dict(source=source, case=case, resource_contract=contract, slots_per_host=slots,
                    admission_timeout_s=admission, helper=helper)

    def validate_kakeya(self, spec, limit):
        code, name = spec.get('program_code'), spec.get('function_name')
        if not isinstance(code, str) or not code or len(code.encode()) > MAX_PROGRAM_BYTES:
            raise ValueError('program_code must be a nonempty string of at most 1 MiB')
        if not isinstance(name, str) or not IDENTIFIER.fullmatch(name):
            raise ValueError('function_name must be a Python identifier')
        timeout = spec.get('eval_timeout_seconds')
        low, high = KAKEYA_TIMEOUT_RANGE
        if type(timeout) is not int or not low <= timeout <= high:
            raise ValueError(f'eval_timeout_seconds must be an integer in [{low},{high}]')
        verify_seconds = spec.get('verify_timeout_seconds', 60)
        if type(verify_seconds) is not int or not 1 <= verify_seconds <= 300:
            raise ValueError('verify_timeout_seconds must be an integer in [1,300]')
        exact = spec.get('verify_exact', True)
        if type(exact) is not bool:
            raise ValueError('verify_exact must be a boolean')
        admission = spec.get('admission_timeout_s', timeout)
        if type(admission) is not int or admission < 1:
            raise ValueError('admission_timeout_s must be a positive integer')
        return dict(program_code=code, function_name=name, eval_timeout_seconds=timeout,
                    verify_timeout_seconds=verify_seconds, verify_exact=exact, admission_timeout_s=admission,
                    stdout_limit_bytes=min(limit, int(spec.get('stdout_limit_bytes') or limit)),
                    systemd=bool(self.settings.local_systemd))

    def validate_janestreet(self, spec):
        from tpu.science.janestreet import settings as js
        source = spec.get('source')
        if not isinstance(source, str) or not source or len(source.encode()) > MAX_PROGRAM_BYTES:
            raise ValueError('source must be a nonempty string of at most 1 MiB')
        # v2: the episode is required (no default) and must be a practice episode. v4 (per-host chip map): a
        # practice episode this host has no chip for is NOT a bad request -- it is admitted to its lane, which has
        # 0 slots here, so the farm answers 429 (retry_after LANE_RETRY_AFTER_S) and the client tries another farm
        # (the transport is family-aware, not lane-aware; a 400 would fail the candidate).
        window = spec.get('window')
        if window not in js.PRACTICE:
            raise ValueError(f'window must be a practice episode: {list(js.PRACTICE)}')
        admission = spec.get('admission_timeout_s', 1800)
        if type(admission) is not int or admission < 1:
            raise ValueError('admission_timeout_s must be a positive integer')
        label = spec.get('label', '')
        if not isinstance(label, str) or len(label) > 200:
            raise ValueError('label must be a short string')
        diagnostics = spec.get('diagnostics', False)
        if not isinstance(diagnostics, bool):
            raise ValueError('diagnostics must be a boolean')
        # v4: the validation grade asks for the evaluator's diagnostics (grade.py -> worker); dropping the flag here
        # graded every v4 validation without them (12-13: no clue line 2, no clip rate).
        return dict(source=source, window=window, admission_timeout_s=admission, label=label,
                    family_sha256=spec.get('family_sha256'), diagnostics=diagnostics)

    def validate_craftax(self, spec):
        from tpu.science.craftax import settings as cx
        source = spec.get('source')
        if not isinstance(source, str) or not source or len(source.encode()) > MAX_PROGRAM_BYTES:
            raise ValueError('source must be a nonempty string of at most 1 MiB')
        pool = spec.get('pool', cx.POOL)
        if pool not in ('search', 'val', 'test'):
            raise ValueError("pool must be 'search', 'val' or 'test'")
        seeds = spec.get('seeds', list(cx.SEEDS))
        if (not isinstance(seeds, list) or not seeds or len(seeds) > cx.MAX_SEEDS
                or any(type(s) is not int or s < 0 or s >= 100_000 for s in seeds) or len(set(seeds)) != len(seeds)):
            raise ValueError(f'seeds must be 1..{cx.MAX_SEEDS} unique integers in [0, 100000)')
        admission = spec.get('admission_timeout_s', 3600)
        if type(admission) is not int or admission < 1:
            raise ValueError('admission_timeout_s must be a positive integer')
        label = spec.get('label', '')
        if not isinstance(label, str) or len(label) > 200:
            raise ValueError('label must be a short string')
        return dict(source=source, pool=pool, seeds=seeds, admission_timeout_s=admission, label=label,
                    family_sha256=spec.get('family_sha256'))

    def validate_zapbench(self, spec):
        source = spec.get('source')
        if not isinstance(source, str) or not source or len(source.encode()) > MAX_PROGRAM_BYTES:
            raise ValueError('source must be a nonempty string of at most 1 MiB')
        mode = spec.get('mode', 'search')
        if mode not in ('search', 'isolated'):
            raise ValueError("mode must be 'search' or 'isolated'")
        admission = spec.get('admission_timeout_s', 3600)
        if type(admission) is not int or admission < 1:
            raise ValueError('admission_timeout_s must be a positive integer')
        label = spec.get('label', '')
        if not isinstance(label, str) or len(label) > 200:
            raise ValueError('label must be a short string')
        return dict(source=source, mode=mode, admission_timeout_s=admission, label=label,
                    family_sha256=spec.get('family_sha256'))

    # -- dispatch (monkeypatchable seam) ---------------------------------
    def dispatch(self, task, spec):
        """Return a Ray ObjectRef (or any awaitable) for one candidate."""
        root = self.worker_root
        if task == 'math':
            from tpu.science.math_grade import grade_math
            family = self.families['math']
            return grade_math.options(num_cpus=family['cpus'], memory=family['memory_gib'] * 1024 ** 3,
                                     resources={'grading_math': 1}, scheduling_strategy='SPREAD'
                                     ).remote(spec, self.families, root)
        if task == 'ahc':
            from tpu.science.ahc_ray import grade_ahc
            from tpu.science.ahc_resources import ray_options as ahc_options
            return grade_ahc.options(**ahc_options(spec['resource_contract']), resources={'grading_ahc': 1},
                                     scheduling_strategy='SPREAD').remote(
                spec['source'], root, resource_contract=spec['resource_contract'], suite=spec['suite'],
                replica=spec['replica'], admission_timeout_s=spec['admission_timeout_s'])
        if task == 'kakeya':
            from tpu.science.kakeya_grade import grade_kakeya
            family = self.families['kakeya']
            return grade_kakeya.options(num_cpus=family['cpus'] * RAY_CPUS_PER_CORE, memory=family['memory_gib'] * 1024 ** 3,
                                        resources={'grading_kakeya': 1}, scheduling_strategy='SPREAD'
                                        ).remote(spec, self.families, root)
        if task == 'janestreet':
            # One token per TPU chip and episode (grading_janestreet_<episode>): a grade only lands on a host whose
            # chip for that episode is free. The task itself only talks to the chip's persistent worker socket.
            from tpu.science.janestreet.grade import grade_janestreet
            return grade_janestreet.options(resources={janestreet_token(spec['window']): 1},
                                            scheduling_strategy='SPREAD').remote(spec, self.families, root)
        if task == 'craftax':
            # One token per TPU chip (grading_craftax): the task picks a free chip by flock and runs one child process
            # there in the family's pinned venv.
            from tpu.science.craftax.grade import grade_craftax
            return grade_craftax.options(resources={'grading_craftax': 1}, scheduling_strategy='SPREAD'
                                         ).remote(spec, self.families, root)
        if task == 'zapbench':
            # One token per TPU v6e chip (grading_zapbench): the task picks a free chip by flock, runs one child
            # process there in the family's pinned venv, and scores its predictions against targets it keeps.
            from tpu.science.zapbench.grade import grade_zapbench
            return grade_zapbench.options(resources={'grading_zapbench': 1}, scheduling_strategy='SPREAD'
                                          ).remote(spec, self.families, root)
        if task == 'routing':
            from tpu.science.ray_cpu import grade
            family = self.families['routing']
            return grade.options(num_cpus=family['cpus'], memory=family['memory_gib'] * 1024 ** 3,
                                 resources={'grading_routing': 1}, scheduling_strategy='SPREAD'
                                 ).remote('routing', spec['source'], root, admission_timeout_s=spec['admission_timeout_s'],
                                          slots_per_host=spec['slots_per_host'], routing_suite=spec['routing_suite'],
                                          **({'resource_contract': spec['resource_contract']} if spec['resource_contract'] else {}),
                                          **({'case': spec['case']} if spec.get('case') else {}))
        from tpu.science.placement_ray import grade_cpu_case
        from tpu.science.placement_resources import ray_options
        family = self.families['placement']
        options = dict(memory=family['memory_gib'] * 1024 ** 3,
                       resources={'placement_cpu_host': 1, 'grading_placement': 1}, scheduling_strategy='SPREAD')
        if spec['resource_contract']:
            options.update(ray_options(spec['resource_contract']))
        return grade_cpu_case.options(**options).remote(spec['source'], spec['case'], root, admission_timeout_s=spec['admission_timeout_s'],
                                               slots_per_host=spec['slots_per_host'], helper=spec['helper'],
                                               **({'resource_contract': spec['resource_contract']} if spec['resource_contract'] else {}))

    def cancel_ref(self, ref):
        if hasattr(ref, 'future'):
            import ray
            ray.cancel(ref, force=True)
        elif hasattr(ref, 'cancel'):
            ref.cancel()

    @staticmethod
    def awaitable(ref):
        return asyncio.wrap_future(ref.future()) if hasattr(ref, 'future') else ref

    # -- lifecycle --------------------------------------------------------
    def load(self, task):
        return dict(task=task, total=self.slots_total(task), running=self.dispatched(task),
                    queued=self.running(task) - self.dispatched(task))

    def lane_load(self, task, lane):
        total, dispatched = self.lane_slots(task, lane), self.dispatched(task, lane)
        return dict(total=total, running=dispatched, queued=self.running(task, lane=lane) - dispatched,
                    open_limit=math.ceil(total * OPEN_QUEUE_FACTOR))

    async def submit(self, lease, body):
        """Idempotent by request_id; returns (http_status, view).

        ``lease`` is the farm lease, or for an open request an identity
        ``dict(lease_id=None, owner_run=..., token=...)``."""
        try:
            spec = self.validate(body)
        except ValueError as exc:
            return 400, dict(detail=str(exc))
        request_id, task = body['request_id'], body['task']
        wanted = body.get('grader_sha256') or (body.get('contract') or {}).get('grader_sha256')
        if wanted is not None and wanted != self.grader_sha256:
            return 409, dict(detail=f'grader version mismatch: request {str(wanted)[:16]}, farm {self.grader_sha256[:16]}',
                             grader_sha256=self.grader_sha256)
        if task == 'janestreet':
            # The family's own code hash (vendored evaluator, windows, chip layout): tpu/science/janestreet is outside
            # grader_sha256's top-level glob, so the Kakeya/AHC hashes do not move with it.
            own = self.janestreet_sha256()
            if spec.get('family_sha256') != own:
                return 409, dict(detail=f"grader version mismatch (janestreet family): request "
                                        f"{str(spec.get('family_sha256'))[:16]}, farm {own[:16]}",
                                 grader_sha256=self.grader_sha256, family_sha256=own)
        if task == 'craftax':
            own = self.craftax_sha256()
            if spec.get('family_sha256') != own:
                return 409, dict(detail=f"grader version mismatch (craftax family): request "
                                        f"{str(spec.get('family_sha256'))[:16]}, farm {own[:16]}",
                                 grader_sha256=self.grader_sha256, family_sha256=own)
        if task == 'zapbench':
            own = self.zapbench_sha256()
            if spec.get('family_sha256') != own:
                return 409, dict(detail=f"grader version mismatch (zapbench family): request "
                                        f"{str(spec.get('family_sha256'))[:16]}, farm {own[:16]}",
                                 grader_sha256=self.grader_sha256, family_sha256=own)
        existing = self.entries.get(request_id)
        if existing is not None:
            if not self.owns(existing, lease):
                return 409, dict(detail='request belongs to another lease or client')
            existing.expires = time.monotonic() + REQUEST_TTL_S
            return 200, existing.view()
        if self.draining:
            return 429, dict(detail='farm draining', retry_after=600, draining=True, **self.load(task))
        if len(self.entries) >= self.settings.max_requests:
            return 429, dict(detail='grading registry full', retry_after=5, **self.load(task))
        limit = OPEN_QUEUE_FACTOR if lease.get('lease_id') is None else self.settings.queue_factor
        lane = self.lane(task, spec)
        if lane is not None:
            # Each lane (Jane Street episode) admits against its own slots: about one running + one queued per chip.
            if self.running(task, lane=lane) >= self.lane_slots(task, lane) * limit:
                return 429, dict(detail=f'grading queue full for {task} lane {lane}', retry_after=LANE_RETRY_AFTER_S,
                                 lane=lane, lane_load=self.lane_load(task, lane), **self.load(task))
        elif self.running(task) >= self.slots_total(task) * limit:
            return 429, dict(detail='grading queue full', retry_after=5, **self.load(task))
        entry = Entry(request_id=request_id, task=task, lease_id=lease.get('lease_id'),
                      owner_run=lease.get('owner_run') or '', scope=body.get('scope') or {},
                      token=None if lease.get('lease_id') else lease.get('token'), spec=spec, lane=lane)
        submitted_at = body.get('submitted_at')
        if isinstance(submitted_at, (int, float)) and 0 < submitted_at <= time.time() + 60:
            entry.age = float(submitted_at)
        self.entries[request_id] = entry
        queue = self.queues.setdefault(task, {}).setdefault(entry.owner_run, [])
        # Oldest original submission first, so a request moved here from a full farm keeps its place.
        position = next((i for i, other in enumerate(queue) if other.age > entry.age), len(queue))
        queue.insert(position, entry)
        self._event('grading_submitted', request_id=request_id, task=task, owner_run=entry.owner_run,
                    open=entry.lease_id is None)
        self._pump(task)
        return 202, entry.view()

    def zapbench_sha256(self):
        if getattr(self, '_zapbench_sha256', None) is None:
            from tpu.science.zapbench.settings import family_sha256
            self._zapbench_sha256 = family_sha256()
        return self._zapbench_sha256

    def craftax_sha256(self):
        if getattr(self, '_craftax_sha256', None) is None:
            from tpu.science.craftax.settings import family_sha256
            self._craftax_sha256 = family_sha256()
        return self._craftax_sha256

    def janestreet_sha256(self):
        if getattr(self, '_janestreet_sha256', None) is None:
            from tpu.science.janestreet.settings import family_sha256
            self._janestreet_sha256 = family_sha256()
        return self._janestreet_sha256

    def cpu_budget(self, task):
        """CPUs ``task`` may hold dispatched: an equal share of the grading CPUs among families with work,
        plus whatever those families leave unused.

        Each family's slots alone can fill the host pool, and Ray admits by free CPUs, not first come first
        served across task shapes: without shares, 2-CPU circuit cases take every freed core pair and 10-CPU
        qubit programs wait indefinitely. With shares, dispatched work never exceeds the pool either."""
        capacity = max(f['slots_per_host'] * f['cpus'] for f in self.families.values()) * max(1, len(self.ips))
        active = [name for name in self.families if self.running(name)]
        share = capacity / max(1, len(active))
        others = sum(min(self.running(name) * self.families[name]['cpus'], share) for name in active if name != task)
        return capacity - others

    def _pump_all(self):
        for task in self.families:
            self._pump(task)

    def _pump(self, task):
        """Dispatch queued entries round-robin across runs while family slots and its CPU share are free.

        In a laned family a run's oldest entry whose lane has a free slot goes next; a run with none is skipped."""
        queues = self.queues.get(task) or {}
        cpus = self.families[task]['cpus']
        while (queues and self.dispatched(task) < self.slots_total(task)
               and (self.dispatched(task) + 1) * cpus <= self.cpu_budget(task)):
            runs = sorted(queues)
            last = self.turn.get(task)
            order = [r for r in runs if last is None or r > last] + [r for r in runs if not (last is None or r > last)]
            # (A non-queued entry is stale: picked only to be dropped below.)
            pick = next(((run, entry) for run in order for entry in queues[run]
                         if entry.state != 'queued' or self.lane_free(entry)), None)
            if pick is None:
                break  # every queued entry waits for its lane
            run, entry = pick
            self.turn[task] = run
            queues[run].remove(entry)
            if not queues[run]:
                del queues[run]
            if entry.state != 'queued':
                continue
            entry.state = 'running'
            entry.waiter = asyncio.create_task(self._run(entry, entry.spec))

    def _unqueue(self, entry):
        runs = self.queues.get(entry.task) or {}
        queue = runs.get(entry.owner_run)
        if queue and entry in queue:
            queue.remove(entry)
            if not queue:
                del runs[entry.owner_run]

    async def _run(self, entry, spec):
        try:
            # Craftax: the wire request id reaches the grade (child log names, farm-side tracing).
            entry.ref = self.dispatch(entry.task, dict(spec, request_id=entry.request_id) if entry.task in ('craftax', 'zapbench')
                                      else spec)
            entry.state = 'running'
            entry.started = time.monotonic()
            result = await self.awaitable(entry.ref)
            if not isinstance(result, dict):
                raise RuntimeError('executor returned a non-dict result')
            from tpu.science.placement_runtime import reject_infrastructure_result
            reject_infrastructure_result(result)
            # Where it was graded (recorded only; the reward is untouched).
            result['metrics'] = dict(result.get('metrics') or {}, grader_sha256=self.grader_sha256, **self.metadata)
            entry.result = result
            entry.host = (result.get('metrics') or {}).get('host')
            entry.state = 'done'
            if result.get('error') or result.get('correctness') == 0:
                self.counters['candidate_failures'] += 1
            else:
                self.counters['completed'] += 1
        except asyncio.CancelledError:
            entry.state = 'cancelled'
            entry.error = dict(**{'class': entry.cancel_kind}, detail='cancelled')
            self.counters['cancelled'] += 1
        except Exception as exc:
            kind, detail = infrastructure_error(exc)
            entry.state = 'cancelled' if kind == 'cancelled' else 'failed'
            entry.error = dict(**{'class': entry.cancel_kind if kind == 'cancelled' else kind}, detail=detail)
            self.counters['cancelled' if kind == 'cancelled' else 'infra_failures'] += 1
        finally:
            entry.finished = time.monotonic()
            entry.done.set()
            self._event('grading_finished', request_id=entry.request_id, task=entry.task, state=entry.state,
                        error=(entry.error or {}).get('class'))
            self._pump_all()  # freed CPUs may belong to another family's share

    async def result(self, lease, request_id, wait=0):
        entry = self.entries.get(request_id)
        if entry is None:
            return None
        if not self.owns(entry, lease):
            return None
        entry.expires = time.monotonic() + REQUEST_TTL_S
        if wait > 0 and not entry.done.is_set():
            try:
                await asyncio.wait_for(entry.done.wait(), timeout=min(wait, self.settings.long_poll_seconds))
            except (TimeoutError, asyncio.TimeoutError):
                pass
        if entry.state in TERMINAL and entry.fetched is None:
            entry.fetched = time.monotonic()
        return entry.view()

    async def results(self, lease, request_ids, wait=0):
        """Batch long-poll: views of many owned ids, returned once any is terminal or after ``wait`` s.

        Each poll renews every listed request's TTL. Unknown or foreign ids map to None."""
        owned = {}
        for request_id in request_ids:
            entry = self.entries.get(request_id)
            if entry is not None and self.owns(entry, lease):
                entry.expires = time.monotonic() + REQUEST_TTL_S
                owned[request_id] = entry
        pending = [e for e in owned.values() if e.state not in TERMINAL]
        if wait > 0 and pending and len(pending) == len(owned):
            waiters = [asyncio.ensure_future(e.done.wait()) for e in pending]
            try:
                await asyncio.wait(waiters, timeout=min(wait, self.settings.long_poll_seconds),
                                   return_when=asyncio.FIRST_COMPLETED)
            finally:
                for waiter in waiters:
                    waiter.cancel()
        now = time.monotonic()
        for entry in owned.values():
            if entry.state in TERMINAL and entry.fetched is None:
                entry.fetched = now
        return {request_id: (owned[request_id].view() if request_id in owned else None) for request_id in request_ids}

    async def expire(self, now=None):
        """Cancel accepted requests nobody polled within the TTL (their client is gone or moved them)."""
        now = time.monotonic() if now is None else now
        stale = [e.request_id for e in self.entries.values() if e.state not in TERMINAL and e.expires < now]
        for request_id in stale:
            await self.cancel(request_id, 'request TTL expired: its client stopped polling')
        return len(stale)

    async def cancel(self, request_id, reason, kind='cancelled'):
        entry = self.entries.get(request_id)
        if entry is None:
            return None
        if entry.state not in TERMINAL:
            entry.cancel_kind = kind
            if entry.waiter is None:
                # Still in its run's queue here: never dispatched.
                self._unqueue(entry)
                entry.state = 'cancelled'
                entry.error = dict(**{'class': kind}, detail='cancelled')
                entry.finished = time.monotonic()
                entry.done.set()
                self.counters['cancelled'] += 1
            if entry.ref is not None:
                try:
                    self.cancel_ref(entry.ref)
                except Exception:
                    pass
            if entry.waiter is not None and not entry.waiter.done():
                entry.waiter.cancel()
                await asyncio.gather(entry.waiter, return_exceptions=True)
            if entry.state not in TERMINAL:
                # Cancelled after the pump picked it but before _run started: _run's cleanup never ran.
                entry.state = 'cancelled'
                entry.error = dict(**{'class': kind}, detail='cancelled')
                entry.finished = time.monotonic()
                entry.done.set()
                self.counters['cancelled'] += 1
                self._pump_all()
            self._event('grading_cancelled', request_id=request_id, reason=reason)
        return entry.view()

    async def cancel_all(self, reason, *, include_open=False):
        """Cancel leased work (lease release/expiry/takeover); open requests survive unless closing."""
        active = [e.request_id for e in self.entries.values() if e.state not in TERMINAL
                  and (include_open or e.lease_id is not None)]
        for request_id in active:
            await self.cancel(request_id, reason)
        if active:
            self._event('grading_cancel_all', reason=reason, requests=len(active))
        return len(active)

    async def shut_down(self, deadline, linger=30):
        """Drain for a worker that is going away: refuse new grades, let dispatched ones finish until
        ``deadline`` (monotonic), cancel the rest as 'draining', then wait up to ``linger`` s for
        their clients to fetch that verdict (an unseen cancel would look like a lost farm).
        ``drain_deadline`` may be lowered while it waits (a SIGTERM during a time-limit drain)."""
        self.draining, self.drain_deadline = True, deadline
        self._event('grading_draining', running=self.running())
        for entry in list(self.entries.values()):
            if entry.state == 'queued' and entry.waiter is None:
                await self.cancel(entry.request_id, 'farm draining', kind='draining')
        while self.running() and time.monotonic() < self.drain_deadline:
            await asyncio.sleep(.2)
        left = [e.request_id for e in self.entries.values() if e.state not in TERMINAL]
        for request_id in left:
            await self.cancel(request_id, 'farm draining', kind='draining')
        drained = [e for e in self.entries.values() if (e.error or {}).get('class') == 'draining']
        end = time.monotonic() + linger
        while any(e.fetched is None for e in drained) and time.monotonic() < end:
            await asyncio.sleep(.2)
        self._event('grading_drained', cancelled=len(drained), unfetched=sum(e.fetched is None for e in drained))
        return len(drained)

    async def drain(self, timeout):
        deadline = time.monotonic() + timeout
        while self.running(leased_only=True) and time.monotonic() < deadline:
            await asyncio.sleep(.05)
        return self.running(leased_only=True) == 0

    def _event(self, event, **fields):
        try:
            self.report(event, **fields)
        except Exception:
            pass

    def reap(self, now=None):
        """Drop terminal results after the retention window (or its ceiling)."""
        now = time.monotonic() if now is None else now
        retention, ceiling = self.settings.result_retention_seconds, 4 * self.settings.result_retention_seconds
        removed = 0
        for request_id, entry in list(self.entries.items()):
            if entry.state not in TERMINAL:
                continue
            expired = (entry.fetched is not None and now - entry.fetched >= retention) or \
                      (entry.finished is not None and now - entry.finished >= ceiling)
            if expired:
                del self.entries[request_id]
                removed += 1
        return removed

    async def _reap_loop(self):
        while True:
            await asyncio.sleep(5)
            self.reap()
            try:
                await self.expire()
            except Exception:
                pass

    async def _warmup(self):
        """One reference grade per family per host marks the farm ready."""
        try:
            import ray
            from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
            if not ray.is_initialized():
                self.readiness = dict(error='ray not initialized')
                return
            nodes = {n['NodeManagerAddress']: n['NodeID'] for n in ray.nodes() if n['Alive']}
            for name in self.families:
                for ip in self.ips:
                    node = nodes.get(ip)
                    if node is None:
                        self.readiness[f'{name}@{ip}'] = 'node missing'
                        continue
                    strategy = NodeAffinitySchedulingStrategy(node, soft=False)
                    if name == 'math':
                        from tpu.science.math_grade import grade_math
                        family = self.families['math']
                        spec = dict(program_code=REFERENCE_MATH, function_name='construct_function',
                                    eval_timeout_seconds=60, admission_timeout_s=600, stdout_limit_bytes=1024,
                                    systemd=bool(self.settings.local_systemd))
                        ref = grade_math.options(num_cpus=family['cpus'], memory=family['memory_gib'] * 1024 ** 3,
                                                resources={'grading_math': 1}, scheduling_strategy=strategy
                                                ).remote(spec, self.families, self.worker_root)
                        result = await self.awaitable(ref)
                        ok = isinstance(result, dict) and result.get('result') == [1.0] * 1000
                        self.readiness[f'{name}@{ip}'] = 'ok' if ok else f'reference mismatch: {str(result)[:200]}'
                    elif name == 'ahc':
                        # The deterministic seed on the search suite: compile, sandbox, timer, tester and
                        # suite digest must all reproduce its pinned per-case scores on this host.
                        from tpu.science.ahc_ray import grade_ahc
                        from tpu.science.ahc_resources import contract as ahc_contract, ray_options as ahc_options
                        from tpu.science.ahc_resources import reference_program, check_reference
                        family = self.families['ahc']
                        runtime = ahc_contract(slots=family['cpus'] - 1)
                        result = await self.awaitable(grade_ahc.options(
                            **ahc_options(runtime), resources={'grading_ahc': 1}, scheduling_strategy=strategy
                        ).remote(reference_program(), self.worker_root, resource_contract=runtime,
                                 replica='readiness-' + ip))
                        check_reference(result)
                        self.readiness[f'{name}@{ip}'] = 'ok'
                    elif name == 'kakeya':
                        # Keich's construction through the full path (sandbox, JSON channel, exact recheck).
                        from tpu.science.kakeya_grade import grade_kakeya
                        from tpu.science.kakeya_verify import reference_program, check_reference
                        family = self.families['kakeya']
                        spec = dict(program_code=reference_program(), function_name='run', eval_timeout_seconds=60,
                                    verify_timeout_seconds=60, verify_exact=True, admission_timeout_s=600,
                                    stdout_limit_bytes=1024, systemd=bool(self.settings.local_systemd))
                        ref = grade_kakeya.options(num_cpus=family['cpus'] * RAY_CPUS_PER_CORE, memory=family['memory_gib'] * 1024 ** 3,
                                                   resources={'grading_kakeya': 1}, scheduling_strategy=strategy
                                                   ).remote(spec, self.families, self.worker_root)
                        result = await self.awaitable(ref)
                        problem = check_reference(result)
                        self.readiness[f'{name}@{ip}'] = 'ok' if problem is None else f'reference mismatch: {problem}'
                    elif name == 'janestreet':
                        # Evgenia's rule on EVERY chip (one grade per token, so each takes a different chip): the
                        # worker, its window's resident days, models and calibration must reproduce r2_base there.
                        from tpu.science.janestreet import settings as js
                        from tpu.science.janestreet.grade import grade_janestreet, reference_program, check_reference
                        refs = [grade_janestreet.options(resources={janestreet_token(window): 1},
                                                         scheduling_strategy=strategy)
                                .remote(dict(source=reference_program(), window=window, admission_timeout_s=5400,
                                             label='readiness', request_id=f'readiness-{ip}-{i}',
                                             family_sha256=self.janestreet_sha256()), self.families, self.worker_root)
                                for i, window in enumerate(js.CHIP_WINDOWS)]
                        problems = []
                        for i, ref in enumerate(refs):
                            try:
                                result = await self.awaitable(ref)
                                problem = check_reference(result)
                            except Exception as exc:
                                problem = f'{type(exc).__name__}: {str(exc)[:200]}'
                            if problem:
                                problems.append(f'grade {i}: {problem}')
                        self.readiness[f'{name}@{ip}'] = 'ok' if not problems else '; '.join(problems)[:600]
                    elif name == 'craftax':
                        # The seed program on EVERY chip of each host (one grade per token, concurrently, so each takes
                        # a different chip; 8 seeds, ~15 min): venv, TPU, harness and speed patches must reproduce the
                        # stored baseline (exactly on v6e; within 4 points elsewhere).
                        from tpu.science.craftax import settings as cx
                        from tpu.science.craftax.grade import grade_craftax, reference_program, check_reference
                        refs = [grade_craftax.options(resources={'grading_craftax': 1}, scheduling_strategy=strategy
                                                      ).remote(dict(source=reference_program(), pool=cx.POOL,
                                                                    seeds=list(cx.SEEDS), admission_timeout_s=5400,
                                                                    label='readiness', request_id=f'readiness-{ip}-{i}',
                                                                    family_sha256=self.craftax_sha256()),
                                                               self.families, self.worker_root)
                                for i in range(self.families['craftax']['slots_per_host'])]
                        problems = []
                        for i, ref in enumerate(refs):
                            try:
                                problem = check_reference(await self.awaitable(ref))
                            except Exception as exc:
                                problem = f'{type(exc).__name__}: {str(exc)[:200]}'
                            if problem:
                                problems.append(f'grade {i}: {problem}')
                        self.readiness[f'{name}@{ip}'] = 'ok' if not problems else '; '.join(problems)[:600]
                    elif name == 'zapbench':
                        # The seed program on EVERY chip of each host (one grade per token, concurrently; ~21 min):
                        # venv, data, a v6e chip and the harness must reproduce the stored baseline within its
                        # tolerance (not bitwise: the seed program stops training on the wall clock).
                        from tpu.science.zapbench.grade import grade_zapbench, reference_program, check_reference
                        refs = [grade_zapbench.options(resources={'grading_zapbench': 1}, scheduling_strategy=strategy
                                                       ).remote(dict(source=reference_program(), mode='search',
                                                                     admission_timeout_s=5400, label='readiness',
                                                                     request_id=f'readiness-{ip}-{i}',
                                                                     family_sha256=self.zapbench_sha256()),
                                                                self.families, self.worker_root)
                                for i in range(self.families['zapbench']['slots_per_host'])]
                        problems = []
                        for i, ref in enumerate(refs):
                            try:
                                problem = check_reference(await self.awaitable(ref))
                            except Exception as exc:
                                problem = f'{type(exc).__name__}: {str(exc)[:200]}'
                            if problem:
                                problems.append(f'grade {i}: {problem}')
                        self.readiness[f'{name}@{ip}'] = 'ok' if not problems else '; '.join(problems)[:600]
                    elif name == 'placement':
                        from tpu.science.placement_runtime import validate_runtime, REFERENCE_SOURCE, check_reference
                        from tpu.science.placement_resources import contract, ray_options
                        from tpu.science.placement_ray import grade_cpu_case
                        family = self.families[name]
                        manifest = await self.awaitable(ray.remote(num_cpus=1, scheduling_strategy=strategy)(
                            validate_runtime).remote(self.worker_root, imports=True))
                        case = 'ibm01'
                        runtime = contract(family['slots_per_host'], cpus=family['cpus'],
                                           memory_gib=family['memory_gib'])
                        result = await self.awaitable(grade_cpu_case.options(
                            **ray_options(runtime),
                            resources={'placement_cpu_host': 1, 'grading_placement': 1},
                            scheduling_strategy=strategy).remote(
                                REFERENCE_SOURCE, case, self.worker_root,
                                slots_per_host=family['slots_per_host'], resource_contract=runtime,
                                helper=os.environ.get('SCIENCE_PLACEMENT_HELPER', 'none')))
                        check_reference(result, manifest, case)
                        self.readiness[f'{name}@{ip}'] = 'ok'
                    else:
                        root = self.worker_root

                        def prepared(root=root):
                            return bool(root) and Path(root, '.science/ready.json').is_file()
                        ref = ray.remote(num_cpus=0.1, scheduling_strategy=strategy)(prepared).remote()
                        ok = await self.awaitable(ref)
                        self.readiness[f'{name}@{ip}'] = 'ok' if ok else 'science worker not prepared'
            self.ready = all(v == 'ok' for v in self.readiness.values()) and bool(self.readiness)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.readiness = dict(error=f'{type(exc).__name__}: {exc}'[:400])
        self._event('grading_readiness', ready=self.ready, readiness=self.readiness)

    async def close(self):
        await self.cancel_all('service closing', include_open=True)
        for task in (self.reaper, self.warmup_task):
            if task is not None and not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
