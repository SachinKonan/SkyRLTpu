"""Trainer-less no-train (RQ4) run on a controller host without TPUs.

A frozen policy that is the base model (no LoRA) needs no trainer: the only
TPU work is farm generation. This process stands in for a remote-only
trainer slice. It runs the same control-only Ray Serve ingress the trainer
head runs (serving.Ingress, no engines) on 127.0.0.1, feeds it the farms that
local_farms.py tunnels, holds the run reservation like controller.py, then
runs the seeded bootstrap and the frozen client against it. The client
samples the base model straight from the ingress (TTD_FROZEN_BASE_URL) and
grades every candidate on the leased farms (no local grading pool).

``--driver simpletes`` runs the inference-only SimpleTES baseline instead of the
bootstrap + frozen client, on the same ingress, leases and grading transport
(tpu.simpletes.local_driver, imported from ``--simpletes-root``).

``--driver ingress`` runs only the ingress, the farm lease loop and the reservation
heartbeat for ONE (model, adapter): no bootstrap, no client child. With
``--adapter-tar`` it uploads that adapter exactly as the frozen client does
(same lora name ``frozen-<sha16>``, same retry rules), then writes
``<run>/ingress-ready.json`` (url, instance, lora name, sha256) and the client
environment a frozen client would get (``<run>/ingress-client-env.json``, mode
0600) for an external driver (tpu.momo) to use, and blocks until SIGTERM. The
reservation is closed (leases released) on exit and the ready file removed.
It does not wait for a first farm, and its ingress takes no admission lease
(external_pool_admission_lease off): farms are leased only inside the sampling
phases the driver opens (/skyrl/v1/borrowing/begin ... end), i.e. only while the
driver has jobs for this adapter.

``--driver ingress --adapter-tars A B C`` is the MODEL-level ingress (tpu.momo
models.<m>.ingress 'model'): one ingress for all of a model's adapters. Its
inference.max_loras becomes the number of tars, it commits every tar
(``frozen-<sha16>`` each), leases only farms that advertise that many LoRA
slots, publishes ALL the adapters on each farm it leases and serves a farm
only once all of them are attested there. Requests name their adapter; the
ingress balances them over its farms. The ready file lists the adapters
(``adapters``: lora name, sha256, tar).

``--adapter-spare-slots 1`` (tpu.momo MOMO-train): inference.max_loras = tars + 1,
so only farms with that many LoRA slots (farm profile inference.max_loras = the
model's adapters + 1) are leased. A new version of one adapter (an upload with
previous_lora_name) is then swapped MAKE-BEFORE-BREAK: every leased farm loads
it into the spare slot while it keeps serving everything, serves new groups of
it from the load on, and unloads the old version once its groups in flight are
done; nothing is drained and no farm leaves the pool. A second replacement that
finds the spare slot occupied waits for it. Without a spare slot the swap is in
place: each farm lets ALL its groups finish first.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

import httpx

from .commands import client_environment
from .config import Config
from .events import emit

# Events that show the client is doing work: generation on a farm or grading.
WORK_EVENTS = (b'"borrow_generated"', b'"grading_dispatched"', b'"grading_completed"')


def candidates(registry, config, limit):
    """Farms serving this model with room for the run's context: the ones this run holds first, then free ones."""
    own, free = [], []
    for farm in registry.get('farms', []):
        if not (farm.get('ok') and farm.get('tunnel_ok') and config.model in (farm.get('models') or [])):
            continue
        contract = (farm.get('capabilities') or {}).get('contract') or {}
        if contract.get('max_model_length', config.client_context_window) < config.client_context_window:
            continue  # a 32k request on a shorter farm is rejected (400) and fails the run
        owner = (farm.get('owner_run') or '').split(':', 1)[0]
        if owner == config.run_id:
            own.append(farm['url'])
        elif farm.get('state') in ('unleased', 'expired'):
            free.append(farm['url'])
    return sorted(set(own)) + sorted(set(free) - set(own))[:max(0, limit - len(set(own)))]


def _model_caps(ready, borrowings):
    """discovery.model_caps_from (copied: discovery.py imports SkyPilot): per-model fair-share cap."""
    import collections
    active, idle = collections.Counter(), collections.Counter()
    for model, b in borrowings:
        b = b or {}
        if b.get('held') or b.get('preparing'):
            active[model] += 1
        elif b.get('phase'):
            idle[model] += 1
    caps = {}
    for model, n in active.items():
        reserve = 1 if idle[model] and ready.get(model, 0) > n else 0
        if n >= 2 or reserve:
            caps[model] = max(1, -(-(ready.get(model, 0) - reserve) // n))
    return caps


def yield_plan(registry, config, held, limit, trainer_models, stable_free=None, reserve_per_idle=1):
    """What a low-priority run may hold given every trainer's state in the discovery registry.

    Trainers come first, but only when farms are actually short. For this run's model:
      need = (idle trainers: 1 farm each, so a phase can start at once)
           + (generating trainers below share = min(target, discovery's per-model cap): their shortfall)
      free = ready farms of the model that are unleased now and were on the previous read too
             (`stable_free`: a farm a trainer is mid-acquiring may still read 'unleased' once)
    We may hold min(limit, held + free - need); anything above that is handed back (largest need first).
    A trainer with free farms it does not take is not farm-limited, so it does not force a hand-back.
    Trainer models come from `trainer_models` (run_id -> model, from private-hosts.json); rows whose
    state is identity_mismatch are ignored. Unknown trainers count as idle trainers of every model.
    Returns dict(offer=[urls], yield_=[urls], free_now=[urls], ...).
    """
    farms = [f for f in registry.get('farms', []) if isinstance(f, dict) and f.get('ok')
             and f.get('health', 'healthy') == 'healthy']
    mine = [f for f in farms if config.model in (f.get('models') or [])
            and ((f.get('capabilities') or {}).get('contract') or {}).get(
                'max_model_length', config.client_context_window) >= config.client_context_window]
    ready = {}
    for f in farms:
        m = (f.get('models') or [None])[0]
        ready[m] = ready.get(m, 0) + 1
    trainers = []
    groups = registry.get('trainers') or {}
    for group in (groups.values() if isinstance(groups, dict) else []):
        for t in (group if isinstance(group, list) else []):
            if not isinstance(t, dict) or t.get('run_id') == config.run_id or t.get('state') == 'identity_mismatch':
                continue
            b = t.get('borrowing') if isinstance(t.get('borrowing'), dict) else {}
            trainers.append((t.get('run_id'), trainer_models.get(t.get('run_id')), b))
    caps = _model_caps(ready, [(m, b) for _, m, b in trainers if m])
    need, short, idle = 0, [], 0
    for run, model, b in trainers:
        if model is not None and model != config.model:
            continue
        held_t = len(b.get('held') or [])
        generating = bool(held_t or b.get('preparing'))
        try:
            target = int(b.get('target') or 1)
        except (TypeError, ValueError):
            target = 1
        if not generating or model is None:
            idle += 1
            need += reserve_per_idle
        else:
            gap = min(target, caps.get(model, target)) - held_t
            if gap > 0:
                short.append(run)
                need += gap
    held = [u for u in held if u]
    free_now = [f.get('url') for f in mine if f.get('state') in ('unleased', 'expired') and f.get('url') not in held]
    stable = [u for u in free_now if stable_free is None or u in stable_free]
    allowance = max(0, min(limit, len(held) + len(stable) - need))
    keep = held[:allowance]
    offer = keep + stable[:max(0, allowance - len(keep))]
    why = 'farms short: hand back' if len(held) > allowance else 'spare farms'
    return dict(offer=offer, yield_=held[allowance:], free_now=free_now, why=why, short=short, idle=idle,
                need=need, free=len(stable), allowance=allowance)


def child_environment(config, root, args, gcs):
    env = client_environment(config, root, '127.0.0.1')
    url = f'http://127.0.0.1:{config.ports.inference}'
    env.update(RAY_AUTH_MODE='token', RAY_AUTH_TOKEN=os.environ['RAY_AUTH_TOKEN'])
    env.update(HF_HOME=str(args.hf_home), HF_HUB_OFFLINE='1', RAY_ADDRESS=gcs,
               TTD_FROZEN_BASE_URL=url,
               # No systemd grading pool on this host: every grade goes to a farm.
               SKYRL_GRADING_LOCAL_SLOTS='0', SKYRL_GRADING_LOCAL_HOSTS='0',
               PYTHONPATH=f'{args.package}:{args.source}:{args.source / "tpu"}:{args.source / "third_party/discover"}')
    if args.driver == 'simpletes':
        # Last on the path: `tpu` is a namespace package, so only tpu.simpletes (and the vendored
        # SimpleTES next to it) come from this tree; tpu.science/tpu.swarm stay the run's package.
        env['PYTHONPATH'] += f':{args.simpletes_root}'
    if args.adapter_tar:
        # Saved adapter (npz_to_peft.py): the client uploads it to the ingress, which commits it and
        # borrows farms with it; phases are adapter phases, not base-model ones.
        env['TTD_FROZEN_ADAPTER_TAR'] = str(args.adapter_tar)
        env.pop('SKYRL_BORROWING_BASE_MODEL', None)  # a profile value would force base-model phases
    elif getattr(args, 'adapter_tars', None):
        env.pop('SKYRL_BORROWING_BASE_MODEL', None)  # model-level ingress: adapter phases, the driver names each
    else:
        env['SKYRL_BORROWING_BASE_MODEL'] = '1'
    env.pop('TINKER_BASE_URL', None)
    # workload_environment drops ambient TTD_* settings; eager steps are a per-run choice of the
    # launcher (client-only, outside the bootstrap contract), so pass it through explicitly.
    for key in ('TTD_EAGER_STEP_FRACTION', 'TTD_RENDERER_DATE'):
        if os.environ.get(key):
            env[key] = os.environ[key]
    # Open grading (a per-run launcher choice, like eager steps): grade on up to K farms of any
    # model from the same registry this runner offers farms from, besides the leased ones.
    env['SKYRL_RUN_ID'] = config.run_id
    if os.environ.get('SKYRL_OPEN_GRADING') == '1':
        env.update(SKYRL_OPEN_GRADING='1', SKYRL_GRADING_REGISTRY=str(args.registry),
                   SKYRL_OPEN_GRADING_K=os.environ.get('SKYRL_OPEN_GRADING_K') or '4')
    if args.num_epochs:
        # Client-only: the frozen client resumes at its global step, and the
        # bootstrap contract (profile config) is unaffected.
        env['NUM_EPOCHS'] = str(args.num_epochs)
    return env


class Run:
    def __init__(self, args):
        self.args = args
        self.config = Config.load(args.config)
        if not (self.config.inference.remote_only and self.config.client_env.get('TTD_FROZEN_POLICY') == '1'
                and float(self.config.client_learning_rate) == 0.0):
            raise SystemExit('local no-train runs require a remote-only frozen profile with learning rate 0')
        if args.yield_to_trainers and not (args.trainer_models and Path(args.trainer_models).is_file()):
            raise SystemExit('--yield-to-trainers needs --trainer-models (JSON run_id -> model)')
        self.root = Path(self.config.root).expanduser()
        self.run = self.root / 'runs' / self.config.run_id
        self.run.mkdir(parents=True, exist_ok=True)
        self.log = self.run / 'local.jsonl'
        self.url = f'http://127.0.0.1:{self.config.ports.inference}'
        self.instance = None
        self.stopping = threading.Event()
        self.child = None

    def report(self, event, **fields):
        emit(self.log, event, run_id=self.config.run_id, **fields)

    def ingress_config(self):
        """The profile config with this runner's ingress-only overrides (never the bootstrap contract)."""
        raw = self.config.to_dict()
        if self.args.farm_group_cap:
            # Ingress-only: groups in flight per leased farm. The bootstrap
            # contract hashes the profile config, so the profile keeps its value.
            raw['inference']['external_pool_max_concurrent_requests'] = self.args.farm_group_cap
            self.report('farm_group_cap', groups_per_farm=self.args.farm_group_cap,
                        profile=self.config.inference.external_pool_max_concurrent_requests)
        if self.args.driver == 'ingress':
            # The external driver opens a sampling phase only while it has jobs for this adapter: hold no farm
            # outside one (no admission lease), so an adapter MOMO is not using leaves its farms to others.
            raw['inference']['external_pool_admission_lease'] = False
        tars = getattr(self.args, 'adapter_tars', None)
        if tars:
            # Model-level ingress: every tar stays committed here and resident on each leased farm.
            # --adapter-spare-slots N: N more slots than adapters, here and (so) on every farm it leases; with one
            # spare a replaced adapter is swapped make-before-break (serving.Ingress.replace_adapter_hot).
            spare = int(getattr(self.args, 'adapter_spare_slots', 0) or 0)
            raw['inference']['max_loras'] = max(len(tars) + spare, raw['inference'].get('max_loras', 1))
            self.report('model_ingress', adapters=len(tars), spare_slots=spare,
                        max_loras=raw['inference']['max_loras'])
        if self.args.farm_target:
            # Ingress-only, like the group cap: farms this run may lease at once.
            raw['inference']['external_pool_target_leases'] = self.args.farm_target
            self.report('farm_target_override', leases=self.args.farm_target,
                        profile=self.config.inference.external_pool_target_leases)
        return raw

    def start_ingress(self):
        # This host is shared: the run's Ray cluster accepts only its own token,
        # which the bootstrap and client inherit through the environment.
        import secrets
        os.environ.setdefault('RAY_AUTH_TOKEN', secrets.token_hex(32))
        os.environ['RAY_AUTH_MODE'] = 'token'
        # Discovery's registry tells the ingress whether an unreachable farm is down or only our path is.
        os.environ['SKYRL_FARM_REGISTRY'] = str(self.args.registry)
        import ray
        from ray import serve
        from .serving import Catalog, Ingress
        if os.environ.get('RAY_ADDRESS'):
            # On a trainer host this would attach to the trainer's own Ray (and its Serve app).
            raise SystemExit('refusing to start with RAY_ADDRESS set; this runner owns a private local Ray')
        ray.init(address='local', num_cpus=4, include_dashboard=False, namespace=self.config.run_id,
                 _node_ip_address='127.0.0.1',
                 _temp_dir=f'/tmp/rq4-{os.getuid()}-{self.config.ports.inference}')
        self.gcs = ray.get_runtime_context().gcs_address
        catalog = Catalog.options(name='inference-catalog').remote([], self.config.inference.restart_limit)
        serve.start(proxy_location='HeadOnly', http_options={'host': '127.0.0.1', 'port': self.config.ports.inference})
        raw = self.ingress_config()
        serve.run_many([serve.RunTarget(target=Ingress.bind(raw, [], catalog, []),
                                        name='skyrl-training')],
                       wait_for_ingress_deployment_creation=False, wait_for_applications_running=False)
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            try:
                status = httpx.get(self.url + '/status', timeout=10).json()
                if status.get('remote_only') and httpx.get(self.url + '/health', timeout=10).status_code == 200:
                    self.instance = status['instance']
                    self.report('local_control_plane', instance=self.instance, gcs=self.gcs)
                    return
            except (httpx.HTTPError, ValueError, KeyError):
                pass
            time.sleep(2)
        raise TimeoutError('local ingress did not become ready')

    def push_farms_yielding(self):
        """Low-priority supervision (--yield-to-trainers): every 15 s read the discovery registry (every
        trainer's borrowing state + every farm's lease state), offer only spare farms, and hand farms back
        when trainers of this model are short. Any failure here stops the run (the borrower's dead-man
        switch also hands everything back if these updates stop for 90 s)."""
        trainer_models = json.loads(Path(self.args.trainer_models).read_text())
        last, stable_free = None, None
        try:
            while not self.stopping.is_set():
                try:
                    # Re-read every tick: trainers launched after this run started would otherwise count as
                    # idle trainers of every model and starve the run. A bad read keeps the previous map.
                    try:
                        trainer_models = json.loads(Path(self.args.trainer_models).read_text())
                    except (OSError, ValueError):
                        pass
                    registry = json.loads(Path(self.args.registry).read_text())
                    age = time.time() - float(registry.get('updated') or registry.get('time') or 0)
                    mine = httpx.get(self.url + '/skyrl/v1/borrowing/services', timeout=10).json()
                    held = list((mine.get('borrowing') or {}).get('held') or [])
                    if age > self.args.registry_max_age:
                        # Blind: a stale view cannot see a waiting trainer. Hand everything back.
                        plan = dict(offer=[], yield_=held, free_now=[], why=f'registry stale ({age:.0f} s)')
                    else:
                        plan = yield_plan(registry, self.config, held, self.args.farm_target or
                                          self.config.inference.external_pool_target_leases,
                                          trainer_models, stable_free)
                    stable_free = set(plan['free_now'])
                except (OSError, ValueError, httpx.HTTPError) as exc:
                    # Transient (partial registry write, ingress busy): skip this tick; the dead-man
                    # switch covers a long outage.
                    self.report('yield_plan_failed', reason=f'{type(exc).__name__}: {exc}'[:300])
                    self.stopping.wait(15)
                    continue
                body = dict(model=self.config.model, run_id=self.config.run_id, instance=self.instance,
                            urls=plan['offer'] or held or [], group=self.config.inference.external_pool_discovery_group,
                            yield_grace_seconds=self.args.yield_grace)
                body['yield'] = plan['yield_']
                try:
                    httpx.post(self.url + '/skyrl/v1/borrowing/services', json=body, timeout=10).raise_for_status()
                except httpx.HTTPError as exc:
                    self.report('yield_update_failed', reason=f'{type(exc).__name__}: {exc}'[:300])
                view = (tuple(plan['offer']), tuple(plan['yield_']), plan['why'])
                if view != last:
                    self.report('yield_plan', offer=plan['offer'], yielding=plan['yield_'], why=plan['why'],
                                short=plan.get('short'), idle_trainers=plan.get('idle'), need=plan.get('need'),
                                held=held, free=plan.get('free'), allowance=plan.get('allowance'),
                                registry_age=round(age))
                    last = view
                self.stopping.wait(15)
        except Exception as exc:
            self.report('yield_supervisor_died', reason=f'{type(exc).__name__}: {exc}'[:300])
            self.stop()

    def push_farms(self):
        if self.args.yield_to_trainers:
            return self.push_farms_yielding()
        last = None
        while not self.stopping.is_set():
            try:
                registry = json.loads(Path(self.args.registry).read_text())
                urls = candidates(registry, self.config, self.config.inference.external_pool_candidate_limit)
                if urls != last:
                    body = dict(model=self.config.model, run_id=self.config.run_id, instance=self.instance, urls=urls,
                                group=self.config.inference.external_pool_discovery_group)
                    httpx.post(self.url + '/skyrl/v1/borrowing/services', json=body, timeout=10).raise_for_status()
                    self.report('local_farms_offered', urls=urls)
                    last = urls
            except (OSError, ValueError, httpx.HTTPError) as exc:
                self.report('local_farms_offer_failed', reason=f'{type(exc).__name__}: {exc}'[:300])
            self.stopping.wait(15)

    def reservation(self, action, timeout=10):
        response = httpx.post(self.url + '/skyrl/v1/borrowing/reservation', timeout=timeout,
                              json=dict(run_id=self.config.run_id, instance=self.instance, action=action))
        response.raise_for_status()
        return response.json()

    def admit(self):
        """Wait without a deadline for the first farm (controller.wait_farm_admission)."""
        started, last_alert = time.monotonic(), 0.0
        while not self.stopping.is_set():
            try:
                status = self.reservation('acquire', self.config.inference.external_pool_prepare_timeout + 5)
                if status.get('reserved'):
                    self.report('farm_admitted', **status)
                    return
                if time.monotonic() - last_alert >= self.config.inference.external_pool_queue_alert_seconds:
                    last_alert = time.monotonic()
                    self.report('farm_admission_waiting', waited_seconds=round(last_alert - started, 1),
                                candidates=status.get('candidates', []), target=status.get('target'))
            except (httpx.HTTPError, ValueError) as exc:
                self.report('farm_admission_pending', reason=type(exc).__name__)
            self.stopping.wait(5)
        raise RuntimeError('farm admission interrupted')

    def open_reservation(self):
        """--driver ingress: start the run reservation (run watchdog + lease reconcile loop) without waiting for a
        farm. With no admission lease nothing is leased until the driver begins a sampling phase."""
        while not self.stopping.is_set():
            try:
                status = self.reservation('acquire', self.config.inference.external_pool_prepare_timeout + 5)
                self.report('reservation_opened', held=status.get('held', []), target=status.get('target'))
                return
            except (httpx.HTTPError, ValueError) as exc:
                self.report('reservation_open_pending', reason=type(exc).__name__)
            self.stopping.wait(5)
        raise RuntimeError('reservation interrupted')

    def heartbeat(self):
        last_report = 0.0
        while not self.stopping.wait(self.config.inference.external_pool_heartbeat_seconds):
            try:
                self.reservation('heartbeat')
                if time.monotonic() - last_report >= 300:
                    last_report = time.monotonic()
                    leases = httpx.get(self.url + '/status', timeout=10).json().get('leases', [])
                    self.report('remote_leases', count=len(leases), leases=leases)
            except httpx.HTTPStatusError as exc:
                self.report('reservation_heartbeat_failed', reason=type(exc).__name__,
                            status=exc.response.status_code)
                if exc.response.status_code == 409:
                    # A restarted ingress replica has a new instance id and no committed adapter or
                    # borrowing phase; nothing here can resume it. Stop runner and client together so
                    # the unit relaunches both (the client re-uploads its adapter on start).
                    self.report('ingress_instance_lost')
                    self.stop()
                    return
            except (httpx.HTTPError, ValueError) as exc:
                self.report('reservation_heartbeat_failed', reason=type(exc).__name__)

    def watch_progress(self, interval=300):
        """Stop a client that holds a ready farm but does no work for stall_seconds.

        A client can hang, or outlive its own crash, while its leases stay
        ready. Once this runner exits the scheduler restarts it from its last
        step. Waiting without a ready farm is not a stall."""
        events = self.run / 'inference-events.jsonl'
        offset = events.stat().st_size if events.exists() else 0
        last_work = time.monotonic()
        while not self.stopping.wait(interval):
            try:
                with open(events, 'rb') as stream:
                    stream.seek(offset)
                    chunk = stream.read()
                offset += len(chunk)
            except OSError:
                chunk = b''
            if any(marker in chunk for marker in WORK_EVENTS):
                last_work = time.monotonic()
            try:
                leases = httpx.get(self.url + '/status', timeout=10).json().get('leases', [])
            except (httpx.HTTPError, ValueError):
                continue
            if not any(lease.get('ready') and not lease.get('lost') for lease in leases):
                last_work = time.monotonic()
                continue
            idle = time.monotonic() - last_work
            child = self.child
            if idle >= self.args.stall_seconds and child is not None and child.poll() is None:
                self.report('client_stalled', child_pid=child.pid, idle_seconds=round(idle),
                            ready_farms=[lease.get('url') for lease in leases if lease.get('ready')])
                self.reap_child()
                last_work = time.monotonic()

    def execute(self, name, command, cwd):
        env = child_environment(self.config, self.root, self.args, self.gcs)
        with open(self.run / f'{name}.log', 'a') as output:
            self.report('child_started', child=name, command=command)
            self.child = subprocess.Popen(command, cwd=cwd, env=env, stdout=output, stderr=subprocess.STDOUT,
                                          start_new_session=True)
            code = self.child.wait()
        self.child = None
        self.report('child_finished', child=name, returncode=code)
        if code:
            raise RuntimeError(f'{name} exited with {code}')

    def bootstrap(self):
        client = self.run / 'client'
        log = client / 'tinker_log' / self.config.run_id
        only_start = [p.name for p in log.glob('puct_sampler_step_*.json')] == ['puct_sampler_step_000000.json']
        if only_start and not (log / 'global_step.json').exists() and not self.args.adapter_tar:
            # A fresh run restarted before its first step finished: the client wrote its start tree but no
            # global_step.json yet. Not a fork; the client resumes step 0 from its journals (2026-11-22: every
            # restarted generation-only run crash-looped here).
            self.report('bootstrap_skipped_unfinished_first_step')
            return
        if any(log.glob('puct_sampler_step_*.json')):
            # A forked run (e.g. a step-k tree for a frozen-adapter arm) starts from its copied tree:
            # global_step.json = k and a non-empty puct_sampler_step_k.json, or the launch is refused
            # (a missing snapshot would crash resume; an empty one would silently re-seed the tree).
            step = int(json.loads((log / 'global_step.json').read_text())['global_step'])
            tree = json.loads((log / f'puct_sampler_step_{step:06d}.json').read_text())
            if not tree.get('states'):
                raise RuntimeError(f'forked tree for step {step} has no states')
            self.report('bootstrap_skipped_forked_tree', step=step, states=len(tree['states']))
            return
        if self.args.adapter_tar:
            raise RuntimeError('--adapter-tar needs a forked tree; the seed bootstrap samples the base model')
        if (client / 'bootstrap/complete.json').exists() or not self.config.bootstrap_max_drafts:
            return
        self.execute('bootstrap', [str(self.args.python), '-m', 'tpu.swarm.ray_train.seed_bootstrap',
                                   '--config-json', json.dumps(self.config.to_dict()),
                                   '--snapshot', str(self.args.snapshot), '--head', '127.0.0.1'],
                     self.args.package)
        summary = json.loads((client / 'bootstrap/complete.json').read_text())
        pool = client / 'tinker_log' / self.config.run_id / 'puct_sampler_step_000000.json'
        if summary.get('retained', 0) < 1 or not pool.exists():
            raise RuntimeError('bootstrap finished without a promoted seed pool')
        self.report('bootstrap_verified', **summary)

    def stop(self, *_):
        self.stopping.set()
        child = self.child
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)

    def reap_child(self, grace=60):
        """Never exit while our child runs: a surviving client keeps driving
        the next instance's ingress on the same fixed port."""
        child = self.child
        if child is None or child.poll() is not None:
            return
        try:
            os.killpg(child.pid, signal.SIGTERM)
            child.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait(timeout=10)
        except ProcessLookupError:
            pass
        self.report('child_reaped', child_pid=child.pid, returncode=child.returncode)

    def reap_strays(self):
        """Stop clients or bootstraps of this run left by an earlier runner."""
        mine = {os.getpid()}
        for proc in Path('/proc').iterdir():
            if not proc.name.isdigit() or int(proc.name) in mine:
                continue
            try:
                if proc.stat().st_uid != os.getuid():
                    continue
                args = (proc / 'cmdline').read_bytes().split(b'\0')
                env = (proc / 'environ').read_bytes().split(b'\0')
            except OSError:
                continue
            if not any(a.endswith((b'run_ttd_ensemble.py', b'seed_bootstrap', b'tpu.simpletes.local_driver'))
                       for a in args):
                continue
            if f'EXPERIMENT_NAME={self.config.run_id}'.encode() not in env:
                continue
            pid = int(proc.name)
            try:
                os.killpg(os.getpgid(pid), signal.SIGKILL)
            except ProcessLookupError:
                continue
            self.report('stray_child_killed', child_pid=pid)

    def upload_adapter(self, deadline_seconds=1800.0, tar=None):
        """--driver ingress: commit the frozen adapter to this ingress as the frozen client does
        (ttt_discover.rl.ensemble._frozen_adapter_client): lora name frozen-<sha16>, transport errors and 5xx
        retry up to 30 min, any 4xx fails. Re-uploading the same adapter later (by the driver) is accepted."""
        import hashlib
        tar = tar or self.args.adapter_tar
        h = hashlib.sha256()
        with open(tar, 'rb') as f:   # no hashlib.file_digest: the controller env may be < 3.11
            for block in iter(lambda: f.read(1 << 20), b''):
                h.update(block)
        digest = h.hexdigest()
        name = f'frozen-{digest[:16]}'
        deadline, delay = time.monotonic() + deadline_seconds, 5.0
        while True:
            try:
                with open(tar, 'rb') as stream:
                    response = httpx.post(self.url + '/skyrl/v1/upload_lora_adapter', params={'lora_name': name},
                                          headers={'X-Adapter-SHA256': digest, 'Content-Type': 'application/x-tar'},
                                          content=stream, timeout=1800.0)
                if response.status_code < 500:
                    if response.status_code >= 400:
                        raise RuntimeError(f'frozen adapter upload rejected {response.status_code}: '
                                           f'{response.text[:300]}')
                    break
                reason = f'{response.status_code} {response.text[:200]}'
            except httpx.TransportError as exc:
                reason = f'{type(exc).__name__}: {exc}'
            if time.monotonic() > deadline or self.stopping.is_set():
                raise RuntimeError(f'frozen adapter upload kept failing: {reason}')
            self.report('adapter_upload_retry', reason=reason[:300], delay=delay)
            self.stopping.wait(delay)
            delay = min(60.0, delay * 2)
        receipt = response.json()
        if receipt.get('sha256') != digest or receipt.get('lora_name') != name:
            raise RuntimeError(f'ingress acknowledged {receipt!r}, expected {name} / {digest}')
        self.report('adapter_committed', lora_name=name, sha256=digest, adapter_tar=str(tar))
        return name, digest

    def ingress_only(self):
        """--driver ingress: publish the ready ingress for an external driver and hold it until SIGTERM."""
        lora_name = digest = None
        adapters = []
        if self.args.adapter_tar:
            lora_name, digest = self.upload_adapter()
        for tar in getattr(self.args, 'adapter_tars', None) or []:
            name, sha = self.upload_adapter(tar=tar)
            adapters.append(dict(lora_name=name, sha256=sha, adapter_tar=str(tar)))
        env = child_environment(self.config, self.root, self.args, self.gcs)
        env_path = self.run / 'ingress-client-env.json'
        tmp = env_path.with_suffix('.tmp')
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, 'w') as f:
            json.dump(env, f)
        os.replace(tmp, env_path)
        ready = dict(url=self.url, instance=self.instance, run_id=self.config.run_id, model=self.config.model,
                     port=self.config.ports.inference, lora_name=lora_name, sha256=digest,
                     adapter_tar=str(self.args.adapter_tar) if self.args.adapter_tar else None,
                     client_env=str(env_path), pid=os.getpid(), time=time.time())
        if adapters:
            ready['adapters'] = adapters
        tmp = self.ready_path.with_suffix('.tmp')
        tmp.write_text(json.dumps(ready, indent=1))
        os.replace(tmp, self.ready_path)
        self.report('ingress_ready', **{k: v for k, v in ready.items() if k not in ('time', 'run_id', 'pid')})
        while not self.stopping.wait(30):
            pass

    @property
    def ready_path(self):
        return self.run / 'ingress-ready.json'

    def main(self):
        signal.signal(signal.SIGTERM, self.stop)
        signal.signal(signal.SIGINT, self.stop)
        code = 1
        try:
            self.reap_strays()
            self.start_ingress()
            threading.Thread(target=self.push_farms, name='farms', daemon=True).start()
            if self.args.driver == 'ingress':
                self.open_reservation()
            else:
                self.admit()
            threading.Thread(target=self.heartbeat, name='heartbeat', daemon=True).start()
            if self.args.driver == 'ingress':
                self.ingress_only()
            elif self.args.driver == 'simpletes':
                if not self.stopping.is_set():
                    threading.Thread(target=self.watch_progress, name='progress', daemon=True).start()
                    self.execute('simpletes', [str(self.args.python), '-m', 'tpu.simpletes.local_driver',
                                               '--config', str(self.args.config),
                                               '--spec', str(self.args.simpletes_spec),
                                               '--snapshot', str(self.args.snapshot)], self.args.package)
            else:
                self.bootstrap()
            if self.args.driver == 'ttd' and not self.stopping.is_set():
                threading.Thread(target=self.watch_progress, name='progress', daemon=True).start()
                self.execute('client', [str(self.args.python), str(self.args.source / 'tpu/run_ttd_ensemble.py')],
                             self.args.source)
            code = 0
            self.report('run_finished')
        except Exception as exc:
            self.report('run_failed', reason=f'{type(exc).__name__}: {exc}'[:500])
        finally:
            self.stopping.set()
            self.reap_child()
            if self.args.driver == 'ingress':
                # A driver must never pick up a stale ready file for an ingress that is going away.
                self.ready_path.unlink(missing_ok=True)
            if self.instance:
                try:
                    self.reservation('close', self.config.inference.external_pool_release_timeout + 5)
                    self.report('reservation_closed')
                except (httpx.HTTPError, ValueError) as exc:
                    self.report('reservation_close_failed', reason=type(exc).__name__)
            try:
                from ray import serve
                serve.shutdown()
                import ray
                ray.shutdown()
            except Exception:
                pass
        return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--registry', type=Path, required=True)
    parser.add_argument('--package', type=Path, required=True, help='Extracted ray-training package root')
    parser.add_argument('--source', type=Path, required=True, help='Base bundle with overlays applied')
    parser.add_argument('--python', type=Path, required=True, help='Client environment interpreter')
    parser.add_argument('--hf-home', type=Path, required=True)
    parser.add_argument('--snapshot', type=Path, required=True, help='Tokenizer snapshot of the served model')
    parser.add_argument('--num-epochs', type=int, help='Total client steps (overrides the profile NUM_EPOCHS)')
    parser.add_argument('--adapter-tar', type=Path,
                        help='Frozen saved adapter (HF-PEFT tar from npz_to_peft.py) instead of the base model')
    parser.add_argument('--adapter-tars', type=Path, nargs='+',
                        help='--driver ingress only: the MODEL-level ingress. All these saved adapters stay '
                             'committed and resident on every leased farm (farm inference.max_loras >= their number)')
    parser.add_argument('--adapter-spare-slots', type=int, default=0,
                        help='with --adapter-tars: LoRA slots beyond the tars (farms must advertise tars + this). 1 = '
                             'a replaced adapter (tpu.momo MOMO-train) loads next to the old one, with no drain')
    parser.add_argument('--yield-to-trainers', action='store_true',
                        help='Low priority: use only spare farms of this model and hand them back to any trainer '
                             'generating below its share (reads trainer state from the discovery registry)')
    parser.add_argument('--trainer-models', type=Path,
                        help='With --yield-to-trainers: JSON {run_id: model} of the live trainers')
    parser.add_argument('--yield-grace', type=float, default=20.0,
                        help='Seconds a farm to hand back may finish in-flight groups before they are cancelled')
    parser.add_argument('--registry-max-age', type=float, default=300.0,
                        help='With --yield-to-trainers: a registry older than this counts as blind (hand back all)')
    parser.add_argument('--farm-target', type=int,
                        help='Farms leased at once (overrides external_pool_target_leases for the local ingress only)')
    parser.add_argument('--farm-group-cap', type=int,
                        help='Groups in flight per leased farm (overrides external_pool_max_concurrent_requests '
                             'for the local ingress only)')
    parser.add_argument('--stall-seconds', type=float, default=3 * 3600,
                        help='Stop the client after this long holding a ready farm with no generation or grading')
    parser.add_argument('--driver', choices=('ttd', 'simpletes', 'ingress'), default='ttd',
                        help='ttd: bootstrap + frozen RQ4 client; simpletes: the SimpleTES baseline; ingress: only '
                             'the ingress + leases for one (model, adapter), for an external driver (tpu.momo)')
    parser.add_argument('--simpletes-spec', type=Path, help='SimpleTES spec JSON (--driver simpletes)')
    parser.add_argument('--simpletes-root', type=Path, help='Tree providing tpu/simpletes and third_party/simpletes')
    args = parser.parse_args()
    if args.adapter_tars and (args.driver != 'ingress' or args.adapter_tar):
        parser.error('--adapter-tars needs --driver ingress and excludes --adapter-tar')
    if args.adapter_spare_slots and (not args.adapter_tars or args.adapter_spare_slots < 0):
        parser.error('--adapter-spare-slots needs --adapter-tars and a positive number')
    if args.adapter_tars and len({p.resolve() for p in args.adapter_tars}) != len(args.adapter_tars):
        parser.error('--adapter-tars lists a tar twice')
    if args.driver == 'simpletes' and not (args.simpletes_spec and args.simpletes_root):
        parser.error('--driver simpletes needs --simpletes-spec and --simpletes-root')
    sys.exit(Run(args).main())


if __name__ == '__main__':
    main()
