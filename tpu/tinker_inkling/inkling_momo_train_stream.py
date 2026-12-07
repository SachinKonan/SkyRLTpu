"""MOMO-train Inkling shim, STREAMING (user design 2026-11-27): one trainable Inkling adapter on Tinker, gradients streamed
per graded group like the TPU models; an update is just optim + save + publish.

  python3 inkling_momo_train.py serve circuit 18793 --env-txt RUN/env.txt --state STATE --base-sampler SAMPLER \
      --key HARISH --tag <one tag per MOMO run> --adapter-name NAME [--publish]

A STORE (momo_train/<tag>) belongs to ONE MOMO run (meta.json pins its starting point; another start is refused).

Version v = the newest sampler (base before update 1). One Tinker training client holds v's state WITH optimizer.
/sample {job_id, parent_states, sampler_path, api_key, n, ...}
    Children per parent as inkling_sample.py. As soon as a parent's group is graded (discover do_group_rollout; infra-
    failed children dropped), the group is STREAMED if sampler_path == v, streaming is open and the group is not
    constant-reward: persisted to stream/v<N>/<job>__p<i>.pkl, THEN forward_backward is enqueued on the training client
    (accumulates). Persist + enqueue run under one lock in a task that a cancelled /sample cannot interrupt halfway.
    Stale-version groups, groups graded after a cut and constant groups are never streamed (counted).
POST /train {adapter, job_ids, base_sampler_path, expected_update, ...}
    1. Already-applied job set -> its recorded result.
    2. Guards: expected_update / base_sampler_path / job records (unknown -> 404, sampled by another version -> 409).
    3. CUT (streaming closed), wait for every enqueued forward_backward. If anything failed (or the shim restarted
       mid-version) the client is reloaded from v's state and EVERY persisted group of v is re-streamed, so the gradient
       is always exactly the persisted set.
    4. No streamed group -> {skipped: true}, no new version.
    5. optim_step (constant LR from the recipe) -> save state + sampler (unique names) -> ledger row (fsync) ->
       publish (non-fatal) -> v+1 (empty accumulator on the stepped client). A failed step or save discards the client;
       the retry rebuilds, so the same groups are never applied twice.
    Streaming reopens when /train returns (success, skip or error). The job_ids are MOMO's bookkeeping; groups streamed
    from jobs MOMO cancels later are in the gradient on purpose. Reply: {update, sampler_path, state_path,
    base_sampler_path, n_streamed_groups, n_datums, n_stale_groups, n_late_groups, n_constant_groups, seconds,
    published, skipped}.
GET /status -> {update, newest_sampler, streaming, dirty, counts, persisted_groups, ...}
"""
from __future__ import annotations

import argparse, asyncio, contextlib, fcntl, hashlib, json, os, pickle, re, sys, threading, time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import inkling_sample as S   # recipe loading, key resolution + published-adapter rotation, env class, capture

STORE_ROOT = Path(os.environ.get('INKLING_MOMO_TRAIN_STORE', '/scratch/gpfs/ZHUANGL/sk7524/tinker-inkling/momo_train'))


class HTTPError(Exception):
    code = 500


class Conflict(HTTPError):
    """Rollouts from a version that is not the newest, or an unexpected update number (lost reply + resume)."""
    code = 409


class NotFound(HTTPError):
    code = 404


class BadRequest(HTTPError):
    code = 400


def _write_json(path, obj, indent=None):
    """Atomic + durable JSON write (12-06): flush + fsync BEFORE os.replace. The old json.dump(obj, open(tmp, 'w')) left the
    data in an unflushed buffer, so on ENOSPC the rename installed a 0-byte file (18 job records, /train JSONDecodeError);
    now a failed write raises and the old file stays."""
    path = str(path)
    tmp = f'{path}.tmp{os.getpid()}'
    try:
        with open(tmp, 'w') as fh:
            json.dump(obj, fh, indent=indent)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        with contextlib.suppress(OSError):
            os.remove(tmp)


def _now():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def _log(msg):
    print(f'{_now()} {msg}', file=sys.stderr, flush=True)


# ---------- training-key failover (2026-12-01, user: "rotate through everyone's keys") ----------
# Owners' own sessions can fill a key's training slots ("concurrent training clients rate limit hit"): Tinker then just
# PAUSES our call. A watchdog bounds every training call; on a stall the trainer claims the next free pool key and
# rebuilds there from the current version's published state (the existing _rebuild path: fresh client + re-stream of every
# persisted group of the version), then retries. Claims (CLAIM_DIR/<key> = pid) keep <= 1 of our trainers per key.
TRAIN_STALL_S = float(os.environ.get('INKLING_TRAIN_STALL_S', 600))
# 12-02: time Tinker REPORTS our training queue as paused (rate limit / capacity) is waiting, not a stall: failing over
# leaves an abandoned session that keeps counting against the per-key training-client limit, so it prolonged the very
# 'concurrent training clients rate limit' pause it fled (AHC b2 cycled 3 keys 11x, 20:45Z-02:47Z). Bounded by this cap.
PAUSE_MAX_S = float(os.environ.get('INKLING_TRAIN_PAUSE_MAX_S', 4 * 3600))
CLAIM_DIR = os.environ.get('INKLING_TRAIN_CLAIM_DIR', '/dev/shm/inkling-trainer-claims')
OPS_DIR = os.path.dirname(os.path.abspath(S.__file__))
DEBUG_STALL_KEY = os.environ.get('INKLING_DEBUG_STALL_KEY')   # TEST ONLY: training calls on this key hang


class TrainStall(Exception):
    pass


async def _aw(x):
    return await x


# 12-02: a /sample whose Tinker sample requests get no answer at all ("No workers available" keys: the SDK keeps polling
# ~1h45 before raising) fails after this long with requests in flight and none returned, so the runner refunds and
# redispatches instead of idling the block. Time with nothing in flight (grading) never counts. NOTE: the group path sends
# ONE sample_async(num_samples=n) per parent for phase 1 (up to the 22k think budget), so the first return can take a
# while on a slow-but-alive key: keep this well above the 'sample timing' max_s that every /sample now logs.
SAMPLE_STALL_S = float(os.environ.get('INKLING_SAMPLE_STALL_S', 3600))
# 12-07: /train waits up to this long for the in-flight stream tasks of its LISTED job ids before the cut. MOMO commits a
# group when /sample returns and sends /train at once, while the group is persisted by a background stream task; without
# the wait the last listed group usually missed the cut (circuit v8: 15 of 16 groups in 5 of 6 updates).
STREAM_WAIT_S = float(os.environ.get('INKLING_STREAM_WAIT_S', 60))
# Client creation (LoadWeights) reports its pauses to a separate SDK logger the pause exemption cannot see: own bound.
CREATE_STALL_S = float(os.environ.get('INKLING_TRAIN_CREATE_STALL_S', 3600))
# 12-02 (user-approved, training only, $1.3k cap): train on the PAID base, e.g. 'thinkingmachines/Inkling-2-Mini'. Same weights
# as the free '...:peft:65536:free' base (verified: identical logprobs); the paid base is not held to the free tier's
# one-training-client-per-key limit. The client is a fresh LoRA (same rank) that loads the current state WITH optimizer;
# samplers it saves are published as before, so the free keys keep sampling. Unset = resume the state's own (free) run.
TRAIN_BASE_MODEL = os.environ.get('INKLING_TRAIN_BASE_MODEL')
# 12-05 (user-approved): FREE-BASE MIRROR of every paid update. After a successful /train the new paid state is loaded into a
# NEW short-lived free-base LoRA client on a free key (load_state must be a client's first call), saved as a sampler,
# published, checked against the paid sampler (logprobs on PARITY_N fixed tokens must be bit-identical) and the session is
# closed in finally. The MIRROR path becomes the version's sampler_path (what /train returns and MOMO samples): sampling a
# free-base sampler bills $0 on any key, so the paid keys can carry it. One retry on another free key; then the paid
# sampler serves that version (logged, restricted to PAID_KEYS). Mirrors run serially per free key (host-wide flock),
# spread over MIRROR_KEYS by adapter; the newest MIRROR_KEEP mirrors per adapter are kept, older ones deleted.
# Tested on tinker SDK 0.39.0 (load_state is marked deprecated there: pin the SDK).
MIRROR = os.environ.get('INKLING_MIRROR') == '1'
MIRROR_BASE = os.environ.get('INKLING_MIRROR_BASE', 'thinkingmachines/Inkling-2-Mini:peft:65536:free')
MIRROR_KEYS = [k for k in os.environ.get('INKLING_MIRROR_KEYS', 'HARISH,KARTHU,JON,3').split(',') if k]
MIRROR_TIMEOUT_S = float(os.environ.get('INKLING_MIRROR_TIMEOUT_S', 300))       # per attempt (create + load + save + publish)
MIRROR_LOCK_WAIT_S = float(os.environ.get('INKLING_MIRROR_LOCK_WAIT_S', 600))  # waiting for a free mirror key
MIRROR_LOCK_DIR = os.environ.get('INKLING_MIRROR_LOCK_DIR', '/dev/shm/inkling-mirror-locks')
MIRROR_KEEP = int(os.environ.get('INKLING_MIRROR_KEEP', 2))                     # current + previous
PARITY_N = int(os.environ.get('INKLING_MIRROR_PARITY_TOKENS', 256))
PAID_KEYS = {k for k in os.environ.get('INKLING_PAID_KEYS', '1,2').split(',') if k}


class SampleStall(Exception):
    pass


class _SampleWatch:
    """Progress of one /sample call: Tinker sample requests in flight, when one last returned, keys used."""

    def __init__(self):
        self.inflight, self.last, self.keys = 0, time.time(), set()
        self.calls, self.max_s = 0, 0.0


class _WatchedClient:
    """SamplingClient proxy that reports every sample_async to a _SampleWatch (the completers only use sample_async)."""

    def __init__(self, client, watch):
        self._client, self._watch = client, watch

    def __getattr__(self, name):
        return getattr(self._client, name)

    async def sample_async(self, *a, **k):
        w = self._watch
        if w.inflight == 0:
            w.last = time.time()            # clock starts when sampling (re)starts: grading time is not a stall
        w.inflight += 1
        t0 = time.time()
        try:
            return await self._client.sample_async(*a, **k)
        finally:
            w.inflight -= 1
            w.last = time.time()
            w.calls += 1
            w.max_s = max(w.max_s, w.last - t0)


def _pid_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


COOLDOWN_S = float(os.environ.get('INKLING_TRAIN_KEY_COOLDOWN_S', 1800))
MAX_FAILOVERS = int(os.environ.get('INKLING_TRAIN_MAX_FAILOVERS', 3))   # per /train call (streaming ones count too)
STALL_RETRY_WAIT_S = float(os.environ.get('INKLING_TRAIN_STALL_RETRY_WAIT_S', 900))   # budget exhausted: wait, fresh budget, retry (never 500)


@contextlib.contextmanager
def _claim_lock():
    """Host-wide lock (flock on CLAIM_DIR/.lock) around every read-modify-write of the claim files."""
    os.makedirs(CLAIM_DIR, exist_ok=True)
    fd = os.open(os.path.join(CLAIM_DIR, '.lock'), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def _read_claim(f):
    """{} (no claim) | {'pid': N} (live claim) | {'pid': N, 'tombstone': ts} (key left after a stall: blocked for every
    shim until ts + COOLDOWN_S, since the abandoned session may still hold a training slot there)."""
    try:
        txt = open(f).read().strip()
    except OSError:
        return {}
    try:
        d = json.loads(txt)
        return d if isinstance(d, dict) else {'pid': int(d)}
    except ValueError:
        return {}


def _write_claim(f, d):
    tmp = f'{f}.tmp{os.getpid()}'
    with open(tmp, 'w') as fh:
        json.dump(d, fh)
    os.replace(tmp, f)


def _claim_key(key):
    """Claim KEY for this process under the host-wide lock. True if claimed (or already ours). Taken: a live other
    process's claim, or a tombstone younger than COOLDOWN_S (ours included). Dead pids' claims and old tombstones are
    replaced. No shared dir -> cannot coordinate -> True."""
    try:
        with _claim_lock():
            f = os.path.join(CLAIM_DIR, key)
            cur = _read_claim(f)
            if cur.get('tombstone') is not None:
                if time.time() - float(cur['tombstone']) < COOLDOWN_S:
                    return False
            elif cur.get('pid') == os.getpid():
                return True
            elif cur.get('pid') and _pid_alive(int(cur['pid'])):
                return False
            _write_claim(f, {'pid': os.getpid()})
            return True
    except OSError:
        return True


def _release_key(key, tombstone=False):
    """Give up OUR claim on KEY: removed, or (after a stall) turned into a tombstone that blocks KEY for all shims for
    COOLDOWN_S."""
    try:
        with _claim_lock():
            f = os.path.join(CLAIM_DIR, key)
            if _read_claim(f).get('pid') != os.getpid():
                return
            if tombstone:
                _write_claim(f, {'pid': os.getpid(), 'tombstone': time.time()})
            else:
                os.remove(f)
    except OSError:
        pass


def _next_free_key(exclude):
    """Claim the best pool key not in EXCLUDE (and not taken/tombstoned); None if none."""
    for k in _train_pool():
        if k not in exclude and _claim_key(k):
            return k
    return None


def _train_pool():
    """Keys a trainer may fail over to, best first: INKLING_TRAIN_POOL, else every ~/.tinker_keys name minus
    ops/key_pool.json run_keys/exclude; ordered by the latest ops/key_health.json probe (healthy fastest first)."""
    env = os.environ.get('INKLING_TRAIN_POOL')
    if env:
        keys = [k.strip() for k in env.split(',') if k.strip()]
    else:
        import glob as _glob
        keys = sorted(os.path.basename(p) for p in _glob.glob(os.path.expanduser('~/.tinker_keys/*'))
                      if re.fullmatch(r'[A-Za-z0-9_]+', os.path.basename(p)))
        try:
            pool = json.load(open(os.path.join(OPS_DIR, 'key_pool.json')))
            drop = set(pool.get('run_keys', {})) | set(pool.get('exclude', []))
            keys = [k for k in keys if k not in drop]
        except (OSError, ValueError):
            pass
    try:
        probe = json.load(open(os.path.join(OPS_DIR, 'key_health.json'))).get('probe_s', {})
    except (OSError, ValueError):
        probe = {}
    return sorted(keys, key=lambda k: (0, probe[k]) if isinstance(probe.get(k), (int, float)) else (1, 0))


class Trainer:
    def __init__(self, problem, env_txt, base_state, base_sampler, owner_key, publish, tag, adapter, overrides=None):
        self.problem, self.owner_key, self.publish, self.tag = problem, owner_key, publish, tag
        overrides = dict(overrides or {})
        self.env = S.load_recipe(problem, env_txt, overrides)   # the run's recipe + launch overrides (e.g. grading)
        self.base_state, self.base_sampler = base_state, base_sampler
        self.store = STORE_ROOT / tag
        (self.store / 'jobs').mkdir(parents=True, exist_ok=True)
        meta = dict(base_state=base_state, base_sampler=base_sampler, adapter=adapter, key=owner_key, env_txt=env_txt)
        if overrides:
            meta['overrides'] = overrides                        # part of the store's identity: a restart must match
        mf = self.meta_file = self.store / 'meta.json'
        old = None
        if mf.exists():
            old = json.load(open(mf))
            # The training KEY is not part of the store's identity (2026-12-01 failover): the store's meta.key is the key
            # the trainer last used (a failover or a manual rekey writes it), and it wins over --key on a restart.
            diff = {k: (old.get(k), v) for k, v in meta.items() if k != 'key' and old.get(k) != v}
            if diff:
                raise SystemExit(f'store {self.store} was started with a different setup {diff}; use a new --tag')
            if old.get('key') and old['key'] != owner_key:
                _log(f'meta.json key {old["key"]} wins over --key {owner_key} (key_history: '
                     f'{[h.get("to") for h in old.get("key_history", [])]})')
                self.owner_key = old['key']
        # Claim the training key BEFORE writing anything: a taken / tombstoned key -> the next free pool key (logged and
        # recorded in meta), so a Restart=always unit never loops on SystemExit.
        if not _claim_key(self.owner_key) and os.environ.get('INKLING_ALLOW_SHARED_TRAIN_KEY') != '1':
            taken = self.owner_key
            new = _next_free_key({taken})
            if new is None:
                raise SystemExit(f'training key {taken} is taken ({CLAIM_DIR}/{taken}) and no free pool key '
                                 f'({_train_pool()}); never two of our trainers on one key')
            _log(f'STARTUP FAILOVER training key {taken} -> {new}: {taken} is claimed by another live trainer or '
                 f'tombstoned after a stall')
            self.owner_key = new
            if old is not None:
                old.setdefault('key_history', []).append({'from': taken, 'to': new, 'at': _now(),
                                                          'why': 'startup: key taken or tombstoned'})
                old['key'] = new
                _write_claim(str(mf), old)
        if old is None:
            _write_json(mf, dict(meta, key=self.owner_key, created=_now()), indent=1)
        self.ledger = self.store / 'updates.jsonl'
        self.tc = None                     # tinker TrainingClient (lazy; resumed from self.state_path)
        self.service_client = None
        self.failovers = 0                 # failovers since the start of the current /train call (cap MAX_FAILOVERS)
        self.fb_progress = time.time()     # last time the forward_backward queue made progress (stall clock)
        self.lock = asyncio.Lock()
        last = self._last_row()
        self.update = last['update'] if last else 0
        self.sampler_path = last['sampler_path'] if last else None
        self.state_path = last['state_path'] if last else base_state
        # streaming state of the current version
        self.stream_open = True
        self.fb_lock = asyncio.Lock()        # serialises the open-check + persist + enqueue of each streamed group
        self.fb_tasks = []                   # consumers of enqueued forward_backwards (they never raise)
        self.stream_tasks = set()            # per-group stream tasks spawned by /sample
        self.stream_jobs = {}                # stream task -> its job id (/train waits for its listed ones)
        self.late_pending = False            # late groups persisted during a cut (count only if the version continues)
        self.counts = self._fresh_counts()
        persisted = list(self._vdir().glob('*.pkl'))
        self.counts['streamed'] = len(persisted)
        # A restart mid-version: the new process's client holds none of the persisted groups -> rebuild at /train.
        self.dirty = bool(persisted)
        # 12-05 mirror bookkeeping: which sampler paths are free-base (any key) vs paid-base (PAID_KEYS only)
        self._free_paths, self._paid_paths, self._base_cache, self.last_mirror = set(), set(), {}, None
        self._owner_only = {}               # unpublished paid sampler -> the only key that can read it
        # 12-05: the step-12 base sampler belongs to another org, so its base model cannot be looked up (404) and it was
        # treated as paid (keys 1/2 only). The launcher knows it is a FREE-run sampler: let it overflow to free keys.
        if os.environ.get('INKLING_BASE_SAMPLER_FREE') == '1':
            self._free_paths.add(self.base_sampler)
        for r in self._rows():
            if 'jobs_key' in r and not r.get('skipped') and r.get('paid_sampler_path'):
                self._paid_paths.add(r['paid_sampler_path'])
                if (r.get('mirror') or {}).get('ok'):
                    self._free_paths.add(r['sampler_path'])
                self.last_mirror = r.get('mirror')
            if ('jobs_key' in r and not r.get('skipped') and TRAIN_BASE_MODEL and r.get('sampler_key')
                    and r['sampler_path'] not in self._free_paths and not self._published_ok(r['sampler_path'])):
                self._owner_only[r['sampler_path']] = r['sampler_key']

    # ---------- persistence ----------
    def _rows(self):
        out = []
        if self.ledger.exists():
            for l in open(self.ledger):
                try:
                    out.append(json.loads(l))
                except ValueError:          # torn last line after a crash
                    continue
        return out

    def _last_row(self):
        rows = [r for r in self._rows() if 'jobs_key' in r and not r.get('skipped')]
        return rows[-1] if rows else None

    def _published_ok(self, path):
        return any(r.get('event') == 'published' and r.get('sampler_path') == path and r.get('ok') for r in self._rows())

    def _append(self, row):
        if self.ledger.exists() and self.ledger.stat().st_size:
            with open(self.ledger, 'rb') as fh:
                fh.seek(-1, os.SEEK_END)
                torn = fh.read(1) != b'\n'
        else:
            torn = False
        with open(self.ledger, 'a') as fh:
            if torn:                        # crash mid-append left a fragment: never glue the next row onto it
                fh.write('\n')
            fh.write(json.dumps(row) + '\n')
            fh.flush(); os.fsync(fh.fileno())

    def newest(self):
        return self.sampler_path or self.base_sampler

    @staticmethod
    def _fresh_counts():
        return dict(streamed=0, datums=0, stale=0, late=0, constant=0, refused=0)

    @staticmethod
    def _safe(job_id):
        # readable + a hash of the exact id, so 'a:1' and 'a_1' never share a file
        return re.sub(r'[^A-Za-z0-9._-]', '_', job_id) + '-' + hashlib.sha1(job_id.encode()).hexdigest()[:8]

    def _job_file(self, job_id):
        return self.store / 'jobs' / (self._safe(job_id) + '.json')

    def _save_job(self, job_id, sampler_path, n_parents):
        f = self._job_file(job_id)
        _write_json(f, dict(sampler_path=sampler_path, n_parents=n_parents, at=_now()))

    def _load_job(self, job_id):
        return json.load(open(self._job_file(job_id)))

    def _vdir(self):
        d = self.store / 'stream' / f'v{self.update:04d}'
        d.mkdir(parents=True, exist_ok=True)
        return d

    @staticmethod
    def _pickle(path, obj):
        tmp = path.with_suffix(f'.tmp{os.getpid()}')
        try:
            with open(tmp, 'wb') as fh:
                pickle.dump(obj, fh)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, path)
        finally:
            with contextlib.suppress(OSError):
                os.remove(tmp)

    @staticmethod
    def _unpickle(path):
        with open(path, 'rb') as fh:
            return pickle.load(fh)

    # ---------- sampling ----------
    async def sample(self, parent_states, sampler_path, api_key, n, job_id=None):
        from ttt_discover.tinker_utils.misc_utils import get_tokenizer
        from ttt_discover.tinker_utils.renderers import get_renderer
        from ttt_discover.tinker_utils.completers import InklingTwoPhaseTokenCompleter
        from ttt_discover.tinker_utils.state import State
        from ttt_discover.rl.rollouts import do_group_rollout
        from ttt_discover.rl.types import EnvGroupBuilder
        from types import SimpleNamespace
        E = os.environ
        model = E['TTD_ENSEMBLE_MODELS'].split('|' if '|' in E['TTD_ENSEMBLE_MODELS'] else ':')[0]
        tok = get_tokenizer(model)
        renderer = get_renderer('tml_v0', tok)
        Env = S._env_class()
        cfg = SimpleNamespace(convo_prefix=[], timeout=float(E.get('TTD_GRADE_WAIT_TIMEOUT', 172800)),
                              num_cpus_per_task=int(E.get('NUM_CPUS_PER_TASK', 2)),
                              eval_backend=E.get('TTD_EVAL_BACKEND', 'farm'), eval_timeout=int(E.get('EVAL_TIMEOUT', 1100)),
                              log_path=E['SCIENCE_WORKER_ROOT'], problem_type=E.get('TTD_PROBLEM_TYPE', ''),
                              member_tag='inkling')

        class Builder(EnvGroupBuilder):
            def __init__(self, parent):
                self.parent, self.caps = parent, []

            async def make_envs(self):
                envs = []
                for _ in range(n):
                    cap = S._Capture()
                    cap.dropped = False
                    env = Env(renderer, State.from_dict(self.parent), cap, cfg)
                    orig_step = env.step

                    async def step(*a, _orig=orig_step, _cap=cap, **k):
                        try:
                            res = await _orig(*a, **k)
                            _cap.metrics = getattr(res, 'metrics', None) or {}   # grading record (5th element)
                            return res
                        except Exception as e:  # noqa: BLE001
                            if getattr(e, 'drop_candidate', False):
                                _cap.dropped = True     # do_group_rollout drops it from the group
                            raise
                    env.step = step
                    self.caps.append(cap)
                    envs.append(env)
                return envs

            def logging_tags(self):
                return ['inkling-momo']

        watch = _SampleWatch()

        allowed = await self._allowed_keys(sampler_path)

        async def one_parent(idx, parent):
            k = S._pick_key(sampler_path, api_key, allowed)
            S._inflight_add(k, n)
            watch.keys.add(k)
            bx = [None]

            async def _attempt():                   # a fresh Builder per attempt (12-06: session-limit hold + retry)
                client = _WatchedClient(await S._sampling_client(sampler_path, k), watch)
                policy = InklingTwoPhaseTokenCompleter(
                    sampling_client=client, tokenizer=tok,
                    phase1_max_tokens=int(E.get('TTD_M0_PHASE1_MAX_TOKENS', 65536)), temperature=1.0,
                    context_window=int(E.get('TTD_M0_CONTEXT_WINDOW', E.get('CONTEXT_WINDOW', 65536))),
                    min_think_tokens=int(E.get('TTD_MIN_THINK_TOKENS', 0)))
                bx[0] = Builder(parent)
                return await do_group_rollout(bx[0], policy, 0)
            try:
                group = await S._hold_retry(_attempt, f'sample on key {k}')
                b = bx[0]
            finally:
                S._inflight_add(k, -n)
            if job_id and group is not None:
                self._spawn_stream(group, job_id, idx, sampler_path)   # graded: stream it now
            children = []
            for cap in b.caps:                     # one per child, in sampling order; always n
                st = cap.state
                # 5th element (momo-v7): where the child was graded (farm / host class / CPU model), {} if unknown;
                # MOMO reads elements 0-3 by index, so older clients are unaffected (same as inkling_sample faacf0e9).
                m = getattr(cap, 'metrics', None) or {}
                g = {kk: str(m['science/' + kk]) for kk in ('grading_farm', 'grading_host_class', 'grading_cpu_model')
                     if m.get('science/' + kk) not in (None, '')}
                if cap.dropped:
                    children.append((None, None, None, '[dropped: grading infrastructure]', g))
                elif st is not None:
                    children.append((st.code, st.value, st.construction, st.observation, g))
                else:                              # invalid / unparsable program (graded, no state)
                    children.append((None, None, None, None, g))
            return group, children

        task = asyncio.ensure_future(asyncio.gather(*(one_parent(i, p) for i, p in enumerate(parent_states))))
        try:
            while True:
                done, _ = await asyncio.wait({task}, timeout=30)
                if done:
                    res = task.result()
                    _log(f'sample timing {job_id}: {watch.calls} Tinker requests on {sorted(watch.keys)}, '
                         f'max_s {watch.max_s:.0f}')
                    break
                if watch.inflight and time.time() - watch.last > SAMPLE_STALL_S:
                    raise SampleStall(f'/sample {job_id}: {watch.inflight} Tinker sample requests in flight on keys '
                                      f'{sorted(watch.keys)}, none returned for > {SAMPLE_STALL_S:.0f}s')
        finally:
            if not task.done():
                task.cancel()
                task.add_done_callback(lambda t: t.cancelled() or t.exception())   # retrieved: no asyncio warning
        if job_id:
            self._save_job(job_id, sampler_path, len(parent_states))
        return [c for _, c in res]

    # ---------- training ----------
    def _tc_paused(self):
        """True while Tinker reports this training client's queue as paused (PAUSED_RATE_LIMIT / PAUSED_CAPACITY; the
        SDK's QueueStateLogger keeps the last reported state, ACTIVE again once a request completes)."""
        st = getattr(getattr(self.tc, '_queue_state_logger', None), '_last_state', None)
        return str(getattr(st, 'value', '')).startswith('paused')

    async def _guard(self, aw, what, stall_s=None):
        """Bound one Tinker training call -> TrainStall after stall_s (default TRAIN_STALL_S) of NOT-paused time without
        completing, or PAUSE_MAX_S of Tinker-reported pause (that is waiting: see PAUSE_MAX_S)."""
        stall_s = TRAIN_STALL_S if stall_s is None else stall_s
        task = asyncio.ensure_future(aw)
        active = paused = 0.0
        try:
            while True:
                t = time.time()
                done, _ = await asyncio.wait({task}, timeout=min(30.0, stall_s))
                if done:
                    return task.result()
                if self._tc_paused():
                    paused += time.time() - t
                else:
                    active += time.time() - t
                if active > stall_s or paused > PAUSE_MAX_S:
                    raise TrainStall(f'{what} stalled on key {self.owner_key}: {active:.0f}s active (cap '
                                     f'{stall_s:.0f}s) + {paused:.0f}s Tinker-paused (cap {PAUSE_MAX_S:.0f}s)')
        finally:
            if not task.done():
                task.cancel()

    async def _debug_stall(self):
        if DEBUG_STALL_KEY and self.owner_key == DEBUG_STALL_KEY:      # TEST ONLY
            await asyncio.sleep(10 ** 6)

    async def _failover(self, why):
        """Move training to the next free pool key. The old client is abandoned (never used again); the caller rebuilds
        from the current version's state on the new key, so nothing is applied twice and no persisted group is lost."""
        old = self.owner_key
        if self.failovers >= MAX_FAILOVERS:                     # bounded: a Tinker-wide hang must not walk every org
            self._drop_tc()
            self.dirty = True
            raise TrainStall(f'{why}; failover budget ({MAX_FAILOVERS} per /train) exhausted, MOMO retries later')
        if self.state_path and self.publish:                    # make sure the new org can load v's state (best effort)
            try:
                await asyncio.wait_for(self._publish(self.state_path, rotation=False), 120)
            except Exception:  # noqa: BLE001
                pass
        new = _next_free_key({old})
        if new is None:
            self._drop_tc()
            self.dirty = True
            raise TrainStall(f'{why}; no free training key to fail over to (pool {_train_pool()})')
        self.failovers += 1
        # The abandoned session may still hold a slot on OLD: tombstone it so no shim (this one included) trains there
        # for COOLDOWN_S.
        _release_key(old, tombstone=True)
        self._drop_tc()
        self.owner_key, self.dirty = new, True
        m = json.load(open(self.meta_file))
        m.setdefault('key_history', []).append({'from': old, 'to': new, 'at': _now(), 'why': f'failover: {why}'})
        m['key'] = new
        _write_json(self.meta_file, m, indent=1)
        _log(f'FAILOVER training key {old} -> {new} (update {self.update}, state {self.state_path}): {why}')

    def _drop_tc(self):
        """Discard the training client AND finish its Tinker session (12-02). An abandoned client's session keeps
        heartbeating for the life of this process, so it kept holding one of the key's ~2 'concurrent training clients'
        slots: every same-key rebuild / failover added one, and the key stayed rate-limited until the shim restarted
        (AHC b2 12-01/02). Closing is best effort and asynchronous; the next _client() opens a fresh session."""
        sc, key, self.tc, self.service_client = self.service_client, self.owner_key, None, None
        if sc is not None:
            async def _close():
                try:
                    await asyncio.wait_for(asyncio.ensure_future(_aw(sc.close('interrupted', detail=f'MOMO shim {self.tag}: '
                                                                                  'client discarded (stall/rebuild)'))), 60)
                except Exception as e:  # noqa: BLE001
                    _log(f'closing a discarded training session on key {key} failed: {type(e).__name__}: '
                         f'{str(e)[:200]}')
            try:
                asyncio.get_running_loop().create_task(_close())
            except RuntimeError:                 # no loop (not expected): the SDK finalizer still stops the heartbeat
                pass

    async def _create_tc(self):
        await self._debug_stall()
        if not TRAIN_BASE_MODEL:
            return await self.service_client.create_training_client_from_state_with_optimizer_async(self.state_path)
        rank = int(self.env.get('LORA_RANK') or os.environ.get('INKLING_TRAIN_LORA_RANK') or 32)
        tc = await self.service_client.create_lora_training_client_async(base_model=TRAIN_BASE_MODEL, rank=rank)
        await (await tc.load_state_with_optimizer_async(self.state_path)).result_async()
        self._note_base(rank)
        return tc

    def _note_base(self, rank):
        """Record the first client on a new training base in meta.json base_history (write-up: free -> paid per block)."""
        m = json.load(open(self.meta_file))
        hist = m.setdefault('base_history', [])
        if hist and hist[-1].get('base') == TRAIN_BASE_MODEL:
            return
        hist.append({'base': TRAIN_BASE_MODEL, 'rank': rank, 'from_update': self.update, 'state': self.state_path,
                     'key': self.owner_key, 'at': _now()})
        _write_json(self.meta_file, m, indent=1)
        _log(f'TRAINING BASE -> {TRAIN_BASE_MODEL} (rank {rank}) from update {self.update} on key {self.owner_key}')

    async def _client(self):
        while self.tc is None:
            import tinker
            self.service_client = self.service_client or tinker.ServiceClient(api_key=S._resolve_key(self.owner_key))
            t0 = time.time()
            try:
                self.tc = await self._guard(self._create_tc(), f'training client creation from {self.state_path}',
                                            max(TRAIN_STALL_S, CREATE_STALL_S))
            except TrainStall as e:
                await self._failover(str(e))                     # raises TrainStall when no key is left
                continue
            _log(f'training client resumed from {self.state_path} on key {self.owner_key} in {time.time() - t0:.0f}s '
                 f'(update {self.update})')
        return self.tc

    async def _fb(self, tc, data_D):
        from ttt_discover.rl.train import enqueue_forward_backward, consume_forward_backward
        await self._debug_stall()
        return await consume_forward_backward(await enqueue_forward_backward(tc, data_D, self._loss_fn()))

    async def _optim(self, tc, lr):
        from ttt_discover.rl.train import enqueue_optim_step, consume_optim_step
        await self._debug_stall()
        return await consume_optim_step(await enqueue_optim_step(tc, lr))

    async def _save(self, tc, name, sampler):
        await self._debug_stall()
        f = tc.save_weights_for_sampler_async if sampler else tc.save_state_async
        return await (await f(name)).result_async()

    def _loss_fn(self):
        return os.environ.get('TTD_LOSS_FN', 'importance_sampling')

    async def _prep(self, groups):
        """prepare_minibatch (advantages are within-group, so per-group == batched). Pure CPU when KL is 0: run it in a
        worker thread with its own loop so /sample keeps going; with KL > 0 it calls Tinker, so it stays on this loop."""
        from ttt_discover.rl.train import prepare_minibatch
        from ttt_discover.tinker_utils.misc_utils import get_tokenizer
        E = os.environ
        model = E['TTD_ENSEMBLE_MODELS'].split('|' if '|' in E['TTD_ENSEMBLE_MODELS'] else ':')[0]

        class _B:
            def logging_tags(self):
                return ['inkling-momo']
        kl = float(self.env.get('KL_PENALTY_COEF', 0) or 0)
        prep = lambda: prepare_minibatch(  # noqa: E731
            [_B() for _ in groups], groups, get_tokenizer(model), self.service_client, model_name=model,
            kl_penalty_coef=kl, train_step=self.update,
            adv_estimator=E.get('TTD_ADV_ESTIMATOR', 'piecewise_valid_entropic_centered'),
            train_max_seq=int(E.get('TTD_M0_TRAIN_MAX_SEQ', 65536)),
            context_window=int(E.get('TTD_M0_CONTEXT_WINDOW', 65536)))
        if kl == 0:
            return await asyncio.to_thread(lambda: asyncio.run(prep()))
        await self._client()
        return await prep()

    def _spawn_stream(self, group, job_id, idx, sampler_path):
        # A separate task: cancelling /sample (caller gone) can never stop it between persist and enqueue.
        t = asyncio.create_task(self._stream_group(group, job_id, idx, sampler_path))
        self.stream_tasks.add(t)
        self.stream_jobs[t] = job_id
        t.add_done_callback(self.stream_tasks.discard)
        t.add_done_callback(lambda task: self.stream_jobs.pop(task, None))

    async def _stream_group(self, group, job_id, idx, sampler_path):
        from ttt_discover.rl.data_processing import all_same
        from ttt_discover.rl.train import enqueue_forward_backward
        persisted = False
        try:
            if sampler_path != self.newest():
                self.counts['stale'] += 1; return
            if all_same(group.get_total_rewards()):
                self.counts['constant'] += 1; return
            if not self.stream_open:
                await self._persist_late(group, job_id, idx, sampler_path); return
            try:
                data_D, _ = await self._prep([group])
            except ValueError as e:
                if type(e) is not ValueError:
                    raise
                self.counts['refused'] += 1; return            # the estimator refused this group: deterministic
            if not data_D:
                self.counts['refused'] += 1; return
            async with self.fb_lock:
                if sampler_path != self.newest():
                    self.counts['stale'] += 1; return           # a new version came first
                if not self.stream_open:                         # the cut came first: keep it for a skip / failure
                    await self._persist_late(group, job_id, idx, sampler_path, locked=True); return
                path = self._vdir() / f'{self._safe(job_id)}__p{idx}.pkl'
                await asyncio.to_thread(self._pickle, path, group)
                persisted = True
                self.counts['streamed'] += 1
                self.counts['datums'] += len(data_D)
                if self.dirty:
                    return                                       # the rebuild at /train re-streams every persisted group
                tc = await self._client()
                await self._debug_stall()
                fut = await self._guard(enqueue_forward_backward(tc, data_D, self._loss_fn()), f'enqueue fb {path.name}')
                self.fb_tasks.append(asyncio.create_task(self._consume(fut, path.name)))
        except Exception as e:  # noqa: BLE001
            if persisted:
                self.dirty = True                                # persisted but not (surely) enqueued: rebuild at /train
            _log(f'stream {job_id} p{idx} failed ({"persisted -> rebuild" if persisted else "not persisted"}): '
                 f'{type(e).__name__}: {str(e)[:300]}')

    async def _await_listed_streams(self, job_ids):
        """Wait (<= STREAM_WAIT_S) for the stream tasks of the job ids this /train lists, so the groups MOMO counted are
        persisted (or rejected) before the cut. Unlisted stream tasks are not waited for."""
        listed = set(job_ids)
        pending = [t for t, j in list(self.stream_jobs.items()) if j in listed and not t.done()]
        if not pending:
            return 0
        t0 = time.time()
        done, still = await asyncio.wait(pending, timeout=STREAM_WAIT_S)
        _log(f'/train waited {time.time() - t0:.1f}s for {len(pending)} listed stream task(s) before the cut'
             + (f'; {len(still)} still running (they go late)' if still else ''))
        return len(pending)

    async def _persist_late(self, group, job_id, idx, sampler_path, locked=False):
        """A group of the current version graded during a cut: persisted but NOT enqueued. If the /train succeeds it is
        discarded with that version's directory; if it skips or fails, the version continues and the next /train's
        rebuild includes it (dirty)."""
        async def _do():
            if sampler_path != self.newest():
                self.counts['stale'] += 1; return
            path = self._vdir() / f'{self._safe(job_id)}__p{idx}.pkl'
            await asyncio.to_thread(self._pickle, path, group)
            self.counts['late'] += 1
            self.late_pending = True
        if locked:
            await _do()
        else:
            async with self.fb_lock:
                await _do()

    async def _consume(self, fut, what):
        from ttt_discover.rl.train import consume_forward_backward
        # Stall clock = time since the forward_backward QUEUE last made progress (any group finished, or this group was
        # enqueued), not since this group was queued: a burst queued behind earlier groups is not a stall.
        task = asyncio.ensure_future(consume_forward_backward(fut))
        t_enq = time.time()
        mark, paused = t_enq, 0.0          # paused = Tinker-reported pause since the queue last progressed (not a stall)
        try:
            while True:
                t = time.time()
                done, _ = await asyncio.wait({task}, timeout=min(30.0, TRAIN_STALL_S))
                if done:
                    task.result()
                    self.fb_progress = time.time()
                    break
                if max(t_enq, self.fb_progress) != mark:
                    mark, paused = max(t_enq, self.fb_progress), 0.0
                elif self._tc_paused():
                    paused += time.time() - t
                if time.time() - mark - paused > TRAIN_STALL_S or paused > PAUSE_MAX_S:
                    task.cancel()
                    raise TrainStall(f'forward_backward {what}: no queue progress for > {TRAIN_STALL_S:.0f}s on key '
                                     f'{self.owner_key} (+{paused:.0f}s Tinker-paused)')
        except Exception as e:  # noqa: BLE001  (incl. TrainStall: the rebuild at /train fails over if the key still stalls)
            self.dirty = True
            _log(f'forward_backward for {what} failed -> rebuild at /train: {type(e).__name__}: {str(e)[:300]}')

    async def _rebuild(self, files=None):
        """Fresh client from v's saved state (with optimizer) + re-stream the given persisted groups of v (default: all),
        sequentially. /train passes the set persisted BEFORE its cut, so late groups never enter that update."""
        self.dirty = True
        files = sorted(self._vdir().glob('*.pkl')) if files is None else list(files)
        while True:                                          # a stall -> fail over and start the re-stream again
            self._drop_tc()
            try:
                tc = await self._client()
                n_datums = 0
                for f in files:
                    group = await asyncio.to_thread(self._unpickle, f)
                    data_D, _ = await self._prep([group])
                    await self._guard(self._fb(tc, data_D), f'rebuild forward_backward {f.name}')
                    n_datums += len(data_D)
                break
            except TrainStall as e:
                await self._failover(str(e))
        self.counts['streamed'], self.counts['datums'] = len(files), n_datums
        self.dirty = False
        _log(f'rebuilt v{self.update}: re-streamed {len(files)} persisted groups ({n_datums} datums)')

    async def train(self, job_ids, base_sampler_path=None, expected_update=None):
        if not job_ids:
            raise BadRequest('job_ids is empty')
        key = hashlib.sha256(json.dumps(sorted(job_ids)).encode()).hexdigest()[:16]
        async with self.lock:
            self.failovers = 0          # failover budget: MAX_FAILOVERS for this /train (rebuild + client + optim/save)
            # 1. already applied -> recorded result
            for r in self._rows():
                if r.get('jobs_key') == key:
                    if base_sampler_path and r.get('base_sampler_path') not in (None, base_sampler_path):
                        raise Conflict(f'job set already applied from {r.get("base_sampler_path")}, '
                                       f'not {base_sampler_path}')
                    if not r.get('skipped') and self.publish:
                        r['published'] = self._published_ok(r['sampler_path'])
                    return r
            # 2. guards
            newest = self.newest()
            if expected_update is not None:
                try:
                    expected_update = int(expected_update)
                except (TypeError, ValueError):
                    raise BadRequest(f'expected_update must be an integer, got {expected_update!r}')
                if expected_update != self.update + 1:
                    raise Conflict(f'MOMO expects update {expected_update}, but the next update here is '
                                   f'{self.update + 1}')
            if base_sampler_path and base_sampler_path != newest:
                raise Conflict(f'rollouts were sampled from {base_sampler_path}, but the newest version is {newest} '
                               f'(update {self.update}); refusing a double / off-policy update')
            missing = [j for j in job_ids if not self._job_file(j).exists()]
            if missing:
                raise NotFound(f'no job record for job_ids {missing[:5]} (n={len(missing)})')
            stale = {j: r['sampler_path'] for j in job_ids if (r := self._load_job(j))['sampler_path'] != newest}
            if stale:
                raise Conflict(f'{len(stale)} job(s) were sampled from another version than the newest {newest}: '
                               f'{dict(list(stale.items())[:3])}')
            t0 = time.time()
            await self._await_listed_streams(job_ids)
            # 3. cut: no more groups for v; drain what was enqueued; rebuild if anything is off
            async with self.fb_lock:
                self.stream_open = False
                cut_files = sorted(self._vdir().glob('*.pkl'))   # exactly what was streamed (or persisted) before the cut
            try:
                if self.fb_tasks:
                    await asyncio.gather(*self.fb_tasks)          # _consume never raises; failures set dirty
                self.fb_tasks = []
                await self._rebuild_until_ok(cut_files)
                c = dict(self.counts)
                row = dict(update=self.update, jobs_key=key, job_ids=list(job_ids), base_sampler_path=newest,
                           n_streamed_groups=c['streamed'], n_datums=c['datums'], n_stale_groups=c['stale'],
                           n_late_groups=c['late'], n_constant_groups=c['constant'], n_refused_groups=c['refused'],
                           n_groups=c['streamed'], n_dropped=c['constant'] + c['refused'],
                           sampler_path=newest, state_path=self.state_path, skipped=False, published=None, at=_now())
                # 4. nothing streamed -> skip (no new version)
                if c['streamed'] == 0:
                    row.update(skipped=True, reason='no streamed group in this version', seconds=round(time.time() - t0, 1))
                    self._append(row)
                    _log(f'/train skipped (nothing streamed in v{self.update}); update stays {self.update}')
                    return row
                # 5. optim + saves; any failure discards the client (the retry rebuilds: never a double step)
                lr = float(self.env['LEARNING_RATE'])   # per-run keys stay out of os.environ (inkling_sample.RUN_ONLY)
                nxt = self.update + 1
                while True:                                      # 12-01: never 500 a stall to MOMO (its runner dies)
                    try:
                        st, sp = await self._optim_and_save(lr, nxt, cut_files)
                        break
                    except TrainStall as e:
                        await self._stall_wait(e, cut_files)
                row.update(update=nxt, sampler_path=sp.path, state_path=st.path, lr=lr, published=False,
                           seconds=round(time.time() - t0, 1))
                return await self._commit(row, st, sp, nxt, c)
            finally:
                if self.late_pending:                             # the version continues (skip / failure): include them
                    self.dirty = True
                    self.late_pending = False
                self.stream_open = True

    async def _stall_wait(self, e, cut_files):
        """Failover budget exhausted / no free key: wait, give a fresh budget, rebuild v (on whatever key is free by then)
        and let the caller retry. Session creation stays bounded: <= MAX_FAILOVERS per STALL_RETRY_WAIT_S round."""
        _log(f'/train {e}; waiting {STALL_RETRY_WAIT_S:.0f}s, then retrying with a fresh failover budget')
        self._drop_tc()
        self.dirty = True
        await asyncio.sleep(STALL_RETRY_WAIT_S)
        self.failovers = 0
        await self._rebuild_until_ok(cut_files)

    async def _rebuild_until_ok(self, cut_files):
        while self.dirty:
            try:
                await self._rebuild(cut_files)
            except TrainStall as e:
                _log(f'/train rebuild {e}; waiting {STALL_RETRY_WAIT_S:.0f}s, then retrying with a fresh failover budget')
                self._drop_tc()
                self.dirty = True
                await asyncio.sleep(STALL_RETRY_WAIT_S)
                self.failovers = 0

    async def _optim_and_save(self, lr, nxt, cut_files):
        """optim_step + state save + sampler save on the current client; a stall fails over (bounded) and rebuilds v.
        Returns (state, sampler) save results; raises TrainStall when the failover budget is exhausted."""
        for attempt in range(3):
            name = f'momo-{self.tag}-{nxt:04d}-{int(time.time())}'   # unique per attempt
            try:
                tc = await self._client()
                await self._guard(self._optim(tc, lr), 'optim_step')
                st = await self._guard(self._save(tc, name, sampler=False), 'save_state')
                sp = await self._guard(self._save(tc, name, sampler=True), 'save_weights_for_sampler')
                return st, sp
            except TrainStall as e:
                # The stalled client is abandoned (it may still step server-side; it is never saved or used):
                # the new key rebuilds v from its saved state + the cut's groups and steps exactly once.
                _log(f'/train {e}; failing over and rebuilding v{self.update} (attempt {attempt + 1})')
                try:
                    await self._failover(str(e))
                    await self._rebuild(cut_files)
                except BaseException:
                    self._drop_tc()
                    self.dirty = True
                    raise
            except BaseException:
                self._drop_tc()
                self.dirty = True
                _log(f'/train optim or save failed: client discarded; the retry rebuilds v{self.update}')
                raise
        self._drop_tc()
        self.dirty = True
        raise TrainStall(f'/train optim/save stalled on 3 keys; the retry rebuilds v{self.update}')

    async def _commit(self, row, st, sp, nxt, c):
        served, m = sp.path, None
        if TRAIN_BASE_MODEL:
            row['sampler_key'] = self.owner_key               # the org that owns this version's paid sampler
            self._paid_paths.add(sp.path)
        if MIRROR and TRAIN_BASE_MODEL:
            # Before the durable record, so the row names the path MOMO will sample (a crash here = the retry steps v again,
            # as for any crash before the append). Sampling meanwhile continues on v (stale / search-only, as during any
            # /train); never raises.
            if self.publish and await self._publish(st.path, rotation=False):   # the free key must be able to load it
                m = await self._mirror(st.path, sp.path, nxt)
            else:
                m = dict(ok=False, why='paid state not published (needs --publish)')
            if m.get('ok'):
                served = m['path']
            else:
                _log(f'MIRROR FALLBACK update {nxt}: serving the PAID sampler {sp.path} on {sorted(PAID_KEYS)} ({m})')
            row.update(sampler_path=served, paid_sampler_path=sp.path, mirror=m)
            if m.get('ok'):
                self._free_paths.add(served)
            self.last_mirror = m
        try:
            self._append(row)                             # durable record FIRST ...
        except BaseException:
            self._drop_tc()
            self.dirty = True
            _log('/train ledger append failed: client discarded; the retry rebuilds and steps again')
            raise
        self.update, self.state_path, self.sampler_path = nxt, st.path, served   # ... then the bump
        self.counts = self._fresh_counts()                # v+1: empty accumulator on the stepped client
        self.dirty = False
        self.late_pending = False                         # late groups of v are discarded with v's directory
        if self.publish:
            if served != sp.path:                         # mirror: published by its free key in _mirror_once
                _add_published(served)
                await self._publish(sp.path, rotation=False)   # paid sampler: public for audit, never in the rotation
                ok = True
            else:
                ok = await self._publish(sp.path)
                if not ok and TRAIN_BASE_MODEL:
                    self._owner_only[sp.path] = self.owner_key
                    _log(f'paid sampler {sp.path} NOT published: served only on its owner key {self.owner_key}')
            row['published'] = ok
            self._append(dict(event='published', sampler_path=served, ok=ok, at=_now()))
            # 2026-11-30: also publish the training STATE (not a sampling target, so not added to the
            # rotation file) so the trainer can be moved to another key's org without a manual publish.
            st_ok = await self._publish(st.path, rotation=False)
            self._append(dict(event='published_state', state_path=st.path, ok=st_ok, at=_now()))
        elif TRAIN_BASE_MODEL and served == sp.path:              # never published: only the owner key can read it
            self._owner_only[sp.path] = self.owner_key
        _log(f'/train update {nxt}: {c["streamed"]} streamed groups, {c["datums"]} datums '
             f'(stale {c["stale"]}, late {c["late"]}, constant {c["constant"]}), {row["seconds"]}s -> '
             f'{served} (published={row["published"]})')
        if m and m.get('ok'):
            asyncio.ensure_future(self._prune_mirrors())
        return row

    # ---------- 12-05: free-base mirror ----------
    async def _allowed_keys(self, path):
        """None (any rotation key) for free-base samplers; PAID_KEYS for paid-base ones (sampling bills the sampling
        key's org: a paid-base sampler on a free org bills that org or 402s)."""
        if path in self._owner_only:
            return {self._owner_only[path]}
        return set(PAID_KEYS) if await self._is_paid(path) else None

    async def _is_paid(self, path):
        if path in self._free_paths:
            return False
        if path in self._paid_paths:
            return True
        if path not in self._base_cache:
            import tinker
            try:
                rc = S._service(self.owner_key).create_rest_client()     # shared session (12-06 session leak)
                run = await rc.get_training_run_by_tinker_path_async(path)
                self._base_cache[path] = ':free' not in (getattr(run, 'base_model', '') or '')
            except Exception as e:  # noqa: BLE001
                self._base_cache[path] = True                  # unknown -> treat as paid (paid keys only): safe
                _log(f'base model of {path} unknown ({type(e).__name__}: {str(e)[:120]})')
            _log(f'sampler {path}: {"PAID-base -> keys " + str(sorted(PAID_KEYS)) if self._base_cache[path] else "free-base"}')
        return self._base_cache[path]

    async def _mirror_lock(self, exclude):
        """Host-wide flock on one free mirror key (serial per key across all shims), preferring this adapter's slot in
        MIRROR_KEYS; skips keys a live trainer claims. (key, fd) or (None, None) after MIRROR_LOCK_WAIT_S."""
        keys = [k for k in MIRROR_KEYS if k not in exclude]
        if not keys:
            return None, None
        os.makedirs(MIRROR_LOCK_DIR, exist_ok=True)
        off = int(hashlib.sha1(self.tag.encode()).hexdigest(), 16) % len(keys)
        order = keys[off:] + keys[:off]
        deadline = time.time() + MIRROR_LOCK_WAIT_S
        while True:
            for k in order:
                cl = _read_claim(os.path.join(CLAIM_DIR, k))
                if cl.get('pid') and cl['pid'] != os.getpid() and _pid_alive(int(cl['pid'])):
                    continue                                   # a trainer of ours holds this key's training slot
                fd = os.open(os.path.join(MIRROR_LOCK_DIR, k), os.O_CREAT | os.O_RDWR, 0o644)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    return k, fd
                except OSError:
                    os.close(fd)
            if time.time() > deadline:
                return None, None
            await asyncio.sleep(3)

    async def _mirror_once(self, key, state_path, nxt):
        """NEW free-base client on KEY: load_state(paid state) -> sampler -> publish. The session is ALWAYS closed."""
        import tinker
        sc = tinker.ServiceClient(api_key=S._resolve_key(key))
        status = 'errored'
        try:
            rank = int(self.env.get('LORA_RANK') or os.environ.get('INKLING_TRAIN_LORA_RANK') or 32)
            tc = await sc.create_lora_training_client_async(base_model=MIRROR_BASE, rank=rank)
            await (await tc.load_state_async(state_path)).result_async()
            name = f'mirror-{self.tag}-{nxt:04d}-{int(time.time())}'
            sp = await (await tc.save_weights_for_sampler_async(name)).result_async()
            try:
                await sc.create_rest_client().publish_checkpoint_from_tinker_path_async(sp.path)
            except Exception as e:  # noqa: BLE001
                if '409' not in str(e) and 'already' not in str(e).lower():
                    raise
            status = 'success'
            return sp.path
        except asyncio.CancelledError:
            status = 'interrupted'
            raise
        finally:
            try:
                await asyncio.shield(asyncio.wait_for(_aw(sc.close(status, detail=f'train-ink mirror {self.tag} u{nxt}')), 60))
            except BaseException as e:  # noqa: BLE001
                _log(f'MIRROR session close on {key} failed: {type(e).__name__}: {str(e)[:150]}')

    async def _parity(self, paid_path, mirror_path):
        """Logprobs of PARITY_N fixed pseudo-random tokens, paid sampler vs mirror (both on the paid owner key; the
        mirror bills $0). ok only if bit-identical."""
        import random
        from tinker import types
        rnd = random.Random(20261205)
        toks = [rnd.randrange(1000, 150000) for _ in range(PARITY_N)]
        try:
            inp = types.ModelInput.from_ints(toks)
            a = await (await S._sampling_client(paid_path, self.owner_key)).compute_logprobs_async(inp)
            b = await (await S._sampling_client(mirror_path, self.owner_key)).compute_logprobs_async(inp)
        except Exception as e:  # noqa: BLE001
            return dict(ok=False, error=f'{type(e).__name__}: {str(e)[:150]}')
        d = [abs(x - y) for x, y in zip(a, b) if x is not None and y is not None]
        h = hashlib.sha1(json.dumps([x for x in b if x is not None]).encode()).hexdigest()[:12]
        return dict(ok=bool(d) and len(a) == len(b) and max(d) == 0.0, tokens=len(d),
                    max_abs_diff=max(d) if d else None, hash=h)

    async def _delete_ckpt(self, key, path):
        try:
            await S._service(key).create_rest_client().delete_checkpoint_from_tinker_path_async(path)   # shared session
            return True
        except Exception as e:  # noqa: BLE001
            _log(f'MIRROR delete {path} on {key} failed: {type(e).__name__}: {str(e)[:150]}')
            return '404' in str(e)

    async def _mirror(self, state_path, paid_path, nxt):
        """Never raises (except cancellation). {ok, path, key, seconds, parity, tries}."""
        t0, tries = time.time(), []
        for _attempt in range(2):                         # one retry, on another free key
            key, fd = await self._mirror_lock({t['key'] for t in tries if t.get('key')})
            if key is None:
                tries.append(dict(key=None, error=f'no free mirror key within {MIRROR_LOCK_WAIT_S:.0f}s'))
                break
            t1 = time.time()
            try:
                path = await asyncio.wait_for(self._mirror_once(key, state_path, nxt), MIRROR_TIMEOUT_S)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001  (incl. timeout, deprecated-API break)
                tries.append(dict(key=key, error=f'{type(e).__name__}: {str(e)[:200]}', seconds=round(time.time() - t1, 1)))
                _log(f'MIRROR update {nxt} on {key} failed: {tries[-1]}')
                continue
            finally:
                with contextlib.suppress(OSError):
                    fcntl.flock(fd, fcntl.LOCK_UN)
                    os.close(fd)
            par = await self._parity(paid_path, path)
            if par.get('ok'):
                m = dict(ok=True, path=path, key=key, seconds=round(time.time() - t0, 1),
                         mirror_seconds=round(time.time() - t1, 1), parity=par, tries=tries)
                _log(f'MIRROR update {nxt}: {path} on {key} in {m["seconds"]}s, parity {par["tokens"]} tokens '
                     f'max|diff| {par["max_abs_diff"]} hash {par["hash"]}')
                return m
            tries.append(dict(key=key, error=f'PARITY FAIL {par}', path=path))
            _log(f'MIRROR PARITY FAIL update {nxt} on {key}: {par} (mirror deleted, not served)')
            await self._delete_ckpt(key, path)
        return dict(ok=False, seconds=round(time.time() - t0, 1), tries=tries)

    async def _prune_mirrors(self):
        """Keep the newest MIRROR_KEEP served mirrors of this adapter; delete older ones on their own free keys."""
        try:
            rows = self._rows()
            done = {r.get('path') for r in rows if r.get('event') == 'mirror_pruned' and r.get('ok')}
            served = [r['mirror'] for r in rows if 'jobs_key' in r and not r.get('skipped')
                      and (r.get('mirror') or {}).get('ok')]
            for m in served[:-MIRROR_KEEP]:
                if m['path'] in done:
                    continue
                ok = await self._delete_ckpt(m['key'], m['path'])
                self._append(dict(event='mirror_pruned', path=m['path'], key=m['key'], ok=ok, at=_now()))
        except Exception as e:  # noqa: BLE001
            _log(f'MIRROR prune failed: {type(e).__name__}: {str(e)[:200]}')

    async def _publish(self, path, rotation=True):
        import tinker
        for attempt in range(3):
            try:
                rc = S._service(self.owner_key).create_rest_client()     # shared session (12-06 session leak)
                await rc.publish_checkpoint_from_tinker_path_async(path)
                if rotation:
                    _add_published(path)
                return True
            except Exception as e:  # noqa: BLE001
                if '409' in str(e) or 'already' in str(e).lower():   # already public
                    if rotation:
                        _add_published(path)
                    return True
                _log(f'publish attempt {attempt + 1} failed for {path}: {type(e).__name__}: {str(e)[:200]}')
                await asyncio.sleep(10 * (attempt + 1))
        return False


def _add_published(path):
    f = S.PUBLISHED_FILE
    d = json.load(open(f))
    d['paths'][f'momo-{path.rsplit("/", 1)[-1]}-{path.split("//")[1][:8]}'] = path
    _write_json(f, d, indent=1)


def serve(args):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import concurrent.futures, select, socket
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    trainer = asyncio.run_coroutine_threadsafe(_make(args), loop).result()
    if os.environ.get('INKLING_TRAIN_WARM') == '1':
        # 12-05 (v8): create the training client NOW, not at the first streamed group, so 9 shims started ~1 min apart
        # stagger their creates and a 'paused' create (up to ~25 min) passes before MOMO's first update. Under fb_lock:
        # streams and /train's cut take the same lock, so no second client is ever created alongside.
        async def _warm():
            t0 = time.time()
            async with trainer.fb_lock:
                await trainer._client()
            _log(f'warm: training client ready in {time.time() - t0:.0f}s')
        asyncio.run_coroutine_threadsafe(_warm(), loop).add_done_callback(
            lambda f: f.exception() and _log(f'warm: client creation failed: {f.exception()!r} (created lazily instead)'))

    class H(BaseHTTPRequestHandler):
        def _gone(self):
            try:
                r, _, _ = select.select([self.connection], [], [], 0)
                return bool(r) and self.connection.recv(1, socket.MSG_PEEK) == b''
            except OSError:
                return True

        def _reply(self, code, obj):
            out = json.dumps(obj).encode()
            self.send_response(code); self.send_header('Content-Type', 'application/json'); self.end_headers()
            self.wfile.write(out)

        def do_GET(self):
            if self.path.startswith('/status'):
                self._reply(200, dict(update=trainer.update, sampler_path=trainer.sampler_path,
                                      newest_sampler=trainer.newest(), publish=trainer.publish,
                                      adapter=args.adapter_name, tag=trainer.tag, state_path=trainer.state_path,
                                      streaming=trainer.stream_open, dirty=trainer.dirty, counts=trainer.counts,
                                      persisted_groups=len(list(trainer._vdir().glob('*.pkl'))),
                                      jobs_stored=len(list((trainer.store / 'jobs').glob('*.json'))),
                                      mirror=dict(enabled=MIRROR and bool(TRAIN_BASE_MODEL), last=trainer.last_mirror)))
            else:
                self._reply(404, {'error': 'unknown path'})

        def do_POST(self):
            try:
                try:
                    body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                    if self.path.startswith('/train'):
                        if body.get('adapter') not in (None, args.adapter_name):
                            raise BadRequest(f"this shim trains {args.adapter_name!r}, not {body.get('adapter')!r}")
                        coro = trainer.train(list(body['job_ids']), body.get('base_sampler_path'),
                                             body.get('expected_update'))
                    elif self.path.startswith('/sample'):
                        coro = trainer.sample(body['parent_states'], body['sampler_path'], body['api_key'],
                                              int(body.get('n', 32)), body.get('job_id'))
                    else:
                        raise NotFound(f'unknown path {self.path}')
                except (KeyError, TypeError, ValueError) as e:
                    raise BadRequest(f'bad request: {type(e).__name__}: {e}') from e
                fut = asyncio.run_coroutine_threadsafe(coro, loop)
                while True:
                    try:
                        res = fut.result(timeout=10)
                        break
                    except concurrent.futures.TimeoutError:
                        if not self.path.startswith('/train') and self._gone():
                            fut.cancel()               # caller gone: free Tinker + grading (a /train always finishes)
                            _log(f'caller gone: cancelled {self.path} {body.get("job_id")}')
                            return
                self._reply(200, res if self.path.startswith('/train') else {'children': res})
            except Exception as e:  # noqa: BLE001
                code = e.code if isinstance(e, HTTPError) else 500
                _log(f'{code} on {self.path}: {type(e).__name__}: {str(e)[:500]}')
                try:
                    self._reply(code, {'error': f'{type(e).__name__}: {e}'})
                except OSError:
                    pass

        def log_message(self, *a):
            pass
    _log(f'serving {args.problem} on 127.0.0.1:{args.port}; tag {args.tag}; adapter {args.adapter_name}; '
         f'resume state {trainer.state_path}; update {trainer.update}; publish={args.publish}')
    class _Server(ThreadingHTTPServer):
        request_queue_size = 128     # 12-05: v8 sends one /sample per parent (bursts of 16+ connects; default backlog 5)
    _Server(('127.0.0.1', args.port), H).serve_forever()


async def _make(args):
    return Trainer(args.problem, args.env_txt, args.state, args.base_sampler, args.key, args.publish, args.tag,
                   args.adapter_name, dict(kv.split('=', 1) for kv in args.set))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['serve'])
    p.add_argument('problem', choices=['circuit', 'erdos', 'kakeya', 'ahc'])
    p.add_argument('port', type=int)
    p.add_argument('--env-txt', required=True, help="the trainable adapter's run env.txt (recipe + grading)")
    p.add_argument('--state', required=True, help='training state (weights + optimizer) the run starts from')
    p.add_argument('--base-sampler', required=True, help='sampler path of --state (newest version before update 1)')
    p.add_argument('--key', required=True, help="owner key name of the adapter's org (training + unpublished sampling)")
    p.add_argument('--tag', required=True, help='store name: ONE per MOMO run (smoke and real block differ)')
    p.add_argument('--adapter-name', required=True, help="MOMO's adapter name; /train with another name -> 400")
    p.add_argument('--publish', action='store_true', help='publish each new sampler checkpoint (5-key rotation)')
    p.add_argument('--set', action='append', default=[], metavar='KEY=VALUE',
                   help="override a key of --env-txt (e.g. the grading registry / code pins); recorded in meta.json")
    serve(p.parse_args())
