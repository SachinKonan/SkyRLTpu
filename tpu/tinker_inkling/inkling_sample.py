"""Per-job Inkling-2-Mini expansion for the MOMO runner (user-approved MOMO plan, 2026-11-26).

    await inkling_sample(parent_states, sampler_path, api_key, n) -> list[list[(code, value_or_None, construction, observation)]]

For every parent state (a PUCT state dict as in puct_sampler_step_*.json, from any model's tree) sample n children from the
frozen Inkling adapter at `sampler_path` with EXACTLY the live runs' recipe, extract the answer-only code, and GRADE each
child with the same grader/transport the runs use. Children come back per parent, in order; `value` follows the PUCT tree
convention (higher = better: Erdős -C5, circuit reward), None for an invalid child, and `construction` / `observation` are
what the env would store in a new tree state. Nothing is written to any tree.

Recipe and grading come from a live run's env.txt (load_recipe once per process, before the first call):
    load_recipe('erdos')    -> mn9-s1/env.txt   (tml_v0 effort 0.8, fixed 22k thinking + 10k answer, 600-line rule, ...)
    load_recipe('circuit')  -> mc-s1/env.txt    (same Inkling recipe on the ibm8 placement task, 70-farm circuit registry)
One process serves ONE problem (the recipe lives in os.environ). Grading goes through the SSH forwards on della-vis1, so run
this on della-vis1 -- serve() exposes it over HTTP for a runner elsewhere:  python3 inkling_sample.py serve erdos 8790
[ENV_TXT] [KEY=VALUE ...] (another run's env.txt and/or setting overrides, e.g. a different grading registry)
api_key may be the raw key or a key NAME ('1', '2', '3', 'TAI', 'HARISH') resolved from ~/.bashrc (preferred over HTTP).
"""
from __future__ import annotations

import asyncio, json, os, re, subprocess, sys, tempfile, threading, time
from types import SimpleNamespace

RUNS = '/scratch/gpfs/ZHUANGL/sk7524/tinker-inkling-runs'
RECIPE_RUN = {'erdos': 'mn9-s1', 'circuit': 'mc-s1',
              # new problems (2026-11-30, MOMO-train prep): the phase-1 Inkling runs' env.txt carries TTD_ENV, the
              # grading family/registry and the pinned newenvs code tree; the recipe is identical across seeds.
              'kakeya': 'phase1-kakeya-inkling-s5', 'ahc': 'phase1-ahc024-inkling-s5'}
# TTD_ENV -> env class, the same map as tpu/run_ttd_ensemble.py (the runs' own client)
ENV_CLASSES = {'erdos_min_overlap': ('env', 'ErdosMinOverlapEnv'),
               'science_placement': ('tpu.science.training_env', 'PlacementTrainingEnv'),
               'science_ahc': ('tpu.science.training_env', 'AHCTrainingEnv'),
               'kakeya_thin_triangles': ('tpu.science.kakeya_env', 'KakeyaEnv')}
PROBLEM_ENV = {'erdos': 'erdos_min_overlap', 'circuit': 'science_placement', 'kakeya': 'kakeya_thin_triangles',
               'ahc': 'science_ahc'}
# per-run keys in env.txt that must not leak into a sampler process
RUN_ONLY = ('SKYRL_RUN_ID', 'TTD_RUN_DIR', 'EXPERIMENT_NAME', 'SKYRL_GRADING_JOURNAL', 'SKYRL_GRADING_EVENTS', 'TTD_M0_LORA_SEED',
            'TTD_INIT_STATE_SEED', 'NUM_EPOCHS', 'LEARNING_RATE', 'KL_PENALTY_COEF', 'CODE_SKYRL', 'CODE_DISCOVER',
            'TTD_SICK_MARKER', 'SCIENCE_WORKER_ROOT', 'TTD_FROZEN_POLICY', 'TTD_FROZEN_SAMPLER_PATH')
_problem = None
_clients: dict = {}   # (sampler_path, key) -> (SamplingClient, last_used)
CLIENT_IDLE_S = float(os.environ.get("INKLING_SAMPLING_CLIENT_IDLE_S", 1200))   # see _sampling_client (12-04)
# 12-06: Tinker 'Too many active sessions' 400s are transient (old sessions time out); a 500 counts toward MOMO's
# 8-identical-failures abort, so such calls are HELD and retried with backoff for up to SESSION_RETRY_S.
SESSION_RETRY_S = float(os.environ.get('INKLING_SESSION_RETRY_S', 900))


def _session_limited(e: BaseException) -> bool:
    return 'Too many active sessions' in str(e)


async def _hold_retry(make, what=''):
    """await make() (a fresh coroutine per attempt); on a session-limit error wait and retry until SESSION_RETRY_S."""
    deadline, wait = time.time() + SESSION_RETRY_S, 15.0
    while True:
        try:
            return await make()
        except Exception as e:  # noqa: BLE001
            if not _session_limited(e) or time.time() + wait > deadline:
                raise
            print(f'{time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())} session limit {what}: holding {wait:.0f}s',
                  file=sys.stderr, flush=True)
            await asyncio.sleep(wait)
            wait = min(wait * 2, 120.0)


def _paths(env):
    for p in (env.get('CODE_DISCOVER'), f"{env.get('CODE_DISCOVER')}/examples/erdos_min_overlap",
              env.get('CODE_SKYRL'), f"{env.get('CODE_SKYRL')}/tpu"):
        if p and p not in sys.path:
            sys.path.insert(0, p)


def load_recipe(problem: str, env_txt: str | None = None, overrides: dict | None = None) -> dict:
    """Set os.environ to a live run's recipe + grading settings (and its pinned code on sys.path).
    overrides: KEY=VALUE settings applied on top (e.g. a different grading registry for MOMO)."""
    global _problem
    env_txt = env_txt or f"{RUNS}/{RECIPE_RUN[problem]}/env.txt"
    env = dict(l.rstrip('\n').split('=', 1) for l in open(env_txt) if '=' in l)
    env.update(overrides or {})
    _paths(env)
    for k, v in env.items():
        if k not in RUN_ONLY and not k.startswith('TINKER_API_KEY'):
            os.environ[k] = v
    os.environ['SCIENCE_WORKER_ROOT'] = tempfile.mkdtemp(prefix='inkling-sample-')
    if problem == 'circuit':
        os.environ.setdefault('SKYRL_GRADING_URL', 'http://127.0.0.1:9')
        # env.txt only records TTD_/SKYRL_/... keys; the circuit task's SCIENCE_PLACEMENT_* settings are launch_run.sh's
        # TTD_RECIPE=circuit-fix block, copied here.
        os.environ.update(SCIENCE_PLACEMENT_SUITE='ibm8-proxy-v1', SCIENCE_PLACEMENT_HELPER='fast_proxy_v1',
                          SCIENCE_PLACEMENT_STARTS='abuplace-xplace-three-starts-v1', SCIENCE_PLACEMENT_BACKEND='cpu',
                          SCIENCE_PLACEMENT_RUNTIME='cpu300-4g-v1', SCIENCE_PLACEMENT_SLOTS_PER_HOST='1',
                          SCIENCE_PLACEMENT_CPUS_PER_CASE='1', SCIENCE_PLACEMENT_MEMORY_GIB='4')
    _problem = problem
    return env


KEYS_DIR = os.environ.get('INKLING_TINKER_KEYS_DIR', os.path.expanduser('~/.tinker_keys'))

# Tokenizer self-check (2026-11-29): a venv built from requirements.lock.txt lacks della's hand-patched tinker_cookbook
# tokenizer_utils (Inkling-2-Mini -> its tml family), so Mini silently used the wrong tokenizer and sampled noise on the
# eftt hosts. Every server/client start encodes a fixed sentence and refuses to run unless it matches della's encoding.
TOKENIZER_PROBE = ('You are an expert in harmonic analysis, numerical optimization, and mathematical discovery. '
                   'Erdős C₅ ≤ 0.38')
TOKENIZER_SHA = {'thinkingmachines/Inkling-2-Mini': os.environ.get('INKLING_MINI_TOKENIZER_SHA', 'd4eb37665660')}


def check_tokenizer(model: str) -> str:
    """sha1(json(ids))[:12] of the probe sentence; SystemExit if it differs from the known-good value for `model`."""
    import hashlib
    from ttt_discover.tinker_utils.misc_utils import get_tokenizer
    sha = hashlib.sha1(json.dumps(get_tokenizer(model).encode(TOKENIZER_PROBE)).encode()).hexdigest()[:12]
    want = TOKENIZER_SHA.get(model.split(':', 1)[0])
    if want and sha != want:
        raise SystemExit(f'REFUSING TO RUN: {model} tokenizer encodes the probe to {sha}, expected {want} (della). '
                         f'Is tinker_cookbook/tokenizer_utils.py the patched one?')
    return sha


def _resolve_key(api_key: str) -> str:
    # Off-della hosts (MOMO shims on the TPU hosts, 2026-11-28): one file per key NAME, mode 600, never in env/logs.
    # Any name with a key file resolves (2026-11-30: JON was added; the old fixed name list sent 'JON' as the key).
    if re.fullmatch(r'[A-Za-z0-9_]+', api_key) and os.path.isfile(os.path.join(KEYS_DIR, api_key)):
        with open(os.path.join(KEYS_DIR, api_key)) as fh:
            return fh.read().strip()
    if api_key in ('1', '2', '3', 'TAI', 'HARISH'):
        var = 'TINKER_API_KEY' if api_key == '1' else f'TINKER_API_KEY_{api_key}'
        return subprocess.run(['bash', '-ic', f'printf %s "${var}"'], capture_output=True, text=True).stdout
    return api_key


class _Capture:
    """Stands in for the PUCT sampler: keeps the child state the env would add to the tree."""
    def __init__(self):
        self.state = None

    def update_states(self, states, parents, save=False):
        self.state = states[0]

    def record_failed_rollout(self, *_a, **_k):
        pass


def _env_class():
    """The problem's env class. erdos/circuit keep their fixed classes; kakeya/ahc follow the recipe's TTD_ENV (must
    match the problem, so a wrong env.txt fails loudly instead of grading the wrong task)."""
    import importlib
    want = PROBLEM_ENV.get(_problem)
    have = os.environ.get('TTD_ENV') or want
    if _problem in ('kakeya', 'ahc') and have != want:
        raise RuntimeError(f'recipe TTD_ENV={have!r} does not match problem {_problem!r} (expected {want!r})')
    mod, cls = ENV_CLASSES[want if _problem in ('erdos', 'circuit') else have]
    return getattr(importlib.import_module(mod), cls)


PUBLISHED_FILE = os.environ.get('INKLING_PUBLISHED_ADAPTERS',
                                '/scratch/gpfs/ZHUANGL/sk7524/tinker-inkling/ops/published_adapters.json')
_inflight: dict = {}   # key name -> samples currently being generated under it


def _rotation():
    """(published sampler paths, key names). Published checkpoints are readable by any key (user OK 2026-11-27)."""
    try:
        d = json.load(open(PUBLISHED_FILE))
        return set(d['paths'].values()), list(d['keys'])
    except (OSError, ValueError, KeyError):
        return set(), []


# Cross-process in-flight counter (2026-12-01, user: rotate through everyone's keys). Every shim/sampler process on the
# host writes its per-key in-flight sample counts to INFLIGHT_DIR/<pid>.json (atomic replace, on every change and every
# HEARTBEAT_S); _pick_key sums every live process's file, so one process cannot pile onto a key another one already
# fills. Missing/unwritable dir -> per-process counts only (the old behaviour).
INFLIGHT_DIR = os.environ.get('INKLING_INFLIGHT_DIR', '/dev/shm/inkling-inflight')
INFLIGHT_CAP = int(os.environ.get('INKLING_KEY_INFLIGHT_CAP', 384))
OVERFLOW_KEYS = {k for k in os.environ.get('INKLING_OVERFLOW_KEYS', '').split(',') if k}   # see _pick_key (12-04)
INFLIGHT_MAX_AGE_S, HEARTBEAT_S = 30.0, 5.0
_inflight_lock = threading.Lock()
_heartbeat_started = False


def _write_inflight():
    try:
        os.makedirs(INFLIGHT_DIR, exist_ok=True)
        with _inflight_lock:
            snap = {k: v for k, v in _inflight.items() if v}
        f = os.path.join(INFLIGHT_DIR, f'{os.getpid()}.json')
        tmp = f'{f}.tmp{os.getpid()}.{threading.get_ident()}'   # heartbeat thread + event loop never share a tmp
        with open(tmp, 'w') as fh:
            json.dump(snap, fh)
        os.replace(tmp, f)
    except OSError:
        pass


def _heartbeat():
    while True:
        _write_inflight()
        time.sleep(HEARTBEAT_S)


def _inflight_add(k: str, n: int):
    global _heartbeat_started
    with _inflight_lock:
        _inflight[k] = _inflight.get(k, 0) + n
        if not _heartbeat_started:
            _heartbeat_started = True
            threading.Thread(target=_heartbeat, daemon=True).start()
    _write_inflight()


def _global_inflight() -> dict:
    """Own counts + every OTHER live process's fresh file."""
    with _inflight_lock:
        tot = {k: v for k, v in _inflight.items()}
    me, now = os.getpid(), time.time()
    try:
        names = os.listdir(INFLIGHT_DIR)
    except OSError:
        return tot
    for name in names:
        if not name.endswith('.json'):
            continue
        try:
            pid = int(name[:-5])
        except ValueError:
            continue
        f = os.path.join(INFLIGHT_DIR, name)
        if pid == me:
            continue
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            try:
                os.remove(f)                      # dead process: its file no longer counts
            except OSError:
                pass
            continue
        except PermissionError:
            pass
        try:
            if now - os.path.getmtime(f) > INFLIGHT_MAX_AGE_S:
                continue
            for k, v in json.load(open(f)).items():
                tot[k] = tot.get(k, 0) + int(v)
        except (OSError, ValueError):
            continue
    return tot


def _pick_key(sampler_path: str, requested: str, allowed=None) -> str:
    """Spread published adapters over all keys: the key with the fewest samples in flight ON THIS HOST (all shims;
    ties -> the requested key), skipping keys at/over INFLIGHT_CAP unless every key is. Unpublished adapters stay on the
    requested (owner) key -- other keys get 404 for them. ALLOWED (12-05): only these keys (e.g. paid-base samplers stay
    on the paid keys: sampling bills the sampling key's org)."""
    published, keys = _rotation()
    if allowed is not None:
        keys = [k for k in keys if k in allowed]
        if requested not in allowed:
            requested = sorted(allowed)[0]
    if sampler_path not in published or not keys:
        return requested
    # Only keys in the rotation (2026-11-30: a throttled owner key can be left out; it used to be returned whenever it
    # was not listed). The requested key only breaks ties.
    load = _global_inflight()
    under = [k for k in keys if load.get(k, 0) < INFLIGHT_CAP]
    # 12-04: OVERFLOW_KEYS (e.g. the paid keys) are used only when every other rotation key is at its cap.
    pref = [k for k in under if k not in OVERFLOW_KEYS]
    pool = pref or under or [k for k in keys if k not in OVERFLOW_KEYS] or keys
    return min(pool, key=lambda k: (load.get(k, 0), k != requested))


_services = {}


def _service(api_key: str):
    """ONE tinker ServiceClient (= one Tinker session) per key name per process. 12-06: a new ServiceClient per
    (sampler path, key), per publish and per lookup, never closed, hit 'Too many active sessions' on the paid keys after
    ~2 h of AHC v8 (every mirror update adds new paths). The SDK grows its HTTP pools per session, so sharing does not cap
    sampling concurrency."""
    sc = _services.get(api_key)
    if sc is None:
        import tinker
        sc = _services[api_key] = tinker.ServiceClient(api_key=_resolve_key(api_key))
    return sc


async def _sampling_client(sampler_path: str, api_key: str):
    key = (sampler_path, api_key)
    # 12-04: Tinker POISONS a SamplingClient that sat idle too long ("This SamplingClient is poisoned ... sampling client
    # was idle too long"): every later request 400s and a MOMO runner stops after 8 identical failures (AHC b1 gen,
    # idle since 12-01). Cache entries idle > CLIENT_IDLE_S are dropped and re-created.
    now = time.time()
    hit = _clients.get(key)
    if hit is None or now - hit[1] > CLIENT_IDLE_S:
        hit = (await _service(api_key).create_sampling_client_async(model_path=sampler_path), now)
    _clients[key] = (hit[0], now)
    return hit[0]


DROP_LOG = os.environ.get('INKLING_DROP_LOG', os.path.expanduser('~/inkling-momo/run/dropped-candidates.jsonl'))


def _record_drop(parent: dict, child_text: str, err: BaseException):
    """Append one dropped child (parent id + code hash, the child's full decoded completion, the error) to DROP_LOG."""
    import hashlib
    pcode = parent.get('code') or ''
    row = dict(at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), pid=os.getpid(), problem=_problem,
               parent_id=parent.get('id') or parent.get('state_id'), parent_value=parent.get('value'),
               parent_code_sha1=hashlib.sha1(pcode.encode()).hexdigest()[:12], error=f'{type(err).__name__}: {str(err)[:600]}',
               child_chars=len(child_text), child=child_text[-60000:])
    try:
        with open(DROP_LOG, 'a') as fh:
            fh.write(json.dumps(row) + '\n')
    except OSError:
        pass
    print(f'{row["at"]} DROPPED child of parent {row["parent_id"]} / {row["parent_code_sha1"]}: {row["error"][:160]}',
          file=sys.stderr, flush=True)


async def inkling_sample(parent_states: list[dict], sampler_path: str, api_key: str, n: int) -> list[list[tuple]]:
    if _problem is None:
        raise RuntimeError('call load_recipe("erdos" | "circuit" | "kakeya" | "ahc") first')
    from ttt_discover.tinker_utils.misc_utils import get_tokenizer
    from ttt_discover.tinker_utils.renderers import get_renderer
    from ttt_discover.tinker_utils.completers import InklingTwoPhaseTokenCompleter
    from ttt_discover.tinker_utils.state import State
    E = os.environ
    model = E['TTD_ENSEMBLE_MODELS'].split('|' if '|' in E['TTD_ENSEMBLE_MODELS'] else ':')[0]
    tok = get_tokenizer(model)
    renderer = get_renderer('tml_v0', tok)
    async def completer_for(key_name):
        client = await _sampling_client(sampler_path, key_name)
        return InklingTwoPhaseTokenCompleter(
            sampling_client=client, tokenizer=tok, phase1_max_tokens=int(E.get('TTD_M0_PHASE1_MAX_TOKENS', 65536)),
            temperature=1.0, context_window=int(E.get('TTD_M0_CONTEXT_WINDOW', E.get('CONTEXT_WINDOW', 65536))),
            min_think_tokens=int(E.get('TTD_MIN_THINK_TOKENS', 0)))

    async def _complete(key_name, ob, stop, n):
        return await (await completer_for(key_name)).sample_group(ob, stop, n)
    Env = _env_class()
    cfg = SimpleNamespace(convo_prefix=[], timeout=float(E.get('TTD_GRADE_WAIT_TIMEOUT', 172800)),
                          num_cpus_per_task=int(E.get('NUM_CPUS_PER_TASK', 2)), eval_backend=E.get('TTD_EVAL_BACKEND', 'farm'),
                          eval_timeout=int(E.get('EVAL_TIMEOUT', 1100)), log_path=E['SCIENCE_WORKER_ROOT'],
                          problem_type=E.get('TTD_PROBLEM_TYPE', ''), member_tag='inkling')

    async def one_parent(parent: dict):
        state = State.from_dict(parent)
        probe = Env(renderer, state, _Capture(), cfg)
        ob, stop = await probe.initial_observation()
        k = _pick_key(sampler_path, api_key)      # per parent: spreads one call's 8 parents over the keys
        _inflight_add(k, n)
        t0, ok = time.time(), False
        try:
            seqs = await _hold_retry(lambda: _complete(k, ob, stop, n), f"sample on key {k}")
            ok = True
        finally:
            _inflight_add(k, -n)
            # 12-05: per-group timing for slot sizing (p50/p90 per key under live load)
            print(f'{time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())} sample timing key={k} n={n} '
                  f's={time.time() - t0:.0f} ok={ok} load={sum(_global_inflight().values())}', file=sys.stderr, flush=True)

        async def grade(seq):
            cap = _Capture()
            env = Env(renderer, State.from_dict(parent), cap, cfg)
            try:
                res = await env.step(seq.tokens, 0)
            except Exception as e:  # noqa: BLE001
                if not getattr(e, 'drop_candidate', False):
                    raise
                # 12-06: a child whose grade was dropped after the infra retries ("AHC worker exited 1 without a
                # verdict") used to 500 the whole call (its 31 graded siblings resampled by MOMO). Now it comes back as a
                # dropped child, exactly as the MOMO-train shim returns it, and is recorded for diagnosis.
                _record_drop(parent, tok.decode(seq.tokens), e)
                return (None, None, None, '[dropped: grading infrastructure]', {})
            # 5th element (momo-v7gen): where the child was graded (farm / host class / CPU model), {} if unknown.
            # MOMO clients read elements 0-3 by index, so older ones are unaffected.
            m = getattr(res, 'metrics', None) or {}
            g = {k: str(m['science/' + k]) for k in ('grading_farm', 'grading_host_class', 'grading_cpu_model')
                 if m.get('science/' + k) not in (None, '')}
            s = cap.state
            if s is None:                        # invalid / unparsable / failed grade
                return (None, None, None, None, g)
            return (s.code, s.value, s.construction, s.observation, g)
        return list(await asyncio.gather(*(grade(s) for s in seqs)))

    return list(await asyncio.gather(*(one_parent(p) for p in parent_states)))


def serve(problem: str, port: int, env_txt: str | None = None, overrides: dict | None = None):
    """Tiny HTTP shim on 127.0.0.1:port: POST /sample {parent_states, sampler_path, api_key, n} -> {children: [...]}."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import threading
    load_recipe(problem, env_txt, overrides)
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()

    import concurrent.futures, select, socket, time

    class H(BaseHTTPRequestHandler):
        def _client_gone(self):
            """True once the caller closed its connection (MOMO killed or cancelled the job)."""
            try:
                readable, _, _ = select.select([self.connection], [], [], 0)
                return bool(readable) and self.connection.recv(1, socket.MSG_PEEK) == b''
            except OSError:
                return True

        def do_POST(self):
            try:
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                fut = asyncio.run_coroutine_threadsafe(
                    inkling_sample(body['parent_states'], body['sampler_path'], body['api_key'], int(body.get('n', 32))),
                    loop)
                while True:
                    try:
                        children = fut.result(timeout=10)
                        break
                    except concurrent.futures.TimeoutError:
                        if self._client_gone():
                            # Abandoned call (2026-11-27: MOMO restarts left ~15 calls sampling/grading for nobody):
                            # cancel the sampling + grading tasks so they free Tinker and grading slots.
                            fut.cancel()
                            print(f'{time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())} caller gone: cancelled a '
                                  f'{len(body["parent_states"])}x{body.get("n", 32)} call', file=sys.stderr, flush=True)
                            return
                out = json.dumps({'children': children}).encode()
                self.send_response(200)
            except Exception as e:  # noqa: BLE001
                out = json.dumps({'error': f'{type(e).__name__}: {e}'}).encode()
                # Callers (MOMO's urllib) don't read 500 bodies, so log the error here too.
                print(f'{time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())} 500: {type(e).__name__}: {str(e)[:500]}',
                      file=sys.stderr, flush=True)
                self.send_response(500)
            self.send_header('Content-Type', 'application/json'); self.end_headers(); self.wfile.write(out)

        def do_GET(self):
            # Liveness for tunnel watchers (2026-11-30): GET /health or /status -> rotation keys + samples in flight.
            if self.path.split('?')[0] in ('/health', '/status'):
                _, keys = _rotation()
                out, code = {'ok': True, 'problem': problem, 'port': port, 'keys': keys,
                             'inflight': dict(_inflight)}, 200
            else:
                out, code = {'error': 'unknown path'}, 404
            self.send_response(code)
            self.send_header('Content-Type', 'application/json'); self.end_headers()
            self.wfile.write(json.dumps(out).encode())

        def log_message(self, *a):
            pass
    class _Server(ThreadingHTTPServer):
        request_queue_size = 128     # 12-05: v8 sends one /sample per parent (bursts of 16+ connects; default backlog 5)
    _Server(('127.0.0.1', port), H).serve_forever()


if __name__ == '__main__':
    if sys.argv[1:2] == ['serve']:
        # serve PROBLEM PORT [ENV_TXT|-] [KEY=VALUE ...]
        rest = sys.argv[4:]
        env_txt = rest[0] if rest and '=' not in rest[0] and rest[0] != '-' else None
        ov = dict(a.split('=', 1) for a in rest if '=' in a)
        serve(sys.argv[2], int(sys.argv[3]), env_txt, ov)
