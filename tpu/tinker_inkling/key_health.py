"""Key-health daemon for the Inkling MOMO shims on w-3 (user 2026-12-01: "we should be rotating through everyone's keys").

Every INTERVAL s: 1-token sample of a published adapter on EVERY key in ~/.tinker_keys (parallel, PROBE_LIMIT s each),
write ops/key_health.json, then rewrite the sampling rotation ('keys') of every LIVE shim/sampler process (found via the
INKLING_PUBLISHED_ADAPTERS env of running inkling_momo_train_stream.py / inkling_sample.py processes) to ONE shared list:
    healthy keys  -  every live MOMO trainer's key (--key of each train shim)  -  RUN keys (ops/key_pool.json "run_keys":
    keys whose own Inkling run trains + samples there, so MOMO never starves it).
Shims read the rotation file on every pick, so this needs no restart. Fail-safe: if the shared list would be empty, the
files are left unchanged. A key drops out after one failed/slow probe and comes back after one good one.
Keys are read from ~/.tinker_keys in-process; nothing secret is printed or written. usage: key_health.py [--once]"""
import glob, json, os, re, subprocess, sys, threading, time
OPS = os.path.expanduser('~/inkling-momo/ops')
POOL = os.path.join(OPS, 'key_pool.json')          # {"run_keys": {"KARTHU": "JS s2", "3": "AHC s5"}, "exclude": []}
HEALTH = os.path.join(OPS, 'key_health.json')
INTERVAL, PROBE_LIMIT, SLOW_S = 300, 90, 60
PROBE_ADAPTER = 'tinker://307a1783-ac19-5274-941a-308a43108638:train:0/sampler_weights/000012'   # Erdős s5 step 12 (published)


def _keys():
    return sorted(os.path.basename(f) for f in glob.glob(os.path.expanduser('~/.tinker_keys/*'))
                  if re.fullmatch(r'[A-Za-z0-9_]+', os.path.basename(f)))


def probe(keys):
    import tinker
    from tinker import types
    from ttt_discover.tinker_utils.misc_utils import get_tokenizer
    ids = get_tokenizer('thinkingmachines/Inkling-2-Mini').encode('Count from one to ten: one, two,')
    res = {}

    def one(k):
        t = time.time()
        try:
            sc = tinker.ServiceClient(api_key=open(os.path.expanduser(f'~/.tinker_keys/{k}')).read().strip())
            sc.create_sampling_client(model_path=PROBE_ADAPTER).sample(
                prompt=types.ModelInput.from_ints(ids), num_samples=1,
                sampling_params=types.SamplingParams(max_tokens=1, temperature=0.0)).result()
            res[k] = round(time.time() - t, 1)
        except Exception as e:  # noqa: BLE001
            res[k] = f'ERR {type(e).__name__}'
    ths = [threading.Thread(target=one, args=(k,), daemon=True) for k in keys]
    [t.start() for t in ths]
    end = time.time() + PROBE_LIMIT
    for t in ths:
        t.join(max(0, end - time.time()))
    return {k: res.get(k, 'TIMEOUT') for k in keys}


def live_units():
    """[(rotation_file, trainer_key or None, label)] for every running shim/sampler process."""
    out = []
    for pid in os.listdir('/proc'):
        if not pid.isdigit():
            continue
        try:
            cmd = open(f'/proc/{pid}/cmdline', 'rb').read().split(b'\0')
            if not any(b'inkling_momo_train_stream.py' in c or b'inkling_sample.py' in c for c in cmd) or b'serve' not in cmd:
                continue
            env = dict(l.split('=', 1) for l in open(f'/proc/{pid}/environ', 'rb').read().decode(errors='ignore').split('\0') if '=' in l)
        except OSError:
            continue
        rf = env.get('INKLING_PUBLISHED_ADAPTERS')
        if not rf:
            continue
        args = [c.decode(errors='ignore') for c in cmd]
        tk = args[args.index('--key') + 1] if '--key' in args else None
        out.append((rf, tk, os.path.basename(rf)))
    return out


def cycle():
    keys = _keys()
    pool = json.load(open(POOL)) if os.path.exists(POOL) else {}
    run_keys = set(pool.get('run_keys', {})) | set(pool.get('exclude', []))
    r = probe(keys)
    healthy = sorted(k for k, v in r.items() if isinstance(v, float) and v <= SLOW_S)
    units = live_units()
    trainers = {tk for _, tk, _ in units if tk}
    # trainers that failed over hold a claim on their CURRENT key (inkling_momo_train_stream.py); --key may be stale
    claim_dir = os.environ.get('INKLING_TRAIN_CLAIM_DIR', '/dev/shm/inkling-trainer-claims')
    for k in (os.listdir(claim_dir) if os.path.isdir(claim_dir) else []):
        if k.startswith('.') or '.tmp' in k:
            continue
        try:
            txt = open(os.path.join(claim_dir, k)).read().strip()
            d = json.loads(txt)
            d = d if isinstance(d, dict) else {'pid': int(d)}
        except (OSError, ValueError):
            continue
        if d.get('tombstone') is not None or not d.get('pid'):
            continue                                   # a stalled-and-left key, not a live trainer
        try:
            os.kill(int(d['pid']), 0)
            trainers.add(k)
        except PermissionError:
            trainers.add(k)                            # exists, owned by another user: alive
        except (OSError, ValueError):
            pass
    shared = [k for k in healthy if k not in trainers and k not in run_keys]
    # Protected partitions (user 2026-12-01: new work must never take a live run's sampling keys). key_pool.json
    # "partitions": {name: {"tags": [rotation tags, e.g. "ahc-b2-mtrain5"], "keys": [...]}}. A shim whose tag is in a
    # partition samples only on that partition's keys (healthy, minus trainers/run keys); every other shim samples only
    # outside ALL partitions. Without "partitions" this is the old single shared list.
    parts = pool.get('partitions', {})
    fenced = {k for p in parts.values() for k in p.get('keys', [])}
    # Option (b) (user 2026-12-01 ~22Z): a partition with "share_with_new": true also lends its keys to NEW work, with
    # priority to the live blocks: new work gets a lent key only while its last 2 probes were both <= SHARE_FAST_S
    # (drops out first when it slows; back after 2 good probes); live blocks keep it until it actually times out.
    # New shims also cap themselves per key (INKLING_KEY_INFLIGHT_CAP ~200, set in their unit env).
    SHARE_FAST_S = float(pool.get('share_fast_s', 20))
    prev = {}
    try:
        prev = json.load(open(HEALTH)).get('history', {})
    except (OSError, ValueError):
        pass
    history = {k: (prev.get(k, []) + [r[k] if isinstance(r[k], float) else None])[-3:] for k in r}
    lendable = {k for p in parts.values() if p.get('share_with_new') for k in p.get('keys', [])
                if len(history.get(k, [])) >= 2 and all(v is not None and v <= SHARE_FAST_S for v in history[k][-2:])}

    # Explicit per-tag sampling grants (user 2026-12-02: the primary key 1 may also sample for the Erdős MOMO-train blocks
    # b3/b2 even though it trains there): key_pool.json "extra_sampling": {tag: [keys]}, added while healthy, regardless
    # of trainer / run-key / partition status. Nothing else ever samples on them through this path.
    extra = pool.get('extra_sampling', {})

    # 12-03: a sampler saved from a PAID-base run is billed to the org that SAMPLES it; free-tier orgs get 402 "Access is
    # blocked due to billing status" (and would be charged otherwise). Tags whose shims serve paid-base samplers sample
    # ONLY on the paid keys, whatever the probes say: key_pool.json "paid_keys": [...], "paid_only_sampling": [tags].
    paid_keys = list(pool.get('paid_keys', []))
    paid_only = set(pool.get('paid_only_sampling', []))

    def target(rf):
        tag = os.path.basename(rf)[len('published_adapters-'):].rsplit('.json', 1)[0]
        if tag in paid_only and paid_keys:
            return paid_keys
        add = [k for k in extra.get(tag, []) if k in healthy]
        for p in parts.values():
            if tag in p.get('tags', []):
                base = [k for k in shared if k in p.get('keys', [])]
                return base + [k for k in add if k not in base]
        base = [k for k in shared if k not in fenced or k in lendable]
        return base + [k for k in add if k not in base]
    ts = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    json.dump(dict(at=ts, probe_s=r, healthy=healthy, trainers=sorted(trainers), run_keys=sorted(run_keys), shared=shared,
                   partitions=parts, lendable=sorted(lendable), history=history), open(HEALTH + '.tmp', 'w'), indent=1)
    os.replace(HEALTH + '.tmp', HEALTH)
    changed = []
    for rf in sorted({u[0] for u in units}):
        want = target(rf)
        if not want:
            continue                                   # fail-safe: never empty a rotation; keep what it has
        try:
            d = json.load(open(rf))
        except (OSError, ValueError):
            continue
        if d.get('keys') != want:
            old = d.get('keys'); d['keys'] = want
            d['note_keys'] = (d.get('note_keys', '') + f' | {ts} key_health: {old} -> {want}')[-4000:]
            json.dump(d, open(rf + '.tmp', 'w'), indent=1); os.replace(rf + '.tmp', rf)
            changed.append(f'{os.path.basename(rf)}={want}')
    print(f'{ts} probe {r} | trainers {sorted(trainers)} run_keys {sorted(run_keys)} | shared {shared or "EMPTY"}'
          f' | partitions {sorted(parts) or "none"} lendable {sorted(lendable)} | rewrote {changed or "none"}', flush=True)
    return r


if __name__ == '__main__':
    all_err = 0
    while True:
        try:
            r = cycle()
            # 12-03: the process's Tinker auth wedged ("JWT refresh failed ... Connection error") and EVERY probe returned
            # 'ERR ...' for an hour while Tinker itself was fine; rotations froze on dead keys. Two all-ERR cycles in a row
            # -> exit; systemd (Restart=always) starts a fresh process with fresh clients.
            all_err = all_err + 1 if r and all(str(v).startswith('ERR') for v in r.values()) else 0
            if all_err >= 2:
                print(time.strftime('%H:%M:%SZ', time.gmtime()), 'every key ERR twice in a row: exiting for a fresh '
                      'process (systemd restarts it)', flush=True)
                os._exit(3)
        except Exception as e:  # noqa: BLE001
            print(time.strftime('%H:%M:%SZ', time.gmtime()), 'cycle failed', type(e).__name__, str(e)[:200], flush=True)
        if '--once' in sys.argv:
            os._exit(0)
        time.sleep(INTERVAL)
