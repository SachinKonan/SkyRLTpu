"""Offload old MOMO-train update checkpoints from Tinker to GCS (user 2026-12-01: "offload older updates ... i think thats
fine yes"). Runs ON the shim host (w-3) over every store in $INKLING_MOMO_TRAIN_STORE (default ~/inkling-momo/momo_train).

Keep rule per store (updates.jsonl rows with 'update'): an update's state + sampler may leave Tinker only if
  * it is not one of the store's two newest updates, AND
  * the update two newer than it was written more than GRACE_H (4 h) ago: a MOMO job dispatched against an older
    sampler can run ~2.5 h, so nothing still in flight can be using it, AND
  * neither path is the store's base state/sampler (meta.json) or anything the running shim reports in /status.
Quarantine-* dirs are never read. Deletion happens only after export_batch wrote an ok row for that exact state path
and the GCS adapter size matches; the row is deleted whole (state + sampler) with the key that owns it.

usage:  momo_offload.py list                     -> 'TAG uNNNN STATE_PATH' lines to export (system python3 is enough)
        momo_offload.py delete EXPORT_OUT.jsonl  -> verify + delete (needs the tinker venv); logs to the store root"""
import glob, json, os, re, subprocess, sys, time, urllib.request
from datetime import datetime, timezone
ROOT = os.environ.get('INKLING_MOMO_TRAIN_STORE', os.path.expanduser('~/inkling-momo/momo_train'))
GRACE_H = 4.0
ARCH = os.path.join(ROOT, 'momo_offload_archive.jsonl')     # export rows (ok or not), appended by `delete`
DEL = os.path.join(ROOT, 'momo_offload_deleted.jsonl')      # one row per deleted path


def _ts(s):
    return datetime.strptime(s, '%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=timezone.utc).timestamp()


def _live_paths():
    """Every tinker:// path any running shim on this host reports (ports from the unit command lines)."""
    out = set()
    ps = subprocess.run(['ps', '-eo', 'args'], capture_output=True, text=True).stdout
    for port in set(re.findall(r'inkling_momo_train_stream\.py serve \w+ (\d+)', ps)):
        try:
            st = json.load(urllib.request.urlopen(f'http://127.0.0.1:{port}/status', timeout=20))
        except Exception:  # noqa: BLE001  (a shim that does not answer protects nothing extra; its ledger still does)
            continue
        out.update(v for v in st.values() if isinstance(v, str) and v.startswith('tinker://'))
    return out


def candidates():
    """-> {state_path: (tag, update, (state, sampler))}"""
    now, live, cands = time.time(), _live_paths(), {}
    for led in sorted(glob.glob(os.path.join(ROOT, '*', 'updates.jsonl'))):
        store = os.path.dirname(led); tag = os.path.basename(store)
        if tag.startswith('quarantine-'):
            continue
        meta = {}
        try:
            meta = json.load(open(os.path.join(store, 'meta.json')))
        except (OSError, ValueError):
            continue                                              # unknown store layout: touch nothing
        protected = {meta.get('base_state'), meta.get('base_sampler')} | live
        rows = []
        for l in open(led):
            try:
                r = json.loads(l)
            except ValueError:
                continue
            if 'update' in r and 'event' not in r and r.get('state_path') and r.get('at'):
                rows.append(r)
        by_u = {r['update']: r for r in rows}
        newest = sorted(by_u)[-2:]
        mine = {}
        for u, r in by_u.items():
            if u in newest or (u + 2) not in by_u:
                continue
            if now - _ts(by_u[u + 2]['at']) < GRACE_H * 3600:
                continue
            mine[u] = (r['state_path'], r.get('sampler_path'))
        # a path also named by any KEPT row (e.g. a skipped update re-using the previous paths) stays, and so does the
        # sampler each of the two NEWEST updates started from (12-01 11:1xZ: protecting every kept row's base chained
        # back one extra update per block; in-flight jobs on older samplers are covered by the 4 h grace)
        kept = {p for u, r in by_u.items() if u not in mine for p in (r['state_path'], r.get('sampler_path')) if p}
        kept |= {by_u[u].get('base_sampler_path') for u in newest} - {None}
        for u, paths in mine.items():
            if any(p in protected or p in kept for p in paths if p):
                continue
            cands[paths[0]] = (tag, u, paths)
    return cands


def _rows(f):
    out = []
    if os.path.exists(f):
        for l in open(f):
            try:
                out.append(json.loads(l))
            except ValueError:
                pass
    return out


if sys.argv[1] == 'list':
    gone = {r['path'] for r in _rows(DEL)}
    done = {r['state'] for r in _rows(ARCH) if r.get('ok')}
    for st, (tag, u, _p) in sorted(candidates().items(), key=lambda kv: (kv[1][0], kv[1][1])):
        if st not in gone and st not in done:
            print(tag, f'u{u:04d}', st)
    sys.exit()

# delete EXPORT_OUT
import tinker
exports = _rows(sys.argv[2])
with open(ARCH, 'a') as a:
    for r in exports:
        a.write(json.dumps(r) + '\n')
ok_state = {r['state']: r for r in _rows(ARCH) if r.get('ok')}
cands = candidates()                                              # re-checked now, not at list time
keys = {os.path.basename(f): open(f).read().strip() for f in glob.glob(os.path.expanduser('~/.tinker_keys/*'))}
owner, rcs = {}, {}
want = {st.split('//')[1].split(':')[0] for st in cands if st in ok_state}
for k, v in sorted(keys.items()):
    if not want - set(owner):
        break
    try:
        rc = tinker.ServiceClient(api_key=v).create_rest_client(); off = 0
        while True:
            page = rc.list_user_checkpoints(limit=100, offset=off).result().checkpoints
            for c in page:
                uu = c.tinker_path.split('//')[1].split(':')[0]
                if uu in want:
                    owner.setdefault(uu, k); rcs[k] = rc
            if len(page) < 100:
                break
            off += 100
    except Exception as e:  # noqa: BLE001
        print(f'key {k}: listing failed {type(e).__name__}', flush=True)
gone = {r['path'] for r in _rows(DEL)}
with open(DEL, 'a') as d:
    for st, (tag, u, paths) in sorted(cands.items(), key=lambda kv: (kv[1][0], kv[1][1])):
        a = ok_state.get(st)
        if not a or all(p in gone for p in paths if p):
            continue                                              # not exported yet, or already deleted earlier
        g = subprocess.run(['gcloud', 'storage', 'ls', '-l', f"{a['dest']}/adapter_model.safetensors"], capture_output=True, text=True)
        size = int(g.stdout.split()[0]) if g.returncode == 0 and g.stdout.strip() else None
        if not size or size < 1e8 or ('bytes' in a and not 0 <= a['bytes'] - size < 1_000_000):
            print('SKIP (GCS size)', tag, u, size, flush=True); continue
        k = owner.get(st.split('//')[1].split(':')[0])
        if not k:
            print('SKIP (no owner)', tag, u, flush=True); continue
        for p in paths:
            if not p:
                continue
            try:
                rcs[k].delete_checkpoint_from_tinker_path(p).result()
                d.write(json.dumps(dict(path=p, tag=tag, update=u, key=k, archived=a['dest'], gcs_bytes=size,
                                        at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))) + '\n'); d.flush()
                print('deleted', tag, u, p.split('/')[-2], 'key', k, flush=True)
            except Exception as e:  # noqa: BLE001
                print('FAILED', tag, u, p, f'{type(e).__name__}: {str(e)[:120]}', flush=True)
