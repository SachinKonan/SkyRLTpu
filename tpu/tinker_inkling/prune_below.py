"""Delete Inkling run checkpoints from Tinker that the keep rule releases AND whose adapter is archived to GCS (ok row in
tinker-inkling-runs/adapter_archive.jsonl for that exact state path). Keep rule + global protected set: ckpt_policy.py
(user 2026-12-01, Fable-reviewed): every run keeps steps 1/12/25, 'final', its two highest steps and its last two rows;
nothing protected by any ledger, env.txt or keep-step12 file is ever deleted. Only checkpoints listed in our ledgers are
touched (shared keys hold other people's checkpoints; MOMO update checkpoints are in no ledger). Every deletion is
appended to tinker-inkling-runs/deleted_checkpoints_below.jsonl. --keep-from is accepted and ignored (old callers).
usage: prune_below.py [--dry]"""
import glob, json, os, subprocess, sys, time
R = '/scratch/gpfs/ZHUANGL/sk7524/tinker-inkling-runs'
KEEP_FROM = int(sys.argv[sys.argv.index('--keep-from') + 1]) if '--keep-from' in sys.argv else 10
dry = '--dry' in sys.argv

# User 2026-12-01 (replaces 11-30 "finished runs only"): every run, live or finished, keeps steps 1, 12, 25, 'final' and
# its TWO newest numbered steps (resume + pipelined sampling) on Tinker; any other step is deleted only after its adapter is
# archived to GCS (ARCHIVE ledger row with ok=true).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ckpt_policy  # noqa: E402  (the keep rule + global protected set, shared with archive_list.py; Fable-reviewed)
ARCHIVE = f'{R}/adapter_archive.jsonl'
archived = set()
if os.path.exists(ARCHIVE):
    for l in open(ARCHIVE):
        try:
            a = json.loads(l)
        except json.JSONDecodeError:
            continue
        if a.get('ok'):
            archived.add(a['state'])

doomed = {}                                    # tinker path -> (run, step)
cands, _protected = ckpt_policy.candidates()   # keep rule + global protected set already applied
for path, (run, step, state, _row) in cands.items():
    if state in archived:                      # the row's adapter has an ok GCS export of THIS exact state path
        doomed[path] = (run, step)


def key_env(k):
    var = 'TINKER_API_KEY' if k == '1' else f'TINKER_API_KEY_{k}'
    return subprocess.run(['bash', '-ic', f'printf %s "${var}"'], capture_output=True, text=True).stdout


import tinker
rec = open(f'{R}/deleted_checkpoints_below.jsonl', 'a')
grand = 0
for k in ('1', '2', '3', 'TAI', 'HARISH', 'JON', 'TONY', 'KARTHU', 'LINRONG', 'SHARDUL'):
    os.environ['TINKER_API_KEY'] = key_env(k)
    todo, off = [], 0
    try:
        rc = tinker.ServiceClient().create_rest_client()
        while True:
            page = rc.list_user_checkpoints(limit=100, offset=off).result().checkpoints
            todo += [(c.tinker_path, c.size_bytes or 0) for c in page if c.tinker_path in doomed]
            if len(page) < 100:
                break
            off += 100
    except Exception as e:  # noqa: BLE001  (one bad/unfunded key must not stop the others)
        print(f'key {k}: listing failed: {type(e).__name__}: {str(e)[:100]}')
        continue
    gb = sum(b for _, b in todo) / 1e9
    grand += gb
    runs = sorted({doomed[p][0] for p, _ in todo})
    print(f'key {k}: {len(todo)} checkpoints, {gb:.1f} GB; runs {runs}')
    for path, b in todo:
        if dry:
            continue
        run, step = doomed[path]
        try:
            rc.delete_checkpoint_from_tinker_path(path).result()
            rec.write(json.dumps(dict(time=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), run=run, step=step,
                                      path=path, key=k, bytes=b)) + '\n'); rec.flush()
        except Exception as e:  # noqa: BLE001
            print('FAILED', path, str(e)[:120])
print(f'{"would free" if dry else "freed"} {grand:.1f} GB (~${grand * 0.10:.0f}/month); keep-from {KEEP_FROM}')
