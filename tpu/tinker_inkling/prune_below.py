"""Prune our Tinker checkpoints below a step (user 2026-11-29: "keep all past step 10"; 2026-11-30: only finished runs, keep 1/12/25 + final, any other step only after its GCS archive row; --keep-from no longer applies to finished runs). For every run in
tinker-inkling-runs with a checkpoint ledger, delete the weights + sampler_weights saved for numbered steps < KEEP_FROM,
but ALWAYS keep 'final' and the run's two newest numbered steps (resume safety for live runs). Only checkpoints listed
in one of our ledgers are touched (shared keys hold other people's checkpoints; MOMO update checkpoints are not in any
ledger). Every deletion is appended to tinker-inkling-runs/deleted_checkpoints_below.jsonl.
usage: prune_below.py [--keep-from 10] [--dry]"""
import glob, json, os, subprocess, sys, time
R = '/scratch/gpfs/ZHUANGL/sk7524/tinker-inkling-runs'
KEEP_FROM = int(sys.argv[sys.argv.index('--keep-from') + 1]) if '--keep-from' in sys.argv else 10
dry = '--dry' in sys.argv

# User 2026-11-30: never delete anything of a run that is still training; once it is done, keep steps 1, 12, 25 + final
# on Tinker, and delete other steps only after their adapter is archived to GCS (ARCHIVE ledger row with ok=true).
KEEP_STEPS = {1, 12, 25}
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
for f in glob.glob(f'{R}/*/tinker_log/*/member_*/checkpoints.jsonl'):
    run = f[len(R) + 1:].split('/')[0]
    # Never prune runs kept as data (user 2026-11-29 "keep the old data"): moved-aside runs and KEEP_ALL_CHECKPOINTS.
    if '.aborted-' in run or os.path.exists(f'{R}/{run}/KEEP_ALL_CHECKPOINTS'):
        continue
    rows = []
    for l in open(f):
        try:
            rows.append(json.loads(l))
        except json.JSONDecodeError:
            pass
    if not any(r.get('name') == 'final' for r in rows):
        continue                               # still training (or never finished): touch nothing
    steps = sorted({int(r['name']) for r in rows if str(r.get('name', '')).isdigit()})
    protect = set(steps[-1:]) | KEEP_STEPS        # finished run: keep 1, 12, 25 (+ last numbered) and 'final'
    for r in rows:
        name = str(r.get('name', ''))
        if not name.isdigit() or int(name) in protect:
            continue
        if r.get('state_path') not in archived:
            continue                               # not archived to GCS yet
        for kind in ('state_path', 'sampler_path'):
            if r.get(kind):
                doomed[r[kind]] = (run, int(name))


def key_env(k):
    var = 'TINKER_API_KEY' if k == '1' else f'TINKER_API_KEY_{k}'
    return subprocess.run(['bash', '-ic', f'printf %s "${var}"'], capture_output=True, text=True).stdout


import tinker
rec = open(f'{R}/deleted_checkpoints_below.jsonl', 'a')
grand = 0
for k in ('1', '2', '3', 'TAI', 'HARISH', 'JON', 'TONY', 'KARTHU', 'LINRONG'):
    os.environ['TINKER_API_KEY'] = key_env(k)
    rc = tinker.ServiceClient().create_rest_client()
    todo, off = [], 0
    while True:
        page = rc.list_user_checkpoints(limit=100, offset=off).result().checkpoints
        todo += [(c.tinker_path, c.size_bytes or 0) for c in page if c.tinker_path in doomed]
        if len(page) < 100:
            break
        off += 100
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
