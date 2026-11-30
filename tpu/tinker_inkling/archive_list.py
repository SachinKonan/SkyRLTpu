"""List 'RUN STEP STATE_PATH' for every step adapter of FINISHED runs (ledger has 'final') that the user's policy will
prune (not step 1/12/25/last/final), not already deleted, not already archived ok. Skips aborted / KEEP_ALL runs."""
import glob, json, os, sys
R = '/scratch/gpfs/ZHUANGL/sk7524/tinker-inkling-runs'
gone = set()
for f in (f'{R}/deleted_checkpoints_below.jsonl', f'{R}/deleted_checkpoints.jsonl'):
    if os.path.exists(f):
        for l in open(f):
            try:
                gone.add(json.loads(l)['path'])
            except Exception:  # noqa: BLE001
                pass
done = set()
if os.path.exists(f'{R}/adapter_archive.jsonl'):
    for l in open(f'{R}/adapter_archive.jsonl'):
        try:
            a = json.loads(l)
            if a.get('ok'):
                done.add(a['state'])
        except Exception:  # noqa: BLE001
            pass
out = []
for f in sorted(glob.glob(f'{R}/*/tinker_log/*/member_*/checkpoints.jsonl')):
    run = f[len(R) + 1:].split('/')[0]
    if '.aborted-' in run or os.path.exists(f'{R}/{run}/KEEP_ALL_CHECKPOINTS'):
        continue
    rows = [json.loads(l) for l in open(f) if l.strip()]
    if not any(r.get('name') == 'final' for r in rows):
        continue
    steps = sorted({int(r['name']) for r in rows if str(r.get('name', '')).isdigit()})
    keep = {1, 12, 25} | set(steps[-1:])
    for r in rows:
        n = str(r.get('name', ''))
        sp = r.get('state_path')
        if n.isdigit() and int(n) not in keep and sp and sp not in gone and sp not in done:
            out.append((run, n, sp))
for o in out:
    print(*o)
print(len(out), 'to archive from', len({o[0] for o in out}), 'runs', file=sys.stderr)
