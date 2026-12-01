"""List 'RUN STEP STATE_PATH' for every checkpoint row the keep rule releases (ckpt_policy.py, user 2026-12-01,
Fable-reviewed: every run keeps steps 1/12/25, 'final', its two highest steps and its last two rows; nothing protected
by any ledger, env.txt or keep-step12 file), that is not already deleted and not already archived ok."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ckpt_policy  # noqa: E402
R = ckpt_policy.R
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
            elif 'not found' in a.get('error', '').lower():
                gone.add(a['state'])   # already deleted from Tinker (pre-archive keep-from-10 prunes, 11-29): don't retry
        except Exception:  # noqa: BLE001
            pass
cands, _ = ckpt_policy.candidates()
out = sorted({(run, f'{step:06d}', state) for run, step, state, _row in cands.values()
              if state and state in cands and state not in gone and state not in done})
for o in out:
    print(*o)
print(len(out), 'to archive from', len({o[0] for o in out}), 'runs', file=sys.stderr)
