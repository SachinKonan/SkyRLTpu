"""Which Inkling run checkpoints may leave Tinker (user 2026-12-01; Fable-reviewed). Shared by archive_list.py (what to
export to GCS) and prune_below.py (what to delete after an ok export), so both always apply the same rule.

Per ledger (tinker-inkling-runs/<run>/tinker_log/*/member_*/checkpoints.jsonl) KEEP: steps 1, 12, 25, 'final', the two
highest step numbers, and the last two rows by position (a restart loads the last row: misc_utils get_last_checkpoint).
Everything else is a candidate. A path is never a candidate if it is protected ANYWHERE: by any ledger's keep set
(including .aborted-* and KEEP_ALL_CHECKPOINTS runs, whose own steps are never candidates either), or by any tinker://
path written in a run's env.txt or keep-step12/*.json (frozen-fork samplers, pinned states)."""
import glob, json, os, re

R = '/scratch/gpfs/ZHUANGL/sk7524/tinker-inkling-runs'
KEEP_STEPS = {1, 12, 25}
_TINKER = re.compile(r'tinker://[A-Za-z0-9_\-]+:train:\d+/[A-Za-z_]+/[A-Za-z0-9_\-]+')


def _rows(f):
    out = []
    for l in open(f):
        try:
            out.append(json.loads(l))
        except json.JSONDecodeError:
            pass                                   # half-synced mirror line: ignore (append-only ledger)
    return out


def _paths(r):
    return [r[k] for k in ('state_path', 'sampler_path') if r.get(k)]


def candidates():
    """-> (doomed: {tinker_path: (run, step)}, protected: set of paths). doomed already excludes protected."""
    protected, doomed = set(), {}
    for f in sorted(glob.glob(f'{R}/*/tinker_log/*/member_*/checkpoints.jsonl')):
        run = f[len(R) + 1:].split('/')[0]
        rows = _rows(f)
        numbered = sorted({int(r['name']) for r in rows if str(r.get('name', '')).isdigit()})
        keep = KEEP_STEPS | set(numbered[-2:])
        with_state = [r for r in rows if r.get('state_path')]
        for r in with_state[-2:]:                  # last two rows by position (what a restart would load)
            protected.update(_paths(r))
        frozen = '.aborted-' in run or os.path.exists(f'{R}/{run}/KEEP_ALL_CHECKPOINTS')
        for r in rows:
            n = str(r.get('name', ''))
            if frozen or not n.isdigit() or int(n) in keep:
                protected.update(_paths(r))
            else:
                for p in _paths(r):
                    doomed.setdefault(p, (run, int(n), r.get('state_path'), tuple(_paths(r))))
    for f in glob.glob(f'{R}/*/env.txt') + glob.glob(f'{R}/*/keep-step12/*.json'):
        try:
            protected.update(_TINKER.findall(open(f, errors='ignore').read()))
        except OSError:
            pass
    # A row leaves only as a whole: if its state OR its sampler is protected anywhere, both stay.
    # value = (run, step, state_path of that row, all paths of that row)
    return {p: v for p, v in doomed.items() if not any(q in protected for q in v[3])}, protected
