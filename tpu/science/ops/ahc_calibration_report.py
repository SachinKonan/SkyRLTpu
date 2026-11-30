"""Summarize AHC calibration grades: local vs recorded score, per-case time, noise, TLE census."""
import json, statistics, sys
from collections import defaultdict
from pathlib import Path

B = Path(sys.argv[1]); tags = sys.argv[2:]  # B/calib/programs/index.json, B/runs/<tag>/<prog>-<suite>-<rep>/verdict.json
index = {r['file'][:-4]: r for r in json.loads((B / 'calib/programs/index.json').read_text())}
groups = defaultdict(list)
for tag in tags:
    for verdict in sorted((B / 'runs' / tag).glob('*/verdict.json')):
        name = verdict.parent.name
        prog, suite, rep = name.rsplit('-', 2)
        groups[(prog, suite)].append(json.loads(verdict.read_text()))
print('| program | suite | reps | status | mean/case (reps) | total | recorded | delta | cpu p50/p90/max s | cases cpu>1.95 | ALE-rule TLE cases | wall overruns (reruns) | ours TLE |')
print('|---|---|---|---|---|---|---|---|---|---|---|---|---|')
census = dict(cases=0, ale=0, ours=0, overruns=0)
for (prog, suite), grades in sorted(groups.items()):
    means, statuses, cpu, over, ale_cases, ours, near = [], [], [], 0, 0, 0, 0
    for g in grades:
        c = g['metrics']['contract']
        rows = c['log_only']['cases']
        events = c['log_only'].get('wall_overrun_cases', [])
        statuses.append(c['status'])
        ok = [r for r in rows if r['status'] == 'ok']
        if len(ok) == len(rows) == 150:
            means.append(sum(r['score'] for r in rows) / 150)
        cpu += [r['cpu_s'] for r in rows]
        near += sum(r['cpu_s'] > 1.95 for r in rows)
        over += len(events)
        ale = {e['case'] for e in events if e.get('rerun', 0) == 0} | {r['case'] for r in rows if r['status'] == 'timeout'
                                                                       or max(r['cpu_s'], r['wall_s']) > 2.0}
        ale_cases += len(ale)
        ours += sum(r['status'] == 'timeout' for r in rows)
        census['cases'] += len(rows); census['ale'] += len(ale); census['ours'] += sum(r['status'] == 'timeout' for r in rows)
        census['overruns'] += len(events)
    rec = index.get(prog, {})
    recorded = rec.get('score') if suite == 'private' else None
    mean = statistics.mean(means) if means else None
    total = round(mean * 150) if mean else None
    delta = f'{100 * (total / recorded - 1):+.2f}%' if total and recorded else ''
    q = statistics.quantiles(cpu, n=10) if len(cpu) > 10 else [0] * 9
    spread = (f"{mean:.1f} (" + ', '.join(f'{m:.1f}' for m in means) + ')') if means else '-'
    print(f"| {prog.replace('ahc024__', '')} | {suite} | {len(grades)} | {'/'.join(sorted(set(statuses)))} | {spread} | "
          f"{total or '-'} | {recorded if recorded is not None else ''} {rec.get('judge', '') if suite == 'private' else ''} | {delta} | "
          f"{statistics.median(cpu):.2f}/{q[8]:.2f}/{max(cpu):.2f} | {near} | {ale_cases} | {over} | {ours} |")
print()
print(json.dumps(census))
