#!/usr/bin/env python3
"""Summarize probe JSONL files and write a sidecar meta.json per problem (which farm served which group).

    python3 probe_summary.py ahc024 [--farm-names] [--note model=text]
"""
import collections
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REGISTRY = Path('/scratch/gpfs/ZHUANGL/sk7524/rq4-local/tvg/farms.json')


def farm_names():
    try:
        reg = json.loads(REGISTRY.read_text())
        return {(f.get('internal_url') or f.get('url')): f['name'] for f in reg.get('farms', [])}
    except Exception:
        return {}


def summarize(path, names):
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r['group']].append(r)
    toks = [r['completion_tokens'] for r in rows]
    out = dict(file=str(path), rows=len(rows),
               finish_reason=dict(collections.Counter(str(r['finish_reason']) for r in rows)),
               forced_think_end=sum(r['forced_think_end'] for r in rows),
               hit_context_ceiling=sum(r['hit_context_ceiling'] for r in rows),
               median_completion_tokens=statistics.median(toks) if toks else None,
               prompt_tokens=rows[0]['prompt_tokens'] if rows else None,
               sampling=rows[0]['sampling'] if rows else None, groups={})
    for g, rs in sorted(groups.items()):
        t = rs[0]['timings']
        out['groups'][g] = dict(rows=len(rs), farm=rs[0]['farm'], farm_name=names.get(rs[0]['farm']),
                                request_id=rs[0]['request_id'], wall_seconds=t.get('wall_seconds'),
                                queued_seconds=t.get('queued_seconds'), running_seconds=t.get('running_seconds'),
                                served_by=rs[0].get('served_by'),
                                median_completion_tokens=statistics.median(r['completion_tokens'] for r in rs))
    return out


def main():
    problem = sys.argv[1]
    notes = dict(a.split('=', 1) for a in sys.argv[2:] if '=' in a)
    names = farm_names()
    meta = {}
    for model in ('gemma', 'qwen', 'muse'):
        path = HERE / problem / f'{model}.jsonl'
        if path.exists():
            meta[model] = summarize(path, names)
            if model in notes:
                meta[model]['note'] = notes[model]
    meta_path = HERE / problem / 'meta.json'
    old = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    for model, s in old.items():
        if model in meta and 'note' in s and 'note' not in meta[model]:
            meta[model]['note'] = s['note']
    meta_path.write_text(json.dumps(meta, indent=1) + '\n')
    for model, s in meta.items():
        walls = ', '.join(f'g{g} {v["wall_seconds"] / 60:.1f} min on {v["farm_name"] or v["farm"]}'
                          for g, v in s['groups'].items())
        print(f'{problem}/{model}: {s["rows"]} rows; finish {s["finish_reason"]}; forced </think> '
              f'{s["forced_think_end"]}; context ceiling {s["hit_context_ceiling"]}; median completion '
              f'{s["median_completion_tokens"]:.0f} tok (prompt {s["prompt_tokens"]}); {walls}'
              + (f' [{s["note"]}]' if s.get('note') else ''))


if __name__ == '__main__':
    main()
