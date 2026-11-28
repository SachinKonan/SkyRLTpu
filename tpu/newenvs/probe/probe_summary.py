#!/usr/bin/env python3
"""Summarize probe JSONL files; write <problem>/<stem>_meta.json per file (which farm served which group).

    python3 probe_summary.py ahc024 [qwen="note" qwen.cppcue="note" ...]

Only the probe's own files (gemma|qwen|muse[.cppcue].jsonl) are read and only their *_meta.json written. Inkling's
files belong to train-ink and are never touched; a meta file this script did not write is never overwritten.
"""
import collections
import json
import os
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REGISTRY = Path('/scratch/gpfs/ZHUANGL/sk7524/rq4-local/tvg/farms.json')
WRITER = 'probe_summary.py (generation probe)'
STEMS = ('gemma', 'qwen', 'muse', 'gemma.cppcue', 'qwen.cppcue', 'muse.cppcue')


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
               cue=rows[0].get('cue', 'python') if rows else None,
               sampling=rows[0]['sampling'] if rows else None, groups={})
    for g, rs in sorted(groups.items()):
        t = rs[0]['timings']
        out['groups'][g] = dict(rows=len(rs), farm=rs[0]['farm'], farm_name=names.get(rs[0]['farm']),
                                request_id=rs[0]['request_id'], wall_seconds=t.get('wall_seconds'),
                                queued_seconds=t.get('queued_seconds'), running_seconds=t.get('running_seconds'),
                                served_by=rs[0].get('served_by'),
                                median_completion_tokens=statistics.median(r['completion_tokens'] for r in rs))
    return out


def write_own(path, data):
    """Write path only if it is absent or was written by this script."""
    if path.exists():
        try:
            owner = json.loads(path.read_text()).get('writer')
        except Exception:
            owner = None
        if owner != WRITER:
            raise SystemExit(f'refusing to overwrite {path}: not written by {WRITER}')
    tmp = path.with_name(path.name + '.probe-tmp')
    tmp.write_text(json.dumps(data, indent=1) + '\n')
    os.replace(tmp, path)


def main():
    problem = sys.argv[1]
    notes = dict(a.split('=', 1) for a in sys.argv[2:] if '=' in a)
    names = farm_names()
    for stem in STEMS:
        path = HERE / problem / f'{stem}.jsonl'
        if not path.exists():
            continue
        s = summarize(path, names)
        meta_path = HERE / problem / f'{stem}_meta.json'
        old = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        note = notes.get(stem) or old.get('note')
        if note:
            s['note'] = note
        s.update(writer=WRITER, problem=problem, model=stem.split('.')[0], variant=stem)
        write_own(meta_path, s)
        walls = ', '.join(f'g{g} {v["wall_seconds"] / 60:.1f} min on {v["farm_name"] or v["farm"]}'
                          for g, v in s['groups'].items())
        print(f'{problem}/{stem}: {s["rows"]} rows; finish {s["finish_reason"]}; forced </think> '
              f'{s["forced_think_end"]}; context ceiling {s["hit_context_ceiling"]}; median completion '
              f'{s["median_completion_tokens"]:.0f} tok (prompt {s["prompt_tokens"]}); {walls}'
              + (f' [{s["note"]}]' if s.get('note') else ''))


if __name__ == '__main__':
    main()
