#!/usr/bin/env python3
"""Pick idle tvg farms for a probe model from the tvg discovery registry (rq4-local/tvg/farms.json).

Idle = name tvg-farm-<family>-..., no owner_run, state 'unleased', ok and healthy, no active requests.
mtrain-* farms (and every other non tvg-farm-* name) are never picked. Prints comma-separated ingress URLs for
probe_sample.py --farms. The registry is a snapshot: probe_sample.py re-checks /status and refuses a leased farm.

    python3 probe_farms.py --model qwen --count 2
"""
import argparse
import json
import sys
import time
from pathlib import Path

REGISTRY = Path('/scratch/gpfs/ZHUANGL/sk7524/rq4-local/tvg/farms.json')
FAMILY = {'gemma': 'gemma', 'qwen': 'qwen35', 'muse': 'muse'}
MODEL_ID = {'gemma': 'google/gemma-4-31B-it', 'qwen': 'Qwen/Qwen3.5-27B', 'muse': 'meta-models/Muse-Glimmer-30B'}


def grading_depth(farm):
    grading = farm.get('grading')
    return grading.get('queue_depth', 0) if isinstance(grading, dict) else 0


def idle_farms(registry, model):
    prefix = f'tvg-farm-{FAMILY[model]}-'
    picked = []
    for farm in registry.get('farms', []):
        name = farm.get('name') or ''
        if not name.startswith(prefix):  # excludes mtrain-farm-* and other families
            continue
        if farm.get('owner_run') or farm.get('state') != 'unleased' or not farm.get('ok'):
            continue
        if farm.get('health') not in (None, 'healthy') or farm.get('active'):
            continue
        if MODEL_ID[model] not in (farm.get('models') or [MODEL_ID[model]]):
            continue
        url = farm.get('internal_url') or farm.get('url')
        if url:
            picked.append(dict(name=name, url=url, grading_queue=grading_depth(farm)))
    # Least grading load first (open grading keeps running beside a lease), then name for stability.
    return sorted(picked, key=lambda f: (f['grading_queue'], f['name']))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--model', required=True, choices=sorted(FAMILY))
    parser.add_argument('--count', type=int, default=1)
    parser.add_argument('--registry', type=Path, default=REGISTRY)
    parser.add_argument('--list', action='store_true', help='print every idle farm with its grading queue')
    args = parser.parse_args(argv)
    registry = json.loads(args.registry.read_text())
    age = time.time() - float(registry.get('time') or 0)
    farms = idle_farms(registry, args.model)
    print(f'{len(farms)} idle {args.model} farms in {args.registry} (snapshot {age:.0f} s old)', file=sys.stderr)
    if age > 600:
        print('WARNING: registry snapshot is over 10 min old', file=sys.stderr)
    if args.list:
        for farm in farms:
            print(f'{farm["name"]}\t{farm["url"]}\tgrading_queue={farm["grading_queue"]}', file=sys.stderr)
    if len(farms) < args.count:
        print(f'only {len(farms)} idle farms (wanted {args.count})', file=sys.stderr)
    if not farms:
        return 1
    print(','.join(f['url'] for f in farms[:args.count]))
    return 0


if __name__ == '__main__':
    sys.exit(main())
