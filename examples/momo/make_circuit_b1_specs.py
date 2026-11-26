"""Write the gen-host MOMO specs for circuit block 1 (seeds 1, 2, 5; Gemma + Qwen3.5 farm adapters).
Paths per train-faster (2026-11-26): R=/home/gcpuser/.cache/tvg-gen on the new client host (9la0 h00).
usage: python make_circuit_b1_specs.py OUT_DIR [--local]   (--local: della tree/tar copies, for --validate-only --static)"""
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
local = '--local' in sys.argv
R = '/home/gcpuser/.cache/tvg-gen'
D = '/scratch/gpfs/ZHUANGL/sk7524/rq4-local/tvg'
SEEDS = (1, 2, 5)
MODELS = {'gemma': 'gemma', 'qwen35': 'qwen'}     # file tag -> writer/model tag (snapshot 'origin')


def tree(m, s):
    return (f'{D}/momo/trees' if local else f'{R}/momo/trees') + f'/circuit-{m}-s{s}-t12.json'


def tar(m, s):
    if not local:
        return f'{R}/adapters/circuit-{m}-s{s}-a12.tar'
    return f'{D}/xadapter/adapters/circuit-{m}-s{s}-a12.tar' if s == 5 else f'{D}/freeze/adapters/circuit-{m}-s{s}-a12.tar'


def run(m, s):
    return f'{R}/runs/momo-ing-circuit-{m}-s{s}/runs/momo-ing-circuit-{m}-s{s}'


def spec(name, jobs):
    return {
        'block': name, 'problem': 'circuit', 'out_dir': f'{R}/momo/out/{name}',
        'budget': {'jobs': jobs, 'parents_per_job': 8, 'children': 32},
        'pending_cap': 1, 'seed': 0, 'eps': 0.001,
        # home_prior: own better-than-parent rate (best child beats parent by > 4e-3 cost) in the block's exploration
        # steps 10-12, from rq4-local/rebut/analysis/momo_replay (block_priors); eps = that floor on the value scale
        'selection': {'rule': 'table', 'home_prior': {'gemma': 0.226, 'qwen': 0.164}, 'rho': 0.5, 'k_own': 20, 'k_off': 8},
        'max_outstanding': 8, 'checkpoint_every': 2 if jobs < 10 else 4, 'max_failures': 50,
        'trees': [{'tree_id': f'circuit-{m}-s{s}', 'owner': t, 'path': tree(m, s)} for m, t in MODELS.items() for s in SEEDS],
        'models': {t: {'kind': 'farm', 'slots': 4, 'client_env': f'{run(m, 1)}/ingress-client-env.json'}
                   for m, t in MODELS.items()},
        'adapters': [{'name': f'circuit-{m}-s{s}-a12', 'model': t, 'tar': tar(m, s),
                      'ingress_ready': f'{run(m, s)}/ingress-ready.json'} for m, t in MODELS.items() for s in SEEDS],
    }


out.mkdir(parents=True, exist_ok=True)
for name, jobs in (('circuit-b1-smoke', 6), ('circuit-b1', 78)):
    p = out / f'{name}{"-local" if local else ""}.json'
    p.write_text(json.dumps(spec(name, jobs), indent=1) + '\n')
    print(p)
