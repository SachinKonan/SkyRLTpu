"""Write the 3-model MOMO block specs (proposal v7 block design; user go 2026-11-26).

Blocks (seed triples): B1 {1,2,5}, B2 {3,4,5}, B3 {2,4,5}
  circuit: Gemma + Qwen3.5 (farms) + Inkling-2-Mini (Tinker shim :8791), same triple for every model
  erdos:   Muse (farms, triple) + Qwen3.5 (farms: B1 {s3v2,s6,s10}, B2 {s6,rl28k-s1,rl28k-s2}, B3 {s3v2,s10,rl28k-s1})
           + Inkling-2-Mini (shim :8790, triple)
Gen-host layout (R=/home/gcpuser/.cache/tvg-gen, as circuit-b1): trees $R/momo/trees/<problem>-<file tag>-<seed>-t12.json,
adapter tars $R/adapters/<problem>-<file tag>-<seed>-a12.tar, ingress runs momo-ing-<problem>-<file tag>-<seed>.
home_prior: from rq4-local/rebut/analysis/momo_replay/home_priors.py (out/home_priors.json): each model's own win rate
in its exploration steps 10-12 over the block's seeds, on the value scale with the same eps as the spec.
Erdos farm models are pinned to eval_timeout 1100 (Qwen s10's own runs used 1300) and take their client env from a
non-s10 ingress.
usage: python make_block_specs.py OUT_DIR PRIORS_JSON [--local] [--smoke-jobs N]
  --local: della paths for trees (for --validate-only --static); adapters/ingress files are gen-host paths either way.
"""
import argparse
import json
from pathlib import Path

R = '/home/gcpuser/.cache/tvg-gen'
TVG = '/scratch/gpfs/ZHUANGL/sk7524/rq4-local/tvg'
INK = '/scratch/gpfs/ZHUANGL/sk7524/tinker-inkling-runs'
TRIPLES = {'B1': (1, 2, 5), 'B2': (3, 4, 5), 'B3': (2, 4, 5)}
ERDOS_QWEN = {'B1': ('s3v2', 's6', 's10'), 'B2': ('s6', 'rl28ks1', 'rl28ks2'), 'B3': ('s3v2', 's10', 'rl28ks1')}
EPS = {'circuit': 1e-3, 'erdos': 1e-9}          # re-grade noise floor on the value scale
INK_SLOTS = 4                                    # Inkling jobs in flight per block (--ink-slots; the shim is shared)
SHIM = {'circuit': 'http://127.0.0.1:8791', 'erdos': 'http://127.0.0.1:8790'}
# Inkling-2-Mini step-12 sampler checkpoints + the Tinker key NAME each lives under (train-ink, 2026-11-26).
INKLING = {
    ('erdos', 1): ('2', 'tinker://1528f286-0fba-51df-88f8-1d1036cff970:train:0/sampler_weights/000012'),
    ('erdos', 2): ('2', 'tinker://256201a6-f952-5dfe-bce8-1b6644237d98:train:0/sampler_weights/000012'),
    ('erdos', 3): ('3', 'tinker://7fe9ea16-1dac-565a-ae1e-1bbacd52d0a3:train:0/sampler_weights/000012'),
    ('erdos', 4): ('1', 'tinker://3894a5b6-1d28-55c2-abc4-db52b6ebf3c3:train:0/sampler_weights/000012'),
    ('erdos', 5): ('1', 'tinker://307a1783-ac19-5274-941a-308a43108638:train:0/sampler_weights/000012'),
    ('circuit', 1): ('TAI', 'tinker://a904e838-7d09-5b1b-92b0-4912936a65d3:train:0/sampler_weights/000012'),
    ('circuit', 2): ('TAI', 'tinker://72b3d154-81a2-50c1-bf8d-372d38662242:train:0/sampler_weights/000012'),
    ('circuit', 3): ('3', 'tinker://0b2a6a2b-b3bc-5d71-8f1e-f4b165684a3a:train:0/sampler_weights/000012'),
    ('circuit', 4): ('HARISH', 'tinker://c5920f8a-d30f-5270-b4ae-56f3db9de06a:train:0/sampler_weights/000012'),
    ('circuit', 5): ('HARISH', 'tinker://b9352b42-346c-5f14-bafc-662d0219e950:train:0/sampler_weights/000012'),
}


def farm_members(problem, block):
    """[(writer tag, file tag, seed label)] for the farm models of a block."""
    t = TRIPLES[block]
    if problem == 'circuit':
        return [('gemma', 'gemma', f's{s}') for s in t] + [('qwen', 'qwen35', f's{s}') for s in t]
    return [('muse', 'muse', f's{s}') for s in t] + [('qwen', 'qwen', s) for s in ERDOS_QWEN[block]]


TAR_SEED = {'rl28ks1': 'rl28ks1c2', 'rl28ks2': 'rl28ks2c2'}   # central2 adapter copies capped at 25 (as the f12 runs)


def tar_name(problem, ftag, seed):
    return f'{problem}-{ftag}-{TAR_SEED.get(seed, seed)}-a12.tar'


def local_tar(problem, ftag, seed):
    for d in ('freeze/adapters', 'xadapter/adapters'):
        p = Path(f'{TVG}/{d}/{tar_name(problem, ftag, seed)}')
        if p.exists():
            return str(p)
    return f'MISSING:{tar_name(problem, ftag, seed)}'


def local_tree(problem, ftag, seed):
    import glob
    staged = Path(f'{TVG}/momo/trees/{problem}-{ftag}-{seed}-t12.json')    # train-faster's staging copy
    if staged.exists():
        return str(staged)
    if problem == 'circuit':
        for base in (f'{TVG}/freeze/stage/runs', f'{TVG}/xadapter/stage/runs'):
            f = glob.glob(f'{base}/tvg-freeze-circuit-{ftag}-{seed}-f12/**/puct_sampler_step_000012.json', recursive=True)
            if f:
                return f[0]
        return f'{TVG}/xadapter/trees/circuit-{ftag}-{seed}-t12/puct_sampler_step_000012.json'
    f = glob.glob(f'{TVG}/freeze/stage/runs/tvg-freeze-erdos-{ftag}-{seed}-f12/**/puct_sampler_step_000012.json',
                  recursive=True)
    return f[0] if f else f'MISSING:erdos-{ftag}-{seed}'


def ingress_run(problem, ftag, seed, block):
    """One ingress per (block, adapter): an ingress serves one sampling phase at a time and blocks share seeds, so
    parallel blocks cannot share ingresses. B1 keeps the original names (no suffix)."""
    name = f'momo-ing-{problem}-{ftag}-{seed}' + ('' if block == 'B1' else f'-{block.lower()}')
    return f'{R}/runs/{name}/runs/{name}'


OPT = {'k_own': 20, 'k_off': 8, 'context': {}, 'version': ''}   # set from the command line in main()


def spec(problem, block, priors, jobs, local, tag='', smoke=False):
    name = f'{problem}-{block.lower()}{OPT["version"]}{tag}'
    farm = farm_members(problem, block)
    trees = [{'tree_id': f'{problem}-{ftag}-{seed}', 'owner': w,
              'path': local_tree(problem, ftag, seed) if local else f'{R}/momo/trees/{problem}-{ftag}-{seed}-t12.json'}
             for w, ftag, seed in farm]
    for s in TRIPLES[block]:
        run = f'mc-s{s}' if problem == 'circuit' else f'mn9-s{s}'
        trees.append({'tree_id': f'{problem}-inkling-s{s}', 'owner': 'inkling',
                      'path': f'{INK}/{run}/tinker_log/{run}/puct_sampler_step_000012.json' if local
                      else f'{R}/momo/trees/{problem}-inkling-s{s}-t12.json'})
    models = {}
    for w in dict.fromkeys(m for m, _, _ in farm):
        members = [(ftag, seed) for m, ftag, seed in farm if m == w]
        ftag, seed = next((f, s) for f, s in members if s != 's10')       # client env from a non-s10 ingress
        mc = {'kind': 'farm', 'slots': 4, 'client_env': f'{ingress_run(problem, ftag, seed, block)}/ingress-client-env.json'}
        if problem == 'erdos':
            mc['overrides'] = {'eval_timeout': 1100}
        if OPT['context'].get(w):          # v2: larger context for this model (phase-1 budget unchanged)
            mc.setdefault('overrides', {})['context_window'] = OPT['context'][w]
        models[w] = mc
    models['inkling'] = {'kind': 'tinker', 'slots': INK_SLOTS, 'shim_url': SHIM[problem]}
    adapters = [{'name': f'{problem}-{ftag}-{seed}-a12', 'model': w,
                 'tar': local_tar(problem, ftag, seed) if local else f'{R}/adapters/{tar_name(problem, ftag, seed)}',
                 'ingress_ready': f'{ingress_run(problem, ftag, seed, block)}/ingress-ready.json'} for w, ftag, seed in farm]
    for s in TRIPLES[block]:
        key, path = INKLING[(problem, s)]
        adapters.append({'name': f'{problem}-inkling-s{s}-a12', 'model': 'inkling', 'sampler_path': path, 'key_name': key})
    hp = priors[f'{problem} {block}']
    missing = {m: v['missing'] for m, v in hp.items() if v['missing']}
    if missing:
        raise SystemExit(f'{problem} {block}: home prior is missing exploration data {missing}; pull it first')
    return {
        'block': name, 'problem': problem, 'out_dir': f'{R}/momo/out/{name}',
        'budget': {'jobs': jobs, 'parents_per_job': 8, 'children': 32},
        # smoke: uniform model choice, seed 10 = exactly 2 of the 6 jobs per model (plumbing test of every path)
        'pending_cap': 2, 'seed': 10 if smoke else 0, 'eps': EPS[problem],   # user 2026-11-26: up to 2 jobs per state
        'selection': {'rule': 'uniform' if smoke else 'table', 'home_prior': {m: v['rate'] for m, v in hp.items()},
                      'rho': 0.5, 'k_own': OPT['k_own'], 'k_off': OPT['k_off']},
        'max_outstanding': sum(mc['slots'] for mc in models.values()) + 1,   # every worker busy + one waiting
        'max_waiting_per_model': 1, 'checkpoint_every': 2 if jobs < 10 else 4,
        'max_failures': 50, 'grading_model': 'gemma' if problem == 'circuit' else 'qwen',
        'trees': trees, 'models': models, 'adapters': adapters,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('priors')
    ap.add_argument('--local', action='store_true')
    ap.add_argument('--smoke-jobs', type=int, default=6)
    ap.add_argument('--ink-slots', type=int, default=4, help='Inkling jobs in flight per block (shared shim)')
    ap.add_argument('--only', default='', help="e.g. 'erdos B1' (default: every block whose priors are complete)")
    ap.add_argument('--version', default='', help="name suffix for a new run of the blocks, e.g. '-v2'")
    ap.add_argument('--k-own', type=float, default=20.0)
    ap.add_argument('--k-off', type=float, default=8.0)
    ap.add_argument('--context', default='', help="per-model context override, e.g. 'gemma=28672,qwen=28672'")
    a = ap.parse_args()
    global INK_SLOTS
    INK_SLOTS = a.ink_slots
    OPT.update(k_own=a.k_own, k_off=a.k_off, version=a.version,
               context={k: int(v) for k, v in (x.split('=') for x in a.context.split(',') if x)})
    priors = json.loads(Path(a.priors).read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for problem in ('erdos', 'circuit'):
        for block in TRIPLES:
            if a.only and a.only != f'{problem} {block}':
                continue
            try:
                specs = [(spec(problem, block, priors, 78, a.local), ''),
                         (spec(problem, block, priors, a.smoke_jobs, a.local, tag='-smoke', smoke=True), '-smoke')]
            except SystemExit as e:
                print(f'skip: {e}')
                continue
            for s, tag in specs:
                p = out / f'{s["block"]}{"-local" if a.local else ""}.json'
                p.write_text(json.dumps(s, indent=1) + '\n')
                print(p)


if __name__ == '__main__':
    main()
