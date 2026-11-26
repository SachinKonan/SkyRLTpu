"""Run one MOMO block: `python -m tpu.momo.cli BLOCK_SPEC.json [--resume] [--dry-run] [--validate-only [--static]]`.

Block spec (JSON; unknown keys are rejected):
{
  "block": "circuit-b1",                       # name, used in logs
  "problem": "circuit" | "erdos",
  "out_dir": "/path/out",                      # checkpoint.json, jobs.jsonl, pool_final.json, summary.json
  "budget": {"jobs": 78, "parents_per_job": 8, "children": 32},   # programs = jobs x parents x children
  "pending_cap": 1,                            # max jobs in flight per state
  "thompson_K": 20, "seed": 0,                 # prior strength; selector RNG seed
  "eps": 0.0,                                  # win margin on the tree value scale (circuit: grading noise)
  "max_outstanding": 16, "checkpoint_every": 4, "max_failures": 50,
  "job_timeout_seconds": 10800,                # one job; a hung job is cancelled and refunded (0 = no limit)
  "failure_backoff_seconds": 30,               # a model's wait after a failure, doubling per further failure (max 30 min)
  "max_identical_failures": 8,                 # stop after this many consecutive identical failures of one model
  "trees":    [{"tree_id": "circuit-gemma-s1", "owner": "gemma", "path": ".../puct_sampler_step_000012.json"}],
  "models": {                                  # one entry per model tag used by adapters
     "gemma":    {"kind": "farm", "slots": 4, "client_env": ".../ingress-client-env.json", "overrides": {}},
     "inkling":  {"kind": "tinker", "slots": 4, "shim_url": "http://127.0.0.1:8791"}
  },
  "adapters": [
     {"name": "gemma-s1-a12", "model": "gemma", "tar": ".../circuit-gemma-s1-a12.tar",
      "ingress_ready": ".../runs/<ingress run>/ingress-ready.json"}       # or "ingress_url": "http://127.0.0.1:PORT"
     {"name": "mini-s1-a12", "model": "inkling", "sampler_path": "tinker://...", "key_name": "TAI"}
  ]
}
Model tags must match the trees' writer tags (the snapshots' `origin`: gemma, qwen, muse, inkling).
A farm model's rollout settings (HF model, renderer, env class, budgets, answer family, timeouts) are read from the
client environment an ingress-only runner writes (local_notrain --driver ingress -> ingress-client-env.json), so they
are exactly the freeze runs'; `overrides` may replace individual ModelSpec fields.

--dry-run replaces every expander with a deterministic fake (no network): an end-to-end check of the spec, the pool,
the selector and the output files on CPU. --validate-only checks the spec (keys, files, budget, and that every adapter
model is a writer tag of the merged trees) and exits; add --static to skip the files that exist only while the ingress
runners are up (models.*.client_env, adapters[].ingress_ready), e.g. to check a spec before launching them.
--resume continues from out_dir/checkpoint.json; jobs.jsonl rows written after that checkpoint (jobs whose results
the checkpoint does not hold) are moved to jobs.orphaned.jsonl, so jobs.jsonl always matches the pool.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import random
import signal
import sys
import time
from pathlib import Path

from .pool import ChildResult, ParentResult, Pool, TreeSource, atomic_write_json
from .runner import Expander, MomoRunner, RunConfig
from .select import Adapter, ThompsonSelector

logger = logging.getLogger('tpu.momo.cli')

TOP_KEYS = {'block', 'problem', 'out_dir', 'budget', 'pending_cap', 'thompson_K', 'seed', 'eps', 'max_outstanding',
            'checkpoint_every', 'max_failures', 'job_timeout_seconds', 'failure_backoff_seconds',
            'max_identical_failures', 'trees', 'models', 'adapters'}
REQUIRED_TOP = {'problem', 'out_dir', 'budget', 'trees', 'models', 'adapters'}
BUDGET_KEYS = {'jobs', 'parents_per_job', 'children'}
TREE_KEYS = {'tree_id', 'owner', 'path'}
MODEL_KEYS = {'farm': {'kind', 'slots', 'client_env', 'overrides'}, 'tinker': {'kind', 'slots', 'shim_url'}}
ADAPTER_KEYS = {'farm': {'name', 'model', 'tar', 'ingress_ready', 'ingress_url'},
                'tinker': {'name', 'model', 'sampler_path', 'key_name'}}
PROBLEM_ENV = {'circuit': 'science_placement', 'erdos': 'erdos_min_overlap'}

# TTD_ENV -> (module, class): the same map as tpu/run_ttd_ensemble.py for the problems MOMO runs.
ENV_CLASSES = {
    'erdos_min_overlap': ('examples.erdos_min_overlap.env', 'ErdosMinOverlapEnv'),
    'ac_inequalities': ('examples.ac_inequalities.env', 'AutoCorrInequalityEnv'),
    'science_placement': ('tpu.science.training_env', 'PlacementTrainingEnv'),
    'science_routing': ('tpu.science.training_env', 'RoutingTrainingEnv'),
}


class SpecError(ValueError):
    pass


def _pos_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v > 0


def _check_keys(obj, allowed, required, where):
    if not isinstance(obj, dict):
        raise SpecError(f'{where}: expected an object')
    unknown = set(obj) - allowed
    if unknown:
        raise SpecError(f'{where}: unknown keys {sorted(unknown)}')
    missing = required - set(obj)
    if missing:
        raise SpecError(f'{where}: missing keys {sorted(missing)}')


def _no_tbd(value, where):
    if isinstance(value, str) and ('TBD' in value or not value.strip()):
        raise SpecError(f'{where}: not filled in ({value!r})')


def load_spec(path: str, *, runtime_files: bool = True) -> dict:
    """Parse and strictly check a block spec. runtime_files=False skips the files the ingress runners write."""
    spec = json.loads(Path(path).read_text())
    _check_keys(spec, TOP_KEYS, REQUIRED_TOP, 'spec')
    if spec['problem'] not in PROBLEM_ENV:
        raise SpecError(f"problem must be one of {sorted(PROBLEM_ENV)}, got {spec['problem']!r}")
    _check_keys(spec['budget'], BUDGET_KEYS, {'jobs'}, 'budget')
    b = spec['budget']
    for k in ('jobs', 'parents_per_job', 'children'):
        if k in b and not _pos_int(b[k]):
            raise SpecError(f'budget.{k} must be a positive integer')
    for k in ('trees', 'adapters'):
        if not isinstance(spec[k], list) or not spec[k]:
            raise SpecError(f'{k}: expected a non-empty list')
    if not isinstance(spec['models'], dict) or not spec['models']:
        raise SpecError('models: expected a non-empty object')
    for k in ('pending_cap', 'max_outstanding', 'checkpoint_every', 'max_failures', 'max_identical_failures'):
        if k in spec and not _pos_int(spec[k]):
            raise SpecError(f'{k} must be a positive integer')
    for k in ('job_timeout_seconds', 'failure_backoff_seconds'):
        if k in spec and (isinstance(spec[k], bool) or not isinstance(spec[k], (int, float)) or spec[k] < 0):
            raise SpecError(f'{k} must be a non-negative number')
    ids, owners = set(), set()
    for i, t in enumerate(spec['trees']):
        _check_keys(t, TREE_KEYS, TREE_KEYS, f'trees[{i}]')
        if t['tree_id'] in ids:
            raise SpecError(f"trees[{i}]: duplicate tree_id {t['tree_id']}")
        ids.add(t['tree_id'])
        owners.add(t['owner'])
        if not Path(t['path']).is_file():
            raise SpecError(f"trees[{i}]: missing file {t['path']}")
    for m, mc in spec['models'].items():
        kind = mc.get('kind') if isinstance(mc, dict) else None
        if kind not in MODEL_KEYS:
            raise SpecError(f'models.{m}: kind must be farm or tinker')
        _check_keys(mc, MODEL_KEYS[kind], {'kind', 'slots'} | ({'client_env'} if kind == 'farm' else {'shim_url'}),
                    f'models.{m}')
        if not _pos_int(mc['slots']):
            raise SpecError(f'models.{m}.slots must be a positive integer')
        if kind == 'farm':
            _no_tbd(mc['client_env'], f'models.{m}.client_env')
            if runtime_files and not Path(mc['client_env']).is_file():
                raise SpecError(f"models.{m}: missing client_env {mc['client_env']}")
            if 'overrides' in mc and not isinstance(mc['overrides'], dict):
                raise SpecError(f'models.{m}.overrides must be an object')
        else:
            _no_tbd(mc['shim_url'], f'models.{m}.shim_url')
    names = set()
    for i, a in enumerate(spec['adapters']):
        m = a.get('model') if isinstance(a, dict) else None
        if m not in spec['models']:
            raise SpecError(f'adapters[{i}]: model {m!r} has no models entry')
        kind = spec['models'][m]['kind']
        _check_keys(a, ADAPTER_KEYS[kind], {'name', 'model'} | ({'tar'} if kind == 'farm' else {'sampler_path', 'key_name'}),
                    f'adapters[{i}]')
        if a['name'] in names:
            raise SpecError(f"adapters[{i}]: duplicate name {a['name']}")
        names.add(a['name'])
        if kind == 'farm':
            if not Path(a['tar']).is_file():
                raise SpecError(f"adapters[{i}]: missing adapter tar {a['tar']}")
            if ('ingress_ready' in a) == ('ingress_url' in a):
                raise SpecError(f'adapters[{i}]: give exactly one of ingress_ready / ingress_url')
            _no_tbd(a.get('ingress_ready') or a.get('ingress_url'), f'adapters[{i}] ingress')
            if runtime_files and 'ingress_ready' in a and not Path(a['ingress_ready']).is_file():
                raise SpecError(f"adapters[{i}]: missing ingress_ready {a['ingress_ready']} (ingress runner not up?)")
        else:
            _no_tbd(a['sampler_path'], f'adapters[{i}].sampler_path')
            _no_tbd(a['key_name'], f'adapters[{i}].key_name')
    unused = set(spec['models']) - {a['model'] for a in spec['adapters']}
    if unused:
        raise SpecError(f'models without adapters: {sorted(unused)}')
    return spec


def load_pool(spec: dict) -> Pool:
    """The block's merged pool; every adapter's model must be a writer tag of it."""
    pool = Pool.from_trees([TreeSource(t['path'], t['tree_id'], t['owner']) for t in spec['trees']],
                           pending_cap=int(spec.get('pending_cap', 1)))
    check_writers(pool, spec)
    return pool


def check_writers(pool: Pool, spec: dict) -> None:
    tags = set(pool.writer.values())
    stray = {a['model'] for a in spec['adapters']} - tags
    if stray:
        raise SpecError(f'adapter models {sorted(stray)} match no writer tag in the trees ({sorted(tags)})')


def _trim_log(log_path: Path, keep: int) -> int:
    """Keep the first `keep` rows of jobs.jsonl (rows are written in completion order, one per job counted in
    jobs_done, before the checkpoint that counts it); move the rest to jobs.orphaned.jsonl. Returns rows moved."""
    if not log_path.exists():
        return 0
    rows = log_path.read_text().splitlines(keepends=True)
    if len(rows) <= keep:
        return 0
    with open(log_path.with_name('jobs.orphaned.jsonl'), 'a') as f:
        f.writelines(rows[keep:])
    tmp = log_path.with_name(log_path.name + '.tmp')
    tmp.write_text(''.join(rows[:keep]))
    os.replace(tmp, log_path)
    return len(rows) - keep


def model_spec_from_env(env: dict, model_tag: str, overrides: dict | None = None, log_path: str = '/tmp/momo'):
    """ModelSpec for a farm model from the client environment of its frozen run (ingress-client-env.json)."""
    from .backends import ModelSpec
    member = env['TTD_ENSEMBLE_MODELS'].split(',')[0].split(':')
    ttd_env = env.get('TTD_ENV', 'erdos_min_overlap')
    if ttd_env not in ENV_CLASSES:
        raise SpecError(f'{model_tag}: TTD_ENV {ttd_env!r} not supported by MOMO')
    mod, cls = ENV_CLASSES[ttd_env]
    fields = dict(model_name=member[0], renderer_name=member[1], env_module=mod, env_class=cls,
                  problem_type=env.get('TTD_PROBLEM_TYPE', ''),
                  phase1_max_tokens=int(env.get('TTD_M0_PHASE1_MAX_TOKENS') or env.get('PHASE1_MAX_TOKENS') or 26000),
                  context_window=int(env.get('TTD_M0_CONTEXT_WINDOW') or env.get('CONTEXT_WINDOW') or 32768),
                  temperature=float(env.get('TEMPERATURE', '1.0')), eval_timeout=int(env.get('EVAL_TIMEOUT', '1100')),
                  num_cpus_per_task=int(env.get('NUM_CPUS_PER_TASK', '1')), log_path=log_path,
                  answer_family=env.get('TTD_ANSWER_MODEL_FAMILY', '') if env.get('TTD_ANSWER_ONLY_CODE') == '1' else '')
    fields.update(overrides or {})
    return ModelSpec(**fields)


def check_answer_parsing(families: dict[str, str], environ=os.environ) -> None:
    """env.step chooses answer-only parsing from THIS process's TTD_ANSWER_ONLY_CODE (process-wide), and only the
    family is switched per model (backends.answer_family_env). So the farm models must agree on answer-only parsing,
    and the process environment must match them; a model with no family would otherwise parse with whichever family
    another model's step last set."""
    on = {m for m, f in families.items() if f}
    if on and on != set(families):
        raise SpecError(f'answer-only parsing on for {sorted(on)} but off for {sorted(set(families) - on)}')
    want = '1' if on else '0'
    if environ.get('TTD_ANSWER_ONLY_CODE', '0') != want:
        raise SpecError(f"TTD_ANSWER_ONLY_CODE={environ.get('TTD_ANSWER_ONLY_CODE')!r} in this process, but the "
                        f"models' client environments need {want!r}: launch with the frozen runs' client environment")


def _ingress_url(a: dict) -> str:
    if 'ingress_url' in a:
        return a['ingress_url']
    info = json.loads(Path(a['ingress_ready']).read_text())
    if info.get('sha256'):
        import hashlib
        h = hashlib.sha256()
        with open(a['tar'], 'rb') as f:
            for block in iter(lambda: f.read(1 << 20), b''):
                h.update(block)
        if h.hexdigest() != info['sha256']:
            raise SpecError(f"adapter {a['name']}: tar {a['tar']} is not the adapter committed on {info['url']}")
    return info['url']


class FakeExpander(Expander):
    """--dry-run: deterministic children around the parent's value; ~20 % beat their parent, ~30 % invalid."""
    def __init__(self, seed: int, delay: float = 0.0):
        self.rng, self.delay = random.Random(seed), delay

    async def expand(self, adapter, parents, children):
        if self.delay:
            await asyncio.sleep(self.delay)
        out = []
        for p in parents:
            pv = float(p.get('value') or 0.0)
            kids = []
            for i in range(children):
                r = self.rng.random()
                if r < 0.3:
                    kids.append(ChildResult(code='', value=None))
                else:
                    v = pv + (abs(pv) * 1e-3 + 1e-6) * (self.rng.random() - 0.8)
                    kids.append(ChildResult(code=f'# dry {adapter.name} {p["id"][:8]} {i} {r:.6f}', value=v))
            out.append(ParentResult(p['id'], kids))
        return out


def build(spec: dict, *, dry_run: bool = False, resume: bool = False):
    out = Path(spec['out_dir'])
    out.mkdir(parents=True, exist_ok=True)
    b = spec['budget']
    ppj, ch = b.get('parents_per_job', 8), b.get('children', 32)
    cfg = RunConfig(budget_programs=b['jobs'] * ppj * ch, parents_per_job=ppj, children=ch, eps=float(spec.get('eps', 0.0)),
                    max_outstanding=int(spec.get('max_outstanding', 16)), max_failures=int(spec.get('max_failures', 50)),
                    checkpoint_every=int(spec.get('checkpoint_every', 4)), checkpoint_path=str(out / 'checkpoint.json'),
                    log_path=str(out / 'jobs.jsonl'), job_timeout=float(spec.get('job_timeout_seconds', 3 * 3600)) or None,
                    backoff_base=float(spec.get('failure_backoff_seconds', 30)),
                    max_identical_failures=int(spec.get('max_identical_failures', 8)))
    adapters = []
    for a in spec['adapters']:
        kind = spec['models'][a['model']]['kind']
        if kind == 'farm':
            adapters.append(Adapter(a['name'], a['model'], a['tar'], {}))
        else:
            adapters.append(Adapter(a['name'], a['model'], a['sampler_path'], {'key_name': a['key_name']}))
    selector = ThompsonSelector(adapters, K=float(spec.get('thompson_K', 20.0)), seed=spec.get('seed'))
    slots = {m: mc['slots'] for m, mc in spec['models'].items()}
    if dry_run:
        expanders = {m: FakeExpander((spec.get('seed') or 0) + i) for i, m in enumerate(sorted(spec['models']))}
    else:
        from .backends import FarmExpander, HttpTinkerExpander
        expanders, families = {}, {}
        for m, mc in spec['models'].items():
            if mc['kind'] == 'farm':
                env = json.loads(Path(mc['client_env']).read_text())
                ms = model_spec_from_env(env, m, mc.get('overrides'), log_path=str(out / 'rollouts' / m))
                families[m] = ms.answer_family
                ingress_for = {a['name']: _ingress_url(a) for a in spec['adapters'] if a['model'] == m}
                # Phase ids derive from the block's out_dir, so a resumed run recognises its own stale phases.
                expanders[m] = FarmExpander(ms, ingress_for, phase_namespace=str(out.resolve()))
            else:
                expanders[m] = HttpTinkerExpander(mc['shim_url'])
        check_answer_parsing(families)
    if resume and Path(cfg.checkpoint_path).exists():
        runner = MomoRunner.resume(cfg.checkpoint_path, selector, expanders, slots, cfg)
        runner.pool.pending_cap = int(spec.get('pending_cap', 1))
        check_writers(runner.pool, spec)
        moved = _trim_log(Path(cfg.log_path), runner.jobs_done)
        if moved:
            logger.warning('--resume: %d jobs.jsonl rows after the checkpoint moved to jobs.orphaned.jsonl', moved)
    else:
        if resume:
            logger.warning('--resume: no checkpoint at %s, starting fresh', cfg.checkpoint_path)
            _trim_log(Path(cfg.log_path), 0)
        elif Path(cfg.log_path).exists() or Path(cfg.checkpoint_path).exists():
            raise SpecError(f'{out} holds a previous run: use --resume or a fresh out_dir')
        runner = MomoRunner(load_pool(spec), selector, expanders, slots, cfg)
    return runner, cfg


async def run_until_signal(runner: MomoRunner) -> dict:
    """runner.run(), cancelled on SIGTERM / SIGINT: in-flight jobs are cancelled (refunded) and run() writes its
    final checkpoint before the CancelledError reaches main()."""
    loop = asyncio.get_running_loop()
    task = asyncio.current_task()
    sigs = (signal.SIGTERM, signal.SIGINT)
    for sig in sigs:
        loop.add_signal_handler(sig, task.cancel)
    try:
        return await runner.run()
    finally:
        for sig in sigs:
            loop.remove_signal_handler(sig)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('spec')
    p.add_argument('--resume', action='store_true', help='continue from out_dir/checkpoint.json')
    p.add_argument('--dry-run', action='store_true', help='fake expanders, no network (CPU end-to-end check)')
    p.add_argument('--validate-only', action='store_true', help='check the spec and the merged trees, then exit')
    p.add_argument('--static', action='store_true',
                   help='with --validate-only: skip client_env / ingress_ready (written by the running ingresses)')
    args = p.parse_args(argv)
    if args.static and not args.validate_only:
        p.error('--static only applies to --validate-only')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s')
    spec = load_spec(args.spec, runtime_files=not args.static)
    if args.validate_only:
        pool = load_pool(spec)
        b = spec['budget']
        programs = b['jobs'] * b.get('parents_per_job', 8) * b.get('children', 32)
        print(f"spec ok{' (static: ingress files not checked)' if args.static else ''}: {len(spec['trees'])} trees "
              f"({len(pool.states)} states, writers {sorted(set(pool.writer.values()))}), {len(spec['adapters'])} "
              f"adapters, models {sorted(spec['models'])}, budget {programs} programs")
        return 0
    runner, cfg = build(spec, dry_run=args.dry_run, resume=args.resume)
    t0 = time.time()
    try:
        summary = asyncio.run(run_until_signal(runner))
    except asyncio.CancelledError:
        logger.warning('stopped by signal after %d jobs; checkpoint written to %s (continue with --resume)',
                       runner.jobs_done, cfg.checkpoint_path)
        return 143
    out = Path(spec['out_dir'])
    atomic_write_json(str(out / 'pool_final.json'), runner.pool.to_dict())
    summary.update(block=spec.get('block'), problem=spec['problem'], dry_run=args.dry_run,
                   budget_programs=cfg.budget_programs, seconds=round(time.time() - t0, 1),
                   model_share=runner.sel.model_share())
    atomic_write_json(str(out / 'summary.json'), summary)
    print(json.dumps({k: v for k, v in summary.items() if k != 'records'}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
