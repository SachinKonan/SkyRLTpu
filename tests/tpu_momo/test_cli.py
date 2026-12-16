"""CPU tests for the MOMO block CLI: strict spec validation, --dry-run end to end, --resume after a crash."""
import asyncio
import json
import os
import random
from pathlib import Path

import pytest

from tpu.momo import cli
from tpu.momo.runner import Expander

EXAMPLE = Path(__file__).resolve().parents[2] / 'examples' / 'momo' / 'circuit_block1.json'


def make_snapshot(path, tree_id, origin, *, n_roots=3, width=4, depth=2, base=0.5, seed=0):
    """A puct_sampler_step_000012.json-shaped snapshot: roots (origin None, as the real initial states) plus
    `depth` generations of `width` children per state, written by `origin`."""
    rng = random.Random(seed)
    roots = [dict(id=f'{tree_id}-r{i}', code='', value=0.0, parents=[], parent_values=[], timestep=-1, origin=None,
                  construction=None, observation='', type='State') for i in range(n_roots)]
    states, n, m, frontier, k = list(roots), {}, {}, list(roots), 0
    for t in range(depth):
        nxt = []
        for p in frontier:
            for _ in range(width):
                k += 1
                v = base + 0.01 * t + 0.01 * rng.random()
                s = dict(id=f'{tree_id}-s{k}', code=f'# {tree_id} program {k}', value=v,
                         parents=[{'id': p['id'], 'timestep': p['timestep']}] + list(p['parents']),
                         parent_values=[p['value']] + list(p['parent_values']), timestep=t, origin=origin,
                         construction=None, observation='', type='State')
                states.append(s)
                nxt.append(s)
                n[p['id']] = n.get(p['id'], 0) + 1
                m[p['id']] = max(m.get(p['id'], v), v)
        frontier = nxt
    path.write_text(json.dumps(dict(step=12, states=states, initial_states=roots, puct_n=n, puct_m=m,
                                    puct_T=sum(n.values()))))
    return str(path)


@pytest.fixture
def block(tmp_path):
    """2 models x 2 trees, 1 adapter tar + 1 ingress ready file per (model, seed); returns (spec dict, writer)."""
    trees, adapters, models = [], [], {}
    for mi, model in enumerate(('gemma', 'qwen')):
        env = tmp_path / f'{model}-client-env.json'
        env.write_text(json.dumps({'TTD_ENSEMBLE_MODELS': f'org/{model}:{model}_renderer', 'TTD_ENV': 'science_placement',
                                   'TTD_EVAL_BACKEND': 'local', 'NUM_CPUS_PER_TASK': '4'}))
        models[model] = {'kind': 'farm', 'slots': 2, 'client_env': str(env)}
        for si in (1, 2):
            tid = f'circuit-{model}-s{si}'
            trees.append({'tree_id': tid, 'owner': model,
                          'path': make_snapshot(tmp_path / f'{tid}.json', tid, model, base=0.5 + 0.02 * mi, seed=si)})
            tar = tmp_path / f'{model}-s{si}-a12.tar'
            tar.write_bytes(b'adapter')
            ready = tmp_path / f'{model}-s{si}-ingress-ready.json'
            ready.write_text(json.dumps({'url': f'http://127.0.0.1:{8000 + 10 * mi + si}'}))
            adapters.append({'name': f'{model}-s{si}-a12', 'model': model, 'tar': str(tar), 'ingress_ready': str(ready)})
    spec = {'block': 'test-b1', 'problem': 'circuit', 'out_dir': str(tmp_path / 'out'),
            'budget': {'jobs': 12, 'parents_per_job': 8, 'children': 4}, 'pending_cap': 1,
            'selection': {'home_prior': {'gemma': 0.2, 'qwen': 0.15}},
            'seed': 3, 'eps': 0.001, 'max_outstanding': 2, 'checkpoint_every': 3, 'max_failures': 5,
            'trees': trees, 'models': models, 'adapters': adapters}

    def write(s=None, name='spec.json'):
        p = tmp_path / name
        p.write_text(json.dumps(s if s is not None else spec))
        return str(p)
    return spec, write


def _copy(spec):
    return json.loads(json.dumps(spec))


# ---------------------------------------------------------------- (a) strict validation

def test_valid_spec_loads(block):
    spec, write = block
    assert cli.load_spec(write())['problem'] == 'circuit'
    assert cli.main([write(), '--validate-only']) == 0


@pytest.mark.parametrize('where', ['top', 'budget', 'tree', 'model', 'adapter'])
def test_unknown_key_rejected(block, where):
    spec, write = block
    s = _copy(spec)
    {'top': s, 'budget': s['budget'], 'tree': s['trees'][0], 'model': s['models']['gemma'],
     'adapter': s['adapters'][0]}[where]['typo_key'] = 1
    with pytest.raises(cli.SpecError, match='unknown keys'):
        cli.load_spec(write(s))


def test_missing_files_rejected(block, tmp_path):
    spec, write = block
    s = _copy(spec)
    s['trees'][1]['path'] = str(tmp_path / 'nope' / 'puct_sampler_step_000012.json')
    with pytest.raises(cli.SpecError, match=r'trees\[1\]: missing file'):
        cli.load_spec(write(s))
    s = _copy(spec)
    s['adapters'][2]['tar'] = str(tmp_path / 'missing.tar')
    with pytest.raises(cli.SpecError, match='missing adapter tar'):
        cli.load_spec(write(s))


def test_runtime_files_only_checked_without_static(block, tmp_path):
    spec, write = block
    s = _copy(spec)
    s['models']['qwen']['client_env'] = str(tmp_path / 'not-up' / 'ingress-client-env.json')
    s['adapters'][0]['ingress_ready'] = str(tmp_path / 'not-up' / 'ingress-ready.json')
    path = write(s)
    with pytest.raises(cli.SpecError, match='missing'):
        cli.load_spec(path)
    assert cli.load_spec(path, runtime_files=False)
    assert cli.main([path, '--validate-only', '--static']) == 0
    with pytest.raises(SystemExit):
        cli.main([path, '--static'])           # --static never applies to a real run


def test_adapter_model_must_be_a_tree_writer_tag(block):
    spec, write = block
    s = _copy(spec)
    # 'qwen35' has a models entry and adapters, but the trees' writer tag is 'qwen' (state['origin'])
    s['models']['qwen35'] = s['models'].pop('qwen')
    for a in s['adapters']:
        if a['model'] == 'qwen':
            a['model'] = 'qwen35'
    s['selection']['home_prior']['qwen35'] = s['selection']['home_prior'].pop('qwen')
    path = write(s)
    cli.load_spec(path)                         # structurally fine ...
    with pytest.raises(cli.SpecError, match=r"adapter models \['qwen35'\] match no writer tag"):
        cli.main([path, '--validate-only'])     # ... but caught by validation against the merged trees
    with pytest.raises(cli.SpecError, match='match no writer tag'):
        cli.build(cli.load_spec(path), dry_run=True)


def test_adapter_without_model_entry_and_unused_model_rejected(block):
    spec, write = block
    s = _copy(spec)
    s['adapters'][0]['model'] = 'muse'
    with pytest.raises(cli.SpecError, match="model 'muse' has no models entry"):
        cli.load_spec(write(s))
    s = _copy(spec)
    s['models']['muse'] = dict(s['models']['gemma'])
    with pytest.raises(cli.SpecError, match=r"models without adapters: \['muse'\]"):
        cli.load_spec(write(s))


@pytest.mark.parametrize('budget', [{'jobs': 0}, {'jobs': -1}, {'jobs': 2.5}, {'jobs': True}, {'jobs': '78'},
                                    {'parents_per_job': 8, 'children': 32}, {'jobs': 4, 'children': 0}])
def test_bad_budget_rejected(block, budget):
    spec, write = block
    s = _copy(spec)
    s['budget'] = budget
    with pytest.raises(cli.SpecError, match='budget'):
        cli.load_spec(write(s))


def test_budget_arithmetic(block):
    spec, write = block
    s = _copy(spec)
    s['budget'] = {'jobs': 78, 'parents_per_job': 8, 'children': 32}
    _, cfg = cli.build(cli.load_spec(write(s)), dry_run=True)
    assert cfg.budget_programs == 78 * 8 * 32 == 19968
    assert (cfg.parents_per_job, cfg.children) == (8, 32)
    s = _copy(spec)
    s['out_dir'] += '-defaults'
    s['budget'] = {'jobs': 5}                   # defaults: 8 parents x 32 children
    _, cfg = cli.build(cli.load_spec(write(s)), dry_run=True)
    assert cfg.budget_programs == 5 * 8 * 32


def test_exactly_one_ingress_source(block):
    spec, write = block
    s = _copy(spec)
    s['adapters'][0]['ingress_url'] = 'http://127.0.0.1:9'
    with pytest.raises(cli.SpecError, match='exactly one of ingress_ready / ingress_url'):
        cli.load_spec(write(s))
    s = _copy(spec)
    del s['adapters'][0]['ingress_ready']
    with pytest.raises(cli.SpecError, match='exactly one'):
        cli.load_spec(write(s))


# ---------------------------------------------------------------- (b) dry run end to end

def _rows(out):
    return [json.loads(x) for x in (out / 'jobs.jsonl').read_text().splitlines()]


def test_dry_run_end_to_end(block):
    spec, write = block
    out = Path(spec['out_dir'])
    assert cli.main([write(), '--dry-run']) == 0
    for f in ('checkpoint.json', 'jobs.jsonl', 'pool_final.json', 'summary.json'):
        assert (out / f).is_file(), f
    b = spec['budget']
    rows = _rows(out)
    assert len(rows) == b['jobs']
    assert all(len(r['parents']) == b['parents_per_job'] for r in rows)
    assert len({r['job'] for r in rows}) == len(rows)
    summary = json.loads((out / 'summary.json').read_text())
    assert summary['jobs_done'] == b['jobs']
    assert summary['completed_programs'] == summary['budget_programs'] == b['jobs'] * b['parents_per_job'] * b['children']
    assert summary['dry_run'] is True and summary['failed_jobs'] == 0 and summary['max_pending_seen'] <= 1
    # Smoke 2026-11-26: model_share was a Monte Carlo of choose([]) (reported qwen 1.0 for 4 gemma / 2 qwen jobs);
    # it is now the completed jobs per model, matching jobs.jsonl.
    per_model = {}
    for r in rows:
        per_model[r['model']] = per_model.get(r['model'], 0) + 1
    assert summary['model_jobs'] == per_model
    assert summary['model_share'] == {m: n / len(rows) for m, n in sorted(per_model.items())}
    # valid counts per job and per parent, for the parity check against the freeze runs
    for r in rows:
        assert len(r['valid_per_parent']) == len(r['children_per_parent']) == len(r['parents'])
        assert r['valid'] == sum(r['valid_per_parent']) <= r['children'] == sum(r['children_per_parent'])
    ck = json.loads((out / 'checkpoint.json').read_text())
    assert ck['model_jobs'] == per_model
    assert ck['jobs_done'] == b['jobs'] and ck['completed_programs'] == summary['completed_programs']
    final = json.loads((out / 'pool_final.json').read_text())
    assert set(final['writer'].values()) == {'gemma', 'qwen'}
    assert final['states']
    # Thompson trials: one per expanded parent
    assert sum(v[1] for v in ck['records']['cells'].values()) == b['jobs'] * b['parents_per_job']
    # a second fresh run into the same out_dir is refused
    with pytest.raises(cli.SpecError, match='previous run'):
        cli.main([write(), '--dry-run'])


class HangAfter(Expander):
    """Wraps the dry-run expanders; from call `n` on, never returns (the process 'dies' mid-job). With
    stall_first, call 1 never returns either, so later jobs finish (and are checkpointed) before job j00001."""
    def __init__(self, inner, state, n, stall_first=False):
        self.inner, self.state, self.n, self.stall_first = inner, state, n, stall_first

    async def expand(self, adapter, parents, children):
        self.state['calls'] += 1
        if self.state['calls'] >= self.n or (self.stall_first and self.state['calls'] == 1):
            if self.state['calls'] >= self.n:
                self.state['hung'].set()
            await asyncio.Event().wait()
        return await self.inner.expand(adapter, parents, children)


@pytest.mark.parametrize('hang_at,stall_first,kill', [(2, False, True), (8, False, True), (10, False, True),
                                                      (9, True, True), (8, False, False), (9, True, False)])
def test_resume_after_crash_finishes_exact_budget(block, hang_at, stall_first, kill):
    """kill: the process dies (SIGKILL; no final checkpoint). Otherwise it is stopped (SIGTERM -> run() cancelled),
    which writes a final checkpoint holding every finished job."""
    spec, write = block
    out = Path(spec['out_dir'])
    b = spec['budget']
    path = write()
    runner, cfg = cli.build(cli.load_spec(path), dry_run=True)

    async def crash():
        state = {'calls': 0, 'hung': asyncio.Event()}
        for m in list(runner.exp):
            runner.exp[m] = HangAfter(runner.exp[m], state, hang_at, stall_first)
        task = asyncio.create_task(runner.run())
        await asyncio.wait_for(state['hung'].wait(), 10)
        if kill:
            runner.checkpoint = lambda *a, **k: None       # a killed process writes nothing more
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    asyncio.run(crash())
    done_before = hang_at - 1 - stall_first
    assert len(_rows(out)) == done_before
    saved = (done_before // spec['checkpoint_every']) * spec['checkpoint_every'] if kill else done_before
    if saved:
        assert json.loads((out / 'checkpoint.json').read_text())['jobs_done'] == saved
    else:
        assert not (out / 'checkpoint.json').exists()

    assert cli.main([path, '--dry-run', '--resume']) == 0
    rows = _rows(out)
    summary = json.loads((out / 'summary.json').read_text())
    assert summary['jobs_done'] == len(rows) == b['jobs']
    assert summary['completed_programs'] == cfg.budget_programs
    assert all(len(r['parents']) == b['parents_per_job'] for r in rows)
    assert len({r['job'] for r in rows}) == len(rows)          # no job id reused after the resume
    assert rows[-1]['completed_programs'] == cfg.budget_programs
    orphaned = out / 'jobs.orphaned.jsonl'
    assert (len(orphaned.read_text().splitlines()) if orphaned.exists() else 0) == done_before - saved
    final = json.loads((out / 'pool_final.json').read_text())
    assert len({s['id'] for s in final['states']}) == len(final['states'])
    # resuming a finished block is a no-op
    assert cli.main([path, '--dry-run', '--resume']) == 0
    assert len(_rows(out)) == b['jobs']


def test_answer_parsing_must_match_process_env():
    cli.check_answer_parsing({'gemma': 'gemma', 'qwen': 'qwen'}, {'TTD_ANSWER_ONLY_CODE': '1'})
    cli.check_answer_parsing({'gemma': '', 'qwen': ''}, {})
    with pytest.raises(cli.SpecError, match='TTD_ANSWER_ONLY_CODE'):
        cli.check_answer_parsing({'gemma': 'gemma', 'qwen': 'qwen'}, {})
    with pytest.raises(cli.SpecError, match='TTD_ANSWER_ONLY_CODE'):
        cli.check_answer_parsing({'gemma': ''}, {'TTD_ANSWER_ONLY_CODE': '1'})
    with pytest.raises(cli.SpecError, match=r"off for \['qwen'\]"):
        cli.check_answer_parsing({'gemma': 'gemma', 'qwen': ''}, {'TTD_ANSWER_ONLY_CODE': '1'})


def test_model_spec_from_client_env():
    env = {'TTD_ENSEMBLE_MODELS': 'google/gemma-4-31B-it:gemma4,other:x', 'TTD_ENV': 'science_placement',
           'TTD_ANSWER_ONLY_CODE': '1', 'TTD_ANSWER_MODEL_FAMILY': 'gemma', 'EVAL_TIMEOUT': '900',
           'NUM_CPUS_PER_TASK': '4'}
    ms = cli.model_spec_from_env(env, 'gemma', {'temperature': 0.7})
    assert (ms.model_name, ms.renderer_name, ms.env_class) == ('google/gemma-4-31B-it', 'gemma4', 'PlacementTrainingEnv')
    assert (ms.answer_family, ms.eval_timeout, ms.temperature) == ('gemma', 900, 0.7)
    # Smoke 2026-11-26: DatasetConfig defaulted to eval_backend 'ray', which science grading refuses.
    assert (ms.eval_backend, ms.num_cpus_per_task) == ('local', 4)
    assert cli.model_spec_from_env(dict(env, TTD_ANSWER_ONLY_CODE='0'), 'gemma').answer_family == ''
    # the grade wait of the frozen runs is used; unset keeps ttt_discover's 8000 s
    assert ms.grade_wait_timeout == 8000.0
    assert cli.model_spec_from_env(dict(env, TTD_GRADE_WAIT_TIMEOUT='172800'), 'gemma').grade_wait_timeout == 172800.0
    for bad in ({'TTD_EVAL_BACKEND': 'ray'}, {'NUM_CPUS_PER_TASK': '1'}):
        with pytest.raises(cli.SpecError, match='science envs grade'):
            cli.model_spec_from_env(dict(env, **bad), 'gemma')


def test_process_environment_ignores_systemd_unit_variables(tmp_path):
    spec = {'problem': 'circuit', 'models': {'gemma': {'kind': 'farm'}, 'qwen': {'kind': 'farm'}}}
    base = {'TTD_ENSEMBLE_MODELS': 'x:y', 'HF_HOME': '/R/hf'}
    envs = {'gemma': dict(base, INVOCATION_ID='a1', JOURNAL_STREAM='8:1', SYSTEMD_EXEC_PID='11'),
            'qwen': dict(base, INVOCATION_ID='b2', JOURNAL_STREAM='8:2', SYSTEMD_EXEC_PID='22')}
    env, _, _ = cli.process_environment(spec, envs)
    assert env['HF_HOME'] == '/R/hf' and not {'INVOCATION_ID', 'JOURNAL_STREAM', 'SYSTEMD_EXEC_PID'} & set(env)


def test_signal_guard_reinstalls_a_replaced_sigterm_handler():
    import signal

    class Runner:
        async def run(self):
            await asyncio.sleep(0.05)
            signal.signal(signal.SIGTERM, lambda *a: None)    # what ray.init does in the driver
            await asyncio.sleep(1.5)
            os.kill(os.getpid(), signal.SIGTERM)
            await asyncio.sleep(5)
            return {'not': 'reached'}

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(cli.run_until_signal(Runner()))


# ---------------------------------------------------------------- example spec

def test_example_circuit_block1_static():
    spec = json.loads(EXAMPLE.read_text())
    assert spec['budget'] == {'jobs': 78, 'parents_per_job': 8, 'children': 32}
    assert {a['model'] for a in spec['adapters']} == set(spec['models']) == {'gemma', 'qwen'}
    if not all(Path(t['path']).is_file() for t in spec['trees']):
        pytest.skip('tvg tree snapshots not on this host')
    assert cli.main([str(EXAMPLE), '--validate-only', '--static']) == 0


def test_sigterm_writes_a_checkpoint_and_resume_finishes(block, monkeypatch):
    import os
    import signal
    import threading
    import time
    spec, write = block
    out = Path(spec['out_dir'])
    path = write()
    real_build, holder = cli.build, {}

    def slow_build(*a, **k):
        runner, cfg = real_build(*a, **k)
        for e in runner.exp.values():
            e.delay = 0.05
        holder['runner'] = runner
        return runner, cfg
    monkeypatch.setattr(cli, 'build', slow_build)

    def killer():
        deadline = time.time() + 20
        while time.time() < deadline:
            r = holder.get('runner')
            if r is not None and r.jobs_done >= 2:
                os.kill(os.getpid(), signal.SIGTERM)
                return
            time.sleep(0.005)
    t = threading.Thread(target=killer, daemon=True)
    t.start()
    assert cli.main([path, '--dry-run']) == 143
    t.join(5)
    done = holder['runner'].jobs_done
    assert 2 <= done < spec['budget']['jobs']
    ck = json.loads((out / 'checkpoint.json').read_text())
    assert ck['jobs_done'] == done == len(_rows(out))          # nothing finished is lost, no orphan rows
    assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL   # handler removed again
    monkeypatch.setattr(cli, 'build', real_build)
    assert cli.main([path, '--dry-run', '--resume']) == 0
    assert len(_rows(out)) == spec['budget']['jobs'] and not (out / 'jobs.orphaned.jsonl').exists()


def test_failure_handling_keys(block):
    spec, write = block
    s = _copy(spec)
    s.update(job_timeout_seconds=600, failure_backoff_seconds=5, max_identical_failures=3)
    runner, cfg = cli.build(cli.load_spec(write(s)), dry_run=True)
    assert (cfg.job_timeout, cfg.backoff_base, cfg.max_identical_failures) == (600.0, 5.0, 3)
    assert cli.build(cli.load_spec(write(dict(_copy(spec), job_timeout_seconds=0), 'b.json')), dry_run=True)[1].job_timeout is None
    for key, bad in (('job_timeout_seconds', -1), ('failure_backoff_seconds', 'x'), ('max_identical_failures', 0)):
        with pytest.raises(cli.SpecError, match=key):
            cli.load_spec(write(dict(_copy(spec), **{key: bad}), 'c.json'))


@pytest.mark.parametrize('eps', [0, 0.0, -1e-3, float('nan'), float('inf')])
def test_eps_must_be_a_positive_finite_noise_floor(block, eps):
    spec, write = block
    s = json.loads(json.dumps(spec))
    s['eps'] = eps
    with pytest.raises(cli.SpecError, match='eps must be > 0'):
        cli.load_spec(write(s))


# ---------------------------------------------------------------- MOMO-train spec

def train_spec(spec):
    """gemma -> farm_train with one adapter (seed 1), plus a train block."""
    s = _copy(spec)
    g = s['models']['gemma']
    g.update(kind='farm_train', trainer_url='http://127.0.0.1:9001', state_path='gs://b/gemma-s1/000012',
             backup_db='gs://b/ray-training/gemma-s1/tinker-backup.db',
             learning_rate=4e-5, train_max_seq=22528)
    s['adapters'] = [a for a in s['adapters'] if a['model'] != 'gemma'] + [{'name': 'gemma-s1-train', 'model': 'gemma'}]
    s['train'] = {'every_jobs': 2}
    return s


def test_train_spec_validates_and_v2_specs_stay_valid(block):
    spec, write = block
    s = train_spec(spec)
    assert cli.load_spec(write(s))['train']['every_jobs'] == 2
    assert cli.trainable_models(s) == ['gemma']
    assert 'train' not in cli.load_spec(write(spec, 'v2.json'))        # no train block: unchanged
    v5 = train_spec(spec)
    v5['train'].update(pause_on_update=True, pause_deadline_seconds=900)
    v5.update(max_block_seconds=600, health={'zero_valid_jobs': 2, 'window_jobs': 4, 'min_valid_rate': {'gemma': 0.2}})
    assert cli.load_spec(write(v5, 'v5.json'))['train']['pause_on_update'] is True
    bad = [
        (lambda x: x.pop('train'), 'no train block'),
        (lambda x: x['train'].update(every_jobs=0), 'train.every_jobs'),
        (lambda x: x['train'].update(nope=1), 'unknown keys'),
        (lambda x: x['train'].update(min_jobs=2), 'unknown keys'),                # barrier-era key: refused
        (lambda x: x['train'].update(frozen='yes'), 'train.frozen'),
        (lambda x: x['models']['gemma'].pop('state_path'), 'state_path'),
        (lambda x: x['models']['gemma'].update(learning_rate=0), 'learning_rate'),
        (lambda x: x['models']['gemma'].update(train_max_seq=1.5), 'train_max_seq'),
        (lambda x: x['models']['gemma'].update(state_path='TBD'), 'not filled in'),
        (lambda x: x['adapters'].append({'name': 'gemma-s2-train', 'model': 'gemma'}), 'exactly one adapter'),
        (lambda x: x['adapters'][-1].update(tar='/x.tar'), 'unknown keys'),
        (lambda x: x['train'].update(pause_on_update='yes'), 'train.pause_on_update'),
        (lambda x: x['train'].update(pause_on_update=True, pause_deadline_seconds=-1), 'train.pause_deadline_seconds'),
        (lambda x: x['train'].update(pause_deadline_seconds=60), 'needs train.pause_on_update'),
        (lambda x: x.update(health={'window_jobs': 0}), 'health.window_jobs'),
        (lambda x: x.update(max_block_seconds=-1), 'max_block_seconds'),
        (lambda x: x.update(health={'nope': 1}), 'unknown keys'),
        (lambda x: x.update(health={'zero_valid_jobs': -1}), 'health.zero_valid_jobs'),
        (lambda x: x.update(health={'min_valid_rate': {'nobody': 0.5}}), 'health.min_valid_rate'),
        (lambda x: x.update(health={'min_valid_rate': {'gemma': 1.5}}), 'health.min_valid_rate'),
    ]
    for i, (edit, msg) in enumerate(bad):
        x = train_spec(spec)
        edit(x)
        with pytest.raises(cli.SpecError, match=msg):
            cli.load_spec(write(x, f'bad{i}.json'))


def test_train_dry_run_end_to_end_and_frozen_control(block):
    spec, write = block
    s = train_spec(spec)
    s['budget']['jobs'] = 12
    out = Path(s['out_dir'])
    assert cli.main([write(s), '--dry-run']) == 0
    summary = json.loads((out / 'summary.json').read_text())
    ck = json.loads((out / 'checkpoint.json').read_text())
    assert summary['jobs_done'] == 12 and summary['train_frozen'] is False and 'superseded_jobs' in summary
    assert ck['train']['gemma']['update'] == len(summary['updates']['gemma']) >= 1
    assert all(len(u['jobs']) == 2 for u in summary['updates']['gemma'])
    assert (out / 'updates.jsonl').is_file() and 'barriers' not in ck
    rows = _rows(out)
    assert all('update' in r for r in rows if r['model'] == 'gemma') and all('update' not in r for r in rows
                                                                           if r['model'] == 'qwen')

    s2 = train_spec(spec)
    s2['out_dir'] = str(out) + '-frozen'
    s2['budget']['jobs'] = 12
    assert cli.main([write(s2, 'frozen.json'), '--dry-run', '--frozen-control']) == 0
    summary = json.loads((Path(s2['out_dir']) / 'summary.json').read_text())
    assert summary['train_frozen'] is True and summary['updates']['gemma']
    assert all(u['frozen'] and u['update'] == 0 for u in summary['updates']['gemma'])
    with pytest.raises(SystemExit):
        cli.main([write(spec, 'v2b.json'), '--dry-run', '--frozen-control'])       # needs a train block


def v6_spec(spec):
    s = train_spec(spec)
    s['train'] = {'mode': 'v6', 'groups_per_update': 4, 'inflight_fb': 2, 'update_timeout_seconds': 3600}
    return s


def test_train_v6_spec_validates_and_wires_the_run_config(block):
    spec, write = block
    s = v6_spec(spec)
    assert cli.load_spec(write(s))['train']['mode'] == 'v6'
    minimal = train_spec(spec)
    minimal['train'] = {'mode': 'v6'}                                  # defaults: G 16, inflight 2
    assert cli.load_spec(write(minimal, 'min.json'))['train'] == {'mode': 'v6'}
    legacy = train_spec(spec)
    legacy['train']['mode'] = 'v3'
    assert cli.load_spec(write(legacy, 'v3.json'))['train']['every_jobs'] == 2
    bad = [
        (lambda x: x['train'].update(every_jobs=4), 'unknown keys'),               # legacy keys refused in v6
        (lambda x: x['train'].update(frozen=False), 'unknown keys'),
        (lambda x: x['train'].update(pause_on_update=True), 'unknown keys'),
        (lambda x: x['train'].update(pause_deadline_seconds=60), 'unknown keys'),
        (lambda x: x['train'].update(groups_per_update=0), 'train.groups_per_update'),
        (lambda x: x['train'].update(inflight_fb=1.5), 'train.inflight_fb'),
        (lambda x: x['train'].update(inflight_fb=True), 'train.inflight_fb'),
        (lambda x: x['train'].update(mode='v7'), 'train.mode'),
        (lambda x: x['train'].update(update_timeout_seconds=0), 'update_timeout_seconds'),
        (lambda x: x.update(max_block_seconds=600), 'max_block_seconds has no effect'),
    ]
    for i, (edit, msg) in enumerate(bad):
        x = v6_spec(spec)
        edit(x)
        with pytest.raises(cli.SpecError, match=msg):
            cli.load_spec(write(x, f'bad{i}.json'))
    x = train_spec(spec)
    x['train']['groups_per_update'] = 4                                # v6-only key in the legacy mode
    with pytest.raises(cli.SpecError, match='unknown keys'):
        cli.load_spec(write(x, 'bad-legacy.json'))
    runner, cfg = cli.build(cli.load_spec(write(s)), dry_run=True)
    assert (cfg.train_mode, cfg.groups_per_update, cfg.inflight_fb, cfg.update_timeout) == ('v6', 4, 2, 3600.0)
    assert runner.v6 and runner.trainable == ['gemma'] and cfg.train_every_jobs == 0


def test_train_v6_dry_run_end_to_end(block):
    spec, write = block
    s = v6_spec(spec)
    s['budget']['jobs'] = 12
    out = Path(s['out_dir'])
    assert cli.main([write(s), '--dry-run']) == 0
    summary = json.loads((out / 'summary.json').read_text())
    ck = json.loads((out / 'checkpoint.json').read_text())
    assert summary['jobs_done'] == 12 and summary['train_mode'] == 'v6' and ck['train_mode'] == 'v6'
    ups = summary['updates']['gemma']
    assert ups and all(u['spread_groups'] >= 4 for u in ups) and ck['train']['gemma']['update'] == len(ups)
    assert summary['train_stats']['gemma']['graded_groups'] == 8 * summary['model_jobs']['gemma']
    assert summary['superseded_jobs'] == 0 and summary['pauses'] == 0
    with pytest.raises(SystemExit):
        cli.main([write(s, 'v6b.json'), '--dry-run', '--frozen-control'])        # no frozen control in v6


TRAIN_ENV = {'TTD_ENSEMBLE_MODELS': 'org/gemma:gemma_renderer', 'TTD_ENV': 'science_placement',
             'TTD_EVAL_BACKEND': 'local', 'NUM_CPUS_PER_TASK': '4', 'TTD_REJECT_TRUNCATED': '1',
             'TTD_ADV_ESTIMATOR': 'piecewise_valid_entropic_centered_adaptive', 'TTD_ADV_PIECEWISE_RHO': '0.5',
             'TTD_SAMPLING_PROGRESS_TIMEOUT': '7200', 'LEARNING_RATE': '4e-5'}


def test_farm_train_client_env_must_carry_the_trained_run_settings():
    mc = {'client_env': 'x.json', 'learning_rate': 4e-5}
    assert cli.check_train_env('gemma', dict(TRAIN_ENV), mc) == []
    assert cli.check_train_env('gemma', dict(TRAIN_ENV, TTD_SAMPLING_PROGRESS_TIMEOUT='-1'), mc) == []   # no deadline
    for key in ('TTD_REJECT_TRUNCATED', 'TTD_ADV_ESTIMATOR', 'TTD_ADV_PIECEWISE_RHO'):
        env = dict(TRAIN_ENV)
        env.pop(key)
        with pytest.raises(cli.SpecError, match=key):
            cli.check_train_env('gemma', env, mc)
    for bad in ('900', '0', None, 'x'):
        env = dict(TRAIN_ENV, TTD_SAMPLING_PROGRESS_TIMEOUT=bad)
        if bad is None:
            env.pop('TTD_SAMPLING_PROGRESS_TIMEOUT')
        with pytest.raises(cli.SpecError, match='TTD_SAMPLING_PROGRESS_TIMEOUT'):
            cli.check_train_env('gemma', env, mc)
    with pytest.raises(cli.SpecError, match='adv_estimator'):
        cli.check_train_env('gemma', dict(TRAIN_ENV), dict(mc, adv_estimator='entropic_adaptive_beta'))
    assert 'LEARNING_RATE' in cli.check_train_env('gemma', dict(TRAIN_ENV), dict(mc, learning_rate=1.5e-4))[0]
    # Erdős runs use the fixed-alpha estimator: ALPHA is required, the adaptive estimator's RHO is not
    erdos = {k: v for k, v in TRAIN_ENV.items() if k != 'TTD_ADV_PIECEWISE_RHO'}
    erdos.update(TTD_ADV_ESTIMATOR='piecewise_valid_entropic_centered', TTD_ADV_PIECEWISE_ALPHA='1.0')
    assert cli.check_train_env('qwen', erdos, mc) == []
    with pytest.raises(cli.SpecError, match='TTD_ADV_PIECEWISE_ALPHA'):
        cli.check_train_env('qwen', {k: v for k, v in erdos.items() if k != 'TTD_ADV_PIECEWISE_ALPHA'}, mc)


def test_per_model_trainer_keys_do_not_trip_the_agreement_check(block):
    spec, _ = block
    s = train_spec(spec)
    q = s['models']['qwen']
    q.update(kind='farm_train', trainer_url='http://127.0.0.1:9002', state_path='gs://b/qwen-s1/000012',
             backup_db='gs://b/ray-training/qwen-s1/tinker-backup.db',
             learning_rate=1.5e-4)
    envs = {'gemma': dict(TRAIN_ENV), 'qwen': dict(TRAIN_ENV, LEARNING_RATE='1.5e-4', LORA_RANK='32',
                                                    TTD_ENSEMBLE_MODELS='org/qwen:qwen_renderer')}
    env, info, warnings = cli.process_environment(s, envs)
    assert 'LEARNING_RATE' not in env and env['TTD_ADV_PIECEWISE_RHO'] == '0.5' and warnings
    with pytest.raises(cli.SpecError, match='TTD_ADV_PIECEWISE_RHO'):        # still process-wide: must agree
        cli.process_environment(s, {'gemma': dict(TRAIN_ENV), 'qwen': dict(envs['qwen'], TTD_ADV_PIECEWISE_RHO='0.3')})


def test_updates_jsonl_trimmed_to_the_checkpoint_on_resume(tmp_path):
    rows = [dict(model='gemma', update=1, completed_programs=512, jobs=['b:1:j1', 'b:1:j2']),
            dict(model='qwen', update=1, completed_programs=1024, jobs=['b:1:j3', 'b:1:j4'])]
    path = tmp_path / 'updates.jsonl'
    stray = dict(model='gemma', update=2, completed_programs=1536, jobs=['b:1:j5', 'b:1:j6'])      # written, then the process died
    path.write_text(''.join(json.dumps(r) + '\n' for r in [rows[0], stray]))          # and qwen's row was never written
    assert cli._trim_updates(path, rows) == 1
    assert [json.loads(x) for x in path.read_text().splitlines()] == rows
    assert json.loads((tmp_path / 'updates.orphaned.jsonl').read_text()) == stray


def test_train_shim_must_be_fresh_for_a_new_run():
    ok = {'update': 0, 'jobs_stored': 0, 'newest_sampler': 'tinker://x/sampler_weights/000012'}
    cli.check_train_shim_fresh('inkling', 'http://s', 'tinker://x/sampler_weights/000012', status=lambda u: ok)
    for bad in ({'update': 3}, {'jobs_stored': 6}, {'newest_sampler': 'tinker://other'}):
        with pytest.raises(cli.SpecError, match='not fresh'):
            cli.check_train_shim_fresh('inkling', 'http://s', 'tinker://x/sampler_weights/000012',
                                       status=lambda u, b=bad: dict(ok, **b))


def test_train_shim_must_match_the_run_on_resume():
    base = 'tinker://x/sampler_weights/000012'

    def st(**k):
        return lambda u: dict({'update': 2, 'newest_sampler': 'tinker://x/s/momo-2', 'tag': 't'}, **k)
    cli.check_train_shim_resume('inkling', 'http://s', 2, 'tinker://x/s/momo-2', status=st())
    cli.check_train_shim_resume('inkling', 'http://s', 1, 'tinker://x/s/momo-1', status=st())   # lost reply, replayed
    cli.check_train_shim_resume('inkling', 'http://s', 0, base, status=st(update=0, newest_sampler=base))
    for version, sampler, status in ((0, base, st()), (3, 'tinker://x/s/momo-3', st()),
                                     (2, 'tinker://x/s/momo-2', st(newest_sampler='tinker://other'))):
        with pytest.raises(cli.SpecError, match='training shim'):
            cli.check_train_shim_resume('inkling', 'http://s', version, sampler, status=status)
