"""MOMO problem 'janestreet' (Jane Street v4 tree loop, SkyRL agent/js-v4 + ttt_discover 2ec425a), with stub envs:
start rules stay parents (Pool roots_eligible), parent validation before a job is dispatched (failed rules are never
parents), the job step on the parent State, the "Already tried" write-back, the merge of the seeds' start rules, and
the CLI entry. Every other problem is unchanged (the defaults)."""
import asyncio
import json
import sys
import types
from types import SimpleNamespace

import pytest

from tpu.momo import backends, cli
from tpu.momo.backends import ModelSpec
from tpu.momo.pool import ChildResult, ParentResult, Pool, TreeSource
from tpu.momo.runner import JOB_STEP

from test_cli import block   # noqa: E402,F401  (same directory; `block` is a fixture)
from test_cli_env import _envs   # noqa: E402
from test_group_commit import group_run   # noqa: E402
from test_v7 import build7, sources   # noqa: E402


def st(i, value, parents=(), **kw):
    return dict(id=i, code=f'# {i}', value=value, parents=[{'id': p, 'timestep': 0} for p in parents],
                parent_values=[], timestep=-1 if not parents else 0, type='State', **kw)


def js_pool(roots_eligible=True, **kw):
    """Two start rules; A has a strong child a1 (and grandchild a2), B a weak child b1."""
    states = [st('A', 0.50), st('B', 0.90), st('a1', 0.80, ['A']), st('a2', 0.85, ['a1', 'A']), st('b1', 0.10, ['B'])]
    return Pool(states, {'A', 'B'}, {}, {}, 0, {s['id']: 'gemma' for s in states}, {s['id']: 't' for s in states},
                roots_eligible=roots_eligible, **kw)


# ---------------------------------------------------------------- Pool.select with roots_eligible

def test_roots_take_elite_slots_and_block_only_themselves():
    pool = js_pool(pending_cap=9)
    picked = [s['id'] for s in pool.select(4)]
    # elite slot: the best value overall is the start rule B; picking B blocks only B, so its child b1 stays
    # pickable, and picking a2 blocks its lineage (a1) but never the start rule A
    assert picked[0] == 'B'
    assert sorted(picked) == ['A', 'B', 'a2', 'b1']
    assert pool.blocks(pool.by_id['B']) == {'B'}
    assert pool.blocks(pool.by_id['a2']) == {'a2', 'a1'}


def test_fewer_distinct_parents_than_slots_repeat_in_order():
    pool = Pool([st('A', 0.5), st('B', 0.9)], {'A', 'B'}, {}, {}, 0, {'A': 'g', 'B': 'g'}, {'A': 't', 'B': 't'},
                roots_eligible=True)
    picked = [s['id'] for s in pool.select(8)]
    assert picked == ['B', 'A'] * 4
    pool.reserve(picked)                       # both held 4 times (above pending_cap 1): no further job is drawn
    assert pool.select(8) == []
    pool.release(picked)
    assert pool.pending == {}


def test_default_pool_is_the_old_rule():
    pool = js_pool(roots_eligible=False, pending_cap=9)
    picked = [s['id'] for s in pool.select(4)]
    assert picked[0] == 'a2'                   # elite slots skip initial states
    assert len(picked) == len(set(picked)) < 4   # one per lineage (a start rule's lineage holds its whole tree), no repeats
    assert pool.blocks(pool.by_id['B']) == pool.lineage(pool.by_id['B']) == {'B', 'b1'}
    assert 'roots_eligible' not in pool.to_dict()['params'] and 'step_base' not in pool.to_dict()['params']


def test_failed_validation_is_never_a_parent_and_roundtrips():
    pool = js_pool(pending_cap=9, step_base=7)
    pool.apply_validation({'a2': {'ok': False, 'reason': 'nan'}, 'A': {'ok': True}}, failed=['a2'])
    assert pool.by_id['a2']['value'] == 0.0 and pool.validation_failed(pool.by_id['a2'])
    assert not pool.validation_failed(pool.by_id['A'])
    assert 'a2' not in [s['id'] for _, _, s in pool.scores()]
    assert 'a2' not in [s['id'] for s in pool.select(8)]
    again = Pool.from_dict(json.loads(json.dumps(pool.to_dict())))
    assert again.roots_eligible and again.step_base == 7
    assert [s['id'] for s in again.select(8)] == [s['id'] for s in pool.select(8)]
    # without roots_eligible the same grade excludes nothing
    plain = js_pool(roots_eligible=False)
    plain.apply_validation({'a2': {'ok': False}})
    assert 'a2' in [s['id'] for _, _, s in plain.scores()]


# ---------------------------------------------------------------- Pool.from_trees

def _snap(path, roots, others, n):
    path.write_text(json.dumps({'states': roots + others, 'initial_states': roots, 'puct_n': n, 'puct_m': {},
                                'puct_T': sum(n.values())}))
    return str(path)


def test_from_trees_merges_the_seeds_start_rules(tmp_path):
    rule = lambda i, code, **kw: dict(id=i, code=code, value=0.4, timestep=-1, parents=[], **kw)   # noqa: E731
    e = lambda step, member: dict(step=step, change=f'c{step}{member}', status='ok', delta=0.01, member=member)  # noqa: E731
    a = _snap(tmp_path / 'a.json',
              [rule('ra1', 'base', tried=[e(0, 'g'), e(3, 'g')], validation={'ok': True, 'u': 1.0}),
               rule('ra2', 'alt', tried=[])],
              [dict(id='a1', code='x', value=0.5, timestep=0, parents=[{'id': 'ra1', 'timestep': -1}])],
              {'ra1': 4, 'ra2': 1})
    b = _snap(tmp_path / 'b.json',
              [rule('rb1', 'base', tried=[e(5, 'q')]), rule('rb2', 'alt', tried=[e(1, 'q')], validation={'ok': True})],
              [dict(id='b1', code='y', value=0.6, timestep=0, parents=[{'id': 'rb1', 'timestep': -1}])],
              {'rb1': 2, 'rb2': 3})
    srcs = [TreeSource(a, 'ta', 'gemma'), TreeSource(b, 'tb', 'qwen')]
    pool = Pool.from_trees(srcs, roots_eligible=True)
    assert sorted(s['id'] for s in pool.states) == ['a1', 'b1', 'ra1', 'ra2']
    assert pool.initial_ids == {'ra1', 'ra2'}
    assert [x['change'] for x in pool.by_id['ra1']['tried']] == ['c0g', 'c3g', 'c5q']      # tree order
    assert [x['change'] for x in pool.by_id['ra2']['tried']] == ['c1q']
    assert pool.by_id['ra1']['validation'] == {'ok': True, 'u': 1.0}                      # the first one is kept
    assert pool.by_id['ra2']['validation'] == {'ok': True}                                # ... or the one that has it
    assert pool.by_id['b1']['parents'][0]['id'] == 'ra1' and pool.tree['b1'] == 'tb'      # the child follows the kept rule
    assert pool.n == {'ra1': 6, 'ra2': 4} and pool.T == 10
    assert pool.step_base == 6                 # above every seed-run step: all of them are "earlier" for MOMO jobs
    assert pool.lineage(pool.by_id['ra1']) == {'ra1', 'a1', 'b1'}
    # every other problem: start states with their own ids stay apart, nothing is renamed
    plain = Pool.from_trees(srcs)
    assert len(plain.states) == 6 and plain.step_base == 0 and not plain.roots_eligible


def test_from_trees_shared_id_concatenates_tried(tmp_path):
    seed = lambda **kw: dict(id='r', code='base', value=0.4, timestep=-1, **kw)   # noqa: E731
    a = _snap(tmp_path / 'a.json', [seed(tried=[{'step': 0, 'change': 'x'}])], [], {'r': 1})
    b = _snap(tmp_path / 'b.json', [seed(tried=[{'step': 1, 'change': 'y'}], validation={'ok': True})], [], {'r': 1})
    pool = Pool.from_trees([TreeSource(a, 'ta', 'gemma'), TreeSource(b, 'tb', 'qwen')], roots_eligible=True)
    assert [x['change'] for x in pool.by_id['r']['tried']] == ['x', 'y'] and pool.by_id['r']['validation'] == {'ok': True}
    assert pool.n['r'] == 2 and pool.step_base == 2


# ---------------------------------------------------------------- tried write-back

def test_commit_appends_the_rollouts_tried_entries():
    pool = js_pool()
    pool.by_id['A']['tried'] = [{'step': 1, 'change': 'old', 'member': 'gemma'}]
    new = [{'step': 9, 'change': 'n1', 'status': 'ok', 'delta': 0.1}, {'step': 9, 'change': 'n2', 'member': 'x'}]
    pool.commit([ParentResult('A', [ChildResult('# kid', 0.7)], tried=new),
                 ParentResult('B', [ChildResult('', None)])], writer_model={'A': 'qwen', 'B': 'gemma'}, job_id='j1')
    assert [(e['change'], e['member']) for e in pool.by_id['A']['tried']] == [('old', 'gemma'), ('n1', 'qwen'), ('n2', 'x')]
    assert 'tried' not in pool.by_id['B']      # no entries: the dict is not touched
    assert 'member' not in new[0]              # the result's own entries are not changed


class State:
    """ttt_discover State (2ec425a) as far as the hook and the rollout use it."""
    def __init__(self, d):
        self.id, self.code, self.value, self.timestep = d['id'], d.get('code'), d.get('value'), d.get('timestep', 0)
        self.tried = list(d['tried']) if d.get('tried') is not None else None
        self.validation = dict(d['validation']) if d.get('validation') is not None else None


def stub_env(fail=(), graded=None):
    """An env class with JaneStreetEnv's loop attributes; validate_parents as env.validate_states."""
    def validate_parents(states, step, prefetch=False):
        todo = [s for s in {s.id: s for s in states}.values() if not s.validation]
        for s in states:
            s.js_step = step
        for s in todo:
            s.validation = dict(ok=s.id not in fail, step=step)
            if graded is not None:
                graded.append(s.id)
        failed = [s.id for s in {s.id: s for s in states}.values() if not s.validation.get('ok')]
        for s in states:
            if s.id in failed:
                s.value = 0.0
        return dict(graded=len(todo), failed=failed)
    return SimpleNamespace(state_type=State, validate_parents=validate_parents, puct_roots_eligible=True, loop='tree')


@pytest.fixture
def discover(monkeypatch):
    """Stub ttt_discover: the rollout 'env.step' appends two entries to the parent State's tried list."""
    seen = {}

    async def rollout(client, builder, *a, **k):
        state = builder
        seen['js_step'], seen['shown'] = state.js_step, list(state.tried or [])
        if state.tried is None:
            state.tried = []
        state.tried += [dict(step=state.js_step, change='e1', status='ok', delta=0.2),
                        dict(step=state.js_step, change='e2', status='failed', delta=None, reason='nan')]
        return None
    mods = {
        'ttt_discover': types.ModuleType('ttt_discover'),
        'ttt_discover.tinker_utils': types.ModuleType('ttt_discover.tinker_utils'),
        'ttt_discover.tinker_utils.dataset_builder': SimpleNamespace(
            DatasetConfig=lambda **k: SimpleNamespace(**k),
            SingleProblemDataset=lambda **k: SimpleNamespace(_make_env_group_builder=lambda st, n: st)),
        'ttt_discover.tinker_utils.renderers': SimpleNamespace(get_renderer=lambda *a, **k: None),
        'ttt_discover.tinker_utils.misc_utils': SimpleNamespace(get_tokenizer=lambda *a: None),
        'ttt_discover.tinker_utils.state': SimpleNamespace(state_from_dict=lambda d, state_type=None: state_type(d)),
        'ttt_discover.rl': types.ModuleType('ttt_discover.rl'),
        'ttt_discover.rl.train': SimpleNamespace(do_group_rollout_and_filter_constant_reward=rollout),
    }
    mods['ttt_discover.tinker_utils'].renderers = mods['ttt_discover.tinker_utils.renderers']
    for k, v in mods.items():
        monkeypatch.setitem(sys.modules, k, v)
    return seen


SPEC = ModelSpec(model_name='g', renderer_name='r', env_module='m', env_class='E')


def test_rollout_sets_the_job_step_and_returns_only_its_own_tried_entries(discover):
    graded = []
    env = stub_env(graded=graded)
    parent = dict(id='p1', code='x', value=0.5, validation={'ok': True, 'step': 3},
                  tried=[{'step': 2, 'change': 'old', 'member': 'gemma'}])

    async def main():
        token = JOB_STEP.set(41)
        try:
            return await backends._rollout_parent(SPEC, env, None, parent, 2, 12)
        finally:
            JOB_STEP.reset(token)
    res = asyncio.run(main())
    assert discover['js_step'] == 41 and [e['change'] for e in discover['shown']] == ['old']
    assert graded == []                                        # the grade came with the pool dict: nothing is regraded
    assert [e['change'] for e in res.tried] == ['e1', 'e2'] and all(e['step'] == 41 for e in res.tried)
    assert len(parent['tried']) == 1                           # the pool dict changes only at the commit
    pool = Pool([parent], {'p1'}, {}, {}, 0, {'p1': 'gemma'}, {'p1': 't'}, roots_eligible=True)
    pool.commit([res], writer_model='qwen', job_id='j41')
    assert [(e['change'], e['member']) for e in parent['tried']] == [('old', 'gemma'), ('e1', 'qwen'), ('e2', 'qwen')]


def test_rollout_refuses_an_unvalidated_parent_or_a_missing_step(discover):
    env = stub_env()
    run = lambda parent, step: asyncio.run(_with_step(step, backends._rollout_parent(SPEC, env, None, parent, 2, 12)))  # noqa: E731
    with pytest.raises(RuntimeError, match='without a validation grade'):
        run(dict(id='p1', code='x', value=0.5), 4)
    with pytest.raises(RuntimeError, match='no job step'):
        run(dict(id='p1', code='x', value=0.5, validation={'ok': True}), None)
    with pytest.raises(RuntimeError, match='failed its validation'):
        run(dict(id='p1', code='x', value=0.5, validation={'ok': False}), 4)


async def _with_step(step, coro):
    token = JOB_STEP.set(step)
    try:
        return await asyncio.ensure_future(coro)
    finally:
        JOB_STEP.reset(token)


def test_other_envs_get_no_tried_and_need_no_step(discover):
    env = SimpleNamespace(state_type=State)                    # no validate_parents hook
    discover_parent = dict(id='p1', code='x', value=0.5)
    State.js_step = 0                                          # (only so the stub rollout can read it)
    try:
        res = asyncio.run(backends._rollout_parent(SPEC, env, None, discover_parent, 2, 12))
    finally:
        del State.js_step
    assert res.tried is None


def test_parent_validator_grades_copies_and_reports(discover):
    graded = []
    env = stub_env(fail={'bad'}, graded=graded)
    validate = backends.parent_validator(env)
    parents = [dict(id='ok1', code='a', value=0.5), dict(id='bad', code='b', value=0.6),
               dict(id='had', code='c', value=0.7, validation={'ok': True, 'step': 1})]
    out = validate(parents, 9)
    assert graded == ['ok1', 'bad'] and out['graded'] == 2 and out['failed'] == ['bad']
    assert out['validation'] == {'ok1': {'ok': True, 'step': 9}, 'bad': {'ok': False, 'step': 9},
                                 'had': {'ok': True, 'step': 1}}
    assert all('validation' not in p for p in parents[:2]) and parents[1]['value'] == 0.6   # the dicts are not touched
    assert backends.parent_validator(SimpleNamespace(state_type=State)) is None
    assert backends.parent_validator(SimpleNamespace(state_type=State, validate_parents=None)) is None


# ---------------------------------------------------------------- runner: validation before dispatch

def _js_runner(tmp_path, jobs, fail_every, commit):
    kw = dict(name='js')
    if commit == 'group':
        r, log, cfg = group_run(tmp_path, jobs, **kw)
    else:
        r, log, cfg = build7(sources(tmp_path), jobs, tmp_path, **kw)
    r.pool.roots_eligible, r.pool.step_base = True, 100
    calls, failed, dispatched = [], set(), []

    def validate(parents, step):                # runs in a thread, on copies
        assert all(not p.get('validation') for p in parents)
        calls.append((step, [p['id'] for p in parents]))
        bad = [p['id'] for p in parents
               if p['id'] not in r.pool.initial_ids and sum(map(ord, p['id'])) % fail_every == 0]
        failed.update(bad)
        return dict(graded=len(parents), failed=bad,
                    validation={p['id']: dict(ok=p['id'] not in bad, step=step) for p in parents})
    r.validate_parents = validate
    for e in r.exp.values():
        def hook(adapter, parents, _log=dispatched):
            _log.append((JOB_STEP.get(), [(p['id'], dict(p.get('validation') or {})) for p in parents]))
        e.hook = hook
    return r, cfg, calls, failed, dispatched


@pytest.mark.parametrize('commit', ['job', 'group'])
def test_runner_validates_before_dispatch_and_never_expands_a_failed_rule(tmp_path, commit):
    r, cfg, calls, failed, dispatched = _js_runner(tmp_path, 6, fail_every=3, commit=commit)
    out = asyncio.run(r.run())
    assert out['completed_programs'] == cfg.budget_programs
    assert failed and calls                                        # some picks failed and were drawn again
    seen = [(step, pid, v) for step, ps in dispatched for pid, v in ps]
    assert all(v.get('ok') is True for _, _, v in seen)            # every expanded parent holds a passing grade
    assert not failed & {pid for _, pid, _ in seen}
    assert all(r.pool.by_id[i]['value'] == 0.0 and r.pool.validation_failed(r.pool.by_id[i])
               for i in failed if i in r.pool.by_id)
    once = [i for _, ids in calls for i in ids]
    assert len(once) == len(set(once))                             # one validation per rule
    # the job step: step_base + the job's sequence number, the same for all its parents; a grade is made at the
    # step of the job being drawn, so never after the step that shows it
    assert {step for step, _, _ in seen} <= {100 + q for q in range(1, r._seq + 1)}
    assert all(v['step'] <= step for step, _, v in seen)
    assert min(step for step, _ in calls) == 101


def test_runner_stops_when_the_hook_raises(tmp_path):
    r, cfg, *_ = _js_runner(tmp_path, 2, fail_every=3, commit='job')

    def boom(parents, step):
        raise RuntimeError('janestreet: a start rule fails its validation stretch')
    r.validate_parents = boom
    with pytest.raises(RuntimeError, match='start rule fails'):
        asyncio.run(r.run())
    assert r.pool.pending == {}


# ---------------------------------------------------------------- CLI

def test_cli_problem_entry():
    assert cli.PROBLEM_ENV['janestreet'] == 'janestreet_online_update'
    assert cli.ENV_CLASSES['janestreet_online_update'] == ('tpu.science.janestreet.env', 'JaneStreetEnv')
    assert cli.PREFLIGHT_FAMILY['janestreet'] == 'janestreet'
    assert cli.ROOTS_ELIGIBLE_PROBLEMS == {'janestreet'}


JS = {'TTD_ENV': 'janestreet_online_update', 'TTD_EVAL_BACKEND': 'farm', 'TTD_JS_LOOP': 'tree', 'NUM_CPUS_PER_TASK': '1',
      'JANESTREET_DIGEST_DIR': '/R/js_digests', 'JANESTREET_INITIAL_RULE': '/R/rule.py',
      'TTD_JS_ROOT_EXPECT_U': 'rule:1,1,1'}


def test_cli_environment_guards_and_passes_the_js_keys(block):
    spec = dict(block[0], problem='janestreet')
    envs = lambda **over: _envs(gemma=dict(JS, **over.get('gemma', {})), qwen=dict(JS, **over.get('qwen', {})))  # noqa: E731
    env, _, warnings = cli.process_environment(spec, envs())
    for k in ('TTD_JS_LOOP', 'JANESTREET_DIGEST_DIR', 'JANESTREET_INITIAL_RULE', 'TTD_JS_ROOT_EXPECT_U',
              'TTD_EVAL_BACKEND', 'TTD_ANSWER_ONLY_CODE'):
        assert env[k] == dict(JS, TTD_ANSWER_ONLY_CODE='1')[k], k
    assert warnings == []
    # process-wide: the models must agree on every JANESTREET_* / TTD_JS_* key
    for key in ('JANESTREET_DIGEST_DIR', 'TTD_JS_ROOT_EXPECT_U'):
        with pytest.raises(cli.SpecError, match=key):
            cli.process_environment(spec, envs(qwen={key: 'other'}))
    for over, msg in (({'TTD_ENV': 'science_routing'}, 'does not match problem'),
                      ({'TTD_JS_LOOP': 'champion'}, 'TTD_JS_LOOP=tree'),
                      ({'TTD_EVAL_BACKEND': 'hybrid'}, 'TTD_EVAL_BACKEND=farm')):
        with pytest.raises(cli.SpecError, match=msg):
            cli.process_environment(spec, envs(gemma=over, qwen=over))
    both = envs()
    for e in both.values():
        del e['TTD_JS_LOOP']
    with pytest.raises(cli.SpecError, match='TTD_JS_LOOP=tree'):
        cli.process_environment(spec, both)
    # the farm backend passes the model spec check (only tpu.science.training_env envs need 'local')
    ms = cli.model_spec_from_env(envs()['qwen'], 'qwen')
    assert (ms.env_module, ms.env_class, ms.eval_backend, ms.answer_family) == \
        ('tpu.science.janestreet.env', 'JaneStreetEnv', 'farm', 'qwen')
    # the other problems' environments are checked as before
    assert cli.process_environment(block[0], _envs())[2] == []


def test_cli_pool_is_roots_eligible_only_for_janestreet(block):
    spec, write = block
    assert not cli.load_pool(spec).roots_eligible
    js = dict(spec, problem='janestreet')
    assert cli.load_pool(js).roots_eligible
    assert cli.load_spec(write(js))['problem'] == 'janestreet'
    assert cli.main([write(js), '--validate-only', '--static']) == 0


def test_attach_parent_validation(discover):
    env = stub_env()
    spec = {'problem': 'janestreet', 'models': {'gemma': {'kind': 'farm'}, 'qwen': {'kind': 'farm'}}}
    exps = {'gemma': SimpleNamespace(_env_type=env), 'qwen': SimpleNamespace(units={'a': SimpleNamespace(_env_type=env)})}
    runner = SimpleNamespace(pool=js_pool(), validate_parents=None)
    cli.attach_parent_validation(runner, spec, exps)
    assert runner.validate_parents([dict(id='x', code='c', value=1.0)], 5)['validation'] == {'x': {'ok': True, 'step': 5}}
    # a pool and env classes that disagree (TTD_JS_LOOP not 'tree' at import, or a resumed out_dir of another problem)
    for pool, envs in ((js_pool(roots_eligible=False), exps),
                       (js_pool(), {'gemma': SimpleNamespace(_env_type=SimpleNamespace(state_type=State))}),
                       (js_pool(), {})):
        with pytest.raises(cli.SpecError, match='roots_eligible'):
            cli.attach_parent_validation(SimpleNamespace(pool=pool, validate_parents=None), spec, envs)
    with pytest.raises(cli.SpecError, match='farm models only'):
        cli.attach_parent_validation(SimpleNamespace(pool=js_pool(), validate_parents=None),
                                     dict(spec, models={'gemma': {'kind': 'farm'}, 'inkling': {'kind': 'tinker'}}), exps)
    # every other problem: nothing is set
    plain = SimpleNamespace(pool=js_pool(roots_eligible=False), validate_parents=None)
    cli.attach_parent_validation(plain, {'problem': 'circuit', 'models': spec['models']},
                                 {'gemma': SimpleNamespace(_env_type=SimpleNamespace(state_type=State))})
    assert plain.validate_parents is None
