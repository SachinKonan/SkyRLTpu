"""Jane Street v4 (tree loop, "validation on parents"), env side: reward from the mean of the two hidden-test u,
a failure on either stretch fails the child, validation graded only for parents and cached per rule, the start pool,
the "Already tried" list and the CHANGE: line, and the prompt, end to end through the real env class."""
from __future__ import annotations

import asyncio
import math
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

TEST_U = dict(p997=0.97, p1097=1.045, p1197=1.130, p1297=1.097)
RULE = '''import numpy as np

def init_memory(params, tools):
    return {"step": 0}

def adapt(params, memory, day, tools, key):
    return params, memory
'''


def rule(tag):
    return RULE + f'\n# {tag}\n'


class Farm:
    """grade(code, key, episode) stub: u = TEST_U[episode] + delta(code); records every call. A code containing
    'FAIL:<episode>' fails there with a pass-cap error."""
    def __init__(self, delta=lambda code: 0.0):
        self.delta, self.calls = delta, []

    def __call__(self, code, key, episode):
        self.calls.append((code, episode))
        if f'FAIL:{episode}' in code:
            return dict(status='resource_exceeded', window=episode, summary=dict(failure=dict(
                message='requested 3.35 passes; limit 3.0 per network per morning')), metrics={}), False
        u = TEST_U[episode] + self.delta(code)
        r2 = 0.018 + 0.003 * u
        sse = daily_sse(r2, code + episode)
        return dict(status='ok', window=episode, weighted_r2=r2, u=u, reward=0.5,
                    daily_r2=[0.02] * N_DAYS, daily_sse=sse, daily_energy=[1.0] * N_DAYS,
                    calibration=CAL_SUMMARY, digest=make_digest(r2, sse, diagnostics=episode == 'p1297'),
                    feedback=f'=== Evaluator feedback ===\nclues of {episode}\n=== end feedback ==='), False


N_DAYS = 30


def daily_sse(r2, salt):
    """Per-day sse with day noise (sums to (1 - r2) * N_DAYS, energy 1 per day)."""
    rng = np.random.default_rng(abs(hash(salt)) % 2**32)
    noise = 0.01 * rng.standard_normal(N_DAYS)
    return list((1 - r2) + noise - noise.mean())


CALIBRATION = dict(r2_base=0.021, r2_noadapt=0.018, sha256='c', base_day_sse=daily_sse(0.021, 'base'),
                   base_day_energy=[1.0] * N_DAYS, noadapt_day_sse=daily_sse(0.018, 'noadapt'),
                   tercile_cutoffs=[0.8, 1.2])


CAL_BYTES = __import__('json').dumps(CALIBRATION).encode()
# what grade.py's calibration_of really returns: a summary + the sha256 of the full file (12-13 crash: render_v4 got this)
CAL_SUMMARY = dict(r2_base=0.021, r2_noadapt=0.018, first=1, last=N_DAYS, pass_cap=3.0, device_kind='TPU v6 lite',
                   jax_version='0.4.38', sha256=__import__('hashlib').sha256(CAL_BYTES).hexdigest())


def make_digest(r2, sse, diagnostics=False):
    """Shape of evaluator.jsonline.feedback.digest(record) (v4 evaluator, envsjs 227703f)."""
    n = len(sse)
    d = dict(status='ok', weighted_r2=r2, drift=None, diagnostics=None, sse=list(sse), energy=[1.0] * n,
             fy=[0.02] * n, ff=[0.03] * n, prev_target_sd=[0.5 + i / n for i in range(n)],
             sse_before_update=[None] * n, prev_sse_after_update=[None] * n)
    if diagnostics:
        d.update(sse_before_update=[x + 0.001 for x in sse], prev_sse_after_update=[x - 0.001 for x in sse],
                 diagnostics=dict(clip_calls=10, clip_active=7))
    return d


@pytest.fixture
def E(monkeypatch):
    pytest.importorskip('ttt_discover')
    from tpu.science.janestreet import env as E
    for k in ('JANESTREET_INITIAL_RULE', 'JANESTREET_ROOT_RULES', 'TTD_JS_ROOT_EXPECT_U', 'TTD_ANSWER_MODEL_FAMILY'):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv('TTD_JS_LOOP', 'tree')
    monkeypatch.setattr(E, '_VALIDATION', {})
    monkeypatch.setattr(E, '_ROOTS', [])
    monkeypatch.setattr(E, '_STORE', {})
    monkeypatch.setattr(E, '_STORE_DIR', [None])
    # the client resolves summary -> full calibration from its shipped copies: give it the stub's (same name per window)
    caldir = Path(tempfile.mkdtemp())
    for w in ('p1097', 'p1197', 'p1297'):
        (caldir / Path(E.S.window(w)['calibration']).name).write_bytes(CAL_BYTES)
    monkeypatch.setattr(E, 'CALIBRATION_DIR', caldir)
    monkeypatch.setattr(E, '_FULL_CAL', {})
    # the class reads TTD_JS_LOOP at import (as the client does at start): set the v4 class attributes here
    monkeypatch.setattr(E.JaneStreetEnv, 'loop', 'tree')
    monkeypatch.setattr(E.JaneStreetEnv, 'episode_rotation', ())
    monkeypatch.setattr(E.JaneStreetEnv, 'puct_roots_eligible', True)
    monkeypatch.setattr(E.JaneStreetEnv, 'create_initial_states', staticmethod(lambda problem_type='': E.root_states()))
    monkeypatch.setattr(E.JaneStreetEnv, 'validate_parents', staticmethod(E.validate_states))
    return E


def use_farm(E, monkeypatch, farm):
    real = E.grade_code
    monkeypatch.setattr(E, 'grade_code', lambda code, episode, grade=None: real(code, episode, grade=farm))
    return farm


def sig(u):
    return max(1e-6, 1 / (1 + math.exp(-4 * (u - 1))))


# ---- reward = sigmoid of the mean of the two hidden-test u ------------------------------------------

def test_reward_is_sigmoid_of_the_mean_hidden_test_u(E, monkeypatch):
    assert E.TEST == ('p1097', 'p1197') and E.VALIDATION == 'p1297'
    farm = use_farm(E, monkeypatch, Farm(lambda c: 0.01 if 'better' in c else 0.0))
    parent = SimpleNamespace(construction=[TEST_U['p1097'], TEST_U['p1197']])
    row = E.grade_tree_child(rule('better'), parent)
    u_test = (TEST_U['p1097'] + TEST_U['p1197']) / 2 + 0.01
    assert row['correctness'] == 1.0 and row['reward'] == pytest.approx(sig(u_test)) == row['raw_score']
    assert row['result_construction'] == pytest.approx([TEST_U['p1097'] + 0.01, TEST_U['p1197'] + 0.01])
    assert row['delta_u_test'] == pytest.approx(0.01) and row['metrics']['janestreet/delta_u_test'] == \
        pytest.approx(0.01)
    assert sorted(e for _, e in farm.calls) == ['p1097', 'p1197']        # never p997, never the validation days
    assert E.parse_test(row['stdout'])['u_test'] == pytest.approx(u_test)
    assert 'clues of' not in row['stdout']                                # hidden test: score only
    assert E.reward_from_u(1.0) == 0.5 and E.reward_from_u(-500) == 1e-6
    assert E.reward_from_u(float('nan')) == 1e-6 and E.reward_from_u(float('-inf')) == 1e-6
    assert E.reward_from_u(1e9) == pytest.approx(1.0)


@pytest.mark.parametrize('where', ['p1097', 'p1197'])
def test_a_failure_on_either_hidden_stretch_fails_the_child(E, monkeypatch, where):
    use_farm(E, monkeypatch, Farm())
    row = E.grade_tree_child(rule(f'FAIL:{where}'), SimpleNamespace(construction=[1.0, 1.0]))
    assert row['correctness'] == 0.0 and row['reward'] == 0.0 and row['result_construction'] is None
    assert row['metrics']['janestreet/failed_stretch'] == where
    assert row['metrics']['janestreet/failure_reason'] == 'over the pass limit'


def test_static_rejection_is_a_failure_with_reason(E, monkeypatch):
    farm = use_farm(E, monkeypatch, Farm())
    row = E.grade_tree_child('x = 1\n' * 1000, SimpleNamespace(construction=[1.0, 1.0]))
    assert row['correctness'] == 0.0 and farm.calls == []
    assert row['reason'] == 'over the 4,000-character limit'


# ---- validation: parents only, cached per rule ---------------------------------------------------------

def test_validation_only_for_parents_and_cached(E, monkeypatch):
    from ttt_discover.tinker_utils.state import State
    farm = use_farm(E, monkeypatch, Farm())
    a = State(timestep=2, construction=[1.0, 1.1], code=rule('a'), value=0.6)
    b = State(timestep=2, construction=[1.0, 1.1], code=rule('b'), value=0.6)
    out = E.validate_states([a, a, b], step=3)
    assert out == dict(graded=2, failed=[])
    assert [e for _, e in farm.calls] == ['p1297', 'p1297']
    assert a.validation['ok'] and a.validation['u'] == pytest.approx(TEST_U['p1297'])
    assert 'clues of p1297' in a.validation['feedback'] and a.js_step == 3
    E.validate_states([a, b], step=4)                       # same states again: no regrade
    c = State(timestep=3, construction=[1.0, 1.1], code=rule('a'), value=0.6)
    E.validate_states([c], step=5)                          # same source on a new state: process cache
    assert len(farm.calls) == 2 and c.validation['u'] == a.validation['u']
    back = State.from_dict(a.to_dict())
    assert back.validation['feedback'] == a.validation['feedback']
    # the child path never grades the validation stretch
    E.grade_tree_child(rule('child'), a)
    assert [e for _, e in farm.calls].count('p1297') == 2


def test_failed_validation_reported_and_root_failure_is_fatal(E, monkeypatch):
    from ttt_discover.tinker_utils.state import State
    use_farm(E, monkeypatch, Farm())
    bad = State(timestep=2, construction=[1.0, 1.1], code=rule('FAIL:p1297'), value=0.6)
    out = E.validate_states([bad], step=1)
    assert out['failed'] == [bad.id] and bad.validation['reason'] == 'over the pass limit'
    root = State(timestep=-1, construction=[1.0, 1.1], code=rule('root FAIL:p1297'), value=0.5)
    with pytest.raises(RuntimeError, match='start rule'):
        E.validate_states([root], step=0)


# ---- start pool ----------------------------------------------------------------------------------------

def test_root_states_baseline_plus_initial_rule(E, monkeypatch, tmp_path):
    use_farm(E, monkeypatch, Farm(lambda c: 0.0 if c == E.S.SEED_RULE.read_text() else 0.05))
    # the baseline rule must give u = 1 on every stretch: make the stub do that for the seed source
    seed = E.S.SEED_RULE.read_text()
    real = Farm.__call__

    def call(self, code, key, episode):
        r, hit = real(self, code, key, episode)
        if code == seed and r['status'] == 'ok':
            r['u'] = 1.0
        return r, hit
    monkeypatch.setattr(Farm, '__call__', call)
    q = tmp_path / 'qwen_s1_2pass_slim.txt'
    q.write_text(rule('qwen'))
    monkeypatch.setenv('JANESTREET_INITIAL_RULE', str(q))
    monkeypatch.setenv('TTD_JS_ROOT_EXPECT_U', 'qwen_s1_2pass_slim:%r,%r,%r' % (
        TEST_U['p1097'] + 0.05, TEST_U['p1197'] + 0.05, TEST_U['p1297'] + 0.05))
    states = E.JaneStreetEnv.create_initial_states('')
    assert [s.code for s in states] == [seed, rule('qwen')] and all(s.timestep == -1 for s in states)
    assert states[0].value == 0.5 and states[1].value == pytest.approx(sig((TEST_U['p1097'] + TEST_U['p1197']) / 2
                                                                          + 0.05))
    assert all(s.validation['ok'] and s.tried == [] for s in states)
    assert E.JaneStreetEnv.puct_roots_eligible and E.JaneStreetEnv.episode_rotation == ()
    # a wrong recorded u is refused
    monkeypatch.setattr(E, '_ROOTS', [])
    monkeypatch.setenv('TTD_JS_ROOT_EXPECT_U', 'qwen_s1_2pass_slim:1,1,1')
    with pytest.raises(RuntimeError, match='recorded u'):
        E.root_states()


# ---- CHANGE: line + "Already tried" ---------------------------------------------------------------------

@pytest.mark.parametrize('content,family,want', [
    ('<think>CHANGE: wrong one</think>\nCHANGE: halve the learning rate\nBecause...\n```python\nx=1\n```',
     'qwen', 'halve the learning rate'),
    ('thinking<channel|>**CHANGE:** add a third replay day (2 -> 3 passes)\n```python\nx\n```', 'gemma',
     'add a third replay day (2 -> 3 passes)'),
    ('CHANGE:   clip   at 0.5  \n```python\n# CHANGE: not this\n```', '', 'clip at 0.5'),
    ('```python\n# CHANGE: inside code only\n```', '', None),
    ('No tag here.\n```python\nx\n```', 'qwen', None),
    ('change: lower-case tag ok', '', 'lower-case tag ok'),
])
def test_parse_change(E, content, family, want):
    assert E.parse_change(content, family) == want


def test_parse_change_caps_length(E):
    got = E.parse_change('CHANGE: ' + 'word ' * 100)
    assert len(got) <= E.CHANGE_MAX_CHARS and got.endswith('...')


def test_tried_list_rendering(E):
    entries = []
    for i, d in enumerate([0.01, -0.02, 0.004, -0.04, 0.0, 0.02, -0.001, 0.003, 0.006, -0.03, 0.015]):
        entries.append(dict(step=1 + i // 6, change=f'edit {i}', delta=d, status='ok', reason=''))
    entries += [dict(step=2, change='fourth loss_and_grad call', delta=None, status='resource_exceeded',
                     reason='over the pass limit'),
                dict(step=2, change='another pass', delta=None, status='resource_exceeded',
                     reason='over the pass limit'),
                dict(step=2, change='long rule', delta=None, status='compile_error',
                     reason='over the 4,000-character limit'),
                dict(step=5, change='this step', delta=0.5, status='ok', reason='')]   # not earlier: hidden
    text = E.render_tried(entries, before_step=5)
    lines = text.split('\n')
    assert lines[0].startswith('14 earlier edits of this rule: 11 scored, 3 failed.')
    items = lines[1:]
    assert len(items) == E.TRIED_MAX
    assert 'this step' not in text
    assert items[0] == '- edit 5: +0.020' and items[1] == '- edit 10: +0.015'          # best first
    assert '- edit 3: -0.040' in items and '- edit 9: -0.030' in items                 # the 2 worst
    assert '- long rule: failed, over the 4,000-character limit' in items
    assert '- another pass: failed, over the pass limit' in items                      # newest per reason
    assert '- fourth loss_and_grad call: failed, over the pass limit' in items          # most recent fill
    scored = [float(x.rsplit(': ', 1)[1]) for x in items if 'failed' not in x]
    assert scored == sorted(scored, reverse=True)                                       # scored, then failures
    assert E.render_tried([], 3).startswith('None yet')
    assert E.render_tried(entries, before_step=1).startswith('None yet')


def test_env_records_children_on_the_parent_and_renders_them_next_step(E, monkeypatch):
    from ttt_discover.tinker_utils.state import State
    use_farm(E, monkeypatch, Farm(lambda c: 0.02 if 'good' in c else -0.03 if 'bad' in c else -0.01))
    monkeypatch.setenv('TTD_ANSWER_MODEL_FAMILY', 'qwen')
    # the parent was graded as a child of a grandparent (its hidden-test digests + its parent's sha), then picked
    grand = State(timestep=-1, construction=[TEST_U['p1097'], TEST_U['p1197']], code=rule('grand'), value=0.6)
    E.grade_test(rule('grand'))
    E.validate_states([grand], step=0)
    row = E.grade_tree_child(rule('parent'), grand)
    parent = State(timestep=0, construction=row['result_construction'], code=rule('parent'), value=row['reward'],
                   observation=row['stdout'])
    assert E.parse_test(parent.observation)['parent_sha'] == E.source_sha(rule('grand'))
    E.validate_states([parent], step=1)

    class Renderer:
        def get_stop_sequences(self):
            return []

        def parse_response(self, action):
            return dict(content=action), True

    sampler = SimpleNamespace(staged=[], failed=0)
    sampler.update_states = lambda states, parents, save=False: sampler.staged.extend(states)
    sampler.record_failed_rollout = lambda p: setattr(sampler, 'failed', sampler.failed + 1)
    cfg = SimpleNamespace(convo_prefix=None, timeout=60.0, num_cpus_per_task=1, eval_backend='farm', eval_timeout=60,
                          log_path='', problem_type='', member_tag='m0')

    def make():
        env = E.JaneStreetEnv.__new__(E.JaneStreetEnv)
        E.Environment.__init__(env, Renderer(), parent, sampler, cfg)
        return env

    env = make()
    prompt1 = env.get_question()
    u_parent = (TEST_U['p1097'] + TEST_U['p1197']) / 2 - 0.01        # the stub farm: -0.01 for non-'good' code
    # the real render_v4 (envsjs 227703f) on v4-shaped digests: parent vs its earlier rule, no tried list yet
    assert prompt1.count('## Feedback on the parent rule') == 1 and '"Earlier rule" = ' in prompt1
    import re
    score = re.search(r'Score (\d\.\d{3})\. Change from the earlier rule: ', prompt1)
    assert score and float(score.group(1)) == pytest.approx(u_parent, abs=6e-4)
    assert '1. Overall: ' in prompt1 and 'clipped on 70% of its calls' in prompt1
    assert '### Already tried' not in prompt1 and 'CHANGE: <your edit' in prompt1
    assert prompt1.index(rule('parent').strip()) < prompt1.index('## Feedback on the parent rule') < \
        prompt1.index('## What to return')
    assert 'clues of p1' not in prompt1                      # the old feedback blocks are not shown
    replies = ['</think>CHANGE: good edit\n```python\n' + rule('good') + '```',
               '</think>CHANGE: bad edit\n```python\n' + rule('bad') + '```',
               '</think>CHANGE: too many passes\n```python\n' + rule('FAIL:p1197') + '```',
               '</think>no code at all']
    for reply in replies:
        asyncio.run(make().step(reply, 1))
    assert [e['change'] for e in parent.tried] == ['good edit', 'bad edit', 'too many passes']
    assert parent.tried[0]['delta'] == pytest.approx(0.03) and parent.tried[1]['delta'] == pytest.approx(-0.02) and parent.tried[2]['reason'] == 'over the pass limit'
    assert len(sampler.staged) == 2 and sampler.failed == 2
    child = sampler.staged[0]
    assert child.value == pytest.approx(sig((TEST_U['p1097'] + TEST_U['p1197']) / 2 + 0.02))
    assert E.parse_test(child.observation)['delta'] == pytest.approx(0.03)
    assert env.get_question() == prompt1                    # rendered once per env (same step)
    E.validate_states([parent], step=2)                     # next step
    prompt2 = make().get_question()
    assert ('### Already tried from this rule (hidden-test result for each)\n- good edit: +0.030 (better)\n'
            '- bad edit: -0.020 (worse)\n- too many passes: failed, over the pass limit') in prompt2
    back = State.from_dict(parent.to_dict())
    assert back.tried == parent.tried


def test_prompt_needs_validation_first(E, monkeypatch):
    from ttt_discover.tinker_utils.state import State
    parent = State(timestep=0, construction=[1.0, 1.1], code=rule('p'), value=0.6)
    env = E.JaneStreetEnv.__new__(E.JaneStreetEnv)
    env.initial_state = parent
    with pytest.raises(RuntimeError, match='validation'):
        env.get_question()


def test_v2_v3_loops_have_no_v4_hooks(monkeypatch):
    """Imported without TTD_JS_LOOP=tree (v2/v3), the class carries no v4 hook: the loop runs as before."""
    import importlib
    pytest.importorskip('ttt_discover')
    monkeypatch.setenv('TTD_JS_LOOP', 'champion')
    from tpu.science.janestreet import env as E
    fresh = importlib.reload(E)
    try:
        cls = fresh.JaneStreetEnv
        assert cls.validate_parents is None and cls.create_initial_states is None
        assert cls.puct_roots_eligible is False and cls.episode_rotation == fresh.PRACTICE
        monkeypatch.setenv('TTD_JS_LOOP', 'tree')
        cls = importlib.reload(E).JaneStreetEnv
        assert cls.validate_parents is not None and cls.create_initial_states is not None
        assert cls.puct_roots_eligible is True and cls.episode_rotation == ()
    finally:
        monkeypatch.delenv('TTD_JS_LOOP')
        importlib.reload(E)


def test_tree_files_stay_outside_the_family_hash(E):
    """env.py is client-only: the v4 loop changes nothing the farms hash (no farm redeploy)."""
    names = [p.name for p in E.S.family_files()]
    assert 'env.py' not in names and 'settings.py' in names


# ---- v4 evaluator interface (envsjs): digests, diagnostics on validation only, render_v4 ---------------------------

def v4_farm(E, monkeypatch, delta=lambda code: 0.0):
    """A Farm whose results carry a per-stretch digest, as envsjs's v4 evaluator; settings name VALIDATION."""
    farm = Farm(delta)
    real = Farm.__call__
    seen = []

    def call(self, code, key, episode):
        r, hit = real(self, code, key, episode)
        if r['status'] == 'ok':
            r['digest'] = dict(window=episode, code=E.source_sha(code)[:8])
        return r, hit
    monkeypatch.setattr(Farm, '__call__', call)
    monkeypatch.setattr(E.S, 'VALIDATION', 'p1297', raising=False)
    return use_farm(E, monkeypatch, farm), seen


def test_diagnostics_requested_only_on_validation_with_the_v4_evaluator(E, monkeypatch):
    assert not E.diagnostics_episode('p1297') or getattr(E.S, 'VALIDATION', None)
    monkeypatch.setattr(E.S, 'VALIDATION', 'p1297', raising=False)
    assert E.diagnostics_episode('p1297') and not E.diagnostics_episode('p1097')
    sent = []

    class T:
        results = {}

        def grade_sync(self, request):
            sent.append(request)
            return dict(status='ok')
    import tpu.science.grading_transport as GT
    monkeypatch.setattr(GT.GradingTransport, 'instance', classmethod(lambda cls: T()))
    E.grade_farm('src', 'k1', 'p1297')
    E.grade_farm('src', 'k2', 'p1097')
    assert sent[0].spec.get('diagnostics') is True and 'diagnostics' not in sent[1].spec
    # the validation grade's request id differs from a plain grade of the same window
    assert E.cache_key('src', 'p1297', replica='diagnostics2') != E.cache_key('src', 'p1297')
    keys = []
    monkeypatch.setattr(E, 'grade_farm', None)
    E.grade_code(RULE, 'p1297', grade=lambda c, k, e: (keys.append(k), Farm()(c, k, e))[1])
    assert keys == [E.cache_key(RULE, 'p1297', replica='diagnostics2')]
    assert sent[0].time_cap_s == sent[1].time_cap_s + E.VALIDATION_EXTRA_S


def test_digest_store_survives_a_restart_and_validation_is_graded_once(E, monkeypatch, tmp_path):
    from ttt_discover.tinker_utils.state import State
    farm, _ = v4_farm(E, monkeypatch)
    E.set_digest_dir(str(tmp_path / 'dig'))
    a = State(timestep=2, construction=[1.0, 1.1], code=rule('a'), value=0.6)
    E.grade_tree_child(rule('a'), SimpleNamespace(code=rule('p'), construction=[1.0, 1.0]))
    E.validate_states([a], step=1)
    sha = E.source_sha(rule('a'))
    assert set(json_load(tmp_path / 'dig' / f'{sha}.json')['digests']) == {'p1097', 'p1197', 'p1297'}
    n = len(farm.calls)
    # "restart": empty process caches, same directory -> no regrade
    monkeypatch.setattr(E, '_VALIDATION', {})
    monkeypatch.setattr(E, '_STORE', {})
    b = State(timestep=2, construction=[1.0, 1.1], code=rule('a'), value=0.6)
    E.validate_states([b], step=2)
    assert len(farm.calls) == n and b.validation['u'] == a.validation['u']
    assert E.digest_of(sha, 'p1297') == dict(window='p1297', code=sha[:8])


def json_load(path):
    import json
    return json.loads(path.read_text())


def test_concurrent_validation_of_one_rule_is_one_grade(E, monkeypatch):
    import threading
    import time
    farm = Farm()
    gate = threading.Event()

    def slow(code, key, episode):
        gate.wait(5)
        return farm(code, key, episode)
    use_farm(E, monkeypatch, slow)
    out = []
    threads = [threading.Thread(target=lambda: out.append(E.grade_validation(rule('x')))) for _ in range(4)]
    for t in threads:
        t.start()
    time.sleep(0.2)
    gate.set()
    for t in threads:
        t.join()
    assert len(farm.calls) == 1 and len(out) == 4 and all(o['u'] == out[0]['u'] for o in out)


def test_failed_validation_sets_value_zero_and_prefetch_tolerates_roots(E, monkeypatch):
    from ttt_discover.tinker_utils.state import State
    use_farm(E, monkeypatch, Farm())
    bad = State(timestep=2, construction=[1.0, 1.1], code=rule('FAIL:p1297'), value=0.6)
    E.validate_states([bad], step=1, prefetch=True)
    assert bad.value == 0.0 and not hasattr(bad, 'js_step')
    root = State(timestep=-1, construction=[1.0, 1.1], code=rule('r FAIL:p1297'), value=0.5)
    assert E.validate_states([root], step=1, prefetch=True)['failed'] == [root.id]   # no raise in the prefetch
    assert root.value == 0.5


def test_prompt_uses_render_v4_with_parent_and_earlier_rule_digests(E, monkeypatch, tmp_path):
    from ttt_discover.tinker_utils.state import State
    v4_farm(E, monkeypatch, lambda c: 0.02 if 'child' in c else 0.0)
    got = {}

    def render_v4(**kw):
        got.update(kw)
        return '## Feedback on the parent rule\nRENDERED-V4'
    from tpu.science.janestreet.evaluator.jsonline import feedback as FB
    monkeypatch.setattr(FB, 'render_v4', render_v4, raising=False)
    root = State(timestep=-1, construction=[TEST_U['p1097'], TEST_U['p1197']], code=rule('root'), value=0.5,
                 observation=E.test_header(1.08), tried=[])
    for w in E.TEST:
        E.grade_code(rule('root'), w)
    E.validate_states([root], step=0)
    row = E.grade_tree_child(rule('child'), root)
    child = State(timestep=0, construction=row['result_construction'], code=rule('child'), value=row['reward'],
                  observation=row['stdout'],
                  tried=[dict(step=0, change='x', delta=0.01, status='ok', reason=''),
                         dict(step=0, change='y', delta=None, status='timeout', reason='over the time limit')])
    E.validate_states([child], step=1)
    env = E.JaneStreetEnv.__new__(E.JaneStreetEnv)
    env.initial_state = child
    prompt = env.get_question()
    assert 'RENDERED-V4' in prompt and 'CHANGE: <your edit' in prompt and rule('child').strip() in prompt
    rs, cs = E.source_sha(rule('root')), E.source_sha(rule('child'))
    assert got['validation'] == E.digest_of(cs, 'p1297') and got['validation_parent'] == E.digest_of(rs, 'p1297')
    assert [t[0] for t in got['tests']] == [E.digest_of(cs, w) for w in E.TEST]
    assert [t[1] for t in got['tests']] == [E.digest_of(rs, w) for w in E.TEST]
    assert got['validation_calibration']['r2_base'] == 0.021
    assert got['tried'] == [('x', 0.01, None), ('y', None, 'over the time limit')]
    # a root is compared with the baseline: no earlier-rule digests
    env2 = E.JaneStreetEnv.__new__(E.JaneStreetEnv)
    env2.initial_state = root
    env2.get_question()
    assert got['validation_parent'] is None and [t[1] for t in got['tests']] == [None, None]


def test_prompt_regrades_missing_digests_after_a_restart_without_a_store(E, monkeypatch):
    """Roots are graded at sampler start; if their digests were never written to disk, a restarted client regrades
    them (bitwise reproducible) instead of refusing the prompt."""
    from ttt_discover.tinker_utils.state import State
    farm = use_farm(E, monkeypatch, Farm())
    root = State(timestep=-1, construction=[TEST_U['p1097'], TEST_U['p1197']], code=rule('root'), value=0.5,
                 observation=E.test_header(1.08), tried=[])
    E.validate_states([root], step=0)
    monkeypatch.setattr(E, '_STORE', {})                 # restart: nothing on disk, nothing in memory
    env = E.JaneStreetEnv.__new__(E.JaneStreetEnv)
    env.initial_state = root
    root.js_step = 1
    n = len(farm.calls)
    prompt = env.get_question()
    assert '## Feedback on the parent rule' in prompt
    assert sorted(e for _, e in farm.calls[n:]) == ['p1097', 'p1197', 'p1297']


def test_digest_store_creates_its_directory(E, monkeypatch, tmp_path):
    """JANESTREET_DIGEST_DIR comes from the profile and may not exist yet (12-13 launch: first write crashed the client)."""
    monkeypatch.setattr(E, '_STORE_DIR', [str(tmp_path / 'not' / 'yet')])
    E.save_digest(rule('x'), 'p1097', dict(a=1), dict(r2_base=0.02))
    assert (tmp_path / 'not' / 'yet' / (E.source_sha(rule('x')) + '.json')).is_file()


def test_real_shipped_calibrations_match_the_settings_and_render_from_a_summary(monkeypatch):
    """12-13 launch crash: render_v4 got result['calibration'] (a summary) and needed base_day_sse. The client now loads
    the shipped full file, verified by the summary's sha256; with the REAL v4 calibrations, render_v4 runs."""
    import hashlib
    import json
    pytest.importorskip('ttt_discover')
    from tpu.science.janestreet import env as E
    from tpu.science.janestreet.evaluator.jsonline.feedback import render_v4
    monkeypatch.setattr(E, '_FULL_CAL', {})
    full = {}
    for w in E.TEST + (E.VALIDATION,):
        f = E.CALIBRATION_DIR / Path(E.S.window(w)['calibration']).name
        assert f.is_file(), f
        summary = dict(r2_base=0.0, sha256=hashlib.sha256(f.read_bytes()).hexdigest())
        full[w] = E.full_calibration(w, summary)
        assert len(full[w]['base_day_sse']) == 100 and full[w]['tercile_cutoffs']
    with pytest.raises(RuntimeError, match='does not match'):
        monkeypatch.setattr(E, '_FULL_CAL', {})
        monkeypatch.setattr(E.subprocess if hasattr(E, 'subprocess') else __import__('subprocess'), 'run',
                            lambda *a, **k: type('R', (), dict(returncode=1))())
        E.full_calibration('p1097', dict(sha256='0' * 64))

    def digest(cal, k=1.0):
        n = len(cal['base_day_sse'])
        sse = [x * k for x in cal['base_day_sse']]
        r2 = 1 - sum(sse) / sum(cal['base_day_energy'])
        return dict(status='ok', weighted_r2=r2, drift=None, diagnostics=None, sse=sse, energy=cal['base_day_energy'],
                    fy=[0.01] * n, ff=[0.02] * n, prev_target_sd=cal.get('prev_target_sd') or [1.0] * n,
                    sse_before_update=[None] * n, prev_sse_after_update=[None] * n)
    read = set()

    class Seen(dict):
        def __getitem__(self, k):
            read.add(k)
            return dict.__getitem__(self, k)

        def get(self, k, default=None):
            read.add(k)
            return dict.get(self, k, default)
    seen = {w: Seen(full[w]) for w in full}
    text = render_v4(validation=digest(full['p1297'], 0.999), validation_calibration=seen['p1297'],
                     tests=[(digest(full[w], 0.999), None, seen[w]) for w in E.TEST], validation_parent=None,
                     tried=[('x', 0.01, None)])
    assert text.startswith('## Feedback on the parent rule') and 'Score 1.' in text
    # envsjs: render_v4 needs exactly what the summary lacks
    assert {'r2_base', 'r2_noadapt', 'base_day_sse', 'base_day_energy', 'noadapt_day_sse', 'tercile_cutoffs'} <= read, read
