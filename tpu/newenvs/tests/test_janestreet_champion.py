"""Jane Street v3 (champion loop), env side: held-out episodes never reach the loop, the start-champion override, the
confirm pass through the real env hook (paired s.e. vs the champion), one full champion step on JaneStreetEnv."""
from __future__ import annotations

import asyncio

import numpy as np
import pytest

PRACTICE = ('p997', 'p1097', 'p1197', 'p1297')
CHAMP_U = dict(p997=1.040, p1097=1.057, p1197=1.125, p1297=1.103)
RULE = '''import numpy as np

def init_memory(params, tools):
    return {"step": 0}

def adapt(params, memory, day, tools, key):
    return params, memory
'''


def fake_grade(delta_of):
    """grade(code, key, episode): u = champion u + delta_of(code); per-day sse with day noise so the paired s.e. > 0."""
    def grade(code, key, episode):
        d = delta_of(code)
        u = CHAMP_U[episode] + d
        rng = np.random.default_rng(abs(hash((code, episode))) % 2**32)
        sse = list(0.98 - 0.003 * (u - 1) + 0.002 * rng.standard_normal(30))
        return dict(status='ok', window=episode, weighted_r2=0.018 + 0.003 * u, u=u, reward=0.5, paired_se=0.0003,
                    daily_r2=[0.02] * 30, daily_sse=sse, daily_energy=[1.0] * 30,
                    calibration=dict(r2_base=0.021, r2_noadapt=0.018, sha256='c'),
                    feedback=f'=== Evaluator feedback ===\nblock of {episode}\n=== end feedback ==='), False
    return grade


@pytest.fixture
def E(monkeypatch):
    pytest.importorskip('ttt_discover')
    from tpu.science.janestreet import env as E
    for k in ('TTD_JS_LOOP', 'JANESTREET_INITIAL_RULE', 'TTD_JS_INITIAL_EXPECT_U', 'TTD_JS_CHAMPION_MARGIN',
              'TTD_JS_CHAMPION_SE_K', 'TTD_JS_GROUPS_PER_EPISODE'):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(E, '_SEED', {})
    return E


# ---- held-out episodes ------------------------------------------------------------------------------

def test_loop_episodes_exclude_selection_and_finals(E, monkeypatch):
    assert E.check_loop_episodes(E.PRACTICE) == PRACTICE == E.JaneStreetEnv.episode_rotation
    assert max(E.S.WINDOWS[e]['last'] for e in PRACTICE) == 1397 < 1398
    for lo, hi in E.HELD_OUT_DAYS.values():
        assert all(E.S.WINDOWS[e]['last'] < lo or E.S.WINDOWS[e]['first'] > hi for e in PRACTICE)
    assert E.HELD_OUT_DAYS['selection'] == (1398, 1497) and E.HELD_OUT_DAYS['final-1499'] == (1499, 1598)
    for bad in ('p1397', 'p1498', 'search', 'selection'):
        with pytest.raises((RuntimeError, ValueError)):
            E.check_loop_episodes((bad,))
    # a practice window edited to reach the selection days is refused, on the check and on every grade
    monkeypatch.setitem(E.S.WINDOWS, 'p1297', dict(E.S.WINDOWS['p1297'], last=1400))
    with pytest.raises(RuntimeError, match='held-out'):
        E.check_loop_episodes(PRACTICE)
    with pytest.raises(RuntimeError, match='held-out'):
        E.grade_code(RULE, 'p1297', grade=fake_grade(lambda c: 0.0))


def test_grade_code_refuses_a_non_practice_window(E, monkeypatch):
    monkeypatch.setitem(E.S.WINDOWS, 'p1397', dict(E.S.WINDOWS['p1297'], first=1398, last=1497))
    with pytest.raises(RuntimeError, match='not a practice episode'):
        E.grade_code(RULE, 'p1397', grade=fake_grade(lambda c: 0.0))


# ---- loop flag + start champion ----------------------------------------------------------------------

def test_loop_flag_default_is_v2_rotation(E, monkeypatch):
    assert E.loop_mode() == 'rotation' and E.initial_rule_path() == E.S.SEED_RULE
    monkeypatch.setenv('TTD_JS_LOOP', 'champion')
    assert E.loop_mode() == 'champion'
    with pytest.raises(RuntimeError, match='JANESTREET_INITIAL_RULE'):
        E.initial_rule_path()
    monkeypatch.setenv('TTD_JS_LOOP', 'tree')                      # v4
    assert E.loop_mode() == 'tree'
    monkeypatch.setenv('TTD_JS_LOOP', 'bogus')
    with pytest.raises(ValueError, match='TTD_JS_LOOP'):
        E.loop_mode()


def test_start_champion_from_override_with_u_check(E, monkeypatch, tmp_path):
    rule = tmp_path / 'champion.py'
    rule.write_text(RULE)
    monkeypatch.setenv('TTD_JS_LOOP', 'champion')
    monkeypatch.setenv('JANESTREET_INITIAL_RULE', str(rule))
    real = E.grade_code
    monkeypatch.setattr(E, 'grade_code', lambda code, ep, grade=None: real(code, ep, fake_grade(lambda c: 0.0)))
    monkeypatch.setenv('TTD_JS_INITIAL_EXPECT_U', ','.join(str(CHAMP_U[e]) for e in PRACTICE))
    state = E.JaneStreetEnv.create_initial_state('')
    assert state.code == RULE and state.promoted is True
    assert state.u_by_episode == pytest.approx(CHAMP_U) and state.u_sel == pytest.approx(np.mean(list(CHAMP_U.values())))
    E._SEED.clear()
    monkeypatch.setenv('TTD_JS_INITIAL_EXPECT_U', '1.040,1.057,1.125,1.2')
    with pytest.raises(RuntimeError, match='does not reproduce'):
        E.JaneStreetEnv.create_initial_state('')


# ---- confirm vs the champion through the env hook + one full step ---------------------------------------

def test_promote_with_parent_returns_paired_confirm_se(E, monkeypatch):
    champ = RULE
    child = RULE + '\n# child\n'
    real = E.grade_code
    monkeypatch.setattr(E, 'grade_code', lambda code, ep, grade=None: real(code, ep, fake_grade(
        lambda c: 0.08 if c == child else 0.0)))
    g = E.JaneStreetEnv.promote(child, 'p1097', parent_code=champ)
    assert g['ok'] and g['confirm_episodes'] == ['p997', 'p1197', 'p1297']
    assert g['confirm_delta'] == pytest.approx(0.08)
    held = E.heldout_gain(g, E.grade_episodes(champ, PRACTICE), screened='p1097')     # envsjs 2bd50012 = the loop's s.e.
    assert g['confirm_se'] == pytest.approx(held['se']) and g['confirm_se'] > 0 and g['confirm_z'] > 0
    plain = E.JaneStreetEnv.promote(child, 'p1097')               # v2 call: no confirm fields
    assert 'confirm_se' not in plain


def test_champion_step_on_the_real_env(E, monkeypatch, tmp_path):
    from ttt_discover.rl import champion as C, episode_rotation as R
    from ttt_discover.tinker_utils.sampler import ChampionSampler, create_sampler
    from ttt_discover.tinker_utils.state import State
    rule = tmp_path / 'champion.py'
    rule.write_text(RULE)
    monkeypatch.setenv('TTD_JS_LOOP', 'champion')
    monkeypatch.setenv('JANESTREET_INITIAL_RULE', str(rule))
    monkeypatch.setattr(E.JaneStreetEnv, 'loop', 'champion')
    deltas = {}
    real = E.grade_code
    monkeypatch.setattr(E, 'grade_code', lambda code, ep, grade=None: real(code, ep, fake_grade(
        lambda c: deltas.get(c, 0.0))))
    (tmp_path / 'run').mkdir()
    sp = create_sampler(str(tmp_path / 'run'), E.JaneStreetEnv, batch_size=8)
    assert isinstance(sp, ChampionSampler) and sp.champion().code == RULE
    groups = R.assign_episodes(sp.sample_states(8), E.JaneStreetEnv, 3)
    assert [g.js_episode for g in groups] == [PRACTICE[(3 + j) % 4] for j in range(8)]
    staged = []
    for j, g in enumerate(groups):
        for r, d in enumerate((0.20, 0.06, 0.01)):        # screening order follows d; 3rd never confirmed
            code = RULE + f'\n# g{j} r{r}\n'
            deltas[code] = d
            row = E.grade_code(code, g.js_episode)
            staged.append((State(timestep=0, construction=[row['u']], code=code, value=row['u']), g))
    deltas[RULE + '\n# g5 r1\n'] = 0.30                    # confirmation differs from the screen
    # every child: advantage row vs the champion on its screening episode
    reward = E.JaneStreetReward(eval_backend='farm')
    out = reward.get_reward(staged[0][0].code, groups[0])
    assert out['delta_u'] == pytest.approx(0.20) and out['parent_u'] == pytest.approx(CHAMP_U[groups[0].js_episode])
    m = asyncio.run(C.champion_step(E.JaneStreetEnv, {'m': staged}, sp, step=3))
    assert m['confirm/candidates'] == 16.0 and m['confirm/ok'] == 16.0
    assert sp.champion().code == RULE + '\n# g5 r1\n' and m['champion/new_gain'] == pytest.approx(0.30)
    assert m['champion/u/p997'] == pytest.approx(1.040) and m['champion/next_u/p997'] == pytest.approx(1.340)
    # next step's parents are the new champion, compared on its own per-episode u
    nxt = R.assign_episodes(sp.sample_states(8), E.JaneStreetEnv, 4)
    assert all(g.id == sp.champion().id for g in nxt)


def test_vendored_start_champions_resolve_relative_and_stay_outside_the_family_hash(E, monkeypatch):
    import hashlib
    monkeypatch.setenv('TTD_JS_LOOP', 'champion')
    want = {'qwen_s1_v1_rank0.txt': 'cf4efd59a6944c6c9e73c794d078b27dcc9ed5f8cf48475ecd18c2e94c6c40ae',   # js-online-eval db64318
            'qwen_s1_3pass.txt': '8ffcd05f212a2883b76b8c0e59524eea8d00f2685f132df8e6d9b34aa5fed76c',
            'qwen_s1_2pass.txt': 'a730f2a64ae8260e04fe7470d952e3c5ad085e8d115b7d0222759dec37f166ed'}   # d2fd319
    for name, sha in want.items():
        monkeypatch.setenv('JANESTREET_INITIAL_RULE', f'tpu/science/janestreet/champions/{name}')
        path = E.initial_rule_path()
        assert path.is_absolute() and hashlib.sha256(path.read_bytes()).hexdigest() == sha
        assert E.static_check(path.read_text()) is None
        assert path not in E.S.family_files()
    assert E.S.family_sha256() == '371fbc2e77ccd3cb55dfc6bb46554c9a04b5614acd90ee17b653263c83d9e7ec'   # v4 evaluator 227703f (envsjs 18d0a29e)
