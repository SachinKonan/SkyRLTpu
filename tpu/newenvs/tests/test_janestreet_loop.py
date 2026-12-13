"""Jane Street v2, loop side: env hooks the loop uses (episode_rotation, promote, seed fields), the farm's per-episode
validation and Ray tokens."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

PRACTICE = ('p997', 'p1097', 'p1197', 'p1297')


def test_env_declares_rotation_and_promote_passes_the_screened_episode(monkeypatch):
    pytest.importorskip('ttt_discover')
    from tpu.science.janestreet import env as E
    assert E.JaneStreetEnv.episode_rotation == PRACTICE == E.PRACTICE
    seen = []
    monkeypatch.setattr(E, 'grade_episodes', lambda code, episodes, screened=None: seen.append((code, episodes, screened)) or 'g')
    assert E.JaneStreetEnv.promote('src', 'p1197') == 'g' and seen == [('src', PRACTICE, 'p1197')]


def test_seed_state_is_promoted_with_every_episode(monkeypatch):
    pytest.importorskip('ttt_discover')
    from tpu.science.janestreet import env as E
    from ttt_discover.rl.episode_rotation import check_parent
    fields = dict(code='seed', value=1.0, construction=[1.1, 0.9, 1.05, 0.95], observation='obs', calibration={})
    monkeypatch.setattr(E, 'seed_state_fields', lambda grade=None: dict(fields))
    state = E.JaneStreetEnv.create_initial_state('')
    assert state.promoted is True and state.u_mean == state.u_sel == 1.0
    assert state.u_by_episode == dict(zip(PRACTICE, fields['construction']))
    check_parent(state, PRACTICE)                                  # the loop's parent assertion accepts it
    back = type(state).from_dict(state.to_dict())
    assert (back.promoted, back.u_by_episode, back.u_sel) == (True, state.u_by_episode, 1.0)


def test_loop_promotion_through_the_env_hook(monkeypatch):
    """The loop's promotion pass on the real env class: screened episode = the group's js_episode, value = the mean
    u off that episode (grade_episodes(screened=...)), u_mean = all four."""
    pytest.importorskip('ttt_discover')
    from tpu.science.janestreet import env as E
    from ttt_discover.rl import episode_rotation as R
    from ttt_discover.tinker_utils.state import State
    u_of = dict(p997=1.2, p1097=0.9, p1197=1.1, p1297=1.0)

    def grade(code, key, episode):
        return dict(status='ok', window=episode, weighted_r2=0.02, u=u_of[episode], reward=0.5, paired_se=0.001,
                    daily_r2=[0.02], daily_sse=[0.9] * 5, daily_energy=[1.0] * 5,
                    calibration=dict(r2_base=0.021, r2_noadapt=0.018, sha256='c'),
                    feedback='=== Evaluator feedback ===\nx\n=== end feedback ==='), False
    real = E.grade_episodes
    monkeypatch.setattr(E, 'grade_episodes', lambda code, episodes, screened=None: real(code, episodes, screened, grade))
    parent = State(timestep=0, construction=[1.0] * 4, code='p', value=1.0, promoted=True,
                   u_by_episode={e: 1.0 for e in PRACTICE})
    group = R.assign_episodes([parent] * 8, E.JaneStreetEnv, 0)[0]
    assert group.js_episode == 'p997'
    child = State(timestep=1, construction=[1.2], code=E.S.SEED_RULE.read_text() + '\n# child', value=1.2)
    metrics = asyncio.run(R.promote_children(E.JaneStreetEnv, {'m': [(child, group)]},
                                             SimpleNamespace(_states=[child])))
    assert metrics['promotion/promoted'] == 1.0 and child.promoted is True and child.screened_episode == 'p997'
    assert child.u_sel == pytest.approx(1.0) and child.value == child.u_sel and child.u_mean == pytest.approx(1.05)
    assert list(E.split_blocks(child.observation)) == list(PRACTICE)
    assert metrics['promotion/mean_heldout_gain'] == pytest.approx(0.0)


def test_farm_requires_a_practice_episode_and_books_its_token(tmp_path):
    from tpu.swarm.ray_train.grading_service import GradingService
    from tpu.swarm.ray_train.bootstrap import janestreet_episode_tokens, janestreet_token
    service = GradingService.__new__(GradingService)
    spec = service.validate_janestreet(dict(source='x', window='p1197'))
    assert spec['window'] == 'p1197'
    # v4: any practice episode is a valid request (an unserved one gets a 429 from its empty lane, see
    # tests/tpu_swarm/test_janestreet_farm_lanes.py); anything else is a bad request
    assert service.validate_janestreet(dict(source='x', window='p997'))['window'] == 'p997'
    for bad in (None, 'search', 'p1397'):
        with pytest.raises(ValueError, match='practice episode'):
            service.validate_janestreet(dict(source='x', **({} if bad is None else dict(window=bad))))
    # tokens = this host's chip layout (v4 per-host map; a non-farm machine gets host 0's)
    from collections import Counter
    from tpu.science.janestreet import settings as S
    assert janestreet_episode_tokens() == {f'grading_janestreet_{e}': n for e, n in Counter(S.chip_windows()).items()}
    assert janestreet_episode_tokens() == {'grading_janestreet_p1097': 2, 'grading_janestreet_p1197': 2}
    assert janestreet_token('p997') == 'grading_janestreet_p997'


def test_farm_dispatch_uses_the_episode_token(monkeypatch):
    pytest.importorskip('ray')
    from tpu.swarm.ray_train.grading_service import GradingService
    from tpu.science.janestreet import grade as G
    booked = []

    class Remote:
        def options(self, **kw):
            booked.append(kw)
            return SimpleNamespace(remote=lambda *a, **k: 'ref')
    monkeypatch.setattr(G, 'grade_janestreet', Remote())
    service = GradingService.__new__(GradingService)
    service.families, service.worker_root = {}, '/tmp'
    assert service.dispatch('janestreet', dict(source='x', window='p1297')) == 'ref'
    assert booked == [dict(resources={'grading_janestreet_p1297': 1}, scheduling_strategy='SPREAD')]


def test_farm_host_declares_one_token_per_chip_episode():
    from tpu.swarm.ray_train.bootstrap import workload_resources
    config = SimpleNamespace(idle_ranks=(), inference_only=True, chips_per_host=4,
                             grading_families={'janestreet': {'slots_per_host': 4}})
    tokens = workload_resources(config, 0)
    assert tokens['grading_janestreet'] == 4
    assert {k: v for k, v in tokens.items() if k.startswith('grading_janestreet_')} == {
        'grading_janestreet_p1097': 2, 'grading_janestreet_p1197': 2}     # v4 host-0 layout (non-farm machine)
    other = SimpleNamespace(idle_ranks=(), inference_only=True, chips_per_host=4,
                            grading_families={'kakeya': {'slots_per_host': 4}})
    assert not any(k.startswith('grading_janestreet') for k in workload_resources(other, 0))
