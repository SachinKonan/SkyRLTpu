"""The janestreet grading family: the Ray task's chip routing against a fake worker socket, readiness, the farm
service's validation and family-hash fence, the client's static check, and the hashes the family must not move."""
import asyncio
import collections
import json
import socket
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def js(tmp_path, monkeypatch):
    from tpu.science.janestreet import settings as S
    monkeypatch.setattr(S, 'STATE', tmp_path)
    (tmp_path / 'run').mkdir()
    for name in S.WINDOWS:
        S.staged(name).mkdir(parents=True)
        w = S.WINDOWS[name]
        (S.staged(name) / 'calibration.json').write_text(json.dumps(
            dict(first=w['first'], last=w['last'], r2_base=0.021, r2_noadapt=0.018,
                 device_kind='TPU v6 lite')))
    return S


def fake_worker(S, chip, r2, seen, status='ok'):
    """A worker_service stand-in on chip ``chip``: one NDJSON request per connection."""
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(str(S.socket_path(chip)))
    listener.listen(4)
    S.ready_path(chip).write_text(json.dumps(dict(chip=chip, device_kind='TPU v6 lite', jax_version='0.4.38')))

    def serve():
        while True:
            try:
                conn, _ = listener.accept()
            except OSError:
                return
            with conn, conn.makefile('rwb', buffering=0) as stream:
                request = json.loads(stream.readline())
                seen.append((chip, request))
                ok = status == 'ok'
                record = dict(status=status, days=100, weighted_r2=r2 if ok else None, u=1.0 if ok else None,
                              delta_r2_vs_base=0.0 if ok else None, paired_se=0.0002 if ok else None,
                              daily=[dict(weighted_r2=0.02), dict(weighted_r2=-0.01)] if ok else [],
                              failure=None if ok else dict(status=status, message='replaying one morning gave '
                                                           'different parameters', where='adapt, stacked'))
                stream.write((json.dumps(dict(request_id=request['request_id'], status=status, reward=0.5 if ok else 0.,
                                              weighted_r2=r2 if ok else None, graded=1, record=record,
                                              feedback=f'=== Evaluator feedback ===\nstatus: {status}\n=== end feedback ===')
                              ) + '\n').encode())
    threading.Thread(target=serve, daemon=True).start()
    return listener


def test_grade_routes_to_a_ready_chip_and_readiness_checks_r2_base(js):
    from tpu.science.janestreet import grade as G
    seen = []
    listener = fake_worker(js, 2, 0.021, seen)       # chip 2 serves p1197; the other episodes have no worker
    try:
        result = G.grade_janestreet_admitted(dict(source='x = 1', window='p1197', admission_timeout_s=5,
                                                  family_sha256=js.family_sha256()))
    finally:
        listener.close()
    assert seen and seen[0][0] == 2 and seen[0][1]['source'] == 'x = 1'
    assert result['status'] == 'ok' and result['metrics']['chip'] == 2 and result['daily_r2'] == [0.02, -0.01]
    assert result['calibration']['r2_base'] == 0.021 and result['window'] == 'p1197'
    assert (result['delta_r2'], result['paired_se']) == (0.0, 0.0002)
    with pytest.raises(G.GradingInfrastructureFailure, match='admission timed out'):      # p1097 is on chips 0 and 1 of this (even-layout) host
        G.grade_janestreet_admitted(dict(source='x = 1', window='p1097', admission_timeout_s=1))
    assert G.check_reference(result) is None
    assert 'differs' in G.check_reference(dict(result, weighted_r2=0.021 + 2e-9))     # tolerance 1e-9
    v5p = dict(result, calibration=dict(result['calibration'], device_kind='TPU v5'))
    assert 'must be' in G.check_reference(v5p)                                    # calibration from another chip


def test_no_ready_worker_is_infrastructure_not_a_zero(js):
    from tpu.science.janestreet import grade as G
    with pytest.raises(G.GradingInfrastructureFailure, match='admission timed out'):
        G.grade_janestreet_admitted(dict(source='x = 1', window='p1097', admission_timeout_s=1))
    with pytest.raises(G.GradingInfrastructureFailure, match='family hash mismatch'):
        G.grade_janestreet_admitted(dict(source='x = 1', window='p1097', family_sha256='0' * 64, admission_timeout_s=1))


def test_service_validates_and_fences_the_family_hash():
    pytest.importorskip('ray')
    from types import SimpleNamespace
    from tpu.swarm.ray_train.grading_service import GradingService
    from tpu.science.janestreet import settings as S

    async def run():
        config = SimpleNamespace(grading=SimpleNamespace(stdout_limit_bytes=1024, max_requests=100, queue_factor=2,
                                                         math_max_timeout_s=0, local_systemd=False,
                                                         result_retention_seconds=60, long_poll_seconds=5),
                                 grading_families={'janestreet': dict(slots_per_host=4, cpus=1, memory_gib=1)},
                                 accelerator='tpu-v6e-128', run_id='t')
        service = GradingService(config, ['10.0.0.1'], warmup=False)
        service.dispatch = lambda task, spec: asyncio.sleep(3600)
        lease = dict(lease_id=None, owner_run='r', token='k')
        base = dict(request_id='a' * 32, task='janestreet', spec=dict(source='def adapt(): pass', window='p1097'))
        bad, _ = await service.submit(lease, dict(base, spec=dict(base['spec'], family_sha256='0' * 64)))
        wrong, _ = await service.submit(lease, dict(base, spec=dict(base['spec'], window='holdout')))
        ok, view = await service.submit(lease, dict(base, spec=dict(base['spec'], family_sha256=S.family_sha256())))
        await service.close()
        return bad, wrong, ok, service.capacity(None)

    bad, wrong, ok, capacity = asyncio.run(run())
    assert (bad, wrong, ok) == (409, 400, 202)
    assert capacity['janestreet_sha256'] == S.family_sha256()


def test_client_static_check_and_seed():
    pytest.importorskip('ttt_discover')
    from tpu.science.janestreet import env as E
    seed = E.S.SEED_RULE.read_text()
    assert E.static_check(seed) is None
    assert 'not allowed' in E.static_check('import jax\n' + seed)[0]
    assert 'cap is 4,000' in E.static_check(seed + '#' * 4000)[0]
    assert 'adapt' in E.static_check('def init_memory(p, t):\n    return {}\n')[0]
    prompt = E.render_prompt(seed, '=== Evaluator feedback ===', 0.021, dict(r2_base=0.021, r2_noadapt=0.018))
    assert 'within 600 s' in prompt and '4,000 characters' in prompt and 'At most 3 passes' in prompt
    assert not any('{' + k + '}' in prompt for k in ('N_DAYS', 'WALL_LIMIT_S', 'SOURCE_CAP', 'PASS_CAP', 'PARENT_CODE'))
    # v3 (12-12): the two rejecting limits are restated where the reply is asked for, with the
    # shown rule's own size and pass count, and the champion file is comment-free.
    assert prompt.count('At most 3 passes per network per morning') == 2 and 'Comments, blank lines and docstrings count' in prompt
    champ = ROOT / 'tpu/science/janestreet/champions/qwen_s1_2pass_slim.txt'
    code = champ.read_text()
    assert E.static_check(code) is None and len(code) < 1500 and '#' not in code and '"""' not in code
    assert E.passes_of(code) == 2.0 and E.passes_of(seed) == 1.0
    p2 = E.render_prompt(code, '=== Evaluator feedback ===', 0.025, dict(r2_base=0.021, r2_noadapt=0.018))
    assert f'The rule above is {len(code.strip()):,} characters' in p2 and 'already\n  uses 2' in p2
    import re                                   # v2: the model is never told how many days an episode has
    assert not re.search(r'\b(100|201)\b', prompt.replace(seed.strip(), '')) and 'p997' not in prompt
    assert 'only `numpy` and `math`' in prompt and seed.strip() in prompt and prompt.rstrip().endswith('scores 0.')
    assert E.daily_line([0.02, -0.01]).startswith('daily R^2: median') and 'positive on 50% of days' in E.daily_line([0.02, -0.01])


def test_family_lives_outside_the_hashed_grader_modules():
    """tpu/science/janestreet is a subpackage: grader_sha256 hashes top-level tpu/science/*.py only, so the
    Kakeya (slim) and AHC (full) grader hashes do not move with it. The registry's slim list is the farm package."""
    from tpu.swarm.ray_train.build import GRADING_BUNDLE_FILES
    from tpu.newenvs.registry import SLIM_GRADER_FILES
    assert not list((ROOT / 'tpu/science').glob('janestreet*.py'))
    assert tuple(sorted(n for n in GRADING_BUNDLE_FILES if n.endswith('.py'))) == SLIM_GRADER_FILES
    from tpu.science.janestreet import settings as S
    names = [p.relative_to(S.HERE).as_posix() for p in S.family_files()]
    assert 'env.py' not in names and 'evaluator/scripts/worker_service.py' in names and 'grade.py' in names


def test_supervisor_worker_env_is_one_chip():
    from tpu.science.janestreet import supervise
    env = supervise.chip_env(3, base=dict(TPU_PROCESS_ADDRESSES='a', CLOUD_TPU_TASK_ID='1', JAX_PLATFORMS='cpu',
                                          TPU_VISIBLE_CHIPS='0,1,2,3', PATH='/bin'))
    assert env['TPU_VISIBLE_CHIPS'] == '3' and env['TPU_PROCESS_BOUNDS'] == env['TPU_CHIPS_PER_PROCESS_BOUNDS'] == '1,1,1'
    assert env['ALLOW_MULTIPLE_LIBTPU_LOAD'] == 'true' and env['PATH'] == '/bin'
    assert not {'TPU_PROCESS_ADDRESSES', 'CLOUD_TPU_TASK_ID', 'JAX_PLATFORMS'} & set(env)
    command = supervise.worker_command('py', 0, 'p997')
    assert command[command.index('--checkpoint') + 1] == supervise.S.WINDOWS['p997']['checkpoint']
    assert command[command.index('--first') + 1] == str(supervise.S.WINDOWS['p997']['first'])
    assert command[command.index('--pass-cap') + 1] == '3.0' and command[command.index('--source-cap') + 1] == '4000'
    S = supervise.S
    assert S.CHIP_WINDOWS == S.chip_windows() and len(S.CHIP_WINDOWS) == 4
    served = [w for h in S.V4_HOSTS for w in S.chip_windows(h, 4, 'e90d80f2')]
    assert served.count('p997') == 0 and served.count('p1297') == len([h for h in S.V4_HOSTS if S.is_validation_host(h, 'e90d80f2')])
    assert abs(served.count('p1097') - served.count('p1197')) <= 4 and len(served) == 4 * len(S.V4_HOSTS)
    assert S.host_index('t1v-n-e90d80f2-w-11') == 11 and S.chip_windows(7, 4, 'e90d80f2')[0] == S.VALIDATION == 'p1297'
    # validation: chip 0 of every 4th host of a RESERVED slice, so losing one slice cannot take the count to zero
    assert S.is_validation_host(7, 'e90d80f2') and S.is_validation_host(11, '261d6877')
    assert not S.is_validation_host(8, 'e90d80f2') and not S.is_validation_host(7, 'spot1234')
    assert len([h for h in range(5, 32) if S.is_validation_host(h, '261d6877')]) == 7
    # a v6e-8 host serves all 8 chips, and a spot slice gets hidden tests only (a lost validation grade blocks a step)
    assert len(S.chip_windows(0, 8, 'e90d80f2')) == 8 and S.host_slice('t1v-n-261d6877-w-7') == '261d6877'
    assert S.VALIDATION not in S.chip_windows(7, 8, 'spot1234')          # a spot slice: hidden tests only
    assert sorted(collections.Counter(S.chip_windows(0, 8, 'spot1234')).values()) == [4, 4]
    assert S.host_chips() >= 1
    # chip kinds: each kind reads its own calibration, and the monitor/final kind is the first listed (v6e)
    assert S.DEVICE_KIND == S.DEVICE_KINDS[0] == 'TPU v6 lite' and 'TPU v5' in S.DEVICE_KINDS
    assert S.calibration_object('p1097') == 'calibration/v4/tpu-v6-lite/t1097-1098-1197.json'
    assert S.calibration_object('p1097', 'TPU v5') == 'calibration/v4/tpu-v5/t1097-1098-1197.json'
    assert [(w['first'], w['last']) for w in supervise.S.WINDOWS.values()] == [(998, 1097), (1098, 1197), (1198, 1297), (1298, 1397)]


def _install(records, root, tmp_path, tag):
    import shutil
    from tpu.swarm.ray_train.overlay import install
    src = tmp_path / f'src-{tag}'
    for name in records:
        (src / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / name, src / name)
    (src / 'manifest.json').write_text(json.dumps(records))
    install(src, tmp_path / f'dst-{tag}')


def test_js_trainer_and_farm_profiles_validate_and_their_overlays_install(tmp_path):
    """On-prem JS trainers route every grade to the JS farms (farm_only); a JS farm is grading_only with one slot per
    chip; both overlay manifests are accepted by overlay.install (the AHC allow-list bug, 005d67ba)."""
    pytest.importorskip('jax')
    from tpu.newenvs import registry as R
    from tpu.swarm.ray_train.config import Config
    from tpu.swarm.ray_train.overlay import manifest
    template = json.loads((ROOT / 'tpu/swarm/ray_train/profiles/rebut-seedctl-erdos-qwen-s6.v5p128.json').read_text())
    raw = R.build_profile(template, 'janestreet', 'qwen', 1, 'phase1js-janestreet-qwen-s1')
    trainer = Config.from_dict(raw)
    trainer.validate()
    assert trainer.grading.farm_only and trainer.grading_farm_transport
    assert trainer.grading_families['janestreet']['slots_per_host'] == 4
    env = trainer.client_env
    assert env['TTD_ENV'] == 'janestreet_online_update' and env['GROUPS_PER_BATCH'] == '8'
    assert 'TTD_ANSWER_CUE' not in env and env['TTD_EVAL_BACKEND'] == 'farm'
    farm = Config.from_dict(dict(run_id='f', accelerator='tpu-v6e-128', hosts=1, grading_only=True, trainer={'hosts': 0},
                                 inference_only=True, inference_only_ranks=[0], systemd_runtime=True,
                                 checkpoint_cleanup_timeout=0, bucket=R.CAMPAIGN['bucket'], base_bundle=R.CAMPAIGN['bucket'] + '/code-bundles/x.tar.gz',
                                 base_bundle_sha256='0' * 64, root='~/.cache/f', model_preset='qwen3.5-27b',
                                 inference={'routing': 'ingress', 'require_lease': True, 'restart_limit': 0},
                                 grading={'families': R.janestreet_farm_family(), 'drain_seconds': 1500},
                                 cache={'reserve_gib': 160}, zone='us-east5-a', assigned_host_ips=['10.0.0.1'],
                                 physical_node='node', single_bucket=True))
    farm.validate()
    from tpu.swarm.ray_train.bootstrap import janestreet_host, workload_resources
    assert janestreet_host(farm, 0) and workload_resources(farm, 0)['grading_janestreet'] == 4
    for tag, config in (('trainer', trainer), ('farm', farm)):
        _install(manifest(ROOT, config), ROOT, tmp_path, tag)


def test_nondeterministic_is_a_reward_zero_candidate_failure(js):
    """envsjs 324eb9b: a rule with hidden state fails the first-morning replay; reward 0, shown, never regraded."""
    pytest.importorskip('ttt_discover')
    from tpu.science.janestreet import env as E, grade as G
    assert 'nondeterministic' in G.CANDIDATE_STATUSES and 'nondeterministic' not in G.INFRA_STATUSES
    seen = []
    listener = fake_worker(js, 0, None, seen, status='nondeterministic')
    try:
        row = E.grade_code(E.S.SEED_RULE.read_text(), 'p1097', grade=lambda code, key, episode: (
            G.grade_janestreet_admitted(dict(source=code, window=episode, admission_timeout_s=5,
                                             family_sha256=js.family_sha256())), False))
    finally:
        listener.close()
    assert (row['reward'], row['correctness'], row['raw_score']) == (0.0, 0.0, 0.0)
    assert row['metrics']['janestreet/status'] == 'nondeterministic' and row['result_construction'] is None
    assert row['msg'].startswith('nondeterministic: replaying one morning')
    assert 'status: nondeterministic' in row['stdout'] and 'daily R^2' not in row['stdout']
    assert 'nondeterministic' in (ROOT / 'tpu/science/janestreet/evaluator/jsonline/run.py').read_text()


def test_phase1js_starts_four_seed1_runs_and_holds_seeds_2_3():
    from tpu.newenvs import registry as R
    runs = R.run_list('phase1js')
    assert sorted(r['run'] for r in runs) == [f'phase1js-janestreet-{m}-s1' for m in ('gemma', 'inkling', 'muse', 'qwen')]
    assert R.PHASES['phase1js']['held_seeds'] == (2, 3)


def test_v2_screen_on_one_episode_then_promote_to_all():
    """Screening grades one episode (in the cache key and the observation header); promotion grades all four, value =
    mean u; a candidate failure on any episode fails the program; an infrastructure loss is never averaged away."""
    pytest.importorskip('ttt_discover')
    from types import SimpleNamespace
    from tpu.science.janestreet import env as E
    seed = E.S.SEED_RULE.read_text()
    u_of = dict(p997=1.2, p1097=0.9, p1197=1.1, p1297=1.0)
    calls = []

    def grade(code, key, episode, bad=None):
        calls.append((episode, key))
        if episode == bad:
            return dict(status='timeout', window=episode, feedback='=== Evaluator feedback ===\nstatus: timeout\n=== end feedback ===',
                        summary=dict(failure=dict(message='too slow'))), False
        return dict(status='ok', window=episode, weighted_r2=0.018 + 0.003 * u_of[episode], u=u_of[episode], reward=0.5,
                    delta_r2=0.003 * (u_of[episode] - 1), paired_se=0.0003, daily_r2=[0.02, -0.01],
                    daily_sse=[0.98 - 0.001 * u_of[episode]] * 20, daily_energy=[1.0] * 20,
                    calibration=dict(r2_base=0.021, r2_noadapt=0.018, sha256='c'),
                    feedback=f'=== Evaluator feedback ===\nblock of {episode}\n=== end feedback ==='), False

    row = E.grade_code(seed, 'p1097', grade)
    assert row['episode'] == 'p1097' and row['raw_score'] == 0.9 and row['result_construction'] == [0.9]
    assert row['stdout'].startswith('### episode p1097 r2=') and row['metrics']['janestreet/episode'] == 'p1097'
    assert E.cache_key(seed, 'p997') != E.cache_key(seed, 'p1097')
    promoted = E.grade_episodes(seed, grade=grade)
    assert promoted['ok'] and promoted['construction'] == [1.2, 0.9, 1.1, 1.0] and abs(promoted['value'] - 1.05) < 1e-12
    blocks = E.split_blocks(promoted['observation'])
    assert list(blocks) == list(E.PRACTICE) and blocks['p1197']['u'] == 1.1 and 'block of p1197' in blocks['p1197']['feedback']
    assert '###' not in blocks['p1197']['feedback']
    # parent value = mean u over the episodes it was NOT screened on (pre-registration); mean_u is all four
    held = E.grade_episodes(seed, screened='p997', grade=grade)
    assert abs(held['value'] - 1.0) < 1e-12 and abs(held['mean_u'] - 1.05) < 1e-12
    # a child is compared with its parent on the SAME episode, in u, with the s.e. of child minus parent
    parent = SimpleNamespace(observation=promoted['observation'], code=seed, js_episode='p1197')
    assert E.episode_of(parent) == 'p1197'
    with pytest.raises(RuntimeError, match='js_episode'):                  # no silent fallback
        E.episode_of(SimpleNamespace(observation=row['stdout'], code=seed))
    rng = __import__('numpy').random.default_rng(0)
    noisy = lambda c, k, e: (dict(grade(c, k, e)[0], u=1.3, daily_sse=list(0.97 + 0.01 * rng.random(20))), False)
    child = E.grade_code(seed + '\n# child', 'p1197', noisy)
    cmp = E.compare_with_parent(child, promoted['per_episode']['p1197'])
    assert abs(cmp['delta_u'] - 0.2) < 1e-12 and cmp['parent_u'] == 1.1 and 0 < cmp['se_u'] < 5
    assert E.compare_with_parent(child, promoted['per_episode']['p997'])['delta_u'] is None     # another episode
    # v3 replacement test: gain and its s.e. over the 3 episodes the child was not screened on
    better = E.grade_episodes(seed + '\n# better', screened='p997', grade=lambda c, k, e: (dict(
        grade(c, k, e)[0], u=u_of[e] + 0.1, daily_sse=list(0.9785 - 0.001 * u_of[e] + 0.002 * rng.random(20))), False))
    g = E.heldout_gain(better, promoted, screened='p997')
    assert g['episodes'] == ['p1097', 'p1197', 'p1297'] and abs(g['gain'] - 0.1) < 1e-9 and g['se'] > 0 and g['z'] > 0
    failed = E.grade_episodes(seed, grade=lambda c, k, e: grade(c, k, e, bad='p1197'))
    assert E.heldout_gain(failed, promoted, screened='p997')['gain'] is None
    assert not failed['ok'] and failed['failed'] == ['p1197'] and failed['value'] == 0.0 and failed['mean_u'] is None
    assert failed['status'] == 'timeout' and failed['construction'] is None

    def lost(code, key, episode):
        if episode == 'p1297':
            raise RuntimeError('farm lost the grade')
        return grade(code, key, episode)
    with pytest.raises(RuntimeError, match='farm lost'):
        E.grade_episodes(seed, grade=lost)


def test_initial_rule_override_keeps_the_seed_as_baseline(tmp_path, monkeypatch):
    """v3 starts from another rule (JANESTREET_INITIAL_RULE); the seed rule stays the baseline and readiness rule."""
    pytest.importorskip('ttt_discover')
    from tpu.science.janestreet import env as E
    seed = E.S.SEED_RULE.read_text()
    assert E.initial_rule() == seed
    other = tmp_path / 'champion.py'
    other.write_text(seed + '\n# champion\n')
    monkeypatch.setenv('JANESTREET_INITIAL_RULE', str(other))
    assert E.initial_rule() == seed + '\n# champion\n' and E.S.SEED_RULE.read_text() == seed
    graded = []

    def grade(code, key, episode):
        graded.append(code)
        return dict(status='ok', window=episode, weighted_r2=0.022, u=1.08, reward=0.6, delta_r2=0.0002, paired_se=0.0001,
                    daily_r2=[0.02], daily_sse=[0.97] * 4, daily_energy=[1.0] * 4,
                    calibration=dict(r2_base=0.021, r2_noadapt=0.018, sha256='c'), feedback='=== Evaluator feedback ===\n=== end feedback ==='), False
    monkeypatch.setattr(E, '_SEED', {})
    fields = E.seed_state_fields(grade)
    assert fields['code'].endswith('# champion\n') and all(c == fields['code'] for c in graded) and len(graded) == 4
    assert abs(fields['value'] - 1.08) < 1e-12
    bad = tmp_path / 'bad.py'
    bad.write_text('import os\n' + seed)
    monkeypatch.setenv('JANESTREET_INITIAL_RULE', str(bad))
    with pytest.raises(RuntimeError, match='not a gradable rule'):
        E.initial_rule()
