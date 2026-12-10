"""The janestreet grading family: the Ray task's chip routing against a fake worker socket, readiness, the farm
service's validation and family-hash fence, the client's static check, and the hashes the family must not move."""
import asyncio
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
            dict(first=w['first'], last=w['last'], r2_base=0.021, r2_noadapt=0.018, paired_se_vs_base=0.0007,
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
                record = dict(status=status, days=201, weighted_r2=r2 if ok else None, u=1.0 if ok else None,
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
    listener = fake_worker(js, 2, 0.021, seen)       # only chip 2 is ready
    try:
        result = G.grade_janestreet_admitted(dict(source='x = 1', window='search', admission_timeout_s=5,
                                                  family_sha256=js.family_sha256()))
    finally:
        listener.close()
    assert seen and seen[0][0] == 2 and seen[0][1]['source'] == 'x = 1'
    assert result['status'] == 'ok' and result['metrics']['chip'] == 2 and result['daily_r2'] == [0.02, -0.01]
    assert result['calibration']['r2_base'] == 0.021
    assert G.check_reference(result) is None
    assert 'differs' in G.check_reference(dict(result, weighted_r2=0.021 + 2e-9))     # tolerance 1e-9
    v5p = dict(result, calibration=dict(result['calibration'], device_kind='TPU v5'))
    assert 'must be' in G.check_reference(v5p)                                    # calibration from another chip


def test_no_ready_worker_is_infrastructure_not_a_zero(js):
    from tpu.science.janestreet import grade as G
    with pytest.raises(G.GradingInfrastructureFailure, match='admission timed out'):
        G.grade_janestreet_admitted(dict(source='x = 1', admission_timeout_s=1))
    with pytest.raises(G.GradingInfrastructureFailure, match='family hash mismatch'):
        G.grade_janestreet_admitted(dict(source='x = 1', family_sha256='0' * 64, admission_timeout_s=1))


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
        base = dict(request_id='a' * 32, task='janestreet', spec=dict(source='def adapt(): pass'))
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
    assert 'cap is 8,000' in E.static_check(seed + '#' * 8000)[0]
    assert 'adapt' in E.static_check('def init_memory(p, t):\n    return {}\n')[0]
    prompt = E.render_prompt(seed, '=== Evaluator feedback ===', 0.021, 0.021, dict(r2_base=0.021, r2_noadapt=0.018))
    assert '201 consecutive days' in prompt and 'within 1200 s' in prompt and '8,000 characters' in prompt
    assert not any('{' + k + '}' in prompt for k in ('N_DAYS', 'WALL_LIMIT_S', 'SOURCE_CAP', 'PARENT_CODE'))
    assert 'only `numpy` and `math`' in prompt and seed.strip() in prompt and prompt.endswith('is the one used.\n')
    assert 'positive on 50% of days' in E.daily_line([0.02, -0.01])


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
    command = supervise.worker_command('py', 0, 'search')
    assert command[command.index('--checkpoint') + 1] == supervise.S.WINDOWS['search']['checkpoint']
    assert command[command.index('--first') + 1] == str(supervise.S.WINDOWS['search']['first'])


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
        row = E.grade_code(E.S.SEED_RULE.read_text(), grade=lambda code, key: (
            G.grade_janestreet_admitted(dict(source=code, admission_timeout_s=5, family_sha256=js.family_sha256())),
            False))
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
