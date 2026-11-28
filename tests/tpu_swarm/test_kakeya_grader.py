"""Kakeya-128 grading family: validator, sandboxed runner, bounded JSON, Ray task, registration, client env."""
import asyncio
from contextlib import nullcontext
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from tpu.science import kakeya_runner, kakeya_verify as kv

REPO = Path(__file__).resolve().parents[2]
FIXTURE = Path(__file__).parent / 'fixtures' / 'kakeya_alphaevolve128.json'
needs_bwrap = pytest.mark.skipif(shutil.which('bwrap') is None, reason='bubblewrap not installed')


# ---- reference: the HorizonMath validator's algorithm, transcribed in plain Python -------------------

def reference_area(bs):
    n = len(bs)
    delta = 1.0 / n
    slopes, consts = [], []
    for i in range(n):
        slopes += [i / n, i / n + delta]
        consts += [bs[i], bs[i] - delta]
    xs = [0.0, 1.0]
    for j in range(2 * n):
        for k in range(j + 1, 2 * n):
            ds = slopes[j] - slopes[k]
            if abs(ds) < 1e-15:
                continue
            x = (consts[k] - consts[j]) / ds
            if 0.0 < x < 1.0:
                xs.append(x)
    xs.sort()
    kept = [xs[0]]
    for x in xs[1:]:
        if x - kept[-1] > 1e-14:
            kept.append(x)

    def length(x):
        intervals = sorted(((i / 128.0 * x + b) - (1.0 / 128.0) * (1.0 - x), i / 128.0 * x + b)
                           for i, b in enumerate(bs))
        total, (lo, hi) = 0.0, intervals[0]
        for left, r in intervals[1:]:
            if left > hi:
                total += hi - lo
                lo, hi = left, r
            elif r > hi:
                hi = r
        return total + (hi - lo)

    area, px, pl = 0.0, kept[0], length(kept[0])
    for x in kept[1:]:
        cl = length(x)
        area += 0.5 * (pl + cl) * (x - px)
        px, pl = x, cl
    return area


def alphaevolve():
    doc = json.loads(FIXTURE.read_text())
    return [x + 1 / 128 for x in doc['x']], doc['official_baseline_area']


def keich_weight(weight):
    b = []
    for i in range(128):
        bits = [(i >> (7 - k)) & 1 for k in range(1, 8)]
        b.append(-sum(bits[k - 1] * 2.0 ** -k * weight(k) for k in range(1, 8)))
    return b


# ---- validator -----------------------------------------------------------------------------------

def test_keich_construction_scores_its_exact_area():
    b = kv.keich_intercepts().tolist()
    assert abs(kv.kakeya_area(b) - kv.KEICH) < 1e-16
    assert abs(float(kv.exact_area(b)) - kv.KEICH) < 1e-16
    assert kv.reward(kv.kakeya_area(b)) == pytest.approx(0.5, abs=1e-15)


def test_alphaevolve_construction_reproduces_the_official_baseline():
    b, official = alphaevolve()
    area = kv.kakeya_area(b)
    assert area == pytest.approx(official, abs=1e-15)
    assert abs(float(kv.exact_area(b)) - area) < 1e-15
    assert kv.reward(area) == pytest.approx(0.50939, abs=1e-5)


def test_keich_weight_variant_beats_alphaevolve():
    # Keich's weight (k - 1)/n replaced by k/(n + 1): 0.1145835 < AlphaEvolve 0.1148103.
    area = kv.kakeya_area(keich_weight(lambda k: k / 8))
    assert area == pytest.approx(0.1145834923, abs=1e-10) and area < kv.ALPHAEVOLVE_AREA


def test_closed_form_constructions():
    # All intercepts 0: overlapping for x <= 1/2, disjoint after: 16.25/128 + 1/8.
    assert kv.kakeya_area([0.0] * 128) == pytest.approx(0.251953125, abs=1e-16)
    assert kv.exact_area([0.0] * 128) == Fraction(16.25 / 128 + 0.125)
    # Far apart: no overlap at all, 128 triangles of area 1/256.
    apart = [2.0 * i / 128 for i in range(128)]
    assert kv.kakeya_area(apart) == pytest.approx(0.5, abs=1e-15)
    assert kv.exact_area(apart) == Fraction(1, 2)


def test_numpy_validator_is_bit_identical_to_the_reference_algorithm():
    rng = np.random.default_rng(7)
    keich = kv.keich_intercepts()
    for scale in (1e-4, 3e-3):
        b = (keich + rng.normal(0, scale, 128)).tolist()
        assert kv.kakeya_area(b) == reference_area(b)
    b, _ = alphaevolve()
    assert kv.kakeya_area(b) == reference_area(b)


def test_exact_recheck_agrees_and_survives_extreme_exponents():
    rng = np.random.default_rng(3)
    b = kv.keich_intercepts() + rng.normal(0, 1e-3, 128)
    b[5], b[9] = 5e-324, -1e-300
    area = kv.kakeya_area(b)
    assert abs(float(kv.exact_area(b.tolist())) - area) < 1e-15
    with pytest.raises(TimeoutError):
        kv.exact_area(b.tolist(), deadline=0.0)


def test_union_length_and_breakpoints():
    b = kv.keich_intercepts()
    assert kv.union_length([0.0] * 128, 0.0) == pytest.approx(1 / 128)
    assert kv.union_length([0.0] * 128, 1.0) == 0.0
    xs = kv._kakeya_breakpoints(b)
    # The validator's sequential merge can drop x = 1 itself for a crossing within 1e-14 below it.
    assert xs[0] == 0.0 and xs[-1] > 1.0 - 1e-14 and np.all(np.diff(xs) > 1e-14)


def test_check_intercepts():
    good = [0.0] * 128
    assert kv.check_intercepts(good) == (good, None)
    assert 'need 128' in kv.check_intercepts([0.0] * 127)[1]
    assert 'non-finite' in kv.check_intercepts([0.0] * 127 + [math.inf])[1]
    assert '|b| > 4' in kv.check_intercepts([0.0] * 127 + [4.5])[1]
    assert 'non-numeric' in kv.check_intercepts([True] + [0.0] * 127)[1]
    assert 'flat list' in kv.check_intercepts({'b': 1})[1]


def test_diagnostics_tables_add_up():
    b = kv.keich_intercepts()
    verified = kv.verify(b.tolist())
    assert verified['exact_ok'] and verified['area'] == kv.kakeya_area(b)
    bands, blocks = verified['tables']['bands'], verified['tables']['blocks']
    assert len(bands) == 8 and len(blocks) == 8
    assert sum(row['area_share'] for row in bands) == pytest.approx(1.0, abs=1e-12)
    assert sum(row['union_len'] for row in bands) / 8 == pytest.approx(verified['area'], abs=1e-15)
    assert all(row['excl_area'] > 0 for row in blocks)


def test_preamble_round_trips_the_parent_and_the_validator():
    rng = np.random.default_rng(11)
    parent = kv.keich_intercepts() + rng.normal(0, 1e-3, 128)
    namespace = {}
    exec(compile(kv.preamble(parent), 'preamble', 'exec'), namespace)
    assert np.array_equal(namespace['parent_intercepts'], parent)
    assert namespace['kakeya_area'](parent) == kv.kakeya_area(parent)
    assert namespace['union_length'](parent, 0.3) == kv.union_length(parent, 0.3)
    with pytest.raises(ValueError):
        kv.preamble([0.0] * 127)


# ---- bounded JSON channel ----------------------------------------------------------------------------

def test_result_loader_accepts_bounded_numeric_json():
    assert kakeya_runner.load_result(b'{"result": [1, 2.5]}') == dict(result=[1, 2.5], usage=None)
    assert kakeya_runner.load_result(b'{"result": [[1.0], [2.0]], "usage": [0.5, 100]}')['usage'] == [0.5, 100]
    assert kakeya_runner.load_result(b'{"error": "ValueError: x", "kind": "ValueError"}')['kind'] == 'ValueError'


@pytest.mark.parametrize('data, message', [
    (b'', 'no result'),
    (b'{"result": [NaN]}', 'non-finite'),
    (b'{"result": [Infinity]}', 'non-finite'),
    (b'{"result": [1e999]}', 'non-finite'),
    (b'{"result": [[[1.0]]]}', 'deeper than 2'),
    (b'{"result": [true]}', 'only numbers'),
    (b'{"result": [null]}', 'only numbers'),
    (b'{"result": ["1.0"]}', 'numbers in lists'),
    (b'{"result": [1], "extra": 2}', 'unexpected keys'),
    (b'[1, 2]', 'not a JSON object'),
    (b'{"result": [' + b'9' * 5000 + b']}', 'not valid JSON'),
    (b'[' * 100000 + b']' * 100000, 'not valid JSON'),
    (b'{"result": [' + b'1.0,' * 70000 + b'1.0]}', 'more than'),
    (b'{"result": [1.0' + b' ' * (1 << 20) + b']}', 'exceeds'),
    (b'\xff\xfe', 'not valid JSON'),
])
def test_result_loader_rejects_everything_else(data, message):
    with pytest.raises(kakeya_runner.ResultError, match=message):
        kakeya_runner.load_result(data)


def test_runner_never_unpickles():
    source = (REPO / 'tpu/science/kakeya_runner.py').read_text()
    assert 'pickle' not in source and 'marshal' not in source


# ---- sandboxed runner (no systemd, real bubblewrap) ----------------------------------------------------

def run_program(tmp_path, code, *, timeout=30, parent=None, **extra):
    parent = kv.keich_intercepts() if parent is None else parent
    request = dict(program_code=kv.preamble(parent) + code, function_name='run',
                   cpus=sorted(os.sched_getaffinity(0))[:1], eval_timeout_seconds=timeout, stdout_limit_bytes=4096,
                   memory_gib=4, systemd=False, verify_timeout_seconds=60)
    request.update(extra)
    work = tmp_path / 'job'
    work.mkdir(exist_ok=True)
    (work / 'request.json').write_text(json.dumps(request))
    proc = subprocess.run([sys.executable, '-m', 'tpu.science.kakeya_runner', '--request', str(work / 'request.json'),
                           '--result', str(work / 'result.json')], cwd=str(REPO),
                          env=dict(os.environ, PYTHONPATH=str(REPO)), capture_output=True, text=True, timeout=240)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert (work / 'started.json').is_file()
    return json.loads((work / 'result.json').read_text())


@needs_bwrap
def test_runner_grades_the_seed_in_the_trusted_parent(tmp_path):
    result = run_program(tmp_path, kv.SEED_PROGRAM)
    assert result['status'] == 'ok' and result['phase'] == 'aggregate'
    assert result['result'] == kv.keich_intercepts().tolist()
    assert kv.check_reference(result) is None
    assert result['verify']['exact_ok'] and result['metrics']['isolation'] == 'bwrap'


@needs_bwrap
def test_candidate_sees_no_host_files_no_network_and_cannot_write(tmp_path):
    secret = tmp_path / 'secret.txt'
    secret.write_text('certificate')
    probe = f'''
import os, socket

def run():
    seen = []
    for path in ({str(secret)!r}, {str(REPO / 'tpu/science/kakeya_verify.py')!r}, os.path.expanduser('~'), '/etc/passwd'):
        seen.append(os.path.exists(path))
    try:
        socket.create_connection(('8.8.8.8', 53), timeout=2)
        net = True
    except OSError:
        net = False
    try:
        open('/work/planted.py', 'w').write('x')
        wrote = True
    except OSError:
        wrote = False
    try:
        open('/tmp/scratch.txt', 'w').write('x')   # a private tmpfs, charged to the unit's memory
        tmp = True
    except OSError:
        tmp = False
    print(seen, net, wrote, tmp, sorted(os.listdir('/')), sorted(os.listdir('/work')))
    return [float(any(seen)), float(net), float(wrote), float(tmp)] + [0.0] * 124
'''
    result = run_program(tmp_path, probe)
    assert result['status'] == 'ok', result
    assert result['result'][:4] == [0.0, 0.0, 0.0, 1.0], result['stdout']
    assert "['child.py', 'program.py']" in result['stdout']
    assert not list(tmp_path.rglob('planted.py')) and not list(tmp_path.rglob('scratch.txt'))


@pytest.mark.parametrize('code, status, text', [
    ('def run():\n    raise ValueError("boom")\n', 'runtime_error', 'ValueError: boom'),
    ('import os\ndef run():\n    os._exit(3)\n', 'runtime_error', 'exited with code 3'),
    ('def run():\n    return {"b": 1}\n', 'invalid_output', 'list of numbers'),
    ('def run():\n    return [float("nan")] * 128\n', 'invalid_output', 'finite'),
    ('def run():\n    return [0.0] * 127\n', 'invalid_output', 'need 128'),
    ('def run():\n    return [9.0] * 128\n', 'invalid_output', '|b| > 4'),
    ('def run():\n    return [[0.0] * 128]\n', 'invalid_output', 'nested list'),
    ('def run():\n    import numpy as np\n    return np.zeros(128)\n', 'ok', None),
    ('def run():\n    return kakeya_aera(parent_intercepts)\n', 'runtime_error', "NameError"),
    ('import numpy as np\ndef run():\n    return np.ones(2 ** 31).tolist()\n', 'resource_exceeded', 'MemoryError'),
])
@needs_bwrap
def test_candidate_failures_are_statuses_not_exceptions(tmp_path, code, status, text):
    result = run_program(tmp_path, code, memory_gib=2) if 'ones(2' in code else run_program(tmp_path, code)
    assert result['status'] == status, result
    if text:
        assert text in (result['error'] or '') or text in (result['error_kind'] or ''), result
    if status != 'ok':
        assert result['result'] is None or status == 'verify_failed'


@needs_bwrap
def test_a_forged_result_channel_is_bounded(tmp_path):
    code = '''
import os, sys

def run():
    fd = int(sys.argv[1])
    os.write(fd, b'{"result": [' + b'1.0,' * 400000 + b'1.0]}')
    os._exit(0)
'''
    result = run_program(tmp_path, code)
    assert result['status'] == 'invalid_output' and 'exceeds' in result['error']


@needs_bwrap
def test_timeout_kills_the_sandbox(tmp_path):
    import time
    started = time.monotonic()
    result = run_program(tmp_path, 'import time\ndef run():\n    time.sleep(60)\n', timeout=2)
    assert result['status'] == 'timeout' and time.monotonic() - started < 30
    assert 'no intercepts returned' in result['error']


@needs_bwrap
def test_runaway_output_is_capped(tmp_path):
    code = 'import sys\ndef run():\n    while True:\n        sys.stdout.write("x" * 65536)\n'
    result = run_program(tmp_path, code, output_limit_bytes=1 << 20)
    assert result['status'] == 'resource_exceeded' and 'output exceeded' in result['error']


@needs_bwrap
def test_exact_mismatch_and_exact_timeout_fail_verification(tmp_path, monkeypatch):
    payload = ('ok', kv.keich_intercepts().tolist(), None, None, '', {})
    monkeypatch.setattr(kakeya_runner, 'run_candidate', lambda request, work: payload)
    monkeypatch.setattr(kv, 'exact_area', lambda b, deadline=None: Fraction(kv.kakeya_area(b)) + Fraction(1, 10 ** 9))
    result = kakeya_runner.grade(dict(verify_timeout_seconds=5), tmp_path)
    assert result['status'] == 'verify_failed' and result['error_kind'] == 'ExactMismatch'

    def slow(b, deadline=None):
        raise TimeoutError('exact recheck deadline')
    monkeypatch.setattr(kv, 'exact_area', slow)
    result = kakeya_runner.grade(dict(verify_timeout_seconds=5), tmp_path)
    assert result['status'] == 'verify_failed' and result['error_kind'] == 'ExactTimeout'

    def broken(b, deadline=None):
        raise ZeroDivisionError('bug')
    monkeypatch.setattr(kv, 'exact_area', broken)
    assert kakeya_runner.grade(dict(verify_timeout_seconds=5), tmp_path)['status'] == 'infra_error'


# ---- Ray task envelope ---------------------------------------------------------------------------------

FAMILIES = {'kakeya': {'slots_per_host': 4, 'cpus': 1, 'memory_gib': 2, 'memory_max_gib': 4}}


def test_unit_command_shape():
    from tpu.science import kakeya_grade
    command = kakeya_grade.unit_command('kakeya-grade-x', Path('/root'), Path('/r.json'), Path('/o.json'), [7], 4,
                                        375, 123, '456')
    text = ' '.join(command)
    for part in ('MemoryMax=4G', 'AllowedCPUs=7', 'CPUQuota=100%', 'RuntimeMaxSec=375', 'TasksMax=64',
                 'OOMPolicy=stop', '-m tpu.science.kakeya_runner'):
        assert part in text
    assert kakeya_grade.unit_seconds(300) == 375


@needs_bwrap
def test_grade_admitted_without_systemd(tmp_path, monkeypatch):
    from tpu.science import core_pool, kakeya_grade
    monkeypatch.setattr(core_pool, 'acquire', lambda cpus, gib, deadline_seconds, physical=False: (
        sorted(os.sched_getaffinity(0))[:cpus] if physical else pytest.fail('Kakeya must use physical admission'),
        nullcontext()))
    monkeypatch.setenv('PYTHONPATH', str(REPO))
    spec = dict(program_code=kv.reference_program(), function_name='run', eval_timeout_seconds=30, systemd=False)
    result = kakeya_grade.grade_kakeya_admitted(spec, FAMILIES, root=tmp_path)
    assert kv.check_reference(result) is None
    assert result['metrics']['contract'] == 'kakeya-v1' and result['metrics']['hard_memory_gib'] == 4
    job = next((tmp_path / '.science/kakeya-jobs').iterdir())
    assert (job / 'verdict.json').is_file() and not (job / 'candidate').exists()


def test_infrastructure_failures_raise(tmp_path, monkeypatch):
    from tpu.science import core_pool, kakeya_grade
    from tpu.science.math_grade import GradingInfrastructureFailure

    def unavailable(*a, **k):
        raise core_pool.PoolUnavailable('no pool')
    monkeypatch.setattr(core_pool, 'acquire', unavailable)
    spec = dict(program_code='x', function_name='run', eval_timeout_seconds=5, systemd=False)
    with pytest.raises(GradingInfrastructureFailure, match='core pool'):
        kakeya_grade.grade_kakeya_admitted(spec, FAMILIES, root=tmp_path)
    monkeypatch.setattr(core_pool, 'acquire', lambda *a, **k: ([0], nullcontext()))
    monkeypatch.setattr(kakeya_grade.sys, 'executable', '/bin/false')  # the unit dies before started.json
    with pytest.raises(GradingInfrastructureFailure, match='before the candidate started'):
        kakeya_grade.grade_kakeya_admitted(spec, FAMILIES, root=tmp_path)


# ---- farm service, transport and registration ------------------------------------------------------------

def service(tmp_path, families=None):
    from tpu.swarm.ray_train.config import Config
    from tpu.swarm.ray_train.grading_service import GradingService
    raw = Config.load('tpu/swarm/ray_train/profiles/farm10-qwen-1-20260921-10step-deployment.json').to_dict()
    raw['root'] = str(tmp_path)
    raw['cache']['reserve_gib'] = 192
    raw['grading'] = {'families': families or {'kakeya': {'slots_per_host': 8}}}
    return GradingService(Config.from_dict(raw), ['10.0.0.1'], warmup=False)


def test_service_validates_and_dispatches_kakeya(tmp_path, monkeypatch):
    async def body():
        svc = service(tmp_path)
        try:
            assert svc.families['kakeya'] == {'slots_per_host': 8, 'cpus': 1, 'memory_gib': 2, 'memory_max_gib': 4}
            good = dict(request_id='a' * 32, task='kakeya', spec=dict(program_code='def run(): pass\n',
                                                                     function_name='run', eval_timeout_seconds=300))
            spec = svc.validate(good)
            assert spec['eval_timeout_seconds'] == 300 and spec['verify_exact'] is True
            assert spec['verify_timeout_seconds'] == 60
            for change in (dict(eval_timeout_seconds=901), dict(eval_timeout_seconds='300'),
                           dict(function_name='run()'), dict(program_code=''), dict(verify_exact='yes'),
                           dict(verify_timeout_seconds=0), dict(program_code='x' * (1 << 20 + 1))):
                with pytest.raises(ValueError):
                    svc.validate(dict(good, spec=dict(good['spec'], **change)))
            seen = {}

            class Remote:
                def options(self, **options):
                    seen.update(options)
                    return self

                def remote(self, *args):
                    seen['args'] = args
                    return 'ref'
            from tpu.science import kakeya_grade
            monkeypatch.setattr(kakeya_grade, 'grade_kakeya', Remote())
            assert svc.dispatch('kakeya', spec) == 'ref'
            # One physical core (sibling held idle) is booked as its 2 hyperthreads (core_pool.RAY_CPUS_PER_CORE).
            assert seen['resources'] == {'grading_kakeya': 1} and seen['num_cpus'] == 2
            assert seen['memory'] == 2 * 1024 ** 3
        finally:
            await svc.close()
    asyncio.run(body())


def test_grader_hash_ignores_the_client_env(tmp_path):
    from tpu.swarm.ray_train.grading_service import grader_sha256
    science = tmp_path / 'science'
    shutil.copytree(REPO / 'tpu/science', science, ignore=shutil.ignore_patterns('tests', 'results', '__pycache__'))
    before = grader_sha256(science)
    (science / 'kakeya_env.py').write_text('# changed\n')
    assert grader_sha256(science) == before
    (science / 'kakeya_runner.py').write_text('# changed\n')
    assert grader_sha256(science) != before


def test_transport_routes_kakeya_to_its_family(monkeypatch):
    from tpu.science import grading_transport, kakeya_grade
    request = grading_transport.GradingRequest(task='kakeya', spec=dict(
        program_code='x', function_name='run', eval_timeout_seconds=300, verify_timeout_seconds=60))
    assert grading_transport.time_cap(request) == 375
    seen = {}

    class Remote:
        def options(self, **options):
            seen.update(options)
            return self

        def remote(self, spec, families, root):
            seen['spec'] = spec
            return 'ref'
    monkeypatch.setattr(kakeya_grade, 'grade_kakeya', Remote())
    pool = grading_transport.LocalRayPool(FAMILIES, 4, systemd=False)
    assert pool.dispatch(request) == 'ref'
    assert seen['resources'] == {'grading_kakeya': 1} and seen['spec']['systemd'] is False


def test_config_registration(tmp_path):
    from tpu.swarm.ray_train.bootstrap import workload_resources
    from tpu.swarm.ray_train.commands import client_environment
    from tpu.swarm.ray_train.config import CONSTRUCTION_ENVS, GRADING_FAMILIES, Config
    assert 'kakeya' in GRADING_FAMILIES and CONSTRUCTION_ENVS == {'kakeya_thin_triangles': 'kakeya'}
    farm = Config.load('tpu/swarm/ray_train/profiles/farm10-qwen-1-20260921-10step-deployment.json').to_dict()
    farm['root'] = str(tmp_path)
    farm['cache']['reserve_gib'] = 192
    farm['grading'] = {'families': {'kakeya': {'slots_per_host': 64}}}
    config = Config.from_dict(farm)
    assert workload_resources(config, 0)['grading_kakeya'] == 64
    for bad in ({'kakeya': {'slots_per_host': 300}}, {'kakeya': {'cpus': 8}}, {'kakeya': {'memory_max_gib': 32}},
                {'kakeya': {'memory_gib': 8, 'memory_max_gib': 4}}):
        farm['grading'] = {'families': bad}
        with pytest.raises(ValueError):
            Config.from_dict(farm)
    # A trainer on the Kakeya env grades through its own family by default, via the transport.
    legacy = Config.load('tpu/swarm/ray_train/profiles/fresh-v4-qwen-ac2-grpo-lr15e4-s1-20260919.json')
    env = dict(legacy.client_env, TTD_ENV='kakeya_thin_triangles', TTD_PROBLEM_TYPE='')
    trainer = Config.from_dict(dict(legacy.to_dict(), client_env=env))
    assert set(trainer.grading_families) == {'kakeya'} and trainer.has_math_environment
    assert workload_resources(trainer, 0).get('grading_kakeya') == 16
    client = client_environment(trainer, Path(tmp_path), '10.0.0.1')
    assert client['TTD_EVAL_BACKEND'] == 'hybrid'
    assert json.loads(client['SKYRL_GRADING_FAMILIES'])['kakeya']['cpus'] == 1
    # The Erdős/AC2 math family is untouched.
    assert set(legacy.grading_families) == {'math'} and legacy.grading_families['math']['cpus'] == 2


def test_env_maps_and_overlay_name_the_kakeya_env(tmp_path):
    from tpu.swarm.ray_train import seed_bootstrap
    from tpu.swarm.ray_train.overlay import GRADING_FILES, PROBLEM_PROMPT_FILES
    assert seed_bootstrap.TASKS['kakeya_thin_triangles'] == ('tpu.science.kakeya_env', 'KakeyaEnv')
    assert '"kakeya_thin_triangles": ("tpu.science.kakeya_env", "KakeyaEnv")' in \
        (REPO / 'tpu/run_ttd_ensemble.py').read_text()
    for name in ('kakeya_env.py', 'kakeya_grade.py', 'kakeya_runner.py', 'kakeya_verify.py', 'isolation.py'):
        assert 'tpu/science/' + name in GRADING_FILES
    assert PROBLEM_PROMPT_FILES['kakeya_thin_triangles'] == 'tpu/science/kakeya_env.py'


# ---- client environment --------------------------------------------------------------------------------

@pytest.mark.parametrize('code, fragment', [
    ('x = 1\n', 'no top-level def run'),
    ('import os\ndef run():\n    return []\n', "import of 'os'"),
    ('from subprocess import run\n', "import of 'subprocess'"),
    ('def run():\n    return eval("1")\n', 'eval()'),
    ('def run():\n    return open("/x").read()\n', 'open()'),
    ('def run():\n    return ().__class__.__bases__\n', '__bases__'),
    ('B = [' + ', '.join(['-0.1'] * 33) + ']\ndef run():\n    return B * 4\n', 'literal list of 33 numbers'),
    ('B = "' + 'ab12' * 60 + '"\ndef run():\n    return []\n', 'long string'),
    ('def run():\n    return [\n', 'SyntaxError'),
    ('def run():\n    pass\n' + '#' * 12001, 'characters; the cap'),
])
def test_static_checks_reject(code, fragment):
    from tpu.science.kakeya_env import static_check
    rejected = static_check(code)
    assert rejected and fragment in rejected[0], rejected


def test_static_checks_accept_reasonable_programs():
    from tpu.science.kakeya_env import static_check
    assert static_check(kv.SEED_PROGRAM) is None
    ok = ('import numpy as np\nfrom scipy.optimize import minimize\nimport math, time, random\n'
          'W = [' + ', '.join(['0.5'] * 32) + ']\n'
          'def run():\n    """A docstring."""\n    return (np.asarray(parent_intercepts) + 0.0).tolist()\n')
    assert static_check(ok) is None


def test_prompt_renders_every_placeholder(monkeypatch):
    from tpu.science import kakeya_env
    monkeypatch.setenv('KAKEYA_BUDGET_S', '120')
    fields = kakeya_env.seed_state_fields()
    prompt = kakeya_env.render_prompt(kv.SEED_PROGRAM, fields['observation'], -fields['value'], kv.KEICH)
    for placeholder in ('{PARENT_AREA}', '{BUDGET}', '{RETURN_BY}', '{CPUS}', '{KILL_GIB}', '{PARENT_CODE}',
                        '{PARENT_FEEDBACK}', '{PARENT_SCORE}', '{GRANDPARENT_SCORE}', '{BASELINE_SCORE}', '{TARGET_SCORE}'):
        assert placeholder not in prompt
    assert 'The budget is\n  120 s wall' in prompt and 'return by about\n  100 s' in prompt
    assert '1 CPU core and 2 GiB (killed above 4 GiB)' in prompt
    assert 'area 0.1192072654' in prompt and '=== Evaluator feedback ===' in prompt
    assert 'Ideas worth trying' in kakeya_env.render_prompt('', '', 0.1, 0.1)
    assert 'Ideas worth trying' not in kakeya_env.render_prompt('', '', 0.1, 0.1, ideas=False)


def test_feedback_block_fits_and_truncates_in_order():
    from tpu.science import kakeya_env
    from tpu.science.feedback import KAKEYA_FEEDBACK_CHARS, render_kakeya
    rng = np.random.default_rng(5)
    parent = kv.keich_intercepts()
    child = (parent + rng.normal(0, 1e-3, 128)).tolist()
    payload = dict(status='ok', phase='aggregate', result=child, verify=kv.verify(child), stdout='',
                   metrics=dict(candidate_seconds=241.7, candidate_cpu_seconds=243.0, candidate_peak_rss_bytes=2 ** 28))
    contract = kakeya_env.build_contract(payload, parent, 0, budget=300, cache_key='k', grader='g')
    block = render_kakeya(contract)
    assert len(block) <= KAKEYA_FEEDBACK_CHARS
    assert 'union by x-band' in block and 'slope blocks' in block and 'resources: wall 241.7 s of 300 s' in block
    assert contract['reward'] == pytest.approx(kv.reward(kv.kakeya_area(child)))
    assert render_kakeya(contract, max_chars=1200).count('slope blocks') == 0
    tiny = render_kakeya(contract, max_chars=10)
    assert 'table omitted' in tiny and 'union by x-band (' not in tiny
    json.dumps(contract, allow_nan=False)


def test_failure_feedback_points_at_the_models_own_line():
    from tpu.science import kakeya_env
    code = 'def run():\n    x = 1\n    return kakeya_aera(x)\n'
    program, offset = kakeya_env.program_for(code, kv.keich_intercepts())
    stdout = f'Traceback (most recent call last):\n  File "/work/program.py", line {offset + 3}, in run\n'
    payload = dict(status='runtime_error', phase='run', error="NameError: name 'kakeya_aera' is not defined",
                   error_kind='NameError', stdout=stdout, metrics={})
    contract = kakeya_env.build_contract(payload, kv.keich_intercepts(), offset, budget=300, cache_key='k', grader='g')
    block = kakeya_env.render(contract)
    assert 'reward 0 ' in block and "NameError: name 'kakeya_aera' is not defined (line 3 of your program)" in block
    assert contract['reward'] == 0.0 and contract['score'] is None


def test_cache_key_covers_program_parent_budget_and_replica():
    from tpu.science import kakeya_env
    a, _ = kakeya_env.program_for(kv.SEED_PROGRAM, kv.keich_intercepts())
    b, _ = kakeya_env.program_for(kv.SEED_PROGRAM, kv.keich_intercepts() + 1e-9)
    key = kakeya_env.cache_key(a, 300, 'g')
    assert len(key) == 32 and key == kakeya_env.cache_key(a, 300, 'g')
    assert len({key, kakeya_env.cache_key(b, 300, 'g'), kakeya_env.cache_key(a, 120, 'g'),
                kakeya_env.cache_key(a, 300, 'h'), kakeya_env.cache_key(a, 300, 'g', replica=1)}) == 5


def test_initial_state_is_the_keich_seed():
    from tpu.science.kakeya_env import KakeyaEnv
    state = KakeyaEnv.create_initial_state('')
    assert state.code == kv.SEED_PROGRAM and state.construction == kv.keich_intercepts().tolist()
    assert -state.value == kv.kakeya_area(kv.keich_intercepts())
    assert 'status: ok | reward 0.500000' in state.observation and 'resources:' not in state.observation
    assert KakeyaEnv.create_initial_state('').id != state.id


@needs_bwrap
def test_reward_end_to_end_on_the_local_runner(monkeypatch):
    from ttt_discover import State
    from tpu.science.kakeya_env import KakeyaEnv, KakeyaReward
    monkeypatch.setenv('KAKEYA_BUDGET_S', '30')
    parent = KakeyaEnv.create_initial_state('')
    grader = KakeyaReward(eval_backend='local')
    improved = ('import numpy as np\n\ndef run():\n'
                '    b = np.asarray(parent_intercepts, dtype=float).copy()\n'
                '    best = kakeya_area(b)\n'
                '    for i in range(0, 128, 8):\n'
                '        for s in (1e-3, -1e-3):\n'
                '            c = b.copy(); c[i] += s\n'
                '            a = kakeya_area(c)\n'
                '            if a < best:\n'
                '                b, best = c, a\n'
                '    return b.tolist()\n')
    row = grader.get_reward(improved, parent)
    assert row['correctness'] == 1.0 and row['raw_score'] <= kv.KEICH
    assert row['reward'] == pytest.approx(kv.reward(row['raw_score'])) and row['reward'] >= 0.5
    assert row['result_construction'] and row['stdout'].startswith('=== Evaluator feedback ===')
    assert row['metrics']['kakeya/status'] == 'ok'
    rejected = grader.get_reward('import os\ndef run():\n    return []\n', parent)
    assert rejected['correctness'] == 0.0 and rejected['reward'] == 0.0
    assert 'compile_error' in rejected['stdout'] and 'static source check' in rejected['stdout']
    child = State(timestep=0, code=improved, value=-row['raw_score'], construction=row['result_construction'],
                  observation=row['stdout'], parent_values=[parent.value])
    again = grader.get_reward(kv.SEED_PROGRAM, child)
    assert again['correctness'] == 1.0 and again['raw_score'] == pytest.approx(kv.KEICH, abs=1e-16)


@needs_bwrap
def test_grade_admitted_under_the_no_sudo_unit(tmp_path, monkeypatch):
    """The della path: SCIENCE_GRADING_ISOLATION=bwrap runs the runner under tpu.science.unit, candidate nested."""
    from tpu.science import core_pool, kakeya_grade
    monkeypatch.setattr(core_pool, 'acquire', lambda cpus, gib, deadline_seconds, physical=False: (
        sorted(os.sched_getaffinity(0))[:cpus] if physical else pytest.fail('Kakeya must use physical admission'),
        nullcontext()))
    monkeypatch.setenv('SCIENCE_GRADING_ISOLATION', 'bwrap')
    monkeypatch.setattr(kakeya_grade.supervisor, 'environment',
                        lambda: dict(PATH='/usr/bin:/bin', SCIENCE_GRADING_ISOLATION='bwrap', PYTHONPATH=str(REPO)))
    spec = dict(program_code=kv.reference_program(), function_name='run', eval_timeout_seconds=30, systemd=True)
    import tempfile
    # The unit gives the runner a private /tmp, so the worker root must live elsewhere (as on real hosts).
    root = Path(tempfile.mkdtemp(prefix='.kakeya-unit-test-', dir=REPO))
    try:
        result = kakeya_grade.grade_kakeya_admitted(spec, FAMILIES, root=root)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    assert kv.check_reference(result) is None, result
    assert result['metrics']['hard_memory_bytes'] == 4 * 1024 ** 3


def test_admission_compacts_long_prompts():
    from tpu.science import kakeya_env
    fields = kakeya_env.seed_state_fields()
    compact = kakeya_env.compact_feedback(fields['observation'])
    assert 'slope blocks' in fields['observation'] and 'slope blocks' not in compact
    assert 'union by x-band' in compact and compact.endswith('=== end feedback ===')

    class Env(kakeya_env.KakeyaEnv):
        def __init__(self, state, tokens):
            self.initial_state, self.tokens = state, tokens

        def _count_tokens(self, text):
            return self.tokens(text)
    state = kakeya_env.KakeyaEnv.create_initial_state('')
    assert 'Ideas worth trying' in Env(state, lambda t: 100).get_question()
    shorter = Env(state, lambda t: 7000 if 'Ideas' in t else 100).get_question()
    assert 'Ideas worth trying' not in shorter and 'slope blocks' in shorter
    shortest = Env(state, lambda t: 7000).get_question()
    assert 'Ideas worth trying' not in shortest and 'slope blocks' not in shortest


# ---- readiness fixes (2026-11-28, KAKEYA_READINESS_DIAG.md): symlinked interpreters, missing bwrap, runner crashes --

def _uv_like_chain(tmp_path):
    """venv/bin/python -> uv/cpython-3.12-plat/bin/python3.12, where uv/cpython-3.12-plat -> cpython-3.12.16-plat."""
    real = tmp_path / 'uv' / 'cpython-3.12.16-plat'
    (real / 'bin').mkdir(parents=True)
    (real / 'bin' / 'python3.12').write_text('#!/bin/sh\n')
    (tmp_path / 'uv' / 'cpython-3.12-plat').symlink_to('cpython-3.12.16-plat')
    (tmp_path / 'venv' / 'bin').mkdir(parents=True)
    (tmp_path / 'venv' / 'bin' / 'python').symlink_to(tmp_path / 'uv' / 'cpython-3.12-plat' / 'bin' / 'python3.12')
    return tmp_path / 'venv' / 'bin' / 'python', real


def test_python_mounts_follow_the_interpreter_symlink_chain(tmp_path, monkeypatch):
    from tpu.science import isolation
    python, real = _uv_like_chain(tmp_path)
    monkeypatch.setattr(isolation.subprocess, 'check_output',
                        lambda *a, **k: json.dumps([str(tmp_path / 'venv'), str(real)]))
    mounts = isolation.python_mounts(python)
    assert (str(tmp_path / 'venv'), str(tmp_path / 'venv')) in mounts and (str(real), str(real)) in mounts
    # the minor-version link must exist inside the sandbox, bound to its real directory
    assert (real.resolve(), tmp_path / 'uv' / 'cpython-3.12-plat') in mounts


@needs_bwrap
def test_sandbox_execs_an_interpreter_reached_through_a_symlinked_directory(tmp_path):
    """The farm failure: bwrap execvp of envs/<x>/bin/python whose target sits behind a directory symlink."""
    from tpu.science.isolation import command, python_mounts
    base = Path(sys.base_prefix).resolve()
    exe = Path(sys.executable).resolve()
    (tmp_path / 'uv').mkdir()
    (tmp_path / 'uv' / 'minor').symlink_to(base)
    (tmp_path / 'venv' / 'bin').mkdir(parents=True)
    linked = tmp_path / 'venv' / 'bin' / 'python'
    linked.symlink_to(tmp_path / 'uv' / 'minor' / exe.relative_to(base))
    # a venv as uv writes it: home names the minor-version link, so sys.prefix is the venv (mounted as such)
    (tmp_path / 'venv' / 'pyvenv.cfg').write_text(f"home = {tmp_path / 'uv' / 'minor' / exe.parent.relative_to(base)}\n")
    proc = subprocess.run(command([str(linked), '-I', '-c', 'print(6 * 7)'], readonly=python_mounts(linked)),
                          capture_output=True, text=True, timeout=60, env={'PATH': '/usr/bin:/bin'})
    assert proc.returncode == 0 and proc.stdout.strip() == '42', proc.stderr


def _request(tmp_path, systemd=False):
    request = tmp_path / 'request.json'
    request.write_text(json.dumps(dict(program_code=kv.reference_program(), function_name='run', cpus=[0],
                                       eval_timeout_seconds=30, verify_timeout_seconds=30, systemd=systemd)))
    return request, tmp_path / 'job' / 'result.json'


def test_runner_without_bwrap_exits_before_the_start_marker(tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, 'which', lambda name, path=None: None)
    request, result = _request(tmp_path)
    assert kakeya_runner.main(['--request', str(request), '--result', str(result)]) != 0
    assert not (result.parent / 'started.json').exists() and not result.exists()


def test_runner_exception_is_an_infra_error_not_a_grade(tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, 'which', lambda name, path=None: '/usr/bin/bwrap')

    def broken(request, work):
        raise FileNotFoundError(2, "No such file or directory: 'bwrap'")
    monkeypatch.setattr(kakeya_runner, 'grade', broken)
    request, result = _request(tmp_path)
    assert kakeya_runner.main(['--request', str(request), '--result', str(result)]) == 0
    payload = json.loads(result.read_text())
    assert payload['status'] == 'infra_error' and payload['error_kind'] == 'Runner' and 'bwrap' in payload['error']


@pytest.mark.parametrize('behaviour,match', [
    # the runner writes the start marker, then crashes with a traceback and no result (the farm failure)
    ('crash', 'runner crashed'),
    # the runner writes the start marker and an infra_error result (a missing bwrap seen after the check)
    ('infra', 'validator failure'),
])
def test_runner_failures_after_the_start_marker_are_infrastructure(tmp_path, monkeypatch, behaviour, match):
    from tpu.science import core_pool, kakeya_grade
    from tpu.science.math_grade import GradingInfrastructureFailure
    fake = tmp_path / 'fake-python'
    fake.write_text('#!/usr/bin/env python3\n'
                    'import json, sys\nfrom pathlib import Path\n'
                    'result = Path(sys.argv[sys.argv.index("--result") + 1])\n'
                    '(result.parent / "started.json").write_text("{}")\n'
                    + ('result.write_text(json.dumps(dict(status="infra_error", error="bwrap missing", metrics={})))\n'
                       if behaviour == 'infra' else
                       'print("Traceback (most recent call last):\\nFileNotFoundError: bwrap", file=sys.stderr)\n'
                       'sys.exit(1)\n'))
    fake.chmod(0o755)
    monkeypatch.setattr(core_pool, 'acquire', lambda *a, **k: ([0], nullcontext()))
    monkeypatch.setattr(kakeya_grade.sys, 'executable', str(fake))
    spec = dict(program_code='x', function_name='run', eval_timeout_seconds=5, systemd=False)
    with pytest.raises(GradingInfrastructureFailure, match=match):
        kakeya_grade.grade_kakeya_admitted(spec, FAMILIES, root=tmp_path / 'root')
