"""The craftax grading family: static contract, family hash scope, the Ray task's child handling (fake venv python),
readiness check, farm validation, client feedback/reward and env plumbing, and the registry/config wiring."""
import json
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
CX = ROOT / 'tpu/science/craftax'

RESULT = dict(
    status='ok', harness='craftax-harness-v2', pool='search', seeds=list(range(8)), num_seeds=8,
    return_pct_per_seed=[55.2, 54.7, 55.1, 54.6, 55.9, 54.8, 50.5, 53.8], return_pct=54.3, return_pct_se=0.6,
    success_pct_per_seed=[59.0, 58.6, 59.2, 58.8, 60.1, 58.7, 55.0, 58.3], success_pct=58.5,
    achievements={'collect_wood': 99.0, 'collect_coal': 47.0, 'collect_iron': 7.0, 'collect_diamond': 0.0},
    curve_return_pct=[18.6, 33.3, 44.3, 52.0], mean_episode_length=232.0,
    candidate_metrics_last10pct={'ent': 1.07, 'approx_kl': 0.019}, compile_s=95.0, run_s=650.0, s_per_seed=81.2,
    peak_hbm_gib=10.0, device_kind='TPU v6 lite')


def test_static_contract_accepts_seed_and_rejects_escapes():
    from tpu.science.craftax.contract import static_check
    cfg, err = static_check((CX / 'seed_program.py').read_text())
    assert err is None and cfg == dict(num_envs=48, rollout_len=96)
    seed = (CX / 'seed_program.py').read_text()
    for bad, needle in [('import os\n', "'os'"), ('X = getattr(jnp, "ones")\n', 'getattr'),
                        ('X = jnp.__dict__\n', '__dict__'), ('X = jax._src\n', 'private'),
                        ('from jax.custom_batching import custom_vmap\n', 'custom_batching'),
                        ('X = jax.debug\n', 'debug'), ('import numpy as np\nX = np.load\n', 'load')]:
        cfg, err = static_check(seed + '\n' + bad)
        assert cfg is None and needle in err, (bad, err)
    cfg, err = static_check(seed.replace('CONFIG = dict(num_envs=48, rollout_len=96)',
                                         'CONFIG = dict(num_envs=50, rollout_len=96)'))
    assert cfg is None and 'num_envs' in err


def test_contract_has_no_jax_import():
    src = (CX / 'contract.py').read_text()
    assert 'import jax' not in src and 'import numpy' not in src


def test_family_hash_excludes_client_files(tmp_path):
    import shutil
    from tpu.science.craftax import settings as S
    copy = tmp_path / 'craftax'
    shutil.copytree(CX, copy, ignore=shutil.ignore_patterns('__pycache__'))
    before = S.family_sha256(copy)
    (copy / 'env.py').write_text((copy / 'env.py').read_text() + '\n# client only\n')
    (copy / 'feedback.py').write_text((copy / 'feedback.py').read_text() + '\n# client only\n')
    (copy / 'prompt.md').write_text('changed')
    assert S.family_sha256(copy) == before
    (copy / 'harness.py').write_text((copy / 'harness.py').read_text() + '\n# farm\n')
    assert S.family_sha256(copy) != before


def _fake_python(tmp_path, body):
    """A stand-in for the venv python: runs `-m tpu.science.craftax.child SPEC OUT` by executing ``body``."""
    script = tmp_path / 'fakepy'
    script.write_text('#!' + sys.executable + '\nimport json, sys\nspec, out = sys.argv[3], sys.argv[4]\n'
                      + textwrap.dedent(body))
    script.chmod(0o755)
    return script


def test_run_child_ok_timeout_and_infra(tmp_path, monkeypatch):
    from tpu.science.craftax import grade, settings as S
    monkeypatch.setattr(S, 'STATE', tmp_path)
    (tmp_path / 'run').mkdir()
    ok = _fake_python(tmp_path, f"json.dump({json.dumps(RESULT)!r} and json.loads({json.dumps(json.dumps(RESULT))}), open(out, 'w'))\n")
    res = grade.run_child(ok, 0, ROOT, dict(source='x', pool='search', seeds=[0, 1], permute=True), 'r1')
    assert res['status'] == 'ok' and res['return_pct'] == 54.3
    cand = "open(out + '.phase', 'w').write('candidate')\n"
    died = _fake_python(tmp_path, cand + "raise SystemExit(3)\n")
    assert grade.run_child(died, 0, ROOT, dict(source='x', pool='search', seeds=[0], permute=True), 'r2')['status'] == 'child_died'
    early = _fake_python(tmp_path, "open(out + '.phase', 'w').write('preflight')\nraise SystemExit(3)\n")
    with pytest.raises(grade.GradingInfrastructureFailure):   # died before candidate code ran: the farm's fault
        grade.run_child(early, 0, ROOT, dict(source='x', pool='search', seeds=[0], permute=True), 'r2b')
    oom = _fake_python(tmp_path, cand + "print('RESOURCE_EXHAUSTED: out of memory'); raise SystemExit(1)\n")
    assert grade.run_child(oom, 0, ROOT, dict(source='x', pool='search', seeds=[0], permute=True), 'r3')['status'] == 'resource_exceeded'
    monkeypatch.setattr(S, 'deadline_s', lambda n: 1)
    slow = _fake_python(tmp_path, cand + "import time; time.sleep(30)\n")
    assert grade.run_child(slow, 0, ROOT, dict(source='x', pool='search', seeds=[0], permute=True), 'r4')['status'] == 'timeout'
    monkeypatch.setattr(S, 'deadline_s', lambda n: 60)
    infra = _fake_python(tmp_path, "json.dump(dict(status='evaluator_error', message='boom'), open(out, 'w'))\n")
    with pytest.raises(grade.GradingInfrastructureFailure):
        grade.run_child(infra, 0, ROOT, dict(source='x', pool='search', seeds=[0], permute=True), 'r5')


def test_chip_env_is_single_chip():
    from tpu.science.craftax.grade import chip_env
    import os
    os.environ['TPU_WORKER_ID'] = '3'
    env = chip_env(2, ROOT)
    assert env['TPU_VISIBLE_CHIPS'] == '2' and env['TPU_PROCESS_BOUNDS'] == '1,1,1'
    assert 'TPU_WORKER_ID' not in env and 'JAX_COMPILATION_CACHE_DIR' not in env


def test_check_reference():
    from tpu.science.craftax import grade, settings as S
    base = json.loads(S.BASELINE.read_text())
    seeds = list(range(8))
    exact = dict(RESULT, return_pct_per_seed=[base['scores'][f'search:{s}'] for s in seeds],
                 success_pct_per_seed=[base['success_scores'][f'search:{s}'] for s in seeds])
    assert grade.check_reference(exact) is None
    off = dict(exact, return_pct_per_seed=[x + 0.5 for x in exact['return_pct_per_seed']])
    assert 'differs' in grade.check_reference(off)
    assert grade.check_reference(dict(off, device_kind='TPU v5p')) is None      # other chip: within 4 points
    assert 'did not grade ok' in grade.check_reference(dict(status='timeout'))


def test_feedback_and_reward():
    from tpu.science.craftax import feedback as F, settings as S
    text = F.block(RESULT, 'success')
    assert 'reward' in text and 'score 58.5' in text and 'frontier' in text and 'per seed:' not in text
    assert F.reward_of(F.baseline_score('success'), 'success') == 0.5
    assert F.reward_of(F.baseline_score('return') + 10, 'return') == 1.0
    assert F.reward_of(None) == 0.0
    bad = F.block(dict(status='timeout', phase='train', message='projected too slow'))
    assert 'reward 0' in bad and 'projected too slow' in bad


def test_reward_b_slopes():
    """Reward B: slope 1/20 at or above the pooled baseline (58.21), 1/50 below it, clip [0.01, 1], invalid 0."""
    from tpu.science.craftax import feedback as F
    base = F.baseline_score('success')
    assert abs(base - 58.21) < 0.01
    r = lambda s: F.reward_of(s, 'success')
    assert r(base) == 0.5
    assert r(45.0) == pytest.approx(0.5 + (45.0 - base) / 50, abs=1e-4) and abs(r(45.0) - 0.2358) <= 1e-4
    assert r(38.0) == pytest.approx(0.5 + (38.0 - base) / 50, abs=1e-4) and abs(r(38.0) - 0.0958) <= 1e-4
    assert r(58.628) == pytest.approx(0.5 + (58.628 - base) / 20, abs=1e-4) and abs(r(58.628) - 0.5209) <= 2e-4
    floor_at = base - 0.49 * 50                                  # ~33.71
    assert abs(floor_at - 33.71) < 0.01
    assert r(floor_at + 0.1) > 0.01 and r(floor_at) == 0.01 and r(floor_at - 5) == 0.01 and r(0.0) == 0.01
    assert r(base + 10) == 1.0 and r(100.0) == 1.0 and r(base + 9.9) < 1.0
    assert r(base - 0.01) == 0.4998 and r(base + 0.01) == 0.5005    # continuous and monotone across the baseline
    assert F.reward_of(None) == 0.0
    pytest.importorskip('ttt_discover')                         # invalid programs (any non-ok status) stay at 0
    from tpu.science.craftax import env as E
    row = E.result_row(dict(status='invalid', phase='static', message='x'), 'block', 'k')
    assert row['reward'] == 0.0 and row['correctness'] == 0.0


def test_env_grade_code_and_prompt():
    pytest.importorskip('ttt_discover')
    from tpu.science.craftax import env as E
    seed = (CX / 'seed_program.py').read_text()
    row = E.grade_code(seed, grade=lambda code, key: (RESULT, False))
    assert row['correctness'] == 1.0 and 0 < row['reward'] <= 1 and row['stdout'].startswith('=== Evaluator')
    contract = json.loads(row['metrics']['craftax/contract_json'])
    assert contract['metric'] in ('success', 'return') and contract['per_seed']['seeds'] == list(range(8))
    rej = E.grade_code('import os\n', grade=lambda *a: pytest.fail('graded a rejected source'))
    assert rej['reward'] == 0.0 and 'not allowed' in rej['stdout']
    prompt = E.render_prompt(seed, row['stdout'], 58.5, 57.0)
    assert '{PARENT_' not in prompt and '{SCORE_DEFINITION}' not in prompt and '+1.5' in prompt
    assert 'CHANGE:' in prompt and prompt.count('def update(') >= 1


def test_farm_validation():
    from tpu.swarm.ray_train.grading_service import GradingService
    ok = GradingService.validate_craftax(None, dict(source='x', family_sha256='abc'))
    assert ok['pool'] == 'search' and ok['seeds'] == list(range(8))
    for bad in [dict(source=''), dict(source='x', pool='train'), dict(source='x', seeds=[0, 0]),
                dict(source='x', seeds=list(range(17))), dict(source='x', admission_timeout_s=0)]:
        with pytest.raises(ValueError):
            GradingService.validate_craftax(None, bad)


def test_registry_and_config_wiring():
    from tpu.newenvs import registry as R
    from tpu.swarm.ray_train import config as C
    assert 'craftax' in C.GRADING_FAMILIES and C.CONSTRUCTION_ENVS['craftax_learner'] == 'craftax'
    p = R.PROBLEMS['craftax']
    assert p.ttd_env == 'craftax_learner' and p.grader_family == 'craftax'
    assert R.craftax_farm_family(8) == {'craftax': {'slots_per_host': 8}}
    src = (ROOT / 'tpu/run_ttd_ensemble.py').read_text()
    assert '"craftax_learner": ("tpu.science.craftax.env", "CraftaxEnv")' in src


def test_prebuilt_venv_used_only_when_pins_match(tmp_path, monkeypatch):
    from tpu.science.craftax import grade, settings as S
    monkeypatch.setattr(S, 'STATE', tmp_path / 'state')
    want = {p.split('==')[0].split('[')[0]: p.split('==')[1] for p in S.VENV_PACKAGES}
    want['jaxlib'] = want['jax']
    venv = tmp_path / 'venv'
    (venv / 'bin').mkdir(parents=True)
    py = venv / 'bin' / 'python'
    py.write_text('#!' + sys.executable + '\nimport json\nprint(json.dumps(' + repr(want) + '))\n')
    py.chmod(0o755)
    monkeypatch.setenv('CRAFTAX_VENV', str(venv))
    assert grade.prebuilt_venv() == py
    wrong = dict(want, jax='0.4.38')
    py.write_text('#!' + sys.executable + '\nimport json\nprint(json.dumps(' + repr(wrong) + '))\n')
    assert grade.prebuilt_venv() is None
    monkeypatch.delenv('CRAFTAX_VENV')
    assert grade.prebuilt_venv() is None


def test_static_contract_blocks_module_escapes():
    from tpu.science.craftax.contract import static_check
    seed = (CX / 'seed_program.py').read_text()
    for bad in ['import dataclasses\nX = dataclasses.sys.modules\n', 'import operator\n',
                'jnp.zeros = None\n', 'nn.Dense.__call__ = None\n', 'del jax.random\n', 'X = jax.numpy.load\n',
                'def f():\n    print(1)\n' if False else 'X = jax.config\n']:
        cfg, err = static_check(seed + '\n' + bad)
        assert cfg is None, bad
    assert static_check(seed + '\nx = 1\nx += 2\n')[1] is None          # ordinary assignments still fine
    assert static_check('x' * 8_501)[1] is not None and '8,500' in static_check('x' * 8_501)[1]


def test_child_inherits_chip_lock(tmp_path, monkeypatch):
    import fcntl
    from tpu.science.craftax import grade, settings as S
    monkeypatch.setattr(S, 'STATE', tmp_path)
    (tmp_path / 'run').mkdir()
    chip, lock = grade.acquire(1, __import__('time').monotonic() + 5)
    # The child holds the inherited flock fd: while it runs, the lock cannot be taken even after the parent closes.
    body = ("open(out + '.phase', 'w').write('candidate')\nimport time; time.sleep(3)\n"
            "json.dump(dict(status='ok'), open(out, 'w'))\n")
    fake = _fake_python(tmp_path, body)
    import threading
    res = {}
    t = threading.Thread(target=lambda: res.update(r=grade.run_child(fake, chip, ROOT, dict(source='x', pool='search',
                                                                       seeds=[0], permute=True), 'rl', lock)))
    t.start()
    __import__('time').sleep(1)
    lock.close()                                   # the Ray worker side lets go...
    probe = open(S.lock_path(chip), 'a')
    with pytest.raises(BlockingIOError):           # ...but the child still owns the chip
        fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
    t.join()
    fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)   # free once the child exited
    assert res['r']['status'] == 'ok'


def test_static_contract_blocks_review_gadgets():
    from tpu.science.craftax.contract import static_check
    seed = (CX / 'seed_program.py').read_text()
    for bad in ['import typing\nX = typing.get_type_hints\n', 'import functools\nX = functools.update_wrapper\n',
                'import functools\nX = functools.wraps\n', 'm = jnp\nm.zeros = None\n', 'm = jax.random\nm.split = None\n']:
        assert static_check(seed + '\n' + bad)[0] is None, bad


def test_craftax_farm_cannot_share_host():
    from tpu.swarm.ray_train import config as C
    src = (ROOT / 'tpu/swarm/ray_train/config.py').read_text()
    assert "craftax and janestreet grading cannot share a host" in src


@pytest.mark.parametrize('accelerator,slots,ok', [('tpu-v6e-128', 4, True), ('tpu-v5p-16', 4, True),
                                                  ('tpu-v6e-8', 8, True), ('tpu-v6e-128', 8, False),
                                                  ('tpu-v6e-8', 4, False)])
def test_grading_only_farm_config_validates(accelerator, slots, ok):
    """d95c84c6 regression: a real grading_only craftax farm config must pass Config.validate()
    (chips_per_host is 0 on grading_only hosts, so the slot check uses the physical chip count)."""
    pytest.importorskip('jax')
    from tpu.newenvs import registry as R
    from tpu.swarm.ray_train.config import Config
    from tpu.swarm.ray_train.bootstrap import workload_resources
    raw = dict(run_id='cfxfarm-t', accelerator=accelerator, hosts=1, grading_only=True,
                                 trainer={'hosts': 0}, inference_only=True, inference_only_ranks=[0],
                                 systemd_runtime=True, checkpoint_cleanup_timeout=0, bucket=R.CAMPAIGN['bucket'],
                                 base_bundle=R.CAMPAIGN['bucket'] + '/code-bundles/x.tar.gz',
                                 base_bundle_sha256='0' * 64, root='~/.cache/f', model_preset='qwen3.5-27b',
                                 inference={'routing': 'ingress', 'require_lease': True, 'restart_limit': 0},
                                 grading={'families': R.craftax_farm_family(slots), 'drain_seconds': 1500},
                                 cache={'reserve_gib': 160}, zone='us-east5-b' if accelerator == 'tpu-v6e-8' else 'us-east5-a', assigned_host_ips=['10.0.0.1'],
                                 physical_node='node', single_bucket=True)
    if not ok:
        with pytest.raises(ValueError, match='craftax grading: a grading_only TPU farm with one slot per chip'):
            Config.from_dict(raw).validate()
        return
    farm = Config.from_dict(raw)
    farm.validate()
    assert workload_resources(farm, 0)['grading_craftax'] == slots


@pytest.mark.parametrize('name', ['cfxfarm-v6e128cl3p-h04', 'cfx-gemma-s1'])
def test_generated_launch_profiles_validate(name):
    """Real generated launch profiles (copied from the executor's gen_cfx_farms.py / gen_craftax.py output, 12-22):
    the grading_only v6e-128 farm (chips_per_host 0) and a v6e-128 trainer must load and validate."""
    pytest.importorskip('jax')
    from tpu.swarm.ray_train.config import Config
    from tpu.swarm.ray_train.bootstrap import workload_resources
    config = Config.from_dict(json.loads((ROOT / f'tpu/newenvs/tests/data/{name}.json').read_text()))
    config.validate()
    if config.grading_only:
        assert config.chips_per_host == 0 and workload_resources(config, 0)['grading_craftax'] == 4
    else:
        assert config.client_env['TTD_ENV'] == 'craftax_learner'


GUARD_PROBE = r'''
import sys, json
from tpu.science.craftax.harness import load
from tpu.science.craftax.contract import static_check
SEED = open("tpu/science/craftax/seed_program.py").read()
ok_src = """
import numpy as np
import jax.numpy as jnp
a = np.arange(12.0).reshape(3, 4)
R = [a.mean(), a.all(), a.any(), a.sum(), a.std(), a.max(), a.clip(0, 1), repr(a), f"{a.mean():.3f}",
     np.linalg.norm(a), np.random.default_rng(0).normal(size=3), np.asarray(jnp.ones(3)).mean(), np.isfinite(a).all()]
"""
load(ok_src, "probe_ok")
blocked = {}
for name, src in {"import_glob": "import glob", "import_os": "import os", "import_private": "import numpy._core._methods",
                  "from_private": "from numpy._core import _methods", "np_load": "import numpy as np\nx = np.load('s.npy')",
                  "np_fromfile": "import numpy as np\nx = np.fromfile('s')", "np_memmap": "import numpy as np\nx = np.memmap('s')",
                  "np_loadtxt": "import numpy as np\nx = np.loadtxt('s')", "open": "x = open('s')", "pathlib": "import pathlib",
                  "dunder_import": "m = __import__('os')", "getattr": "import numpy as np\nf = getattr(np, 'load')"}.items():
    cfg, err = static_check(SEED + "\n" + src + "\n")
    blocked[name] = "static" if cfg is None and err else "static-pass"
for name, src in {"rt_glob": "import glob", "rt_os": "import os"}.items():
    try:
        load(src, "probe_" + name); blocked[name] = "loaded"
    except ImportError:
        blocked[name] = "runtime"
print(json.dumps(blocked))
'''


def test_numpy_methods_load_in_fresh_interpreter_and_file_access_stays_blocked():
    """12-22 (the ZAP guard bug): numpy's C code imports numpy._core._methods through the candidate's __import__;
    the runtime guard rejected the private segment and every program using ndarray.mean/.all/repr scored 0.
    Fresh interpreter so numpy's internal import caches are cold (as in a grade's child process)."""
    import subprocess
    pytest.importorskip('jax')
    r = subprocess.run([sys.executable, '-c', GUARD_PROBE], capture_output=True, text=True, cwd=ROOT,
                       env={**__import__('os').environ, 'JAX_PLATFORMS': 'cpu', 'PYTHONPATH': str(ROOT)}, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    blocked = json.loads(r.stdout.strip().splitlines()[-1])
    assert all(v in ('static', 'runtime') for v in blocked.values()), blocked


SWEEP_OK = {  # 12-22 Fable sweep: ordinary programs the contract wrongly rejected (each fails on baedf996)
    'namedtuple_methods': 'from typing import NamedTuple\nclass S(NamedTuple):\n    a: int\n'
                          'S2 = S(1)._replace(a=2)\nD = S2._asdict()\nF = S._fields',
    'list_extend': 'PARTS = []\nPARTS.extend([1, 2])',
    'flax_train_state': 'from flax.training import train_state\nTS = train_state.TrainState',
    'self_io_training_lib': 'class Q:\n    def __init__(self):\n        self.io, self.training, self.lib, self.testing = 1, 2, 3, 4\n'
                            '        self.experimental, self.tracing, self.sleep = 5, 6, 7',
    'self_core_config': 'class G(nn.Module):\n    def setup(self):\n        self.core = nn.GRUCell(8)\n'
                        '        self.config = dict(a=1)\n    def __call__(self, x):\n        return self.core(x, x)',
    'module_named_variables': 'def g(x):\n    upd, os = x, x\n    sys, pickle, harness, input = 1, 2, 3, 4\n'
                              '    return upd, os, sys, pickle, harness, input',
    'dunder_docstring': 'def h():\n    """Calls Agent.__call__ twice."""\n    return 1',
    'main_guard': 'if __name__ == "__main__":\n    pass',
}
SWEEP_STILL_BLOCKED = {
    'jax_config': 'jax.config.update("jax_enable_x64", True)', 'jax_extend': 'X = jax.extend',
    'aliased_config': 'j = jax\nj.config.update("a", 1)', 'module_as_argument': 'def f(m):\n    return m.config\nX = f(jax)',
    'module_in_list': 'M = [jax]', 'module_returned': 'def f():\n    return jax', 'flax_core': 'import flax\nX = flax.core',
    'from_jax_config': 'from jax import config', 'from_x_import_os': 'from jax import os', 'private': 'X = jnp._src',
    'dunder_string': 'X = "__class__"', 'dunder_string_arg': 'X = str("__dict__")', 'np_load': 'import numpy as np\nX = np.load',
    'np_fromfile': 'import numpy as np\nX = np.fromfile("s")', 'np_memmap': 'import numpy as np\nX = np.memmap("s")',
    'open': 'X = open("f")', 'getattr': 'X = getattr(jnp, "ones")', 'import_os': 'import os', 'import_glob': 'import glob',
    'import_pathlib': 'import pathlib', '__import__': 'X = __import__("os")', 'other_dunder_compare': 'if __name__ == "__x__":\n    pass',
    'fstring_dunder': 'X = f"__{1}"', 'ndarray_dump': 'import numpy as np\nnp.ones(2).dump("f")',
    'np_lib_anywhere_io': 'def f(m):\n    return m.npyio\nX = f(jnp.ones(1))', 'jax_experimental': 'X = jax.experimental',
    'np_testing': 'import numpy as np\nX = np.testing', 'read_array': 'X = jnp.ones(1).read_array', 'gfile': 'X = jnp.GFile',
    'checkpoints': 'X = jnp.checkpoints', 'flax_checkpoints': 'from flax.training import checkpoints', 'serialization': 'X = jnp.serialization', 'eval': 'X = eval("1")', 'vars': 'X = vars()', 'globals': 'X = globals()',
}


@pytest.mark.parametrize('name', sorted(SWEEP_OK))
def test_sweep_false_positives_now_pass(name):
    from tpu.science.craftax.contract import static_check
    cfg, err = static_check((CX / 'seed_program.py').read_text() + '\n' + SWEEP_OK[name] + '\n')
    assert err is None, err


@pytest.mark.parametrize('name', sorted(SWEEP_STILL_BLOCKED))
def test_sweep_relaxations_keep_escapes_blocked(name):
    from tpu.science.craftax.contract import static_check
    cfg, err = static_check((CX / 'seed_program.py').read_text() + '\n' + SWEEP_STILL_BLOCKED[name] + '\n')
    assert cfg is None and err, name


def test_python_float_metric_is_not_a_compile_error():
    """12-22 sweep: metrics["lr"] = LR (a Python float) made the trainer's finite() raise AttributeError (compile_error)."""
    pytest.importorskip('jax')
    import jax.numpy as jnp
    from tpu.science.craftax import harness as H
    from tpu.science.craftax.contract import static_check
    assert bool(H.finite({'lr': 4.5e-4, 'n': 3, 'x': jnp.ones(())})) and not bool(H.finite({'lr': float('nan')}))
    src = (CX / 'seed_program.py').read_text().replace(
        '{k: v.mean() for k, v in mets.items()}', 'dict({k: v.mean() for k, v in mets.items()}, lr=LR)')
    cfg, err = static_check(src)
    assert err is None, err
    H.validate_program(H.load(src, 'float_metric'), cfg)
