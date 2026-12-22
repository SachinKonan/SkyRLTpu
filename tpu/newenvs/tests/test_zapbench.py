"""The zapbench grading family: static contract, family hash scope, the data split, the child/parent split (targets
never in the candidate's process), scoring, the isolated-window leak check, the Ray task's child handling (fake venv
python), readiness check, farm validation, client feedback/reward and env plumbing, and the registry/config wiring
(incl. a real grading-only v6e farm config: the Craftax 12-22 slots-vs-chips_per_host failure)."""
import json
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
ZB = ROOT / 'tpu/science/zapbench'

PERSISTENCE = textwrap.dedent('''
    import numpy as np
    LAST_INFO = {}
    def forecast(X_train, predict_inputs, X_train_condition_lengths=None, random_state=None, time_budget_s=None, **kw):
        LAST_INFO.update(kind='persistence')
        return np.repeat(predict_inputs[:, -1:], 32, axis=1)
''')

def small_data(tmp_path, F=16, lengths=(400, 500, 600)):
    from tpu.science.zapbench import data
    rng = np.random.default_rng(0)
    train = rng.normal(size=(sum(lengths), F)).astype(np.float32).cumsum(0) * 0.01
    n = data.build(train, list(lengths), tmp_path / 'inputs', tmp_path / 'targets', tag='t')
    return train, n


def test_static_contract_accepts_seed_and_rejects_escapes():
    from tpu.science.zapbench.contract import static_check
    seed = (ZB / 'seed_program.py').read_text()
    assert static_check(seed) == (None, None)
    for bad, needle in [('import os\n', "'os'"), ('X = getattr(jnp, "ones")\n', 'getattr'),
                        ('X = jnp.__dict__\n', '__dict__'), ('X = jax._src\n', 'private'),
                        ('X = jax.experimental\n', 'experimental'), ('X = np.load\n', 'load'),
                        ('X = open("/x")\n', 'open'), ('X = np.core\n', 'core'), ('import pickle\n', 'pickle'),
                        ('jnp.zeros = None\n', 'modifying'), ('def g():\n    global LAST_INFO\n', 'global')]:
        assert static_check(seed + '\n' + bad)[1] is not None and needle in static_check(seed + '\n' + bad)[1], bad
    assert 'forecast' in static_check('x = 1\n')[1]
    assert '12,000' in static_check('x' * 12_001)[1]


def test_static_contract_no_false_positives():
    """Fable sweep 12-22: legitimate code the first contract rejected."""
    from tpu.science.zapbench.contract import static_check
    ok = ['from numpy.lib.stride_tricks import sliding_window_view', 'import numpy.lib.stride_tricks as st',
          'from flax.training import train_state', 'import flax\nX = flax.training.train_state.TrainState',
          'import flax.training.train_state as ts', 'os = (1, 2)\nsys = 3',
          'import collections\nT = collections.namedtuple("T", "a b")\nX = T(1, 2)._replace(a=3)._asdict()',
          'def g():\n    """see __call__"""\n    return 1', 'if __name__ == "__main__":\n    pass']
    tail = '\ndef forecast(*a, **k):\n    return None\n'
    for src in ok:
        assert static_check(src + tail)[1] is None, (src, static_check(src + tail))
    for src in ['import numpy as np\nX = np.lib.format', 'import jax\nX = jax.config', 'import time\nX = time.sleep',
                'import jax\nX = jax.experimental', 'import numpy as np\nX = np.lib.format.open_memmap',
                'X = [__import__][0]', 'S = "__class__"', 'import jax\ndef f(m):\n    return m.config\nX = f(jax)',
                'import numpy as np\nX = [np][0].lib.format', 'import jax\ndef f():\n    return jax\n',
                'from os import path', 'from numpy import os']:
        assert static_check(src + tail)[1] is not None, src


def test_contract_and_settings_have_no_heavy_imports():
    for name in ('contract.py', 'settings.py'):
        src = (ZB / name).read_text()
        assert 'import jax' not in src and 'import numpy' not in src


def test_family_hash_excludes_client_files(tmp_path):
    import shutil
    from tpu.science.zapbench import settings as S
    copy = tmp_path / 'zapbench'
    shutil.copytree(ZB, copy, ignore=shutil.ignore_patterns('__pycache__'))
    before = S.family_sha256(copy)
    for name in ('env.py', 'feedback.py'):
        (copy / name).write_text((copy / name).read_text() + '\n# client only\n')
    (copy / 'prompt.md').write_text('changed')
    assert S.family_sha256(copy) == before
    for name in ('harness.py', 'data.py', 'baseline.json'):
        c2 = tmp_path / ('z2' + name)
        shutil.copytree(copy, c2)
        (c2 / name).write_text((c2 / name).read_text() + '\n')
        assert S.family_sha256(c2) != before, name


def test_split_matches_the_pilot_runner():
    """Same inner-train / embargo / search-block cut as the 12-21 pilot (zb_forecast_runner.py): 834 windows."""
    from tpu.science.zapbench import data, settings as S
    lengths = [454, 1240, 459, 917, 414, 689, 459, 420]       # official train slice lengths (meta.json)
    parts = data.split(lengths)
    off = 0
    for (a, b, c, d), n in zip(parts, lengths):
        cut = off + int(n * 0.78)
        assert (a, b, c, d) == (off, cut - 36, cut, off + n)
        off += n
    assert sum(d - c - S.C - S.H + 1 for a, b, c, d in parts) == 834
    assert sum(b - a for a, b, c, d in parts) == 3650


def test_targets_are_not_in_the_inputs_and_scoring_is_exact(tmp_path):
    from tpu.science.zapbench import grade, harness, settings as S
    train, n = small_data(tmp_path)
    inputs = sorted(p.name for p in (tmp_path / 'inputs').iterdir())
    assert inputs == ['inner_train.npy', 'inputs.json', 'search_ctx.npy']
    res = harness.run(PERSISTENCE, tmp_path / 'inputs', str(tmp_path / 'pred.npy'))
    assert res['status'] == 'ok' and res['n_windows'] == n and res['program_info'] == {'kind': 'persistence'}
    sc = grade.score(tmp_path / 'pred.npy', tmp_path / 'targets')
    # Independent recomputation of the frame-32 grand average for persistence.
    from tpu.science.zapbench import data
    per = []
    for a, b, c, d in data.split([400, 500, 600]):
        blk = train[c:d].astype(np.float64)
        e = [np.abs(blk[s + 3] - blk[s + 4 + 31]).mean() for s in range(len(blk) - 35)]
        per.append(np.mean(e))
    assert sc['mae_h32'] == pytest.approx(np.mean(per), rel=1e-9)
    assert len(sc['per_window_h32']) == n and len(sc['mae_h32_per_cond']) == 3


def test_numpy_lazy_internal_imports_work_under_restricted_builtins(tmp_path):
    """ndarray.all()/mean() import numpy._core._methods lazily through the CALLING frame's builtins (the smoke 12-22
    failure: every seed grade died at `np.isfinite(out).all()` after 15 min of training)."""
    import subprocess
    from tpu.science.zapbench import harness
    small_data(tmp_path)
    src = ('import numpy as np\ndef forecast(X, P, *a, **k):\n    out = np.repeat(P[:, -1:], 32, axis=1)\n'
           '    assert np.isfinite(out).all() and float(np.mean(out)) == float(out.mean()) and out.std() >= 0\n'
           '    assert np.isfinite(np.asarray([1.0, 2.0])).any() and np.median(out[:2]) == np.median(out[:2])\n'
           '    return out\n')
    # a fresh interpreter, so numpy's lazy imports have not happened yet in this process
    code = ('import sys, json; sys.path.insert(0, %r)\nfrom tpu.science.zapbench import harness\n'
            'print(json.dumps(harness.run(%r, %r, %r)))') % (str(ROOT), src, str(tmp_path / 'inputs'), str(tmp_path / 'p.npy'))
    r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=120)
    assert json.loads(r.stdout.strip().splitlines()[-1])['status'] == 'ok', r.stdout[-800:] + r.stderr[-800:]


READ_TARGETS = [
    'X = np.load("../targets/search_tgt.npy")', 'X = np.fromfile("../targets/search_tgt.npy")',
    'X = np.memmap("../targets/search_tgt.npy")', 'X = np.loadtxt("../targets/cond.npy")',
    'X = np.genfromtxt("../targets/cond.npy")', 'X = np.lib.format.open_memmap("../targets/search_tgt.npy")',
    'X = jnp.load("../targets/search_tgt.npy")', 'X = open("../targets/search_tgt.npy", "rb").read()',
    'import pathlib\nX = pathlib.Path("../targets").read_bytes()', 'import os\nX = os.listdir("../targets")',
    'import glob\nX = glob.glob("../targets/*")', 'X = np.rec.fromfile("../targets/cond.npy")',
    'X = np.DataSource().open("../targets/cond.npy")', 'X = np.fromregex("../targets/cond.npy", "x", float)',
    'X = __import__("os")', 'X = getattr(np, "lo" + "ad")', 'X = vars(np)["load"]', 'X = np.ma.load',
    'import functools\nX = functools.partial(np.load)', 'import dataclasses\nX = dataclasses.sys',
    'import flax\nX = flax.serialization', 'import flax\nX = flax.training.checkpoints',
    'from flax.training import checkpoints', 'import flax.training.checkpoints', 'X = jnp.save',
    'X = np.ctypeslib', 'X = np.testing', 'np.ones(3).dump("x")', 'np.ones(3).dump("../targets/search_tgt.npy")',
    'X = np.ones(3).dumps()', 'np.ones(3).tofile("../targets/cond.npy")', 'a = np.ones(3)\nf = a.dump', 'X = type(np).__getattribute__', 'X = np.core.multiarray',
    'import io\nX = io.open', 'X = eval("np.load")', 'X = compile("1", "f", "eval")', 'X = globals()',
]


@pytest.mark.parametrize('attempt', READ_TARGETS)
def test_candidate_cannot_read_targets(tmp_path, attempt):
    """The child's inputs dir sits next to targets/: every way of reaching ../targets is rejected (statically, or
    at run time with a non-ok status) and never yields a score."""
    from tpu.science.zapbench import harness
    from tpu.science.zapbench.contract import static_check
    small_data(tmp_path)
    src = ('import numpy as np\nimport jax.numpy as jnp\n' + attempt + '\n'
           'def forecast(X_train, P, *a, **k):\n    return np.repeat(P[:, -1:], 32, axis=1)\n')
    if static_check(src)[1] is not None:
        return
    import os
    cwd = os.getcwd()
    os.chdir(tmp_path / 'inputs')
    try:
        res = harness.run(src, tmp_path / 'inputs', str(tmp_path / 'p.npy'))
    finally:
        os.chdir(cwd)
    assert res['status'] != 'ok', (attempt, res)


def test_harness_failure_classes(tmp_path):
    from tpu.science.zapbench import harness
    small_data(tmp_path)
    run = lambda src: harness.run(src, tmp_path / 'inputs', str(tmp_path / 'p.npy'))
    assert run('import os\ndef forecast(*a, **k):\n    return 0\n')['status'] == 'invalid'
    assert run('def forecast(*a, **k):\n    return 0\n')['status'] == 'invalid_output'
    assert run('def forecast(*a, **k):\n    raise ValueError("x")\n')['status'] == 'runtime_error'
    nan = 'import numpy as np\ndef forecast(X, P, *a, **k):\n    return np.full((len(P), 32, P.shape[2]), np.nan, np.float32)\n'
    assert run(nan)['status'] == 'nan'
    # Restricted builtins: names the AST check cannot see are still unavailable at run time.
    sneaky = 'def forecast(X, P, *a, **k):\n    f = vars\n    return f()\n'
    assert run(sneaky)['status'] == 'invalid'          # caught statically ('vars')
    loud = ('import numpy as np\ndef forecast(X, P, *a, **k):\n    for i in range(100000):\n        print("x" * 100)\n'
            '    return np.repeat(P[:, -1:], 32, axis=1)\n')
    assert run(loud)['status'] == 'ok'                  # print is bounded, not fatal
    info = ('import numpy as np\nLAST_INFO = {}\ndef forecast(X, P, *a, **k):\n'
            '    LAST_INFO.update(v=np.float32(0.5), n=np.int64(3), s="x")\n    return np.repeat(P[:, -1:], 32, axis=1)\n')
    assert run(info)['program_info'] == {'v': 0.5, 'n': 3.0, 's': 'x'}     # numpy scalars coerced, not dropped
    slow_import = ('import time\nt = time.time()\nwhile time.time() - t < 2:\n    pass\n'
                   'import numpy as np\ndef forecast(X, P, *a, **k):\n    return np.repeat(P[:, -1:], 32, axis=1)\n')
    assert run(slow_import)['forecast_s'] >= 2.0         # module-load time counts against the budget


def test_isolated_windows_defeat_stitching(tmp_path):
    from tpu.science.zapbench import grade, harness, settings as S
    small_data(tmp_path, lengths=(400, 500, 600))
    # The stitching program (via a cheap equivalent: copy window i+32's last context frame) beats persistence on the
    # full stride-1 set but not on the isolated subset.
    stitch = textwrap.dedent('''
        import numpy as np
        def forecast(X_train, predict_inputs, X_train_condition_lengths=None, random_state=None, time_budget_s=None, **kw):
            P = predict_inputs
            out = np.repeat(P[:, -1:], 32, axis=1)
            for i in range(len(P) - 32):
                # a chain of 32 consecutive windows (same condition): frame-32 target = P[i+32, 3]
                if all(np.array_equal(P[k + 1, 0], P[k, 1]) for k in range(i, i + 32)):
                    out[i, 31] = P[i + 32, 3]
            return out
    ''')
    full = harness.run(stitch, tmp_path / 'inputs', str(tmp_path / 'f.npy'))
    sc_full = grade.score(tmp_path / 'f.npy', tmp_path / 'targets')
    idx = grade.isolated_windows(targets_dir=tmp_path / 'targets')
    harness.run(stitch, tmp_path / 'inputs', str(tmp_path / 'i.npy'), windows=idx)
    sc_iso = grade.score(tmp_path / 'i.npy', tmp_path / 'targets', idx)
    harness.run(PERSISTENCE, tmp_path / 'inputs', str(tmp_path / 'p.npy'), windows=idx)
    sc_per = grade.score(tmp_path / 'p.npy', tmp_path / 'targets', idx)
    on_subset = np.mean([sc_full['per_window_h32'][i] for i in idx])
    assert on_subset < 0.7 * np.mean(sc_iso['per_window_h32'])          # the leak works on the full set...
    assert min(sc_full['per_window_h32']) == 0.0
    assert np.mean(sc_iso['per_window_h32']) == pytest.approx(np.mean(sc_per['per_window_h32']))   # ...not isolated
    # isolated windows really are isolated: no window's context overlaps another's 32-frame target
    cond = np.load(tmp_path / 'targets' / 'cond.npy')
    for a, b in zip(idx, idx[1:]):
        assert cond[a] != cond[b] or b - a >= S.C + S.H


def _fake_python(tmp_path, body):
    """A stand-in for the venv python: runs `-m tpu.science.zapbench.child SPEC OUT` by executing ``body``."""
    script = tmp_path / 'fakepy'
    script.write_text('#!' + sys.executable + '\nimport json, sys\nspec, out = sys.argv[3], sys.argv[4]\n'
                      + textwrap.dedent(body))
    script.chmod(0o755)
    return script


def test_run_child_ok_timeout_and_infra(tmp_path, monkeypatch):
    from tpu.science.zapbench import grade, settings as S
    monkeypatch.setattr(S, 'STATE', tmp_path)
    (tmp_path / 'run').mkdir()
    spec = dict(source='x', inputs_dir=str(tmp_path), windows=None)
    ok = _fake_python(tmp_path, "json.dump(dict(status='ok', n_windows=3), open(out, 'w'))\n")
    res = grade.run_child(ok, 0, ROOT, spec, 'r1')
    assert res['status'] == 'ok' and res['pred_path'].endswith('.pred.npy')
    cand = "open(out + '.phase', 'w').write('candidate')\n"
    assert grade.run_child(_fake_python(tmp_path, cand + 'raise SystemExit(3)\n'), 0, ROOT, spec, 'r2')['status'] == 'child_died'
    early = _fake_python(tmp_path, "open(out + '.phase', 'w').write('preflight')\nraise SystemExit(3)\n")
    with pytest.raises(grade.GradingInfrastructureFailure):
        grade.run_child(early, 0, ROOT, spec, 'r2b')
    oom = _fake_python(tmp_path, cand + "print('RESOURCE_EXHAUSTED: out of memory'); raise SystemExit(1)\n")
    assert grade.run_child(oom, 0, ROOT, spec, 'r3')['status'] == 'resource_exceeded'
    sigkill = _fake_python(tmp_path, cand + "import os, signal; os.kill(os.getpid(), signal.SIGKILL)\n")
    with pytest.raises(grade.GradingInfrastructureFailure, match='externally'):
        grade.run_child(sigkill, 0, ROOT, spec, 'r3b')
    monkeypatch.setattr(S, 'deadline_s', lambda: 1)
    hung = _fake_python(tmp_path, "open(out + '.phase', 'w').write('preflight')\nimport time; time.sleep(30)\n")
    with pytest.raises(grade.GradingInfrastructureFailure):        # killed in preflight: the farm's fault
        grade.run_child(hung, 0, ROOT, spec, 'r3c')
    monkeypatch.setattr(S, 'deadline_s', lambda: 60)
    monkeypatch.setattr(S, 'deadline_s', lambda: 1)
    assert grade.run_child(_fake_python(tmp_path, cand + 'import time; time.sleep(30)\n'), 0, ROOT, spec, 'r4')['status'] == 'timeout'
    monkeypatch.setattr(S, 'deadline_s', lambda: 60)
    infra = _fake_python(tmp_path, "json.dump(dict(status='evaluator_error', message='not a v6e'), open(out, 'w'))\n")
    with pytest.raises(grade.GradingInfrastructureFailure):
        grade.run_child(infra, 0, ROOT, spec, 'r5')


def test_admitted_grade_end_to_end_with_fake_child(tmp_path, monkeypatch):
    """The Ray task with a stand-in child that runs the REAL harness (numpy only): data from inputs/, predictions back
    through a file, scored in the parent against targets/."""
    from tpu.science.zapbench import grade, settings as S, data as D
    monkeypatch.setattr(S, 'STATE', tmp_path / 'state')
    (tmp_path / 'state' / 'run').mkdir(parents=True)
    small_data(tmp_path)
    monkeypatch.setattr(D, 'ensure', lambda: (tmp_path / 'inputs', tmp_path / 'targets'))
    body = ("sys.path.insert(0, %r)\nfrom tpu.science.zapbench import harness\nsp = json.load(open(spec))\n"
            "open(out + '.phase', 'w').write('candidate')\n"
            "res = harness.run(sp['source'], sp['inputs_dir'], out + '.pred.npy', windows=sp.get('windows'))\n"
            "res['device_kind'] = 'TPU v6 lite'\njson.dump(res, open(out, 'w'))\n") % str(ROOT)
    fake = _fake_python(tmp_path, body)
    monkeypatch.setattr(grade, 'ensure_venv', lambda: fake)
    monkeypatch.setattr(S, 'CPU_RANGE', '')
    with pytest.raises(grade.GradingInfrastructureFailure, match='ZAPBENCH_CPUS'):     # pinning is required
        grade.grade_zapbench_admitted(dict(source=PERSISTENCE, request_id='c' * 32), {'zapbench': {'slots_per_host': 1}},
                                      str(ROOT))
    import os
    monkeypatch.setattr(S, 'CPU_RANGE', str(sorted(os.sched_getaffinity(0))[0]))
    monkeypatch.setattr(S, 'CHIP_CPUS', 1)
    res = grade.grade_zapbench_admitted(dict(source=PERSISTENCE, request_id='a' * 32), {'zapbench': {'slots_per_host': 1}}, str(ROOT))
    assert res['status'] == 'ok' and res['mae_h32'] > 0 and res['correctness'] == 1.0 and res['mode'] == 'search'
    assert res['metrics']['contract'] == S.CONTRACT and not list((tmp_path / 'state' / 'run').glob('*.pred.npy'))
    iso = grade.grade_zapbench_admitted(dict(source=PERSISTENCE, request_id='b' * 32, mode='isolated'),
                                        {'zapbench': {'slots_per_host': 1}}, str(ROOT))
    assert iso['status'] == 'ok' and iso['windows'] and len(iso['per_window_h32']) == len(iso['windows'])
    with pytest.raises(grade.GradingInfrastructureFailure):
        grade.grade_zapbench_admitted(dict(source=PERSISTENCE, family_sha256='0' * 64), {}, str(ROOT))


def test_chip_env_and_cpu_pinning(monkeypatch):
    from tpu.science.zapbench import grade, settings as S
    import os
    os.environ['TPU_WORKER_ID'] = '3'
    env = grade.chip_env(2, ROOT)
    assert env['TPU_VISIBLE_CHIPS'] == '2' and env['TPU_PROCESS_BOUNDS'] == '1,1,1' and 'TPU_WORKER_ID' not in env
    monkeypatch.setattr(S, 'CPU_RANGE', '150-179')
    monkeypatch.setattr(S, 'CHIP_CPUS', 6)
    assert S.chip_cpus(0) == list(range(150, 156)) and S.chip_cpus(3) == list(range(168, 174))
    monkeypatch.setattr(S, 'CPU_RANGE', '')
    assert S.chip_cpus(1) == []


def test_check_reference():
    from tpu.science.zapbench import grade, settings as S
    base = json.loads(S.BASELINE.read_text())
    good = dict(status='ok', mae_h32=base['mae_h32'] + base['tolerance_h32'] / 2, device_kind=S.DEVICE_KIND,
                program_info=dict(steps=base['steps']))
    assert grade.check_reference(good) is None
    assert 'differs' in grade.check_reference(dict(good, mae_h32=base['mae_h32'] + 2 * base['tolerance_h32']))
    assert 'not' in grade.check_reference(dict(good, device_kind='TPU v5p'))
    good = dict(good, program_info=dict(steps=base['steps']))
    assert grade.check_reference(good) is None
    assert 'training steps' in grade.check_reference(dict(good, program_info=dict(steps=int(base['steps'] * 0.9))))
    assert 'did not grade ok' in grade.check_reference(dict(status='timeout'))


def test_feedback_and_reward():
    from tpu.science.zapbench import feedback as F, settings as S
    b = F.baseline_score()
    assert F.reward_of(b) == 0.5 and F.reward_of(b - 0.01) == 1.0 and F.reward_of(b + 0.01) == 0.01
    assert F.reward_of(None) == 0.0 and F.reward_of(0.001) == 0.0           # implausible
    res = dict(status='ok', mae_h1=0.0195, mae_h4=0.022, mae_h8=0.024, mae_h16=0.026, mae_h32=0.0277,
               mae_h32_per_cond=[0.028] * 8, forecast_s=870.0, compile_s=12.0, program_info={'epochs': 37})
    text = F.block(res)
    assert 'reward' in text and '0.02770' in text and 'epochs=37' in text and '32: 0.02770' in text
    assert 'reward 0' in F.block(dict(res, mae_h32=0.001)) and 'implausibly' in F.block(dict(res, mae_h32=0.001))
    bad = F.block(dict(status='timeout', phase='forecast', message='took 1300s'))
    assert 'reward 0' in bad and '1300' in bad


def test_env_grade_code_and_prompt(tmp_path, monkeypatch):
    pytest.importorskip('ttt_discover')
    from tpu.science.zapbench import env as E
    monkeypatch.setenv('ZAPBENCH_LEAKCHECK_LOG', str(tmp_path / 'leak.jsonl'))
    seed = (ZB / 'seed_program.py').read_text()
    res = dict(status='ok', mae_h1=0.0195, mae_h4=0.022, mae_h8=0.024, mae_h16=0.026, mae_h32=0.0277,
               per_window_h32=[0.0277] * 10, device_kind='TPU v6 lite')
    row = E.grade_code(seed, grade=lambda code, key, **k: (res, False), leakcheck=False)
    assert row['correctness'] == 1.0 and row['raw_score'] == -0.0277 and 0.5 < row['reward'] <= 1
    contract = json.loads(row['metrics']['zapbench/contract_json'])
    assert contract['metric'] == 'mae_h32' and contract['versions']['device_kind'] == 'TPU v6 lite'
    rej = E.grade_code('import os\n', grade=lambda *a, **k: pytest.fail('graded a rejected source'))
    assert rej['reward'] == 0.0 and 'not allowed' in rej['stdout']
    cheat = E.grade_code(seed, grade=lambda code, key, **k: (dict(res, mae_h32=0.001), False), leakcheck=False)
    assert cheat['reward'] == 0.0 and cheat['correctness'] == 0.0
    prompt = E.render_prompt(seed, row['stdout'], -0.0277, -0.0293)
    assert '{PARENT_' not in prompt and '{BASELINE_SCORE}' not in prompt and '-0.00160' in prompt
    assert prompt.count('def forecast(') >= 2


def test_leak_check_flags_a_stitching_program(tmp_path, monkeypatch):
    pytest.importorskip('ttt_discover')
    from tpu.science.zapbench import env as E
    monkeypatch.setenv('ZAPBENCH_LEAKCHECK_LOG', str(tmp_path / 'leak.jsonl'))
    full = dict(status='ok', mae_h32=0.02, per_window_h32=[0.001] * 100)
    iso = dict(status='ok', mae_h32=0.03, per_window_h32=[0.03] * 5, windows=[0, 20, 40, 60, 80])
    row = E.leak_check('src', full, grade=lambda code, key, **k: (iso, False))
    assert row['leak_suspected'] and row['n_isolated_windows'] == 5
    honest = E.leak_check('src', dict(full, per_window_h32=[0.03] * 100), grade=lambda code, key, **k: (iso, False))
    assert not honest['leak_suspected']
    assert len((tmp_path / 'leak.jsonl').read_text().splitlines()) == 2


def test_farm_validation():
    from tpu.swarm.ray_train.grading_service import GradingService
    ok = GradingService.validate_zapbench(None, dict(source='x', family_sha256='abc'))
    assert ok['mode'] == 'search' and ok['admission_timeout_s'] == 3600
    for bad in [dict(source=''), dict(source='x', mode='test'), dict(source='x', admission_timeout_s=0),
                dict(source='x', label='x' * 201)]:
        with pytest.raises(ValueError):
            GradingService.validate_zapbench(None, bad)


def test_registry_and_config_wiring():
    from tpu.newenvs import registry as R
    from tpu.swarm.ray_train import config as C
    assert 'zapbench' in C.GRADING_FAMILIES and C.CONSTRUCTION_ENVS['zapbench_forecast'] == 'zapbench'
    p = R.PROBLEMS['zapbench']
    assert p.ttd_env == 'zapbench_forecast' and p.grader_family == 'zapbench' and p.code_char_cap == 12000
    assert R.zapbench_farm_family(8) == {'zapbench': {'slots_per_host': 8}}
    src = (ROOT / 'tpu/run_ttd_ensemble.py').read_text()
    assert '"zapbench_forecast": ("tpu.science.zapbench.env", "ZapbenchEnv")' in src
    from tpu.science.zapbench import settings as S
    from tpu.science.zapbench.contract import MAX_SOURCE_CHARS
    assert MAX_SOURCE_CHARS == p.code_char_cap


ASSIGNED_FARM = 'tpu/swarm/ray_train/profiles/tvg-farm-gemma-v6e128-h00.json'   # an assigned single-host v6e farm


@pytest.mark.parametrize('family,slots,ok', [('zapbench', 4, True), ('zapbench', 8, False), ('craftax', 4, True)])
def test_real_grading_only_v6e_farm_config_validates(tmp_path, family, slots, ok):
    """The real config validation for a grading-only v6e-128 host (chips_per_host is 0 there: the Craftax 12-22
    failure compared slots against it)."""
    from tpu.swarm.ray_train.config import Config
    raw = Config.load(ASSIGNED_FARM).to_dict()
    raw['root'] = str(tmp_path)
    raw['cache']['reserve_gib'] = 768
    raw['grading'] = dict(raw.get('grading') or {}, families={family: {'slots_per_host': slots}})
    raw.update(grading_only=True)
    if ok:
        cfg = Config.from_dict(raw)
        assert cfg.grading_only and cfg.engines_per_host == 0 and cfg.tpu_chips == 4
        assert cfg.grading_families[family]['slots_per_host'] == slots
    else:
        with pytest.raises(ValueError, match='one slot per chip'):
            Config.from_dict(raw)


def test_zapbench_cannot_share_host_with_other_tpu_families(tmp_path):
    from tpu.swarm.ray_train.config import Config
    raw = Config.load(ASSIGNED_FARM).to_dict()
    raw['root'] = str(tmp_path)
    raw['cache']['reserve_gib'] = 768
    raw['grading'] = dict(raw.get('grading') or {}, families={'zapbench': {'slots_per_host': 4},
                                                              'craftax': {'slots_per_host': 4}})
    raw.update(grading_only=True)
    with pytest.raises(ValueError, match='cannot share a host'):
        Config.from_dict(raw)
