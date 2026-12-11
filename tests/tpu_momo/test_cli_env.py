"""tpu.momo CLI, real-run setup: the process environment built from the ingresses' client environments (shared keys
must agree, routing from one ingress, per-model keys left to MOMO, sampling endpoints dropped), its warnings
(open grading, Erdős grader hash files), and the liveness check of every ingress ready file."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tpu.momo import cli
from tests.tpu_momo import test_cli

_copy = test_cli._copy
block = test_cli.block          # the block-spec fixture


def _client_env(model, family, port, **extra):
    """The shape of a real ingress-client-env.json (local_notrain.child_environment of a tvg freeze profile)."""
    run = f'momo-ing-circuit-{model}-s1'
    env = {'TTD_ENSEMBLE_MODELS': f'org/{model}:{model}_renderer:{family}', 'TTD_ENV': 'science_placement',
           'TTD_EVAL_BACKEND': 'local', 'NUM_CPUS_PER_TASK': '4',
           'TTD_ANSWER_ONLY_CODE': '1', 'TTD_ANSWER_MODEL_FAMILY': family, 'TTD_M0_PHASE1_MAX_TOKENS': '16000',
           'TTD_M0_CONTEXT_WINDOW': '22528', 'TTD_QWEN_TWO_PHASE': '1', 'SCIENCE_PLACEMENT_BACKEND': 'cpu',
           'SKYRL_OPEN_GRADING': '1', 'SKYRL_GRADING_REGISTRY': '/R/farms.json', 'SKYRL_GRADING_LOCAL_SLOTS': '0',
           'SKYRL_BORROWING_HEARTBEAT_SECONDS': '30', 'HF_HOME': '/R/hf',
           'RAY_ADDRESS': f'127.0.0.1:{port + 1}', 'RAY_NAMESPACE': run, 'RAY_AUTH_TOKEN': f'secret-{model}',
           'RAY_AUTH_MODE': 'token', 'SKYRL_GRADING_URL': f'http://127.0.0.1:{port}',
           'SKYRL_GRADING_JOURNAL': f'/R/runs/{run}/grading-journal.jsonl', 'SKYRL_RUN_ID': run,
           'SKYRL_BORROWING_URL': f'http://127.0.0.1:{port}', 'TTD_FROZEN_BASE_URL': f'http://127.0.0.1:{port}',
           'TTD_FROZEN_ADAPTER_TAR': f'/R/{model}.tar', 'PYTHONPATH': '/pkg', 'EXPERIMENT_NAME': run}
    env.update(extra)
    return env


def _envs(**over):
    return {'gemma': _client_env('gemma', 'gemma', 27800, **over.get('gemma', {})),
            'qwen': _client_env('qwen', 'qwen', 31800, **over.get('qwen', {}))}


def test_shares_agreeing_keys_and_routes_through_one_ingress(block):
    spec, _ = block
    env, info, warnings = cli.process_environment(spec, _envs())
    assert env['TTD_QWEN_TWO_PHASE'] == '1' and env['SKYRL_OPEN_GRADING'] == '1' and env['HF_HOME'] == '/R/hf'
    # routing from the first farm model (gemma) only: Ray, grading url + journal, run id
    assert env['RAY_ADDRESS'] == '127.0.0.1:27801' and env['RAY_AUTH_TOKEN'] == 'secret-gemma'
    assert env['SKYRL_GRADING_URL'] == 'http://127.0.0.1:27800' and 'gemma' in env['SKYRL_GRADING_JOURNAL']
    # per-model keys are not applied (ModelSpec / per-step family); sampling endpoints are dropped
    for k in ('TTD_ENSEMBLE_MODELS', 'TTD_M0_PHASE1_MAX_TOKENS', 'SKYRL_BORROWING_URL', 'TTD_FROZEN_BASE_URL',
              'TTD_FROZEN_ADAPTER_TAR', 'PYTHONPATH'):
        assert k not in env, k
    assert warnings == [] and info['grading_model'] == 'gemma' and 'RAY_AUTH_TOKEN' in info['applied_keys']
    assert 'secret-gemma' not in json.dumps(info)
    env, info, _ = cli.process_environment(dict(spec, grading_model='qwen'), _envs())
    assert env['SKYRL_GRADING_URL'] == 'http://127.0.0.1:31800' and info['grading_model'] == 'qwen'


def test_refuses_a_process_wide_disagreement(block):
    spec, _ = block
    with pytest.raises(cli.SpecError, match='disagree on TTD_NATIVE_THINKING_BUDGET'):
        cli.process_environment(spec, _envs(gemma={'TTD_NATIVE_THINKING_BUDGET': '1'},
                                            qwen={'TTD_NATIVE_THINKING_BUDGET': '0'}))
    with pytest.raises(cli.SpecError, match='disagree on TTD_FIXED_THINK_TOKENS'):    # set for one model only
        cli.process_environment(spec, _envs(qwen={'TTD_FIXED_THINK_TOKENS': '12000'}))


def test_warnings(block):
    spec, _ = block
    _, _, warnings = cli.process_environment(spec, _envs(gemma={'SKYRL_OPEN_GRADING': '0'},
                                                         qwen={'SKYRL_OPEN_GRADING': '0'}))
    assert len(warnings) == 1 and 'SKYRL_OPEN_GRADING' in warnings[0]
    erdos = dict(spec, problem='erdos')
    _, _, warnings = cli.process_environment(erdos, _envs())
    assert len(warnings) == 1 and 'SKYRL_GRADER_HASH_FILES' in warnings[0]
    files = {'SKYRL_GRADER_HASH_FILES': 'math_grade.py,grading_transport.py'}
    assert cli.process_environment(erdos, _envs(gemma=files, qwen=files))[2] == []


def test_validate_only_prints_the_warnings(block, capsys):
    spec, write = block
    s = dict(_copy(spec), problem='erdos')
    for m, env in _envs().items():
        Path(s['models'][m]['client_env']).write_text(json.dumps(env))
    assert cli.main([write(s), '--validate-only']) == 0
    assert 'warning: problem erdos but SKYRL_GRADER_HASH_FILES' in capsys.readouterr().out


def test_apply_reports_replaced_ambient():
    environ = {'HF_HOME': '/old', 'KEEP': 'x', 'RAY_ADDRESS': '127.0.0.1:1'}
    replaced = cli.apply_process_environment({'HF_HOME': '/R/hf', 'RAY_ADDRESS': '127.0.0.1:1', 'NEW': 'y'}, environ)
    assert replaced == ['HF_HOME']
    assert environ == {'HF_HOME': '/R/hf', 'KEEP': 'x', 'RAY_ADDRESS': '127.0.0.1:1', 'NEW': 'y'}


def test_grading_model_must_be_a_farm_model(block):
    spec, write = block
    with pytest.raises(cli.SpecError, match='grading_model'):
        cli.load_spec(write(dict(_copy(spec), grading_model='inkling')))


def test_ingress_liveness_checks_pid_url_and_instance():
    dead = subprocess.Popen([sys.executable, '-c', 'pass'])
    dead.wait()
    up = lambda url: {'instance': 'inst-1'}
    cli.check_ingress_alive('a', {'url': 'http://x', 'pid': os.getpid(), 'instance': 'inst-1'}, up)
    with pytest.raises(cli.SpecError, match='pid .* is gone'):
        cli.check_ingress_alive('a', {'url': 'http://x', 'pid': dead.pid, 'instance': 'inst-1'}, up)
    with pytest.raises(cli.SpecError, match='restarted'):
        cli.check_ingress_alive('a', {'url': 'http://x', 'instance': 'inst-0'}, up)

    def down(url):
        raise OSError('connection refused')
    with pytest.raises(cli.SpecError, match='not answering'):
        cli.check_ingress_alive('a', {'url': 'http://x'}, down)


@pytest.fixture
def clean_environ():
    saved = dict(os.environ)
    yield os.environ
    os.environ.clear()
    os.environ.update(saved)


def test_real_build_applies_the_environment_and_checks_ingresses(block, monkeypatch, clean_environ):
    spec, write = block
    s = _copy(spec)
    for m, env in _envs().items():
        Path(s['models'][m]['client_env']).write_text(json.dumps(env))
    instances = {}
    for a in s['adapters']:
        info = json.loads(Path(a['ingress_ready']).read_text())
        info.update(pid=os.getpid(), instance='inst-' + a['name'])
        Path(a['ingress_ready']).write_text(json.dumps(info))
        instances[info['url']] = info['instance']
    monkeypatch.setattr(cli, '_status', lambda url, timeout=10.0: {'instance': instances[url]})
    from tpu.momo.backends import FarmExpander
    prepared = []   # build() builds each model's env class up front (science: ray.init before the signal handlers)
    monkeypatch.setattr(FarmExpander, 'prepare', lambda self: prepared.append(self.spec.model_name))
    clean_environ['HF_HOME'] = '/ambient'
    clean_environ['MOMO_GRADING_PREFLIGHT'] = '0'   # (fake /R registry; the preflight has its own tests)
    clean_environ.pop('TTD_ANSWER_ONLY_CODE', None)
    clean_environ.pop('SKYRL_BORROWING_URL', None)
    runner, cfg = cli.build(cli.load_spec(write(s)))
    assert os.environ['RAY_ADDRESS'] == '127.0.0.1:27801' and os.environ['TTD_ANSWER_ONLY_CODE'] == '1'
    assert os.environ['HF_HOME'] == '/R/hf' and 'SKYRL_BORROWING_URL' not in os.environ
    pe = json.loads((Path(s['out_dir']) / 'process-env.json').read_text())
    assert pe['grading_model'] == 'gemma' and pe['replaced_ambient'] == ['HF_HOME']
    assert 'secret' not in json.dumps(pe)
    exp = runner.exp['gemma']
    assert len(prepared) == 2 and exp.spec.eval_backend == 'local'
    assert set(exp.ingress_for) == {'gemma-s1-a12', 'gemma-s2-a12'}
    assert exp.phase_namespace == str(Path(s['out_dir']).resolve())
    # a ready file left by a SIGKILLed runner (its port now answered by a restarted ingress) is refused
    first = json.loads(Path(s['adapters'][0]['ingress_ready']).read_text())['url']
    instances[first] = 'inst-new'
    with pytest.raises(cli.SpecError, match='restarted'):
        cli.build(cli.load_spec(write(s)))
