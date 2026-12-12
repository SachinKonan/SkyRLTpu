"""--driver ingress (for tpu.momo): ingress + leases only, no bootstrap or client child, ready file + client env,
adapter committed exactly as the frozen client does, leases released and ready file removed on stop."""
import asyncio
import hashlib
import json
import sys
import threading
import time
from types import SimpleNamespace

import httpx
import pytest

from tpu.swarm.ray_train import local_notrain


def test_parser_accepts_ingress_driver(monkeypatch, tmp_path):
    seen = {}

    class FakeRun:
        def __init__(self, args):
            seen['args'] = args

        def main(self):
            return 0

    monkeypatch.setattr(local_notrain, 'Run', FakeRun)
    monkeypatch.setattr(sys, 'argv', ['local_notrain', '--config', 'c.json', '--registry', 'r.json', '--package', 'p',
                                      '--source', 's', '--python', 'py', '--hf-home', 'h', '--snapshot', 'snap',
                                      '--driver', 'ingress', '--adapter-tar', 'a.tar', '--farm-target', '2'])
    with pytest.raises(SystemExit) as exc:
        local_notrain.main()
    assert exc.value.code == 0
    assert seen['args'].driver == 'ingress' and str(seen['args'].adapter_tar) == 'a.tar'
    assert seen['args'].farm_target == 2


class Resp:
    def __init__(self, code, body=None, text=''):
        self.status_code, self._body, self.text = code, body or {}, text

    def json(self):
        return self._body


def make_run(tmp_path, adapter_tar=None):
    run = local_notrain.Run.__new__(local_notrain.Run)
    run.args = SimpleNamespace(driver='ingress', adapter_tar=adapter_tar)
    run.run = tmp_path
    run.root = tmp_path
    run.log = tmp_path / 'local.jsonl'
    run.url = 'http://127.0.0.1:1'
    run.instance = 'inst-1'
    run.gcs = '127.0.0.1:2'
    run.stopping = threading.Event()
    run.child = None
    run.config = SimpleNamespace(run_id='momo-gemma-s1', model='google/gemma-4-31B-it',
                                 ports=SimpleNamespace(inference=12345),
                                 inference=SimpleNamespace(external_pool_release_timeout=5,
                                                           external_pool_prepare_timeout=5))
    return run


def test_upload_adapter_retries_5xx_then_checks_receipt(tmp_path, monkeypatch):
    tar = tmp_path / 'a.tar'
    tar.write_bytes(b'adapter-bytes' * 1000)
    digest = hashlib.sha256(tar.read_bytes()).hexdigest()
    calls = []

    def post(url, params=None, headers=None, content=None, timeout=None):
        calls.append((url, params, headers))
        if len(calls) == 1:
            return Resp(503, text='busy')
        return Resp(200, {'sha256': digest, 'lora_name': params['lora_name']})

    monkeypatch.setattr(httpx, 'post', post)
    run = make_run(tmp_path, tar)
    run.stopping.wait = lambda t=None: False          # no real sleep between retries
    name, sha = run.upload_adapter()
    assert name == f'frozen-{digest[:16]}' and sha == digest and len(calls) == 2
    assert calls[1][0].endswith('/skyrl/v1/upload_lora_adapter')
    assert calls[1][2]['X-Adapter-SHA256'] == digest and calls[1][2]['Content-Type'] == 'application/x-tar'


def test_upload_adapter_4xx_fails(tmp_path, monkeypatch):
    tar = tmp_path / 'a.tar'
    tar.write_bytes(b'x')
    monkeypatch.setattr(httpx, 'post', lambda *a, **k: Resp(409, text='adapter capacity reached'))
    with pytest.raises(RuntimeError, match='rejected 409'):
        make_run(tmp_path, tar).upload_adapter()


def test_ingress_driver_publishes_ready_then_cleans_up(tmp_path, monkeypatch):
    tar = tmp_path / 'a.tar'
    tar.write_bytes(b'weights')
    digest = hashlib.sha256(b'weights').hexdigest()
    run = make_run(tmp_path, tar)
    closed, started_children = [], []
    monkeypatch.setattr(httpx, 'post', lambda url, params=None, **k: Resp(200, {'sha256': digest,
                                                                                 'lora_name': params['lora_name']}))
    monkeypatch.setattr(local_notrain, 'child_environment', lambda *a, **k: {'TTD_FROZEN_BASE_URL': run.url, 'X': '1'})
    for name in ('reap_strays', 'start_ingress', 'push_farms', 'heartbeat'):
        monkeypatch.setattr(run, name, lambda: None)

    def admit():
        raise AssertionError('ingress mode must not wait for a farm')
    monkeypatch.setattr(run, 'admit', admit)
    monkeypatch.setattr(run, 'reservation', lambda action, timeout=10: closed.append(action) or {})
    monkeypatch.setattr(run, 'execute', lambda *a, **k: started_children.append(a))
    monkeypatch.setattr(run, 'bootstrap', lambda: started_children.append('bootstrap'))
    monkeypatch.setattr(local_notrain.signal, 'signal', lambda *a: None)    # main() runs off the main thread here
    result = {}
    t = threading.Thread(target=lambda: result.setdefault('code', run.main()), daemon=True)
    t.start()
    ready = tmp_path / 'ingress-ready.json'
    for _ in range(200):
        if ready.exists():
            break
        time.sleep(0.02)
    info = json.loads(ready.read_text())
    assert info['url'] == run.url and info['instance'] == 'inst-1' and info['lora_name'] == f'frozen-{digest[:16]}'
    assert info['sha256'] == digest and info['model'] == 'google/gemma-4-31B-it'
    env_file = tmp_path / 'ingress-client-env.json'
    assert json.loads(env_file.read_text())['X'] == '1' and (env_file.stat().st_mode & 0o777) == 0o600
    run.stop()
    t.join(40)
    assert result.get('code') == 0
    assert not ready.exists(), 'ready file must be removed on exit'
    # the reservation is opened once without waiting for a farm, and closed on exit
    assert closed == ['acquire', 'close'] and started_children == [], 'no bootstrap or client child in ingress mode'


# ---------------------------------------------------------------- no admission lease (MOMO finding 4)

def test_ingress_config_turns_the_admission_lease_off_only_in_ingress_mode(tmp_path):
    from tests.tpu_swarm.test_inference_borrowing import config as borrowing_config
    from tpu.swarm.ray_train.config import Config
    cfg = borrowing_config(tmp_path)
    assert 'external_pool_admission_lease' not in cfg.to_dict()['inference']     # profile hashes unchanged
    for driver, want in (('ingress', False), ('ttd', True), ('simpletes', True)):
        run = make_run(tmp_path)
        run.config = cfg
        run.args = SimpleNamespace(driver=driver, farm_group_cap=None, farm_target=None)
        raw = run.ingress_config()
        assert Config.from_dict(raw).inference.external_pool_admission_lease is want
        assert ('external_pool_admission_lease' in raw['inference']) is (not want)


def test_without_admission_lease_farms_are_held_only_inside_phases(tmp_path):
    from tests.tpu_swarm.test_remote_only import held, multi_case, until

    async def operation(borrower, farm, archive, events):
        work = {'outstanding': 0, 'completed': 0}
        borrower.demand = lambda: work['outstanding']
        borrower.completed = lambda: work['completed']
        snapshot = await borrower.reserve()          # local_notrain --driver ingress: open_reservation()
        assert not snapshot['reserved'] and held(borrower) == [] and borrower.wanted() == 0
        borrower.wake.set()
        await asyncio.sleep(0.3)                     # reconcile ticks: still nothing leased
        assert held(borrower) == [] and not farm.owners
        await borrower.begin('momo-abc-1', 'Qwen/Qwen3.5-27B', archive, expected_n=2)
        await until(lambda: len(held(borrower)) == 1)      # one farm ready before the first group
        work['outstanding'] = 8
        borrower.wake.set()
        await until(lambda: len(held(borrower)) == 2)
        work['outstanding'], work['completed'] = 0, 8
        borrower.wake.set()
        await until(lambda: held(borrower) == [])
        await borrower.end('momo-abc-1')
        assert held(borrower) == [] and borrower.wanted() == 0 and not farm.owners
    multi_case(tmp_path, operation, external_pool_max_concurrent_requests=4, external_pool_admission_lease=False)


def test_default_still_takes_one_admission_lease(tmp_path):
    from tests.tpu_swarm.test_remote_only import held, multi_case

    async def operation(borrower, farm, archive, events):
        snapshot = await borrower.reserve()
        assert snapshot['reserved'] and len(held(borrower)) == 1
    multi_case(tmp_path, operation)


def test_sampling_phase_uses_a_given_phase_id(monkeypatch):
    from tpu.swarm.ray_train import borrowing_phase
    seen = []

    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url, json=None, timeout=None):
            seen.append((url.rsplit('/', 1)[1], json['phase_id']))
            return httpx.Response(200, json={}, request=httpx.Request('POST', url))
    monkeypatch.setattr(borrowing_phase.httpx, 'AsyncClient', Client)

    async def run():
        async with borrowing_phase.sampling_phase('http://ingress', expected_n=32, phase_id='momo-abc-3'):
            pass
    asyncio.run(run())
    assert seen == [('begin', 'momo-abc-3'), ('end', 'momo-abc-3')]


# ---------------------------------------------------------------- model-level ingress (--adapter-tars)
ARGV = ['local_notrain', '--config', 'c.json', '--registry', 'r.json', '--package', 'p', '--source', 's',
        '--python', 'py', '--hf-home', 'h', '--snapshot', 'snap']


def test_parser_adapter_tars_is_ingress_only(monkeypatch):
    seen = {}

    class FakeRun:
        def __init__(self, args):
            seen['args'] = args

        def main(self):
            return 0
    monkeypatch.setattr(local_notrain, 'Run', FakeRun)
    monkeypatch.setattr(sys, 'argv', ARGV + ['--driver', 'ingress', '--adapter-tars', 'a.tar', 'b.tar', 'c.tar'])
    with pytest.raises(SystemExit) as exc:
        local_notrain.main()
    assert exc.value.code == 0 and [str(p) for p in seen['args'].adapter_tars] == ['a.tar', 'b.tar', 'c.tar']
    assert seen['args'].adapter_tar is None
    for bad in (['--adapter-tars', 'a.tar'],                                             # not the ingress driver
                ['--driver', 'ingress', '--adapter-tars', 'a.tar', '--adapter-tar', 'b.tar'],
                ['--driver', 'ingress', '--adapter-tars', 'a.tar', 'a.tar']):
        monkeypatch.setattr(sys, 'argv', ARGV + bad)
        with pytest.raises(SystemExit) as exc:
            local_notrain.main()
        assert exc.value.code == 2


def test_model_ingress_config_takes_one_lora_slot_per_tar(tmp_path):
    run = make_run(tmp_path)
    run.args = SimpleNamespace(driver='ingress', adapter_tar=None, adapter_tars=['a', 'b', 'c'], farm_group_cap=None,
                               farm_target=6)
    run.config = SimpleNamespace(run_id='momo-muse-b2', to_dict=lambda: {'inference': {'max_loras': 1}},
                                 inference=SimpleNamespace(external_pool_target_leases=2,
                                                           external_pool_max_concurrent_requests=4))
    raw = run.ingress_config()
    assert raw['inference']['max_loras'] == 3 and raw['inference']['external_pool_target_leases'] == 6
    assert raw['inference']['external_pool_admission_lease'] is False
    run.args.adapter_tars = None                       # the per-adapter ingress is unchanged
    assert run.ingress_config()['inference']['max_loras'] == 1


def test_model_ingress_commits_every_tar_and_lists_them_in_the_ready_file(tmp_path, monkeypatch):
    tars = []
    for i in range(3):
        tars.append(tmp_path / f'muse-s{i}.tar')
        tars[-1].write_bytes(b'weights %d' % i)
    run = make_run(tmp_path)
    run.args = SimpleNamespace(driver='ingress', adapter_tar=None, adapter_tars=tars)
    uploaded = []

    def post(url, params=None, headers=None, **k):
        uploaded.append(params['lora_name'])
        return Resp(200, {'sha256': headers['X-Adapter-SHA256'], 'lora_name': params['lora_name']})
    monkeypatch.setattr(httpx, 'post', post)
    monkeypatch.setattr(local_notrain, 'child_environment', lambda *a, **k: {'X': '1'})
    run.stopping.set()                                 # ingress_only returns after publishing
    run.ingress_only()
    info = json.loads((tmp_path / 'ingress-ready.json').read_text())
    digests = [hashlib.sha256(t.read_bytes()).hexdigest() for t in tars]
    assert uploaded == [f'frozen-{d[:16]}' for d in digests]
    assert info['adapters'] == [dict(lora_name=f'frozen-{d[:16]}', sha256=d, adapter_tar=str(t))
                                for d, t in zip(digests, tars)]
    assert info['lora_name'] is None and info['adapter_tar'] is None and info['url'] == run.url
