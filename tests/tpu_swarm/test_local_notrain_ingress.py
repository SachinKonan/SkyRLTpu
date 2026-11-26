"""--driver ingress (for tpu.momo): ingress + leases only, no bootstrap or client child, ready file + client env,
adapter committed exactly as the frozen client does, leases released and ready file removed on stop."""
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
                                 inference=SimpleNamespace(external_pool_release_timeout=5))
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
    for name in ('reap_strays', 'start_ingress', 'push_farms', 'admit', 'heartbeat'):
        monkeypatch.setattr(run, name, lambda: None)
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
    assert closed == ['close'] and started_children == [], 'no bootstrap or client child in ingress mode'
