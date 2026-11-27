"""HttpTinkerExpander: posts the agreed payload (Tinker key NAME, not a raw key) to train-ink's shim and maps rows back."""
import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from tpu.momo.backends import HttpTinkerExpander
from tpu.momo.select import Adapter


def test_http_tinker_expander_roundtrip():
    seen = {}

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            seen.update(body)
            rows = [[[f'code-{p["id"]}-{i}', 0.5 if i % 2 else None, None, 'obs'] for i in range(body['n'])]
                    for p in body['parent_states']]
            data = json.dumps({'children': rows}).encode()
            self.send_response(200)
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    srv = HTTPServer(('127.0.0.1', 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        ex = HttpTinkerExpander(f'http://127.0.0.1:{srv.server_address[1]}')
        ad = Adapter(name='mini-s1-a12', model='inkling-mini', ref='tinker://x:train:0/sampler_weights/000012',
                     extra={'key_name': '2'})
        res = asyncio.run(ex.expand(ad, [{'id': 'p1', 'code': 'a'}, {'id': 'p2', 'code': 'b'}], 4))
    finally:
        srv.shutdown()
    assert seen['api_key'] == '2' and seen['n'] == 4 and seen['sampler_path'].endswith('000012')
    assert [r.parent_id for r in res] == ['p1', 'p2']
    assert len(res[0].children) == 4 and res[0].children[1].value == 0.5 and res[0].children[0].value is None


def test_http_tinker_expander_requires_key_name():
    ex = HttpTinkerExpander('http://127.0.0.1:1')
    ad = Adapter(name='mini', model='inkling-mini', ref='tinker://x', extra={})
    try:
        asyncio.run(ex.expand(ad, [{'id': 'p'}], 1))
    except ValueError:
        return
    raise AssertionError('missing key_name must raise')


def test_http_tinker_call_is_cancellable():
    # 11-27: SIGTERM waited for an in-flight shim call (urllib in a thread) until SIGKILL. The call must cancel.
    import time

    class Slow(BaseHTTPRequestHandler):
        def do_POST(self):
            time.sleep(3)
            self.send_response(200)
            self.end_headers()

        def log_message(self, *a):
            pass

    srv = HTTPServer(('127.0.0.1', 0), Slow)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        ex = HttpTinkerExpander(f'http://127.0.0.1:{srv.server_address[1]}')
        ad = Adapter(name='mini', model='inkling', ref='tinker://x', extra={'key_name': '2'})

        async def main():
            task = asyncio.create_task(ex.expand(ad, [{'id': 'p'}], 1))
            await asyncio.sleep(0.2)
            t0 = time.monotonic()
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            return time.monotonic() - t0
        assert asyncio.run(main()) < 1.0
    finally:
        srv.shutdown()


def test_http_tinker_job_id_train_and_sampler_swap():
    # MOMO-train contract with train-ink's shim: /sample carries job_id + the newest sampler_path; /train
    # {adapter, job_ids} -> {update, sampler_path, state_path, n_groups, n_datums, n_dropped, seconds}.
    from tpu.momo.runner import JOB_ID
    posts = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            posts.append((self.path, body))
            if self.path == '/train':
                out = {'update': 1, 'sampler_path': 'tinker://x:train:0/sampler_weights/momo-000013',
                       'state_path': 'tinker://x:train:0/weights/momo-000013', 'n_groups': 16, 'n_datums': 500,
                       'n_dropped': 12, 'seconds': 300.5}
            else:
                out = {'children': [[[None, None, None, '[dropped: grading infrastructure]'], ['c', 0.4, None, 'o']]
                                    for _ in body['parent_states']]}
            data = json.dumps(out).encode()
            self.send_response(200)
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    srv = HTTPServer(('127.0.0.1', 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f'http://127.0.0.1:{srv.server_address[1]}'
    try:
        ex = HttpTinkerExpander(base, train_url=base, train_adapter='mini-s1-a12')
        ad = Adapter(name='mini-s1-a12', model='inkling', ref='tinker://x:train:0/sampler_weights/000012',
                     extra={'key_name': 'TAI'})

        async def main():
            JOB_ID.set('circuit-b1:j00001')
            res = await ex.expand(ad, [{'id': 'p1'}], 2)
            info = await ex.train(['circuit-b1:j00001', 'circuit-b1:j00002'], [])
            JOB_ID.set('circuit-b1:j00005')
            await ex.expand(ad, [{'id': 'p2'}], 2)
            return res, info
        res, info = asyncio.run(main())
    finally:
        srv.shutdown()
    assert ex.trainable
    (p0, s0), (p1, t1), (p2, s2) = posts
    assert p0 == '/sample' and s0['job_id'] == 'circuit-b1:j00001' and s0['sampler_path'].endswith('/000012')
    assert p1 == '/train' and t1 == {'adapter': 'mini-s1-a12', 'job_ids': ['circuit-b1:j00001', 'circuit-b1:j00002']}
    assert p2 == '/sample' and s2['job_id'] == 'circuit-b1:j00005' and s2['sampler_path'].endswith('momo-000013')
    assert res[0].children[0].value is None and res[0].children[0].code == ''      # dropped child = invalid
    assert info['n_groups'] == 16 and info['n_datums'] == 500 and info['dropped_too_long'] == 12
    assert ex.train_state() == {'version': 1, 'sampler_path': 'tinker://x:train:0/sampler_weights/momo-000013',
                                'state_path': 'tinker://x:train:0/weights/momo-000013'}
    ex2 = HttpTinkerExpander(base, train_url=base, train_adapter='mini-s1-a12')
    ex2.restore_train_state(ex.train_state())
    assert ex2.sampler_path == ex.sampler_path and ex2.version == 1
