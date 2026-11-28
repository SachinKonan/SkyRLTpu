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


class Hooks:
    def __init__(self):
        self.calls = []

    async def before_publish(self):
        self.calls.append('before')
        return 0

    async def after_publish(self):
        self.calls.append('after')


def test_http_tinker_job_id_train_and_sampler_swap():
    # MOMO-train contract with train-ink's shim: /sample carries job_id + the newest sampler_path; /train
    # {adapter, job_ids} -> {update, sampler_path, state_path, n_streamed_groups, n_datums, n_*_groups, seconds}
    # (field names exactly as tpu/tinker_inkling/inkling_momo_train.py replies).
    from tpu.momo.runner import JOB_ID
    posts = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            posts.append((self.path, body))
            if self.path == '/train':
                out = {'update': 1, 'sampler_path': 'tinker://x:train:0/sampler_weights/momo-000013',
                       'state_path': 'tinker://x:train:0/weights/momo-000013', 'n_streamed_groups': 16,
                       'n_datums': 500, 'n_constant_groups': 12, 'n_stale_groups': 0, 'n_late_groups': 3,
                       'n_refused_groups': 0, 'seconds': 300.5}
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
        ex = HttpTinkerExpander(base, train_url=base, train_adapter='mini-s1-a12',
                                train_ref='tinker://x:train:0/sampler_weights/000012')
        hooks = Hooks()
        ad = Adapter(name='mini-s1-a12', model='inkling', ref='tinker://x:train:0/sampler_weights/000012',
                     extra={'key_name': 'TAI'})

        async def main():
            JOB_ID.set('circuit-b1:j00001')
            res = await ex.expand(ad, [{'id': 'p1'}], 2)
            assert ex.job_version('circuit-b1:j00001') == 0
            info = await ex.train(['circuit-b1:j00001', 'circuit-b1:j00002'], hooks)
            JOB_ID.set('circuit-b1:j00005')
            await ex.expand(ad, [{'id': 'p2'}], 2)
            return res, info
        res, info = asyncio.run(main())
    finally:
        srv.shutdown()
    assert ex.trainable and hooks.calls == ['before', 'after']      # cancel in-flight, then the new sampler is used
    (p0, s0), (p1, t1), (p2, s2) = posts
    assert p0 == '/sample' and s0['job_id'] == 'circuit-b1:j00001' and s0['sampler_path'].endswith('/000012')
    assert p1 == '/train' and t1 == {'adapter': 'mini-s1-a12', 'job_ids': ['circuit-b1:j00001', 'circuit-b1:j00002'],
                                     'base_sampler_path': 'tinker://x:train:0/sampler_weights/000012',
                                     'expected_update': 1}
    assert p2 == '/sample' and s2['job_id'] == 'circuit-b1:j00005' and s2['sampler_path'].endswith('momo-000013')
    assert res[0].children[0].value is None and res[0].children[0].code == ''      # dropped child = invalid
    assert info['n_groups'] == 16 and info['n_datums'] == 500 and info['stream_constant'] == 12
    assert info['stream_late'] == 3
    assert ex.train_state() == {'version': 1, 'sampler_path': 'tinker://x:train:0/sampler_weights/momo-000013',
                                'state_path': 'tinker://x:train:0/weights/momo-000013'}
    ex2 = HttpTinkerExpander(base, train_url=base, train_adapter='mini-s1-a12')
    ex2.restore_train_state(ex.train_state())
    assert ex2.sampler_path == ex.sampler_path and ex2.version == 1


def scripted_shim(script):
    """/train answers per call from `script`: 'drop' (close the connection, no reply), an int status, or 'ok'
    (the reply), 'zero' (a reply with 0 groups), 'skip' (skipped: true with 16 groups); /sample answers one valid child per parent."""
    posts = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            posts.append((self.path, body))
            if self.path == '/sample':
                out, code = {'children': [[['c', 0.5, None, 'o']] for _ in body['parent_states']]}, 200
            else:
                what = script.pop(0) if script else 'ok'
                if what == 'drop':
                    self.close_connection = True
                    self.connection.shutdown(2)
                    return
                code = what if isinstance(what, int) else 200
                out = {'update': 1, 'sampler_path': 'tinker://x/s/momo-000013', 'state_path': 'tinker://x/w/13',
                       'n_streamed_groups': 0 if what == 'zero' else 16, 'n_datums': 0 if what == 'zero' else 500,
                       'n_constant_groups': 0, 'seconds': 1.0} if code == 200 else {'detail': 'base_sampler_path mismatch'}
                if what == 'skip':          # the real shim's skip: groups kept but the estimator refused, no new version
                    out.update(update=0, sampler_path='tinker://x/s/000012', n_datums=0, skipped=True,
                               reason='estimator: boom')
            data = json.dumps(out).encode()
            self.send_response(code)
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass
    srv = HTTPServer(('127.0.0.1', 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f'http://127.0.0.1:{srv.server_address[1]}', posts


def test_http_tinker_train_retries_a_lost_reply_in_place_with_the_same_jobs():
    srv, base, posts = scripted_shim(['drop', 503, 'ok'])
    try:
        ex = HttpTinkerExpander(base, train_url=base, train_adapter='mini', train_ref='tinker://x/s/000012',
                                retry_delay=0.01)
        info = asyncio.run(ex.train(['b:1:j1', 'b:1:j2'], Hooks()))
    finally:
        srv.shutdown()
    trains = [b for p, b in posts if p == '/train']
    assert len(trains) == 3 and all(b == trains[0] for b in trains)          # same job ids, same base each time
    assert trains[0]['expected_update'] == 1 and trains[0]['base_sampler_path'] == 'tinker://x/s/000012'
    assert info['version'] == 1 and ex.sampler_path == 'tinker://x/s/momo-000013'


def test_http_tinker_train_mismatch_is_fatal_and_zero_groups_is_skipped():
    srv, base, posts = scripted_shim([409, 'zero', 'skip'])
    try:
        ex = HttpTinkerExpander(base, train_url=base, train_adapter='mini', train_ref='tinker://x/s/000012',
                                retry_delay=0.01)
        try:
            asyncio.run(ex.train(['b:1:j1'], Hooks()))
        except RuntimeError as exc:
            assert '409' in str(exc)
        else:
            raise AssertionError('a 409 (base mismatch) must not be retried or ignored')
        info = asyncio.run(ex.train(['b:1:j1'], Hooks()))
        info2 = asyncio.run(ex.train(['b:1:j2'], Hooks()))
    finally:
        srv.shutdown()
    assert len([p for p, _ in posts if p == '/train']) == 3
    assert info['skipped'] and ex.version == 0 and ex.sampler_path is None             # adapter kept
    assert 'estimator' in info2['skipped'] and ex.version == 0 and ex.sampler_path is None


def test_http_tinker_job_id_only_for_trainable_adapters():
    # v1/v2 payloads stay byte-identical: no job_id unless the Inkling adapter is trainable.
    from tpu.momo.runner import JOB_ID
    srv, base, posts = scripted_shim([])
    try:
        ad = Adapter(name='mini', model='inkling', ref='tinker://x/s/000012', extra={'key_name': '2'})

        async def main():
            JOB_ID.set('b:1:j1')
            await HttpTinkerExpander(base).expand(ad, [{'id': 'p'}], 1)
            await HttpTinkerExpander(base, train_url=base, train_adapter='mini').expand(ad, [{'id': 'p'}], 1)
        asyncio.run(main())
    finally:
        srv.shutdown()
    (_, v1), (_, tr) = posts
    assert set(v1) == {'parent_states', 'sampler_path', 'api_key', 'n'} and tr['job_id'] == 'b:1:j1'
