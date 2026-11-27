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
