"""The grading transport never lets a request backlog pile up inside httpcore's connection pool.

Reproduces the 2026-12-10 qubit client stall: many farms (origins), each polled through its own window, all through one
httpx client with fewer connections than the windows add up to. Unbounded, hundreds of requests wait inside httpcore's
AsyncConnectionPool, whose assignment pass rescans that whole queue against every connection on each request and
response (the client spent ~95% of its loop there). Through BoundedAsyncHTTP the pool never holds more requests than
it has connections, and every request still completes.
"""
import asyncio

import httpx

from tpu.science.grading_transport import BoundedAsyncHTTP

FARMS, CONNECTIONS, REQUESTS, DELAY = 20, 8, 400, 0.03


async def _serve(delay):
    async def handle(reader, writer):
        try:
            while True:
                head = await reader.readuntil(b'\r\n\r\n')
                if not head:
                    break
                await asyncio.sleep(delay)            # a long poll, scaled down
                writer.write(b'HTTP/1.1 200 OK\r\nContent-Length: 2\r\nContent-Type: application/json\r\n\r\n{}')
                await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()
    server = await asyncio.start_server(handle, '127.0.0.1', 0)
    return server, server.sockets[0].getsockname()[1]


async def _run(bounded):
    servers = [await _serve(DELAY) for _ in range(FARMS)]
    raw = httpx.AsyncClient(limits=httpx.Limits(max_connections=CONNECTIONS, max_keepalive_connections=CONNECTIONS),
                            timeout=httpx.Timeout(30, pool=None))
    http = BoundedAsyncHTTP(raw, CONNECTIONS) if bounded else raw
    pool = raw._transport._pool
    peak, done = 0, False

    async def watch():
        nonlocal peak
        while not done:
            peak = max(peak, len(pool._requests))
            await asyncio.sleep(0.001)

    watcher = asyncio.create_task(watch())
    ports = [port for _, port in servers]
    responses = await asyncio.gather(*(http.get(f'http://127.0.0.1:{ports[i % FARMS]}/skyrl/v1/grading/result/x')
                                       for i in range(REQUESTS)))
    done = True
    await watcher
    await http.aclose()
    for server, _ in servers:
        server.close()
        await server.wait_closed()
    return peak, [r.status_code for r in responses]


def test_unbounded_client_queues_inside_httpcore():
    peak, codes = asyncio.run(_run(bounded=False))
    assert codes == [200] * REQUESTS
    assert peak > 10 * CONNECTIONS          # the backlog that made every pool event O(queued x connections)


def test_bounded_client_keeps_httpcore_queue_within_connections():
    peak, codes = asyncio.run(_run(bounded=True))
    assert codes == [200] * REQUESTS        # nothing fails: excess requests wait on the semaphore
    assert peak <= CONNECTIONS
