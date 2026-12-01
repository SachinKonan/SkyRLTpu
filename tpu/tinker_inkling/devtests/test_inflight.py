"""Dev test of the cross-process in-flight counter (no Tinker calls). Run in ~/inkling-momo-dev with the patched
inkling_sample.py. A child process puts load on key X; this process must then pick Y, must respect the per-key cap, and
must ignore the child's file once the child is dead."""
import json, multiprocessing as mp, os, sys, time
os.environ['INKLING_INFLIGHT_DIR'] = '/dev/shm/inkling-dev-inflight'
os.environ['INKLING_KEY_INFLIGHT_CAP'] = '384'
rot = '/tmp/dev_rotation.json'
json.dump({'keys': ['X', 'Y'], 'paths': {'a': 'tinker://adapter'}}, open(rot, 'w'))
os.environ['INKLING_PUBLISHED_ADAPTERS'] = rot
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def child(n, hold, q):
    import inkling_sample as S
    S._inflight_add('X', n)
    q.put('ready')
    time.sleep(hold)
    S._inflight_add('X', -n)
    time.sleep(1)


if __name__ == "__main__":
    import faulthandler; faulthandler.dump_traceback_later(40, exit=True)
    import inkling_sample as S
    ok = True
    # 1. nothing in flight anywhere: tie -> requested key
    r = S._pick_key('tinker://adapter', 'X'); print('1 idle, requested X ->', r); ok &= r == 'X'
    # 2. another process holds 100 on X -> pick Y (global view)
    ctx = mp.get_context('spawn'); q = ctx.Queue(); p = ctx.Process(target=child, args=(100, 8, q)); p.start(); q.get(timeout=20); time.sleep(0.5)
    print('   global view:', S._global_inflight())
    r = S._pick_key('tinker://adapter', 'X'); print('2 other proc X=100, requested X ->', r); ok &= r == 'Y'
    # 3. this process puts 200 on Y: X=100 (other) < Y=200 (own) -> X
    S._inflight_add('Y', 200)
    r = S._pick_key('tinker://adapter', 'Y'); print('3 X=100 other, Y=200 own ->', r); ok &= r == 'X'
    S._inflight_add('Y', -200)
    print("   joining child 1", flush=True); p.join(); print("   joined", flush=True)
    # 4. cap: other process holds 400 on X (over cap 384), own Y=390 also over cap -> all over -> lowest (X? no: Y=390<400)
    ctx = mp.get_context('spawn'); q = ctx.Queue(); p = ctx.Process(target=child, args=(400, 8, q)); p.start(); q.get(timeout=20); time.sleep(0.5)
    r = S._pick_key('tinker://adapter', 'X'); print('4 X=400 (over cap) -> ', r); ok &= r == 'Y'
    S._inflight_add('Y', 390)
    r = S._pick_key('tinker://adapter', 'X'); print('5 X=400, Y=390 both over cap -> lowest', r); ok &= r == 'Y'
    S._inflight_add('Y', -390)
    pid = p.pid; p.kill(); p.join()
    # 6. dead process's file must not count
    r = S._pick_key('tinker://adapter', 'X'); print('6 child killed (X=400 left in its file) ->', r,
                                                    '| file left:', os.path.exists(f'/dev/shm/inkling-dev-inflight/{pid}.json'))
    ok &= r == 'X'
    print('COUNTER TEST', 'PASS' if ok else 'FAIL')
    os._exit(0)
