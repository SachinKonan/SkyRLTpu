"""Dev test of the training-key claims (no Tinker calls): 8 processes race for one key -> exactly one wins; a tombstone
blocks every process (the owner too) for the cooldown; an expired tombstone and a dead pid's claim are reclaimable.
Run in ~/inkling-momo-dev with the patched inkling_momo_train_stream.py."""
import json, multiprocessing as mp, os, sys, time
os.environ['INKLING_TRAIN_CLAIM_DIR'] = '/dev/shm/inkling-dev-claims-test'
os.environ['INKLING_TRAIN_KEY_COOLDOWN_S'] = '3'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
D = os.environ['INKLING_TRAIN_CLAIM_DIR']


def racer(go, q):
    import inkling_momo_train_stream as T
    go.wait()
    q.put((os.getpid(), T._claim_key('KEYA')))
    time.sleep(3)


if __name__ == '__main__':
    import shutil
    shutil.rmtree(D, ignore_errors=True)
    import inkling_momo_train_stream as T
    ok = True
    ctx = mp.get_context('spawn'); go = ctx.Event(); q = ctx.Queue()
    ps = [ctx.Process(target=racer, args=(go, q)) for _ in range(8)]
    [p.start() for p in ps]; time.sleep(4); go.set()
    res = [q.get(timeout=30) for _ in ps]
    winners = [pid for pid, won in res if won]
    print('1 race: winners', len(winners), 'of', len(res)); ok &= len(winners) == 1
    print('   claim file', open(f'{D}/KEYA').read())
    ok &= json.load(open(f'{D}/KEYA'))['pid'] == winners[0]
    print('2 main while winner alive ->', T._claim_key('KEYA')); ok &= T._claim_key('KEYA') is False
    [p.join() for p in ps]
    print('3 winner dead ->', T._claim_key('KEYA')); ok &= json.load(open(f'{D}/KEYA'))['pid'] == os.getpid()
    T._release_key('KEYA', tombstone=True)
    print('4 tombstone, own pid ->', T._claim_key('KEYA'), '|', open(f'{D}/KEYA').read()); ok &= T._claim_key('KEYA') is False
    time.sleep(3.5)
    print('5 tombstone expired ->', T._claim_key('KEYA')); ok &= json.load(open(f'{D}/KEYA')) == {'pid': os.getpid()}
    T._release_key('KEYA')
    print('6 released ->', os.path.exists(f'{D}/KEYA')); ok &= not os.path.exists(f'{D}/KEYA')
    shutil.rmtree(D, ignore_errors=True)
    print('CLAIMS TEST', 'PASS' if ok else 'FAIL')
    os._exit(0)
