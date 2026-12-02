"""AHC compile cache under concurrent grades: pruning never fails a grade or removes a binary in use."""
import fcntl
import multiprocessing as mp
import os
from pathlib import Path

from tpu.science import ahc
from tpu.science.ahc_resources import compile_key, toolchain_sha256


def _churn(cache, seed, rounds, errors):
    try:
        for i in range(rounds):
            entry = Path(cache) / f'{seed:02d}{i:06d}'
            entry.mkdir()
            (entry / 'a.out').write_bytes(b'x')
            ahc.prune_cache(cache, keep=4)
    except Exception as exc:  # noqa: BLE001 - report any failure to the parent
        errors.put(repr(exc))


def test_concurrent_prune_never_raises(tmp_path):
    # Before the fix, a pruner stat()ed entries another pruner had just removed: FileNotFoundError.
    cache = tmp_path / 'cache'
    cache.mkdir()
    errors = mp.get_context('fork').Queue()
    procs = [mp.get_context('fork').Process(target=_churn, args=(cache, s, 300, errors)) for s in range(12)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(120)
    found = []
    while not errors.empty():
        found.append(errors.get())
    assert not found, found[:3]
    assert len([p for p in cache.iterdir() if p.is_dir()]) <= 4 + 12


def test_prune_skips_entry_whose_lock_is_held(tmp_path):
    cache = tmp_path / 'cache'
    cache.mkdir()
    for i in range(6):
        (cache / f'k{i}').mkdir()
        os.utime(cache / f'k{i}', (i, i))
    held = os.open(cache / 'k0.lock', os.O_CREAT | os.O_RDWR, 0o600)
    fcntl.flock(held, fcntl.LOCK_EX)
    try:
        ahc.prune_cache(cache, keep=2)
    finally:
        os.close(held)
    assert sorted(p.name for p in cache.iterdir() if p.is_dir()) == ['k0', 'k4', 'k5']


def test_cache_hit_binary_survives_prune_of_its_entry(tmp_path):
    toolchain = tmp_path / 'toolchain'
    toolchain.mkdir()
    (toolchain / 'MANIFEST.sha256').write_text('fake\n')
    value = dict(problem='ahc001')
    source = 'int main(){}\n'
    cache = tmp_path / 'cache'
    entry = cache / compile_key(source, toolchain_sha256(toolchain), value)
    entry.mkdir(parents=True)
    (entry / 'a.out').write_bytes(b'binary')
    binary, _, hit = ahc.compile_source(source, toolchain=toolchain, work=tmp_path / 'work', cache=cache,
                                        value=value, cpus=[0])
    assert hit and binary == tmp_path / 'work/build/a.out'
    for _ in range(3):  # three newer entries push this one out
        newer = cache / os.urandom(4).hex()
        newer.mkdir()
    os.utime(entry, (0, 0))
    ahc.prune_cache(cache, keep=3)
    assert not entry.exists() and binary.read_bytes() == b'binary'
