"""ZAPBench data: staging (offline, once) and the per-host input/target files (farm, trusted, numpy only).

Staged object (DATA_URI): train.npy = ZAPBench's official TRAIN frames of the 8 training conditions, concatenated in
CONDITIONS_TRAIN order (float32, ~4.9k x 71,721); meta.json = per-condition train-slice lengths and provenance.
Nothing else from the recording (val, test, the held-out taxis condition) is staged.

Per host (``ensure``, under a flock, once): download + sha256 check, then build
    inputs/inner_train.npy   X_train for forecast(): each condition's first INNER_FRACTION, minus EMBARGO frames
    inputs/search_ctx.npy    (n, C, F) every stride-1 context window of each search block
    inputs/inputs.json       inner lengths, window conditions, tag
    targets/search_tgt.npy   (n, len(REPORT_STEPS), F) the frames REPORT_STEPS ahead of each window
    targets/cond.npy         (n,) condition index of each window
The child process reads inputs/ only; grade.py (the parent) reads targets/.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from . import settings as S


def sha256_file(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b:
                return h.hexdigest()
            h.update(b)


def split(lengths):
    """[(inner_start, inner_end, search_start, search_end)] per condition, offsets into train.npy."""
    out, off = [], 0
    for n in lengths:
        cut = off + int(n * S.INNER_FRACTION)
        out.append((off, cut - S.EMBARGO, cut, off + n))
        off += n
    return out


def build(train, lengths, inputs_dir, targets_dir, tag=''):
    """Write the input and target files from the staged train frames (numpy)."""
    import numpy as np
    inputs_dir, targets_dir = Path(inputs_dir), Path(targets_dir)
    inputs_dir.mkdir(parents=True, exist_ok=True)
    targets_dir.mkdir(parents=True, exist_ok=True)
    parts, inner_lengths, ctx, tgt, cond = [], [], [], [], []
    steps = [s - 1 for s in S.REPORT_STEPS]
    for i, (a, b, c, d) in enumerate(split(lengths)):
        parts.append(train[a:b])
        inner_lengths.append(b - a)
        blk = train[c:d]
        for s in range(len(blk) - S.C - S.H + 1):
            ctx.append(blk[s:s + S.C])
            tgt.append(blk[s + S.C:s + S.C + S.H][steps])
            cond.append(i)
    np.save(inputs_dir / 'inner_train.npy', np.ascontiguousarray(np.concatenate(parts), dtype=np.float32))
    np.save(inputs_dir / 'search_ctx.npy', np.stack(ctx).astype(np.float32))
    np.save(targets_dir / 'search_tgt.npy', np.stack(tgt).astype(np.float32))
    np.save(targets_dir / 'cond.npy', np.asarray(cond, dtype=np.int32))
    (inputs_dir / 'inputs.json').write_text(json.dumps(dict(inner_lengths=inner_lengths, n_windows=len(cond),
                                                            window_cond=cond, tag=tag)))
    return len(cond)


def _download(uri, dest):
    for cmd in (['gcloud', 'storage', 'cp', uri, str(dest)], ['gsutil', '-q', 'cp', uri, str(dest)]):
        try:
            subprocess.run(cmd, check=True, capture_output=True, timeout=1800)
            return
        except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            last = exc
    raise RuntimeError(f'download of {uri} failed: {last}')


def ensure():
    """(inputs_dir, targets_dir) on this host, built once (flock). Raises RuntimeError on failure."""
    import numpy as np
    root = S.data_dir()
    done = root / '.complete'
    if done.is_file():
        return root / 'inputs', root / 'targets'
    S.STATE.mkdir(parents=True, exist_ok=True)
    with open(S.STATE / 'data.lock', 'a') as lock:
        deadline = time.monotonic() + 1800
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() > deadline:
                    raise RuntimeError('zapbench data lock held for over 30 min')
                time.sleep(2)
        if done.is_file():
            return root / 'inputs', root / 'targets'
        tmp = root.with_name(root.name + f'.tmp-{os.getpid()}')
        shutil.rmtree(tmp, ignore_errors=True)
        (tmp / 'raw').mkdir(parents=True)
        try:
            for name in S.DATA_FILES:
                _download(f'{S.DATA_URI}/{name}', tmp / 'raw' / name)
                got = sha256_file(tmp / 'raw' / name)
                if got != S.DATA_SHA256[name]:
                    raise RuntimeError(f'{name}: sha256 {got[:16]} != expected {S.DATA_SHA256[name][:16]}')
            meta = json.loads((tmp / 'raw' / 'meta.json').read_text())
            train = np.load(tmp / 'raw' / 'train.npy', mmap_mode='r')
            build(train, meta['train_lengths'], tmp / 'inputs', tmp / 'targets', tag=S.DATA_SHA256['train.npy'][:16])
            del train
            shutil.rmtree(tmp / 'raw')
            (tmp / '.complete').write_text(json.dumps(dict(built=time.time())))
            shutil.rmtree(root, ignore_errors=True)
            os.rename(tmp, root)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        for stale in S.STATE.glob('data-*'):          # older data versions
            if stale != root and not stale.name.endswith('.lock'):
                shutil.rmtree(stale, ignore_errors=True)
    return root / 'inputs', root / 'targets'


def stage(traces_npy, splits_json, out_dir):
    """Offline: write train.npy + meta.json (official TRAIN frames only) into out_dir; print their sha256."""
    import numpy as np
    sp = json.loads(Path(splits_json).read_text())
    X = np.load(traces_npy, mmap_mode='r')
    parts, lengths, bounds = [], [], []
    for c in sp['train_conditions']:
        a, z = sp['bounds'][str(c)]['train']
        parts.append(np.asarray(X[a:z], dtype=np.float32))
        lengths.append(z - a)
        bounds.append([a, z])
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / 'train.npy', np.concatenate(parts))
    meta = dict(source='google-research/zapbench b08d584e, traces (7879 x 71721), official train splits, C=4',
                conditions=[sp['conditions'][c] for c in sp['train_conditions']],
                train_conditions=sp['train_conditions'], train_bounds=bounds, train_lengths=lengths)
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))
    return {name: sha256_file(out / name) for name in S.DATA_FILES}


if __name__ == '__main__':
    import sys
    print(json.dumps(stage(*sys.argv[1:4]), indent=1))
