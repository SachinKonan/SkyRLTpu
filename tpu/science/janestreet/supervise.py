"""Per-host supervisor of the Jane Street grading workers: one ``worker_service.py`` per TPU chip.

Started by the farm bootstrap (after lifecycle.prepare, which kills TPU device owners, and after Ray is up) on every
host of a profile whose grading families include ``janestreet``; it lives in the farm's runtime unit and dies with it
(tpu.swarm.ray_train.process.Process owns its process group). It

1. stages each used window's inputs from the region bucket (days, normalization, six checkpoints, calibration),
2. builds the pinned jax[tpu]==0.4.38 venv (uv),
3. runs one worker per chip under the mandatory one-chip environment (FARM_PROFILE.md) and restarts it when it dies
   (startup ~63 s: day load + tool precompile, paid once per worker, not per grade),
4. publishes ``run/chip<i>.ready.json`` from each worker's READY line; the Ray grade task only uses ready chips.

    python -m tpu.science.janestreet.supervise [--dry-run]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

from . import settings as S

# FARM_PROFILE.md "Required environment per worker": without these a single-host process on a multi-host slice
# hangs forming the full mesh and holds every chip on the host.
STRIP = ('CLOUD_TPU_TASK_ID', 'TPU_PROCESS_ADDRESSES', 'JAX_COORDINATOR_ADDRESS', 'TPU_PROCESS_PORT', 'TPU_WORKER_ID',
         'TPU_WORKER_HOSTNAMES', 'TPU_ACCELERATOR_TYPE', 'TPU_TOPOLOGY', 'TPU_TOPOLOGY_WRAP', 'TPU_TOPOLOGY_ALT',
         'MEGASCALE_COORDINATOR_ADDRESS',
         # the farm bootstrap's own settings for Ray (CPU JAX, all chips visible) and its code path
         'JAX_PLATFORMS', 'TPU_VISIBLE_CHIPS', 'PYTHONPATH', 'RAY_ADDRESS')


def log(event, **fields):
    print(json.dumps(dict(time=round(time.time(), 3), event=event, **fields)), flush=True)


def chip_env(chip, base=None):
    env = {k: v for k, v in (os.environ if base is None else base).items() if k not in STRIP}
    env.update(TPU_VISIBLE_CHIPS=str(chip), TPU_PROCESS_BOUNDS='1,1,1', TPU_CHIPS_PER_PROCESS_BOUNDS='1,1,1',
               ALLOW_MULTIPLE_LIBTPU_LOAD='true', PYTHONHASHSEED='0')
    return env


def window_paths(name):
    w = S.window(name)
    root = S.staged(name)
    return dict(days=root / 'days', normalization=root / 'normalization.npz', ckpt=root / 'ckpt',
                calibration=root / 'calibration.json', pattern=w['pattern'], checkpoint=w['checkpoint'],
                first=w['first'], last=w['last'], wall_limit_s=w['wall_limit_s'], stream_days=w['stream_days'])


def gcloud(*args, stdin=None):
    env = dict(os.environ, CLOUDSDK_STORAGE_CHECK_HASHES='never')   # TPU images lack crc32c for sliced downloads
    return subprocess.run(['gcloud', 'storage', *args], input=stdin, text=True, capture_output=True, env=env,
                          timeout=3600)


def stage(name):
    """Download one window's inputs once (marker .complete); returns its paths. Raises if an input is missing."""
    w, p = S.window(name), window_paths(name)
    root = S.staged(name)
    marker = root / '.complete'
    identity = json.dumps({k: w[k] for k in sorted(w) if k != 'calibration'}, sort_keys=True)
    if not (marker.is_file() and marker.read_text() == identity):
        p['days'].mkdir(parents=True, exist_ok=True)
        urls = [f"{S.BUCKET}/{w['days']}/{day}-{kind}.npy" for day in range(w['first'], w['last'] + 1)
                for kind in ('x', 'y', 'w', 'keys')]
        need = [u for u in urls if not (p['days'] / u.rsplit('/', 1)[1]).is_file()]
        if need:
            r = gcloud('cp', '-I', str(p['days']) + '/', stdin='\n'.join(need) + '\n')
            if r.returncode:
                raise RuntimeError(f'staging {name} days failed: {r.stderr[-800:]}')
        r = gcloud('cp', f"{S.BUCKET}/{w['normalization']}", str(p['normalization']))
        if r.returncode:
            raise RuntimeError(f'staging {name} normalization failed: {r.stderr[-800:]}')
        for arch in S.ARCHS:
            for seed in range(S.MEMBERS):
                sub = w['pattern'].format(arch=arch, seed=seed)
                (p['ckpt'] / sub).mkdir(parents=True, exist_ok=True)
                r = gcloud('cp', f"{S.BUCKET}/{w['ckpt']}/{sub}/{w['checkpoint']}", str(p['ckpt'] / sub / w['checkpoint']))
                if r.returncode:
                    raise RuntimeError(f'staging {name} checkpoint {sub} failed: {r.stderr[-800:]}')
        marker.write_text(identity)
        log('janestreet_staged', window=name, days=w['last'] - w['first'] + 1)
    return p


def device_kind(python):
    """This host's TPU kind, read from chip 0 under the one-chip environment (cached in STATE)."""
    cache = S.STATE / 'device_kind.txt'
    if cache.is_file():
        kind = cache.read_text().strip()
        if kind:
            return kind
    out = subprocess.run([str(python), '-c', 'import jax; print(jax.devices()[0].device_kind)'],
                         env=chip_env(0), capture_output=True, text=True, timeout=600)
    kind = (out.stdout or '').strip().splitlines()[-1] if out.stdout.strip() else ''
    if not kind:
        raise RuntimeError(f'could not read the TPU kind: {out.stderr[-400:]}')
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(kind + chr(10))
    log('janestreet_device_kind', device_kind=kind)
    return kind


def fetch_calibration(name, kind=None):
    """The calibration JSON of this host's chip kind, fetched on every (re)start, so envsjs's upload takes effect at
    the next restart. A rule's R^2 differs between chip kinds, so a v5p farm must never read the v6e calibration."""
    w, p = S.window(name), window_paths(name)
    tmp = p['calibration'].with_suffix('.tmp')
    r = gcloud('cp', f"{S.BUCKET}/{S.calibration_object(name, kind)}", str(tmp))
    if r.returncode:
        return None
    data = json.loads(tmp.read_text())
    if (data.get('first'), data.get('last')) != (w['first'], w['last']) or not data.get('r2_base') \
            or data.get('r2_noadapt') is None:
        raise RuntimeError(f'calibration for {name} does not cover {w["first"]}-{w["last"]} or lacks r2_base/r2_noadapt')
    if kind and data.get('device_kind') != kind:
        raise RuntimeError(f'calibration for {name} was made on {data.get("device_kind")!r}, this host is {kind!r}')
    tmp.replace(p['calibration'])
    return p['calibration']


def venv():
    identity = json.dumps([S.VENV_PYTHON, *S.PACKAGES])
    path = S.STATE / ('venv-' + hashlib.sha256(identity.encode()).hexdigest()[:8])
    python = path / 'bin/python'
    marker = path / '.complete'
    if not (marker.is_file() and marker.read_text() == identity):
        env = dict(os.environ)
        env.pop('UV_VENV_CLEAR', None)
        subprocess.run(['uv', 'venv', '--allow-existing', '--python', S.VENV_PYTHON, str(path)], check=True, env=env)
        subprocess.run(['uv', 'pip', 'install', '--python', str(python), *S.PACKAGES, '-f', S.LIBTPU_INDEX],
                       check=True, env=env)
        marker.write_text(identity)
    check = ("import sys, jax, jaxlib, numpy; "
             f"assert sys.version_info[:2] == {tuple(map(int, S.VENV_PYTHON.split('.')))!r}, sys.version; "
             f"assert jax.__version__ == jaxlib.__version__ == {S.JAX_VERSION!r}, jax.__version__; "
             "assert numpy.__version__ == '2.2.6', numpy.__version__")
    subprocess.run([str(python), '-c', check], check=True, env=chip_env(0) | {'JAX_PLATFORMS': 'cpu'})
    return python


def worker_command(python, chip, name):
    p = window_paths(name)
    return [str(python), str(S.EVALUATOR / 'scripts/worker_service.py'), '--data', str(p['days']),
            '--normalization', str(p['normalization']), '--ckpt', str(p['ckpt']), '--pattern', p['pattern'],
            '--checkpoint', p['checkpoint'], '--first', str(p['first']), '--last', str(p['last']),
            '--capacity', str(S.CAPACITY), '--secret', str(S.SECRET), '--pass-cap', str(S.PASS_CAP),
            '--wall-limit-s', str(p['wall_limit_s']), '--source-cap', str(S.SOURCE_CAP),
            '--calibration', str(p['calibration']), '--socket', str(S.socket_path(chip))] \
        + (['--stream-days'] if p['stream_days'] else [])


class Worker:
    def __init__(self, python, chip, name):
        self.python, self.chip, self.name = python, chip, name
        self.process = None
        self.failures = 0
        self.next_start = 0.0

    def clear(self):
        S.ready_path(self.chip).unlink(missing_ok=True)

    def start(self):
        self.clear()
        kind = device_kind(self.python)
        if fetch_calibration(self.name, kind) is None:
            log('janestreet_calibration_missing', chip=self.chip, window=self.name, device_kind=kind,
                uri=f"{S.BUCKET}/{S.calibration_object(self.name, kind)}")
            self.next_start = time.monotonic() + 300
            return
        logfile = S.STATE / 'run' / f'chip{self.chip}.log'
        self.process = subprocess.Popen(worker_command(self.python, self.chip, self.name), env=chip_env(self.chip),
                                        cwd=str(S.EVALUATOR), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        text=True)
        self.started = time.monotonic()
        log('janestreet_worker_started', chip=self.chip, window=self.name, pid=self.process.pid)
        threading.Thread(target=self.pump, args=(self.process, logfile), daemon=True).start()

    def pump(self, process, logfile):
        with logfile.open('a') as out:
            for line in process.stdout:
                out.write(line)
                out.flush()
                if line.startswith('READY '):
                    ready = dict(json.loads(line[6:]), chip=self.chip, window=self.name, pid=process.pid,
                                 calibration_sha256=hashlib.sha256(window_paths(self.name)['calibration'].read_bytes()).hexdigest(),
                                 family_sha256=S.family_sha256())
                    tmp = S.ready_path(self.chip).with_suffix('.tmp')
                    tmp.write_text(json.dumps(ready))
                    tmp.replace(S.ready_path(self.chip))
                    self.failures = 0
                    log('janestreet_worker_ready', chip=self.chip, window=self.name,
                        startup_s=round(ready.get('startup_s', 0), 1), device_kind=ready.get('device_kind'))

    def poll(self):
        now = time.monotonic()
        if self.process is None:
            if now >= self.next_start:
                self.start()
            return
        code = self.process.poll()
        if code is None:
            return
        self.clear()
        self.failures += 1
        delay = min(300, 10 * 2 ** min(self.failures - 1, 5))
        log('janestreet_worker_exited', chip=self.chip, window=self.name, code=code, restart_in_s=delay)
        self.process = None
        self.next_start = now + delay

    def stop(self):
        self.clear()
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.process.kill()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--dry-run', action='store_true', help='print the per-chip commands and envs only')
    args = parser.parse_args(argv)
    if args.dry_run:
        for chip, name in enumerate(S.CHIP_WINDOWS):
            env = chip_env(chip)
            print(json.dumps(dict(chip=chip, window=name, command=worker_command('PYTHON', chip, name),
                                  env={k: env[k] for k in env if k.startswith(('TPU_', 'ALLOW_'))})))
        return 0
    (S.STATE / 'run').mkdir(parents=True, exist_ok=True)
    for chip in range(len(S.CHIP_WINDOWS)):
        S.ready_path(chip).unlink(missing_ok=True)
    if shutil.which('gcloud') is None:
        raise SystemExit('janestreet supervisor needs gcloud on PATH')
    python = venv()
    for name in sorted(set(S.CHIP_WINDOWS)):
        stage(name)
    workers = [Worker(python, chip, name) for chip, name in enumerate(S.CHIP_WINDOWS)]
    log('janestreet_supervisor_running', chips=list(S.CHIP_WINDOWS), family_sha256=S.family_sha256())
    try:
        while True:
            for worker in workers:
                worker.poll()
            time.sleep(2)
    finally:
        for worker in workers:
            worker.stop()


if __name__ == '__main__':
    sys.exit(main())
