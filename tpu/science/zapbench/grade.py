"""ZAPBench candidate grading as a Ray task (grading family ``zapbench``): one grade = one child process on one chip.

The task takes the host's ``grading_zapbench`` Ray token (one per chip), an exclusive flock on a free chip, makes sure
the pinned jax venv and the data files exist (built once per host, under locks; data.py), and runs
``python -m tpu.science.zapbench.child`` in that venv with the single-chip TPU environment and a hard deadline. The
child gets the INPUTS only and writes its predictions to a file; this task (the parent) scores them against the
targets, which never enter the candidate's process: the MAE of frames 1/4/8/16/32 ahead (frame 32 is the score), each
the mean over windows and neurons per condition, then averaged over the 8 conditions (ZAPBench's grand average), in
float64.

Candidate failures (invalid, compile_error, runtime_error, invalid_output, nan, timeout, resource_exceeded,
child_died) come back as results; the client scores them 0. Infrastructure failures (no free chip before the
admission deadline, venv or data build failure, a chip that is not a v6e, the harness's own exceptions) raise
GradingInfrastructureFailure so the transport regrades elsewhere.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import socket
import subprocess
import time
import uuid
from pathlib import Path

from . import data as D
from . import settings as S

try:
    from tpu.science.math_grade import GradingInfrastructureFailure
except Exception:                                  # tests without the grading package
    class GradingInfrastructureFailure(RuntimeError):
        pass

CANDIDATE_STATUSES = ('ok', 'invalid', 'compile_error', 'runtime_error', 'invalid_output', 'nan', 'timeout',
                      'resource_exceeded', 'child_died')
SINGLE_CHIP_UNSET = ('CLOUD_TPU_TASK_ID', 'TPU_PROCESS_ADDRESSES', 'JAX_COORDINATOR_ADDRESS', 'TPU_PROCESS_PORT',
                     'TPU_WORKER_ID', 'TPU_WORKER_HOSTNAMES', 'TPU_ACCELERATOR_TYPE', 'TPU_TOPOLOGY',
                     'TPU_TOPOLOGY_WRAP', 'TPU_TOPOLOGY_ALT', 'MEGASCALE_COORDINATOR_ADDRESS',
                     'JAX_COMPILATION_CACHE_DIR', 'JAX_PLATFORMS')
OOM_MARKERS = ('RESOURCE_EXHAUSTED', 'Out of memory', 'out of memory', 'MemoryError')


def prebuilt_venv():
    """A prebuilt venv named by ZAPBENCH_VENV (farm image, e.g. ~/zapbench-farm-venv), if its pinned versions match
    VENV_PACKAGES (checked once per host, cached in STATE); else None."""
    path = os.environ.get('ZAPBENCH_VENV')
    if not path:
        return None
    python = Path(os.path.expanduser(path)) / 'bin' / 'python'
    if not python.is_file():
        return None
    want = {p.split('==')[0].split('[')[0]: p.split('==')[1] for p in S.VENV_PACKAGES}
    probe = ('import importlib.metadata as m, json; print(json.dumps({k: m.version(k) for k in %r}))'
             % sorted(want))
    try:
        got = json.loads(subprocess.run([str(python), '-c', probe], check=True, capture_output=True, text=True,
                                        timeout=120).stdout)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError, ValueError):
        return None
    return python if got == want else None   # probed on every grade (~2 s): an in-place change is caught


def ensure_venv():
    """Python of the pinned zapbench venv: a matching prebuilt one (ZAPBENCH_VENV), else built once per host (flock;
    ~5 min with uv)."""
    pre = prebuilt_venv()
    if pre is not None:
        return pre
    path = S.venv_dir()
    python = path / 'bin' / 'python'
    if (path / '.complete').is_file() and python.is_file():
        return python
    S.STATE.mkdir(parents=True, exist_ok=True)
    with open(S.STATE / 'venv.lock', 'a') as lock:
        deadline = time.monotonic() + 2400
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() > deadline:
                    raise GradingInfrastructureFailure('zapbench venv build lock held for over 40 min')
                time.sleep(2)
        if (path / '.complete').is_file() and python.is_file():
            return python
        for stale in path.parent.glob(path.name + '.tmp-*'):     # left by builders killed mid-install
            subprocess.run(['rm', '-rf', str(stale)], check=False)
        # Build into a fresh temp dir and rename it into place, so a builder killed mid-install (Ray cancel) never
        # leaves a half-built venv at the final path.
        tmp = path.with_name(path.name + f'.tmp-{os.getpid()}-{uuid.uuid4().hex[:6]}')
        tpython = tmp / 'bin' / 'python'
        env = dict(os.environ, UV_CACHE_DIR=str(S.STATE / 'uv-cache'))
        uv = 'uv'
        for cand in (os.path.expanduser('~/.local/bin/uv'), '/usr/local/bin/uv'):
            if os.path.exists(cand):
                uv = cand
        try:
            subprocess.run([uv, 'venv', '--python', S.VENV_PYTHON, str(tmp)], check=True, env=env,
                           capture_output=True, timeout=900)
            subprocess.run([uv, 'pip', 'install', '--python', str(tpython), *S.VENV_PACKAGES, '-f', S.LIBTPU_INDEX],
                           check=True, env=env, capture_output=True, timeout=1800)
            subprocess.run([str(tpython), '-c', 'import jax, flax, optax, numpy'], check=True, env=env,
                           capture_output=True, timeout=300)
            (tmp / '.complete').write_text(json.dumps(dict(packages=S.VENV_PACKAGES, built=time.time())))
            subprocess.run(['rm', '-rf', str(path)], check=False)
            os.rename(tmp, path)
            subprocess.run([str(python), '-c', 'import jax, flax, optax, numpy'], check=True, env=env,
                           capture_output=True, timeout=300)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as exc:
            err = getattr(exc, 'stderr', b'') or b''
            raise GradingInfrastructureFailure(f'zapbench venv build failed: {exc}: {err[-800:]!r}') from exc
        finally:
            subprocess.run(['rm', '-rf', str(S.STATE / 'uv-cache'), str(tmp)], check=False)
        return python


def acquire(chips, deadline):
    """(chip, open lock file) of a free chip; waits until ``deadline`` (monotonic)."""
    (S.STATE / 'run').mkdir(parents=True, exist_ok=True)
    while True:
        for chip in range(chips):
            lock = open(S.lock_path(chip), 'a')
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return chip, lock
            except BlockingIOError:
                lock.close()
        if time.monotonic() >= deadline:
            raise GradingInfrastructureFailure(f'admission timed out: no free zapbench chip on {socket.gethostname()}')
        time.sleep(0.5)


def chip_env(chip, root):
    env = {k: v for k, v in os.environ.items() if k not in SINGLE_CHIP_UNSET}
    env.update(TPU_VISIBLE_CHIPS=str(chip), TPU_PROCESS_BOUNDS='1,1,1', TPU_CHIPS_PER_PROCESS_BOUNDS='1,1,1',
               ALLOW_MULTIPLE_LIBTPU_LOAD='true', PYTHONPATH=str(root), PYTHONDONTWRITEBYTECODE='1')
    return env


def tail(path, n=1500):
    """Last n characters of a file, read with a bounded seek."""
    try:
        with open(path, 'rb') as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 4 * n))
            return f.read().decode(errors='replace')[-n:]
    except OSError:
        return ''


def prune_logs(logs, keep=500):
    def mtime(p):
        try:
            return p.stat().st_mtime
        except OSError:            # pruned by another chip's grade meanwhile
            return 0.0
    files = sorted(logs.glob('*.log'), key=mtime)
    for p in files[:-keep]:
        try:
            p.unlink()
        except OSError:
            pass


def run_child(python, chip, root, spec, request_id, lock=None):
    """The child's result dict (candidate verdict), or raise GradingInfrastructureFailure."""
    run = S.STATE / 'run'
    logs = S.STATE / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    tag = f"{time.strftime('%Y%m%dT%H%M%S')}-{(request_id or uuid.uuid4().hex)[:16]}-c{chip}"
    spec_path, out_path, log_path = run / f'{tag}.spec.json', run / f'{tag}.out.json', logs / f'{tag}.log'
    phase_path = run / f'{tag}.out.json.phase'
    prune_logs(logs)
    spec_path.write_text(json.dumps(spec))
    cmd = [str(python), '-m', 'tpu.science.zapbench.child', str(spec_path), str(out_path)]
    mine = S.chip_cpus(chip)
    if mine:
        cmd = ['taskset', '-c', ','.join(map(str, mine))] + cmd
    deadline = S.deadline_s()
    killed = False
    with open(log_path, 'w') as logf:
        # The child inherits the chip's flock fd, so the chip stays locked until the child itself exits, even if this
        # Ray worker is killed (cancel) first; the child also dies with its parent (PR_SET_PDEATHSIG in child.py).
        proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=chip_env(chip, root), cwd=str(run),
                                start_new_session=True, pass_fds=(lock.fileno(),) if lock else ())
        try:
            rc = proc.wait(timeout=deadline)
        except subprocess.TimeoutExpired:
            killed = True
            os.killpg(proc.pid, 9)
            rc = proc.wait()
        finally:
            if proc.poll() is None:        # any other exit path (e.g. the Ray worker interrupted): never leave it
                try:
                    os.killpg(proc.pid, 9)
                except OSError:
                    pass
                proc.wait()
    try:
        if out_path.is_file():
            res = json.loads(out_path.read_text())
            res['pred_path'] = str(out_path) + '.pred.npy'
            if res.get('status') == 'evaluator_error':
                raise GradingInfrastructureFailure(f"zapbench harness failed on chip {chip}: {res.get('message')} "
                                                   f"{res.get('traceback', '')[-600:]}")
            return res
        last = tail(log_path)
        phase = phase_path.read_text().strip() if phase_path.is_file() else ''
        if phase in ('', 'preflight'):
            # Died (or was killed) before any candidate code ran: the venv, TPU or environment is broken, not the
            # program (Fable review 12-22: checked before the watchdog branch).
            raise GradingInfrastructureFailure(f'zapbench child died before the candidate ran (code {rc}, '
                                               f'killed={killed}): {last[-600:]}')
        if killed:
            return dict(status='timeout', phase='watchdog', message=f'killed after {deadline:.0f}s (hard limit)')
        if any(m in last for m in OOM_MARKERS):
            return dict(status='resource_exceeded', phase=phase,
                        message=f'grader child exited with code {rc} (memory): {last[-400:]}')
        if rc in (-9, 137):
            # SIGKILL from outside with no out-of-memory message (host OOM killer under other families' load, an
            # operator): not attributable to the program -> regrade elsewhere (bounded by max_infra_retries).
            raise GradingInfrastructureFailure(f'zapbench child was killed externally (code {rc}) on chip {chip}: '
                                               f'{last[-400:]}')
        return dict(status='child_died', phase=phase, message=f'grader child exited with code {rc}: {last[-400:]}')
    finally:
        for p in (spec_path, out_path, phase_path):   # predictions are removed by the caller after scoring
            try:
                p.unlink()
            except OSError:
                pass


def probe_chip(python, chip, root):
    """Trusted ~30 s check of a chip (TPU init, v6e check, a small jit) after a candidate failed in a way a bad chip
    could cause; raises GradingInfrastructureFailure if the chip itself is unhealthy."""
    cmd = [str(python), '-m', 'tpu.science.zapbench.child', '--probe']
    try:
        p = subprocess.run(cmd, env=chip_env(chip, root), cwd=str(S.STATE / 'run'), capture_output=True, text=True,
                           timeout=600, start_new_session=True)
        ok = p.returncode == 0 and 'PROBE_OK' in p.stdout
    except subprocess.TimeoutExpired:
        ok, p = False, None
    if not ok:
        raise GradingInfrastructureFailure(f'zapbench chip {chip} failed its health probe after a candidate failure: '
                                           f"{(p.stdout + p.stderr)[-600:] if p else 'timeout'}")


def sweep_stale(max_age_s=3600):
    """Remove prediction files a crashed grade left behind (each ~1.2 GB)."""
    now = time.time()
    for p in (S.STATE / 'run').glob('*.pred.npy'):
        try:
            if now - p.stat().st_mtime > max_age_s:
                p.unlink()
        except OSError:
            pass


def head_tail_ratio(per_window, cond, windows=None):
    """Leak guard (a), Fable review 12-22, NOT enabled until the user decides (settings.LEAK_GUARD): the last
    S.H windows of each condition's search block have no later window that holds their targets, so an honest
    program's error is the same on them as on the rest; a stitching program's head error collapses. Returns
    mean error of the head windows / mean error of the tail windows."""
    import numpy as np
    idx = np.arange(len(cond)) if windows is None else np.asarray(windows)
    c = np.asarray(cond)[idx]
    e = np.asarray(per_window, dtype=np.float64)
    head, tail_ = [], []
    for k in np.unique(c):
        ek = e[c == k]
        head.append(ek[:-S.H]) if len(ek) > S.H else None
        tail_.append(ek[-S.H:])
    if not head:
        return None
    return float(np.concatenate(head).mean() / np.concatenate(tail_).mean())


def score(pred_path, targets_dir, windows=None):
    """Per-step MAE dict from the child's predictions (n, len(REPORT_STEPS), F) against the targets (float64)."""
    import numpy as np
    from pathlib import Path as P
    tgt = np.load(P(targets_dir) / 'search_tgt.npy', mmap_mode='r')
    cond = np.load(P(targets_dir) / 'cond.npy')
    idx = np.arange(len(cond)) if windows is None else np.asarray(windows, dtype=np.int64)
    pred = np.load(pred_path, mmap_mode='r')
    if pred.shape != (len(idx),) + tgt.shape[1:]:
        raise ValueError(f'prediction file shape {pred.shape} != {(len(idx),) + tgt.shape[1:]}')
    err = np.empty((len(idx), len(S.REPORT_STEPS)), dtype=np.float64)
    for i0 in range(0, len(idx), 64):          # bounded memory: 64 windows at a time
        sl = slice(i0, i0 + 64)
        err[sl] = np.abs(np.asarray(pred[sl], np.float64) - np.asarray(tgt[idx[sl]], np.float64)).mean(-1)
    c = cond[idx]
    per_cond = np.stack([err[c == k].mean(0) for k in np.unique(c)])      # (conditions, steps)
    out = {f'mae_h{s}': float(per_cond[:, j].mean()) for j, s in enumerate(S.REPORT_STEPS)}
    out['mae_h32_per_cond'] = [round(float(x), 6) for x in per_cond[:, S.REPORT_STEPS.index(S.SCORE_STEP)]]
    out['per_window_h32'] = [round(float(x), 6) for x in err[:, S.REPORT_STEPS.index(S.SCORE_STEP)]]
    return out


def isolated_windows(n_windows=None, targets_dir=None, gap=S.C + S.H + 4):
    """Leak-check subset: per condition, windows at least ``gap`` frames apart, so no window's inputs overlap another
    window's targets (the overlapping-window stitching leak cannot work on this subset)."""
    import numpy as np
    cond = np.load(Path(targets_dir) / 'cond.npy')
    out = []
    for k in np.unique(cond):
        ids = np.flatnonzero(cond == k)
        out += [int(i) for i in ids[::gap]]
    return out


def grade_zapbench_admitted(spec, families=None, root=None):
    """spec: source, request_id, admission_timeout_s, family_sha256, label, mode ('search' | 'isolated')."""
    wanted = spec.get('family_sha256')
    own = S.family_sha256()
    if wanted and wanted != own:
        raise GradingInfrastructureFailure(f'zapbench family hash mismatch: request {wanted[:16]}, host {own[:16]}')
    chips = int(((families or {}).get('zapbench') or {}).get('slots_per_host') or 4)
    if not S.chip_cpus(chips - 1):
        # blockana 12-22: the child's host-side CPU must be a pinned budget the host's CPU families cannot starve.
        raise GradingInfrastructureFailure(f'ZAPBENCH_CPUS is not set (or too small for {chips} chips x '
                                           f'{S.CHIP_CPUS} CPUs) on {socket.gethostname()}')
    root = root or os.environ.get('SCIENCE_WORKER_ROOT') or str(S.HERE.parents[2])
    queued = time.monotonic()
    python = ensure_venv()
    try:
        inputs_dir, targets_dir = D.ensure()
    except Exception as exc:
        raise GradingInfrastructureFailure(f'zapbench data setup failed on {socket.gethostname()}: {exc}') from exc
    mode = spec.get('mode') or 'search'
    windows = isolated_windows(targets_dir=targets_dir) if mode == 'isolated' else None
    chip, lock = acquire(chips, queued + int(spec.get('admission_timeout_s') or 3600))
    sweep_stale()
    waited = time.monotonic() - queued
    pred_path = None
    try:
        started = time.monotonic()
        child_spec = dict(source=spec['source'], inputs_dir=str(inputs_dir), windows=windows)
        result = run_child(python, chip, root, child_spec, spec.get('request_id'), lock)
        pred_path = result.pop('pred_path', None)
        if result.get('status') not in CANDIDATE_STATUSES:
            result = dict(result, status='child_died')
        if result['status'] == 'ok':
            try:
                result.update(score(pred_path, targets_dir, windows))
                import numpy as np
                result['head_tail_ratio'] = head_tail_ratio(result['per_window_h32'],
                                                            np.load(Path(targets_dir) / 'cond.npy'), windows)
            except Exception as exc:          # the child wrote no usable predictions although it said ok
                result = dict(result, status='invalid_output', message=f'prediction file unusable: {exc}'[:600])
        if result['status'] in ('runtime_error', 'child_died', 'resource_exceeded', 'timeout'):
            # Could be the chip, not the program: a trusted probe on the same chip decides (raises if the chip is bad).
            probe_chip(python, chip, root)
        result['mode'] = mode
        if windows is not None:
            result['windows'] = windows
        result['msg'] = result.get('message') or ''
        result['correctness'] = 1.0 if result['status'] == 'ok' else 0.0
        result['metrics'] = dict(host=socket.gethostname(), chip=chip, contract=S.CONTRACT,
                                 admission_wait_seconds=round(waited, 3),
                                 grade_seconds=round(time.monotonic() - started, 3),
                                 family_sha256=own, ray_executor=True,
                                 cpus=len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None)
        try:
            import ray
            if ray.is_initialized():
                result['metrics']['ray_node_id'] = ray.get_runtime_context().get_node_id()
        except Exception:
            pass
        return result
    finally:
        if pred_path:
            try:
                os.unlink(pred_path)
            except OSError:
                pass
        lock.close()


def reference_program():
    """The seed program: the gen-0 parent and the readiness reference."""
    return S.SEED_PROGRAM.read_text()


def check_reference(result):
    """None if the seed program graded ok on a v6e within the stored baseline's tolerance, else the problem.
    Not bitwise: the seed program stops training on the wall clock, so its step count (and score) varies a little."""
    if not isinstance(result, dict) or result.get('status') != 'ok':
        return f'seed program did not grade ok: {str(result)[:300]}'
    if result.get('device_kind') != S.DEVICE_KIND:
        return f"seed program graded on {result.get('device_kind')!r}, not {S.DEVICE_KIND!r}"
    base = json.loads(S.BASELINE.read_text())
    import math
    got = result.get('mae_h32')
    if got is None or not math.isfinite(got):
        return 'seed program result has no finite frame-32 MAE'
    steps = (result.get('program_info') or {}).get('steps')
    if not isinstance(steps, (int, float)) or abs(steps - base['steps']) > S.STEPS_TOLERANCE * base['steps']:
        return (f"seed program ran {steps} training steps; baseline {base['steps']} +-{S.STEPS_TOLERANCE:.0%} "
                f"(a slow or contended host changes scores under the wall-clock budget)")
    if abs(got - base['mae_h32']) > base['tolerance_h32']:
        return (f"seed program frame-32 MAE {got:.5f} differs from the stored baseline {base['mae_h32']:.5f} by more "
                f"than {base['tolerance_h32']} (steps {((result.get('program_info') or {}).get('steps'))}, "
                f"baseline steps {base.get('steps')})")
    return None


try:
    import ray
    grade_zapbench = ray.remote(num_cpus=1, memory=4 * 1024 ** 3, max_retries=0)(grade_zapbench_admitted)
except ImportError:                                # client-only installs
    grade_zapbench = None
