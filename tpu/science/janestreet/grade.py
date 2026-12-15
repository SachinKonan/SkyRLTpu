"""Jane Street candidate grading as a Ray task (grading family ``janestreet``): route one candidate to a TPU worker.

The CPU families admit a grade to pinned host cores and run it in a sandbox unit. This family's sandbox and chip
already exist: ``supervise.py`` keeps one persistent ``worker_service.py`` per chip. A grade takes the host's
``grading_janestreet`` Ray token (4 per host = one per chip), then an exclusive flock on one ready chip of the
requested window, sends the source as one NDJSON request over that chip's Unix socket and returns the worker's
verdict. The worker itself runs the candidate in a CPU-only child with opaque handles (jsonline/child.py).

Candidate failures (runtime_error, timeout, invalid_output, resource_exceeded, ...) come back as results with reward
0. Infrastructure (no ready worker before the admission deadline, socket errors, a worker that died mid-grade, the
evaluator's own exceptions) raises GradingInfrastructureFailure so the transport regrades elsewhere and never
scores it.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import socket
import time
from pathlib import Path

from . import settings as S
from .evaluator.jsonline.feedback import digest                 # numpy only
from .evaluator.jsonline.wire_unix import WorkerUnavailable, exchange

try:
    from tpu.science.math_grade import GradingInfrastructureFailure
except Exception:                                  # tests without the grading package
    class GradingInfrastructureFailure(RuntimeError):
        pass

INFRA_STATUSES = ('evaluator_error', 'bad_request', 'infra_error')
# Candidate verdicts the evaluator returns (reward 0 for all but ok). Any other non-infrastructure status is also a
# reward-0 candidate failure, so a new evaluator status can never be regraded in a loop.
CANDIDATE_STATUSES = ('ok', 'runtime_error', 'compile_error', 'invalid_output', 'resource_exceeded', 'timeout',
                      'child_died', 'verify_failed', 'nondeterministic')
SUMMARY_KEYS = ('status', 'days', 'weighted_r2', 'reward', 'u', 'passes', 'drift', 'wall_s', 'grade_wall_s',
                'rpc_s', 'candidate_python_and_rpc_s', 'failure')


def calibration_of(name):
    path = S.staged(name) / 'calibration.json'
    data = json.loads(path.read_text())
    return dict(r2_base=data['r2_base'], r2_noadapt=data['r2_noadapt'],
                first=data['first'], last=data['last'], pass_cap=data.get('pass_cap'),
                device_kind=data.get('device_kind'), jax_version=data.get('jax_version'),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def acquire(name, deadline):
    """(chip, lock file, ready record) of a ready worker of window ``name``; waits until ``deadline`` (monotonic)."""
    chips = [chip for chip, window in enumerate(S.CHIP_WINDOWS) if window == name]
    if not chips:
        raise GradingInfrastructureFailure(f'this host serves no janestreet {name!r} window ({S.CHIP_WINDOWS})')
    while True:
        for chip in chips:
            ready = S.ready_path(chip)
            if not ready.is_file() or not S.socket_path(chip).exists():
                continue
            lock = open(S.lock_path(chip), 'a')
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                lock.close()
                continue
            try:
                record = json.loads(ready.read_text())
            except (OSError, ValueError):
                lock.close()
                continue
            return chip, lock, record
        if time.monotonic() >= deadline:
            raise GradingInfrastructureFailure(f'admission timed out: no ready janestreet {name} worker on '
                                               f'{socket.gethostname()}')
        time.sleep(0.5)


def grade_janestreet_admitted(spec, families=None, root=None):
    """spec: source, window (an episode name of settings.PRACTICE), request_id, admission_timeout_s, family_sha256."""
    name = spec.get('window') or ''
    S.window(name)
    wanted = spec.get('family_sha256')
    if wanted and wanted != S.family_sha256():
        raise GradingInfrastructureFailure(f'janestreet family hash mismatch: request {wanted[:16]}, '
                                           f'host {S.family_sha256()[:16]}')
    queued = time.monotonic()
    chip, lock, ready = acquire(name, queued + int(spec.get('admission_timeout_s') or 1800))
    waited = time.monotonic() - queued
    try:
        started = time.monotonic()
        request = dict(request_id=spec.get('request_id') or '', source=spec['source'], label=spec.get('label', ''))
        if spec.get('diagnostics'):
            # v4 validation grade: the worker also forecasts each day with the pre-update weights and yesterday
            # with the post-update weights (two forwards per network per morning, not charged to the rule).
            request['diagnostics'] = True
        try:
            response = exchange(S.socket_path(chip), request, timeout=S.window(name)['wall_limit_s'] + S.GRADE_MARGIN_S)
        except WorkerUnavailable as exc:
            raise GradingInfrastructureFailure(f'janestreet worker on chip {chip} did not answer: {exc}') from exc
        except ValueError as exc:
            raise GradingInfrastructureFailure(f'janestreet worker on chip {chip} sent an unreadable verdict: '
                                               f'{exc}') from exc
        status = response.get('status')
        if status in INFRA_STATUSES or status is None:
            raise GradingInfrastructureFailure(f'janestreet evaluator failure ({status}) on chip {chip}: '
                                               f"{str(response.get('traceback') or response.get('message'))[-800:]}")
        record = response.get('record') or {}
        result = dict(status=status, reward=float(response.get('reward') or 0.0) if status == 'ok' else 0.0,
                      weighted_r2=response.get('weighted_r2'), u=record.get('u'), window=name,
                      # Rule minus baseline on this episode, and the day-sampling s.e. of that difference (per rule).
                      delta_r2=record.get('delta_r2_vs_base'), paired_se=record.get('paired_se'),
                      feedback=response.get('feedback') or '',
                      summary={k: record[k] for k in SUMMARY_KEYS if k in record},
                      daily_r2=[d.get('weighted_r2') for d in record.get('daily') or []],
                      # Per-day terms of the window score: R^2 = 1 - sum(sse)/sum(energy), so paired s.e. and
                      # sub-window pooling need these, not the per-day ratios. Journal only (not env.py metrics).
                      daily_sse=[d.get('sse') for d in record.get('daily') or []],
                      daily_energy=[d.get('energy') for d in record.get('daily') or []],
                      # v4: the per-day sums feedback.render_v4 needs of this rule and, later, of its parent.
                      digest=digest(record),
                      stdout_tail=(record.get('stdout_tail') or '')[-2000:] if isinstance(record.get('stdout_tail'), str) else '',
                      calibration=calibration_of(name))
        result['metrics'] = dict(host=socket.gethostname(), chip=chip, window=name, contract=S.CONTRACT,
                                 admission_wait_seconds=round(waited, 3),
                                 grade_seconds=round(time.monotonic() - started, 3),
                                 worker_graded=response.get('graded'), device_kind=ready.get('device_kind'),
                                 jax_version=ready.get('jax_version'), checkpoint=ready.get('checkpoint'),
                                 first=ready.get('first'), last=ready.get('last'),
                                 calibration_sha256=ready.get('calibration_sha256'),
                                 family_sha256=S.family_sha256(), ray_executor=True)
        try:
            import ray
            if ray.is_initialized():
                result['metrics']['ray_node_id'] = ray.get_runtime_context().get_node_id()
        except Exception:
            pass
        return result
    finally:
        lock.close()


def reference_program():
    """Evgenia's rule, the gen-0 parent and the readiness reference."""
    return S.SEED_RULE.read_text()


def check_reference(result, tolerance=S.READINESS_TOLERANCE):
    """None if the seed rule's grade reproduces the calibration's r2_base on this chip, else the problem."""
    if not isinstance(result, dict) or result.get('status') != 'ok':
        return f"seed rule did not grade ok: {str(result)[:300]}"
    calibration = result.get('calibration') or {}
    r2, base = result.get('weighted_r2'), calibration.get('r2_base')
    if r2 is None or base is None:
        return 'seed rule grade or calibration lacks a weighted R^2'
    device = (result.get('metrics') or {}).get('device_kind')
    if device not in S.DEVICE_KINDS or calibration.get('device_kind') != device:
        # R^2 differs ~8e-7 across chip kinds: the calibration must be made on the grading chip's own kind.
        return (f"chip {device!r} / calibration made on {calibration.get('device_kind')!r}; the chip must be one of "
                f"{list(S.DEVICE_KINDS)} and the calibration must be from that same kind")
    if abs(float(r2) - float(base)) > tolerance:
        return f'seed rule weighted R^2 {r2:.6f} differs from calibration r2_base {base:.6f} by more than {tolerance:g}'
    return None


try:
    import ray
    grade_janestreet = ray.remote(num_cpus=1, memory=1024 ** 3, max_retries=0)(grade_janestreet_admitted)
except ImportError:                                # client-only installs
    grade_janestreet = None
