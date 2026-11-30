"""Kakeya-128 candidate runner: isolated execution, bounded numeric JSON, trusted verification.

A variant of ``math_runner`` for the ``kakeya`` grading family (the math family and its runner
are unchanged). Differences, from the Codex review of the math runner:

- The candidate runs under bubblewrap (``isolation.command``): no network, a fresh /tmp, the
  Python environment read-only, its program and child script read-only at /work, and nothing
  else mounted (no grader code, no home, no saved constructions). Nothing on disk is writable;
  its stdout goes to one capped file the runner opened.
- The result travels back as numeric JSON over an inherited pipe, read with a byte cap and a
  strict loader (finite numbers in lists nested at most 2 deep). The runner never deserializes
  objects from, or imports, anything the candidate wrote.
- The runner (the trusted parent) checks the 128 intercepts and grades them itself: the float64
  validator area, the exact rational recheck and the feedback tables (``kakeya_verify``).

Contract (``request.json`` -> ``result.json``):
  request: program_code, function_name, cpus, eval_timeout_seconds, stdout_limit_bytes,
           memory_gib (kill limit), verify_exact (bool), verify_timeout_seconds, systemd (bool)
  result:  {"status", "phase", "result": [128 floats] | null, "error": str | null,
            "error_kind": str | null, "stdout": str, "verify": {...} | null, "metrics": {...}}
status: ok | runtime_error | timeout | invalid_output | verify_failed | resource_exceeded |
infra_error. ``started.json`` is written before the candidate starts.

``metrics.exit_class`` says how the candidate process ended, independent of the verdict on its
intercepts (EXIT_CLASSES); ``metrics.candidate_seconds`` is its wall time (sandbox start to exit).
"""
import argparse
import json
import math
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import threading
import time

MAX_RESULT_BYTES = 1 << 20
MAX_RESULT_ITEMS = 1 << 16
MAX_DEPTH = 2
OUTPUT_LIMIT_BYTES = 16 << 20
ERROR_CHARS = 2000

CHILD = r'''
import json, os, sys, traceback
import importlib.util as _il

_channel = os.fdopen(int(sys.argv[1]), "w")


class _OutputError(Exception):
    pass


def _numeric(value, depth=0):
    if depth > 2:
        raise _OutputError("result nests deeper than 2 levels")
    tolist = getattr(value, "tolist", None)
    if callable(tolist) and type(value).__module__.startswith("numpy"):
        value = tolist()
    if isinstance(value, bool) or value is None:
        raise _OutputError("result must contain only numbers")
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, (list, tuple)):
        return [_numeric(v, depth + 1) for v in value]
    raise _OutputError("result must be a list of numbers, got " + type(value).__name__)


try:
    _spec = _il.spec_from_file_location("program", "/work/program.py")
    _program = _il.module_from_spec(_spec)
    sys.modules["program"] = _program
    _spec.loader.exec_module(_program)
    _value = getattr(_program, "__FUNCTION_NAME__")()
    try:
        _payload = {"result": _numeric(_value)}
        _text = json.dumps(_payload, allow_nan=False)
    except (_OutputError, ValueError, OverflowError, RecursionError) as e:
        _why = "result contains a non-finite number (NaN or inf)" if "Out of range float" in str(e) else str(e)[:500]
        _text = json.dumps({"error": _why or "result is not finite numeric JSON", "kind": "OutputError"})
except BaseException as e:
    traceback.print_exc()
    _text = json.dumps({"error": (type(e).__name__ + ": " + str(e))[:2000], "kind": type(e).__name__})
try:
    sys.stdout.flush()
except BaseException:
    pass
try:
    import resource as _resource
    _usage = _resource.getrusage(_resource.RUSAGE_SELF)
    _text = _text[:-1] + ', "usage": [%r, %d]}' % (_usage.ru_utime + _usage.ru_stime, _usage.ru_maxrss)
except BaseException:
    pass
_channel.write(_text)
_channel.close()
'''


# How the candidate process ended. 'returned': run() returned a value (whatever the verdict on it);
# 'exception': run() or the module raised; 'bad_result': the value or the result channel was not bounded
# numeric JSON; 'timeout': killed at the budget; 'memory': MemoryError; 'output_limit': stdout file cap;
# 'killed': ended by a signal with no result (e.g. RLIMIT_CPU); 'exit': nonzero exit with no result.
# kakeya_grade adds 'unit_limit' (the unit's memory or lifetime limit), the client 'static_reject'.
EXIT_CLASSES = ('returned', 'exception', 'bad_result', 'timeout', 'memory', 'output_limit', 'killed', 'exit',
                'unit_limit', 'static_reject')


class ResultError(ValueError):
    """The candidate's result channel is not bounded numeric JSON."""


def _reject_constant(name):
    raise ResultError(f'non-finite number {name} in result')


def _check_numbers(value, depth, budget):
    if isinstance(value, bool) or value is None:
        raise ResultError('result must contain only numbers')
    if isinstance(value, int):
        if abs(value) > 1 << 63:
            raise ResultError('integer out of range in result')
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ResultError('non-finite number in result')
        return
    if isinstance(value, list):
        if depth >= MAX_DEPTH:
            raise ResultError(f'result nests deeper than {MAX_DEPTH} levels')
        budget[0] -= len(value)
        if budget[0] < 0:
            raise ResultError(f'result has more than {MAX_RESULT_ITEMS} numbers')
        for item in value:
            _check_numbers(item, depth + 1, budget)
        return
    raise ResultError(f'result must be numbers in lists, got {type(value).__name__}')


def load_result(data):
    """Strictly parse the child's channel: {"result": numbers} or {"error": str, "kind": str}."""
    if len(data) > MAX_RESULT_BYTES:
        raise ResultError(f'result exceeds {MAX_RESULT_BYTES} bytes')
    if not data:
        raise ResultError('no result returned')
    try:
        value = json.loads(data.decode('utf-8'), parse_constant=_reject_constant)
    except ResultError:
        raise
    except (ValueError, RecursionError) as exc:
        raise ResultError(f'result is not valid JSON ({type(exc).__name__})') from None
    if not isinstance(value, dict):
        raise ResultError('result is not a JSON object')
    # Self-reported [cpu seconds, peak RSS KiB]: shown in the resource line only, never scored.
    usage = value.pop('usage', None)
    if not (isinstance(usage, list) and len(usage) == 2
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in usage)):
        usage = None
    if set(value) == {'result'}:
        _check_numbers(value['result'], 0, [MAX_RESULT_ITEMS])
        return dict(result=value['result'], usage=usage)
    if set(value) <= {'error', 'kind'} and isinstance(value.get('error'), str) and isinstance(value.get('kind', ''), str):
        return dict(error=value['error'][:ERROR_CHARS], kind=value.get('kind', '')[:64], usage=usage)
    raise ResultError('result object has unexpected keys')


def tail(path, limit):
    try:
        with open(path, 'rb') as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - limit))
            return handle.read().decode(errors='replace')
    except OSError:
        return ''


def candidate_mounts(python):
    """Read-only mounts for the candidate's interpreter: its prefixes, plus any package that resolves
    outside them (an environment whose site-packages link into a shared store)."""
    from .isolation import python_mounts
    mounts = python_mounts(python)
    roots = [Path(p).resolve() for p, _ in mounts]
    probe = subprocess.check_output([str(python), '-I', '-c', (
        'import json, os, importlib.util as u\n'
        'out = []\n'
        'for name in ("numpy", "scipy"):\n'
        '    spec = u.find_spec(name)\n'
        '    if spec and spec.origin:\n'
        '        out.append(os.path.dirname(os.path.dirname(os.path.realpath(spec.origin))))\n'
        'print(json.dumps(out))')], text=True)
    for site in json.loads(probe):
        site = Path(site)
        if not any(site == root or root in site.parents for root in roots):
            mounts.append((site, site))
            roots.append(site)
    return mounts


def _drain(fd, sink):
    """Read the result channel to EOF, keeping at most MAX_RESULT_BYTES + 1 bytes."""
    while True:
        try:
            chunk = os.read(fd, 65536)
        except OSError:
            break
        if not chunk:
            break
        if len(sink[0]) <= MAX_RESULT_BYTES:
            sink[0] += chunk[:MAX_RESULT_BYTES + 1 - len(sink[0])]
    os.close(fd)


def run_candidate(request, work):
    """Run the candidate once in the sandbox; return (status, payload | None, error, kind, stdout, metrics)."""
    from .isolation import command
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    program, child = work / 'program.py', work / 'child.py'
    program.write_text(request['program_code'])
    child.write_text(CHILD.replace('__FUNCTION_NAME__', request['function_name']))
    stdout_path = work / 'candidate.stdout'
    cpus = [int(c) for c in request['cpus']]
    timeout = float(request['eval_timeout_seconds'])
    limit = int(request.get('stdout_limit_bytes') or 16384)
    file_limit = int(request.get('output_limit_bytes') or OUTPUT_LIMIT_BYTES)
    memory = int(request.get('memory_gib') or 4) * 1024 ** 3
    threads = str(max(1, len(cpus)))
    python = Path(sys.executable)
    mounts = candidate_mounts(python) + [(program, '/work/program.py'), (child, '/work/child.py')]
    read_fd, write_fd = os.pipe()
    argv = command([str(python), '-I', '-B', '/work/child.py', str(write_fd)], readonly=mounts, env={
        'OPENBLAS_NUM_THREADS': threads, 'OMP_NUM_THREADS': threads, 'MKL_NUM_THREADS': threads,
        'NUMEXPR_NUM_THREADS': threads, 'VECLIB_MAXIMUM_THREADS': threads, 'BLIS_NUM_THREADS': threads,
        'PYTHONHASHSEED': '0'})
    # Everything set up, make the sandbox root (and so /work) read-only: /tmp stays a private tmpfs.
    split = argv.index('--chdir')
    argv[split:split] = ['--remount-ro', '/']

    def constrain():
        if cpus and hasattr(os, 'sched_setaffinity'):
            try:
                os.sched_setaffinity(0, set(cpus))
            except OSError:
                pass
        resource.setrlimit(resource.RLIMIT_FSIZE, (file_limit, file_limit))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))
        resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
        cpu_seconds = int(timeout * max(1, len(cpus))) + 10
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))

    sink = [b'']
    started = time.monotonic()
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    timed_out = False
    with stdout_path.open('wb') as out:
        try:
            process = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                       start_new_session=True, preexec_fn=constrain, pass_fds=(write_fd,),
                                       env={'PATH': '/usr/bin:/bin'}, cwd=str(work))
        finally:
            os.close(write_fd)
        reader = threading.Thread(target=_drain, args=(read_fd, sink), daemon=True)
        reader.start()
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except OSError:
                pass
            code = process.wait()
        reader.join(timeout=5)
    elapsed = time.monotonic() - started
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    metrics = dict(candidate_seconds=elapsed, candidate_cpu_seconds=(after.ru_utime + after.ru_stime)
                   - (before.ru_utime + before.ru_stime), candidate_peak_rss_bytes=after.ru_maxrss * 1024,
                   candidate_exit_code=code, isolation='bwrap')
    stdout = tail(stdout_path, limit)
    if timed_out:
        metrics['exit_class'] = 'timeout'
        return 'timeout', None, f'killed at {timeout:.0f} s with no intercepts returned', 'Timeout', stdout, metrics
    if stdout_path.stat().st_size >= file_limit:
        metrics['exit_class'] = 'output_limit'
        return 'resource_exceeded', None, f'program output exceeded {file_limit} bytes', 'OutputLimit', stdout, metrics
    try:
        payload = load_result(sink[0])
    except ResultError as exc:
        if not sink[0] and code:
            if code < 0:
                metrics['exit_class'] = 'killed'
                return ('resource_exceeded' if code == -signal.SIGKILL else 'runtime_error', None,
                        f'process killed by signal {-code}', 'Signal', stdout, metrics)
            metrics['exit_class'] = 'exit'
            return 'runtime_error', None, f'process exited with code {code}', 'ExitCode', stdout, metrics
        metrics['exit_class'] = 'bad_result'
        return 'invalid_output', None, str(exc), 'ResultError', stdout, metrics
    if payload.get('usage'):
        metrics.update(candidate_cpu_seconds=float(payload['usage'][0]),
                       candidate_peak_rss_bytes=int(payload['usage'][1]) * 1024, usage_self_reported=True)
    if 'error' in payload:
        kind = payload['kind']
        status = ('resource_exceeded' if kind == 'MemoryError' else
                  'invalid_output' if kind == 'OutputError' else 'runtime_error')
        metrics['exit_class'] = {'MemoryError': 'memory', 'OutputError': 'bad_result'}.get(kind, 'exception')
        return status, None, payload['error'], kind, stdout, metrics
    metrics['exit_class'] = 'returned'
    return 'ok', payload['result'], None, None, stdout, metrics


def grade(request, work):
    """Run, check and verify one candidate (the trusted parent's whole job)."""
    from . import kakeya_verify as kv
    status, value, error, kind, stdout, metrics = run_candidate(request, work)
    out = dict(status=status, phase='run', result=None, error=error, error_kind=kind, stdout=stdout,
               verify=None, metrics=metrics)
    if status != 'ok':
        return out
    values, problem = kv.check_intercepts(value)
    if problem:
        return dict(out, status='invalid_output', phase='verify', error=problem, error_kind='OutputCheck')
    out.update(result=values, phase='verify')
    deadline = time.monotonic() + float(request.get('verify_timeout_seconds') or 60)
    try:
        verified = kv.verify(values, exact=bool(request.get('verify_exact', True)), deadline=deadline)
    except TimeoutError:
        return dict(out, status='verify_failed', error='exact rational recheck exceeded its time budget',
                    error_kind='ExactTimeout')
    except Exception as exc:  # the trusted validator failing is a grader fault, not a grade
        return dict(out, status='infra_error', error=f'validator failed: {type(exc).__name__}: {exc}'[:600],
                    error_kind='Validator')
    out['verify'] = verified
    if verified.get('exact_ok') is False:
        return dict(out, status='verify_failed', error_kind='ExactMismatch', error=(
            f"float64 area {verified['area']:.12g} and exact area {verified['exact_area']:.12g} differ by "
            f"{verified['exact_diff']:.2g} > {kv.TIE:g}"))
    out.update(phase='aggregate')
    return out


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--request', required=True)
    parser.add_argument('--result', required=True)
    parser.add_argument('--owner-pid', type=int)
    parser.add_argument('--owner-start')
    args = parser.parse_args(argv)
    if args.owner_pid is not None and args.owner_start:
        from tpu.science.worker import watch_owner
        watch_owner(args.owner_pid, args.owner_start)
    request = json.loads(Path(args.request).read_text())
    work = Path(args.result).parent
    work.mkdir(parents=True, exist_ok=True)
    import shutil
    if shutil.which('bwrap', path='/usr/bin:/bin') is None:
        # A host without the sandbox cannot grade: exit before the start marker, so the grade is an
        # infrastructure failure (retried elsewhere), never the candidate's.
        print('kakeya_runner: bubblewrap (bwrap) is not installed on this host', file=sys.stderr)
        return 3
    (work / 'started.json').write_text(json.dumps(dict(pid=os.getpid(), time=time.time())))
    memory_group = None
    extra = dict(cpu_affinity=sorted(os.sched_getaffinity(0)), cpus=list(request['cpus']))
    if request.get('systemd', True):
        from tpu.science.cgroup_limits import envelope, metrics as cgroup_metrics
        memory_group, limit = envelope(int(request.get('memory_gib') or 4))
        extra['hard_memory_bytes'] = limit
    started = time.monotonic()
    try:
        payload = grade(request, work / 'candidate')
    except Exception as exc:  # the trusted runner failing (sandbox setup, I/O) is a grader fault, not a grade
        import traceback
        payload = dict(status='infra_error', phase='run', result=None, stdout='', verify=None, metrics={},
                       error=f'kakeya runner failed: {type(exc).__name__}: {exc}'[:600], error_kind='Runner',
                       traceback=traceback.format_exc()[-2000:])
    payload['metrics'].update(extra, worker_seconds=time.monotonic() - started)
    if memory_group is not None:
        payload['metrics']['allocation_memory'] = cgroup_metrics(memory_group)
    Path(args.result).write_text(json.dumps(payload, allow_nan=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
