"""The day loop, the metric, and the reward."""
from __future__ import annotations
import math
import time

import numpy as np
import jax
import jax.numpy as jnp

from . import model as a
from . import wire
from .evaluator import ARCHS, CLIP, CandidateProcess, Evaluator
from .server import CandidateError, HandleTable
from .tools_impl import MEMBERS


def _group_drift(params, initial):
    """||theta - theta0|| / ||theta0|| per parameter group, mean over members."""
    def norms(selector):
        num = den = 0.
        for path, leaf in jax.tree_util.tree_flatten_with_path(params)[0]:
            if not selector(path):
                continue
            ref = initial
            for k in path:
                ref = ref[k.key] if hasattr(k, 'key') else ref[k.idx]
            num += float(jnp.sum((leaf - ref) ** 2))
            den += float(jnp.sum(ref ** 2))
        return math.sqrt(num / den) if den else 0.
    def kinds(path, want):
        return any(getattr(k, 'key', None) == want for k in path)
    return {'gru': norms(lambda p: kinds(p, 'layers')),
            'heads': norms(lambda p: kinds(p, 'heads')),
            'out': norms(lambda p: kinds(p, 'out'))}


# Live tool results a rule may pin at once, as a multiple of one params tree. A rule
# needs params, initial, grads, the AdamW moments and its own memory (<= 3x) alive
# together, which is about 10x; this leaves room for that and stops a runaway chain.
HANDLE_BYTE_MULTIPLE = 32


def run_window(store, workers, source=None, secret=0, pass_cap=4.0,
               wall_limit_s=None, python=None, address_space_gib=6,
               check_determinism=True, diagnostics=False):
    """Score one rule (or no adaptation, when `source` is None) over the window."""
    budget = HANDLE_BYTE_MULTIPLE * max(w.param_bytes for w in workers.values())
    handles = HandleTable(byte_budget=budget)
    ev = Evaluator(store, workers, handles, secret, pass_cap, wall_limit_s)
    # Diagnostics: two extra forwards per network per morning, run by the grader and charged to
    # nobody (no passes, no wall time). They read weights and never write them, so the score of a
    # rule is the same with them on or off.
    ev.diagnostics = bool(diagnostics and source is not None)
    diagnostic_seconds = 0.
    clip_counts = (0, 0)
    previous_truth = None
    for w in workers.values():
        w.params = w.initial
        w.released_through = -1
        w.predictions = {}
        w.passes = []
        w.passes_this_morning = 0.
    memory = {arch: {} for arch in workers}
    # Inputs and output of the first morning, replayed at the end to catch a rule
    # that carries hidden state between calls: a pure rule must answer identically.
    first_morning = {}
    child = None
    stdout = ''
    started = time.monotonic()
    ev.started = started
    python_seconds = 0.
    status = 'ok'
    failure = None
    determinism = {}
    daily = []
    sse = energy = 0.
    try:
        if source is not None:
            child = CandidateProcess(source, python=python or __import__('sys').executable,
                                     address_space_gib=address_space_gib)
            message = ev.recv(child, 'module import')
            if message.get('kind') == 'error':
                raise CandidateError('invalid_output',
                                     f"{message.get('type')}: {message.get('message')}",
                                     where='module import')
            for arch, w in workers.items():
                reply = ev.serve(child, {
                    'cmd': 'init_memory', 'params': handles.put('params', w.params),
                    'initial_params': handles.put('params', w.initial, read_only=True)},
                    w)
                memory[arch] = reply['memory']
                _check_memory_size(handles, memory[arch], w, 'init_memory')
                handles.retain(*memory.values())

        for index, day in enumerate(range(store.first, store.last + 1)):
            x, m, y_dev, ymask_dev, w_dev = store.arrays(day)
            before = {}; yesterday_after = {}
            for arch, worker in workers.items():
                if index and source is not None:
                    params_before = worker.params
                    worker.start_morning()
                    previous = day - 1
                    t0 = time.monotonic()
                    reply = ev.serve(child, {
                        'cmd': 'adapt',
                        'params': handles.put('params', worker.params),
                        'initial_params': handles.put('params', worker.initial, read_only=True),
                        'memory': memory[arch],
                        'day': ev._day_payload(previous, worker, worker.predictions[previous]),
                        'key': handles.put('key', worker.day_key(previous))}, worker)
                    python_seconds += time.monotonic() - t0
                    returned = worker.check_params(
                        handles.get(reply['params'], {'params'}).value)
                    if check_determinism and arch not in first_morning:
                        first_morning[arch] = {
                            'day': previous, 'memory': memory[arch],
                            'pred': worker.predictions[previous],
                            'result': returned}
                    worker.params = returned
                    memory[arch] = reply['memory']
                    _check_memory_size(handles, memory[arch], worker, 'adapt')
                    # Everything else this morning made is unreachable now; drop
                    # it so its HBM is freed before the next morning allocates.
                    del reply
                    # The determinism replay re-runs the first morning from its
                    # ORIGINAL memory, so those handles must survive the window.
                    # Without this, any rule keeping persistent optimizer state in
                    # `memory` dies at the end with "unknown or expired handle" --
                    # invisible with the seed rule, whose memory is empty.
                    handles.retain(*memory.values(),
                                   *(s['memory'] for s in first_morning.values()))
                    if ev.diagnostics:
                        t0 = time.monotonic()
                        # Today with the weights from BEFORE this morning's update ...
                        before[arch] = np.asarray(
                            worker.tools.forward(params_before, x, m), np.float32)
                        # ... and yesterday (what the update just learned from) with the weights
                        # AFTER it. x and m of today stay alive in this frame while yesterday
                        # is staged.
                        xp, mp = store.arrays(previous)[:2]
                        yesterday_after[arch] = np.asarray(
                            worker.tools.forward(worker.params, xp, mp), np.float32)
                        del xp, mp, params_before
                        spent = time.monotonic() - t0
                        diagnostic_seconds += spent
                        ev.started += spent          # not the rule's time
                out = np.asarray(worker.tools.forward(worker.params, x, m), np.float32)
                worker.predictions[day] = out
                worker.released_through = day
            pred = np.concatenate(
                [np.clip(workers[arch].predictions[day][..., 0], -CLIP, CLIP)
                 for arch in workers], axis=0).astype(np.float64)
            mean = pred.mean(axis=0)
            y0 = np.asarray(y_dev[..., 0], np.float64)
            rw = np.asarray(w_dev, np.float64)
            err = float(np.sum(rw * (mean - y0) ** 2))
            den = float(np.sum(rw * y0 * y0))
            sse += err; energy += den
            row = {'index': index, 'sse': err, 'energy': den,
                   'weighted_r2': 1 - err / den if den else None,
                   # sum(w f y) and sum(w f^2): enough to score any single multiplier on f.
                   'fy': float(np.sum(rw * mean * y0)), 'ff': float(np.sum(rw * mean * mean)),
                   'prev_target_sd': getattr(store, 'target_sd', {}).get(day - 1)}
            if before:
                def ensemble(parts):
                    return np.concatenate(
                        [np.clip(parts[arch][..., 0], -CLIP, CLIP) for arch in workers],
                        axis=0).astype(np.float64).mean(axis=0)
                row['sse_before_update'] = float(np.sum(rw * (ensemble(before) - y0) ** 2))
                py0, prw = previous_truth
                row['prev_sse_after_update'] = float(
                    np.sum(prw * (ensemble(yesterday_after) - py0) ** 2))
            daily.append(row)
            previous_truth = (y0, rw)
            for worker in workers.values():        # only the last 10 days are reachable
                for old in [d for d in worker.predictions if d < day - 10]:
                    del worker.predictions[old]
        # The determinism replay below re-runs one morning; its clip calls are the grader's.
        clip_counts = (ev.clip_calls, ev.clip_active)
        ev.diagnostics = False
        if child is not None and first_morning and status == 'ok':
            for arch, snapshot in first_morning.items():
                worker = workers[arch]
                worker.start_morning()
                # Replay the first morning AS IT WAS: on that morning only the first day had
                # been released, so tools.history(k) answered None. Left at the window's last
                # day, history() would hand the replay real days the original never saw, and
                # any pure rule that replays the past -- a technique the prompt advertises --
                # would be falsely failed as nondeterministic.
                worker.released_through = snapshot['day']
                reply = ev.serve(child, {
                    'cmd': 'adapt',
                    'params': handles.put('params', worker.initial),
                    'initial_params': handles.put('params', worker.initial, read_only=True),
                    'memory': snapshot['memory'],
                    'day': ev._day_payload(snapshot['day'], worker, snapshot['pred']),
                    'key': handles.put('key', worker.day_key(snapshot['day']))}, worker)
                again = handles.get(reply['params'], {'params'}).value
                difference = float(np.max(
                    np.asarray(worker.tools.max_abs_diff(snapshot['result'], again))))
                worker.passes.pop()      # the replay is the evaluator's cost, not the rule's
                worker.passes_this_morning = 0.
                determinism[arch] = difference
                if difference > 0.:
                    raise CandidateError(
                        'nondeterministic',
                        'replaying one morning with the same inputs gave different '
                        f'parameters (largest difference {difference:.3g}); the rule '
                        'must be a function of what it is given',
                        where=f'adapt, {arch}',
                        hint='remove state kept outside `memory`: module-level '
                             'variables, counters and caches persist between calls, '
                             'and so does the global np.random generator (whether '
                             'unseeded, seeded once at import, or seeded from the '
                             'clock). If you need randomness, seed a fresh '
                             'np.random.default_rng(...) from the day data on '
                             'every call.')
    except CandidateError as exc:
        status = exc.status
        failure = {'status': exc.status, 'message': exc.message,
                   'where': exc.where, 'hint': exc.hint,
                   'share_of_window_done': len(daily) / max(
                       store.last - store.first + 1, 1)}
    except (EOFError, ConnectionError, OSError) as exc:
        # The child died without reporting: most often it was killed by its own
        # resource limits. Its captured output is attached below.
        status = 'child_died'
        failure = {'status': status, 'message': f'{type(exc).__name__}: {exc}',
                   'where': 'candidate process',
                   'share_of_window_done': len(daily) / max(
                       store.last - store.first + 1, 1)}
    finally:
        if child is not None:
            stdout = child.close() or ''

    record = {'status': status, 'failure': failure, 'days': len(daily),
              'window_days': store.last - store.first + 1, 'daily': daily,
              'wall_s': time.monotonic() - started,
              'candidate_python_and_rpc_s': python_seconds,
              'rpc_s': ev.rpc_seconds, 'rpc_calls': ev.rpc_calls,
              'determinism_max_param_diff': determinism,
              'live_handles': len(handles), 'handle_bytes': handles.device_bytes(),
              'peak_hbm_gib': _peak_hbm(),
              'stdout_tail': stdout[-4000:]}
    if diagnostics and source is not None:
        record['diagnostics'] = {'seconds': diagnostic_seconds,
                                 'clip_calls': clip_counts[0], 'clip_active': clip_counts[1]}
    if status == 'ok' and energy:
        record['weighted_r2'] = 1 - sse / energy
        record['sse'] = sse; record['energy'] = energy
        values = np.array([d['weighted_r2'] for d in daily if d['weighted_r2'] is not None])
        record['median_day_r2'] = float(np.median(values))
        record['positive_days'] = int((values > 0).sum())
        record['worst_decile_day_r2'] = float(np.quantile(values, 0.1))
        record['drift'] = {arch: _group_drift(w.params, w.initial)
                           for arch, w in workers.items()}
    # Reported whatever the status: a rule that blew the pass budget is exactly the
    # one whose consumption a cost audit needs to see.
    record['passes'] = {
        arch: {'mean': float(np.mean(w.passes)) if w.passes else 0.,
               'max': float(np.max(w.passes)) if w.passes else 0.,
               'mornings': len(w.passes)}
        for arch, w in workers.items()}
    return record


def _peak_hbm():
    try:
        stats = jax.local_devices()[0].memory_stats() or {}
    except Exception:
        return None
    return stats.get('peak_bytes_in_use', 0) / 2 ** 30


def _check_memory_size(handles, memory, worker, phase):
    total = 0
    def walk(obj):
        nonlocal total
        if isinstance(obj, dict):
            if '__handle__' in obj:
                total += handles.size_of(obj); return
            for v in obj.values():
                walk(v)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                walk(v)
    walk(memory)
    if total > worker.max_memory_bytes:
        raise CandidateError(
            'resource_exceeded',
            f'memory is {total / worker.param_bytes:.1f}x the size of params; limit 3.0x',
            where=f'{phase}, {worker.arch}')


def reward_from(r2, r2_noadapt, r2_base):
    """u = 0 at no adaptation, 1 at the baseline rule; reward = sigmoid(4(u-1))."""
    gap = r2_base - r2_noadapt
    if not gap:
        raise ValueError('calibration gap is zero; u is undefined')
    u = (r2 - r2_noadapt) / gap
    # A rule whose forecasts saturate at the clip can score an R^2 thousands of gaps below
    # no-adapt; exp() of that overflows. It is a valid, very bad rule: the floor reward.
    x = -4. * (u - 1.)
    if not math.isfinite(x) or x > 700.:
        return 1e-6, u
    return max(1e-6, 1. / (1. + math.exp(x))), u
