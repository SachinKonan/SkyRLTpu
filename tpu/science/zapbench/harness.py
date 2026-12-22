"""ZAPBench grading harness (runs in the child process, inside the pinned venv, on one TPU chip).

The candidate module defines ``forecast(X_train, predict_inputs, X_train_condition_lengths=None, random_state=None,
time_budget_s=None, **kwargs) -> Y_pred`` (float32 (n, H, F)). The harness loads the candidate with restricted builtins
and imports, gives it the inputs ONLY (inner-train frames and the search-block context windows; the targets are not
in this process), checks the output and writes the REPORT_STEPS frames of the predictions to a .npy file for the
parent (grade.py) to score.

Isolation layers (as Craftax): one fresh process per program, AST bans (contract.py), restricted builtins and imports.
"""
from __future__ import annotations

import builtins
import json
import sys
import time
import types

import numpy as np

from . import settings as S
from .contract import ALLOWED_IMPORTS, BANNED_ATTRS, SAFE_BUILTINS, CandidateError, static_check


def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    """__import__ for the candidate's frames. Only the top-level package is checked here: numpy/jax C code imports
    its own private submodules lazily THROUGH the calling frame's builtins (e.g. ndarray.all() -> numpy._core._methods,
    smoke 12-22), so a private-part check here breaks ordinary numpy calls. Literal imports of private or banned
    submodules are rejected statically (contract.static_check), and the candidate cannot call __import__ itself."""
    if level or name.split('.')[0] not in ALLOWED_IMPORTS:
        raise ImportError(f"import of '{name}' is not allowed")
    return builtins.__import__(name, globals, locals, fromlist, level)


def _bounded_print():
    """print() for candidates: stops writing after LOG_CAP_BYTES (a printing loop cannot fill the disk)."""
    left = [S.LOG_CAP_BYTES]

    def bounded(*args, sep=' ', end='\n', **_):
        if left[0] <= 0:
            return
        text = (sep or ' ').join(str(a) for a in args) + (end or '')
        text = text[:left[0]]
        left[0] -= len(text)
        sys.stderr.write(text)
        if left[0] <= 0:
            sys.stderr.write('\n[candidate output truncated]\n')
    return bounded


def load(src: str, name='candidate'):
    safe = {k: getattr(builtins, k) for k in SAFE_BUILTINS if hasattr(builtins, k)}
    safe['__import__'] = _guarded_import
    safe['__build_class__'] = builtins.__build_class__
    safe['print'] = _bounded_print()
    mod = types.ModuleType(name)
    mod.__dict__['__builtins__'] = safe
    sys.modules[name] = mod  # flax dataclasses look their module up in sys.modules
    exec(compile(src, f'<{name}>', 'exec'), mod.__dict__)
    return mod


def preflight():
    """Trusted check before any candidate code: the chip must be a v6e and a small jit must run."""
    import jax
    import jax.numpy as jnp
    dev = jax.devices()
    if len(dev) != 1:
        raise RuntimeError(f'expected exactly one visible TPU chip, got {len(dev)}')
    if dev[0].device_kind != S.DEVICE_KIND:
        raise RuntimeError(f'ZAPBench grades only on {S.DEVICE_KIND!r}; this chip is {dev[0].device_kind!r}')
    x = jnp.ones((256, 256))
    assert float(jax.jit(lambda a: (a @ a).sum())(x)) == 256.0 ** 3


def compile_seconds_listener():
    """Total backend compile seconds (jax monitoring), for diagnostics only (compile counts against the budget)."""
    total = [0.0]
    try:
        import jax.monitoring as mon

        def on(event, duration, **_):
            if 'compile' in event and 'backend' in event:
                total[0] += float(duration)
        mon.register_event_duration_secs_listener(on)
    except Exception:
        pass
    return total


def run(src, inputs_dir, out_path, windows=None, log=print):
    """Run one candidate; returns the result dict (without scores: the parent scores). ``windows``: indices of the
    search-block windows to predict (None = all; the leak check passes an isolated subset)."""
    _, rejected = static_check(src)
    if rejected:
        return dict(status='invalid', phase='static', message=rejected)
    from pathlib import Path
    d = Path(inputs_dir)
    meta = json.loads((d / 'inputs.json').read_text())
    X_train = np.load(d / 'inner_train.npy')
    ctx_all = np.load(d / 'search_ctx.npy', mmap_mode='r')
    idx = np.arange(len(ctx_all)) if windows is None else np.asarray(windows, dtype=np.int64)
    predict_inputs = np.ascontiguousarray(ctx_all[idx], dtype=np.float32)
    lengths = np.asarray(meta['inner_lengths'], dtype=np.int64)
    n, F = len(idx), X_train.shape[1]
    compile_s = compile_seconds_listener()
    phase = 'load'
    t0 = time.time()
    try:
        mod = load(src)
        if not callable(getattr(mod, 'forecast', None)):
            raise CandidateError('invalid', 'forecast is not a function', 'load')
        phase = 'forecast'
        t1 = t0                   # the budget counts from module load (import-time jit is not free)
        Y = mod.forecast(X_train.copy(), predict_inputs.copy(), lengths.copy(), random_state=S.SEED,
                         time_budget_s=S.TIME_BUDGET_S)
        forecast_s = time.time() - t1
        phase = 'check'
        if forecast_s > S.TIME_BUDGET_S + S.OVERRUN_GRACE_S:
            raise CandidateError('timeout', f'forecast took {forecast_s:.0f}s; the budget is {S.TIME_BUDGET_S:.0f}s', phase)
        Y = np.asarray(Y)
        if Y.shape != (n, S.H, F):
            raise CandidateError('invalid_output', f'forecast returned shape {Y.shape}; expected {(n, S.H, F)}', phase)
        steps = [s - 1 for s in S.REPORT_STEPS]
        Yr = np.asarray(Y[:, steps, :], dtype=np.float32)
        if not np.isfinite(Yr).all():
            raise CandidateError('nan', 'forecast returned non-finite values', phase)
    except CandidateError as e:
        return dict(status=e.status, phase=e.phase or phase, message=e.message[:1500],
                    wall_s=round(time.time() - t0, 1))
    except MemoryError as e:
        return dict(status='resource_exceeded', phase=phase, message=f'MemoryError: {e}'[:1500],
                    wall_s=round(time.time() - t0, 1))
    except Exception as e:
        import traceback
        msg = f'{type(e).__name__}: {e}'
        status = 'resource_exceeded' if 'RESOURCE_EXHAUSTED' in msg or 'Out of memory' in msg else (
            'compile_error' if phase == 'load' else 'runtime_error')
        tb = ''.join(traceback.format_exception(type(e), e, e.__traceback__)[-6:])
        return dict(status=status, phase=phase, message=(msg[:900] + '\n' + tb[-1200:])[:2000],
                    wall_s=round(time.time() - t0, 1))
    np.save(out_path, Yr)
    info = getattr(mod, 'LAST_INFO', None)
    if isinstance(info, dict):
        def plain(v):            # np.float32 / jax scalars -> float (feedback only)
            if isinstance(v, (bool, int, float, str)):
                return v
            try:
                return float(v)
            except Exception:
                return None
        info = {str(k)[:40]: plain(v) for k, v in list(info.items())[:32]}
        info = {k: v for k, v in info.items() if v is not None and (not isinstance(v, str) or len(v) <= 200)}
    else:
        info = None
    return dict(status='ok', phase='done', harness='zapbench-harness-v1', n_windows=n,
                windows='all' if windows is None else 'subset', forecast_s=round(forecast_s, 1),
                compile_s=round(compile_s[0], 1), over_budget=forecast_s > S.TIME_BUDGET_S,
               
                program_info=info, wall_s=round(time.time() - t0, 1), data_tag=meta.get('tag'))
