"""One ZAPBench grade in its own process (spawned by grade.py inside the pinned venv, one TPU chip).
    python -m tpu.science.zapbench.child SPEC.json OUT.json
SPEC: {source, inputs_dir, windows (null = all)}. Writes the harness result dict to OUT.json and the predictions
(REPORT_STEPS frames) to OUT.json.pred.npy. The targets are never read here."""
from __future__ import annotations

import json
import sys
import time


def probe():
    """Trusted chip health check: TPU init (v6e only) and a small jitted matmul."""
    from . import harness
    harness.preflight()
    print('PROBE_OK', flush=True)


def main(argv=None):
    argv = argv or sys.argv[1:]
    if argv and argv[0] == '--probe':
        return probe()
    spec_path, out_path = argv[:2]
    try:  # die with the grading Ray worker (Linux)
        import ctypes, signal
        ctypes.CDLL('libc.so.6').prctl(1, signal.SIGKILL)   # PR_SET_PDEATHSIG
    except Exception:
        pass
    phase_file = out_path + '.phase'

    def phase(name):
        with open(phase_file, 'w') as f:
            f.write(name)

    phase('preflight')
    spec = json.load(open(spec_path))
    t0 = time.time()
    try:
        # Trusted preflight: a v6e chip and a working TPU backend before any candidate code runs; a failure here is
        # the farm's, never the program's.
        from . import harness
        harness.preflight()
    except Exception as exc:
        import traceback
        json.dump(dict(status='evaluator_error', message=f'preflight: {type(exc).__name__}: {exc}'[:1500],
                       traceback=traceback.format_exc()[-3000:]), open(out_path, 'w'))
        return
    phase('candidate')
    try:
        res = harness.run(spec['source'], spec['inputs_dir'], out_path + '.pred.npy', windows=spec.get('windows'),
                          log=lambda m: print(f'[zapbench-child] {m}', file=sys.stderr, flush=True))
        try:
            import jax
            res['device_kind'] = jax.devices()[0].device_kind
            res['jax_version'] = jax.__version__
        except Exception:
            pass
    except Exception as exc:  # harness itself failed: infrastructure, not the candidate
        import traceback
        res = dict(status='evaluator_error', message=f'{type(exc).__name__}: {exc}'[:1500],
                   traceback=traceback.format_exc()[-3000:])
    res['child_wall_s'] = round(time.time() - t0, 1)
    with open(out_path, 'w') as f:
        json.dump(res, f)


if __name__ == '__main__':
    main()
