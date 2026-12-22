"""One Craftax grade in its own process (spawned by grade.py inside the pinned venv, one TPU chip).
    python -m tpu.science.craftax.child SPEC.json OUT.json
SPEC: {source, pool, seeds, permute}. Writes the harness result dict to OUT.json (always, unless killed)."""
from __future__ import annotations

import json
import sys
import time


def probe():
    """Trusted chip health check: TPU init, the Craftax env, a small jitted matmul."""
    import jax
    import jax.numpy as jnp
    from . import harness
    jax.devices()
    harness.preflight()
    x = jnp.ones((256, 256))
    assert float(jax.jit(lambda a: (a @ a).sum())(x)) == 256.0 ** 3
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
        # Trusted preflight: TPU backend and the environment must work before any candidate code runs; a failure
        # here is the farm's, never the program's.
        import jax
        jax.devices()
        from . import settings as S
        from . import harness
        harness.preflight()
    except Exception as exc:
        import traceback
        res = dict(status='evaluator_error', message=f'preflight: {type(exc).__name__}: {exc}'[:1500],
                   traceback=traceback.format_exc()[-3000:])
        json.dump(res, open(out_path, 'w'))
        return
    phase('candidate')
    try:
        seeds = list(spec['seeds'])
        res = harness.run(spec['source'], pool=spec['pool'], seeds=seeds, permute=bool(spec.get('permute', True)),
                          compile_cap_s=S.COMPILE_CAP_S, run_cap_s=S.run_cap_s(len(seeds)),
                          log=lambda m: print(f'[craftax-child] {m}', file=sys.stderr, flush=True))
        try:
            import jax
            dev = jax.devices()[0]
            res['device_kind'] = dev.device_kind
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
