"""Grade one online-update rule, or calibrate the window's two reference points.

  --source FILE   grade that candidate
  --no-adapt      the frozen-theta0 reference, R^2_noadapt
  --source prompts/seed_evgenia_rule.py   the baseline rule, R^2_base

With --calibration FILE holding both reference R^2 values, a graded run also
reports u and the reward.
"""
from __future__ import annotations
import argparse, json, platform, sys, time
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_default_matmul_precision", "highest")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jsonline import days as D
from jsonline import model as a
from jsonline.evaluator import ARCHS, DayStore
from jsonline.run import run_window, reward_from
from jsonline.server import ArchWorker
from jsonline.tools_impl import MEMBERS


def build_workers(ckpt, pattern, capacity, secret, pass_cap,
                  checkpoint='fitted.npz'):
    workers = {}
    loaded = {}
    for arch in ARCHS:
        members = []
        for seed in range(MEMBERS):
            path = ckpt / pattern.format(arch=arch, seed=seed) / checkpoint
            params, _ = D.member_params(path, arch, seed)
            members.append(params)
            loaded[f'{arch}-seed{seed}'] = str(path)
        workers[arch] = ArchWorker(arch, members, capacity, secret, pass_cap)
    return workers, loaded


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--normalization', type=Path, required=True)
    p.add_argument('--ckpt', type=Path, required=True)
    p.add_argument('--pattern', default='{arch}-seed{seed}-fold1')
    p.add_argument('--checkpoint', default='fitted.npz')
    p.add_argument('--first', type=int, default=1499)
    p.add_argument('--last', type=int, default=1598)
    p.add_argument('--capacity', type=int, default=64)
    p.add_argument('--stream-days', action='store_true',
                   help='keep days in host RAM and stage one at a time, so the '
                        'window length does not compete with the backward pass for HBM')
    p.add_argument('--source', type=Path)
    p.add_argument('--no-adapt', action='store_true')
    p.add_argument('--secret', type=int, default=0)
    p.add_argument('--pass-cap', type=float, default=4.0)
    p.add_argument('--wall-limit-s', type=float, default=None)
    p.add_argument('--calibration', type=Path)
    p.add_argument('--label', default='')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if bool(args.source) == bool(args.no_adapt):
        p.error('give exactly one of --source or --no-adapt')

    stats = np.load(args.normalization)
    t0 = time.perf_counter()
    store = DayStore(args.data, stats, args.first, args.last, args.capacity,
                     resident=not args.stream_days)
    load_s = time.perf_counter() - t0
    workers, loaded = build_workers(args.ckpt, args.pattern, args.capacity,
                                    args.secret, args.pass_cap, args.checkpoint)
    compile_s = sum(w.precompile(store.arrays(args.first)) for w in workers.values())

    source = args.source.read_text() if args.source else None
    if source is not None and len(source) > 8000:
        raise SystemExit(f'source is {len(source)} characters; cap is 8,000')
    record = run_window(store, workers, source=source, secret=args.secret,
                        pass_cap=args.pass_cap, wall_limit_s=args.wall_limit_s)
    record.update({
        'label': args.label or ('no-adapt' if args.no_adapt else args.source.name),
        'first': args.first, 'last': args.last, 'secret': args.secret,
        'pass_cap': args.pass_cap, 'checkpoints': loaded,
        'normalization': str(args.normalization),
        'source_characters': len(source) if source else 0,
        'day_tensor_load_s': load_s, 'resident_day_bytes': store.nbytes(), 'days_resident': store.resident,
        'precompile_s': compile_s,
        'host': platform.node(), 'device_kind': jax.devices()[0].device_kind,
        'backend': jax.default_backend(), 'jax_version': jax.__version__,
        'matmul_precision': jax.config.jax_default_matmul_precision})
    if args.calibration and record.get('weighted_r2') is not None:
        cal = json.loads(args.calibration.read_text())
        reward, u = reward_from(record['weighted_r2'], cal['r2_noadapt'], cal['r2_base'])
        record['u'] = u; record['reward'] = reward; record['calibration'] = cal
    elif record['status'] != 'ok':
        record['reward'] = 0.
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps({k: v for k, v in record.items()
                      if k not in ('daily', 'checkpoints', 'stdout_tail')}), flush=True)


if __name__ == '__main__':
    main()
