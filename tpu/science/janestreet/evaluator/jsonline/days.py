"""Per-day tensor loading, checkpoint unflattening and the member config.

`daily` is byte-faithful to runs/source-reproduction-20261004/staging/scripts/
run_evgenia_source.py so the fold1 replay gate reproduces the recorded numbers.
`mask_cross_day=True` adds the evaluator's within-day rebuild: channels 1 and 2
are sums over later timestamps (target_10 = responder_6 + shift(-20) + shift(-40),
target_9 = responder_8 + shift(-4)), and the offline builder let those shifts cross
into the next day. Online those entries would need unreleased labels, so the
trusted owner removes them (value 0, mask 0).
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from . import model as a

# Horizon of each channel in timestamps; channels 1 and 2 are the only built sums.
CROSS_DAY_HORIZON = {1: 40, 2: 4}


def configuration(arch, seed, final=False):
    cfg = {**a.CONFIG, 'seed': seed, 'epochs': 8 if final else 1000, 'patience': 2}
    if arch == 'dense':
        cfg.update(widths=[500], linear_widths=[500, 300],
                   gru_dropout=[.3], linear_dropout=[.2, .1])
    return cfg


def daily(folder, day, stats, capacity=64, mask_cross_day=False):
    """Return x [968,C,F], m [968,C], y [968,C,5], w [968,C], ymask [968,C,5]."""
    raw = np.load(folder / f'{day}-x.npy', mmap_mode='r')
    keys = np.load(folder / f'{day}-keys.npy', mmap_mode='r')
    nt = len(np.unique(keys[:, 1])); ns = len(raw) // nt
    if ns > capacity or nt > 968:
        raise ValueError('Source day exceeds static capacity')
    x = np.zeros((968, capacity, len(a.FEATURES)), np.float32)
    m = np.zeros((968, capacity), bool)
    y = np.zeros((968, capacity, 5), np.float32)
    w = np.zeros((968, capacity), np.float32)
    x[:nt, :ns] = np.nan_to_num((np.nan_to_num(raw, nan=0.) - stats['mean']) / stats['std']).reshape(nt, ns, -1)
    m[:nt, :ns] = True
    y[:nt, :ns] = np.load(folder / f'{day}-y.npy', mmap_mode='r').reshape(nt, ns, 5)
    w[:nt, :ns] = np.load(folder / f'{day}-w.npy', mmap_mode='r').reshape(nt, ns)
    ymask = np.zeros((968, capacity, 5), np.float32)
    ymask[:nt, :ns] = 1.
    if mask_cross_day:
        for channel, horizon in CROSS_DAY_HORIZON.items():
            lo = max(0, nt - horizon)
            y[lo:nt, :ns, channel] = 0.
            ymask[lo:nt, :ns, channel] = 0.
    return x, m, y, w, ymask


def load_tree(path, template):
    _, structure = jax.tree_util.tree_flatten(template)
    with np.load(path) as z:
        return jax.tree_util.tree_unflatten(
            structure, [jnp.asarray(z[f'a{i}']) for i in range(len(z.files))])


def member_params(path, arch, seed):
    """Unflatten a saved member against a freshly built template.

    `fitted.npz` holds the selected params alone. An `epoch-K.npz` holds the tuple
    (params, adam state, best-so-far params) written at the end of that epoch, so
    it is unflattened against that shape and the params are taken from it. Using
    epoch-8 avoids `fitted.npz`'s best-adaptive-validation epoch selection, which
    was made on the very days a search would score.
    """
    cfg = configuration(arch, seed)
    template = a.parameters(seed, len(a.FEATURES), cfg)
    if Path(path).name.startswith('epoch-'):
        params, _, _ = load_tree(path, (template, a.adam_init(template), template))
        return params, cfg
    return load_tree(path, template), cfg
