"""The trusted tool set: precompiled, vmapped over the 3 seeds of one architecture.

Everything a candidate can ask for is one of these programs. They are compiled once
per architecture when the worker starts, with every hyperparameter traced, so a
candidate that changes lr, betas, weight decay or group scales causes no recompile --
a per-candidate jit of a backward pass through a 968-step scan costs 5-17 s
(measured), which would dominate the whole grade.

The member axis is leading and of size 3 everywhere. Hyperparameters arrive as [3]
arrays (the client promotes floats), so one compiled program covers both forms.
"""
from __future__ import annotations
import jax
import jax.numpy as jnp
import numpy as np

from . import model as a

FORWARD_PASS_COST = 0.35
BACKWARD_PASS_COST = 1.0
MEMBERS = 3
_EPS_DEN = 1e-12


def stack_members(trees):
    return jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *trees)


def _channel_losses(out, y, ymask, rw):
    """loss_c = 1 - weighted R^2 of channel c; a channel with no energy is skipped."""
    r = rw[..., None] * ymask
    num = jnp.sum(r * (out - y) ** 2, axis=(0, 1))
    den = jnp.sum(r * y * y, axis=(0, 1))
    return jnp.where(den > _EPS_DEN, num / jnp.maximum(den, _EPS_DEN), 0.), den


class ArchTools:
    """Compiled tools for one architecture's 3 members."""

    def __init__(self, arch, cfg, capacity):
        self.arch = arch
        self.cfg = cfg
        self.capacity = capacity
        cap = capacity

        def loss_and_grad_1(p, x, m, y, ymask, rw, cw, key, use_key):
            def objective(q):
                _, out = a.forward(q, x, m, a.hidden_zero(q, cap), cfg,
                                   key if use_key else None)
                losses, _ = _channel_losses(out, y, ymask, rw)
                return jnp.sum(cw * losses), (losses, out)
            (_, (losses, out)), grads = jax.value_and_grad(objective, has_aux=True)(p)
            return losses, grads, out

        def forward_1(p, x, m):
            _, out = a.forward(p, x, m, a.hidden_zero(p, cap), cfg, None)
            return out

        def adamw_init_1(p):
            return (jnp.array(0, jnp.int32),
                    jax.tree_util.tree_map(jnp.zeros_like, p),
                    jax.tree_util.tree_map(jnp.zeros_like, p))

        def adamw_step_1(p, g, state, lr, b1, b2, wd, eps, scale):
            t, m, v = state
            t = t + 1
            m = jax.tree_util.tree_map(lambda u, w: b1 * u + (1 - b1) * w, m, g)
            v = jax.tree_util.tree_map(lambda u, w: b2 * u + (1 - b2) * w * w, v, g)
            c1 = 1 - b1 ** t.astype(jnp.float32)
            c2 = 1 - b2 ** t.astype(jnp.float32)

            def upd(par, mi, vi, s):
                return (par * (1 - lr * s * wd)
                        - lr * s * (mi / c1) / (jnp.sqrt(vi / c2) + eps))
            return jax.tree_util.tree_map(upd, p, m, v, scale), (t, m, v)

        def global_norm_1(t):
            return jnp.sqrt(sum(jnp.sum(x * x) for x in jax.tree_util.tree_leaves(t)))

        def dot_1(x, y):
            return sum(jnp.sum(u * w) for u, w in
                       zip(jax.tree_util.tree_leaves(x), jax.tree_util.tree_leaves(y)))

        V = jax.vmap
        self.loss_and_grad = jax.jit(
            V(loss_and_grad_1, in_axes=(0, None, None, None, None, None, None, 0, None)),
            static_argnums=(8,))
        self.forward = jax.jit(V(forward_1, in_axes=(0, None, None)))
        self.adamw_init = jax.jit(V(adamw_init_1))
        self.adamw_step = jax.jit(
            V(adamw_step_1, in_axes=(0, 0, 0, 0, 0, 0, 0, 0, 0)))
        self.global_norm = jax.jit(V(global_norm_1))
        self.dot = jax.jit(V(dot_1))
        # Elementwise tree ops. `s` and `t` are [3] so a candidate can act per member.
        self.add = jax.jit(V(lambda x, y: jax.tree_util.tree_map(jnp.add, x, y)))
        self.sub = jax.jit(V(lambda x, y: jax.tree_util.tree_map(jnp.subtract, x, y)))
        self.scale = jax.jit(V(lambda x, s: jax.tree_util.tree_map(lambda u: u * s, x)))
        self.mul = jax.jit(V(lambda x, y: jax.tree_util.tree_map(jnp.multiply, x, y)))
        self.lerp = jax.jit(V(lambda x, y, t: jax.tree_util.tree_map(
            lambda u, w: u + t * (w - u), x, y)))
        self.zeros_like = jax.jit(V(lambda x: jax.tree_util.tree_map(jnp.zeros_like, x)))
        self.sign = jax.jit(V(lambda x: jax.tree_util.tree_map(jnp.sign, x)))
        self.square = jax.jit(V(lambda x: jax.tree_util.tree_map(jnp.square, x)))
        self.sqrt = jax.jit(V(lambda x: jax.tree_util.tree_map(
            lambda u: jnp.sqrt(jnp.maximum(u, 0.)), x)))
        # Evgenia's own clip: g * min(1, max/(norm + 1e-6)).
        self.clip_by_global_norm = jax.jit(V(
            lambda x, mx: jax.tree_util.tree_map(
                lambda u: u * jnp.minimum(1., mx / (global_norm_1(x) + 1e-6)), x)))
        self.where = jax.jit(V(lambda c, x, y: jax.tree_util.tree_map(
            lambda u, w: jnp.where(c, u, w), x, y)))
        self.max_abs_diff = jax.jit(V(lambda x, y: jnp.max(jnp.stack(
            [jnp.max(jnp.abs(u - w)) for u, w in
             zip(jax.tree_util.tree_leaves(x), jax.tree_util.tree_leaves(y))]))))
        self.get_out = jax.jit(V(lambda p: (p['out']['w'], p['out']['b'])))
        self.set_out = jax.jit(V(lambda p, w, b: {
            **p, 'out': {'w': w.astype(p['out']['w'].dtype),
                         'b': b.astype(p['out']['b'].dtype)}}))

    # ---- scale trees -------------------------------------------------------
    def group_scale(self, params, gru=1., heads=1., out=1., branch=(1., 1., 1., 1.)):
        """A tree of multipliers: one per parameter group, 0 freezes that group."""
        if len(branch) != 4:
            raise ValueError('branch must have 4 entries')

        def build(p):
            branches = []
            for bi, b in enumerate(p['branches']):
                f = float(branch[bi])
                branches.append({
                    'layers': [{k: jnp.full_like(v, float(gru) * f) for k, v in l.items()}
                               for l in b['layers']],
                    'heads': [{k: jnp.full_like(v, float(heads) * f) for k, v in h.items()}
                              for h in b['heads']]})
            return {'branches': branches,
                    'out': {k: jnp.full_like(v, float(out)) for k, v in p['out'].items()}}
        return jax.vmap(build)(params)

    def ones_scale(self, params):
        return jax.tree_util.tree_map(jnp.ones_like, params)

    def structure_signature(self, params):
        leaves, treedef = jax.tree_util.tree_flatten(params)
        return (str(treedef), tuple((tuple(x.shape), str(x.dtype)) for x in leaves))
