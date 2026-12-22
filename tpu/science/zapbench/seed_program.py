# EVOLVE-BLOCK-START
"""JAX port of SimpleTES's init_program.py (shared-weight per-neuron MLP + learned global brain state).

Faithful to the original: raw context + 8 rolling stats + global state (Dense F->64 averaged over C) + 64-d neuron
embedding -> BatchNorm -> Linear 256 + ReLU -> 4 x [Dense -> BatchNorm -> Dropout 0.25 -> +skip -> ReLU] -> Linear 32.
L1 loss, Adam 1e-3 with L2 1e-5, windows per step 4, up to 4000 training windows, 10% random internal validation
(leaky, as in the original), early stopping patience 8, training stops at 85% of the time budget (the original
stops at 60%; user 12-22: 240 of 262 pilot programs only raised this).
"""
import time
import numpy as np
import jax, jax.numpy as jnp, optax

LAST_INFO = {}

def _segment_starts(lengths, C, H):
    out, off = [], 0
    for n in lengths:
        n = int(n)
        if n - C - H + 1 > 0:
            out.append(np.arange(off, off + n - C - H + 1))
        off += n
    return np.concatenate(out) if out else np.empty(0, np.int64)

def _init(key, F, C, H, G=64, E=64, W=256, NB=4):
    ks = jax.random.split(key, 6 + NB)
    lin = lambda k, i, o: dict(w=jax.random.uniform(k, (i, o), minval=-1, maxval=1) / np.sqrt(i), b=jnp.zeros((o,)))
    d_in = C + 8 + G + E
    bn = lambda n: dict(g=jnp.ones((n,)), b=jnp.zeros((n,)))
    p = dict(glob=lin(ks[0], F, G), emb=jax.random.normal(ks[1], (F, E)), in_bn=bn(d_in), proj=lin(ks[2], d_in, W),
             head=lin(ks[3], W, H), blocks=[dict(d=lin(ks[6 + i], W, W), bn=bn(W)) for i in range(NB)])
    stats = dict(in_bn=dict(m=jnp.zeros((d_in,)), v=jnp.ones((d_in,))), blocks=[dict(m=jnp.zeros((W,)), v=jnp.ones((W,))) for _ in range(NB)])
    return p, stats

def _bn(x, prm, st, train, mom=0.1):
    if train:
        m, v = x.mean(0), x.var(0)
        st = dict(m=(1 - mom) * st['m'] + mom * m, v=(1 - mom) * st['v'] + mom * v * x.shape[0] / (x.shape[0] - 1))
    else:
        m, v = st['m'], st['v']
    return (x - m) * jax.lax.rsqrt(v + 1e-5) * prm['g'] + prm['b'], st

def _forward(p, stats, ctx, train, key):            # ctx (B, C, F) -> (B, F, H)
    B, C, F = ctx.shape
    raw = jnp.transpose(ctx, (0, 2, 1)).reshape(B * F, C)
    srt = jnp.sort(raw, axis=1)
    med = 0.5 * (srt[:, C // 2 - 1] + srt[:, C // 2]) if C % 2 == 0 else srt[:, C // 2]
    mn, mx = raw.min(1), raw.max(1)
    st8 = jnp.stack([raw.mean(1), raw.std(1), mn, mx, raw[:, -1], raw[:, 0], med, mx - mn], 1)
    g = (ctx.reshape(B * C, F) @ p['glob']['w'] + p['glob']['b']).reshape(B, C, -1).mean(1)
    g = jnp.repeat(g, F, axis=0)
    emb = jnp.tile(p['emb'], (B, 1))
    x = jnp.concatenate([raw, st8, g, emb], 1)
    new = dict(blocks=[])
    x, new['in_bn'] = _bn(x, p['in_bn'], stats['in_bn'], train)
    x = jax.nn.relu(x @ p['proj']['w'] + p['proj']['b'])
    for i, blk in enumerate(p['blocks']):
        h = x @ blk['d']['w'] + blk['d']['b']
        h, s = _bn(h, blk['bn'], stats['blocks'][i], train); new['blocks'].append(s)
        if train:
            key, k = jax.random.split(key)
            h = h * jax.random.bernoulli(k, 0.75, h.shape) / 0.75
        x = jax.nn.relu(h + x)
    out = x @ p['head']['w'] + p['head']['b']
    return out.reshape(B, F, -1), new

def forecast(X_train, predict_inputs, X_train_condition_lengths=None, random_state=None, time_budget_s=None, **kwargs):
    t_start = time.time(); C, H, WB = 4, 32, 4
    budget = float(time_budget_s) if time_budget_s else 600.0
    rs = int(random_state or 0); rng = np.random.RandomState(rs)
    X = jnp.asarray(X_train, dtype=jnp.float32)                       # on device; passed to jitted fns as an argument
    T, F = X_train.shape
    lengths = X_train_condition_lengths if X_train_condition_lengths is not None else [T]
    starts = _segment_starts(lengths, C, H)
    if len(starts) > 4000:
        starts = rng.choice(starts, 4000, replace=False)
    rng.shuffle(starts)
    n_val = max(1, int(len(starts) * 0.1)); val, tr = starts[:n_val], starts[n_val:]
    offs_c, offs_h = jnp.arange(C), jnp.arange(C, C + H)
    p, stats = _init(jax.random.PRNGKey(rs), F, C, H)
    opt = optax.chain(optax.add_decayed_weights(1e-5), optax.adam(1e-3)); os_ = opt.init(p)

    @jax.jit
    def step(p, stats, os_, X, sel, key):
        ctx, tgt = X[sel[:, None] + offs_c], X[sel[:, None] + offs_h]
        def loss(p):
            pred, new = _forward(p, stats, ctx, True, key)
            return jnp.abs(pred - jnp.transpose(tgt, (0, 2, 1))).mean(), new
        (l, new), g = jax.value_and_grad(loss, has_aux=True)(p)
        u, os_ = opt.update(g, os_, p)
        return optax.apply_updates(p, u), new, os_, l

    @jax.jit
    def val_err(p, stats, X, sel):
        ctx, tgt = X[sel[:, None] + offs_c], X[sel[:, None] + offs_h]
        pred, _ = _forward(p, stats, ctx, False, None)
        return jnp.abs(pred - jnp.transpose(tgt, (0, 2, 1))).mean()

    @jax.jit
    def predict(p, stats, ctx):
        pred, _ = _forward(p, stats, ctx, False, None)
        return jnp.transpose(pred, (0, 2, 1))

    key = jax.random.PRNGKey(rs + 1); best, best_state, patience, epochs, steps = np.inf, None, 0, 0, 0
    time_left = lambda: time.time() - t_start < 0.85 * budget
    vb = (len(val) // WB) * WB
    while time_left():
        perm = rng.permutation(tr)
        for i in range(0, len(perm) - WB + 1, WB):
            if not time_left():
                break
            key, k = jax.random.split(key)
            p, stats, os_, l = step(p, stats, os_, X, jnp.asarray(perm[i:i + WB]), k); steps += 1
        epochs += 1
        vm = float(np.mean([val_err(p, stats, X, jnp.asarray(val[i:i + WB])) for i in range(0, vb, WB)]))
        if vm < best - 1e-6:
            best, best_state, patience = vm, (p, stats), 0
        else:
            patience += 1
            if patience >= 8:
                break
    if best_state is not None:
        p, stats = best_state
    P = np.asarray(predict_inputs, dtype=np.float32); out = np.empty((len(P), H, F), np.float32)
    for i in range(0, len(P), 8):
        chunk = P[i:i + 8]; n = len(chunk)
        if n < 8:
            chunk = np.concatenate([chunk, np.repeat(chunk[-1:], 8 - n, 0)])
        out[i:i + n] = np.asarray(predict(p, stats, jnp.asarray(chunk)))[:n]
    LAST_INFO.update(steps=steps, epochs=epochs, internal_val=float(best), train_s=round(time.time() - t_start, 1))
    if not np.isfinite(out).all():
        return np.repeat(P[:, -1:], H, 1)
    return out
# EVOLVE-BLOCK-END
