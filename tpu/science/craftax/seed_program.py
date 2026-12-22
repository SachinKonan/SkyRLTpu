"""Seed learner: recurrent PPO with an IMPALA CNN + GRU (Dedieu et al. 2025, best model-free Craftax-Classic agent).

CNN 3 stacks (64, 64, 128) with batch normalisation (batch statistics), GRU 256 whose output is concatenated with the CNN features, 2048-wide actor and critic
heads. PPO with GAE, advantage standardisation, EMA-normalised value targets, 4 epochs x 8 minibatches, linear LR
annealing. Observations are instance-normalised once per image; compute in bfloat16 with float32 parameters.
"""
import math
from functools import partial

import jax
import jax.numpy as jnp
import flax.linen as nn
import optax

CONFIG = dict(num_envs=48, rollout_len=96)

TOTAL_STEPS = 1_000_000
GAMMA, LAM, CLIP = 0.925, 0.625, 0.2
TD_COEF, ENT_COEF, TGT_DISCOUNT = 1.0, 0.01, 0.95
LR, MAX_GRAD_NORM, EPOCHS, MINIBATCHES = 4.5e-4, 0.5, 4, 8
HIDDEN = 256
DT = jnp.bfloat16


def prenorm(o):
    """Parameter-free per-image, per-channel normalisation of raw pixels (float32)."""
    m = o.mean((-3, -2), keepdims=True)
    v = jnp.maximum((o * o).mean((-3, -2), keepdims=True) - m * m, 0.0)
    return (o - m) * jax.lax.rsqrt(v + 1e-6)


class BatchNorm(nn.Module):
    """Per-channel normalisation with the statistics of the current batch (no running averages)."""

    @nn.compact
    def __call__(self, x):
        xf = x.astype(jnp.float32)
        mean = xf.mean(axis=(0, 1, 2), keepdims=True)
        var = jnp.maximum((xf * xf).mean(axis=(0, 1, 2), keepdims=True) - mean * mean, 0.0)
        scale = self.param("scale", nn.initializers.ones, (x.shape[-1],))
        bias = self.param("bias", nn.initializers.zeros, (x.shape[-1],))
        return ((xf - mean) * jax.lax.rsqrt(var + 1e-5) * scale + bias).astype(x.dtype)


class ResBlock(nn.Module):
    ch: int

    @nn.compact
    def __call__(self, x):
        y = BatchNorm()(nn.relu(x))
        y = nn.Conv(self.ch, (3, 3), kernel_init=nn.initializers.xavier_normal(), dtype=DT)(y)
        return x + y


class Stack(nn.Module):
    ch: int
    first_norm: bool = True

    @nn.compact
    def __call__(self, x):
        if self.first_norm:
            x = BatchNorm()(x)
        x = nn.Conv(self.ch, (3, 3), kernel_init=nn.initializers.xavier_normal(), dtype=DT, use_bias=False)(x)
        x = nn.max_pool(x, (3, 3), (2, 2), "SAME")
        x = x + self.param("pool_bias", nn.initializers.zeros, (self.ch,)).astype(x.dtype)
        return ResBlock(self.ch)(ResBlock(self.ch)(x))


class Head(nn.Module):
    out: int
    width: int = 2048
    last_scale: float = 0.01

    @nn.compact
    def __call__(self, x):
        orth = nn.initializers.orthogonal
        x = nn.LayerNorm()(x)
        x = nn.relu(nn.Dense(self.width, kernel_init=orth(math.sqrt(2)), dtype=DT)(x))
        x = x + nn.relu(nn.Dense(self.width, kernel_init=orth(0.01), dtype=DT)(x))
        x = x + nn.relu(nn.Dense(self.width, kernel_init=orth(0.01), dtype=DT)(x))
        x = nn.LayerNorm()(x)
        return nn.Dense(self.out, kernel_init=orth(self.last_scale))(x.astype(jnp.float32))


class Net(nn.Module):
    num_actions: int

    @nn.compact
    def __call__(self, obs, first, h0):
        """obs [B,T,63,63,3] (prenormalised), first [B,T], h0 [B,H] -> logits [B,T,A], value [B,T], hT."""
        B, T = obs.shape[:2]
        x = obs.reshape((B * T,) + obs.shape[2:]).astype(DT)
        for i, ch in enumerate((64, 64, 128)):
            x = Stack(ch, first_norm=i > 0)(x)
        z = nn.relu(x).reshape(B, T, -1).astype(jnp.float32)
        r = nn.relu(nn.Dense(HIDDEN, kernel_init=nn.initializers.orthogonal(math.sqrt(2)))(nn.LayerNorm()(z)))
        cell = nn.GRUCell(features=HIDDEN)

        def step(mdl, h, inp):
            ft, xt = inp
            h = jnp.where(ft[:, None], jnp.zeros_like(h), h)
            return mdl(h, xt)

        scan = nn.scan(step, variable_broadcast="params", split_rngs={"params": False}, in_axes=1, out_axes=1)
        hT, y = scan(cell, h0, (first, r))
        feat = jnp.concatenate([z, nn.relu(y)], -1)
        logits = Head(self.num_actions, name="actor")(feat)
        value = Head(1, last_scale=1.0, name="critic")(feat)[..., 0]
        return logits, value, hT


NET = Net(17)


def _n_grad_steps():
    E, T = CONFIG["num_envs"], CONFIG["rollout_len"]
    return (TOTAL_STEPS // (E * T)) * EPOCHS * MINIBATCHES


TX = optax.chain(optax.clip_by_global_norm(MAX_GRAD_NORM),
                 optax.adam(optax.linear_schedule(LR, 0.0, _n_grad_steps()), eps=1e-5))


def init(key, num_actions, num_envs):
    params = NET.init(key, jnp.zeros((num_envs, 1, 63, 63, 3)), jnp.ones((num_envs, 1), bool),
                      jnp.zeros((num_envs, HIDDEN)))
    learner = dict(params=params, opt=TX.init(params), tgt_mean=jnp.float32(0), tgt_std=jnp.float32(0),
                   debias=jnp.float32(0))
    return learner, jnp.zeros((num_envs, HIDDEN))


def actor_view(learner):
    return dict(params=learner["params"], tgt_mean=learner["tgt_mean"], tgt_std=learner["tgt_std"],
                debias=learner["debias"])


def act(actor, carry, obs, first, prev_action, prev_reward, key, progress):
    logits, v, h = NET.apply(actor["params"], prenorm(obs)[:, None], first[:, None], carry)
    logits, v = logits[:, 0], v[:, 0]
    a = jax.random.categorical(key, logits)
    logp = jnp.take_along_axis(jax.nn.log_softmax(logits), a[:, None], -1)[:, 0]
    return a, h, dict(logp=logp, value=v)


def _denorm(v, st):
    return v * jnp.maximum(st["tgt_std"] / jnp.maximum(st["debias"], 1e-1), 1e-1) + \
        st["tgt_mean"] / jnp.maximum(st["debias"], 1e-2)


def _normalize(t, m, s, d):
    return (t - m / jnp.maximum(d, 1e-2)) / jnp.maximum(s / jnp.maximum(d, 1e-1), 1e-1)


def _loss(params, b, adv, tgt):
    logits, v, _ = NET.apply(params, b["obs"], b["first"], b["h0"])
    lp_all = jax.nn.log_softmax(logits)
    lp = jnp.take_along_axis(lp_all, b["action"][..., None], -1)[..., 0]
    ratio = jnp.exp(lp - b["logp"])
    pg = -jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - CLIP, 1 + CLIP) * adv).mean()
    vl = jnp.square(v - tgt).mean()
    ent = -(jnp.exp(lp_all) * lp_all).sum(-1).mean()
    kl = ((ratio - 1) - jnp.log(ratio)).mean()
    clipfrac = (jnp.abs(ratio - 1) > CLIP).mean()
    return pg + TD_COEF * vl - ENT_COEF * ent, dict(pg=pg, vl=vl, ent=ent, approx_kl=kl, clipfrac=clipfrac)


def update(learner, batch, key, progress):
    E = CONFIG["num_envs"]
    mb = E // MINIBATCHES
    tm = lambda x: jnp.swapaxes(x, 0, 1)  # [T,E,...] -> [E,T,...]
    obs = tm(batch["obs"])
    first, action, reward, done = (tm(batch[k]) for k in ("first", "action", "reward", "done"))
    logp, value = tm(batch["aux"]["logp"]), tm(batch["aux"]["value"])
    st = actor_view(learner)
    # value of the observation after the rollout
    _, lv, _ = NET.apply(learner["params"], prenorm(batch["last_obs"])[:, None], batch["last_first"][:, None],
                         batch["last_carry"])
    v = _denorm(value, st)
    vn = jnp.concatenate([v[:, 1:], _denorm(lv, st)], 1)
    nd = 1.0 - done.astype(jnp.float32)
    delta = reward + nd * GAMMA * vn - v

    def back(a, x):
        d, m = x
        a = d + m * GAMMA * LAM * a
        return a, a

    _, adv = jax.lax.scan(back, jnp.zeros(E), (delta.T, nd.T), reverse=True)
    adv = adv.T
    tgt = adv + v
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    data = dict(obs=prenorm(obs).astype(DT), first=first, action=action, logp=logp, h0=batch["carry0"],
                adv=adv, tgt=tgt)

    def mb_step(c, i):
        params, opt, m_, s_, d_ = c
        sl = lambda x: jax.lax.dynamic_slice_in_dim(x, (i % MINIBATCHES) * mb, mb, 0)
        b = jax.tree.map(sl, data)
        tmean, tstd = b["tgt"].mean(), b["tgt"].std()
        m_ = TGT_DISCOUNT * m_ + (1 - TGT_DISCOUNT) * tmean
        s_ = TGT_DISCOUNT * s_ + (1 - TGT_DISCOUNT) * tstd
        d_ = TGT_DISCOUNT * d_ + (1 - TGT_DISCOUNT)
        (l, mets), g = jax.value_and_grad(_loss, has_aux=True)(params, b, b["adv"], _normalize(b["tgt"], m_, s_, d_))
        upd, opt = TX.update(g, opt, params)
        return (optax.apply_updates(params, upd), opt, m_, s_, d_), mets

    c0 = (learner["params"], learner["opt"], learner["tgt_mean"], learner["tgt_std"], learner["debias"])
    (params, opt, m_, s_, d_), mets = jax.lax.scan(mb_step, c0, jnp.arange(EPOCHS * MINIBATCHES))
    learner = dict(params=params, opt=opt, tgt_mean=m_, tgt_std=s_, debias=d_)
    return learner, {k: v.mean() for k, v in mets.items()}
