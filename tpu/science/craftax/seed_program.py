# Recurrent PPO: IMPALA CNN (batch norm) + GRU, 2048-wide actor/critic heads (Dedieu et al. 2025).
import math
import jax
import jax.numpy as jnp
import flax.linen as nn
import optax

CONFIG = dict(num_envs=48, rollout_len=96)
GAMMA, LAM, CLIP, TD_COEF, ENT_COEF, TGT_DISCOUNT = 0.925, 0.625, 0.2, 1.0, 0.01, 0.95
LR, EPOCHS, MINIBATCHES, HIDDEN, DT = 4.5e-4, 4, 8, 256, jnp.bfloat16
orth, xav = nn.initializers.orthogonal, nn.initializers.xavier_normal


def prenorm(o):  # per-image, per-channel normalisation of raw pixels
    m = o.mean((-3, -2), keepdims=True)
    v = jnp.maximum((o * o).mean((-3, -2), keepdims=True) - m * m, 0.0)
    return (o - m) * jax.lax.rsqrt(v + 1e-6)


class BatchNorm(nn.Module):  # batch statistics only
    @nn.compact
    def __call__(self, x):
        f = x.astype(jnp.float32)
        m = f.mean(axis=(0, 1, 2), keepdims=True)
        v = jnp.maximum((f * f).mean(axis=(0, 1, 2), keepdims=True) - m * m, 0.0)
        s = self.param("scale", nn.initializers.ones, (x.shape[-1],))
        b = self.param("bias", nn.initializers.zeros, (x.shape[-1],))
        return ((f - m) * jax.lax.rsqrt(v + 1e-5) * s + b).astype(x.dtype)


class ResBlock(nn.Module):
    ch: int

    @nn.compact
    def __call__(self, x):
        return x + nn.Conv(self.ch, (3, 3), kernel_init=xav(), dtype=DT)(BatchNorm()(nn.relu(x)))


class Stack(nn.Module):
    ch: int
    first_norm: bool = True

    @nn.compact
    def __call__(self, x):
        if self.first_norm:
            x = BatchNorm()(x)
        x = nn.Conv(self.ch, (3, 3), kernel_init=xav(), dtype=DT, use_bias=False)(x)
        x = nn.max_pool(x, (3, 3), (2, 2), "SAME")
        x = x + self.param("pool_bias", nn.initializers.zeros, (self.ch,)).astype(x.dtype)
        return ResBlock(self.ch)(ResBlock(self.ch)(x))


class Head(nn.Module):
    out: int
    width: int = 2048
    last_scale: float = 0.01

    @nn.compact
    def __call__(self, x):
        x = nn.relu(nn.Dense(self.width, kernel_init=orth(math.sqrt(2)), dtype=DT)(nn.LayerNorm()(x)))
        for _ in range(2):
            x = x + nn.relu(nn.Dense(self.width, kernel_init=orth(0.01), dtype=DT)(x))
        x = nn.LayerNorm()(x)
        return nn.Dense(self.out, kernel_init=orth(self.last_scale))(x.astype(jnp.float32))


class Net(nn.Module):
    num_actions: int

    @nn.compact
    def __call__(self, obs, first, h0):  # obs [B,T,63,63,3], first [B,T], h0 [B,H]
        B, T = obs.shape[:2]
        x = obs.reshape((B * T,) + obs.shape[2:]).astype(DT)
        for i, ch in enumerate((64, 64, 128)):
            x = Stack(ch, first_norm=i > 0)(x)
        z = nn.relu(x).reshape(B, T, -1).astype(jnp.float32)
        r = nn.relu(nn.Dense(HIDDEN, kernel_init=orth(math.sqrt(2)))(nn.LayerNorm()(z)))

        def step(mdl, h, inp):
            ft, xt = inp
            return mdl(jnp.where(ft[:, None], jnp.zeros_like(h), h), xt)

        scan = nn.scan(step, variable_broadcast="params", split_rngs={"params": False}, in_axes=1, out_axes=1)
        hT, y = scan(nn.GRUCell(features=HIDDEN), h0, (first, r))
        feat = jnp.concatenate([z, nn.relu(y)], -1)
        return Head(self.num_actions, name="actor")(feat), Head(1, last_scale=1.0, name="critic")(feat)[..., 0], hT


NET = Net(17)
N_GRAD = (1_000_000 // (CONFIG["num_envs"] * CONFIG["rollout_len"])) * EPOCHS * MINIBATCHES
TX = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(optax.linear_schedule(LR, 0.0, N_GRAD), eps=1e-5))


def init(key, num_actions, num_envs):
    params = NET.init(key, jnp.zeros((num_envs, 1, 63, 63, 3)), jnp.ones((num_envs, 1), bool),
                      jnp.zeros((num_envs, HIDDEN)))
    z = jnp.float32(0)
    return dict(params=params, opt=TX.init(params), tgt_mean=z, tgt_std=z, debias=z), jnp.zeros((num_envs, HIDDEN))


def actor_view(learner):
    return {k: learner[k] for k in ("params", "tgt_mean", "tgt_std", "debias")}


def act(actor, carry, obs, first, prev_action, prev_reward, key, progress):
    logits, v, h = NET.apply(actor["params"], prenorm(obs)[:, None], first[:, None], carry)
    logits, v = logits[:, 0], v[:, 0]
    a = jax.random.categorical(key, logits)
    logp = jnp.take_along_axis(jax.nn.log_softmax(logits), a[:, None], -1)[:, 0]
    return a, h, dict(logp=logp, value=v)


def denorm(v, st):  # value net predicts EMA-normalised targets
    return v * jnp.maximum(st["tgt_std"] / jnp.maximum(st["debias"], 1e-1), 1e-1) + \
        st["tgt_mean"] / jnp.maximum(st["debias"], 1e-2)


def normalize(t, m, s, d):
    return (t - m / jnp.maximum(d, 1e-2)) / jnp.maximum(s / jnp.maximum(d, 1e-1), 1e-1)


def loss(params, b, adv, tgt):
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
    first, action, reward, done = (tm(batch[k]) for k in ("first", "action", "reward", "done"))
    logp, value = tm(batch["aux"]["logp"]), tm(batch["aux"]["value"])
    st = actor_view(learner)
    _, lv, _ = NET.apply(learner["params"], prenorm(batch["last_obs"])[:, None], batch["last_first"][:, None],
                         batch["last_carry"])
    v = denorm(value, st)
    vn = jnp.concatenate([v[:, 1:], denorm(lv, st)], 1)
    nd = 1.0 - done.astype(jnp.float32)
    delta = reward + nd * GAMMA * vn - v

    def back(a, x):  # GAE, backwards in time
        a = x[0] + x[1] * GAMMA * LAM * a
        return a, a

    adv = jax.lax.scan(back, jnp.zeros(E), (delta.T, nd.T), reverse=True)[1].T
    tgt = adv + v
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    data = dict(obs=prenorm(tm(batch["obs"])).astype(DT), first=first, action=action, logp=logp,
                h0=batch["carry0"], adv=adv, tgt=tgt)

    def mb_step(c, i):  # 4 epochs x 8 minibatches of envs, fixed order
        params, opt, m_, s_, d_ = c
        b = jax.tree.map(lambda x: jax.lax.dynamic_slice_in_dim(x, (i % MINIBATCHES) * mb, mb, 0), data)
        m_ = TGT_DISCOUNT * m_ + (1 - TGT_DISCOUNT) * b["tgt"].mean()
        s_ = TGT_DISCOUNT * s_ + (1 - TGT_DISCOUNT) * b["tgt"].std()
        d_ = TGT_DISCOUNT * d_ + (1 - TGT_DISCOUNT)
        (l, mets), g = jax.value_and_grad(loss, has_aux=True)(params, b, b["adv"], normalize(b["tgt"], m_, s_, d_))
        upd, opt = TX.update(g, opt, params)
        return (optax.apply_updates(params, upd), opt, m_, s_, d_), mets

    c0 = (learner["params"], learner["opt"], learner["tgt_mean"], learner["tgt_std"], learner["debias"])
    (params, opt, m_, s_, d_), mets = jax.lax.scan(mb_step, c0, jnp.arange(EPOCHS * MINIBATCHES))
    return dict(params=params, opt=opt, tgt_mean=m_, tgt_std=s_, debias=d_), {k: v.mean() for k, v in mets.items()}
