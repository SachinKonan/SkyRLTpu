"""Speed patches for Craftax-Classic on TPU (from the Fable perf review, craftax_design/perf_fable.md).
- patch_choice(): weighted jax.random.choice over >=256 items with shape ()/(1,) -> Gumbel-max argmax.
  Same distribution, different random stream (removes TPU cumsum/searchsorted for mob spawn + diamond).
- make_step_autoreset(env): gymnax auto-reset step that renders ONCE (after selecting the reset/stepped state)
  instead of rendering both; bit-identical to env.step (same key split, renderer is a pure fn of state)."""
import jax
import jax.numpy as jnp

_orig_choice = jax.random.choice


def _choice(key, a, shape=(), replace=True, p=None, axis=0):
    if p is None or jnp.ndim(a) != 1 or jnp.shape(a)[0] < 256 or tuple(shape) not in ((), (1,)):
        return _orig_choice(key, a, shape, replace, p, axis)
    i = jnp.argmax(jnp.where(p > 0, jnp.log(p) + jax.random.gumbel(key, jnp.shape(p)), -jnp.inf))
    return jnp.asarray(a)[i].reshape(shape)


def patch_choice():
    jax.random.choice = _choice


def make_step_autoreset(env):
    from craftax.craftax_classic.envs.common import compute_score
    from craftax.craftax_classic.game_logic import craftax_step
    from craftax.craftax_classic.world_gen import generate_world

    def step(key, state, action, params):
        key, key_reset = jax.random.split(key)
        state_st, reward = craftax_step(key, state, action, params, env.static_env_params)
        done = env.is_terminal(state_st, params)
        info = compute_score(state_st, done)
        info["discount"] = env.discount(state_st, params)
        state_re = generate_world(key_reset, params, env.static_env_params)
        state = jax.tree.map(lambda x, y: jax.lax.select(done, x, y), state_re, state_st)
        return jax.lax.stop_gradient(env.get_obs(state)), state, reward, done, info

    return step
