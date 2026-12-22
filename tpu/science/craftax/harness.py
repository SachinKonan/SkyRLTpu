"""Craftax-Classic (pixels) grading harness: the LLM writes the learner, the harness owns everything else.

Contract (prompt.md): the candidate module defines
    CONFIG = dict(num_envs=E, rollout_len=T)          E in E_MENU, T in T_MENU (plain ints)
    init(key, num_actions, num_envs) -> (learner, carry)
    actor_view(learner) -> actor_params
    act(actor_params, carry, obs f32[E,63,63,3], first bool[E], prev_action i32[E], prev_reward f32[E], key, progress)
        -> (action int[E], carry, aux)             carry and aux leaves have leading dim E
    update(learner, batch, key, progress) -> (learner, metrics)   metrics: dict of scalars
batch (leading [T,E]): obs, action, reward, done, first, prev_action, prev_reward, aux; plus carry0, last_obs [E,...],
last_first [E], last_carry.
Budget: n_iters = TOTAL // (E*T) whole rollouts per seed (never more than TOTAL steps; 999,936 for 48x96).
Score per seed = 100 * mean return / 22 of episodes ending in the last WINDOW steps of the run (0 if none end).
Per seed, action ids and colour channels are permuted with a private RNG (deterrent against hand-coding).

Isolation layers (Codex review 12-21): one fresh process per program (grade.py), restricted builtins and imports,
AST bans on dunder/private attributes and dangerous APIs, and a jaxpr check of the single-seed init/act/update
(no callbacks, custom batching rules, while loops, side effects, or large embedded constants) before the trusted
vmapped run.
"""
from __future__ import annotations

import ast
import builtins
import math
import sys
import time
import types

import jax
import jax.numpy as jnp
import numpy as np

from .contract import *  # noqa: F401,F403  (constants, CandidateError, static_check, parse_seeds)
from .contract import CandidateError, static_check, parse_seeds, SAFE_BUILTINS, ALLOWED_IMPORTS, BANNED_ATTRS


def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    # Only the root package is checked here. numpy's C code imports its own internals (numpy._core._methods for
    # ndarray.mean/.all/.sum, arrayprint for repr) through the CALLING frame's __import__, i.e. this one; rejecting
    # private segments zeroed every program using ndarray methods (12-22, the ZAP guard bug). The program's own
    # import statements are checked in full by contract.static_check (no private or banned segments).
    if level or name.split(".")[0] not in ALLOWED_IMPORTS:
        raise ImportError(f"import of '{name}' is not allowed")
    return builtins.__import__(name, globals, locals, fromlist, level)


def load(src: str, name="candidate"):
    safe = {k: getattr(builtins, k) for k in SAFE_BUILTINS if hasattr(builtins, k)}
    safe["__import__"] = _guarded_import
    safe["__build_class__"] = builtins.__build_class__
    mod = types.ModuleType(name)
    mod.__dict__["__builtins__"] = safe
    sys.modules[name] = mod  # flax dataclasses look their module up in sys.modules
    exec(compile(src, f"<{name}>", "exec"), mod.__dict__)
    return mod


# ----------------------------------------------------------------------------- jaxpr validation
def _walk_jaxpr(jaxpr, prims, consts_elems):
    for eqn in jaxpr.eqns:
        prims.add(eqn.primitive.name)
        for v in eqn.params.values():
            for sub in (v if isinstance(v, (list, tuple)) else [v]):
                inner = getattr(sub, "jaxpr", None)
                if inner is not None and hasattr(inner, "eqns"):
                    _walk_jaxpr(inner, prims, consts_elems)
                    consts_elems[0] += sum(int(np.size(c)) for c in getattr(sub, "consts", []) or [])
                elif hasattr(sub, "eqns"):
                    _walk_jaxpr(sub, prims, consts_elems)


def check_jaxpr(name, fn, *args):
    try:
        cj = jax.make_jaxpr(fn)(*args)
    except Exception as e:
        raise CandidateError("compile_error", f"{name}: tracing failed: {type(e).__name__}: {e}"[:1500], "trace")
    prims, ce = set(), [sum(int(np.size(c)) for c in cj.consts)]
    _walk_jaxpr(cj.jaxpr, prims, ce)
    bad = sorted(p for p in prims if any(s in p for s in BANNED_PRIMITIVE_SUBSTR))
    if bad:
        raise CandidateError("invalid", f"{name}: disallowed operations in the traced computation: {bad}", "validate")
    if cj.jaxpr.effects:
        raise CandidateError("invalid", f"{name}: side effects are not allowed ({cj.jaxpr.effects})", "validate")
    if ce[0] > MAX_CONST_ELEMS:
        raise CandidateError("invalid", f"{name}: {ce[0]} elements of embedded constant data (limit "
                             f"{MAX_CONST_ELEMS}); compute parameters from the key instead", "validate")
    return jax.eval_shape(fn, *args)


def validate_program(prog, cfg):
    """Trace the single-seed functions abstractly; check primitives and output schemas."""
    E, T = cfg["num_envs"], cfg["rollout_len"]
    key = jax.random.PRNGKey(0)
    sds = jax.ShapeDtypeStruct
    learner, carry = check_jaxpr("init", lambda k: prog.init(k, NUM_ACTIONS, E), key)
    for leaf in jax.tree.leaves(carry):
        if not leaf.shape or leaf.shape[0] != E:
            raise CandidateError("invalid_output", f"carry leaves must have leading dimension {E}; got {leaf.shape}",
                                 "validate")
    actor = check_jaxpr("actor_view", prog.actor_view, learner)
    obs, first = sds((E, 63, 63, 3), jnp.float32), sds((E,), jnp.bool_)
    pa, pr, prog_ = sds((E,), jnp.int32), sds((E,), jnp.float32), sds((), jnp.float32)
    out = check_jaxpr("act", prog.act, actor, carry, obs, first, pa, pr, key, prog_)
    if not (isinstance(out, tuple) and len(out) == 3):
        raise CandidateError("invalid_output", "act must return (action, carry, aux)", "validate")
    a, carry2, aux = out
    if a.shape != (E,) or not jnp.issubdtype(a.dtype, jnp.integer):
        raise CandidateError("invalid_output", f"act must return integer actions of shape ({E},); got "
                             f"{a.dtype}{a.shape}", "validate")
    if jax.tree.structure(carry2) != jax.tree.structure(carry) or any(
            x.shape != y.shape or x.dtype != y.dtype for x, y in zip(jax.tree.leaves(carry2), jax.tree.leaves(carry))):
        raise CandidateError("invalid_output", "act must return a carry with the same structure/shapes/dtypes as init",
                             "validate")
    aux_bytes = 0
    for leaf in jax.tree.leaves(aux):
        if not leaf.shape or leaf.shape[0] != E:
            raise CandidateError("invalid_output", f"aux leaves must have leading dimension {E}; got {leaf.shape}",
                                 "validate")
        aux_bytes += int(np.prod(leaf.shape)) * leaf.dtype.itemsize
    if aux_bytes * T > 2**30:
        raise CandidateError("invalid_output", f"aux is {aux_bytes * T / 2**30:.1f} GiB per rollout per seed "
                             "(limit 1 GiB)", "validate")
    tb = lambda x: sds((T,) + x.shape, x.dtype)
    batch = dict(obs=tb(obs), action=sds((T, E), jnp.int32), reward=sds((T, E), jnp.float32),
                 done=sds((T, E), jnp.bool_), first=sds((T, E), jnp.bool_), prev_action=sds((T, E), jnp.int32),
                 prev_reward=sds((T, E), jnp.float32), aux=jax.tree.map(tb, aux), carry0=carry, last_obs=obs,
                 last_first=first, last_carry=carry)
    out = check_jaxpr("update", prog.update, learner, batch, key, prog_)
    if not (isinstance(out, tuple) and len(out) == 2) or not isinstance(out[1], dict):
        raise CandidateError("invalid_output", "update must return (learner, metrics_dict)", "validate")
    l2, m = out
    if jax.tree.structure(l2) != jax.tree.structure(learner) or any(
            x.shape != y.shape or x.dtype != y.dtype for x, y in zip(jax.tree.leaves(l2), jax.tree.leaves(learner))):
        raise CandidateError("invalid_output", "update must return a learner with the same structure/shapes/dtypes "
                             "as init", "validate")
    if len(m) > MAX_METRICS or any(not isinstance(k, str) or len(k) > 40 or v.shape != () for k, v in m.items()):
        raise CandidateError("invalid_output", f"metrics must be a dict of at most {MAX_METRICS} scalar values with "
                             "short string keys", "validate")


# ----------------------------------------------------------------------------- seeds
def seed_material(pool, idxs):
    """Env/agent keys and private permutations for seed indices of a pool (pools are disjoint namespaces)."""
    code = POOLS[pool]
    keys = jnp.stack([jax.random.fold_in(jax.random.PRNGKey(code), i) for i in idxs])
    rngs = [np.random.default_rng([code, i, 0xC0FFEE]) for i in idxs]
    pa = np.stack([r.permutation(NUM_ACTIONS) for r in rngs]).astype(np.int32)
    pc = np.stack([r.permutation(3) for r in rngs]).astype(np.int32)
    return keys, jnp.asarray(pa), jnp.asarray(pc)


# ----------------------------------------------------------------------------- trainer
def finite(tree):
    """True iff every float leaf is finite. Leaves may be Python numbers (e.g. metrics["lr"] = LR in update())."""
    ls = [jnp.all(jnp.isfinite(l)) for l in map(jnp.asarray, jax.tree.leaves(tree)) if jnp.issubdtype(l.dtype, jnp.inexact)]
    return jnp.all(jnp.stack(ls)) if ls else jnp.bool_(True)


def preflight():
    """Trusted setup before any candidate code: speed patches, the Craftax pixel env and one reset."""
    from . import fast_render, perf_patches
    from craftax.craftax_env import make_craftax_env_from_name
    fast_render.patch()
    perf_patches.patch_choice()
    env = make_craftax_env_from_name("Craftax-Classic-Pixels-v1", auto_reset=True)
    obs, _ = env.reset(jax.random.PRNGKey(0), env.default_params)
    if tuple(obs.shape) != (63, 63, 3):
        raise RuntimeError(f"unexpected Craftax observation shape {obs.shape}")


def build(prog, cfg, permute=True):
    from . import fast_render, perf_patches
    from craftax.craftax_env import make_craftax_env_from_name
    from craftax.craftax_classic.constants import Achievement
    fast_render.patch()
    perf_patches.patch_choice()
    env = make_craftax_env_from_name("Craftax-Classic-Pixels-v1", auto_reset=True)
    p = env.default_params
    step_fn = perf_patches.make_step_autoreset(env)
    E, T = cfg["num_envs"], cfg["rollout_len"]
    n_iters = TOTAL // (E * T)
    steps_run = n_iters * E * T
    win_start = steps_run - WINDOW
    ach_keys = [f"Achievements/{a.name.lower()}" for a in Achievement]

    def init_seed(key, pa, pc):
        k_env, k_agent, k_loop = jax.random.split(key, 3)
        obs, env_state = jax.vmap(env.reset, in_axes=(0, None))(jax.random.split(k_env, E), p)
        learner, carry = prog.init(k_agent, NUM_ACTIONS, E)
        return dict(learner=learner, carry=carry, env_state=env_state, obs=obs, first=jnp.ones((E,), bool),
                    prev_a=jnp.zeros((E,), jnp.int32), prev_r=jnp.zeros((E,), jnp.float32),
                    ep_ret=jnp.zeros((E,), jnp.float32), ep_len=jnp.zeros((E,), jnp.int32),
                    steps=jnp.int32(0), key=k_loop, bad_action=jnp.int32(0), nonfinite=jnp.int32(0))

    def train_iter(s, pa, pc):
        key, k_roll, k_upd = jax.random.split(s["key"], 3)
        params = prog.actor_view(s["learner"])
        perm_obs = (lambda o: o[..., pc]) if permute else (lambda o: o)

        def one(c, inp):
            obs, first, pa_, pr_, carry, env_state, ep_ret, ep_len, bad = c
            t, k = inp
            ka, ke = jax.random.split(k)
            o = perm_obs(obs)
            idx0 = s["steps"] + t * E
            a, carry2, aux = prog.act(params, carry, o, first, pa_, pr_, ka, idx0.astype(jnp.float32) / TOTAL)
            a = a.astype(jnp.int32)
            oob = (a < 0) | (a >= NUM_ACTIONS)
            bad = bad + jnp.sum(oob) + jnp.where(finite((carry2, aux)), 0, 1)
            a = jnp.where(oob, 0, a)
            env_a = pa[a] if permute else a
            nobs, env_state, r, done, info = jax.vmap(step_fn, in_axes=(0, 0, 0, None))(
                jax.random.split(ke, E), env_state, env_a, p)
            r = r.astype(jnp.float32)
            idx = idx0 + jnp.arange(E)
            ep_ret2, ep_len2 = ep_ret + r, ep_len + 1
            in_win = done & (idx >= win_start)
            q = jnp.clip(idx * 4 // steps_run, 0, 3)
            qoh = jax.nn.one_hot(q, 4) * done[:, None]
            ach = jnp.stack([info[k_] for k_ in ach_keys], -1) / 100.0
            out = dict(obs=o, first=first, action=a, reward=r, done=done, prev_action=pa_, prev_reward=pr_, aux=aux)
            stats = dict(win_ret=jnp.sum(ep_ret2 * in_win), win_n=jnp.sum(in_win),
                         win_ach=jnp.sum(ach * in_win[:, None], 0), win_len=jnp.sum(ep_len2 * in_win),
                         q_ret=jnp.sum(qoh * ep_ret2[:, None], 0), q_n=jnp.sum(qoh, 0))
            nd = 1 - done.astype(jnp.int32)
            c2 = (nobs, done, a * nd, r * nd, carry2, env_state, ep_ret2 * nd, ep_len2 * nd, bad)
            return c2, (out, stats)

        c0 = (s["obs"], s["first"], s["prev_a"], s["prev_r"], s["carry"], s["env_state"], s["ep_ret"], s["ep_len"],
              jnp.int32(0))
        (obs, first, pa_, pr_, carry, env_state, ep_ret, ep_len, bad), (batch, st) = jax.lax.scan(
            one, c0, (jnp.arange(T), jax.random.split(k_roll, T)))
        batch.update(carry0=s["carry"], last_obs=perm_obs(obs), last_first=first, last_carry=carry)
        steps = s["steps"] + T * E
        learner, cm = prog.update(s["learner"], batch, k_upd, steps.astype(jnp.float32) / TOTAL)
        nonfin = jnp.where(finite(learner) & finite(cm), 0, 1)
        st = jax.tree.map(lambda x: x.sum(0), st)
        st["open_episodes"] = jnp.sum(ep_len > 0)
        s = dict(s, learner=learner, carry=carry, env_state=env_state, obs=obs, first=first, prev_a=pa_,
                 prev_r=pr_, ep_ret=ep_ret, ep_len=ep_len, steps=steps, key=key,
                 bad_action=s["bad_action"] + bad, nonfinite=s["nonfinite"] + nonfin)
        cm = {k_: jnp.asarray(v, jnp.float32) for k_, v in cm.items()}
        return s, st, cm, s["bad_action"], s["nonfinite"]

    return init_seed, train_iter, n_iters, steps_run


def run(src, pool="search", seeds=(0,), permute=True, compile_cap_s=300.0, run_cap_s=None, log=print):
    """Grade one program on len(seeds) seeds vmapped on one chip. Returns a result dict."""
    t0 = time.time()
    phase = "static"
    try:
        cfg, err = static_check(src)
        if err:
            raise CandidateError("invalid", err, "static")
        phase = "load"
        try:
            prog = load(src)
        except Exception as e:
            raise CandidateError("runtime_error", f"module failed to load: {type(e).__name__}: {e}"[:800], "load")
        phase = "validate"
        validate_program(prog, cfg)
        K = len(seeds)
        keys, pa, pc = seed_material(pool, seeds)
        phase = "compile"
        tc = time.time()
        init_seed, train_iter, n_iters, steps_run = build(prog, cfg, permute)
        s = jax.jit(jax.vmap(init_seed))(keys, pa, pc)
        s = jax.tree.map(lambda x: jnp.array(x, dtype=x.dtype), s)
        compiled = jax.jit(jax.vmap(train_iter), donate_argnums=(0,)).lower(s, pa, pc).compile()
        compile_s = time.time() - tc
        if compile_s > compile_cap_s:
            raise CandidateError("timeout", f"init + compile took {compile_s:.0f}s; the limit is {compile_cap_s:.0f}s",
                                 "compile")
        log(f"compiled in {compile_s:.1f}s; {n_iters} iterations x {K} seeds; E={cfg['num_envs']} "
            f"T={cfg['rollout_len']}; {steps_run} steps per seed")
        phase = "train"
        W = dict(ret=np.zeros(K), n=np.zeros(K), len=np.zeros(K), ach=np.zeros((K, 22)))
        qr, qn = np.zeros((K, 4)), np.zeros((K, 4))
        cms, tr, open_eps = [], time.time(), None
        for it in range(n_iters):
            s, st, cm, bad, nonfin = compiled(s, pa, pc)
            if it % 10 == 0 or it == n_iters - 1:
                b, nf = jax.device_get((bad, nonfin))
                if np.any(nf):
                    raise CandidateError("nan", f"non-finite values in the learner state or metrics by iteration {it}",
                                         "train")
                if np.any(b):
                    raise CandidateError("invalid_output", "act produced out-of-range actions or non-finite "
                                         f"carry/aux by iteration {it}", "train")
            st, cm = jax.device_get((st, cm))
            W["ret"] += st["win_ret"]; W["n"] += st["win_n"]; W["len"] += st["win_len"]; W["ach"] += st["win_ach"]
            qr += st["q_ret"]; qn += st["q_n"]; open_eps = st["open_episodes"]
            cms.append(cm)
            el = time.time() - tr
            if run_cap_s and it + 1 >= max(5, n_iters // 10) and el / (it + 1) * n_iters > 1.25 * run_cap_s:
                raise CandidateError("timeout", f"projected training time {el / (it + 1) * n_iters:.0f}s is over "
                                     f"1.25x the limit {run_cap_s:.0f}s (stopped after {it + 1} of {n_iters} "
                                     "iterations)", "train")
            if it % 50 == 0:
                log(f"it {it}/{n_iters} {el:.0f}s")
        run_s = time.time() - tr
        if run_cap_s and run_s > run_cap_s:
            raise CandidateError("timeout", f"training took {run_s:.0f}s; the limit is {run_cap_s:.0f}s", "train")
    except CandidateError as e:
        return dict(status=e.status, message=e.message, phase=e.phase or phase, wall_s=round(time.time() - t0, 1))
    except Exception as e:
        msg = f"{type(e).__name__}: {e}"
        oom = any(x in msg for x in ("RESOURCE_EXHAUSTED", "Out of memory", "out of memory", "MemoryError"))
        status = "resource_exceeded" if oom else ("compile_error" if phase in ("validate", "compile")
                                                  else "runtime_error")
        return dict(status=status, message=msg[:1500], phase=phase, wall_s=round(time.time() - t0, 1))
    ret_pct = np.where(W["n"] > 0, 100 * W["ret"] / np.maximum(W["n"], 1) / MAX_REWARD, 0.0)
    succ = 100 * W["ach"] / np.maximum(W["n"], 1)[:, None]
    curve = 100 * qr / np.maximum(qn, 1) / MAX_REWARD
    try:
        peak = jax.devices()[0].memory_stats().get("peak_bytes_in_use", 0) / 2**30
    except Exception:
        peak = None
    from craftax.craftax_classic.constants import Achievement
    last = cms[int(0.9 * len(cms)):]
    diag = {k: float(np.mean([np.mean(c[k]) for c in last])) for k in last[0]} if last and last[0] else {}
    return dict(status="ok", harness=HARNESS_VERSION, pool=pool, seeds=list(seeds), num_seeds=K, config=cfg,
                permute=permute, steps_per_seed=steps_run,
                return_pct_per_seed=[float(x) for x in ret_pct],
                return_pct=float(ret_pct.mean()),
                return_pct_se=float(ret_pct.std(ddof=1) / math.sqrt(K)) if K > 1 else None,
                seeds_without_window_episodes=int((W["n"] == 0).sum()),
                window_episodes_per_seed=[int(x) for x in W["n"]],
                open_episodes_at_end=[int(x) for x in np.atleast_1d(open_eps)],
                success_pct=float(succ.mean()),
                success_pct_per_seed=[float(x) for x in succ.mean(1)],
                achievements={a.name.lower(): round(float(succ[:, a.value].mean()), 2) for a in Achievement},
                curve_return_pct=[round(float(x), 2) for x in curve.mean(0)],
                mean_episode_length=round(float(W["len"].sum() / max(W["n"].sum(), 1)), 1),
                candidate_metrics_last10pct=diag, compile_s=round(compile_s, 1), run_s=round(run_s, 1),
                s_per_seed=round(run_s / K, 1), peak_hbm_gib=round(peak, 2) if peak else None,
                wall_s=round(time.time() - t0, 1))
