"""Model choice by Thompson sampling over a model x writer table; adapters rotate within the chosen model.
(MOMO v7, per-parent Thompson over (tree, model, adapter): TreeAdapterSelector at the end of this module.)

A trial is one parent expanded by a model; a win is the parent's best valid child (children identical to the parent's
code excluded) beating the parent by more than eps (the re-grade noise floor; runner._finish). Each cell
(model m, writer w) -- w is the model that wrote the parent -- holds a Beta posterior over that win rate:

    prior mean  p_m (own writer)  or  rho * p_m (another model's states)
    strength    k_own             or  k_off
    p_m         model m's own win rate in its last exploration steps (10-12) in this run (spec home_prior)

Per job, PUCT picks the parents first; then each model draws ONE sample per writer present among the parents and
scores sum_w count(w) * draw(m, w); the highest score takes the job, on that model's next adapter (round-robin:
adapters of one model are interchangeable in our data, so the table is per model, not per adapter).
`uniform=True` picks the model uniformly at random instead (the control arm); records are kept either way.

Design note 2026-11-26 (proposal v7 + Fable review + replay on recorded data, rq4-local/rebut/analysis/momo_replay):
the adapter-level table of v7 was dropped (adapters interchangeable; its draws stayed wide), off-diagonal prior
strength lowered to 8 so those cells can move within 78 jobs, one draw per writer (not per parent).
"""
from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass, field

FORMAT = 'model-writer-v1'


@dataclass
class Adapter:
    name: str        # unique, e.g. 'gemma-s1-a12'
    model: str       # 'gemma' | 'qwen' | 'muse' | 'inkling' (must match pool writer tags)
    ref: str         # tar path (farms) or tinker sampler_path
    extra: dict = field(default_factory=dict)   # e.g. {'key_name': 'TAI'}


class TableSelector:
    def __init__(self, adapters: list[Adapter], home_prior: dict[str, float], *, rho: float = 0.5,
                 k_own: float = 20.0, k_off: float = 8.0, seed: int | None = None, uniform: bool = False):
        self.adapters = list(adapters)
        self.models = sorted({a.model for a in adapters})
        missing = [m for m in self.models if m not in home_prior]
        if missing:
            raise ValueError(f'home_prior has no rate for models {missing}')
        bad = {m: p for m, p in home_prior.items() if not 0.0 < float(p) < 1.0}
        if bad:
            raise ValueError(f'home_prior rates must be in (0, 1): {bad}')
        if not all(math.isfinite(float(x)) for x in (rho, k_own, k_off)) or not 0.0 < rho <= 1.0 \
                or k_own <= 0 or k_off <= 0:
            raise ValueError('need finite 0 < rho <= 1, k_own > 0, k_off > 0')
        if any('|' in m for m in self.models):
            raise ValueError("model tags must not contain '|' (checkpoint cell keys are 'model|writer')")
        self.p = {m: float(home_prior[m]) for m in self.models}
        self.rho, self.k_own, self.k_off, self.uniform = float(rho), float(k_own), float(k_off), bool(uniform)
        self.rng = random.Random(seed)
        self.rec: dict[tuple[str, str], list[int]] = {}          # (model, writer) -> [wins, trials]
        self.by_model = {m: [a for a in self.adapters if a.model == m] for m in self.models}
        self.rr = {m: 0 for m in self.models}

    # ------------------------------------------------------------------ posterior
    def prior(self, model: str, writer: str) -> tuple[float, float]:
        """(mean, strength). A writer that is not a model of this block (unknown tag) counts as another model's."""
        if writer == model:
            return self.p[model], self.k_own
        return self.rho * self.p[model], self.k_off

    def posterior(self, model: str, writer: str) -> tuple[float, float]:
        mu, k = self.prior(model, writer)
        w, n = self.rec.get((model, writer), (0, 0))
        return k * mu + w, k * (1.0 - mu) + (n - w)

    def mean(self, model: str, writer: str) -> float:
        a, b = self.posterior(model, writer)
        return a / (a + b)

    # ------------------------------------------------------------------ choice
    def choose_model(self, parent_writers: list[str], allowed_models: set[str] | None = None) -> str:
        models = [m for m in self.models if allowed_models is None or m in allowed_models]
        if not models:
            raise ValueError('no model available')
        if self.uniform:
            return self.rng.choice(models)
        counts = sorted(Counter(parent_writers).items()) or None
        best, best_score = None, float('-inf')
        for m in models:                         # fixed order: the RNG stream replays exactly after a resume
            if counts is None:                   # no parents (not used by the runner): own cell only
                score = self.rng.betavariate(*self.posterior(m, m))
            else:
                score = sum(c * self.rng.betavariate(*self.posterior(m, w)) for w, c in counts)
            if score > best_score:
                best, best_score = m, score
        return best

    def choose(self, parent_writers: list[str], allowed_models: set[str] | None = None) -> Adapter:
        return self.next_adapter(self.choose_model(parent_writers, allowed_models))

    def next_adapter(self, model: str) -> Adapter:
        """The model's next adapter (round-robin); call only when a job is actually dispatched to it."""
        ads = self.by_model[model]
        a = ads[self.rr[model] % len(ads)]
        self.rr[model] += 1
        return a

    def record(self, adapter: Adapter, parent_writer: str, win: bool) -> None:
        r = self.rec.setdefault((adapter.model, parent_writer), [0, 0])
        r[1] += 1
        r[0] += int(bool(win))

    # ------------------------------------------------------------------ persistence / reporting
    def to_dict(self) -> dict:
        return dict(format=FORMAT, cells={f'{m}|{w}': v for (m, w), v in sorted(self.rec.items())}, rr=dict(self.rr),
                    home_prior=self.p, rho=self.rho, k_own=self.k_own, k_off=self.k_off, uniform=self.uniform,
                    adapters={m: [[a.name, a.ref] for a in ads] for m, ads in self.by_model.items()})   # rr indexes these

    def load(self, d: dict) -> None:
        if d.get('format') != FORMAT:
            raise ValueError(f'checkpoint selector records have format {d.get("format")!r}, not {FORMAT!r} '
                             '(written by another selection rule): start a fresh out_dir')
        mine = self.to_dict()
        diff = [k for k in ('home_prior', 'rho', 'k_own', 'k_off', 'uniform', 'adapters') if d.get(k) != mine[k]]
        if diff:
            raise ValueError(f'checkpoint was written with another {diff}; the spec must match to resume')
        self.rec = {tuple(k.split('|', 1)): list(v) for k, v in d['cells'].items()}
        self.rr.update({m: int(v) for m, v in d.get('rr', {}).items() if m in self.rr})

    def table(self) -> dict:
        """Posterior mean and trials per cell, for summary.json."""
        writers = sorted(set(self.models) | {w for _, w in self.rec})
        return {f'{m} on {w}': dict(mean=round(self.mean(m, w), 4), trials=self.rec.get((m, w), [0, 0])[1],
                                    wins=self.rec.get((m, w), [0, 0])[0]) for m in self.models for w in writers}


TS_FORMAT = 'tree-adapter-ts-v1'


class TreeAdapterSelector:
    """MOMO v7 (selection.rule 'tree_adapter_ts'): per-PARENT Thompson sampling over (tree, model, adapter) cells.

    A trial is one parent group (1 parent x `children` programs) expanded by one adapter; the win rule is the table
    selector's (runner: best valid child, re-emitted pool code excluded, beats the parent by > eps). The cell of
    (tree t, adapter a) is a Beta posterior:

        mu0(t, a) = p0[owner(t)] * (1 if model(a) == owner(t) else rho)      # p0 = selection.home_prior
        (off_prior 'model', MOMO v8: an adapter of ANOTHER model starts at rho * p0[model(a)], its own model's
         home rate, as v6's table did; 'owner', the default, is the line above. Own-model cells are the same.)
        (adapters of one model start equal on every tree: no own-seed bias)
        sharing across trees, per adapter a, with the (faded) counts w, n of all its cells:
            W_a = sum_t w[t, a]      N_a = sum_t n[t, a]      mbar_a = mean_t mu0(t, a)
            pooled_a = (k * mbar_a + W_a) / (k + N_a)         # the adapter's pooled posterior mean
            lam_a    = pool_share * N_a / (N_a + k)           # weight of the pooled evidence (0 with no trials)
        mu(t, a)  = (1 - lam_a) * mu0(t, a) + lam_a * pooled_a
        posterior = Beta(k * mu + w[t, a],  k * (1 - mu) + n[t, a] - w[t, a])

    so an adapter that fails on some trees (a broken one) has its prior mean pulled down on every tree, while a cell's
    own evidence still decides once it has more than ~k trials. Fading: when a cell gets an outcome its accumulated
    counts are first multiplied by gamma (cells that are not updated keep theirs). Draw: one sample from every cell of
    the parent's tree, the largest wins, over ALL adapters: the draw never looks at capacity or failures (the runner
    makes a drawn job wait for room instead). No rotation, no fixed adapter.

    Prior strength per cell (optional k_own / k_off, the table selector's v6 pair; MOMO v7 no-warmup): a cell of
    an adapter on a tree of ITS OWN model has strength k_own, every other cell (another model's tree, an unknown
    tree) k_off:
        k(t, a)   = k_own if model(a) == owner(t) else k_off
        posterior = Beta(k(t, a) * mu + w[t, a],  k(t, a) * (1 - mu) + n[t, a] - w[t, a])
    and the adapter-level pooling above uses kbar_a = mean_t k(t, a) (the mean over the block's trees, exactly as
    mbar_a is the mean of mu0) in place of k. Without them both equal k and everything above is unchanged, bit for
    bit; the checkpoint then keeps its old form (key 'k').
    """

    def __init__(self, adapters: list[Adapter], home_prior: dict[str, float], tree_owner: dict[str, str], *,
                 rho: float = 0.5, k: float = 4.0, gamma: float = 0.9, pool_share: float = 1.0,
                 seed: int | None = None, k_own: float | None = None, k_off: float | None = None,
                 off_prior: str = 'owner'):
        self.adapters = list(adapters)
        self.by_name = {a.name: a for a in self.adapters}
        self.models = sorted({a.model for a in adapters})
        self.tree_owner = dict(tree_owner)
        need = set(self.models) | set(self.tree_owner.values())
        missing = sorted(m for m in need if m not in home_prior)
        if missing:
            raise ValueError(f'home_prior has no rate for models {missing}')
        bad = {m: p for m, p in home_prior.items() if not 0.0 < float(p) < 1.0}
        if bad:
            raise ValueError(f'home_prior rates must be in (0, 1): {bad}')
        k_own, k_off = (k if k_own is None else k_own), (k if k_off is None else k_off)
        if not all(math.isfinite(float(x)) for x in (rho, k, k_own, k_off, gamma, pool_share)) or not 0.0 < rho <= 1.0 \
                or k <= 0 or k_own <= 0 or k_off <= 0 or not 0.0 < gamma <= 1.0 or not 0.0 <= pool_share <= 1.0:
            raise ValueError('need finite 0 < rho <= 1, k > 0 (k_own > 0, k_off > 0), 0 < gamma <= 1, '
                             '0 <= pool_share <= 1')
        if any('|' in x for x in list(self.by_name) + list(self.tree_owner)):
            raise ValueError("tree ids and adapter names must not contain '|' (checkpoint cell keys are 'tree|adapter')")
        self.p = {m: float(home_prior[m]) for m in sorted(need)}
        self.rho, self.k, self.gamma, self.pool_share = float(rho), float(k), float(gamma), float(pool_share)
        self.k_own, self.k_off = float(k_own), float(k_off)   # (both = k unless given)
        self.split_k = self.k_own != self.k_off or self.k_own != self.k
        if off_prior not in ('owner', 'model'):
            raise ValueError("off_prior must be 'owner' or 'model'")
        self.off_prior = off_prior
        self.rng = random.Random(seed)
        self.rec: dict[tuple[str, str], list[float]] = {}     # (tree, adapter name) -> faded [wins, trials]
        self.raw: dict[tuple[str, str], list[int]] = {}       # the same, unfaded (reporting only)

    # ------------------------------------------------------------------ posterior
    def mu0(self, tree: str, adapter: Adapter) -> float:
        """A tree this block does not know (no owner) counts as another model's tree for every adapter."""
        owner = self.tree_owner.get(tree)
        if owner is None or (self.off_prior == 'model' and adapter.model != owner):
            return self.rho * self.p[adapter.model]      # off_prior 'model': the guest model's OWN home rate (v6)
        return self.p[owner] * (1.0 if adapter.model == owner else self.rho)

    def strength(self, tree: str, adapter: Adapter) -> float:
        """The cell's prior strength: k_own on a tree of the adapter's own model, else k_off (both k by default)."""
        return self.k_own if self.tree_owner.get(tree) == adapter.model else self.k_off

    def pooled_strength(self, adapter: Adapter) -> float:
        """kbar_a: the mean cell strength of the adapter over the block's trees (k when k_own == k_off)."""
        if self.k_own == self.k_off:
            return self.k_own                    # exactly, not a float mean of equal numbers
        trees = list(self.tree_owner) or [None]
        return sum(self.strength(t, adapter) for t in trees) / len(trees)

    def pooled(self, adapter: Adapter) -> tuple[float, float]:
        """(the adapter's pooled posterior mean over all trees, its pooled faded trials N_a)."""
        W = sum(v[0] for (_, a), v in self.rec.items() if a == adapter.name)
        N = sum(v[1] for (_, a), v in self.rec.items() if a == adapter.name)
        trees = list(self.tree_owner) or [None]
        mbar = sum(self.mu0(t, adapter) for t in trees) / len(trees)
        kbar = self.pooled_strength(adapter)
        return (kbar * mbar + W) / (kbar + N), N

    def prior_mean(self, tree: str, adapter: Adapter) -> float:
        pm, N = self.pooled(adapter)
        lam = self.pool_share * N / (N + self.pooled_strength(adapter))
        return (1.0 - lam) * self.mu0(tree, adapter) + lam * pm

    def posterior(self, tree: str, adapter: Adapter) -> tuple[float, float]:
        mu = self.prior_mean(tree, adapter)
        k = self.strength(tree, adapter)
        w, n = self.rec.get((tree, adapter.name), (0.0, 0.0))
        return k * mu + w, k * (1.0 - mu) + (n - w)

    def mean(self, tree: str, adapter: Adapter) -> float:
        a, b = self.posterior(tree, adapter)
        return a / (a + b)

    # ------------------------------------------------------------------ choice
    def choose(self, tree: str, allowed_models: set[str] | None = None) -> Adapter:
        """The adapter for one parent of `tree`: the largest of one sample per cell, over all adapters.
        allowed_models (MOMO v8-fast fill_idle's redraw): only the cells of adapters of these models are sampled."""
        best, best_draw = None, float('-inf')
        for a in self.adapters:                  # fixed order, every cell sampled: the RNG stream replays exactly
            if allowed_models is not None and a.model not in allowed_models:
                continue
            draw = self.rng.betavariate(*self.posterior(tree, a))
            if draw > best_draw:
                best, best_draw = a, draw
        if best is None:
            raise ValueError(f'no adapter of the models {sorted(allowed_models or ())}')
        return best

    def record(self, tree: str, adapter: Adapter, win: bool) -> None:
        r = self.rec.setdefault((tree, adapter.name), [0.0, 0.0])
        r[0], r[1] = r[0] * self.gamma + float(bool(win)), r[1] * self.gamma + 1.0
        raw = self.raw.setdefault((tree, adapter.name), [0, 0])
        raw[0] += int(bool(win))
        raw[1] += 1

    # ------------------------------------------------------------------ persistence / reporting
    def to_dict(self) -> dict:
        return dict(format=TS_FORMAT, cells={f'{t}|{a}': v for (t, a), v in sorted(self.rec.items())},
                    raw={f'{t}|{a}': v for (t, a), v in sorted(self.raw.items())},
                    home_prior=self.p, rho=self.rho, gamma=self.gamma, pool_share=self.pool_share,
                    # one strength: the v7 form ('k'); k_own / k_off given and different from it: those two
                    **(dict(k_own=self.k_own, k_off=self.k_off) if self.split_k else dict(k=self.k)),
                    **(dict(off_prior=self.off_prior) if self.off_prior != 'owner' else {}),   # ('owner': v7 form)
                    tree_owner=self.tree_owner, adapters=[[a.name, a.model, a.ref] for a in self.adapters])

    @staticmethod
    def _strengths(d: dict) -> tuple:
        """(k_own, k_off) of a checkpoint's selector records in either form."""
        return d.get('k_own', d.get('k')), d.get('k_off', d.get('k'))

    def load(self, d: dict) -> None:
        if d.get('format') != TS_FORMAT:
            raise ValueError(f'checkpoint selector records have format {d.get("format")!r}, not {TS_FORMAT!r} '
                             '(written by another selection rule): start a fresh out_dir')
        mine = self.to_dict()
        diff = [key for key in ('home_prior', 'rho', 'gamma', 'pool_share', 'tree_owner', 'adapters')
                if d.get(key) != mine[key]]
        if self._strengths(d) != (self.k_own, self.k_off):
            diff.append('k (k_own / k_off)')
        if d.get('off_prior', 'owner') != self.off_prior:
            diff.append('off_prior')
        if diff:
            raise ValueError(f'checkpoint was written with another {diff}; the spec must match to resume')
        self.rec = {tuple(key.split('|', 1)): [float(x) for x in v] for key, v in d['cells'].items()}
        self.raw = {tuple(key.split('|', 1)): [int(x) for x in v] for key, v in d.get('raw', {}).items()}

    def table(self) -> dict:
        """summary.json: per adapter its pooled mean and raw trials; per tried cell its posterior mean and raw counts."""
        out = {}
        for a in self.adapters:
            pm, _ = self.pooled(a)
            cells = {t: dict(mean=round(self.mean(t, a), 4), trials=r[1], wins=r[0])
                     for (t, name), r in sorted(self.raw.items()) if name == a.name}
            out[a.name] = dict(model=a.model, pooled_mean=round(pm, 4), trials=sum(c['trials'] for c in cells.values()),
                               wins=sum(c['wins'] for c in cells.values()), trees=cells)
        return out
