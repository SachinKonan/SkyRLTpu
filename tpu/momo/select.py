"""Model choice by Thompson sampling over a model x writer table; adapters rotate within the chosen model.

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
