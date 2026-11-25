"""Hierarchical Thompson sampling over adapters.

Each adapter keeps two Beta records: one for parents written by its own model ('own'), one for parents written by
another model ('other'). A trial is one parent expanded by the adapter; a win is that parent's best valid child
beating the parent by more than `eps`. Each record's prior is its model's pooled record of the same kind (all of the
model's adapters), with prior strength K, so at the start every adapter of every model has the same prior (uniform
choice), models separate first (their adapters share evidence), adapters within a model separate only on their own
evidence, and a home-tree effect appears only if the own/other records diverge.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field


@dataclass
class Adapter:
    name: str        # unique, e.g. 'gemma-s1-a12'
    model: str       # 'gemma' | 'qwen' | 'muse' | 'inkling-mini' (must match pool writer tags)
    ref: str         # tar path (farms) or tinker sampler_path
    extra: dict = field(default_factory=dict)   # e.g. {'api_key_env': 'TINKER_API_KEY_2'}


class ThompsonSelector:
    def __init__(self, adapters: list[Adapter], K: float = 20.0, seed: int | None = None):
        self.adapters = adapters
        self.K = float(K)
        self.rng = random.Random(seed)
        self.rec = {(a.name, kind): [0, 0] for a in adapters for kind in ('own', 'other')}   # [wins, trials]

    def kind_for(self, adapter: Adapter, parent_writers: list[str]) -> str:
        own = sum(1 for w in parent_writers if w == adapter.model)
        return 'own' if own * 2 > len(parent_writers) else 'other'

    def prior_rate(self, model: str, kind: str) -> float:
        w = sum(self.rec[(a.name, kind)][0] for a in self.adapters if a.model == model)
        n = sum(self.rec[(a.name, kind)][1] for a in self.adapters if a.model == model)
        return (w + 1.0) / (n + 2.0)

    def posterior(self, a: Adapter, kind: str) -> tuple[float, float]:
        p = self.prior_rate(a.model, kind)
        w, n = self.rec[(a.name, kind)]
        return self.K * p + w, self.K * (1.0 - p) + (n - w)

    def choose(self, parent_writers: list[str], allowed_models: set[str] | None = None) -> Adapter:
        best, best_draw = None, -1.0
        for a in self.adapters:
            if allowed_models is not None and a.model not in allowed_models:
                continue
            alpha, beta = self.posterior(a, self.kind_for(a, parent_writers))
            d = self.rng.betavariate(alpha, beta)
            if d > best_draw:
                best, best_draw = a, d
        if best is None:
            raise ValueError('no adapter available')
        return best

    def record(self, adapter: Adapter, parent_writer: str, win: bool) -> None:
        kind = 'own' if parent_writer == adapter.model else 'other'
        r = self.rec[(adapter.name, kind)]
        r[1] += 1
        r[0] += int(bool(win))

    def to_dict(self) -> dict:
        return {f'{k[0]}|{k[1]}': v for k, v in self.rec.items()}

    def load(self, d: dict) -> None:
        for key, v in d.items():
            name, kind = key.rsplit('|', 1)
            if (name, kind) in self.rec:
                self.rec[(name, kind)] = list(v)

    def model_share(self) -> dict[str, float]:
        """Expected share of jobs per model under the current posteriors (Monte Carlo), for logging."""
        counts: dict[str, int] = {}
        for _ in range(2000):
            a = self.choose([])
            counts[a.model] = counts.get(a.model, 0) + 1
        return {m: c / 2000 for m, c in counts.items()}
