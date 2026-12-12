"""One PUCT pool built from a block's step-12 trees, with a per-state job cap for asynchronous jobs.

The selection rule and the update rule follow ttt_discover.tinker_utils.sampler.PUCTSampler (the sampler the tvg runs
use) exactly, with three changes for MOMO:

* the pool is the union of several trees (snapshot files puct_sampler_step_NNNNNN.json); visit counts n, best-reachable
  values m and the total T are merged (T = sum), so each state keeps its history;
* job cap: a state held by `pending_cap` in-flight jobs is not selectable; the PUCT score itself is the sampler's
  (no virtual loss: held states score as if free, user decision 2026-11-26), so with cap 2 a strong batch is usually
  taken by two jobs in a row, each with its own model draw;
* each state carries its writer model (state['origin'], else the source tree's owner) and source tree.

States are kept as plain dicts (the snapshot format), so this module has no dependency on ttt_discover. Values are
higher-is-better, as in the snapshots (Erdős: -C5; circuit: 1/(1+cost)).
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

import numpy as np


@dataclass
class TreeSource:
    path: str          # puct_sampler_step_000012.json
    tree_id: str       # e.g. 'circuit-gemma-s1'
    owner: str         # model that grew it, e.g. 'gemma'


@dataclass
class ChildResult:
    """One graded child of a parent. value is None when the child is invalid."""
    code: str
    value: float | None
    construction: list | None = None
    observation: str = ''
    timestep: int | None = None
    # where it was graded ({grading_farm, grading_host_class, grading_cpu_model}, when the grading result says so);
    # kept on the pool state of a child that enters the pool. None = unknown (older expanders / shims).
    grading: dict | None = None


@dataclass
class ParentResult:
    parent_id: str
    children: list[ChildResult] = field(default_factory=list)
    # MOMO-train: the parent's rollout group for the trainer (backends.TrainGroup), None when not captured. Not
    # used by the pool; the runner persists it per job (out_dir/groups/<job>.pkl) before the commit.
    trajectory: object = field(default=None, repr=False, compare=False)
    # Logging only (jobs.jsonl): wall-clock epoch seconds of this parent's group, {t_dispatch, t_gen_done, t_graded}
    # (a value is None when the expander cannot know it). Never read by the pool, the selector or a checkpoint.
    timing: dict | None = field(default=None, repr=False, compare=False)


class Pool:
    def __init__(self, states: list[dict], initial_ids: set[str], n: dict, m: dict, T: int,
                 writer: dict[str, str], tree: dict[str, str], *, puct_c: float = 1.0, topk_children: int = 2,
                 max_buffer_size: int = 9000, pending_cap: int = 1, elite_per_job: int = 1,
                 tree_T: dict[str, int] | None = None, tree_quota: dict[str, int] | None = None):
        self.states = states
        self.by_id = {s['id']: s for s in states}
        self.initial_ids = set(initial_ids)
        self.n = dict(n)
        self.m = {k: float(v) for k, v in m.items()}
        self.T = int(T)
        # per-tree totals (own-tree PUCT, select_tree); None = a checkpoint written before they were kept
        self.tree_T = {k: int(v) for k, v in tree_T.items()} if tree_T is not None else None
        self.writer = dict(writer)
        self.tree = dict(tree)
        self.pending: dict[str, int] = {}
        self.puct_c = puct_c
        self.topk_children = topk_children
        self.max_buffer_size = max_buffer_size
        self.pending_cap = pending_cap
        self.elite_per_job = elite_per_job
        # tree bias: {tree_id: q} = at least q of every job's parents come from that tree (its own PUCT), the rest
        # from the merged pool as usual. Empty = plain v8.
        self.tree_quota = {str(t): int(q) for t, q in (tree_quota or {}).items()}
        self._children_map: dict[str, set[str]] | None = None
        self._codes = {s.get('code') for s in states if s.get('code')}

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_trees(cls, sources: list[TreeSource], **kw) -> 'Pool':
        states, initial_ids, n, m, T, writer, tree, tree_T = [], set(), {}, {}, 0, {}, {}, {}
        for src in sources:
            snap = json.load(open(src.path))
            for s in snap['states']:
                if s['id'] in tree:
                    first = next(x for x in states if x['id'] == s['id'])
                    if (first.get('code'), first.get('value')) == (s.get('code'), s.get('value')):
                        continue   # a shared seed state (qubit: all seeds start from the same 120-state pool): keep one,
                        #            owned by the first tree; its visit counts still merge by id below
                    raise ValueError(f'state id {s["id"]} appears in two trees ({tree[s["id"]]}, {src.tree_id}) '
                                     f'with different content')
                states.append(s)
                tree[s['id']] = src.tree_id
                writer[s['id']] = s.get('origin') or src.owner
            initial_ids |= {s['id'] for s in snap.get('initial_states', [])}
            for k, v in (snap.get('puct_n') or {}).items():
                n[k] = n.get(k, 0) + int(v)
            for k, v in (snap.get('puct_m') or {}).items():
                m[k] = max(m.get(k, float('-inf')), float(v))
            T += int(snap.get('puct_T') or 0)
            tree_T[src.tree_id] = int(snap.get('puct_T') or 0)
        return cls(states, initial_ids, n, m, T, writer, tree, tree_T=tree_T, **kw)

    # ------------------------------------------------------------------ selection
    def _value(self, s: dict) -> float:
        v = s.get('value')
        return float(v) if v is not None else float('-inf')

    def _children(self) -> dict[str, set[str]]:
        if self._children_map is None:
            cm: dict[str, set[str]] = {}
            for s in self.states:
                for p in (s.get('parents') or []):
                    if p.get('id'):
                        cm.setdefault(str(p['id']), set()).add(s['id'])
            self._children_map = cm
        return self._children_map

    def lineage(self, s: dict) -> set[str]:
        """Ancestors (the state's parents list) plus all descendants, as PUCTSampler._get_full_lineage."""
        out = {s['id']} | {str(p['id']) for p in (s.get('parents') or []) if p.get('id')}
        cm, queue = self._children(), [s['id']]
        seen = {s['id']}
        while queue:
            sid = queue.pop()
            for c in cm.get(sid, ()):
                if c not in seen:
                    seen.add(c); out.add(c); queue.append(c)
        return out

    def scores(self, tree: str | None = None) -> list[tuple[float, float, dict]]:
        """PUCT scores, best first. tree=None: the merged pool (v6). tree=<id>: that tree's OWN PUCT: candidates,
        rank prior P, value scale and T are restricted to the tree's states (n and m are per state, so they are the
        tree's already); on a one-tree pool the two are identical."""
        if tree is None:
            cand, T = self.states, self.T
        else:
            if self.tree_T is None:
                raise ValueError('this pool has no per-tree totals (checkpoint from an older MOMO): own-tree PUCT '
                                 'needs a fresh out_dir')
            cand, T = [s for s in self.states if self.tree.get(s['id']) == tree], self.tree_T.get(tree, 0)
            if not cand:
                return []
        vals = np.array([self._value(s) for s in cand])
        mask = np.array([s['id'] not in self.initial_ids for s in cand])
        v = vals[mask] if mask.any() else vals
        v = v[np.isfinite(v)]
        scale = float(max(np.max(v) - np.min(v), 1e-6)) if v.size else 1.0
        ranks = np.argsort(np.argsort(-vals))
        P = (len(vals) - ranks).astype(np.float64)
        P /= P.sum()
        sqrtT = math.sqrt(1.0 + T)                       # the sampler's score: no virtual loss (held states are capped)
        out = []
        for i, s in enumerate(cand):
            n = self.n.get(s['id'], 0)
            Q = self.m.get(s['id'], vals[i]) if n > 0 else vals[i]
            bonus = self.puct_c * scale * P[i] * sqrtT / (1.0 + n)
            out.append((Q + bonus, vals[i], s))
        out.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return out

    def select(self, k: int, blocked: set[str] | None = None) -> list[dict]:
        """k parents: elite_per_job top-value states first, then each tree_quota tree's own PUCT up to its quota
        (counting parents of that tree already picked), then the merged PUCT; skip states at the pending cap; at most one
        parent per lineage within the job. Does NOT reserve (call reserve()). blocked: state ids that may not be
        picked (the lineages of parents the job already has: MOMO v8 refilling a job's slots after --resume)."""
        free = lambda s: self.pending.get(s['id'], 0) < self.pending_cap
        scored = self.scores()
        picked, blocked = [], set(blocked or ())
        if self.elite_per_job > 0:
            by_value = sorted((e for e in scored if e[2]['id'] not in self.initial_ids
                               and (e[2].get('code') or '').strip()), key=lambda e: e[1], reverse=True)
            # the elite slots come out of the slots the tree quota leaves free (quota = k: no elite slot)
            n_elite = min(self.elite_per_job, max(0, k - sum(self.tree_quota.values())))
            for _, _, s in by_value:
                if len(picked) >= n_elite:
                    break
                if s['id'] in blocked or not free(s):
                    continue
                picked.append(s); blocked |= self.lineage(s)
        for t, q in self.tree_quota.items():
            want = min(q, k - len(picked)) - sum(1 for s in picked if self.tree.get(s['id']) == t)
            for _, _, s in (self.scores(t) if want > 0 else ()):
                if want <= 0:
                    break
                if s['id'] in blocked or not free(s):
                    continue
                picked.append(s); blocked |= self.lineage(s); want -= 1
        for _, _, s in scored:
            if len(picked) >= k:
                break
            if s['id'] in blocked or not free(s):
                continue
            picked.append(s); blocked |= self.lineage(s)
        return picked

    def select_tree(self, tree: str, k: int) -> list[dict]:
        """One tree-step of `tree` on its own PUCT (scores(tree)): k parents, at most one per lineage, no elite slot
        and no pending cap (the schedule selects a tree's step only when none of its jobs is in flight)."""
        picked, blocked = [], set()
        for _, _, s in self.scores(tree):
            if len(picked) >= k:
                break
            if s['id'] in blocked:
                continue
            picked.append(s); blocked |= self.lineage(s)
        return picked

    def select_tree_step(self, tree: str, k: int, per_job: int) -> list[list[dict]]:
        """One tree-step of `tree` split into jobs of per_job parents: select_tree(tree, k) in order, so no two of
        the step's parents share a lineage. A tree too small for that fills the rest allowing a lineage (or a state)
        again in ANOTHER job of the step, never within a job. Returns the non-empty jobs."""
        scored = [s for _, _, s in self.scores(tree)]
        n_jobs = -(-k // per_job)
        jobs, blocked = [[] for _ in range(n_jobs)], [set() for _ in range(n_jobs)]
        step_blocked, total = set(), 0
        for strict in (True, False):
            for s in scored:
                if total >= k:
                    break
                if strict and s['id'] in step_blocked:
                    continue
                for j in range(n_jobs):
                    if len(jobs[j]) < min(per_job, k - per_job * j) and s['id'] not in blocked[j]:
                        lin = self.lineage(s)
                        jobs[j].append(s); blocked[j] |= lin; step_blocked |= lin; total += 1
                        break
        return [j for j in jobs if j]

    def tree_best(self, tree: str) -> float:
        return max((self._value(s) for s in self.states if self.tree.get(s['id']) == tree), default=float('-inf'))

    def reserve(self, ids: list[str]) -> None:
        for i in ids:
            self.pending[i] = self.pending.get(i, 0) + 1

    def release(self, ids: list[str]) -> None:
        for i in ids:
            c = self.pending.get(i, 0) - 1
            if c > 0:
                self.pending[i] = c
            else:
                self.pending.pop(i, None)

    # ------------------------------------------------------------------ update
    def check_results(self, results: list[ParentResult], parent_ids: list[str]) -> None:
        """Raise (before anything is mutated) unless `results` holds one entry per job parent, all in the pool."""
        got = [pr.parent_id for pr in results]
        if sorted(got) != sorted(parent_ids):
            raise ValueError(f'results for parents {got} do not match the job parents {parent_ids}')
        missing = [i for i in got if i not in self.by_id]
        if missing:
            raise ValueError(f'results for parents not in the pool: {missing}')

    def commit(self, results: list[ParentResult], writer_model: str | dict[str, str], job_id: str = '') -> list[dict]:
        """Apply one job's graded children (PUCTSampler.update_states semantics per parent).
        writer_model: the job's model, or {parent id: model} when the job's parents were expanded by several models.
        Returns the new states added to the pool."""
        added = []
        per_parent = None if isinstance(writer_model, str) else writer_model
        for pr in results:
            parent = self.by_id[pr.parent_id]
            if per_parent is not None:
                writer_model = per_parent[pr.parent_id]
            anc = [parent['id']] + [str(p['id']) for p in (parent.get('parents') or []) if p.get('id')]
            valid = [c for c in pr.children if c.value is not None]
            if valid:
                best = max(c.value for c in valid)
                self.m[parent['id']] = max(self.m.get(parent['id'], best), best)
            # The sampler counts one visit per rollout (update_states per valid child, record_failed_rollout per
            # failed one), so a parent group of 32 adds 32 to the parent, its ancestors and T, as in the step-12 trees.
            k = max(1, len(pr.children))
            for a in anc:
                self.n[a] = self.n.get(a, 0) + k
            self.T += k
            if self.tree_T is not None:
                t = self.tree.get(parent['id'], '?')
                self.tree_T[t] = self.tree_T.get(t, 0) + k
            valid.sort(key=lambda c: c.value, reverse=True)
            for c in valid[:self.topk_children] if self.topk_children > 0 else valid:
                if c.code and c.code in self._codes:
                    continue
                pv = self._value(parent)
                child = {
                    'id': f'{job_id}:{pr.parent_id[:8]}:{len(self.states)}' if job_id else f'momo-{len(self.states)}',
                    'code': c.code, 'value': float(c.value), 'construction': c.construction,
                    'observation': c.observation, 'origin': writer_model, 'type': parent.get('type', 'State'),
                    'timestep': c.timestep if c.timestep is not None else int(parent.get('timestep', -1)) + 1,
                    'parents': [{'id': parent['id'], 'timestep': parent.get('timestep')}] + list(parent.get('parents') or []),
                    'parent_values': [pv] + list(parent.get('parent_values') or []),
                }
                if c.grading:
                    child['grading'] = dict(c.grading)
                self.states.append(child); self.by_id[child['id']] = child
                self.writer[child['id']] = writer_model
                self.tree[child['id']] = self.tree.get(parent['id'], '?')
                if c.code:
                    self._codes.add(c.code)
                added.append(child)
        if added:
            self._children_map = None
            self._trim()
        return added

    def _trim(self) -> None:
        if len(self.states) <= self.max_buffer_size:
            return
        keep = {s['id'] for s in self.states if s['id'] in self.initial_ids}
        keep |= {s['id'] for s in self.states if self.pending.get(s['id'])}
        for s in sorted(self.states, key=self._value, reverse=True):
            if len(keep) >= self.max_buffer_size:
                break
            keep.add(s['id'])
        self.states = [s for s in self.states if s['id'] in keep]
        self.by_id = {s['id']: s for s in self.states}

    # ------------------------------------------------------------------ queries / persistence
    def best(self) -> dict:
        return max(self.states, key=self._value)

    def to_dict(self) -> dict:
        return dict(states=self.states, initial_ids=sorted(self.initial_ids), puct_n=self.n, puct_m=self.m,
                    puct_T=self.T, writer=self.writer, tree=self.tree,
                    **(dict(tree_T=self.tree_T) if self.tree_T is not None else {}),
                    params=dict(puct_c=self.puct_c, topk_children=self.topk_children,
                                max_buffer_size=self.max_buffer_size, pending_cap=self.pending_cap,
                                elite_per_job=self.elite_per_job,
                                **(dict(tree_quota=self.tree_quota) if self.tree_quota else {})))

    @classmethod
    def from_dict(cls, d: dict) -> 'Pool':
        return cls(d['states'], set(d['initial_ids']), d['puct_n'], d['puct_m'], d['puct_T'], d['writer'],
                   d['tree'], tree_T=d.get('tree_T'), **d.get('params', {}))


def atomic_write_json(path: str, obj) -> None:
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f)
    os.replace(tmp, path)
