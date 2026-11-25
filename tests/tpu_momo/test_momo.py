"""CPU tests for the MOMO pool, Thompson selector and async runner (fakes only, no hardware)."""
import asyncio
import json
import os
import random
from collections import Counter

import pytest

from tpu.momo.pool import ChildResult, ParentResult, Pool, TreeSource
from tpu.momo.runner import Expander, MomoRunner, RunConfig
from tpu.momo.select import Adapter, ThompsonSelector


def make_tree(path, tree_id, owner, n_roots=4, depth=3, branch=2, base=0.5, seed=0):
    """A small snapshot in the puct_sampler_step format: roots + a few generations, origin = owner."""
    rng = random.Random(seed)
    states, n, m = [], {}, {}
    roots = [dict(id=f'{tree_id}-r{i}', code='', value=0.0, parents=[], parent_values=[], timestep=-1, origin=None,
                  construction=None, observation='', type='State') for i in range(n_roots)]
    states += roots
    frontier = [(r, []) for r in roots]
    k = 0
    for t in range(depth):
        new = []
        for parent, anc in frontier:
            for _ in range(branch):
                k += 1
                v = base + 0.01 * t + rng.random() * 0.01
                s = dict(id=f'{tree_id}-s{k}', code=f'{tree_id} prog {k}', value=v,
                         parents=[{'id': parent['id'], 'timestep': parent['timestep']}] + anc,
                         parent_values=[parent['value']], timestep=t, origin=owner, construction=None,
                         observation='', type='State')
                states.append(s)
                new.append((s, s['parents']))
                n[parent['id']] = n.get(parent['id'], 0) + 1
                m[parent['id']] = max(m.get(parent['id'], v), v)
        frontier = new[:6]
    snap = dict(step=12, states=states, initial_states=roots, puct_n=n, puct_m=m, puct_T=sum(n.values()))
    json.dump(snap, open(path, 'w'))
    return TreeSource(str(path), tree_id, owner)


@pytest.fixture
def pool_sources(tmp_path):
    out = []
    for i, (owner, base) in enumerate([('gemma', 0.6), ('gemma', 0.58), ('qwen', 0.55), ('qwen', 0.5)]):
        out.append(make_tree(tmp_path / f't{i}.json', f'{owner}{i}', owner, base=base, seed=i))
    return out


class FakeExpander(Expander):
    """Children improve on the parent with model-specific probability; checks invariants at expand time."""
    def __init__(self, pool_ref, p_win, checks, seed=0, fail_every=0):
        self.pool_ref, self.p_win, self.checks = pool_ref, p_win, checks
        self.rng = random.Random(seed)
        self.calls = 0
        self.fail_every = fail_every

    async def expand(self, adapter, parents, children):
        pool = self.pool_ref[0]
        self.calls += 1
        ids = [p['id'] for p in parents]
        self.checks['max_pending'] = max(self.checks.get('max_pending', 0), max(pool.pending[i] for i in ids))
        lineages = [pool.lineage(p) for p in parents]
        for i in range(len(parents)):
            for j in range(i + 1, len(parents)):
                if parents[j]['id'] in lineages[i]:
                    self.checks['lineage_violation'] = True
        await asyncio.sleep(self.rng.random() * 0.01)
        if self.fail_every and self.calls % self.fail_every == 0:
            raise RuntimeError('farm hiccup')
        out = []
        for p in parents:
            pv = float(p['value'] or 0.0)
            kids = []
            for c in range(children):
                if self.rng.random() < 0.2:
                    kids.append(ChildResult(code='', value=None))
                    continue
                better = self.rng.random() < self.p_win[adapter.model] / children * 4
                v = pv + (0.001 if better else -0.001 * self.rng.random())
                kids.append(ChildResult(code=f'{adapter.name}:{p["id"]}:{c}:{self.rng.random()}', value=v))
            out.append(ParentResult(p['id'], kids))
        return out


def adapters():
    return [Adapter(f'{m}-a{i}', m, f'/tars/{m}{i}.tar') for m in ('gemma', 'qwen') for i in range(3)]


def build(pool_sources, budget, p_win=None, cap=1, seed=0, ckpt=None, fail_every=0, max_out=6):
    pool = Pool.from_trees(pool_sources, pending_cap=cap)
    checks = {}
    ref = [pool]
    p_win = p_win or {'gemma': 0.5, 'qwen': 0.1}
    exps = {m: FakeExpander(ref, p_win, checks, seed=seed + k, fail_every=fail_every) for k, m in enumerate(('gemma', 'qwen'))}
    cfg = RunConfig(budget_programs=budget, parents_per_job=8, children=32, max_outstanding=max_out,
                    checkpoint_path=ckpt, checkpoint_every=1)
    sel = ThompsonSelector(adapters(), K=20, seed=seed)
    return MomoRunner(pool, sel, exps, {'gemma': 3, 'qwen': 3}, cfg), checks, ref


def test_merge_keeps_counts_and_writers(pool_sources):
    pool = Pool.from_trees(pool_sources)
    snaps = [json.load(open(s.path)) for s in pool_sources]
    assert len(pool.states) == sum(len(s['states']) for s in snaps)
    assert pool.T == sum(s['puct_T'] for s in snaps)
    owners = Counter(pool.writer[s['id']] for s in pool.states)
    assert set(owners) == {'gemma', 'qwen'}            # roots without origin inherit the tree owner


def test_budget_exact_and_partial_last_job(pool_sources):
    budget = 39 * 512 + 3 * 32                         # not a multiple of 256: last job has fewer parents
    r, checks, _ = build(pool_sources, budget)
    out = asyncio.run(r.run())
    assert out['completed_programs'] == budget
    assert r.charged == budget


def test_pending_cap_and_lineage(pool_sources):
    for cap in (1, 2):
        r, checks, _ = build(pool_sources, 20 * 256, cap=cap, max_out=12)
        asyncio.run(r.run())
        assert checks['max_pending'] <= cap
        assert r.max_pending_seen <= cap
        assert not checks.get('lineage_violation')


def test_virtual_loss_spreads_parents(pool_sources):
    pool = Pool.from_trees(pool_sources, pending_cap=1)
    a = pool.select(8); pool.reserve([p['id'] for p in a])
    b = pool.select(8)
    assert not ({p['id'] for p in a} & {p['id'] for p in b})


def test_thompson_uniform_at_start_then_shifts():
    sel = ThompsonSelector(adapters(), K=20, seed=1)
    c = Counter(sel.choose(['gemma'] * 8).name for _ in range(6000))
    shares = [v / 6000 for v in c.values()]
    assert len(c) == 6 and max(shares) - min(shares) < 0.05          # equal prior -> ~uniform
    g = [a for a in sel.adapters if a.model == 'gemma'][0]
    q = [a for a in sel.adapters if a.model == 'qwen'][0]
    for _ in range(200):
        sel.record(g, 'gemma', True)
        sel.record(q, 'gemma', False)
    c = Counter(sel.choose(['gemma'] * 8).model for _ in range(2000))
    assert c['gemma'] > 0.9 * 2000                                    # pooled evidence lifts all gemma adapters
    other_g = [a for a in sel.adapters if a.model == 'gemma'][1]
    assert sel.posterior(other_g, 'own')[0] > 20 * 0.5                # sibling's prior moved up with the model


def test_own_other_routing():
    sel = ThompsonSelector(adapters(), K=20, seed=2)
    g = [a for a in sel.adapters if a.model == 'gemma'][0]
    sel.record(g, 'gemma', True)
    sel.record(g, 'qwen', False)
    assert sel.rec[(g.name, 'own')] == [1, 1]
    assert sel.rec[(g.name, 'other')] == [0, 1]
    assert sel.kind_for(g, ['gemma'] * 5 + ['qwen'] * 3) == 'own'
    assert sel.kind_for(g, ['gemma'] * 4 + ['qwen'] * 4) == 'other'


def test_better_model_gets_more_jobs(pool_sources):
    r, _, _ = build(pool_sources, 60 * 256, p_win={'gemma': 0.9, 'qwen': 0.02})
    out = asyncio.run(r.run())
    trials = Counter()
    for key, (w, n) in out['records'].items():
        trials[key.split('-')[0]] += n
    assert trials['gemma'] > trials['qwen']


def test_failures_refunded(pool_sources):
    budget = 20 * 256
    r, _, _ = build(pool_sources, budget, fail_every=5)
    out = asyncio.run(r.run())
    assert out['completed_programs'] == budget and out['failed_jobs'] > 0


def test_resume_from_checkpoint(pool_sources, tmp_path):
    ck = str(tmp_path / 'ck.json')
    r, _, _ = build(pool_sources, 10 * 256, ckpt=ck)
    asyncio.run(r.run())
    saved = json.load(open(ck))
    n_states, trials = len(saved['pool']['states']), sum(v[1] for v in saved['records'].values())
    sel = ThompsonSelector(adapters(), K=20, seed=3)
    ref = [None]
    exps = {m: FakeExpander(ref, {'gemma': 0.5, 'qwen': 0.1}, {}, seed=9) for m in ('gemma', 'qwen')}
    cfg = RunConfig(budget_programs=20 * 256, checkpoint_path=ck, checkpoint_every=1)
    r2 = MomoRunner.resume(ck, sel, exps, {'gemma': 2, 'qwen': 2}, cfg)
    ref[0] = r2.pool
    assert len(r2.pool.states) == n_states and sum(v[1] for v in sel.to_dict().values()) == trials
    out = asyncio.run(r2.run())
    assert out['completed_programs'] == 20 * 256


REAL = '/scratch/gpfs/ZHUANGL/sk7524/rq4-local/rebut/analysis/train_gap/why/data/raw/'


@pytest.mark.skipif(not os.path.isdir(REAL), reason='real snapshots not available')
def test_real_circuit_block_merge():
    srcs = [TreeSource(f'{REAL}tvg-circuit-{m}-train-s{s}/puct_sampler_step_000012.json', f'{m}-s{s}', m.replace('qwen35', 'qwen'))
            for m in ('gemma', 'qwen35') for s in (1, 2, 5)]
    if not all(os.path.exists(s.path) for s in srcs):
        pytest.skip('snapshots missing')
    pool = Pool.from_trees(srcs)
    parents = pool.select(8)
    assert len(parents) == 8
    ids = {p['id'] for p in parents}
    for p in parents:
        assert not ((pool.lineage(p) - {p['id']}) & ids)
    assert parents[0]['id'] == pool.best()['id'] or pool.best()['id'] in pool.initial_ids or parents[0]['value'] == pool.best()['value']
