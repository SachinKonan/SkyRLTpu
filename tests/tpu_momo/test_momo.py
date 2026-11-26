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
                    checkpoint_path=ckpt, checkpoint_every=1, backoff_base=0.0)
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


class Scripted(Expander):
    """Per call: 'hang' (never returns), 'fail' (raises after a short sleep), 'bad' (results for a wrong parent),
    anything else -> delegate to `inner`."""
    def __init__(self, inner, script, err='farm hiccup', sleep=0.05):
        self.inner, self.script, self.err, self.sleep, self.calls = inner, list(script), err, sleep, 0

    async def expand(self, adapter, parents, children):
        self.calls += 1
        what = self.script.pop(0) if self.script else 'ok'
        if what == 'hang':
            await asyncio.Event().wait()
        if what == 'fail':
            await asyncio.sleep(self.sleep)
            raise RuntimeError(self.err)
        out = await self.inner.expand(adapter, parents, children)
        if what == 'bad':
            out[0] = ParentResult('not-a-parent', out[0].children)
        return out


def test_hung_job_times_out_is_refunded_and_releases_its_parents(pool_sources):
    budget = 6 * 256
    r, _, _ = build(pool_sources, budget)
    r.cfg.job_timeout = 0.2
    for m in r.exp:
        r.exp[m] = Scripted(r.exp[m], ['hang'])
    out = asyncio.run(asyncio.wait_for(r.run(), 20))
    assert out['completed_programs'] == budget
    assert out['failed_jobs'] == sum(1 for e in r.exp.values() if e.calls) >= 1      # first job of each model hangs
    assert r.pool.pending == {} and r.charged == budget and r.outstanding == 0


def test_results_for_wrong_parents_are_refunded_without_touching_the_pool(pool_sources):
    budget = 4 * 256
    r, _, _ = build(pool_sources, budget)
    for m in r.exp:
        r.exp[m] = Scripted(r.exp[m], ['bad'])
    out = asyncio.run(r.run())
    assert out['completed_programs'] == budget and out['failed_jobs'] == sum(1 for e in r.exp.values() if e.calls)
    assert not any(s['id'].startswith('not-a') or ':not-a-p' in s['id'] for s in r.pool.states)


def test_identical_failures_back_off_and_stop_with_a_clear_error(pool_sources):
    r, _, _ = build(pool_sources, 40 * 256, max_out=4)
    r.slots = {'gemma': 4}
    r.exp = {'gemma': Scripted(None, ['fail'] * 1000, err='ingress refused adapter frozen-1234 on port 31800')}
    r.sel.adapters = [a for a in r.sel.adapters if a.model == 'gemma']
    r.cfg.backoff_base, r.cfg.max_identical_failures, r.cfg.max_failures = 0.05, 3, 1000
    starts = []
    real = r.exp['gemma'].expand

    async def expand(*a):
        starts.append(asyncio.get_running_loop().time())
        return await real(*a)
    r.exp['gemma'].expand = expand
    with pytest.raises(RuntimeError, match=r'model gemma: 3 consecutive identical failures.*ingress refused adapter'):
        asyncio.run(asyncio.wait_for(r.run(), 20))
    # 4 slots fail together (a burst counts once): 3 rounds of 4, separated by 0.05 s then 0.1 s of backoff
    assert r.failures == 12 and r.charged == 0 and r.pool.pending == {}
    rounds = [starts[0], starts[4], starts[8]]
    assert rounds[1] - rounds[0] >= 0.05 + 0.05 and rounds[2] - rounds[1] >= 0.05 + 0.1


def test_bookkeeping_failure_after_commit_stops_without_refund(pool_sources, tmp_path):
    r, _, _ = build(pool_sources, 4 * 256, ckpt=str(tmp_path / 'ck.json'))
    r.cfg.log_path = str(tmp_path)             # a directory: the jobs.jsonl append fails after the commit
    with pytest.raises(RuntimeError, match='committed but bookkeeping failed'):
        asyncio.run(r.run())
    assert r.failures == 0 and r.completed_programs == 256 and r.jobs_done == 1
    saved = json.load(open(tmp_path / 'ck.json'))       # final checkpoint holds the committed job
    assert saved['jobs_done'] == 1 and saved['completed_programs'] == 256


def test_cancel_writes_a_final_checkpoint_with_every_finished_job(pool_sources, tmp_path):
    ck = str(tmp_path / 'ck.json')
    r, _, _ = build(pool_sources, 40 * 256, ckpt=ck)
    r.cfg.checkpoint_every = 1000

    async def main():
        task = asyncio.create_task(r.run())
        while r.jobs_done < 3:
            await asyncio.sleep(0.005)
        task.cancel()                          # what the CLI's SIGTERM handler does
        with pytest.raises(asyncio.CancelledError):
            await task
    asyncio.run(main())
    saved = json.load(open(ck))
    assert saved['jobs_done'] == r.jobs_done >= 3 and saved['completed_programs'] == r.completed_programs
    assert r.pool.pending == {}


def test_resume_restores_the_selector_rng(pool_sources, tmp_path):
    ck = str(tmp_path / 'ck.json')
    r, _, _ = build(pool_sources, 6 * 256, ckpt=ck, seed=5)
    asyncio.run(r.run())
    state = r.sel.rng.getstate()
    sel = ThompsonSelector(adapters(), K=20, seed=5)             # same seed: would restart the stream
    r2 = MomoRunner.resume(ck, sel, r.exp, {'gemma': 1, 'qwen': 1}, RunConfig(budget_programs=6 * 256))
    assert r2.sel.rng.getstate() == state
    nxt = [r.sel.choose(['gemma'] * 8).name for _ in range(20)]
    assert [sel.choose(['gemma'] * 8).name for _ in range(20)] == nxt


REAL ='/scratch/gpfs/ZHUANGL/sk7524/rq4-local/rebut/analysis/train_gap/why/data/raw/'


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
