"""CPU tests for the MOMO pool, model x writer selector and async runner (fakes only, no hardware)."""
import asyncio
import json
import os
import random
from collections import Counter

import pytest

from tpu.momo.pool import ChildResult, ParentResult, Pool, TreeSource
from tpu.momo.runner import Expander, MomoRunner, RunConfig
from tpu.momo.select import Adapter, TableSelector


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


HP = {'gemma': 0.3, 'qwen': 0.3}


def selector(seed=0, **kw):
    return TableSelector(adapters(), kw.pop('home_prior', HP), seed=seed, **kw)


def build(pool_sources, budget, p_win=None, cap=1, seed=0, ckpt=None, fail_every=0, max_out=6, max_wait=1, eps=0.0):
    pool = Pool.from_trees(pool_sources, pending_cap=cap)
    checks = {}
    ref = [pool]
    p_win = p_win or {'gemma': 0.5, 'qwen': 0.1}
    exps = {m: FakeExpander(ref, p_win, checks, seed=seed + k, fail_every=fail_every) for k, m in enumerate(('gemma', 'qwen'))}
    cfg = RunConfig(budget_programs=budget, parents_per_job=8, children=32, max_outstanding=max_out,
                    checkpoint_path=ckpt, checkpoint_every=1, backoff_base=0.0, max_waiting_per_model=max_wait, eps=eps)
    sel = selector(seed)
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


def test_job_cap_spreads_parents(pool_sources):
    pool = Pool.from_trees(pool_sources, pending_cap=1)
    a = pool.select(8); pool.reserve([p['id'] for p in a])
    b = pool.select(8)
    assert not ({p['id'] for p in a} & {p['id'] for p in b})


def test_cap_two_takes_a_batch_twice_then_moves_on(pool_sources):
    # No virtual loss (2026-11-26): a held state scores as if free, so with cap 2 the next job takes the same batch,
    # and the one after that the next states.
    pool = Pool.from_trees(pool_sources, pending_cap=2)
    before = [round(sc, 12) for sc, _, _ in pool.scores()]
    a = pool.select(8); pool.reserve([p['id'] for p in a])
    assert [round(sc, 12) for sc, _, _ in pool.scores()] == before          # holding a state does not change scores
    b = pool.select(8); pool.reserve([p['id'] for p in b])
    c = pool.select(8)
    assert [p['id'] for p in b] == [p['id'] for p in a]
    assert not ({p['id'] for p in c} & {p['id'] for p in a})


def test_home_prior_then_evidence_moves_the_choice():
    sel = selector(1)
    share = lambda writers: Counter(sel.choose_model(writers) for _ in range(4000))['gemma'] / 4000
    assert share(['gemma'] * 8) > 0.75 and share(['qwen'] * 8) < 0.25     # each model starts favoured on its own states
    assert 0.35 < share(['gemma'] * 4 + ['qwen'] * 4) < 0.65              # equal home rates, mixed job: ~even
    g = sel.by_model['gemma'][0]
    for _ in range(60):                                                   # gemma turns out strong on qwen's states
        sel.record(g, 'qwen', True)
    assert share(['qwen'] * 8) > 0.75
    assert sel.rec[('gemma', 'qwen')] == [60, 60] and ('qwen', 'qwen') not in sel.rec


def test_one_draw_per_writer_and_round_robin_adapters():
    sel = selector(2)
    names = [sel.choose(['gemma'] * 8, allowed_models={'gemma'}).name for _ in range(7)]
    assert names == ['gemma-a0', 'gemma-a1', 'gemma-a2', 'gemma-a0', 'gemma-a1', 'gemma-a2', 'gemma-a0']
    calls = []
    real = sel.rng.betavariate
    sel.rng.betavariate = lambda a, b: calls.append((a, b)) or real(a, b)
    sel.choose_model(['gemma'] * 5 + ['qwen'] * 3)
    assert len(calls) == 4                                                # 2 models x 2 writers, not x 8 parents
    assert calls[0] == (20 * 0.3, 20 * 0.7) and calls[1] == (8 * 0.15, 8 * 0.85)   # gemma: own, then other


def test_unknown_writer_counts_as_another_models():
    sel = selector(3)
    assert sel.prior('gemma', '?') == (0.15, 8.0) and sel.prior('gemma', 'gemma') == (0.3, 20.0)


def test_uniform_rule_ignores_the_table():
    sel = selector(4, uniform=True)
    c = Counter(sel.choose_model(['gemma'] * 8) for _ in range(4000))
    assert abs(c['gemma'] / 4000 - 0.5) < 0.05


def test_selector_rejects_missing_prior_and_old_records():
    with pytest.raises(ValueError, match='home_prior'):
        TableSelector(adapters(), {'gemma': 0.3})
    sel = selector(5)
    with pytest.raises(ValueError, match='format'):
        sel.load({'gemma-a0|own': [1, 2]})                                # an own/other checkpoint
    d = sel.to_dict()
    with pytest.raises(ValueError, match='home_prior'):
        selector(5, home_prior={'gemma': 0.3, 'qwen': 0.2}).load(d)
    for kw in ({'rho': 0.4}, {'k_own': 10.0}, {'k_off': 4.0}):      # any prior setting change refuses to resume
        with pytest.raises(ValueError, match='another'):
            selector(5, **kw).load(d)
    reordered = TableSelector(list(reversed(adapters())), HP, seed=5)   # rr indexes the adapter order
    with pytest.raises(ValueError, match='adapters'):
        reordered.load(d)
    selector(5).load(d)                                             # identical spec resumes
    for bad in ({'rho': float('nan')}, {'k_own': float('inf')}):
        with pytest.raises(ValueError, match='finite'):
            selector(5, **bad)


def test_better_model_gets_more_jobs(pool_sources):
    r, _, _ = build(pool_sources, 60 * 256, p_win={'gemma': 0.9, 'qwen': 0.02})
    out = asyncio.run(r.run())
    trials = Counter()
    for key, (w, n) in out['records']['cells'].items():
        trials[key.split('|')[0]] += n
    assert trials['gemma'] > trials['qwen']
    assert out['table']['gemma on gemma']['trials'] == out['records']['cells'].get('gemma|gemma', [0, 0])[1]


def test_waiting_jobs_per_model_are_capped(pool_sources):
    seen = []

    class Watch(FakeExpander):
        async def expand(self, adapter, parents, children):
            seen.append(max(q.qsize() for q in runner.queues.values()))
            return await super().expand(adapter, parents, children)

    runner, checks, ref = build(pool_sources, 30 * 256, max_out=12)
    runner.exp = {m: Watch(ref, {'gemma': 0.5, 'qwen': 0.5}, checks, seed=k) for k, m in enumerate(('gemma', 'qwen'))}
    runner.slots = {'gemma': 1, 'qwen': 1}
    asyncio.run(runner.run())
    assert runner.completed_programs == 30 * 256 and max(seen) <= 1


def test_copies_of_the_parent_are_not_wins(pool_sources):
    class Copier(Expander):
        async def expand(self, adapter, parents, children):
            return [ParentResult(p['id'], [ChildResult(code=p['code'] or 'x', value=float(p['value']) + 1.0)]
                                 + [ChildResult(code='', value=None)] * (children - 1)) for p in parents]

    runner, _, _ = build(pool_sources, 4 * 256)
    runner.exp = {m: Copier() for m in ('gemma', 'qwen')}
    out = asyncio.run(runner.run())
    coded = sum(n for w, n in out['records']['cells'].values())
    assert coded == 4 * 8
    # parents with code: the copy is excluded, no win; empty roots (code '') can still win
    roots = sum(1 for p in runner.pool.states if p['id'] in runner.pool.initial_ids)
    assert sum(w for w, n in out['records']['cells'].values()) <= roots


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
    n_states, trials = len(saved['pool']['states']), sum(v[1] for v in saved['records']['cells'].values())
    sel = selector(3)
    ref = [None]
    exps = {m: FakeExpander(ref, {'gemma': 0.5, 'qwen': 0.1}, {}, seed=9) for m in ('gemma', 'qwen')}
    cfg = RunConfig(budget_programs=20 * 256, checkpoint_path=ck, checkpoint_every=1)
    r2 = MomoRunner.resume(ck, sel, exps, {'gemma': 2, 'qwen': 2}, cfg)
    ref[0] = r2.pool
    assert len(r2.pool.states) == n_states and sum(v[1] for v in sel.to_dict()['cells'].values()) == trials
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
    # Everything refunded, nothing reserved; failures of one burst count once, so it stops after 3 streaks, not 3 jobs
    # (jobs still in flight at the stop are cancelled; the checkpoint, not `charged`, is what a resume refunds from)
    assert 3 < r.failures <= 12 and r.completed_programs == 0 and r.pool.pending == {}
    # No job is dispatched to a model in backoff (review of 53424ae0): every start after the first failure waits
    # out at least the first backoff (0.05 s) after the previous burst.
    first_fail = starts[0] + 0.05                      # Scripted 'fail' raises after ~0.05 s
    later = [t for t in starts if t > first_fail]
    assert later and min(later) - starts[0] >= 0.05 + 0.05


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
    sel = selector(5)                                            # same seed: would restart the stream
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


def test_commit_counts_one_visit_per_rollout(pool_sources):
    # Pre-launch review: the step-12 trees count one visit per rollout (32 per parent group); MOMO must use the
    # same unit, else its expansions barely move PUCT compared with the trees' history.
    pool = Pool.from_trees(pool_sources)
    p = pool.select(1)[0]
    anc = [x['id'] for x in (p.get('parents') or []) if x.get('id')]
    n0, a0, T0 = pool.n.get(p['id'], 0), [pool.n.get(a, 0) for a in anc], pool.T
    kids = [ChildResult(code=f'new {i}', value=None if i % 4 == 0 else float(p['value']) - 0.01) for i in range(32)]
    pool.commit([ParentResult(p['id'], kids)], writer_model='gemma', job_id='j1')
    assert pool.n[p['id']] == n0 + 32 and pool.T == T0 + 32
    assert [pool.n.get(a, 0) for a in anc] == [x + 32 for x in a0]


def test_a_pick_for_a_busy_model_waits_for_it(pool_sources):
    """Fair dispatch: qwen (1 slot, slow) is always the selector's pick; when its slot and queue are full the job
    WAITS for qwen instead of going to the idle, fast gemma, so the job share follows the selector, not speed."""
    events = []

    class Timed(FakeExpander):
        def __init__(self, model, delay, *a, **k):
            super().__init__(*a, **k)
            self.model, self.delay = model, delay

        async def expand(self, adapter, parents, children):
            events.append(('start', self.model))
            await asyncio.sleep(self.delay)
            return await super().expand(adapter, parents, children)

    runner, checks, ref = build(pool_sources, 6 * 256, max_out=8)
    runner.exp = {'gemma': Timed('gemma', 0.001, ref, {'gemma': 0.5, 'qwen': 0.5}, checks, seed=0),
                  'qwen': Timed('qwen', 0.05, ref, {'gemma': 0.5, 'qwen': 0.5}, checks, seed=1)}
    runner.slots = {'gemma': 1, 'qwen': 1}
    runner.sel.choose_model = lambda writers, allowed_models=None: 'qwen' if 'qwen' in allowed_models else 'gemma'
    asyncio.run(runner.run())
    assert runner.completed_programs == 6 * 256
    assert [e[1] for e in events] == ['qwen'] * 6          # gemma never got qwen's picks


def test_probing_a_model_does_not_advance_its_adapter_round_robin():
    sel = selector(0)
    m = sel.adapters[0].model
    before = sel.rr[m]
    sel.choose_model(['gemma'], allowed_models={m})
    assert sel.rr[m] == before
    first, second = sel.next_adapter(m), sel.next_adapter(m)
    assert sel.rr[m] == before + 2 and (len(sel.by_model[m]) == 1 or first != second)
