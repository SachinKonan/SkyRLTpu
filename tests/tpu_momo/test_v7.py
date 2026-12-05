"""CPU tests for MOMO v7: the tree schedule (phases A / cut / B / C), per-parent Thompson over (tree, model, adapter),
per-adapter batches, the per-child grading record and the parent-counted capacity (fakes only, no hardware)."""
import asyncio
import hashlib
import json
import random
import threading
from collections import Counter
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from tpu.momo import backends, cli
from tpu.momo.pool import ChildResult, ParentResult, Pool, TreeSource
from tpu.momo.runner import JOB_ID, Expander, MomoRunner, RunConfig, grading_record
from tpu.momo.select import Adapter, TableSelector, TreeAdapterSelector

from test_cli import block, make_snapshot   # noqa: E402,F401  (same directory; `block` is a fixture)

MODELS = ('gemma', 'muse', 'inkling')
HP = {'gemma': 0.45, 'muse': 0.30, 'inkling': 0.55}
SCHEDULE = dict(warmup_steps=3, keep_value=3, keep_gain=1, phase_b_steps=2, parents_per_step=16)


def sources(tmp_path, seeds=(1, 2, 3)):
    out = []
    for mi, m in enumerate(MODELS):
        for s in seeds:
            tid = f'{m}-s{s}'
            path = make_snapshot(tmp_path / f'{tid}.json', tid, m, base=0.5 + 0.01 * mi + 0.002 * s, seed=10 * mi + s)
            out.append(TreeSource(path, tid, m))
    return out


def v7_adapters(seeds=(1, 2, 3)):
    return [Adapter(f'{m}-s{s}-a12', m, f'/tars/{m}{s}.tar') for m in MODELS for s in seeds]


def v7_selector(srcs, seed=0, **kw):
    return TreeAdapterSelector(v7_adapters(), HP, {s.tree_id: s.owner for s in srcs}, seed=seed, **kw)


class Fake(Expander):
    """One model's expander: logs every batch, optionally waits on a gate, grades on alternating host classes."""
    def __init__(self, model, log, seed=0, gate=None, hook=None, p_win=0.1):
        self.model, self.log, self.gate, self.hook, self.p_win = model, log, gate, hook, p_win
        self.rng = random.Random(seed)

    async def expand(self, adapter, parents, children):
        assert adapter.model == self.model, 'a batch reached another model\'s expander'
        self.log.append((JOB_ID.get(), adapter.name, [p['id'] for p in parents]))
        wait = self.hook(adapter, parents) if self.hook else None
        if wait is not None:
            await wait.wait()
        if self.gate is not None:
            await self.gate.wait()
        await asyncio.sleep(0)
        out = []
        for p in parents:
            pv, kids = float(p['value'] or 0.0), []
            for c in range(children):
                host = 'v5p' if c % 2 else 'v6e'
                g = dict(grading_farm=f'farm-{host}-{c % 4}', grading_host_class=host, grading_cpu_model=f'cpu-{host}')
                r = self.rng.random()
                if r < 0.2:
                    kids.append(ChildResult(code='', value=None, grading=g))
                    continue
                v = pv + (0.002 * self.rng.random() if r > 1 - self.p_win else -0.001 * self.rng.random())
                kids.append(ChildResult(code=f'{adapter.name}:{p["id"]}:{c}:{self.rng.random()}', value=v, grading=g))
            out.append(ParentResult(p['id'], kids))
        return out


def build7(srcs, jobs, tmp_path, *, children=4, schedule=None, seed=0, slots=4, max_out=40, gates=None, hook=None,
           resume=False, cap=2, name='run', **cfg_kw):
    log = []
    exps = {m: Fake(m, log, seed=seed + i, gate=(gates or {}).get(m), hook=hook) for i, m in enumerate(MODELS)}
    cfg = RunConfig(budget_programs=jobs * 8 * children, parents_per_job=8, children=children, eps=1e-4,
                    max_outstanding=max_out, checkpoint_every=1, checkpoint_path=str(tmp_path / f'{name}-ck.json'),
                    log_path=str(tmp_path / f'{name}-jobs.jsonl'), backoff_base=0.0, tree_schedule=schedule, **cfg_kw)
    sel = v7_selector(srcs, seed)
    sl = {m: slots for m in MODELS}
    if resume:
        r = MomoRunner.resume(cfg.checkpoint_path, sel, exps, sl, cfg)
    else:
        r = MomoRunner(Pool.from_trees(srcs, pending_cap=cap), sel, exps, sl, cfg)
    return r, log, cfg


def rows_of(cfg):
    return [json.loads(x) for x in Path(cfg.log_path).read_text().splitlines()]


# ---------------------------------------------------------------- lever 1: own-tree PUCT, phases, cut

def test_own_tree_puct_equals_the_single_tree_sampler(tmp_path):
    srcs = sources(tmp_path)
    merged = Pool.from_trees(srcs, elite_per_job=0)
    for src in srcs[:4]:
        single = Pool.from_trees([src], elite_per_job=0)
        sig = lambda sc: [(s['id'], round(score, 12), v) for score, v, s in sc]
        assert sig(single.scores()) == sig(single.scores(src.tree_id)) == sig(merged.scores(src.tree_id))
        ids = lambda xs: [s['id'] for s in xs]
        assert ids(single.select(16)) == ids(merged.select_tree(src.tree_id, 16))
        step = merged.select_tree_step(src.tree_id, 16, 8)
        assert [len(j) for j in step] == [8, 8] and ids(step[0] + step[1]) == ids(single.select(16))
    # ... and it stays the tree's own sampler after commits to it and to other trees (per-tree T)
    src, other = srcs[0], srcs[5]
    single = Pool.from_trees([src], elite_per_job=0)
    for pool in (single, merged):
        p = pool.select_tree(src.tree_id, 1)[0]
        pool.commit([ParentResult(p['id'], [ChildResult(code=f'new {i}', value=0.9 + 0.01 * i) for i in range(4)])],
                    'gemma', job_id='j1')
    q = merged.select_tree(other.tree_id, 1)[0]
    merged.commit([ParentResult(q['id'], [ChildResult(code='other', value=2.0)])], {q['id']: 'muse'}, job_id='j2')
    assert merged.tree_T[src.tree_id] == single.T and merged.T == single.T + merged.tree_T[other.tree_id] \
        + sum(merged.tree_T[s.tree_id] for s in srcs if s not in (src, other))
    assert [(s['code'], round(sc, 12)) for sc, _, s in single.scores()] \
        == [(s['code'], round(sc, 12)) for sc, _, s in merged.scores(src.tree_id)]     # (child ids differ by pool)
    assert merged.tree[merged.states[-1]['id']] == other.tree_id and merged.states[-1]['origin'] == 'muse'


def test_small_tree_step_repeats_a_lineage_only_across_jobs(tmp_path):
    path = make_snapshot(tmp_path / 't.json', 'tiny', 'gemma', n_roots=1, width=3, depth=1)
    pool = Pool.from_trees([TreeSource(path, 'tiny', 'gemma')])
    step = pool.select_tree_step('tiny', 16, 8)
    assert sum(len(j) for j in step) > 3                       # more parents than distinct lineages
    for job in step:
        for i, a in enumerate(job):
            assert all(b['id'] not in pool.lineage(a) for b in job[i + 1:])


def test_phase_quotas_cut_and_phase_c_is_v6(tmp_path):
    srcs = sources(tmp_path)
    state = {}

    def hook(adapter, parents):          # at expand time: a tree's job belongs to the step being run
        r = state['runner']
        if r.sched['phase'] == 'C':
            return
        tree = r.pool.tree[parents[0]['id']]
        st = r.sched['trees'][tree]
        assert st['plan'] is not None and any(set(p['id'] for p in parents) <= set(c['ids']) for c in st['plan'])
        state.setdefault('started', Counter())[(tree, st['step'])] += len(parents)

    r, log, cfg = build7(srcs, 144, tmp_path, children=32, schedule=dict(SCHEDULE), hook=hook)
    state['runner'] = r
    selects = []
    orig = r.pool.select
    r.pool.select = lambda k: selects.append((r.sched['phase'], [s['id'] for s in orig(k)])) or \
        [r.pool.by_id[i] for i in selects[-1][1]]
    out = asyncio.run(r.run())
    rows = rows_of(cfg)
    # accounting: 144 jobs x 8 parents x 32 children = 256 programs per job, each child graded once
    assert len(rows) == 144 and out['completed_programs'] == 144 * 256 == cfg.budget_programs
    assert all(len(x['parents']) == 8 and x['children'] == 256 and x['children_per_parent'] == [32] * 8 for x in rows)
    assert sum(len(ids) for _, _, ids in log) == 144 * 8
    # phases in commit order: A (54 jobs), B (16), C (74)
    assert [x['phase'] for x in rows] == ['A'] * 54 + ['B'] * 16 + ['C'] * 74
    tree_of = r.pool.tree
    a_rows, b_rows, c_rows = rows[:54], rows[54:70], rows[70:]
    for x in a_rows + b_rows:
        assert set(x['trees']) == {x['tree']} and all(tree_of[p] == x['tree'] for p in x['parents'])
    assert Counter(x['tree'] for x in a_rows) == {s.tree_id: 6 for s in srcs}          # 48 parents per tree
    for s in srcs:
        assert sorted(x['tree_step'] for x in a_rows if x['tree'] == s.tree_id) == [1, 1, 2, 2, 3, 3]
    # a tree-step starts only after the tree's previous step committed: never more than 16 parents per (tree, step)
    assert set(state['started'].values()) == {16}
    # the cut: top 3 by current best value + the largest warmup gain among the other six
    cut, best0 = out['tree_schedule']['cut'], out['tree_schedule']['best0']
    trees = [s.tree_id for s in srcs]
    by_value = sorted(trees, key=lambda t: cut['best'][t], reverse=True)[:3]
    rest = [t for t in trees if t not in by_value]
    by_gain = max(rest, key=lambda t: cut['best'][t] - best0[t])
    assert cut['by_value'] == by_value and cut['by_gain'] == [by_gain] and cut['jobs_done'] == 54
    assert out['tree_schedule']['kept'] == by_value + [by_gain] and out['tree_schedule']['phase'] == 'C'
    assert all(abs(cut['gain'][t] - (cut['best'][t] - best0[t])) < 1e-12 for t in trees)
    assert Counter(x['tree'] for x in b_rows) == {t: 4 for t in by_value + [by_gain]}  # 32 more parents each
    for t in by_value + [by_gain]:
        assert sorted(x['tree_step'] for x in b_rows if x['tree'] == t) == [4, 4, 5, 5]
    # phase C = the v6 merged-pool selection: every C job's parents are one Pool.select(8) result, and select
    # was never used before phase C
    assert selects and all(ph == 'C' for ph, _ in selects)
    picked = [ids for _, ids in selects]
    assert all(x['parents'] in picked and x['tree'] is None for x in c_rows)
    assert len({t for x in c_rows for t in x['trees']}) > 1 or len(by_value) == 1
    # children carry their parent's tree, and the writer of each is the model that expanded that parent
    for x in rows:
        for pid, m in zip(x['parents'], x['models']):
            for s in r.pool.states:
                if s['id'].startswith(x['job'] + ':') and s['parents'][0]['id'] == pid:
                    assert tree_of[s['id']] == tree_of[pid] and s['origin'] == m == r.pool.writer[s['id']]


# ---------------------------------------------------------------- lever 2: cells, draws, batches

def test_priors_owner_bias_uniform_adapters_pooling_and_fading(tmp_path):
    srcs = sources(tmp_path)
    sel = v7_selector(srcs, rho=0.5, k=4.0, gamma=0.9, pool_share=1.0)
    ad = {a.name: a for a in sel.adapters}
    # prior mean = p0 of the TREE's owner x (1 own model | rho other model); adapters of a model are equal
    for a in sel.adapters:
        assert sel.prior_mean('gemma-s1', a) == pytest.approx(HP['gemma'] * (1.0 if a.model == 'gemma' else 0.5))
        assert sel.prior_mean('muse-s2', a) == pytest.approx(HP['muse'] * (1.0 if a.model == 'muse' else 0.5))
        assert sum(sel.posterior('gemma-s1', a)) == pytest.approx(4.0)          # strength k
    # pooling: 16 losses of muse-s2-a12 on two muse trees pull its prior mean down on EVERY tree, by the formula
    bad = ad['muse-s2-a12']
    before = {t.tree_id: sel.prior_mean(t.tree_id, bad) for t in srcs}
    others = {(t.tree_id, a.name): sel.prior_mean(t.tree_id, a) for t in srcs for a in sel.adapters if a is not bad}
    for i in range(16):
        sel.record('muse-s1' if i % 2 else 'muse-s2', bad, False)
    n = 2 * sum(0.9 ** j for j in range(8))                                     # faded trials, two cells
    mbar = sum(sel.mu0(t.tree_id, bad) for t in srcs) / len(srcs)
    pooled, lam = 4.0 * mbar / (4.0 + n), n / (n + 4.0)
    assert sel.pooled(bad) == pytest.approx((pooled, n))
    for t in srcs:
        assert sel.prior_mean(t.tree_id, bad) == pytest.approx((1 - lam) * before[t.tree_id] + lam * pooled)
        assert sel.prior_mean(t.tree_id, bad) < 0.5 * before[t.tree_id]         # learned on trees it never ran on
    assert all(sel.prior_mean(t, ad[a]) == pytest.approx(v) for (t, a), v in others.items())
    off = v7_selector(srcs, pool_share=0.0)
    for i in range(16):
        off.record('muse-s1', bad, False)
    assert off.prior_mean('gemma-s1', bad) == pytest.approx(0.5 * HP['gemma'])   # no sharing
    # fading: gamma applies to a cell's counts only when THAT cell is updated, before the outcome is added
    sel2 = v7_selector(srcs, gamma=0.9)
    g = ad['gemma-s1-a12']
    sel2.record('gemma-s1', g, True)
    for _ in range(5):
        sel2.record('gemma-s2', g, False)                                       # another cell: no fading here
    assert sel2.rec[('gemma-s1', g.name)] == [1.0, 1.0]
    sel2.record('gemma-s1', g, False)
    sel2.record('gemma-s1', g, True)
    assert sel2.rec[('gemma-s1', g.name)] == pytest.approx([0.81 + 1.0, 0.81 + 0.9 + 1.0])
    assert sel2.raw[('gemma-s1', g.name)] == [2, 3]
    # persistence, and records of the other rule are refused
    d = json.loads(json.dumps(sel2.to_dict()))
    sel3 = v7_selector(srcs, gamma=0.9)
    sel3.load(d)
    assert sel3.rec == sel2.rec and sel3.raw == sel2.raw
    with pytest.raises(ValueError, match='another'):
        v7_selector(srcs, gamma=0.8).load(d)
    with pytest.raises(ValueError, match='format'):
        sel3.load(TableSelector(v7_adapters(), HP).to_dict())


def test_draw_is_the_argmax_over_the_trees_cells(tmp_path):
    srcs = sources(tmp_path)
    sel = v7_selector(srcs, seed=5)
    picks = Counter(sel.choose('gemma-s1').name for _ in range(3000))
    by_model = Counter()
    for name, c in picks.items():
        by_model[name.split('-')[0]] += c
    assert by_model['gemma'] > by_model['muse'] and by_model['gemma'] > by_model['inkling']   # owner bias
    gem = [picks[f'gemma-s{i}-a12'] for i in (1, 2, 3)]
    assert max(gem) < 1.25 * min(gem)                                # adapters within a model: no own-seed bias
    assert len(picks) == 9                                           # no rotation, no fixed adapter: every cell can win
    # evidence moves it: one adapter winning on this tree takes most of its parents
    star = next(a for a in sel.adapters if a.name == 'inkling-s2-a12')
    for _ in range(30):
        sel.record('gemma-s1', star, True)
    assert Counter(sel.choose('gemma-s1').name for _ in range(500)).most_common(1)[0][0] == star.name
    # the draw takes no capacity argument at all: nothing can restrict it to the adapters with room
    with pytest.raises(TypeError):
        sel.choose('muse-s1', allowed={'gemma-s1-a12'})


def test_per_parent_draws_and_per_adapter_batches(tmp_path):
    srcs = sources(tmp_path)
    r, log, cfg = build7(srcs, 30, tmp_path)                      # no tree_schedule: merged pool from job 1
    out = asyncio.run(r.run())
    rows = rows_of(cfg)
    assert len(rows) == 30 and out['completed_programs'] == 30 * 8 * 4
    model_of = {a.name: a.model for a in r.sel.adapters}
    batches = {}
    for ext, adapter, ids in log:
        batches.setdefault(ext.split(':')[-1], []).append((adapter, ids))
    trials = Counter()
    for x in rows:
        assert len(x['adapters']) == len(x['models']) == len(x['trees']) == len(x['win_per_parent']) == 8
        assert x['models'] == [model_of[a] for a in x['adapters']] and x['phase'] == 'C'
        assert x['trees'] == [r.pool.tree[p] for p in x['parents']]
        assert x['wins'] == sum(x['win_per_parent']) and x['valid'] == sum(x['valid_per_parent'])
        # one batch per chosen adapter, holding exactly that adapter's parents; every parent in exactly one batch
        want = {}
        for p, a in zip(x['parents'], x['adapters']):
            want.setdefault(a, []).append(p)
        got = batches[x['job']]
        assert sorted(a for a, _ in got) == sorted(want) and all(want[a] == ids for a, ids in got)
        assert x['model'] == '+'.join(sorted(set(x['models']))) and x['adapter'] == '+'.join(sorted(set(x['adapters'])))
        for t, a in zip(x['trees'], x['adapters']):
            trials[(t, a)] += 1
    assert any('+' in x['model'] for x in rows)                   # mixed-model jobs exist
    assert len({a for x in rows for a in x['adapters']}) > 3      # draws are per parent, not per job
    assert {k: v[1] for k, v in r.sel.raw.items()} == dict(trials)          # one trial per parent, in its cell
    assert sum(v[0] for v in r.sel.raw.values()) == sum(x['wins'] for x in rows)
    assert out['model_parents'] == dict(Counter(m for x in rows for m in x['models']))
    assert out['adapter_parents'] == dict(Counter(a for x in rows for a in x['adapters']))
    assert out['model_jobs'] == dict(Counter(x['model'] for x in rows))


# ---------------------------------------------------------------- grading record

def test_per_child_grading_record_in_pool_states_and_rows(tmp_path):
    srcs = sources(tmp_path)
    r, log, cfg = build7(srcs, 6, tmp_path, children=8)
    asyncio.run(r.run())
    rows = rows_of(cfg)
    new = [s for s in r.pool.states if s['id'].startswith('j0')]
    assert new and all(set(s['grading']) == {'grading_farm', 'grading_host_class', 'grading_cpu_model'} for s in new)
    assert {s['grading']['grading_host_class'] for s in new} <= {'v5p', 'v6e'}
    saved = json.load(open(cfg.checkpoint_path))['pool']['states']
    assert [s.get('grading') for s in saved if s['id'].startswith('j0')] == [s['grading'] for s in new]
    for x in rows:
        assert x['grading_per_parent'] == [{'v6e': 4, 'v5p': 4}] * 8          # counts by host class, per parent
        assert len(x['best_child_farm']) == len(x['best_child_host_class']) == 8
        for pid, farm, host, valid in zip(x['parents'], x['best_child_farm'], x['best_child_host_class'],
                                          x['valid_per_parent']):
            kids = [s for s in new if s['id'].startswith(x['job'] + ':') and s['parents'][0]['id'] == pid]
            if valid and kids:      # the parent's best child entered the pool: its farm is the row's
                top = max(kids, key=lambda s: s['value'])
                assert (top['grading']['grading_farm'], top['grading']['grading_host_class']) == (farm, host)
            assert (farm is None) == (valid == 0)
    # children without a record (older expanders / shims): no grading keys anywhere
    assert grading_record([ParentResult('p', [ChildResult(code='a', value=1.0)])]) == {}
    pool = Pool.from_trees(srcs)
    p = pool.states[5]
    added = pool.commit([ParentResult(p['id'], [ChildResult(code='zz', value=9.0)])], 'gemma', job_id='j')
    assert 'grading' not in added[0]


def test_grading_tap_and_shim_fifth_element():
    # farm path: the env tap notes each graded child's farm and stamps valid children's states
    assert backends.grading_of({'science/grading_farm': 'f1', 'science/grading_host_class': 'v6e', 'x': 1}) \
        == {'grading_farm': 'f1', 'grading_host_class': 'v6e'}
    assert backends.grading_of({'reward': 1.0}) is None and backends.grading_of(None) is None

    class Env:
        async def check_answer(self, parsed_code, step):
            return SimpleNamespace(metrics={'grading_farm': f'farm-{parsed_code}', 'grading_host_class': 'v5p',
                                            'grading_cpu_model': 'AMD'}, correctness=float(parsed_code != 'bad'))

        def _create_next_state(self, step_idx, parsed_code, outs):
            return SimpleNamespace(code=parsed_code, value=1.0, construction=None, observation='', timestep=13)

    tapped = backends._grading_env(Env)
    assert tapped is backends._grading_env(Env) and tapped.__name__ == 'Env' and issubclass(tapped, Env)
    assert backends._grading_env(object()) is not None and not isinstance(backends._grading_env(object()), type)

    async def run():
        grades = []
        backends._GRADES.set(grades)
        states = []
        for code in ('ok', 'bad'):
            env = tapped()
            outs = await env.check_answer(code, 12)
            if outs.correctness > 0:
                states.append(env._create_next_state(12, code, outs))
        return grades, states
    grades, states = asyncio.run(run())
    kids = backends._to_children(states, 4, grades)
    assert len(kids) == 4 and kids[0].value == 1.0 and kids[0].grading['grading_farm'] == 'farm-ok'
    assert kids[1].value is None and kids[1].grading['grading_farm'] == 'farm-bad'     # invalid but graded
    assert kids[2].grading is None and kids[3].grading is None
    assert [k.grading for k in backends._to_children(states, 2)] == [states[0]._momo_grading, None]

    # Inkling path: the shim's 5th element; a 4-element row (older shim) still parses
    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            g = {'grading_farm': 'ink-farm', 'grading_host_class': 'v6e', 'grading_cpu_model': 'EPYC'}
            rows = [[['code', 0.5, None, 'obs', g], [None, None, None, None, g], ['c2', 0.4, None, 'obs'],
                     [None, None, None, None, {}]] for _ in body['parent_states']]
            data = json.dumps({'children': rows}).encode()
            self.send_response(200)
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    srv = HTTPServer(('127.0.0.1', 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        ex = backends.HttpTinkerExpander(f'http://127.0.0.1:{srv.server_address[1]}')
        ad = Adapter(name='ink', model='inkling', ref='tinker://x', extra={'key_name': '2'})
        res = asyncio.run(ex.expand(ad, [{'id': 'p1', 'code': 'a'}], 4))
    finally:
        srv.shutdown()
    kids = res[0].children
    assert kids[0].grading == {'grading_farm': 'ink-farm', 'grading_host_class': 'v6e', 'grading_cpu_model': 'EPYC'}
    assert kids[1].value is None and kids[1].grading['grading_host_class'] == 'v6e'
    assert kids[2].grading is None and kids[3].grading is None


# ---------------------------------------------------------------- capacity: no head-of-line blocking

def scripted(r, models_by_job):
    """Replace the runner's Thompson draw: every parent of job n goes to adapter <models_by_job[n]>-s1-a12."""
    n = [0]

    def choose(tree):
        m = models_by_job[min(n[0] // 8, len(models_by_job) - 1)]
        n[0] += 1
        return r.sel.by_name[f'{m}-s1-a12']
    r.sel.choose = choose


async def spin(cond, n=4000):
    for _ in range(n):
        if cond():
            return
        await asyncio.sleep(0.001)
    raise AssertionError('condition not reached')


def test_a_job_drawn_for_a_full_model_waits_and_blocks_nobody(tmp_path):
    """Phase C. Inkling holds 8 parents (slots 1) and hangs: the next Inkling job waits AS DRAWN (same parents, all
    Inkling, parents reserved); the later Gemma jobs run past it; released, it runs on Inkling."""
    srcs = sources(tmp_path)

    async def go():
        gate = asyncio.Event()
        r, log, cfg = build7(srcs, 6, tmp_path, slots=1, gates={'inkling': gate}, max_out=40)
        scripted(r, ['inkling', 'inkling', 'gemma'])
        task = asyncio.create_task(r.run())
        await spin(lambda: r.jobs_done == 4)
        assert [j.job_id for j in r.waiting] == ['j00002'] and sorted(r.inflight) == ['j00001', 'j00002']
        w = r.waiting[0]
        ids = [p['id'] for p in w.parents]
        assert {a.name for a in w.adapters} == {'inkling-s1-a12'} and all(r.pool.pending.get(i) for i in ids)
        assert r.out_model == dict(gemma=0, muse=0, inkling=8) and r.outstanding == 2
        assert r.charged == cfg.budget_programs                 # the waiting job holds its budget
        rows = rows_of(cfg)
        assert [x['job'] for x in rows] == ['j00003', 'j00004', 'j00005', 'j00006']    # later jobs were not blocked
        assert all(x['model'] == 'gemma' for x in rows)
        assert [ext.split(':')[-1] for ext, a, _ in log if a.startswith('inkling')] == ['j00001']
        await asyncio.sleep(0.25)
        assert r.waiting == [w] and not task.done()
        gate.set()
        out = await task
        assert out['jobs_done'] == 6 and out['failed_jobs'] == 0 and not r.pool.pending and not r.waiting
        assert r.out_model == {m: 0 for m in MODELS}
        return ids, rows_of(cfg)
    ids, rows = asyncio.run(go())
    row = next(x for x in rows if x['job'] == 'j00002')
    assert row['parents'] == ids and row['adapters'] == ['inkling-s1-a12'] * 8 and row['wait_seconds'] >= 0.2
    assert all(x['wait_seconds'] < 0.2 for x in rows if x['job'] != 'j00002')


def test_draws_ignore_capacity_with_the_real_sampler(tmp_path):
    """Inkling at its cap and hanging: every job still runs on exactly the adapters it drew (the draws equal those
    of a run with free capacity up to the first commit, and no parent ever moves to another adapter)."""
    srcs = sources(tmp_path)

    async def go():
        gate = asyncio.Event()
        r, log, cfg = build7(srcs, 30, tmp_path, slots=1, gates={'inkling': gate}, max_out=12)
        ref = v7_selector(srcs, 0)                       # same seed, never told about capacity
        first = [ref.choose(r.pool.tree[p['id']]).name for p in r.pool.select(8)]
        draws, real = [], r.sel.choose
        r.sel.choose = lambda tree: draws.append(real(tree).name) or r.sel.by_name[draws[-1]]
        task = asyncio.create_task(r.run())
        await spin(lambda: r.outstanding == 12 and len(r.waiting) >= 8)
        await asyncio.sleep(0.05)
        assert draws[:8] == first
        assert r.out_model['inkling'] <= 8 and not task.done()
        assert all(any(a.model == 'inkling' for a in j.adapters) for j in r.waiting)
        assert all('inkling' not in x['models'] for x in (rows_of(cfg) if done_jobs(cfg) else []))
        assert len(r.inflight) == 12                     # max_outstanding bounds waiting + in flight
        gate.set()
        out = await task
        assert out['jobs_done'] == 30 and not r.waiting and not r.pool.pending
        return draws, rows_of(cfg)
    draws, rows = asyncio.run(go())
    assert len(draws) == 240
    for x in rows:
        n = int(x['job'][1:]) - 1
        assert x['adapters'] == draws[8 * n:8 * n + 8]
    assert sum(a.startswith('inkling') for a in draws) == sum(m == 'inkling' for x in rows for m in x['models']) > 8
    assert max(x['wait_seconds'] for x in rows) > 0.04


def test_backoff_makes_drawn_jobs_wait_not_move(tmp_path):
    """Inkling fails once and backs off: the Inkling job drawn meanwhile waits for the backoff (capacity is free)
    and then runs on Inkling; the failure is not a trial in any cell."""
    srcs = sources(tmp_path)
    calls = Counter()

    def hook(adapter, parents):
        calls[adapter.model] += 1
        if adapter.model == 'inkling' and calls['inkling'] == 1:
            raise RuntimeError('shim down')

    r, log, cfg = build7(srcs, 6, tmp_path, slots=4, hook=hook, max_out=2)
    cfg.backoff_base = 0.3
    scripted(r, ['inkling', 'gemma', 'inkling', 'gemma'])
    seen = []
    start = r._start_v7
    r._start_v7 = lambda job: (seen.append((job.job_id, r.backoff_until['inkling'] > __import__('time').monotonic(),
                                            [j.job_id for j in r.waiting])), start(job))[1]
    out = asyncio.run(r.run())
    rows = {x['job']: x for x in rows_of(cfg)}
    assert out['jobs_done'] == 6 and out['failed_jobs'] == 1 and len(rows) == 6
    assert rows['j00003']['adapters'] == ['inkling-s1-a12'] * 8 and rows['j00003']['wait_seconds'] >= 0.2
    assert rows['j00001']['adapters'] == ['inkling-s1-a12'] * 8
    # while Inkling was in backoff nothing started on it, and Gemma jobs started with j00003 still waiting
    assert all(not in_backoff for jid, in_backoff, _ in seen if jid == 'j00003')
    assert any(in_backoff and 'j00003' in waiting for jid, in_backoff, waiting in seen) or \
        rows['j00004']['seconds'] + rows['j00004']['wait_seconds'] < rows['j00003']['wait_seconds'] + 1
    assert sum(v[1] for v in r.sel.raw.values()) == 6 * 8        # one trial per committed parent, none for the failure
    assert sum(v[1] for (t, a), v in r.sel.raw.items() if a.startswith('inkling')) == 16


def test_waiting_jobs_hold_plan_slots_and_resume_redraws_them(tmp_path):
    """Phases A/B: a waiting job keeps its (tree, index) slot, so the schedule does not select those parents again.
    Waiting jobs are not checkpointed: --resume refunds them and draws them again with the same parents."""
    srcs = sources(tmp_path)
    sched = dict(SCHEDULE, warmup_steps=1, phase_b_steps=1)

    async def first():
        gate = asyncio.Event()
        r, log, cfg = build7(srcs, 30, tmp_path, schedule=dict(sched), gates={'inkling': gate})
        task = asyncio.create_task(r.run())
        await spin(lambda: len(r.inflight) == 18 and r.waiting)
        await asyncio.sleep(0.05)
        plans = [j.plan for j in r.inflight.values()]
        assert len(set(plans)) == len(plans) and set(plans) == r.plan_inflight and r.waiting
        assert len(plans) + r.jobs_done == 18            # every slot of the step drawn once, waiting or not
        assert all(r.pool.pending.get(p['id']) for j in r.waiting for p in j.parents)
        assert r.out_model['inkling'] <= 32 and max(r.out_adapter.values()) <= 16
        waiting = [[p['id'] for p in j.parents] for j in r.waiting]
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not r.waiting and not r.pool.pending and r.outstanding == 0
        return cfg, waiting
    cfg, waiting = asyncio.run(first())
    saved = json.load(open(cfg.checkpoint_path))
    assert 'waiting' not in saved and saved['sched']['phase'] == 'A'
    open_jobs = [c['ids'] for st in saved['sched']['trees'].values() for c in (st['plan'] or []) if not c['done']]
    assert all(ids in open_jobs for ids in waiting)
    r2, log2, cfg2 = build7(srcs, 30, tmp_path, schedule=dict(sched), resume=True)
    out = asyncio.run(r2.run())
    rows = rows_of(cfg2)
    assert out['jobs_done'] == 30 and [x['phase'] for x in rows] == ['A'] * 18 + ['B'] * 8 + ['C'] * 4
    assert Counter(x['tree'] for x in rows[:18]) == {s.tree_id: 2 for s in srcs}
    assert all(ids in [x['parents'] for x in rows] for ids in waiting)


def done_jobs(cfg):
    p = Path(cfg.log_path)
    return [json.loads(x)['job'] for x in p.read_text().splitlines()] if p.exists() else []


def test_adapter_cap_counts_parents(tmp_path):
    srcs = sources(tmp_path)
    seen = {'max_adapter': 0, 'max_model': 0}

    def hook(adapter, parents):
        r = seen['runner']
        seen['max_adapter'] = max(seen['max_adapter'], max(r.out_adapter.values()))
        seen['max_model'] = max(seen['max_model'], max(r.out_model.values()))

    r, log, cfg = build7(srcs, 20, tmp_path, slots=2, hook=hook, max_parents_per_adapter=8)
    seen['runner'] = r
    out = asyncio.run(r.run())
    assert out['completed_programs'] == cfg.budget_programs
    assert 0 < seen['max_adapter'] <= 8 and seen['max_model'] <= 16         # the caps only delay dispatch
    assert max(x['wait_seconds'] for x in rows_of(cfg)) >= 0
    with pytest.raises(ValueError, match='max_parents_per_adapter'):       # a job on one adapter could never start
        build7(srcs, 20, tmp_path, max_parents_per_adapter=3)


def test_failed_batch_is_retried_in_place_without_refund(tmp_path):
    srcs = sources(tmp_path)
    calls = Counter()

    def hook(adapter, parents):
        calls[adapter.model] += 1
        if adapter.model == 'muse' and calls['muse'] in (1, 2):
            raise RuntimeError('farm hiccup')

    r, log, cfg = build7(srcs, 12, tmp_path, hook=hook)
    out = asyncio.run(r.run())
    rows = rows_of(cfg)
    assert out['completed_programs'] == cfg.budget_programs and out['failed_jobs'] == 2 and len(rows) == 12
    first = next(ids for _, a, ids in log if a.startswith('muse'))
    assert sum(1 for _, a, ids in log if ids == first and a.startswith('muse')) >= 2      # the same batch again
    assert len({x['job'] for x in rows}) == 12 and not r.pool.pending


# ---------------------------------------------------------------- resume

def test_resume_mid_phase(tmp_path):
    srcs = sources(tmp_path)

    async def first():
        never, box = asyncio.Event(), {}

        def hook(adapter, parents):        # from job 23 on, the second job of every tree-step hangs
            r = box['r']
            plan = r.inflight[JOB_ID.get().split(':')[-1]].plan
            return never if r.jobs_done >= 23 and plan and plan[1] == 1 else None

        r, log, cfg = build7(srcs, 144, tmp_path, schedule=dict(SCHEDULE), max_out=6, hook=hook)
        box['r'] = r
        task = asyncio.create_task(r.run())
        half = lambda: any(st['plan'] and len({c['done'] for c in st['plan']}) == 2 for st in r.sched['trees'].values())
        while not (r.jobs_done >= 23 and half() and r.plan_inflight):     # one job of a step committed, one in flight
            assert not task.done() and r.jobs_done < 54
            await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return cfg
    cfg = asyncio.run(first())
    saved = json.load(open(cfg.checkpoint_path))
    n1 = saved['jobs_done']
    assert 23 <= n1 < 54 and saved['sched']['phase'] == 'A' and len(rows_of(cfg)) == n1
    open_jobs = [c['ids'] for st in saved['sched']['trees'].values() for c in (st['plan'] or []) if not c['done']]
    assert open_jobs                                   # stopped inside tree-steps, one of them half committed
    assert any(st['plan'] and len({c['done'] for c in st['plan']}) == 2 for st in saved['sched']['trees'].values())
    r2, log2, cfg2 = build7(srcs, 144, tmp_path, schedule=dict(SCHEDULE), resume=True, seed=7)
    assert r2.sched == saved['sched'] and r2.sel.to_dict()['cells'] == saved['records']['cells']
    assert r2.sel.to_dict()['raw'] == saved['records']['raw'] and r2.pool.tree_T == saved['pool']['tree_T']
    assert r2.completed_programs == n1 * 32 and r2.model_parents == saved['model_parents']
    out = asyncio.run(r2.run())
    rows = rows_of(cfg2)
    assert len(rows) == 144 and out['completed_programs'] == 144 * 32
    assert [x['phase'] for x in rows] == ['A'] * 54 + ['B'] * 16 + ['C'] * 74
    assert Counter(x['tree'] for x in rows[:54]) == {s.tree_id: 6 for s in srcs}       # still 48 parents per tree
    assert Counter(x['tree'] for x in rows[54:70]) == {t: 4 for t in out['tree_schedule']['kept']}
    # the interrupted steps' open jobs ran again with the SAME parents
    after = [x['parents'] for x in rows[n1:]]
    assert all(ids in after for ids in open_jobs)
    assert sum(v[1] for v in r2.sel.raw.values()) == 144 * 8
    # another tree_schedule, or the table rule, cannot resume this checkpoint
    with pytest.raises(ValueError, match='tree_schedule'):
        build7(srcs, 144, tmp_path, schedule=dict(SCHEDULE, keep_gain=2), resume=True)
    with pytest.raises(ValueError, match='tree_schedule'):
        build7(srcs, 144, tmp_path, schedule=None, resume=True)
    with pytest.raises(ValueError, match='format'):
        MomoRunner.resume(cfg.checkpoint_path, TableSelector(v7_adapters(), HP), {m: Fake(m, []) for m in MODELS},
                          {m: 1 for m in MODELS}, RunConfig(budget_programs=64))


# ---------------------------------------------------------------- CLI: spec keys, dry run, old specs unchanged

def v7_spec(spec):
    spec = json.loads(json.dumps(spec))
    spec['selection'] = {'rule': 'tree_adapter_ts', 'home_prior': {'gemma': 0.2, 'qwen': 0.15}, 'rho': 0.5, 'k': 4,
                         'gamma': 0.9, 'pool_share': 1.0}
    spec['tree_schedule'] = {'warmup_steps': 1, 'keep_value': 1, 'keep_gain': 1, 'phase_b_steps': 1,
                             'parents_per_step': 16}
    spec['budget'] = {'jobs': 20, 'parents_per_job': 8, 'children': 4}
    spec.pop('max_outstanding', None)
    return spec


def test_v7_spec_validation(block, capsys):
    spec, write = block
    s = v7_spec(spec)
    assert cli.load_spec(write(s))['tree_schedule']['warmup_steps'] == 1
    assert cli.main([write(s), '--validate-only', '--static']) == 0
    assert 'phase A 8 jobs, B 4, C 8' in capsys.readouterr().out
    for mutate, msg in [
            (lambda d: d['selection'].update(k_own=10, k_off=4), 'not all three'),   # (with the spec's k)
            (lambda d: d['selection'].update(gamma=1.5), 'gamma'),
            (lambda d: d['selection'].update(pool_share=2), 'pool_share'),
            (lambda d: d.update(max_waiting_per_model=1), 'does not apply'),
            (lambda d: d.update(max_block_seconds=60), 'does not apply'),
            (lambda d: d.update(train={'every_jobs': 4}), 'does not apply'),
            (lambda d: d['tree_schedule'].update(warmup_steps=0), 'warmup_steps'),
            (lambda d: d['tree_schedule'].update(keep_value=4, keep_gain=1), 'keep_value'),
            (lambda d: d['tree_schedule'].update(steps=3), 'unknown keys'),
            (lambda d: d.update(max_parents_per_adapter=0), 'max_parents_per_adapter'),
            (lambda d: d['trees'][0].update(owner='muse'), 'tree owners')]:
        d = json.loads(json.dumps(s))
        mutate(d)
        with pytest.raises(cli.SpecError, match=msg):
            cli.load_spec(write(d, name='bad.json'))
    # the new keys are refused under the old rules
    for mutate, msg in [(lambda d: d.update(tree_schedule=s['tree_schedule']), 'tree_adapter_ts'),
                        (lambda d: d.update(max_parents_per_adapter=16), 'tree_adapter_ts'),
                        (lambda d: d['selection'].update(gamma=0.9), 'unknown keys'),
                        (lambda d: d['selection'].update(k=4), 'unknown keys')]:
        d = json.loads(json.dumps(spec))
        mutate(d)
        with pytest.raises(cli.SpecError, match=msg):
            cli.load_spec(write(d, name='bad.json'))


def test_v7_dry_run_end_to_end_and_resume(block):
    spec, write = block
    s = v7_spec(spec)
    out = Path(s['out_dir'])
    assert cli.main([write(s), '--dry-run']) == 0
    rows = [json.loads(x) for x in (out / 'jobs.jsonl').read_text().splitlines()]
    summary = json.loads((out / 'summary.json').read_text())
    assert len(rows) == 20 and summary['completed_programs'] == summary['budget_programs'] == 20 * 8 * 4
    assert [x['phase'] for x in rows] == ['A'] * 8 + ['B'] * 4 + ['C'] * 8
    assert summary['tree_schedule']['phase'] == 'C' and len(summary['tree_schedule']['kept']) == 2
    assert sum(a['trials'] for a in summary['table'].values()) == 160
    ck = json.loads((out / 'checkpoint.json').read_text())
    assert ck['records']['format'] == 'tree-adapter-ts-v1' and ck['sched']['phase'] == 'C'
    # --resume of the finished run: nothing left to do, the state is read back
    assert cli.main([write(s), '--dry-run', '--resume']) == 0
    assert len((out / 'jobs.jsonl').read_text().splitlines()) == 20
    # an old-rule spec cannot resume a v7 out_dir
    old = json.loads(json.dumps(spec))
    old['budget'] = s['budget']
    with pytest.raises(cli.SpecError, match='resume'):
        cli.main([write(old, name='old.json'), '--dry-run', '--resume'])


OLD_ROW_KEYS = {'job', 'adapter', 'model', 'parents', 'writers', 'wins', 'added', 'valid', 'children',
                'valid_per_parent', 'children_per_parent', 'best', 'seconds', 'completed_programs'}
# sha256 over the dry-run's jobs.jsonl rows (without `seconds`), the final pool states and the selector records,
# computed with the code at 5382aebe (before v7) on this exact spec: old specs must keep producing it.
OLD_SPEC_DIGEST = '07776b52f4a51bc3fdb9daea1e1e3461e92b7a9c0634a0a2f72cba49c3121e83'


def old_spec_digest(out: Path) -> str:
    rows = [json.loads(x) for x in (out / 'jobs.jsonl').read_text().splitlines()]
    for x in rows:
        x.pop('seconds')
    pool = json.loads((out / 'pool_final.json').read_text())
    ck = json.loads((out / 'checkpoint.json').read_text())
    ck['records'].pop('adapters')            # (holds the tmp tar paths)
    blob = dict(rows=rows, states=[[s['id'], s['value'], s.get('origin'), s['code']] for s in pool['states']],
                n=pool['puct_n'], m=pool['puct_m'], T=pool['puct_T'], writer=pool['writer'], tree=pool['tree'],
                records=ck['records'], model_jobs=ck['model_jobs'], rng=ck['selector_rng'])
    return hashlib.sha256(json.dumps(blob, sort_keys=True).encode()).hexdigest()


def test_old_specs_behave_exactly_as_before(block):
    spec, write = block
    spec = json.loads(json.dumps(spec))
    spec['max_outstanding'] = 1                     # one job at a time: the run is a pure function of the spec
    for i, t in enumerate(spec['trees']):           # (tmp paths do not enter the digest)
        assert Path(t['path']).is_file()
    out = Path(spec['out_dir'])
    assert cli.main([write(spec), '--dry-run']) == 0
    rows = [json.loads(x) for x in (out / 'jobs.jsonl').read_text().splitlines()]
    assert all(set(x) == OLD_ROW_KEYS for x in rows)                         # no new row keys without new data
    ck = json.loads((out / 'checkpoint.json').read_text())
    assert not {'sched', 'model_parents', 'adapter_parents'} & set(ck)
    assert ck['records']['format'] == 'model-writer-v1'
    assert all('grading' not in s for s in ck['pool']['states'])
    summary = json.loads((out / 'summary.json').read_text())
    assert not {'tree_schedule', 'model_parents', 'adapter_parents'} & set(summary)
    assert old_spec_digest(out) == OLD_SPEC_DIGEST
    # a checkpoint written before per-tree totals existed still resumes under the old rules
    ck['pool'].pop('tree_T')
    (out / 'checkpoint.json').write_text(json.dumps(ck))
    assert cli.main([write(spec), '--dry-run', '--resume']) == 0
