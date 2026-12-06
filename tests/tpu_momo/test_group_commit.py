"""MOMO v8, commit 'group': every parent group commits when it is graded (pool, selector, pending mark, room), the
job stays the dispatch / budget unit and writes its row when its last group has committed. A slow group blocks
nobody, later draws see the fast groups' children, --resume keeps committed groups and redraws only the uncommitted
slots (no group twice, none lost), the default commit 'job' is untouched, and v7-train trains per committed group."""
import asyncio
import json
from pathlib import Path

import pytest

from tpu.momo import backends, cli
from tpu.momo.backends import HttpTinkerExpander
from tpu.momo.pool import Pool
from tpu.momo.runner import AdapterSetExpander, MomoRunner, RunConfig
from tpu.momo.select import TreeAdapterSelector

from test_cli import block   # noqa: E402,F401  (same directory; `block` is a fixture)
from test_train_v6 import World   # noqa: E402
from test_v7 import MODELS, Fake, build7, rows_of, sources, v7_spec   # noqa: E402
from test_v7_train import (HP, SHIM, FakeShim, adapters_for, jsonl, names, net, run_digest,   # noqa: E402,F401
                           unit, v7train_spec)

CH = 4


def group_run(tmp_path, jobs, *, hook=None, resume=False, name='g', max_out=3, p_win=None, **kw):
    r, log, cfg = build7(sources(tmp_path), jobs, tmp_path, hook=hook, resume=resume, name=name, max_out=max_out,
                         commit='group', groups_path=str(tmp_path / f'{name}-groups.jsonl'), **kw)
    if p_win is not None:
        for e in r.exp.values():
            e.p_win = p_win
    return r, log, cfg


def groups_of(cfg):
    return jsonl(cfg.groups_path)


async def until(pred, timeout=10.0):
    t = asyncio.get_running_loop().time() + timeout
    while not pred():
        if asyncio.get_running_loop().time() > t:
            raise AssertionError('condition not reached')
        await asyncio.sleep(0.005)


def hold_first_call():
    """A hook that holds exactly the FIRST expand call (one parent group of the first job) on an event."""
    state = dict(event=None, held=None)

    def hook(adapter, parents):
        if state['held'] is None:
            state['event'] = asyncio.Event()
            state['held'] = (adapter.name, parents[0]['id'])
            return state['event']
        return None
    return hook, state


# ---------------------------------------------------------------- commit at the group, not at the job

def test_fast_groups_commit_at_once_and_a_slow_group_blocks_nobody(tmp_path):
    hook, slow = hold_first_call()
    r, log, cfg = group_run(tmp_path, 6, hook=hook, p_win=1.0)
    T0 = r.pool.T

    async def main():
        task = asyncio.create_task(r.run())
        await until(lambda: r.jobs_done >= 3)              # later jobs finished; the first job's slow group has not
        first = r.open_jobs['j00001']
        assert sum(first.slot_done) == 7 and r.groups_done >= 7 + 3 * 8
        snap = dict(rows=rows_of(cfg), groups=groups_of(cfg), pending=dict(r.pool.pending),
                    first=[bool(x) for x in first.slot_done], T=r.pool.T, programs=r.completed_programs,
                    states=[s['id'] for s in r.pool.states])
        slow['event'].set()
        out = await asyncio.wait_for(task, 20)
        return snap, out
    snap, out = asyncio.run(main())
    held_adapter, held_parent = slow['held']
    # every expand is ONE parent group (its own id), and the first job's seven fast groups are in the pool
    assert all(len(ids) == 1 for _, _, ids in log)
    assert {e[0].rsplit('.p', 1)[0] for e in log if 'j00001' in e[0]} == {'1:j00001'}
    assert 'j00001' not in [x['job'] for x in snap['rows']], 'no row for a job whose last group is not in'
    first_groups = [g for g in snap['groups'] if g['job'] == 'j00001']
    assert len(first_groups) == 7 and held_parent not in [g['parent'] for g in first_groups]
    assert any(s.startswith('j00001:') for s in snap['states'])
    # pool totals, budget and the pending marks follow the groups, not the jobs
    assert snap['T'] - T0 == len(snap['groups']) * CH == snap['programs']
    assert snap['pending'].get(held_parent) == 1, 'the slow parent keeps its mark'
    assert sum(snap['pending'].values()) <= 8 * 3, 'only groups still running hold a mark (3 jobs outstanding)'
    # a LATER job, drawn while the first was still open, expands children of the first job's fast groups
    later = [x for x in snap['rows'] if x['job'] != 'j00001']
    assert len(later) >= 3
    assert any(p.startswith('j00001:') for x in later for p in x['parents']), \
        'a draw in the same job window sees the committed children'
    # the first job: its row comes after the later jobs', with the seven early commits and the late one
    rows = rows_of(cfg)
    assert [x['job'] for x in rows].index('j00001') >= 3 and len(rows) == 6
    row = next(x for x in rows if x['job'] == 'j00001')
    assert row['commit'] == 'group' and len(row['t_committed']) == 8 and row['parents'].count(held_parent) == 1
    i = row['parents'].index(held_parent)
    assert row['t_committed'][i] == max(row['t_committed']) <= row['t_commit']
    assert row['t_commit'] - min(row['t_committed']) > 0, 'the straggler gap of the finished groups'
    assert out['completed_programs'] == cfg.budget_programs == 6 * 8 * CH and out['groups_done'] == 48
    assert r.pool.T - T0 == 48 * CH and not r.pool.pending
    assert all(v == 0 for v in r.out_model.values()) and all(v == 0 for v in r.out_adapter.values())


def test_selector_and_groups_log_record_each_group_once(tmp_path):
    r, log, cfg = group_run(tmp_path, 5)
    out = asyncio.run(r.run())
    groups, rows = groups_of(cfg), rows_of(cfg)
    assert [g['group'] for g in groups] == list(range(1, 41)) and len(rows) == 5
    assert len({(g['job'], g['slot']) for g in groups}) == 40
    # the selector has exactly one trial per group, with the group's win
    assert sum(a['trials'] for a in out['table'].values()) == 40
    assert sum(a['wins'] for a in out['table'].values()) == sum(g['win'] for g in groups)
    # a job row aggregates its groups
    for row in rows:
        mine = sorted((g for g in groups if g['job'] == row['job']), key=lambda g: g['slot'])
        assert row['parents'] == [g['parent'] for g in mine] and row['adapters'] == [g['adapter'] for g in mine]
        assert row['win_per_parent'] == [g['win'] for g in mine] and row['wins'] == sum(g['win'] for g in mine)
        assert row['valid_per_parent'] == [g['valid'] for g in mine] and row['added'] == sum(g['added'] for g in mine)
        assert row['t_committed'] == [g['t_committed'] for g in mine]
        assert row['grading_per_parent'] and len(row['best_child_farm']) == 8
    # the pool history replays from groups.jsonl: visits and the states added
    assert sum(len(g['child_values']) for g in groups) == r.pool.T - Pool.from_trees(sources(tmp_path)).T
    added = [s for g in groups for s, _ in g['added_states']]
    assert len(added) == len(set(added)) == sum(row['added'] for row in rows)
    assert set(added) <= {s['id'] for s in r.pool.states} | set(added)
    ck = json.loads(Path(cfg.checkpoint_path).read_text())
    assert ck['commit'] == 'group' and ck['groups_done'] == 40 and ck['open_jobs'] == []


# ---------------------------------------------------------------- resume

def test_resume_keeps_committed_groups_and_redraws_only_the_uncommitted_slots(tmp_path):
    hook, slow = hold_first_call()
    r, log, cfg = group_run(tmp_path, 6, hook=hook)
    T0 = r.pool.T

    async def first():
        task = asyncio.create_task(r.run())
        await until(lambda: r.jobs_done >= 2 and sum(r.open_jobs['j00001'].slot_done) == 7)
        task.cancel()                                      # SIGTERM: the slow group never came back
        await asyncio.gather(task, return_exceptions=True)
    asyncio.run(first())
    ck = json.loads(Path(cfg.checkpoint_path).read_text())
    done1 = ck['groups_done']
    assert ck['commit'] == 'group' and ck['completed_programs'] == done1 * CH
    open1 = {o['job']: o for o in ck['open_jobs']}
    assert sum(x is not None for x in open1['j00001']['slots']) == 7
    assert all(any(o['slots']) for o in ck['open_jobs']), 'jobs with no committed group are not kept (v7: redrawn)'
    groups1 = groups_of(cfg)[:done1]
    kept = {(g['job'], g['slot']): g['parent'] for g in groups1}
    rows1 = len(rows_of(cfg))
    assert rows1 == ck['jobs_done'] and 'j00001' not in [x['job'] for x in rows_of(cfg)]

    r2, log2, cfg2 = group_run(tmp_path, 6, resume=True)
    assert r2.groups_done == done1 and r2.charged == done1 * CH and [j.job_id for j in r2.refill] == sorted(open1)
    assert cli._trim_log(Path(cfg2.groups_path), r2.groups_done, orphans='groups.orphaned.jsonl') == \
        len(groups_of(cfg)) - done1
    assert cli._trim_log(Path(cfg2.log_path), r2.jobs_done) == 0
    out = asyncio.run(asyncio.wait_for(r2.run(), 30))
    groups, rows = groups_of(cfg2), rows_of(cfg2)
    # exact budget: every (job, slot) committed exactly once, 6 jobs x 8 groups
    assert out['completed_programs'] == cfg2.budget_programs and out['groups_done'] == 48 == len(groups)
    assert len({(g['job'], g['slot']) for g in groups}) == 48 and len(rows) == 6
    assert r2.pool.T - T0 == 48 * CH and sum(a['trials'] for a in out['table'].values()) == 48
    # the groups committed before the stop were not run again; only the open jobs' other slots were
    redone = [(e[0], e[2][0]) for e in log2]
    assert len(redone) == 48 - done1
    for (job, slot), parent in kept.items():
        assert next(g for g in groups if (g['job'], g['slot']) == (job, slot))['parent'] == parent
        assert not any(f'{job}.p{slot}' in ext.split(':', 1)[1] for ext, _ in redone)
    row = next(x for x in rows if x['job'] == 'j00001')
    slots = open1['j00001']['slots']
    missing = slots.index(None)
    assert [p for i, p in enumerate(row['parents']) if i != missing] == [x['parent'] for x in slots if x]
    assert row['t_committed'][missing] == max(row['t_committed'])
    assert len({x['job'] for x in rows}) == 6 and all(len(x['parents']) == 8 for x in rows)


def test_resume_refuses_the_other_commit_mode(tmp_path):
    r, log, cfg = group_run(tmp_path, 2)
    asyncio.run(r.run())
    with pytest.raises(ValueError, match="commit 'group'"):
        build7(sources(tmp_path), 2, tmp_path, resume=True, name='g')                    # the same checkpoint, commit 'job'
    rj, _, cfgj = build7(sources(tmp_path), 2, tmp_path, name='j')
    asyncio.run(rj.run())
    with pytest.raises(ValueError, match="commit 'job'"):
        build7(sources(tmp_path), 2, tmp_path, resume=True, name='j', commit='group')
    with pytest.raises(ValueError, match='tree_schedule'):
        build7(sources(tmp_path), 2, tmp_path, name='s', commit='group',
               schedule=dict(warmup_steps=1, keep_value=1, keep_gain=1, phase_b_steps=1, parents_per_step=8))


# ---------------------------------------------------------------- the default is untouched

def test_default_commit_job_is_unchanged(tmp_path):
    r, log, cfg = build7(sources(tmp_path), 4, tmp_path, name='job')
    assert r.cfg.commit == 'job' and not r.group
    out = asyncio.run(r.run())
    ck = json.loads(Path(cfg.checkpoint_path).read_text())
    assert not {'commit', 'groups_done', 'open_jobs'} & set(ck) and 'groups_done' not in out
    rows = rows_of(cfg)
    assert all('commit' not in x and 't_committed' not in x for x in rows)
    assert all(len(ids) > 0 for _, _, ids in log) and any(len(ids) > 1 for _, _, ids in log), 'batches per adapter'
    assert all('.p' not in ext for ext, _, _ in log) and not (tmp_path / 'job-groups.jsonl').exists()


def test_spec_flag_dry_run_and_digest_of_the_job_mode(block, tmp_path, capsys):
    spec, write = block
    s = v7_spec(spec)
    s.pop('tree_schedule')
    base = json.loads(json.dumps(s))
    assert cli.main([write(base, 'job.json'), '--dry-run']) == 0
    digest_default = run_digest(Path(base['out_dir']))
    explicit = dict(json.loads(json.dumps(s)), commit='job', out_dir=str(tmp_path / 'out-job'))
    assert cli.main([write(explicit, 'job2.json'), '--dry-run']) == 0
    assert run_digest(Path(explicit['out_dir'])) == digest_default, "commit 'job' written out = the default"
    g = dict(json.loads(json.dumps(s)), commit='group', out_dir=str(tmp_path / 'out-group'))
    assert cli.main([write(g, 'group.json'), '--validate-only', '--static']) == 0
    assert 'commit per group' in capsys.readouterr().out
    assert cli.main([write(g, 'group.json'), '--dry-run']) == 0
    out = Path(g['out_dir'])
    rows, groups = jsonl(out / 'jobs.jsonl'), jsonl(out / 'groups.jsonl')
    assert len(rows) == 20 and len(groups) == 160 and all(x['commit'] == 'group' for x in rows)
    assert json.loads((out / 'summary.json').read_text())['completed_programs'] == 20 * 8 * 4
    # --resume with the other mode is refused; bad values and combinations are spec errors
    with pytest.raises(cli.SpecError, match='resume'):
        cli.build(cli.load_spec(write(dict(g, commit='job'), 'g-as-job.json')), dry_run=True, resume=True)
    for change, msg in [(dict(commit='parent'), "commit must be 'job'"),
                        (dict(commit='group', tree_schedule=v7_spec(spec)['tree_schedule']), 'remove tree_schedule')]:
        with pytest.raises(cli.SpecError, match=msg):
            cli.load_spec(write(dict(g, **change), 'bad.json'))
    old = json.loads(json.dumps(spec))
    old['commit'] = 'group'
    with pytest.raises(cli.SpecError, match="needs selection.rule 'tree_adapter_ts'"):
        cli.load_spec(write(old, 'old.json'))


# ---------------------------------------------------------------- v7-train: a group trains at its own commit

def build_train(tmp_path, net, world, *, jobs, G=2, children=3, resume=False, run='run', commit='group'):
    srcs = sources(tmp_path) if not resume else None
    lock = asyncio.Lock()
    gemma = AdapterSetExpander({n: unit(world, net, tmp_path, n, lock, run=run) for n in names('gemma')})
    if net.shim is None:
        net.shim = FakeShim({n: f'tinker://{n}/sampler_weights/000012' for n in names('inkling')})
    inkling = AdapterSetExpander({n: HttpTinkerExpander(SHIM, train_url=SHIM, train_adapter=n,
                                                        train_ref=f'tinker://{n}/sampler_weights/000012',
                                                        send_adapter=True, retry_delay=0.01)
                                  for n in names('inkling')})
    exps = {'gemma': gemma, 'muse': Fake('muse', []), 'inkling': inkling}
    cfg = RunConfig(budget_programs=jobs * 8 * children, parents_per_job=8, children=children, eps=1e-7,
                    max_outstanding=4, checkpoint_every=1, checkpoint_path=str(tmp_path / f'{run}-ck.json'),
                    log_path=str(tmp_path / f'{run}-jobs.jsonl'), updates_path=str(tmp_path / f'{run}-updates.jsonl'),
                    backoff_base=0.0, train_mode='v7', groups_per_update=G, inflight_fb=2, job_prefix='b1',
                    commit=commit, groups_path=str(tmp_path / f'{run}-groups.jsonl') if commit == 'group' else None)
    trees = json.loads((tmp_path / 'trees.json').read_text()) if resume else {s.tree_id: s.owner for s in srcs}
    (tmp_path / 'trees.json').write_text(json.dumps(trees))
    sel = TreeAdapterSelector(adapters_for(tmp_path), HP, trees, seed=0)
    slots = {m: 4 for m in exps}
    if resume:
        return MomoRunner.resume(cfg.checkpoint_path, sel, exps, slots, cfg), cfg
    return MomoRunner(Pool.from_trees(srcs, pending_cap=2), sel, exps, slots, cfg), cfg


def test_v7_train_trains_each_adapter_on_its_own_committed_groups(tmp_path, monkeypatch, net):
    world = World(gen=0.001, grade=0.001, fb=0.001)
    monkeypatch.setattr(backends, '_rollout_parent', world.rollout)
    r, cfg = build_train(tmp_path, net, world, jobs=24)
    out = asyncio.run(asyncio.wait_for(r.run(), 90))
    rows, ups, groups = jsonl(cfg.log_path), jsonl(cfg.updates_path), jsonl(cfg.groups_path)
    assert out['completed_programs'] == cfg.budget_programs and len(rows) == 24 and len(groups) == 24 * 8
    assert ups and {r.unit_model[u['adapter']] for u in ups} == {'gemma', 'inkling'}
    by_adapter: dict[str, list] = {}
    for u in ups:
        by_adapter.setdefault(u['adapter'], []).append(u['version'])
    assert all(v == list(range(1, len(v) + 1)) for v in by_adapter.values())
    # each group has its own id; a trainable adapter's group records the version that generated it
    by_batch = {g['batch']: g for g in groups if g['batch']}
    assert len(by_batch) == sum(1 for g in groups if g['model'] != 'muse')
    for g in groups:
        assert (g['version'] is None) == (g['model'] == 'muse') == (g['batch'] is None)
        if g['batch']:
            assert g['batch'].split('~')[0] == f"{g['job_ext']}.p{g['slot']}"
    for row in rows:
        mine = sorted((g for g in groups if g['job'] == row['job']), key=lambda g: g['slot'])
        assert row['versions'] == [g['version'] for g in mine] and row['batch_ids'] == [g['batch'] for g in mine]
    # an update trains ONLY on groups of its own adapter, generated by the version it replaces, all committed
    committed_at = {g['batch']: g['group'] for g in groups if g['batch']}
    for u in ups:
        if u['model'] == 'gemma':
            assert len(u['groups']) == u['n_groups'] == 2
            ids = [gid.rsplit('_', 1)[0] for gid in u['groups']]                 # '<batch id with : as _>_00'
            mine = {b.replace(':', '_'): g for b, g in by_batch.items()}
        else:
            ids, mine = list(u['jobs']), by_batch
        for b in ids:
            assert mine[b]['adapter'] == u['adapter'] and mine[b]['version'] == u['version'] - 1
    assert committed_at and any(v > 0 for g in groups if (v := g['version']) is not None)
    # per-adapter accounting as in commit 'job'
    stats = out['train_stats']
    assert sum(s['graded_groups'] for s in stats.values()) == sum(out['adapter_parents'].get(n, 0) for n in r.trainable)
    ck = json.loads(Path(cfg.checkpoint_path).read_text())
    for n in r.trainable:
        assert ck['train'][n]['update'] == len(by_adapter.get(n, []))


def test_v7_train_group_commit_resumes(tmp_path, monkeypatch, net):
    world = World(gen=0.001, grade=0.001, fb=0.001)
    monkeypatch.setattr(backends, '_rollout_parent', world.rollout)
    r, cfg = build_train(tmp_path, net, world, jobs=16)

    async def first():
        task = asyncio.create_task(r.run())
        await until(lambda: r.groups_done >= 50, 60)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    asyncio.run(first())
    ck = json.loads(Path(cfg.checkpoint_path).read_text())
    done1 = ck['groups_done']
    assert done1 >= 50 and ck['completed_programs'] == done1 * 3
    r2, cfg2 = build_train(tmp_path, net, world, jobs=16, resume=True)
    cli._trim_log(Path(cfg2.groups_path), r2.groups_done, orphans='groups.orphaned.jsonl')
    cli._trim_log(Path(cfg2.log_path), r2.jobs_done)
    out = asyncio.run(asyncio.wait_for(r2.run(), 90))
    groups, rows = jsonl(cfg2.groups_path), jsonl(cfg2.log_path)
    assert out['completed_programs'] == cfg2.budget_programs and len(groups) == 16 * 8 and len(rows) == 16
    assert len({(g['job'], g['slot']) for g in groups}) == 16 * 8
    assert len({g['batch'] for g in groups if g['batch']}) == sum(1 for g in groups if g['batch'])
    assert any(g['job_ext'].startswith('b1:2:') for g in groups[done1:])


# ---------------------------------------------------------------- capacity: only the model cap binds

def test_adapter_cap_equal_to_the_model_capacity_lets_one_adapter_take_it_all(tmp_path):
    """v8 specs set models.<m>.max_parents_per_adapter = slots x parents_per_job (cli.adapter_caps): the favoured
    adapter may hold every parent its model can, and then its siblings have no room (the model cap)."""
    ppj, slots = 8, 4
    caps = {f'{m}-s{s}-a12': slots * ppj for m in MODELS for s in (1, 2, 3)}
    r, log, cfg = group_run(tmp_path, 2, slots=slots, adapter_caps=caps)
    free = r._free_v7()
    assert set(free.values()) == {slots * ppj}, 'an idle adapter may take the whole model capacity'
    fav = 'gemma-s2-a12'
    r.out_adapter[fav] = r.out_model['gemma'] = slots * ppj        # all of gemma's parents drew one adapter
    free = r._free_v7()
    assert free[fav] == 0 and free['gemma-s1-a12'] == 0 and free['gemma-s3-a12'] == 0, 'the MODEL is full'
    assert free['muse-s1-a12'] == slots * ppj
    r.out_adapter[fav] = r.out_model['gemma'] = slots * ppj - 3
    assert r._free_v7()[fav] == 3 == r._free_v7()['gemma-s1-a12']
    # without the per-adapter value the spec-wide default (2 x parents_per_job) would throttle it
    r2, _, _ = group_run(tmp_path, 2, slots=slots, name='d')
    assert set(r2._free_v7().values()) == {2 * ppj}


# ---------------------------------------------------------------- capacity may change across --resume

def test_resume_with_other_slots_caps_and_max_outstanding(tmp_path):
    """Inkling starts at 2 slots and may go to 4: slots, the per-adapter caps and max_outstanding come from the spec
    at every start and are not in the checkpoint, so a resume with other values is accepted and accounts exactly."""
    hook, slow = hold_first_call()
    caps2 = {f'{m}-s{s}-a12': (2 if m == 'inkling' else 4) * 8 for m in MODELS for s in (1, 2, 3)}
    r, log, cfg = group_run(tmp_path, 8, hook=hook, slots=4, max_out=3, adapter_caps=caps2)
    r.slots['inkling'] = 2
    T0 = r.pool.T

    async def first():
        task = asyncio.create_task(r.run())
        await until(lambda: r.jobs_done >= 2 and 'j00001' in r.open_jobs)
        assert max(r.out_model.values()) <= 4 * 8 and r.out_model['inkling'] <= 2 * 8
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    asyncio.run(first())
    ck = json.loads(Path(cfg.checkpoint_path).read_text())
    assert not {'slots', 'max_outstanding', 'adapter_caps', 'max_parents_per_adapter'} & set(ck)
    done1 = ck['groups_done']
    # resume: inkling 2 -> 4 slots, every per-adapter cap = its model's capacity, more jobs outstanding
    caps4 = {name: 6 * 8 if not name.startswith('inkling') else 4 * 8 for name in caps2}
    r2, log2, cfg2 = group_run(tmp_path, 8, resume=True, slots=6, max_out=18, adapter_caps=caps4)
    r2.slots['inkling'] = 4
    assert r2.cfg.max_outstanding == 18 and r2._free_v7()['inkling-s1-a12'] == 32 and r2._free_v7()['gemma-s1-a12'] == 48
    assert all(v == 0 for v in r2.out_model.values()) and not r2.pool.pending and r2.charged == done1 * CH
    cli._trim_log(Path(cfg2.groups_path), r2.groups_done, orphans='groups.orphaned.jsonl')
    cli._trim_log(Path(cfg2.log_path), r2.jobs_done)
    peak = {}
    real = r2._start_slot

    def watch(job, i):
        real(job, i)
        for m, v in r2.out_model.items():
            peak[m] = max(peak.get(m, 0), v)
    r2._start_slot = watch
    out = asyncio.run(asyncio.wait_for(r2.run(), 30))
    assert out['completed_programs'] == cfg2.budget_programs and out['groups_done'] == 64
    groups = groups_of(cfg2)
    assert len({(g['job'], g['slot']) for g in groups}) == 64 == len(groups) and len(rows_of(cfg2)) == 8
    assert r2.pool.T - T0 == 64 * CH and all(v == 0 for v in r2.out_model.values()) and not r2.pool.pending
    assert peak['inkling'] <= 4 * 8 and max(peak.values()) <= 6 * 8, 'the new caps are the ones enforced'


def test_cli_resume_accepts_changed_capacity_fields(block, tmp_path):
    spec, write = block
    s = v7_spec(spec)
    s.pop('tree_schedule')
    s.update(commit='group', max_outstanding=6)
    s['budget'] = {'jobs': 6, 'parents_per_job': 8, 'children': 4}
    assert cli.main([write(s), '--dry-run']) == 0
    out = Path(s['out_dir'])
    n_rows = len(jsonl(out / 'jobs.jsonl'))
    more = json.loads(json.dumps(s))
    more['budget']['jobs'] = 6
    for m in more['models']:
        more['models'][m]['slots'] = 5                      # 2 -> 5 slots
    more.update(max_outstanding=12, max_parents_per_adapter=40)
    runner, cfg = cli.build(cli.load_spec(write(more, 'more.json')), dry_run=True, resume=True)
    assert runner.slots == {m: 5 for m in more['models']} and cfg.max_outstanding == 12
    assert cfg.max_parents_per_adapter == 40 and runner.jobs_done == n_rows == 6
    runner.out_dir_lock.close()


# ---------------------------------------------------------------- every slot starts on its own (per-batch start)

def test_a_blocked_model_does_not_delay_the_other_models_groups_of_the_same_job(tmp_path):
    import time
    gate = asyncio.Event()
    r, log, cfg = build7(sources(tmp_path), 10, tmp_path, gates={'inkling': gate}, name='pb', max_out=6,
                         commit='group', groups_path=str(tmp_path / 'pb-groups.jsonl'))
    r.slots['inkling'] = 1                                  # inkling: 8 parents in flight, and they do not come back

    async def main():
        task = asyncio.create_task(r.run())
        await until(lambda: r.out_model['inkling'] == 8 and any(a.model == 'inkling' for j, i in r.wait_slots
                                                                for a in [j.adapters[i]])
                    and not r._may_draw() and r.running_slots == 8)
        # (the draw gate counts parent slots: with 8 inkling slots running and >= 8 more waiting, nothing is drawn)
        assert 8 <= len(r.wait_slots) < 16 and r.outstanding <= 6
        # every job still open has only inkling slots left (running or waiting); gemma and muse never waited on them
        waiting = [(j.job_id, i, j.adapters[i].model) for j, i in r.wait_slots]
        assert {m for _, _, m in waiting} == {'inkling'}
        groups = groups_of(cfg)
        open_jobs = set(r.inflight)
        assert len(open_jobs) == r.outstanding and {j for j, _, _ in waiting} <= open_jobs
        done_in_open = [g for g in groups if g['job'] in open_jobs]
        assert done_in_open and {g['model'] for g in done_in_open} <= {'gemma', 'muse'}
        blocked_job = waiting[0][0]
        assert any(g['job'] == blocked_job for g in groups), \
            "the job's gemma / muse groups started and committed while its inkling group waits for room"
        # budget and marks: charged = committed + running + waiting groups; each of the latter holds its parent
        assert r.charged == (r.groups_done + r.running_slots + len(r.wait_slots)) * CH
        held = [j.parents[i]['id'] for j, i in r.wait_slots] + \
               [p['id'] for j in r.inflight.values() for i, p in enumerate(j.parents)
                if not j.slot_done[i] and j.slot_started[i] is not None]
        assert sum(r.pool.pending.values()) == len(held) == r.running_slots + len(r.wait_slots)
        assert all(r.pool.pending.get(p, 0) >= 1 for p in held)
        assert r.out_model['gemma'] == r.out_model['muse'] == 0
        n_rows = len(jsonl(cfg.log_path))
        gate.set()
        out = await asyncio.wait_for(task, 30)
        return out, n_rows
    out, n_rows = asyncio.run(main())
    assert out['completed_programs'] == cfg.budget_programs and out['groups_done'] == 80 and len(rows_of(cfg)) == 10
    assert n_rows < 10 and not r.pool.pending and r.wait_slots == [] and r.running_slots == 0
    assert all(v == 0 for v in r.out_model.values()) and r.outstanding == 0
    # the draw was never changed: every group ran on the adapter drawn for its slot, and inkling never exceeded 8
    for row in rows_of(cfg):
        assert len(row['t_started']) == 8
        for a, t0, t1 in zip(row['adapters'], row['t_started'], row['t_committed']):
            assert t0 is not None and t0 <= t1 <= row['t_commit'] + 1e-3
    ran = {(e[0].split(':', 1)[1], e[1]) for e in log}
    for g in groups_of(cfg):
        assert (f"{g['job']}.p{g['slot']}", g['adapter']) in ran
        assert g['t_drawn'] <= g['t_started'] <= g['t_committed']
    del time


def test_a_model_in_backoff_holds_only_its_own_slots_and_the_run_ends(tmp_path):
    import time
    r, log, cfg = build7(sources(tmp_path), 4, tmp_path, name='bo', max_out=2, commit='group',
                         groups_path=str(tmp_path / 'bo-groups.jsonl'))
    t0 = time.time()
    r.backoff_until['muse'] = time.monotonic() + 0.4        # muse: no group starts for 0.4 s
    out = asyncio.run(asyncio.wait_for(r.run(), 30))
    groups = groups_of(cfg)
    assert out['groups_done'] == 32 and out['completed_programs'] == cfg.budget_programs
    muse = [g for g in groups if g['model'] == 'muse']
    others = [g for g in groups if g['model'] != 'muse']
    assert muse and all(g['t_started'] >= t0 + 0.39 for g in muse), 'a model in backoff starts nothing'
    assert any(g['t_committed'] < t0 + 0.3 for g in others), 'the other models did not wait for it'
    assert not r.pool.pending and r.outstanding == 0


# ---------------------------------------------------------------- MOMO v8-fast spec keys (runner: test_momo.py)

def test_v8fast_spec_keys_validate_and_dry_run(block, tmp_path):
    spec, write = block
    s = v7_spec(spec)
    s.pop('tree_schedule')
    for a in s['adapters']:                       # own adapters '<tree_id>-a12' (the block's trees are 'circuit-...')
        a['name'] = 'circuit-' + a['name']
    g = dict(s, commit='group', fill_idle=True, fill_idle_waiting_per_model=8, explore_every=3,
             out_dir=str(tmp_path / 'out-fast'))
    assert cli.main([write(g, 'fast.json'), '--dry-run']) == 0
    out = Path(g['out_dir'])
    rows, groups = jsonl(out / 'jobs.jsonl'), jsonl(out / 'groups.jsonl')
    assert len(groups) == 160 and len(rows) > 20          # an exploration job has one parent per tree: 4 here
    assert sorted(x['job'] for x in rows if x['explore']) == [f'j{n:05d}' for n in range(3, len(rows) + 1, 3)]
    assert all(len(x['parents']) == 4 for x in rows if x['explore'])
    assert all(x['adapter'] == x['tree'] + '-a12' for x in groups if x['explore'])
    assert all(isinstance(x['fill_redraw'], bool) for x in groups)
    for change, msg in [(dict(commit='job'), "needs commit 'group'"),
                        (dict(fill_idle='yes'), 'fill_idle must be'),
                        (dict(fill_idle=False), 'needs fill_idle true'),
                        (dict(fill_idle_waiting_per_model={'nope': 3}), 'fill_idle_waiting_per_model'),
                        (dict(explore_every=-1), 'explore_every must be'),
                        (dict(adapters=s['adapters'][1:]), 'own adapter')]:
        bad = dict(g, **change)
        if change.get('commit') == 'job':
            bad.pop('max_waiting_slots', None)
        with pytest.raises(cli.SpecError, match=msg):
            cli.load_spec(write(bad, 'bad.json'))
