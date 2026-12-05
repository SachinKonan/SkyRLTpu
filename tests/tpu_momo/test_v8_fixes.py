"""MOMO v8 (commit 'group') review fixes: the draw gate counts parent slots, a failure burst counts once toward
max_failures, a refilled job keeps its lineage rule, a group must hold exactly `children` children, novelty is judged
against the pool's codes at the slot's draw, and groups.jsonl / the summary carry the draw-to-start age, the lineage
depth and the frozen training tail. commit 'job' is untouched (its pinned digests are in the other test files)."""
import asyncio
import json
from pathlib import Path

import pytest

from tpu.momo import backends, cli
from tpu.momo.pool import ChildResult, ParentResult
from tpu.momo.runner import JOB_ID, Expander

from test_cli import block   # noqa: E402,F401  (same directory; `block` is a fixture)
from test_group_commit import CH, build_train, group_run, groups_of, until   # noqa: E402
from test_train_v6 import World   # noqa: E402
from test_v7 import MODELS, Fake, build7, rows_of, sources, v7_spec   # noqa: E402
from test_v7_train import jsonl, net   # noqa: E402,F401


# ---------------------------------------------------------------- 1. draw gate in parent slots

def test_slow_groups_do_not_stop_draws_while_other_models_have_room(tmp_path):
    """The reviews' case: every job has fast groups and slow ones. Under the old gate (max_outstanding JOBS) three
    open jobs stopped every draw. Now jobs keep being drawn while the slow model's groups RUN; draws stop only when
    its capacity is full and max_waiting_slots of its slots wait."""
    gate = asyncio.Event()
    r, log, cfg = build7(sources(tmp_path), 40, tmp_path, gates={'muse': gate}, name='dg', max_out=3,
                         commit='group', groups_path=str(tmp_path / 'dg-groups.jsonl'), max_waiting_slots=8)
    r.cfg.max_outstanding = 200                            # (only the safety bound on open job records)
    r.slots.update(gemma=2, muse=2, inkling=2)             # 16 parents in flight per model
    seen = dict(max_wait=0, max_open=0)

    async def main():
        task = asyncio.create_task(r.run())

        def stalled():
            seen['max_wait'] = max(seen['max_wait'], len(r.wait_slots))
            seen['max_open'] = max(seen['max_open'], r.outstanding)
            return r.out_model['muse'] == 16 and not r._may_draw() and r.out_model['gemma'] == r.out_model['inkling'] == 0
        await until(stalled, 20)
        open_now, done_now = r.outstanding, r.groups_done
        waiting_models = {j.adapters[i].model for j, i in r.wait_slots}
        gate.set()
        out = await asyncio.wait_for(task, 60)
        return out, open_now, done_now, waiting_models
    out, open_now, done_now, waiting_models = asyncio.run(main())
    assert open_now > 3, 'more jobs are open than the old job gate (3) allowed: their fast groups ran'
    assert done_now >= 3 * 8 - 16, 'fast groups of many jobs committed while the slow groups ran'
    assert waiting_models == {'muse'} and 8 <= seen['max_wait'] < 8 + 8, 'at most max_waiting_slots + one job wait'
    assert out['completed_programs'] == cfg.budget_programs and out['groups_done'] == 40 * 8
    for g in groups_of(cfg):
        assert g['start_wait_seconds'] == pytest.approx(g['t_started'] - g['t_drawn'], abs=2e-3)
        assert g['start_wait_seconds'] >= 0


def test_gate_bounds_waiting_and_running_slots_and_open_jobs(tmp_path):
    r, log, cfg = group_run(tmp_path, 4, name='gb', max_out=5, max_waiting_slots=3)
    cap = sum(r.slots.values()) * 8
    assert r._may_draw()
    r.wait_slots = [(None, 0)] * 3
    assert not r._may_draw(), 'max_waiting_slots drawn slots wait: no draw'
    r.wait_slots, r.running_slots = [(None, 0)] * 2, cap + 1
    assert not r._may_draw(), 'waiting + running at capacity + max_waiting_slots: no draw'
    r.running_slots, r.outstanding = cap, 5
    assert not r._may_draw(), 'the safety bound on open job records'
    r.outstanding = 4
    assert r._may_draw()
    job_mode, _, _ = build7(sources(tmp_path), 4, tmp_path, name='jm', max_out=5)
    job_mode.outstanding = 4
    assert job_mode._may_draw() and not job_mode.group
    job_mode.outstanding = 5
    assert not job_mode._may_draw(), "commit 'job': max_outstanding jobs, as before"


# ---------------------------------------------------------------- 2. a failure burst counts once

class Flaky(Fake):
    """Every call in flight when `fail` is set fails with the same error (an ingress hiccup); later calls succeed."""
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.fail, self.inflight, self.failed, self.error = None, 0, 0, 'ingress 503'

    async def expand(self, adapter, parents, children):
        if self.fail is not None and not self.fail.is_set():
            self.inflight += 1
            await self.fail.wait()
            self.failed += 1
            raise RuntimeError(self.error)
        return await super().expand(adapter, parents, children)


def flaky_run(tmp_path, name, max_failures, jobs=6):
    r, log, cfg = build7(sources(tmp_path), jobs, tmp_path, name=name, max_out=50, commit='group',
                         groups_path=str(tmp_path / f'{name}-groups.jsonl'), max_failures=max_failures)
    r.exp['gemma'] = Flaky('gemma', log, seed=0)
    r.exp['gemma'].fail = asyncio.Event()
    return r, cfg


def test_one_ingress_burst_counts_once_toward_max_failures(tmp_path):
    r, cfg = flaky_run(tmp_path, 'fb', max_failures=2)
    flaky = r.exp['gemma']

    async def main():
        task = asyncio.create_task(r.run())
        await until(lambda: flaky.inflight >= 6, 20)       # several gemma groups in flight
        flaky.fail.set()                                   # ... all fail together, with the same error
        return await asyncio.wait_for(task, 60)
    out = asyncio.run(main())
    assert flaky.failed >= 6 and out['failed_jobs'] == flaky.failed, 'every failed attempt is still reported'
    assert out['failure_bursts'] == 1, 'but the burst counts once'
    assert out['completed_programs'] == cfg.budget_programs, 'the run went on (max_failures 2) and finished'
    ck = json.loads(Path(cfg.checkpoint_path).read_text())
    assert ck['failure_bursts'] == 1 and ck['failed_jobs'] == flaky.failed


def test_separate_bursts_still_stop_the_run_and_job_mode_counts_as_before(tmp_path):
    # the model stays down: every retry round after a backoff is a new burst; the third exceeds max_failures 2
    r, cfg = flaky_run(tmp_path, 'fs', max_failures=2)
    flaky = r.exp['gemma']

    class Always(Flaky):
        async def expand(self, adapter, parents, children):
            raise RuntimeError(f'down {JOB_ID.get()}')     # (one signature: digits are blanked)
    r.exp['gemma'] = Always('gemma', [], seed=0)
    r.cfg.backoff_base = 0.02                              # (a real backoff: each retry round is its own burst)
    with pytest.raises(RuntimeError, match='failure bursts'):
        asyncio.run(asyncio.wait_for(r.run(), 60))
    assert r.failure_bursts == 3
    # commit 'job': every failed batch counts, as before
    rj, log, cfgj = build7(sources(tmp_path), 4, tmp_path, name='fj', max_failures=2)
    rj.exp['gemma'] = Always('gemma', [], seed=0)
    rj.cfg.backoff_base = 0.02
    with pytest.raises(RuntimeError, match=r'[0-9]+ failed jobs'):
        asyncio.run(asyncio.wait_for(rj.run(), 60))
    del flaky


# ---------------------------------------------------------------- 4. refill keeps the job's lineage rule

def test_refilled_slots_avoid_the_lineages_of_the_jobs_committed_groups(tmp_path):
    from test_group_commit import hold_first_call
    hook, slow = hold_first_call()
    r, log, cfg = group_run(tmp_path, 6, hook=hook, name='rl')

    async def first():
        task = asyncio.create_task(r.run())
        await until(lambda: r.jobs_done >= 2 and sum(r.open_jobs['j00001'].slot_done) == 7)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    asyncio.run(first())
    r2, log2, cfg2 = group_run(tmp_path, 6, resume=True, name='rl')
    job = next(j for j in r2.refill if j.job_id == 'j00001')
    kept = [job.parents[i]['id'] for i in range(8) if job.slot_done[i]]
    blocked = set()
    for pid in kept:
        blocked |= r2.pool.lineage(r2.pool.by_id[pid])
    assert any(s['id'] in blocked for s in r2.pool.select(8)), 'an unrestricted pick WOULD reuse a kept lineage'
    r2.refill = [job]

    async def refill():
        assert r2._refill_v7()
        new = [job.parents[i]['id'] for i in range(8) if not job.slot_done[i]]
        for t in list(r2.job_tasks):
            t.cancel()
        await asyncio.gather(*list(r2.job_tasks), return_exceptions=True)
        return new
    new = asyncio.run(refill())
    assert len(new) == 1 and new[0] not in blocked, 'not a kept parent, an ancestor of one, or one of its children'
    assert len(set(kept + new)) == 8


# ---------------------------------------------------------------- 6. exactly `children` children per group

class Short(Fake):
    """The first call returns too few children (a truncated shim answer); then normal."""
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.short = 1

    async def expand(self, adapter, parents, children):
        out = await super().expand(adapter, parents, children)
        if self.short:
            self.short -= 1
            return [ParentResult(pr.parent_id, []) for pr in out]
        return out


def test_a_group_with_the_wrong_number_of_children_is_a_failed_attempt(tmp_path):
    r, log, cfg = group_run(tmp_path, 3, name='cc', max_out=50)
    r.exp['gemma'] = Short('gemma', log, seed=0)
    T0 = r.pool.T
    out = asyncio.run(asyncio.wait_for(r.run(), 60))
    assert out['failed_jobs'] == 1 and out['completed_programs'] == cfg.budget_programs
    groups = groups_of(cfg)
    assert len(groups) == 24 and all(g['children'] == CH for g in groups)
    assert r.pool.T - T0 == 24 * CH, 'every charged program is one visit: budget and PUCT totals agree'


# ---------------------------------------------------------------- 7. novelty against the pool at the slot's draw

class Twin(Expander):
    """Every group returns the SAME new program, better than any parent."""
    async def expand(self, adapter, parents, children):
        await asyncio.sleep(0.001 * (1 + hash(parents[0]['id']) % 5))
        return [ParentResult(p['id'], [ChildResult(code='THE SAME NEW PROGRAM', value=9.0)] +
                             [ChildResult(code='', value=None)] * (children - 1)) for p in parents]


def test_two_groups_finding_the_same_new_program_both_win_and_the_pool_keeps_one_copy(tmp_path):
    r, log, cfg = group_run(tmp_path, 1, name='tw', max_out=50)
    for m in MODELS:
        r.exp[m] = Twin()
    n0 = len(r.pool.states)
    out = asyncio.run(asyncio.wait_for(r.run(), 30))
    groups = groups_of(cfg)
    assert [g['win'] for g in groups] == [1] * 8, 'all eight were drawn before any of them committed'
    assert sum(g['added'] for g in groups) == 1 and len(r.pool.states) == n0 + 1, 'the pool dedups the child'
    assert rows_of(cfg)[0]['wins'] == 8 and sum(a['wins'] for a in out['table'].values()) == 8
    # a job drawn AFTER that commit sees the code as known: re-emitting it is no win (as before)
    r2, log2, cfg2 = group_run(tmp_path, 1, name='tw2', max_out=50)
    for m in MODELS:
        r2.exp[m] = Twin()
    r2.pool._codes.add('THE SAME NEW PROGRAM')
    asyncio.run(asyncio.wait_for(r2.run(), 30))
    assert [g['win'] for g in groups_of(cfg2)] == [0] * 8


# ---------------------------------------------------------------- 9. groups.jsonl fields, frozen tail, spec keys

def test_groups_rows_carry_depth_and_the_summary_the_frozen_training_tail(tmp_path, monkeypatch, net):
    world = World(gen=0.001, grade=0.001, fb=0.001)
    monkeypatch.setattr(backends, '_rollout_parent', world.rollout)
    r, cfg = build_train(tmp_path, net, world, jobs=12)
    depth0 = {s['id']: len(s.get('parents') or []) for s in r.pool.states}
    out = asyncio.run(asyncio.wait_for(r.run(), 90))
    groups, ups = jsonl(cfg.groups_path), jsonl(cfg.updates_path)
    for g in groups:
        assert g['parent_depth'] == depth0.get(g['parent'], g['parent_depth']) and g['parent_depth'] >= 0
        assert isinstance(g['best_depth'], int) and g['start_wait_seconds'] is not None
    assert any(g['parent_depth'] > depth0_min for g in groups for depth0_min in [min(depth0.values())])
    tail = out['frozen_tail']
    assert set(tail) == set(r.trainable) and ups
    graded = {n: s['graded_groups'] for n, s in out['train_stats'].items()}
    for n in r.trainable:
        assert 0 <= tail[n] <= graded[n]
        if not any(u['adapter'] == n for u in ups):
            assert tail[n] == graded[n], 'an adapter that never updated: all its groups are tail'
    assert any(tail[n] < graded[n] for n in r.trainable)
    ck = json.loads(Path(cfg.checkpoint_path).read_text())
    assert set(ck['update_started_at_group']) <= set(r.trainable)


def test_spec_keys_for_the_draw_gate(block, tmp_path):
    spec, write = block
    s = v7_spec(spec)
    s.pop('tree_schedule')
    s['commit'] = 'group'
    s['max_waiting_slots'] = 8
    assert cli.load_spec(write(s))['max_waiting_slots'] == 8
    runner, cfg = cli.build(cli.load_spec(write(s)), dry_run=True)
    assert cfg.max_waiting_slots == 8 and cfg.max_outstanding == 4 * sum(mc['slots'] for mc in s['models'].values())
    runner.out_dir_lock.close()
    capped = dict(s, max_outstanding=7, out_dir=str(tmp_path / 'o2'))
    runner, cfg = cli.build(cli.load_spec(write(capped, 'c.json')), dry_run=True)
    assert cfg.max_outstanding == 7
    runner.out_dir_lock.close()
    for bad, msg in [(dict(s, max_waiting_slots=0), 'positive integer'),
                     (dict(v7_spec(spec), max_waiting_slots=8), "needs commit 'group'"),
                     (dict(spec, max_waiting_slots=8), "needs commit 'group'")]:
        with pytest.raises(cli.SpecError, match=msg):
            cli.load_spec(write(bad, 'bad.json'))
