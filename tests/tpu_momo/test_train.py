"""MOMO-train on CPU (fakes only): trajectory groups captured + persisted per job, the barrier (dispatch held, in-flight
jobs drained, only models with >= min_jobs updated, the rest carried), barrier timeout (cancelled + refunded, not
retried before the barrier), sampler swap seen by later jobs, frozen control, checkpoint / resume of versions."""
import asyncio
import json
import os
import pickle
import random
import sys
import types

import pytest

from tpu.momo import backends
from tpu.momo.backends import TrainGroup
from tpu.momo.pool import ChildResult, ParentResult, Pool
from tpu.momo.runner import JOB_ID, Expander, MomoRunner, RunConfig, load_groups
from tpu.momo.select import Adapter, TableSelector

from test_momo import make_tree   # noqa: E402  (same directory)


@pytest.fixture
def sources(tmp_path):
    return [make_tree(tmp_path / f't{i}.json', f'{o}{i}', o, base=b, seed=i)
            for i, (o, b) in enumerate([('gemma', 0.6), ('gemma', 0.58), ('qwen', 0.55), ('qwen', 0.5)])]


class Group:
    """Stands in for a ttt_discover TrajectoryGroup (picklable, carries who sampled it)."""
    def __init__(self, job, parent, version):
        self.job, self.parent, self.version = job, parent, version


class TrainFake(Expander):
    """Trainable fake: children carry the adapter version that sampled them; train() bumps the version."""
    trainable = True

    def __init__(self, model, events, runner_ref, *, sleep=0.01, hang=(), fail_train=False, seed=0):
        self.model, self.events, self.runner_ref = model, events, runner_ref
        self.version, self.sleep, self.hang, self.fail_train = 0, sleep, set(hang), fail_train
        self.rng = random.Random(seed)
        self.calls = 0
        self.restored = None
        self.skip = False           # train() reports a skipped update (no trainable datum)
        self.on_train = None        # hook(self) at the start of train()

    async def expand(self, adapter, parents, children):
        self.calls += 1
        jid = JOB_ID.get()
        self.events.append(('start', self.model, jid, self.version))
        try:
            if self.calls in self.hang:
                await asyncio.Event().wait()
            await asyncio.sleep(self.sleep * self.rng.random())
        finally:
            self.events.append(('end', self.model, jid, self.version))
        out = []
        for p in parents:
            pv = float(p['value'] or 0.0)
            kids = [ChildResult(code=f'{jid}:{p["id"]}:{c}', value=pv + 0.001 * self.rng.random()) for c in range(children)]
            out.append(ParentResult(p['id'], kids, trajectory=TrainGroup(Group(jid, p['id'], self.version),
                                                                         builder=object(), tags=['env'],
                                                                         parent_id=p['id'])))
        return out

    async def train(self, job_ids, groups):
        r = self.runner_ref[0]
        self.events.append(('train', self.model, tuple(job_ids), r.outstanding))
        if self.on_train:
            await self.on_train(self)
        if self.fail_train:
            raise RuntimeError('trainer down')
        if self.skip:
            return dict(skipped='no datum left', n_groups=len(groups))
        assert all(g.group.version == self.version for g in groups)      # on-policy: sampled by the current adapter
        assert all(g.builder is None or not hasattr(g.builder, 'x') for g in groups)
        self.version += 1
        return dict(n_groups=len(groups), n_datums=len(groups) * 4, dropped_too_long=0,
                    state_path=f'state-{self.model}-{self.version}', sampler_path=f'sampler-{self.model}-{self.version}')

    def train_state(self):
        return dict(version=self.version, state_path=f'state-{self.model}-{self.version}')

    def restore_train_state(self, state):
        self.restored = dict(state)
        self.version = state['version']


def make(sources, tmp_path, *, script=None, jobs=12, every=4, min_jobs=2, frozen=False, timeout=None, hang=None,
         fail_train=None, ckpt=True, slots=2):
    pool = Pool.from_trees(sources, pending_cap=2)
    ads = [Adapter('gemma-a', 'gemma', 'state-g12'), Adapter('qwen-a', 'qwen', 'state-q12')]
    sel = TableSelector(ads, {'gemma': 0.3, 'qwen': 0.3}, seed=0)
    if script is not None:                      # deterministic model per dispatch
        it = iter(script)
        sel.choose_model = lambda writers, allowed_models=None: next(it)
    events, ref = [], [None]
    exps = {m: TrainFake(m, events, ref, hang=(hang or {}).get(m, ()), fail_train=(fail_train == m), seed=k)
            for k, m in enumerate(('gemma', 'qwen'))}
    cfg = RunConfig(budget_programs=jobs * 8 * 4, parents_per_job=8, children=4, max_outstanding=8,
                    checkpoint_path=str(tmp_path / 'ck.json') if ckpt else None, checkpoint_every=1, backoff_base=0.0,
                    log_path=str(tmp_path / 'jobs.jsonl'), train_every_jobs=every, train_min_jobs=min_jobs,
                    barrier_timeout=timeout, train_frozen=frozen, groups_dir=str(tmp_path / 'groups'),
                    job_prefix='b1', updates_path=str(tmp_path / 'updates.jsonl'), max_waiting_per_model=0)
    r = MomoRunner(pool, sel, exps, {'gemma': slots, 'qwen': slots}, cfg)
    ref[0] = r
    return r, events


def windows(events):
    """Split the event log at train events / barrier boundaries: starts between trains."""
    out, cur = [], []
    for e in events:
        if e[0] == 'start':
            cur.append(e)
        elif e[0] == 'train':
            out.append(cur)
            cur = []
    return out + [cur]


def test_groups_captured_and_persisted(sources, tmp_path):
    r, events = make(sources, tmp_path, jobs=4, every=4, script=['gemma'] * 4)
    asyncio.run(r.run())
    files = sorted(os.listdir(tmp_path / 'groups'))
    assert files == ['b1_1_j00001.pkl', 'b1_1_j00002.pkl', 'b1_1_j00003.pkl', 'b1_1_j00004.pkl']
    groups = load_groups(str(tmp_path / 'groups' / 'b1_1_j00001.pkl'))
    assert len(groups) == 8 and all(g.builder is None and g.tags == ['env'] for g in groups)   # builder not pickled
    assert groups[0].env_group_builder().logging_tags() == ['env']
    assert {g.group.job for g in groups} == {'b1:1:j00001'}                                     # external job id


def test_barrier_holds_dispatch_waits_and_trains_only_models_with_min_jobs(sources, tmp_path):
    # window 1: g g g q -> gemma trains (3 jobs), qwen carries 1; window 2: q g g g -> qwen trains on 2, gemma on 3
    script = ['gemma', 'gemma', 'gemma', 'qwen', 'qwen', 'gemma', 'gemma', 'gemma', 'qwen', 'qwen', 'qwen', 'qwen']
    r, events = make(sources, tmp_path, script=script, jobs=12, every=4)
    out = asyncio.run(r.run())
    trains = [e for e in events if e[0] == 'train']
    assert all(e[3] == 0 for e in trains)                        # nothing in flight while training
    # every start before a train has ended before it
    started, ended = set(), set()
    for e in events:
        if e[0] == 'start':
            started.add(e[2])
        elif e[0] == 'end':
            ended.add(e[2])
        else:
            assert started == ended
    w = windows(events)
    assert all(len(x) <= 4 for x in w)
    # models of one barrier train in parallel (any order); job ids in commit order
    assert sorted((e[1], sorted(e[2])) for e in trains) == [
        ('gemma', ['b1:1:j00001', 'b1:1:j00002', 'b1:1:j00003']),
        ('gemma', ['b1:1:j00006', 'b1:1:j00007', 'b1:1:j00008']),
        ('qwen', ['b1:1:j00004', 'b1:1:j00005']),                   # qwen's carried job + the new one
    ]
    assert [e for e in trains if e[1] == 'qwen'][0][2][0] == 'b1:1:j00004'
    # the last window ends the budget: no update after it
    assert out['barriers'] == 3 and sorted(r.train['qwen']['pending']) == ['b1:1:j00009', 'b1:1:j00010', 'b1:1:j00011', 'b1:1:j00012']
    assert [u['update'] for u in out['updates']['gemma']] == [1, 2] and len(out['updates']['qwen']) == 1
    rows = [json.loads(x) for x in open(tmp_path / 'updates.jsonl')]
    assert {(x['model'], x['update']) for x in rows} == {('gemma', 1), ('gemma', 2), ('qwen', 1)}
    assert rows[0]['n_groups'] == 24 and sorted(rows[0]['jobs']) == ['b1:1:j00001', 'b1:1:j00002', 'b1:1:j00003']


def test_sampler_swap_is_used_by_later_jobs(sources, tmp_path):
    r, events = make(sources, tmp_path, script=['gemma'] * 12, jobs=12, every=4)
    asyncio.run(r.run())
    versions = [e[3] for e in events if e[0] == 'start']
    assert versions == [0] * 4 + [1] * 4 + [2] * 4
    jobrows = [json.loads(x) for x in open(tmp_path / 'jobs.jsonl')]
    assert sorted(x['update'] for x in jobrows) == [0] * 4 + [1] * 4 + [2] * 4


def test_barrier_timeout_cancels_refunds_and_retries_after_the_barrier(sources, tmp_path):
    # gemma's 2nd call hangs; at the barrier timeout it is cancelled + refunded, and re-dispatched only after the
    # update (so with the new adapter), never inside the same window.
    r, events = make(sources, tmp_path, script=['gemma'] * 20, jobs=8, every=4, timeout=0.3,
                     hang={'gemma': {2}})
    out = asyncio.run(asyncio.wait_for(r.run(), 20))
    assert out['completed_programs'] == 8 * 32 and out['failed_jobs'] == 0 and out['barrier_cancelled'] == 1 and r.failures == 0
    w = windows(events)
    assert len(w[0]) == 4                                   # the hung job's refund was not re-dispatched in window 1
    assert all(e[3] == 1 for e in w[1])                     # the retry runs on the updated adapter
    assert r.pool.pending == {} and r.outstanding == 0
    assert r.train['gemma']['updates'][0]['jobs'] and len(r.train['gemma']['updates'][0]['jobs']) == 3


def test_frozen_control_runs_the_barrier_without_updates(sources, tmp_path):
    r, events = make(sources, tmp_path, script=['gemma', 'qwen'] * 6, jobs=12, every=4, frozen=True)
    out = asyncio.run(r.run())
    assert not [e for e in events if e[0] == 'train']
    assert out['barriers'] == 3 and all(e[3] == 0 for e in events if e[0] == 'start')
    assert all(u['frozen'] and u['update'] == 0 for u in out['updates']['gemma']) and len(out['updates']['gemma']) == 2
    assert not os.path.exists(tmp_path / 'groups')          # the control keeps no groups
    assert len([e for e in events if e[0] == 'start']) == 12


def test_failed_update_stops_the_run_and_keeps_pending_jobs(sources, tmp_path):
    r, events = make(sources, tmp_path, script=['gemma', 'gemma', 'qwen', 'qwen'] * 3, jobs=12, every=4,
                     fail_train='qwen')
    with pytest.raises(RuntimeError, match='update failed for qwen'):
        asyncio.run(r.run())
    saved = json.load(open(tmp_path / 'ck.json'))
    assert saved['train']['gemma']['update'] == 1 and saved['train']['gemma']['pending'] == []
    assert saved['train']['qwen']['update'] == 0 and len(saved['train']['qwen']['pending']) == 2
    assert saved['train']['qwen']['intent']['jobs'] == saved['train']['qwen']['pending']      # replayed on --resume
    assert saved['train']['qwen']['intent']['expected_update'] == 1 and 'intent' not in saved['train']['gemma']


def test_interrupted_update_is_replayed_with_the_same_jobs_before_any_dispatch(sources, tmp_path):
    # A lost /train reply (or a kill inside train()): --resume finishes the SAME update before dispatching, so no
    # job samples the old adapter after the trainer moved on; the new incarnation's job ids never repeat old ones.
    r, events = make(sources, tmp_path, script=['qwen'] * 4 + ['gemma'] * 20, jobs=12, every=4, fail_train='qwen')
    with pytest.raises(RuntimeError, match='update failed for qwen'):
        asyncio.run(r.run())
    first = [e for e in events if e[0] == 'train']
    assert len(first) == 1 and len(first[0][2]) == 4

    r2, events2 = make(sources, tmp_path, script=['gemma'] * 20, jobs=12, every=4)
    r2 = MomoRunner.resume(str(tmp_path / 'ck.json'), r2.sel, r2.exp, r2.slots, r2.cfg)
    r2.exp['gemma'].runner_ref[0] = r2
    assert r2.incarnation == 2 and json.load(open(tmp_path / 'ck.json'))['incarnation'] == 1
    out = asyncio.run(r2.run())
    assert events2[0][:3] == ('train', 'qwen', first[0][2])           # replayed first, same job ids
    assert r2.train['qwen']['update'] == 1 and 'intent' not in r2.train['qwen']
    starts = [e[2] for e in events2 if e[0] == 'start']
    assert starts and all(s.startswith('b1:2:') for s in starts)      # incarnation 2: ids unique across restarts
    assert out['jobs_done'] == 12 and out['incarnation'] == 2


def test_incarnation_is_persisted_at_start(sources, tmp_path):
    r, _ = make(sources, tmp_path, script=['gemma'] * 20, jobs=8, every=4)

    async def kill_early():
        task = asyncio.create_task(r.run())
        while not os.path.exists(tmp_path / 'ck.json'):
            await asyncio.sleep(0.001)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    asyncio.run(kill_early())
    r2, _ = make(sources, tmp_path, script=['gemma'] * 20, jobs=8, every=4)
    r2 = MomoRunner.resume(str(tmp_path / 'ck.json'), r2.sel, r2.exp, r2.slots, r2.cfg)
    asyncio.run(r2.run())
    r3, _ = make(sources, tmp_path, script=['gemma'] * 20, jobs=8, every=4)
    r3 = MomoRunner.resume(str(tmp_path / 'ck.json'), r3.sel, r3.exp, r3.slots, r3.cfg)
    assert r3.incarnation == 3


def test_each_model_update_is_checkpointed_as_it_finishes(sources, tmp_path):
    r, events = make(sources, tmp_path, script=['gemma', 'gemma', 'qwen', 'qwen'] * 3, jobs=12, every=4)
    seen = []

    async def slow_qwen(exp):
        if exp.model == 'qwen':
            await asyncio.sleep(0.05)          # gemma's update finishes meanwhile
            seen.append(json.load(open(tmp_path / 'ck.json'))['train']['gemma']['update'])
    r.exp['qwen'].on_train = slow_qwen
    asyncio.run(r.run())
    assert seen and seen[0] == 1


def test_skipped_update_drops_its_jobs_and_keeps_the_adapter(sources, tmp_path):
    r, events = make(sources, tmp_path, script=['gemma'] * 12, jobs=12, every=4)
    r.exp['gemma'].skip = True
    out = asyncio.run(r.run())
    assert r.train['gemma']['update'] == 0 and r.exp['gemma'].version == 0
    assert [len(u['jobs']) for u in out['updates']['gemma']] == [4, 4] and all(u['skipped'] for u in out['updates']['gemma'])
    assert sorted(r.train['gemma']['pending']) == [f'b1:1:j{i:05d}' for i in range(9, 13)]   # only the last window


def test_resume_restores_versions_and_pending_jobs(sources, tmp_path):
    script = ['gemma', 'gemma', 'gemma', 'qwen'] * 3
    r, events = make(sources, tmp_path, script=script, jobs=12, every=4)

    async def stop_after_first_window():
        task = asyncio.create_task(r.run())
        while r.barriers < 1 or r.jobs_done < 5:
            await asyncio.sleep(0.002)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    asyncio.run(stop_after_first_window())
    saved = json.load(open(tmp_path / 'ck.json'))
    assert saved['train']['gemma']['update'] == 1 and saved['train']['gemma']['state']['version'] == 1
    assert saved['train']['qwen']['pending'][0] == 'b1:1:j00004' and saved['barriers'] == 1

    r2, events2 = make(sources, tmp_path, script=['qwen'] * 20, jobs=12, every=4)
    r2 = MomoRunner.resume(str(tmp_path / 'ck.json'), r2.sel, r2.exp, r2.slots, r2.cfg)
    r2.exp['gemma'].runner_ref[0] = r2
    assert r2.exp['gemma'].restored == {'version': 1, 'state_path': 'state-gemma-1'}
    assert r2.train['qwen']['pending'] == saved['train']['qwen']['pending']
    asyncio.run(r2.run())
    qtrain = [e for e in events2 if e[0] == 'train' and e[1] == 'qwen']
    assert qtrain and qtrain[0][2][:1] == ('b1:1:j00004',)    # the carried job trains after the restart

    # a spec that flips the control flag refuses to resume
    r3, _ = make(sources, tmp_path, jobs=12, every=4, frozen=True)
    with pytest.raises(ValueError, match='train_frozen'):
        MomoRunner.resume(str(tmp_path / 'ck.json'), r3.sel, r3.exp, r3.slots, r3.cfg)


def test_no_train_block_is_v1(sources, tmp_path):
    r, events = make(sources, tmp_path, script=['gemma'] * 8, jobs=8, every=0)
    out = asyncio.run(r.run())
    assert 'updates' not in out and not os.path.exists(tmp_path / 'groups')
    assert 'train' not in json.load(open(tmp_path / 'ck.json'))
    assert 'update' not in json.loads(open(tmp_path / 'jobs.jsonl').readline())


def test_rollout_parent_keeps_the_trajectory_group(monkeypatch):
    """backends._rollout_parent returns the TrajectoryGroup + builder (fake ttt_discover modules)."""
    seen = {}

    class Builder:
        def logging_tags(self):
            return ['circuit']

    class DS:
        def __init__(self, config, renderer, sampler):
            self.sampler = sampler

        def _make_env_group_builder(self, state, n):
            return Builder()

    async def rollout(client, builder, temperature, remove, **kw):
        seen['builder'] = builder
        return 'TRAJECTORY-GROUP'

    mods = {
        'ttt_discover': types.ModuleType('ttt_discover'),
        'ttt_discover.tinker_utils': types.ModuleType('ttt_discover.tinker_utils'),
        'ttt_discover.tinker_utils.dataset_builder': types.SimpleNamespace(DatasetConfig=lambda **kw: kw,
                                                                         SingleProblemDataset=DS),
        'ttt_discover.tinker_utils.renderers': types.SimpleNamespace(get_renderer=lambda *a, **k: None),
        'ttt_discover.tinker_utils.misc_utils': types.SimpleNamespace(get_tokenizer=lambda m: None),
        'ttt_discover.tinker_utils.state': types.SimpleNamespace(state_from_dict=lambda d, state_type=None: d),
        'ttt_discover.rl': types.ModuleType('ttt_discover.rl'),
        'ttt_discover.rl.train': types.SimpleNamespace(do_group_rollout_and_filter_constant_reward=rollout),
    }
    mods['ttt_discover.tinker_utils'].renderers = mods['ttt_discover.tinker_utils.renderers']
    for k, v in mods.items():
        monkeypatch.setitem(sys.modules, k, v)
    spec = backends.ModelSpec(model_name='m', renderer_name='r', env_module='x', env_class='E')
    env_type = types.SimpleNamespace(state_type=None)
    pr = asyncio.run(backends._rollout_parent(spec, env_type, None, {'id': 'p1'}, 4, 12))
    assert pr.trajectory.group == 'TRAJECTORY-GROUP' and pr.trajectory.builder is seen['builder']
    assert pr.trajectory.tags == ['circuit'] and pr.trajectory.parent_id == 'p1'
    back = pickle.loads(pickle.dumps(pr.trajectory))
    assert back.builder is None and back.env_group_builder().logging_tags() == ['circuit']
