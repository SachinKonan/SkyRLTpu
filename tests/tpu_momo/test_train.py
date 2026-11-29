"""MOMO-train runner on CPU (fakes only), per-model schedule: a model updates after K of its own jobs sampled by its
current version while the other models keep running; at the publish its in-flight jobs are cancelled (refunded, parent
locks released, not failures) and its queued jobs are held until the new version is live; jobs sampled by an old
version are search-only (stale); frozen control; failed / skipped / replayed updates; checkpoint / resume."""
import asyncio
import json
import os
import pickle
import random
import sys
import types

import pytest

from tpu.momo import backends
from tpu.momo.pool import ChildResult, ParentResult, Pool
from tpu.momo.runner import JOB_ID, Expander, MomoRunner, RunConfig
from tpu.momo.select import Adapter, TableSelector

from test_momo import make_tree   # noqa: E402  (same directory)


@pytest.fixture
def sources(tmp_path):
    return [make_tree(tmp_path / f't{i}.json', f'{o}{i}', o, base=b, seed=i)
            for i, (o, b) in enumerate([('gemma', 0.6), ('gemma', 0.58), ('qwen', 0.55), ('qwen', 0.5)])]


class TrainFake(Expander):
    """Trainable fake: expand() records the version that sampled the job; train() calls the hooks like a real
    expander (before_publish after the 'optimizer', then the swap, then after_publish)."""
    trainable = True

    def __init__(self, model, events, runner_ref, *, sleep=0.01, seed=0):
        self.model, self.events, self.runner_ref = model, events, runner_ref
        self.version, self.sleep = 0, sleep
        self.rng = random.Random(seed)
        self.calls = 0
        self.versions = {}
        self.restored = None
        self.hang = set()            # call numbers that block until cancelled
        self.slow = {}               # call number -> seconds
        self.fail_train = False
        self.skip = False
        self.train_delay = 0.0
        self.on_train = None         # async hook(self) at the start of train()
        self.cancelled = []

    def job_version(self, ext):
        return self.versions.pop(ext, None)

    async def expand(self, adapter, parents, children):
        self.calls += 1
        call = self.calls
        jid = JOB_ID.get()
        self.versions[jid] = self.version
        self.events.append(('start', self.model, jid, self.version))
        try:
            if call in self.hang:
                await asyncio.Event().wait()
            await asyncio.sleep(self.slow.get(call, self.sleep * self.rng.random()))
        except asyncio.CancelledError:
            self.cancelled.append(jid)
            raise
        self.events.append(('end', self.model, jid, self.version))
        return [ParentResult(p['id'], [ChildResult(code=f'{jid}:{p["id"]}:{c}',
                                                   value=float(p['value'] or 0.0) + 0.001 * self.rng.random())
                                       for c in range(children)]) for p in parents]

    async def train(self, job_ids, hooks):
        self.events.append(('train', self.model, tuple(job_ids), self.version))
        if self.on_train:
            await self.on_train(self)
        if self.fail_train:
            raise RuntimeError('trainer down')
        if self.skip:
            return dict(skipped='no datum left', n_groups=0)
        await asyncio.sleep(self.train_delay)
        n = await hooks.before_publish()
        self.version += 1
        self.events.append(('publish', self.model, self.version, n))
        await hooks.after_publish()
        return dict(n_groups=8 * len(job_ids), cancelled=n, state_path=f'state-{self.model}-{self.version}')

    def train_state(self):
        return dict(version=self.version, state_path=f'state-{self.model}-{self.version}')

    def restore_train_state(self, state):
        self.restored = dict(state)
        self.version = state['version']


def make(sources, tmp_path, *, script=None, jobs=12, every=2, frozen=False, ckpt=True, slots=2, waiting=0):
    pool = Pool.from_trees(sources, pending_cap=2)
    ads = [Adapter('gemma-a', 'gemma', 'state-g12'), Adapter('qwen-a', 'qwen', 'state-q12')]
    sel = TableSelector(ads, {'gemma': 0.3, 'qwen': 0.3}, seed=0)
    if script is not None:                      # deterministic model per dispatch (then cycle)
        seq = list(script)
        sel.choose_model = lambda writers, allowed_models=None: seq.pop(0) if seq else 'gemma'
    events, ref = [], [None]
    exps = {m: TrainFake(m, events, ref, seed=k) for k, m in enumerate(('gemma', 'qwen'))}
    cfg = RunConfig(budget_programs=jobs * 8 * 4, parents_per_job=8, children=4, max_outstanding=2 * slots,
                    checkpoint_path=str(tmp_path / 'ck.json') if ckpt else None, checkpoint_every=1, backoff_base=0.0,
                    log_path=str(tmp_path / 'jobs.jsonl'), train_every_jobs=every, train_frozen=frozen,
                    job_prefix='b1', updates_path=str(tmp_path / 'updates.jsonl'), max_waiting_per_model=waiting)
    r = MomoRunner(pool, sel, exps, {'gemma': slots, 'qwen': slots}, cfg)
    ref[0] = r
    return r, events


def rows(tmp_path, name='jobs.jsonl'):
    p = tmp_path / name
    return [json.loads(x) for x in open(p)] if p.exists() else []


def test_each_model_updates_after_k_of_its_own_jobs(sources, tmp_path):
    r, events = make(sources, tmp_path, script=['gemma', 'qwen'] * 6, jobs=12, every=2, slots=1)
    out = asyncio.run(r.run())
    assert out['completed_programs'] == 12 * 8 * 4 and out['failed_jobs'] == 0
    for m in ('gemma', 'qwen'):
        ups = out['updates'][m]
        assert ups and all(len(u['jobs']) == 2 for u in ups), ups
        assert [u['update'] for u in ups] == list(range(1, len(ups) + 1))
    # every trained job was sampled by the version it trained (on-policy)
    jobs = {row['job_ext']: row for row in rows(tmp_path)}
    for m in ('gemma', 'qwen'):
        for u in out['updates'][m]:
            assert {jobs[j]['update'] for j in u['jobs']} == {u['update'] - 1}
    assert sum(1 for x in rows(tmp_path, 'updates.jsonl')) == sum(len(v) for v in out['updates'].values())


def test_other_models_keep_running_while_one_updates(sources, tmp_path):
    r, events = make(sources, tmp_path, script=['gemma', 'gemma'] + ['qwen'] * 6 + ['gemma'] * 4, jobs=12, every=2,
                     slots=2)
    gate = asyncio.Event()
    seen = {}

    async def slow_train(exp):
        seen['qwen_starts_before'] = sum(1 for e in events if e[0] == 'start' and e[1] == 'qwen')
        await asyncio.sleep(0.3)
        seen['qwen_starts_after'] = sum(1 for e in events if e[0] == 'start' and e[1] == 'qwen')
        exp.on_train = None
    r.exp['gemma'].on_train = slow_train
    asyncio.run(r.run())
    assert seen['qwen_starts_after'] > seen['qwen_starts_before'], 'qwen must not wait for gemma\'s update'


def test_publish_cancels_in_flight_jobs_refunds_them_and_holds_queued_starts(sources, tmp_path):
    # gemma jobs 1, 2 finish fast; job 3 (call 3) hangs: at gemma's publish it is cancelled + refunded, not a failure
    r, events = make(sources, tmp_path, script=['gemma', 'gemma', 'gemma'] + ['qwen'] * 3 + ['gemma'] * 6, jobs=12,
                     every=2, slots=3)
    g = r.exp['gemma']
    g.hang = {3}
    g.slow = {1: 0.01, 2: 0.02}
    g.train_delay = 0.2
    out = asyncio.run(r.run())
    assert out['failed_jobs'] == 0 and r.failures == 0
    assert out['superseded_jobs'] >= 1 and g.cancelled
    first = out['updates']['gemma'][0]
    assert first['cancelled'] >= 1
    assert out['completed_programs'] == 12 * 8 * 4             # refunded budget was re-dispatched
    assert not r.pool.pending                                    # every parent lock released
    pub = next(i for i, e in enumerate(events) if e[0] == 'publish' and e[1] == 'gemma')
    tr = next(i for i, e in enumerate(events) if e[0] == 'train' and e[1] == 'gemma')
    # a gemma job seen starting between the update's start and its publish had already left the hold (its task
    # existed): it is cancelled at the publish, never committed; starts after the publish sample version 1
    during = [e[2] for e in events[tr:pub] if e[0] == 'start' and e[1] == 'gemma']
    stale = {row['job_ext'] for row in rows(tmp_path) if row['model'] == 'gemma' and not row['trained']}
    assert set(during) <= set(g.cancelled) | stale
    assert all(e[3] >= 1 for e in events[pub:] if e[0] == 'start' and e[1] == 'gemma')
    # the selector never recorded the cancelled job
    assert sum(n for _, n in r.sel.rec.values()) == 8 * out['jobs_done']        # one trial per committed parent


def test_job_finishing_during_the_update_is_search_only(sources, tmp_path):
    r, events = make(sources, tmp_path, script=['gemma'] * 3 + ['qwen'] * 2 + ['gemma'] * 7, jobs=12, every=2, slots=3)
    g = r.exp['gemma']
    g.slow = {1: 0.01, 2: 0.02, 3: 0.1}        # job 3 commits while gemma's first update runs
    g.train_delay = 0.3
    out = asyncio.run(r.run())
    first = out['updates']['gemma'][0]
    trained = {j for u in out['updates']['gemma'] for j in u['jobs']}
    stale = [row for row in rows(tmp_path) if row['model'] == 'gemma' and not row['trained']]
    assert out['stale_jobs']['gemma'] == len(stale) >= 1
    assert not trained & {row['job_ext'] for row in stale}
    assert len(first['jobs']) == 2


def test_frozen_control_runs_the_schedule_without_training(sources, tmp_path):
    r, events = make(sources, tmp_path, script=['gemma', 'qwen'] * 6, jobs=12, every=2, frozen=True, slots=1)
    out = asyncio.run(r.run())
    assert not [e for e in events if e[0] == 'train']
    assert all(u.get('frozen') for v in out['updates'].values() for u in v) and out['updates']['gemma']
    assert all(e[3] == 0 for e in events if e[0] == 'start')


def test_failed_update_stops_the_run_and_keeps_its_intent(sources, tmp_path):
    r, events = make(sources, tmp_path, script=['gemma'] * 12, jobs=12, every=2, slots=1)
    r.exp['gemma'].fail_train = True
    with pytest.raises(RuntimeError, match='update failed for gemma'):
        asyncio.run(r.run())
    saved = json.load(open(tmp_path / 'ck.json'))['train']['gemma']
    assert saved['intent']['jobs'] and saved['update'] == 0 and len(saved['pending']) >= 2


def test_interrupted_update_is_replayed_with_the_same_jobs_while_other_models_run(sources, tmp_path):
    r, events = make(sources, tmp_path, script=['gemma'] * 12, jobs=12, every=2, slots=1)
    r.exp['gemma'].fail_train = True
    with pytest.raises(RuntimeError):
        asyncio.run(r.run())
    intent = json.load(open(tmp_path / 'ck.json'))['train']['gemma']['intent']['jobs']
    r2, events2 = make(sources, tmp_path, script=['qwen', 'gemma'] * 6, jobs=12, every=2, slots=1, waiting=1)
    r2 = MomoRunner.resume(str(tmp_path / 'ck.json'), r2.sel, r2.exp, r2.slots, r2.cfg)
    for e in r2.exp.values():
        e.runner_ref[0] = r2
    r2.exp['gemma'].train_delay = 0.2                     # a slow replay (Gemma's real one re-streams ~1k datums)
    out = asyncio.run(r2.run())
    replay = next(e for e in events2 if e[0] == 'train' and e[1] == 'gemma')
    assert list(replay[2]) == intent                       # same job ids
    pub = next(i for i, e in enumerate(events2) if e[0] == 'publish' and e[1] == 'gemma')
    assert [e for e in events2[:pub] if e[0] == 'start' and e[1] == 'qwen']        # qwen did not wait for it
    # a replaying model is held and not offered to the selector (its jobs would only wait in the trainer's
    # re-stream); with fair dispatch (waiting=1) its picks must not stall qwen either
    assert not [e for e in events2[:pub] if e[0] == 'start' and e[1] == 'gemma']
    assert r2.incarnation == 2 and out['updates']['gemma'][0]['jobs'] == intent


def test_skipped_update_drops_its_jobs_and_keeps_the_adapter(sources, tmp_path):
    r, events = make(sources, tmp_path, script=['gemma'] * 12, jobs=12, every=2, slots=1)
    r.exp['gemma'].skip = True
    out = asyncio.run(r.run())
    assert r.exp['gemma'].version == 0 and all(u['skipped'] for u in out['updates']['gemma'])
    assert r.train['gemma']['update'] == 0 and len(out['updates']['gemma']) >= 2
    skipped = {j for u in out['updates']['gemma'] for j in u['jobs']}
    assert not skipped & set(r.train['gemma']['pending'])          # a skipped update's jobs are dropped


def test_resume_restores_versions_and_pending_jobs(sources, tmp_path):
    r, events = make(sources, tmp_path, script=['gemma'] * 5, jobs=5, every=2, slots=1)
    asyncio.run(r.run())
    saved = json.load(open(tmp_path / 'ck.json'))
    # no update once the whole budget is dispatched (nothing would sample it): the last jobs stay pending
    assert saved['train']['gemma']['update'] == 1 and saved['train']['gemma']['pending']
    assert 'barriers' not in saved and saved['train_every_jobs'] == 2
    r2, _ = make(sources, tmp_path, script=['gemma'] * 4, jobs=9, every=2, slots=1)
    r2 = MomoRunner.resume(str(tmp_path / 'ck.json'), r2.sel, r2.exp, r2.slots, r2.cfg)
    assert r2.exp['gemma'].restored['version'] == 1 and r2.train['gemma']['pending'] == saved['train']['gemma']['pending']
    assert r2.incarnation == saved['incarnation'] + 1


def test_barrier_checkpoints_are_refused(sources, tmp_path):
    r, _ = make(sources, tmp_path, script=['gemma'] * 2, jobs=2, every=2, slots=1)
    asyncio.run(r.run())
    d = json.load(open(tmp_path / 'ck.json'))
    d['barriers'] = 3
    json.dump(d, open(tmp_path / 'ck.json', 'w'))
    with pytest.raises(ValueError, match='barrier'):
        MomoRunner.resume(str(tmp_path / 'ck.json'), r.sel, r.exp, r.slots, r.cfg)


def test_incarnation_is_persisted_at_start(sources, tmp_path):
    r, _ = make(sources, tmp_path, script=['gemma'] * 2, jobs=2, every=2, slots=1)
    asyncio.run(r.run())
    assert json.load(open(tmp_path / 'ck.json'))['incarnation'] == 1


def test_no_train_block_is_v1(sources, tmp_path):
    r, events = make(sources, tmp_path, script=['gemma'] * 8, jobs=8, every=0)
    out = asyncio.run(r.run())
    assert 'updates' not in out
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


def test_a_training_model_keeps_sampling_its_old_weights_for_the_search_only(sources, tmp_path):
    """No hold while a model trains: its jobs keep running on the old version; jobs that commit before the publish
    are search-only (stale), jobs still running at the publish are cancelled; neither ever trains a version."""
    r, events = make(sources, tmp_path, script=['gemma'] * 40, jobs=16, every=2, slots=2)
    g = r.exp['gemma']
    g.sleep = 0.002
    g.train_delay = 0.2
    out = asyncio.run(r.run())
    tr = [i for i, e in enumerate(events) if e[0] == 'train']
    pub = [i for i, e in enumerate(events) if e[0] == 'publish']
    during = {e[2] for a, b in zip(tr, pub) for e in events[a:b] if e[0] == 'start'}
    assert len(during) > 2                                  # it kept sampling while it trained
    trained = {j for u in out['updates']['gemma'] for j in u['jobs']}
    assert not during & trained
    rows = {row['job_ext']: row for row in map(json.loads, open(tmp_path / 'jobs.jsonl'))}
    for u in out['updates']['gemma']:                       # every trained job was sampled by the version it trains
        assert {rows[j]['update'] for j in u['jobs']} == {u['update'] - 1}
    assert out['stale_jobs']['gemma'] >= 1 and out['completed_programs'] == 16 * 8 * 4


def test_cancelled_error_inside_train_stops_the_run(sources, tmp_path):
    r, events = make(sources, tmp_path, script=['gemma'] * 12, jobs=12, every=2, slots=1)

    async def boom(exp):
        raise asyncio.CancelledError()       # e.g. a dependency's future cancelled under the trainer client
    r.exp['gemma'].on_train = boom
    with pytest.raises(RuntimeError, match='update failed for gemma'):
        asyncio.run(r.run())
    assert json.load(open(tmp_path / 'ck.json'))['train']['gemma']['intent']['jobs']


def test_resume_drops_jobs_sampled_by_the_interrupted_updates_version(sources, tmp_path):
    r, _ = make(sources, tmp_path, script=['gemma'] * 4, jobs=4, every=2, slots=1)
    r.exp['gemma'].fail_train = True
    with pytest.raises(RuntimeError):
        asyncio.run(r.run())
    d = json.load(open(tmp_path / 'ck.json'))
    intent = d['train']['gemma']['intent']['jobs']
    d['train']['gemma']['pending'] = intent + ['b1:1:j00099']      # committed after the lost publish
    json.dump(d, open(tmp_path / 'ck.json', 'w'))
    r2, _ = make(sources, tmp_path, script=['gemma'] * 2, jobs=2, every=2, slots=1)
    r2 = MomoRunner.resume(str(tmp_path / 'ck.json'), r2.sel, r2.exp, r2.slots, r2.cfg)
    assert r2.train['gemma']['pending'] == intent and r2.train['gemma']['stale'] == 1


def test_stopping_during_an_update_does_not_spawn_another(sources, tmp_path):
    """SIGTERM while an update hangs: the cancelled update must not start a new one on its way out."""
    r, events = make(sources, tmp_path, script=['gemma'] * 12, jobs=12, every=2, slots=1)

    async def hang(exp):
        await asyncio.Event().wait()
    r.exp['gemma'].on_train = hang

    async def main():
        task = asyncio.create_task(r.run())
        while not r.updating:
            await asyncio.sleep(0.005)
        await asyncio.sleep(0.02)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not r.updating and r.stopping
    asyncio.run(main())
    assert json.load(open(tmp_path / 'ck.json'))['train']['gemma']['intent']['jobs']


def test_fair_dispatch_with_training_does_not_stall(sources, tmp_path):
    """Fair dispatch (waiting=1) together with updates and the publish hold: every job runs, no stall."""
    r, events = make(sources, tmp_path, script=['gemma', 'qwen'] * 12, jobs=16, every=2, slots=1, waiting=1)
    r.exp['gemma'].train_delay = 0.1
    out = asyncio.run(asyncio.wait_for(r.run(), 30))
    assert out['completed_programs'] == 16 * 8 * 4 and out['updates']['gemma'] and out['updates']['qwen']
    assert r.blocked is None and not r.pool.pending


def _record_dispatch(r, events):
    orig = r._dispatch_one

    def wrapped():
        ok = orig()
        if ok:
            events.append(('dispatch', r._paused()))
        return ok
    r._dispatch_one = wrapped


@pytest.mark.parametrize('waiting', [0, 1])
def test_pause_on_update_dispatches_nothing_while_a_model_trains(sources, tmp_path, waiting):
    """v5: from a model's K-th commit until its publish no job is dispatched for ANY model; the updating model's
    queued jobs wait and start on the new weights; the run completes."""
    r, events = make(sources, tmp_path, script=['gemma', 'qwen'] * 12, jobs=16, every=2, slots=1, waiting=waiting)
    r.cfg.pause_on_update = True
    r.cfg.pause_deadline = 30.0
    for e in r.exp.values():
        e.train_delay = 0.05
    _record_dispatch(r, events)
    out = asyncio.run(asyncio.wait_for(r.run(), 30))
    assert out['completed_programs'] == 16 * 8 * 4 and out['failed_jobs'] == 0
    assert out['updates']['gemma'] and out['updates']['qwen']
    assert out['pauses'] >= 2 and out['pause_seconds'] > 0
    assert not [e for e in events if e[0] == 'dispatch' and e[1]]
    for i, e in enumerate(events):
        if e[0] != 'train':
            continue
        m = e[1]
        j = next(k for k in range(i, len(events)) if events[k][0] == 'publish' and events[k][1] == m)
        between = events[i:j]
        assert not [x for x in between if x[0] == 'dispatch'], (m, between)
        assert not [x for x in between if x[0] == 'start' and x[1] == m], (m, between)   # held: starts on v+1
    assert r.paused_since is None and not r.pool.pending


def test_pause_longer_than_the_deadline_stops_the_run(sources, tmp_path):
    r, events = make(sources, tmp_path, script=['gemma', 'qwen'] * 12, jobs=16, every=2, slots=1)
    r.cfg.pause_on_update = True
    r.cfg.pause_deadline = 0.2
    r.exp['gemma'].train_delay = 5.0
    with pytest.raises(RuntimeError, match='pause_deadline'):
        asyncio.run(asyncio.wait_for(r.run(), 30))
    ck = json.load(open(tmp_path / 'ck.json'))
    assert ck['train']['gemma']['update'] == 0          # the interrupted update is replayable from its intent
    assert ck['train']['gemma'].get('intent')


def test_without_pause_the_v3_behaviour_is_unchanged(sources, tmp_path):
    r, events = make(sources, tmp_path, script=['gemma', 'qwen'] * 12, jobs=16, every=2, slots=1)
    r.exp['gemma'].train_delay = 0.05
    out = asyncio.run(asyncio.wait_for(r.run(), 30))
    assert out['pauses'] == 0 and out['pause_seconds'] == 0


def _invalid(exp):
    orig = exp.expand

    async def expand(adapter, parents, children):
        res = await orig(adapter, parents, children)
        for pr in res:
            for c in pr.children:
                c.value = None
        return res
    exp.expand = expand


@pytest.mark.parametrize('rule', ['zero', 'floor'])
def test_health_check_stops_the_run_when_a_model_produces_no_valid_programs(sources, tmp_path, rule):
    r, events = make(sources, tmp_path, script=['gemma', 'qwen'] * 12, jobs=16, every=4, slots=1)
    if rule == 'zero':
        r.cfg.health_zero_valid_jobs = 2
    else:
        r.cfg.health_min_valid = {'qwen': 0.5}
    _invalid(r.exp['qwen'])
    with pytest.raises(RuntimeError, match='health: qwen'):
        asyncio.run(asyncio.wait_for(r.run(), 30))
    assert r.model_jobs.get('qwen', 0) <= 4 + 2      # stopped soon (a few jobs in flight may still commit)


def test_health_check_passes_healthy_models(sources, tmp_path):
    r, events = make(sources, tmp_path, script=['gemma', 'qwen'] * 12, jobs=16, every=2, slots=1)
    r.cfg.health_zero_valid_jobs = 2
    r.cfg.health_min_valid = {'gemma': 0.5, 'qwen': 0.5}
    out = asyncio.run(asyncio.wait_for(r.run(), 30))
    assert out['jobs_done'] == 16


def test_pause_deadline_is_per_update_not_the_union_of_overlapping_updates(sources, tmp_path):
    """Two models each train 0.3 s, staggered, so the pause lasts longer than one update: a 0.45 s deadline holds."""
    r, events = make(sources, tmp_path, script=['gemma', 'qwen'] * 12, jobs=16, every=2, slots=1)
    r.cfg.pause_on_update = True
    r.cfg.pause_deadline = 0.45
    for e in r.exp.values():
        e.train_delay = 0.3
    out = asyncio.run(asyncio.wait_for(r.run(), 60))
    assert out['jobs_done'] == 16 and out['updates']['gemma'] and out['updates']['qwen']


def test_no_busy_loop_while_paused_with_an_expired_pick(sources, tmp_path):
    r, events = make(sources, tmp_path, script=['gemma', 'qwen'] * 12, jobs=8, every=2, slots=1, waiting=1)
    r.cfg.pause_on_update = True
    r.cfg.max_block_seconds = 0.01
    r.blocked, r.blocked_since, r.paused_since = 'gemma', 0.0, 1.0
    assert r._block_wait() is None
