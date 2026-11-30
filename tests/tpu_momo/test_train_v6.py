"""MOMO-train v6 on CPU (fakes only): v2 dispatch (shares follow the selector, never model speed), per-model async
updates (no pause, no hold, no refund at a publish), the TPU expander's priority queue + feeder (exactly G trained
groups per update, best improvement first, stale groups never trained), kill + restart of generating parents at a
publish (grading parents untouched and stale), external cancellation, resume (persisted groups re-stream and count
toward G), and Inkling READY by >= G groups with reward spread without cancelling its in-flight jobs."""
import asyncio
import json
import os
import random

import pytest

from tpu.momo import backends
from tpu.momo.backends import ModelSpec, TrainableFarmExpander, TrainGroup, TrainSettings
from tpu.momo.pool import ChildResult, ParentResult, Pool
from tpu.momo.runner import JOB_ID, Expander, MomoRunner, RunConfig
from tpu.momo.select import Adapter, TableSelector

from test_momo import make_tree   # noqa: E402  (same directory)
from test_train import TrainFake  # noqa: E402


@pytest.fixture
def sources(tmp_path):
    return [make_tree(tmp_path / f't{i}.json', f'{o}{i}', o, base=b, seed=i)
            for i, (o, b) in enumerate([('gemma', 0.6), ('gemma', 0.58), ('qwen', 0.55), ('qwen', 0.5)])]


# ---------------------------------------------------------------- fakes: rollouts with generation vs grading, trainer

class RewardGroup:
    """Stands in for a TrajectoryGroup (picklable): its rewards and the step_idx that sampled it."""
    def __init__(self, rewards, step):
        self.rewards, self.step = list(rewards), step

    def get_total_rewards(self):
        return self.rewards


class World:
    """Fake rollouts and trainers for TrainableFarmExpanders. A rollout GENERATES (client.sample_async: gen seconds,
    or gen_hook) and then GRADES (grade seconds, or grade_hook); children values = parent value + noise (spread)
    unless `constant` names the parent. Every step is logged."""
    def __init__(self, *, gen=0.005, grade=0.005, fb=0.002, optim=0.0, seed=0):
        self.gen, self.grade, self.fb, self.optim = gen, grade, fb, optim
        self.rng = random.Random(seed)
        self.log = []
        self.gen_hook = None          # async (sampler, parent) during sample_async
        self.grade_hook = None        # async (model, parent, step) during grading
        self.optim_hook = None        # async (model) during optim
        self.constant = set()         # parent ids whose children all get the same value
        self.cancelled = []           # (model, parent id, phase) of cancelled rollouts

    async def rollout(self, spec, env_type, client, parent, n, step_idx):
        m, pid = spec.model_name, parent['id']
        self.log.append(('gen', m, pid, step_idx))
        try:
            await client.sample_async(parent=parent, n=n)
        except asyncio.CancelledError:
            self.cancelled.append((m, pid, 'gen'))
            raise
        self.log.append(('grade', m, pid, step_idx))
        try:
            if self.grade_hook:
                await self.grade_hook(m, parent, step_idx)
            else:
                await asyncio.sleep(self.grade)
        except asyncio.CancelledError:
            self.cancelled.append((m, pid, 'grade'))
            raise
        pv = float(parent.get('value') or 0.0)
        vals = [pv] * n if pid in self.constant else [pv + 0.001 * self.rng.random() for _ in range(n)]
        kids = [ChildResult(code=f"{m}:{pid}:{step_idx}:{i}:{v!r}", value=v) for i, v in enumerate(vals)]
        r = ParentResult(pid, kids)
        r.trajectory = TrainGroup(RewardGroup(vals, step_idx), builder=object(), tags=['env'], parent_id=pid)
        return r


class Sampler:
    def __init__(self, world, model, version):
        self.world, self.model, self.version = world, model, version

    async def sample_async(self, **kw):
        self.world.log.append(('sample', self.model, kw['parent']['id'], self.version))
        if self.world.gen_hook:
            await self.world.gen_hook(self, kw['parent'])
        else:
            await asyncio.sleep(self.world.gen)


class Session:
    def __init__(self):
        self.rechecks = 0

    def job(self):
        class Ctx:
            async def __aenter__(self):
                return None

            async def __aexit__(self, *a):
                return False
        return Ctx()

    def recheck(self):
        self.rechecks += 1

    async def aclose(self):
        pass


def tpu(world, model, tmp_path):
    """A real TrainableFarmExpander with the trainer calls and the ingress session faked."""
    spec = ModelSpec(model_name=model, renderer_name='r', env_module='x', env_class='y')
    exp = TrainableFarmExpander(spec, TrainSettings(trainer_url='http://trainer', state_path=f'gs://{model}/000012',
                                                    learning_rate=1e-5, log_path=str(tmp_path / 'train' / model)),
                                f'{model}-a', phase_namespace='/out/b1')
    exp._env_type = object()
    sess = Session()
    exp.session = lambda adapter, children: sess
    exp.sessions[f'{model}-a'] = exp.fake_session = sess
    w = world

    async def open_client(state_path):
        w.log.append(('open', model, state_path))
        return 'service', ('training', state_path)

    async def sampler():
        return Sampler(w, model, exp.version)

    async def prepare(tg):
        return [('datum', tg.group.step)] * 2, {}

    async def enqueue(data):
        w.log.append(('fb', model, data[0][1], exp.version))
        return data[0][1]

    async def consume(fut):
        await asyncio.sleep(w.fb)
        w.log.append(('fb_done', model, fut))

    async def optim(futs):
        assert futs == []
        w.log.append(('optim', model, exp.version))
        if w.optim_hook:
            await w.optim_hook(model)
        await asyncio.sleep(w.optim)

    async def save(step):
        w.log.append(('save', model, step))
        return Sampler(w, model, exp.version + 1), {'state_path': f'gs://{model}/{step:06d}',
                                                    'sampler_path': f'tinker://{model}/{step:06d}'}
    exp._open_training_client, exp._sampler_for_current_weights = open_client, sampler
    exp._prepare, exp._enqueue_fb, exp._consume_fb, exp._optim, exp._save = prepare, enqueue, consume, optim, save
    return exp


class Hooks:
    def __init__(self, log):
        self.log = log

    async def before_publish(self):
        self.log.append(('before_publish',))
        return 0

    async def after_publish(self):
        self.log.append(('after_publish',))


def start(exp, ext, parents, n=2):
    token = JOB_ID.set(ext)
    try:
        return asyncio.ensure_future(exp.expand(Adapter(exp.adapter_name, exp.spec.model_name, ''), parents, n))
    finally:
        JOB_ID.reset(token)


async def until(pred, timeout=5.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while not pred():
        assert asyncio.get_running_loop().time() < deadline, 'condition not reached'
        await asyncio.sleep(0.002)


def scripted(sel, script, seen=None):
    seq = list(script)

    def choose_model(writers, allowed_models=None):
        if seen is not None:
            seen.append(set(allowed_models))
        return seq.pop(0) if seq else 'gemma'
    sel.choose_model = choose_model


def make(sources, tmp_path, exps, *, jobs=12, ppj=2, children=4, G=3, inflight=2, slots=1, waiting=1, script=None,
         seen=None, ckpt='ck.json'):
    pool = Pool.from_trees(sources, pending_cap=2)
    ads = [Adapter('gemma-a', 'gemma', 'g12'), Adapter('qwen-a', 'qwen', 'q12')]
    sel = TableSelector(ads, {'gemma': 0.3, 'qwen': 0.3}, seed=0)
    if script is not None:
        scripted(sel, script, seen)
    cfg = RunConfig(budget_programs=jobs * ppj * children, parents_per_job=ppj, children=children,
                    max_outstanding=4 * slots, checkpoint_path=str(tmp_path / ckpt), checkpoint_every=1,
                    backoff_base=0.0, log_path=str(tmp_path / 'jobs.jsonl'), job_prefix='b1',
                    updates_path=str(tmp_path / 'updates.jsonl'), max_waiting_per_model=waiting,
                    train_mode='v6', groups_per_update=G, inflight_fb=inflight)
    return MomoRunner(pool, sel, exps, {'gemma': slots, 'qwen': slots}, cfg)


# ---------------------------------------------------------------- dispatch

class Plain(Expander):
    def __init__(self, delay):
        self.delay = delay
        self.starts = 0

    async def expand(self, adapter, parents, children):
        self.starts += 1
        await asyncio.sleep(self.delay)
        return [ParentResult(p['id'], [ChildResult(code=f'{adapter.name}:{p["id"]}:{c}:{random.random()}',
                                                   value=float(p['value'] or 0) + 1e-4 * c) for c in range(children)])
                for p in parents]


def test_v6_dispatch_follows_the_selector_not_model_speed(sources, tmp_path):
    """v2 rule: the selector always sees every healthy model (busy or not), the job queues on its pick, and nothing
    is dispatched while any queue is full. A 50x faster model gets no extra jobs."""
    seen = []
    script = ['qwen', 'qwen', 'qwen', 'gemma'] * 4
    r = make(sources, tmp_path, {'gemma': Plain(0.001), 'qwen': Plain(0.05)}, jobs=16, script=script, seen=seen)
    depth = []
    orig = r._dispatch_one

    def wrapped():
        if r.cfg.max_waiting_per_model:
            depth.append(max(q.qsize() for q in r.queues.values()))
        return orig()
    r._dispatch_one = wrapped
    out = asyncio.run(asyncio.wait_for(r.run(), 30))
    assert out['model_jobs'] == {'gemma': 4, 'qwen': 12} and out['jobs_done'] == 16
    assert all(s == {'gemma', 'qwen'} for s in seen) and len(seen) == 16     # never slot-aware, no blocked pick
    assert all(d < 1 for d in depth)                  # no dispatch while a queue holds max_waiting_per_model jobs
    assert r.blocked is None and r.block_lapses == 0 and out['pauses'] == 0 and out['train_mode'] == 'v6'


# ---------------------------------------------------------------- TPU expander in the runner

def _fbs(world, model):
    return [e for e in world.log if e[0] == 'fb' and e[1] == model]


def test_v6_tpu_updates_after_exactly_g_trained_groups_of_the_current_version(sources, tmp_path, monkeypatch):
    world = World()
    monkeypatch.setattr(backends, '_rollout_parent', world.rollout)
    exps = {m: tpu(world, m, tmp_path) for m in ('gemma', 'qwen')}
    r = make(sources, tmp_path, exps, jobs=16, G=3, slots=2, script=['gemma', 'qwen'] * 8)
    out = asyncio.run(asyncio.wait_for(r.run(), 30))
    assert out['completed_programs'] == 16 * 2 * 4 and out['failed_jobs'] == 0 and out['superseded_jobs'] == 0
    for m in ('gemma', 'qwen'):
        ups = out['updates'][m]
        assert ups and all(u['n_groups'] == 3 == len(u['groups']) for u in ups), ups
        assert [u['update'] for u in ups] == list(range(1, len(ups) + 1))
        trained = [g for u in ups for g in u['groups']]
        assert len(trained) == len(set(trained))
        # every fb trained a group sampled by the version it trained (stale groups never reach the trainer)
        assert all(step == 12 + version for _, _, step, version in _fbs(world, m))
        st = out['train_stats'][m]
        assert st['trained_groups'] == 3 * len(ups) and st['graded_groups'] == out['model_jobs'][m] * 2
        assert 0 < st['trained_fraction'] <= 1 and len(st['update_intervals']) == len(ups) - 1
        assert exps[m].version == len(ups) and r.train[m]['state']['version'] == len(ups)
        assert not r.train[m].get('intent')                       # v6 TPU: no train intent
    rows = [json.loads(x) for x in open(tmp_path / 'updates.jsonl')]
    assert len(rows) == sum(len(v) for v in out['updates'].values())
    assert {'killed_generations', 'killed_generation_seconds', 'stale_dropped', 'optim_seconds', 'save_seconds',
            'publish_seconds', 'n_datums', 'groups'} <= set(rows[0])


def test_v6_two_models_update_concurrently_and_dispatch_never_pauses(sources, tmp_path, monkeypatch):
    world = World()
    monkeypatch.setattr(backends, '_rollout_parent', world.rollout)
    exps = {m: tpu(world, m, tmp_path) for m in ('gemma', 'qwen')}
    r = make(sources, tmp_path, exps, jobs=20, G=2, slots=2, script=['gemma', 'qwen'] * 10)
    overlap, dispatched_while_updating = [], []

    async def optim_hook(model):
        if model == 'gemma' and not overlap:
            try:      # gemma's optimizer waits (bounded) until qwen trains too
                await until(lambda: 'qwen' in r.updating, timeout=3.0)
            except AssertionError:
                pass
        overlap.append(set(r.updating))
        await asyncio.sleep(0.05)
    world.optim_hook = optim_hook
    orig = r._dispatch_one

    def wrapped():
        ok = orig()
        if ok and r.updating:
            dispatched_while_updating.append(set(r.updating))
        return ok
    r._dispatch_one = wrapped
    out = asyncio.run(asyncio.wait_for(r.run(), 30))
    assert any(s == {'gemma', 'qwen'} for s in overlap), overlap
    assert dispatched_while_updating and out['pauses'] == 0 and out['superseded_jobs'] == 0
    assert out['updates']['gemma'] and out['updates']['qwen'] and out['jobs_done'] == 20


# ---------------------------------------------------------------- priority queue

def _graded(pid, pv, values, rewards=None):
    res = ParentResult(pid, [ChildResult(code=f'{pid}{i}', value=v) for i, v in enumerate(values)])
    rewards = rewards or [v if v is not None else -1.0 for v in values]
    res.trajectory = TrainGroup(RewardGroup(rewards, 12), builder=object(), tags=[], parent_id=pid)
    return {'id': pid, 'value': pv}, res


def test_v6_feeds_the_best_improvement_first(tmp_path):
    world = World()
    exp = tpu(world, 'gemma', tmp_path)
    gate = asyncio.Event()
    order = []

    async def enqueue(data):
        order.append(data[0][1])
        return data[0][1]

    async def consume(fut):
        await gate.wait()
    exp._enqueue_fb, exp._consume_fb = enqueue, consume

    async def prepare(tg):
        return [('datum', tg.parent_id)], {}
    exp._prepare = prepare

    async def main():
        exp.setup_v6(10, 1, lambda: None)
        exp.training = 'training'
        exp._offer(0, 'first', *_graded('first', 0.5, [0.4, 0.6]))        # fed at once (blocks the only slot)
        await until(lambda: order == ['first'])
        for pid, pv, vals in [('g+0.1', 0.5, [0.6, 0.55]), ('g+0.5', 0.5, [1.0, 0.2]), ('g-0.2', 0.5, [0.3, 0.29]),
                              ('g+0.3small', 0.5, [0.8, 0.79]), ('g+0.3big', 0.5, [0.8, 0.1]),
                              ('invalid', 0.5, [None, None]), ('const', 0.5, [0.7, 0.7])]:
            exp._offer(0, pid, *_graded(pid, pv, vals, [0.0, -1.0] if pid == 'invalid' else None))
        exp._offer(-1, 'old', *_graded('old', 0.5, [0.9, 0.1]))          # an older version's group: stale
        gate.set()
        await until(lambda: len(order) == 7)
        await asyncio.sleep(0.01)
        await exp.aclose()
    asyncio.run(main())
    assert order == ['first', 'g+0.5', 'g+0.3big', 'g+0.3small', 'g+0.1', 'g-0.2', 'invalid']
    st = exp.stream_stats
    assert st['constant'] == 1 and st['stale'] == 1 and st['queue_max'] == 6 and st['graded'] == 9
    assert sorted(os.listdir(tmp_path / 'train' / 'gemma' / 'stream' / 'v0000')) == sorted(f'{x}.pkl' for x in order)


def test_v6_feeder_stops_at_g_and_keeps_inflight_bounded(tmp_path):
    world = World()
    exp = tpu(world, 'gemma', tmp_path)
    live, peak = [0], [0]

    async def consume(fut):
        live[0] += 1
        peak[0] = max(peak[0], live[0])
        await asyncio.sleep(0.01)
        live[0] -= 1
    exp._consume_fb = consume
    ready = []

    async def main():
        exp.setup_v6(4, 2, lambda: ready.append(exp.ready()))
        for i in range(9):                     # a backlog (client not open yet: nothing fed)
            exp._offer(0, f'g{i}', *_graded(f'g{i}', 0.5, [0.5 + 0.01 * i, 0.1]))
        exp.training = 'training'
        exp._pump()
        await until(lambda: exp.ready())
        await asyncio.sleep(0.05)
        await exp.aclose()
    asyncio.run(main())
    assert peak[0] == 2 and len(exp._trained) == 4 and len(exp._heap) == 5       # exactly G fed, the rest queued
    assert exp._trained == ['g8', 'g7', 'g6', 'g5'] and ready == [True]


# ---------------------------------------------------------------- kill + restart at a publish

def test_v6_publish_kills_generating_parents_and_restarts_them_on_the_new_version(tmp_path, monkeypatch):
    world = World()
    monkeypatch.setattr(backends, '_rollout_parent', world.rollout)
    exp = tpu(world, 'gemma', tmp_path)
    graded_b2 = asyncio.Event()
    release_b2 = asyncio.Event()
    ready = []

    async def gen_hook(sampler, parent):
        if parent['id'] == 'b1' and sampler.version == 0:
            await asyncio.Event().wait()          # still generating at the publish
        await asyncio.sleep(0.001)
    world.gen_hook = gen_hook

    async def grade_hook(model, parent, step):
        if parent['id'] == 'b2':
            graded_b2.set()
            await release_b2.wait()               # grading during the publish
        await asyncio.sleep(0.001)
    world.grade_hook = grade_hook
    hooks_log = []

    async def main():
        exp.setup_v6(2, 2, lambda: ready.append(1))
        a = await start(exp, 'b1:1:j1', [{'id': 'a1', 'value': 0.5}, {'id': 'a2', 'value': 0.5}])
        await until(lambda: exp.ready())
        b = start(exp, 'b1:1:j2', [{'id': 'b1', 'value': 0.5}, {'id': 'b2', 'value': 0.5}])
        await graded_b2.wait()
        await until(lambda: any(lv.active for lv in exp._live))
        info = await exp.train([], Hooks(hooks_log))
        release_b2.set()
        res = await b
        await until(lambda: len(exp._trained) == 1)
        await exp.aclose()
        return a, res, info
    a, res, info = asyncio.run(main())
    b1, b2 = res
    assert {c.code.split(':')[2] for c in b1.children} == {'13'}       # restarted on version 1
    assert {c.code.split(':')[2] for c in b2.children} == {'12'}       # grading parent untouched (old version)
    assert info['n_groups'] == 2 and info['killed_generations'] == 1 and info['killed_generation_seconds'] >= 0
    assert info['version'] == 1 and exp.version == 1 and sorted(info['groups']) == ['b1_1_j1_00', 'b1_1_j1_01']
    assert world.cancelled == [('gemma', 'b1', 'gen')]                 # only the generating parent was killed
    gens = [e for e in world.log if e[0] == 'gen' and e[2] == 'b1']
    assert [e[3] for e in gens] == [12, 13]
    i_save = world.log.index(('save', 'gemma', 13))
    assert world.log.index(('sample', 'gemma', 'b1', 1)) > i_save      # the restart samples the new weights
    # b2's group (old version, graded after the publish) is stale; b1's new group trains version 1
    assert exp.stream_stats['stale'] == 1 and exp._trained == ['b1_1_j2_00']
    assert ('fb', 'gemma', 13, 1) in world.log and ('fb', 'gemma', 12, 1) not in world.log
    assert exp.job_version('b1:1:j2') == 1 and exp.fake_session.rechecks == 1
    assert hooks_log == [('after_publish',)]                            # nothing cancelled by the runner


def test_v6_a_late_sample_call_on_the_old_version_restarts_the_parent(tmp_path, monkeypatch):
    """A parent between two sample_async calls at the kill (phase 1 done, phase 2 not started) is killed at its next
    call: no generation ever runs on replaced weights."""
    world = World()
    exp = tpu(world, 'gemma', tmp_path)
    between = asyncio.Event()
    go_on = asyncio.Event()
    calls = []

    async def rollout(spec, env_type, client, parent, n, step_idx):
        calls.append(step_idx)
        await client.sample_async(parent=parent, n=n)                 # phase 1
        if parent['id'] == 'p' and step_idx == 12:
            between.set()
            await go_on.wait()
        await client.sample_async(parent=parent, n=n)                 # phase 2
        return await world.rollout(spec, env_type, client, parent, n, step_idx)
    monkeypatch.setattr(backends, '_rollout_parent', rollout)

    async def main():
        exp.setup_v6(1, 1, lambda: None)
        await start(exp, 'b1:1:j1', [{'id': 'a1', 'value': 0.5}])
        job = start(exp, 'b1:1:j2', [{'id': 'p', 'value': 0.5}])
        await between.wait()
        info = await exp.train([], Hooks([]))
        go_on.set()
        res = await job
        await exp.aclose()
        return info, res
    info, res = asyncio.run(main())
    assert calls == [12, 12, 13] and {c.code.split(':')[2] for c in res[0].children} == {'13'}
    assert info['killed_generations'] == 0 and exp.kills['n'] == 1     # killed after the row: next row / totals


def test_v6_external_cancellation_still_propagates(tmp_path, monkeypatch):
    world = World()
    monkeypatch.setattr(backends, '_rollout_parent', world.rollout)
    exp = tpu(world, 'gemma', tmp_path)

    async def gen_hook(sampler, parent):
        if parent['id'] == 'hang':
            await asyncio.Event().wait()
        if parent['id'] == 'boom':
            raise RuntimeError('farm lost')
    world.gen_hook = gen_hook

    async def main():
        exp.setup_v6(4, 2, lambda: None)
        job = start(exp, 'b1:1:j1', [{'id': 'hang', 'value': 0.5}])          # job timeout / SIGTERM
        await until(lambda: any(lv.active for lv in exp._live))
        job.cancel()
        with pytest.raises(asyncio.CancelledError):
            await job
        job = start(exp, 'b1:1:j2', [{'id': 'hang', 'value': 0.5}, {'id': 'boom', 'value': 0.5}])   # sibling fails
        with pytest.raises(RuntimeError, match='farm lost'):
            await job
        exp._gate.clear()                                                     # cancelled while waiting for a publish
        job = start(exp, 'b1:1:j3', [{'id': 'x', 'value': 0.5}])
        await asyncio.sleep(0.02)
        job.cancel()
        with pytest.raises(asyncio.CancelledError):
            await job
        exp._gate.set()
        await exp.aclose()
    asyncio.run(main())
    assert [e[2] for e in world.log if e[0] == 'gen'] == ['hang', 'hang', 'boom']   # never restarted
    assert not exp._live and exp.kills['n'] == 0


# ---------------------------------------------------------------- resume

def test_v6_resume_restreams_the_versions_persisted_groups_toward_g(tmp_path, monkeypatch):
    world = World()
    monkeypatch.setattr(backends, '_rollout_parent', world.rollout)
    exp = tpu(world, 'gemma', tmp_path)

    async def first():
        exp.setup_v6(3, 2, lambda: None)
        await start(exp, 'b1:1:j1', [{'id': 'a1', 'value': 0.5}, {'id': 'a2', 'value': 0.5}])
        await until(lambda: len(exp._trained) == 2)
        await exp.aclose()                       # crash mid-version: 2 of G = 3 trained
    asyncio.run(first())
    state = exp.train_state()
    exp2 = tpu(world, 'gemma', tmp_path)
    exp2.restore_train_state(state)

    async def again():
        exp2.setup_v6(3, 2, lambda: None)
        await start(exp2, 'b1:2:j1', [{'id': 'c1', 'value': 0.5}])
        await until(lambda: exp2.ready())
        info = await exp2.train([], Hooks([]))
        await exp2.aclose()
        return info
    info = asyncio.run(again())
    assert info['n_groups'] == 3 and sorted(info['groups']) == ['b1_1_j1_00', 'b1_1_j1_01', 'b1_2_j1_00']
    assert [e for e in world.log if e[0] == 'open'] == [('open', 'gemma', 'gs://gemma/000012')] * 2
    assert exp2.version == 1


def test_v6_runner_resume_after_a_crash_mid_version(sources, tmp_path, monkeypatch):
    world = World()
    monkeypatch.setattr(backends, '_rollout_parent', world.rollout)
    r = make(sources, tmp_path, {m: tpu(world, m, tmp_path) for m in ('gemma', 'qwen')}, jobs=4, G=100,
             script=['gemma'] * 4)
    asyncio.run(asyncio.wait_for(r.run(), 30))              # 8 gemma groups trained, never READY (G = 100)
    ck = json.load(open(tmp_path / 'ck.json'))
    assert ck['train_mode'] == 'v6' and ck['train']['gemma']['update'] == 0 and not ck['train']['gemma'].get('intent')
    persisted = len(os.listdir(tmp_path / 'train' / 'gemma' / 'stream' / 'v0000'))
    assert 2 <= persisted <= 8                    # (a feed in flight at the end may be lost: fine)
    exps = {m: tpu(world, m, tmp_path) for m in ('gemma', 'qwen')}
    r2 = make(sources, tmp_path, exps, jobs=12, G=10, script=['gemma'] * 8)
    with pytest.raises(ValueError, match='train mode'):
        cfg3 = RunConfig(**{**r2.cfg.__dict__, 'train_mode': 'v3', 'train_every_jobs': 2})
        MomoRunner.resume(str(tmp_path / 'ck.json'), r2.sel, exps, r2.slots, cfg3)
    r2 = MomoRunner.resume(str(tmp_path / 'ck.json'), r2.sel, exps, r2.slots, r2.cfg)
    out = asyncio.run(asyncio.wait_for(r2.run(), 30))
    up = out['updates']['gemma'][0]
    assert up['n_groups'] == 10 and sum(g.startswith('b1_1_') for g in up['groups']) == persisted   # re-streamed
    assert all(g.startswith('b1_2_') for g in up['groups'] if not g.startswith('b1_1_'))            # + new ones
    assert r2.incarnation == 2 and out['train_stats']['gemma']['graded_groups'] == 24


# ---------------------------------------------------------------- Inkling (runner-collected groups)

class InklingFake(TrainFake):
    """Shim-trained (not streams_groups): children of every other parent are constant (no reward spread)."""
    async def expand(self, adapter, parents, children):
        res = await super().expand(adapter, parents, children)
        for i, pr in enumerate(res):
            if i % 2:
                for c in pr.children:
                    c.value = 0.5
        return res


def test_v6_inkling_ready_by_spread_groups_and_its_in_flight_jobs_are_not_cancelled(sources, tmp_path):
    events, ref = [], [None]
    exps = {m: InklingFake(m, events, ref, seed=k) for k, m in enumerate(('gemma', 'qwen'))}
    r = make(sources, tmp_path, exps, jobs=24, ppj=8, children=4, G=12, slots=2, script=['gemma', 'qwen'] * 12)
    ref[0] = r
    for e in exps.values():
        e.train_delay = 0.05
        e.slow = {4: 0.3, 5: 0.3}                # in flight while the first update trains + publishes
    out = asyncio.run(asyncio.wait_for(r.run(), 30))
    assert out['superseded_jobs'] == 0 and out['failed_jobs'] == 0 and out['completed_programs'] == 24 * 8 * 4
    for m in ('gemma', 'qwen'):
        assert not exps[m].cancelled
        ups = out['updates'][m]
        assert ups and all(len(u['jobs']) == 3 and u['spread_groups'] == 12 and u['cancelled'] == 0 for u in ups)
        assert out['train_stats'][m]['stale_jobs'] == out['stale_jobs'][m]
    assert sum(out['stale_jobs'].values()) >= 1             # jobs in flight at a publish finished: search-only
    assert all(len(u['jobs']) * 4 >= 12 for v in out['updates'].values() for u in v)


# ---------------------------------------------------------------- runner: kills, failures, SIGTERM

def test_v6_runner_kills_generations_at_publishes_without_refunds(sources, tmp_path, monkeypatch):
    """Long generation, short grading: publishes find parents generating; they restart inside their jobs, every job
    commits (no refund, no supersede, no failure) and the budget is spent exactly."""
    world = World(gen=0.03, grade=0.002)
    monkeypatch.setattr(backends, '_rollout_parent', world.rollout)
    exps = {m: tpu(world, m, tmp_path) for m in ('gemma', 'qwen')}
    r = make(sources, tmp_path, exps, jobs=16, G=2, slots=2, script=['gemma', 'qwen'] * 8)
    out = asyncio.run(asyncio.wait_for(r.run(), 30))
    killed = sum(s['killed_generations'] for s in out['train_stats'].values())
    assert killed >= 1 and world.cancelled
    assert out['failed_jobs'] == 0 and out['superseded_jobs'] == 0 and out['jobs_done'] == 16
    assert out['completed_programs'] == 16 * 2 * 4 and not r.pool.pending
    rows = [json.loads(x) for x in open(tmp_path / 'jobs.jsonl')]
    assert len(rows) == 16 and all(row['children'] == 2 * 4 for row in rows)      # every child reached the pool


@pytest.mark.parametrize('where', ['fb', 'save'])
def test_v6_a_failed_stream_or_update_stops_the_run(sources, tmp_path, monkeypatch, where):
    world = World()
    monkeypatch.setattr(backends, '_rollout_parent', world.rollout)
    exps = {m: tpu(world, m, tmp_path) for m in ('gemma', 'qwen')}
    if where == 'fb':
        async def broken(fut):
            raise RuntimeError('trainer lost')
        exps['gemma']._consume_fb = broken
    else:
        async def broken(step):
            raise RuntimeError('save timed out')
        exps['gemma']._save = broken
    r = make(sources, tmp_path, exps, jobs=40, G=2, slots=2, script=['gemma', 'qwen'] * 20)
    with pytest.raises(RuntimeError, match='update failed for gemma'):
        asyncio.run(asyncio.wait_for(r.run(), 30))
    ck = json.load(open(tmp_path / 'ck.json'))
    assert ck['train']['gemma']['update'] == 0 and r.jobs_done < 40
    assert exps['gemma']._gate.is_set()                     # a failed publish never leaves parents waiting


def test_v6_sigterm_during_an_update_writes_a_checkpoint_and_spawns_no_update(sources, tmp_path, monkeypatch):
    world = World()
    monkeypatch.setattr(backends, '_rollout_parent', world.rollout)
    exps = {m: tpu(world, m, tmp_path) for m in ('gemma', 'qwen')}

    async def hang(model):
        await asyncio.Event().wait()
    world.optim_hook = hang
    r = make(sources, tmp_path, exps, jobs=40, G=2, slots=2, script=['gemma', 'qwen'] * 20)

    async def main():
        task = asyncio.create_task(r.run())
        await until(lambda: r.updating)
        await asyncio.sleep(0.02)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not r.updating and r.stopping and not r.inflight
    asyncio.run(asyncio.wait_for(main(), 30))
    ck = json.load(open(tmp_path / 'ck.json'))
    assert ck['jobs_done'] == r.jobs_done and ck['train_mode'] == 'v6'
    assert all(not e._feeds for e in exps.values())


@pytest.mark.parametrize('fallback', [0.0, 0.05])
def test_v6_dispatch_fallback_lets_free_slot_models_work_while_one_model_is_stuck(sources, tmp_path, fallback):
    """The selector always wants qwen, whose jobs are slow (an external sampler queue). Strict v2: nothing else is
    dispatched while qwen's queue is full. With dispatch_fallback_seconds, after that long gemma (free slots) gets jobs;
    the strict rule is back once no queue is full."""
    r = make(sources, tmp_path, {'gemma': Plain(0.001), 'qwen': Plain(0.4)}, jobs=6, waiting=1)
    r.cfg.dispatch_fallback_seconds = fallback

    def choose_model(writers, allowed_models=None):
        return 'qwen' if 'qwen' in allowed_models else sorted(allowed_models)[0]
    r.sel.choose_model = choose_model
    out = asyncio.run(asyncio.wait_for(r.run(), 30))
    assert out['jobs_done'] == 6
    if fallback:
        assert out['model_jobs'].get('gemma', 0) >= 1 and out['fallback_dispatches'].get('gemma', 0) >= 1
        assert 'qwen' not in out['fallback_dispatches']
    else:
        assert out['model_jobs'] == {'qwen': 6} and out['fallback_dispatches'] == {}



def test_v6_drain_lets_in_flight_generations_finish_before_the_publish(tmp_path, monkeypatch):
    """drain_timeout > 0: a parent still generating at the update is NOT killed; the publish waits for it, its group
    is search-only (old version), and a job started during the drain waits and samples the new weights."""
    world = World()
    monkeypatch.setattr(backends, '_rollout_parent', world.rollout)
    exp = tpu(world, 'gemma', tmp_path)
    finish_b1 = asyncio.Event()

    async def gen_hook(sampler, parent):
        if parent['id'] == 'b1' and sampler.version == 0:
            await finish_b1.wait()                # still generating when the update starts
        await asyncio.sleep(0.001)
    world.gen_hook = gen_hook

    async def main():
        exp.setup_v6(2, 2, lambda: None, drain_timeout=30.0)
        await start(exp, 'b1:1:j1', [{'id': 'a1', 'value': 0.5}, {'id': 'a2', 'value': 0.5}])
        await until(lambda: exp.ready())
        b = start(exp, 'b1:1:j2', [{'id': 'b1', 'value': 0.5}])
        await until(lambda: any(lv.active for lv in exp._live))
        tr = asyncio.ensure_future(exp.train([], Hooks([])))
        await asyncio.sleep(0.3)
        c = start(exp, 'b1:1:j3', [{'id': 'c1', 'value': 0.5}])     # dispatched during the drain
        await asyncio.sleep(0.3)
        assert not tr.done() and exp.version == 0                   # the publish waits for b1's generation
        finish_b1.set()
        info = await tr
        res_b, res_c = await b, await c
        await exp.aclose()
        return info, res_b, res_c
    info, res_b, res_c = asyncio.run(main())
    assert world.cancelled == [] and info['killed_generations'] == 0 and info['drained_generations'] == 1
    assert {ch.code.split(':')[2] for ch in res_b[0].children} == {'12'}   # finished on the old weights
    assert {ch.code.split(':')[2] for ch in res_c[0].children} == {'13'}   # waited, then sampled the new ones
    assert exp.stream_stats['stale'] + info['stale_groups'] >= 1 and info['version'] == 1   # b1: search-only


def test_v6_drain_timeout_falls_back_to_the_kill(tmp_path, monkeypatch):
    world = World()
    monkeypatch.setattr(backends, '_rollout_parent', world.rollout)
    exp = tpu(world, 'gemma', tmp_path)

    async def gen_hook(sampler, parent):
        if parent['id'] == 'b1' and sampler.version == 0:
            await asyncio.Event().wait()          # never finishes on v0
        await asyncio.sleep(0.001)
    world.gen_hook = gen_hook

    async def main():
        exp.setup_v6(2, 2, lambda: None, drain_timeout=0.6)
        await start(exp, 'b1:1:j1', [{'id': 'a1', 'value': 0.5}, {'id': 'a2', 'value': 0.5}])
        await until(lambda: exp.ready())
        b = start(exp, 'b1:1:j2', [{'id': 'b1', 'value': 0.5}])
        await until(lambda: any(lv.active for lv in exp._live))
        info = await exp.train([], Hooks([]))
        res = await b
        await exp.aclose()
        return info, res
    info, res = asyncio.run(main())
    assert info['killed_generations'] == 1 and info['drain_seconds'] >= 0.5
    assert {ch.code.split(':')[2] for ch in res[0].children} == {'13'}     # killed after the timeout, restarted



def test_v6_resume_unloads_the_previous_incarnations_trainer_model(tmp_path, monkeypatch):
    """A restart leaves the old training model loaded on the trainer; the next open frees it before creating the new
    one (two 27B LoRA models do not fit), and records the new model id for the next restart."""
    world = World()
    monkeypatch.setattr(backends, '_rollout_parent', world.rollout)
    exp = tpu(world, 'gemma', tmp_path)
    unloaded = []

    class Training:
        def __init__(self, mid):
            self.model_id = mid
    ids = iter(['m-old', 'm-new'])

    async def open_client(state_path):
        return 'service', Training(next(ids))

    async def unload(mid):
        unloaded.append(mid)
    exp._open_training_client, exp._unload_model = open_client, unload

    async def main():
        exp.setup_v6(2, 2, lambda: None)
        await exp._ensure_open()                       # first incarnation: nothing to unload
        assert unloaded == [] and open(exp._model_id_file()).read() == 'm-old'
        exp.restore_train_state(exp.train_state())     # a resume
        await exp._ensure_open()
        assert unloaded == ['m-old'] and open(exp._model_id_file()).read() == 'm-new'
        await exp.aclose()
    asyncio.run(main())
