"""MOMO-train, TPU side, against the fake ingress of test_ingress: no-upload phases on a trainer's ingress, the
streaming trainable expander (load state once, save for sampler before the first phase, fb per graded group,
optim -> cancel hook -> save/commit -> swap, stale groups after the cut, skips, resume re-streams persisted groups)."""
import asyncio
import os

import pytest

from tpu.momo import backends
from tpu.momo.backends import ModelSpec, TrainableFarmExpander, TrainGroup, TrainSettings
from tpu.momo.pool import ChildResult, ParentResult
from tpu.momo.select import Adapter

from test_ingress import URL, ingress, session  # noqa: F401  (pytest fixture)


def test_no_upload_session_waits_for_the_trainer_commit_and_retries_a_refused_begin(ingress):
    fake = ingress(committed=())
    fake.refuse_begins = 2                     # the trainer is still updating: begin refused
    s = session(None, upload_deadline=5.0)

    async def main():
        async def commit_later():
            await asyncio.sleep(0.05)
            fake.committed = {'trainer-v1'}
        asyncio.create_task(commit_later())
        async with s.job() as lora:
            assert lora is None and fake.phase == s.phase_id
        await s.aclose()
    asyncio.run(main())
    assert fake.calls('upload') == [], 'never upload to a trainer ingress (it would retire the trained adapter)'
    assert len(fake.calls('begin')) == 3


def test_no_upload_session_gives_up_after_the_deadline(ingress):
    ingress(committed=())
    s = session(None, upload_deadline=0.1)

    async def main():
        with pytest.raises(RuntimeError, match='no committed adapter'):
            async with s.job():
                pass
    asyncio.run(main())


def trainable(monkeypatch, fake, rollout, tmp_path, **settings):
    spec = ModelSpec(model_name='google/gemma-4-31B-it', renderer_name='gemma4', env_module='x', env_class='y')
    exp = TrainableFarmExpander(spec, TrainSettings(trainer_url=URL, state_path='gs://b/000012', learning_rate=4e-5,
                                                    log_path=str(tmp_path / 'train'), **settings),
                                'gemma-s1', phase_namespace='/out/b1', linger=30.0)
    exp._env_type = object()
    log = []

    async def open_client(state_path):
        log.append(('open', state_path))
        return 'service', ('training', state_path)

    async def sampler():
        log.append(('save_for_sampler', exp.version, fake.phase))
        fake.committed = {f'v{exp.version}'}
        return ('sampler', exp.version)

    async def prepare(tg):
        if getattr(tg.group, 'bad', False):
            raise ValueError('estimator: NaN beta')
        return [('datum', r) for r in tg.group.get_total_rewards()], {'train/dropped_too_long': 1}

    async def enqueue(data):
        log.append(('fb', len(data)))
        return ('fut', len(data))

    async def optim(futs):
        log.append(('optim', len(futs)))

    async def save(step):
        log.append(('save', step, fake.phase))
        fake.committed = {f'v{exp.version + 1}'}
        return ('sampler', exp.version + 1), {'state_path': f'gs://b/{step:06d}', 'sampler_path': f'tinker://s/{step:06d}'}
    monkeypatch.setattr(exp, '_open_training_client', open_client)
    monkeypatch.setattr(exp, '_sampler_for_current_weights', sampler)
    monkeypatch.setattr(exp, '_prepare', prepare)
    monkeypatch.setattr(exp, '_enqueue_fb', enqueue)
    monkeypatch.setattr(exp, '_optim', optim)
    monkeypatch.setattr(exp, '_save', save)
    monkeypatch.setattr(backends, '_rollout_parent', rollout)
    return exp, Adapter('gemma-s1', 'gemma', 'gs://b/000012'), log


class RewardGroup:
    def __init__(self, rewards, bad=False):
        self.trajectories_G = list(rewards)
        self.rewards = rewards
        self.bad = bad

    def get_total_rewards(self):
        return self.rewards


class Hooks:
    def __init__(self, log):
        self.log = log

    async def before_publish(self):
        self.log.append(('before_publish',))
        return 0

    async def after_publish(self):
        self.log.append(('after_publish',))


def rollout_with(rewards_by_parent, clients):
    async def rollout(spec, env_type, client, parent, n, step_idx):
        clients.append((client, step_idx))
        r = ParentResult(parent['id'], [ChildResult(code='x', value=1.0)] * n)
        rw = rewards_by_parent.get(parent['id'])
        if rw is not None:
            r.trajectory = TrainGroup(RewardGroup(rw), builder=object(), tags=['env'], parent_id=parent['id'])
        return r
    return rollout


def run_job(exp, adapter, ext, parents, n=2):
    from tpu.momo.runner import JOB_ID
    token = JOB_ID.set(ext)
    try:
        return asyncio.ensure_future(exp.expand(adapter, parents, n))
    finally:
        JOB_ID.reset(token)


def test_groups_stream_as_graded_and_the_update_publishes_after_the_cancel_hook(ingress, monkeypatch, tmp_path):
    fake = ingress(committed=())
    clients = []
    rewards = {'p1': [0.0, 1.0], 'p2': [1.0, 1.0], 'p3': [0.2, 0.9]}      # p2 is constant: no fb
    exp, adapter, log = trainable(monkeypatch, fake, rollout_with(rewards, clients), tmp_path)

    async def main():
        await run_job(exp, adapter, 'b:1:j1', [{'id': 'p1'}, {'id': 'p2'}])
        await run_job(exp, adapter, 'b:1:j2', [{'id': 'p3'}])
        assert exp.job_version('b:1:j1') == 0 and exp.job_version('b:1:j1') is None   # read once
        info = await exp.train(['b:1:j1', 'b:1:j2'], Hooks(log))
        await run_job(exp, adapter, 'b:1:j3', [{'id': 'p4'}])
        await exp.aclose()
        return info
    info = asyncio.run(main())
    assert log[0] == ('open', 'gs://b/000012') and log[1][0] == 'save_for_sampler'
    assert [x for x in log if x[0] == 'fb'] == [('fb', 2), ('fb', 2)]             # p1 and p3 streamed, p2 skipped
    seq = [x[0] for x in log[log.index(('optim', 2)):]]
    assert seq == ['optim', 'before_publish', 'save', 'after_publish']           # cancel BEFORE the commit
    assert ('save', 13, None) in log or any(x[0] == 'save' and x[1] == 13 for x in log)
    assert info['n_groups'] == 2 and info['n_datums'] == 4 and info['stream_constant'] == 1
    assert info['stream_too_long'] == 2 and info['version'] == 1 and info['step'] == 13
    assert exp.version == 1 and exp.train_state() == {'version': 1, 'state_path': 'gs://b/000013',
                                                       'sampler_path': 'tinker://s/000013'}
    assert [c for c, _ in clients] == [('sampler', 0)] * 3 + [('sampler', 1)]
    assert [s for _, s in clients] == [12, 12, 12, 13]
    assert len(os.listdir(tmp_path / 'train' / 'stream' / 'v0000')) == 2          # persisted for resume
    assert fake.calls('upload') == []


def test_a_group_graded_after_the_cut_is_not_streamed(ingress, monkeypatch, tmp_path):
    fake = ingress(committed=())
    gate = asyncio.Event()
    clients = []
    base = rollout_with({'p1': [0.0, 1.0], 'late': [0.0, 1.0]}, clients)

    async def rollout(spec, env_type, client, parent, n, step_idx):
        if parent['id'] == 'late':
            await gate.wait()
        return await base(spec, env_type, client, parent, n, step_idx)
    exp, adapter, log = trainable(monkeypatch, fake, rollout, tmp_path)

    class GateHooks(Hooks):
        async def before_publish(self):
            gate.set()                    # the late group gets graded during the update
            await asyncio.sleep(0.01)
            return await super().before_publish()

    async def main():
        await run_job(exp, adapter, 'b:1:j1', [{'id': 'p1'}])
        late = run_job(exp, adapter, 'b:1:j2', [{'id': 'late'}])
        await asyncio.sleep(0.01)
        info = await exp.train(['b:1:j1'], GateHooks(log))
        await late
        await exp.aclose()
        return info
    info = asyncio.run(main())
    assert info['n_groups'] == 1 and [x for x in log if x[0] == 'fb'] == [('fb', 2)]
    assert info['stream_stale'] == 1 and exp.version == 1


def test_no_streamed_datum_is_a_skipped_update_without_publish(ingress, monkeypatch, tmp_path):
    fake = ingress(committed=())
    clients = []
    exp, adapter, log = trainable(monkeypatch, fake, rollout_with({'p1': [1.0, 1.0], 'p2': [0.0, 1.0]}, clients),
                                  tmp_path)
    exp_bad = {'p2'}
    real = exp._prepare

    async def prepare(tg):
        if tg.parent_id in exp_bad:
            raise ValueError('estimator: NaN beta')
        return await real(tg)
    exp._prepare = prepare

    async def main():
        await run_job(exp, adapter, 'b:1:j1', [{'id': 'p1'}, {'id': 'p2'}])
        info = await exp.train(['b:1:j1'], Hooks(log))
        await exp.aclose()
        return info
    info = asyncio.run(main())
    assert info['skipped'] and exp.version == 0 and exp.state_path == 'gs://b/000012'
    assert not [x for x in log if x[0] in ('optim', 'save', 'before_publish')]
    assert info['stream_constant'] == 1 and info['stream_errors'] == 1


def test_resume_restreams_the_persisted_groups_of_the_version(ingress, monkeypatch, tmp_path):
    fake = ingress(committed=())
    clients = []
    rewards = {'p1': [0.0, 1.0], 'p2': [0.0, 0.5]}
    exp, adapter, log = trainable(monkeypatch, fake, rollout_with(rewards, clients), tmp_path)

    async def first():
        await run_job(exp, adapter, 'b:1:j1', [{'id': 'p1'}, {'id': 'p2'}])
        await exp.aclose()
    asyncio.run(first())
    state = exp.train_state()
    exp2, _, log2 = trainable(monkeypatch, fake, rollout_with(rewards, clients), tmp_path)
    exp2.restore_train_state(state)

    async def again():
        info = await exp2.train(['b:1:j1'], Hooks(log2))
        await exp2.aclose()
        return info
    info = asyncio.run(again())
    assert log2[0] == ('open', 'gs://b/000012') and log2[1][0] == 'save_for_sampler'
    assert [x for x in log2 if x[0] == 'fb'] == [('fb', 2), ('fb', 2)]           # the accumulator rebuilt
    assert info['n_groups'] == 2 and exp2.version == 1


def test_streaming_needs_kl_zero(tmp_path):
    spec = ModelSpec(model_name='m', renderer_name='r', env_module='x', env_class='y')
    with pytest.raises(ValueError, match='kl_penalty_coef 0'):
        TrainableFarmExpander(spec, TrainSettings(trainer_url=URL, state_path='s', learning_rate=1.0,
                                                  kl_penalty_coef=0.1), 'g')


def test_failed_first_sampler_save_reuses_the_training_client(ingress, monkeypatch, tmp_path):
    fake = ingress(committed=())
    clients = []
    exp, adapter, log = trainable(monkeypatch, fake, rollout_with({}, clients), tmp_path)
    real = exp._sampler_for_current_weights
    tries = []

    async def flaky():
        tries.append(1)
        if len(tries) == 1:
            raise RuntimeError('save_weights_for_sampler timed out')
        return await real()
    monkeypatch.setattr(exp, '_sampler_for_current_weights', flaky)

    async def main():
        with pytest.raises(RuntimeError, match='timed out'):
            await exp.expand(adapter, [{'id': 'p1'}], 2)
        await exp.expand(adapter, [{'id': 'p1'}], 2)
        await exp.aclose()
    asyncio.run(main())
    assert [x for x in log if x[0] == 'open'] == [('open', 'gs://b/000012')] and len(tries) == 2


def test_writeback_wait_needs_two_uploads_after_the_save():
    """The first new generation may be an upload of a DB copied before the save; the second cannot be."""
    spec = ModelSpec(model_name='google/gemma-4-31B-it', renderer_name='gemma4', env_module='x', env_class='y')

    def make(gens, timeout):
        exp = TrainableFarmExpander(spec, TrainSettings(trainer_url=URL, state_path='gs://b/000012', learning_rate=4e-5,
                                                        backup_db='gs://b/r/tinker-backup.db', writeback_timeout=timeout,
                                                        writeback_poll=0.0), 'gemma-s1')
        it = iter(gens)

        async def gen():
            return next(it, gens[-1])
        exp._backup_generation = gen
        return exp
    # baseline g1, a failed read, g1 again, g2 (may predate the save), g2, g3 -> done after the second change
    assert 'writeback_timeout' not in asyncio.run(make(['g1', None, 'g1', 'g2', 'g2', 'g3'], 60)._wait_for_writeback())
    out = asyncio.run(make(['g1', 'g2'], 0.05)._wait_for_writeback())        # stuck after one upload
    assert out['writeback_timeout'] is True
    assert asyncio.run(TrainableFarmExpander(spec, TrainSettings(trainer_url=URL, state_path='s', learning_rate=1.0),
                                             'g')._wait_for_writeback()) == {}   # no backup_db -> no wait


def test_writeback_wait_survives_a_missing_gcloud(monkeypatch):
    spec = ModelSpec(model_name='google/gemma-4-31B-it', renderer_name='gemma4', env_module='x', env_class='y')
    exp = TrainableFarmExpander(spec, TrainSettings(trainer_url=URL, state_path='s', learning_rate=1.0,
                                                    backup_db='gs://b/r/tinker-backup.db', writeback_timeout=0.05,
                                                    writeback_poll=0.0), 'g')

    async def no_exec(*a, **k):
        raise PermissionError(13, 'Permission denied', 'gcloud')
    monkeypatch.setattr(backends.asyncio, 'create_subprocess_exec', no_exec)
    assert asyncio.run(exp._backup_generation()) is None
    assert asyncio.run(exp._wait_for_writeback())['writeback_timeout'] is True     # warns, never raises


def test_restream_skips_partial_pickles(ingress, monkeypatch, tmp_path):
    fake = ingress(committed=())
    clients = []
    rewards = {'p1': [0.0, 1.0]}
    exp, adapter, log = trainable(monkeypatch, fake, rollout_with(rewards, clients), tmp_path)

    async def first():
        await run_job(exp, adapter, 'b:1:j1', [{'id': 'p1'}])
        await exp.aclose()
    asyncio.run(first())
    d = tmp_path / 'train' / 'stream' / 'v0000'
    (d / 'b_1_j9_00.pkl.tmp').write_bytes(b'trunc')                 # a kill mid-write
    exp2, _, log2 = trainable(monkeypatch, fake, rollout_with(rewards, clients), tmp_path)
    exp2.restore_train_state(exp.train_state())
    info = asyncio.run(exp2.train(['b:1:j1'], Hooks(log2)))
    assert info['n_groups'] == 1 and [x for x in log2 if x[0] == 'fb'] == [('fb', 2)]
