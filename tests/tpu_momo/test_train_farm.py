"""MOMO-train, TPU side, against the fake ingress of test_ingress: no-upload phases on a trainer's ingress, the
trainable expander (load state once, save for sampler before the first phase, phase ended before an update,
sampler swap, resume of the trained state)."""
import asyncio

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


def trainable(monkeypatch, fake, rollout):
    spec = ModelSpec(model_name='google/gemma-4-31B-it', renderer_name='gemma4', env_module='x', env_class='y')
    exp = TrainableFarmExpander(spec, TrainSettings(trainer_url=URL, state_path='gs://b/000012', learning_rate=4e-5),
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

    async def step(i_batch, groups):
        log.append(('train', i_batch, len(groups), fake.phase))
        return ('sampler', exp.version + 1), {'train/dropped_too_long': 2, 'note': 'x'}, \
            {'state_path': f'gs://b/{i_batch + 1:06d}', 'sampler_path': f'tinker://s/{i_batch + 1:06d}'}
    async def count(groups):
        log.append(('count', len(groups)))
        if exp.count_result == 'raise':
            raise ValueError('estimator: NaN beta')
        return (len(groups) * 2 if exp.count_result is None else exp.count_result), {}
    exp.count_result = None
    monkeypatch.setattr(exp, '_open_training_client', open_client)
    monkeypatch.setattr(exp, '_sampler_for_current_weights', sampler)
    monkeypatch.setattr(exp, '_train_step', step)
    monkeypatch.setattr(exp, '_count_datums', count)
    monkeypatch.setattr(backends, '_rollout_parent', rollout)
    return exp, Adapter('gemma-s1', 'gemma', 'gs://b/000012'), log


class RewardGroup:
    def __init__(self, rewards):
        self.trajectories_G = list(rewards)
        self.rewards = rewards

    def get_total_rewards(self):
        return self.rewards


def test_trainable_expander_samples_the_current_adapter_and_swaps_after_train(ingress, monkeypatch):
    fake = ingress(committed=())
    clients = []

    async def rollout(spec, env_type, client, parent, n, step_idx):
        assert fake.phase is not None, 'sampling only inside a phase'
        clients.append((client, step_idx))
        return ParentResult(parent['id'], [ChildResult(code='x', value=1.0)] * n)
    exp, adapter, log = trainable(monkeypatch, fake, rollout)
    groups = [TrainGroup(RewardGroup([0.0, 1.0])), TrainGroup(RewardGroup([1.0, 1.0]))]

    async def main():
        await exp.expand(adapter, [{'id': 'p1'}, {'id': 'p2'}], 2)
        info = await exp.train(['b1:j00001'], groups)
        await exp.expand(adapter, [{'id': 'p3'}], 2)
        await exp.aclose()
        return info
    info = asyncio.run(main())
    assert log[0] == ('open', 'gs://b/000012')
    assert log[1] == ('save_for_sampler', 0, None)                 # saved once, before the first phase
    assert log[2] == ('count', 1)                                  # only the group with a reward spread
    assert log[3] == ('train', 12, 1, None)                        # phase ended before the update
    assert len(log) == 4                                           # no second load / save_for_sampler
    assert info['n_datums'] == 2
    assert [c for c, _ in clients] == [('sampler', 0)] * 2 + [('sampler', 1)]
    assert [s for _, s in clients] == [12, 12, 13]
    assert len(fake.calls('begin')) == 2 and fake.calls('upload') == []
    assert info['n_groups'] == 2 and info['n_live_groups'] == 1 and info['dropped_too_long'] == 2.0
    assert info['state_path'] == 'gs://b/000013' and info['sampler_path'] == 'tinker://s/000013'
    assert exp.train_state() == {'version': 1, 'state_path': 'gs://b/000013', 'sampler_path': 'tinker://s/000013'}

    # resume: a new expander restores the trained state and reloads it (with optimizer) on first use
    exp2, _, log2 = trainable(monkeypatch, fake, rollout)
    exp2.restore_train_state(exp.train_state())

    async def again():
        await exp2.expand(adapter, [{'id': 'p4'}], 2)
        await exp2.aclose()
    asyncio.run(again())
    assert log2[0] == ('open', 'gs://b/000013') and clients[-1] == (('sampler', 1), 13)


def test_trainable_expander_skips_an_update_without_reward_spread(ingress, monkeypatch):
    fake = ingress(committed=())

    async def rollout(*a):
        raise AssertionError('not sampled')
    exp, _, log = trainable(monkeypatch, fake, rollout)
    info = asyncio.run(exp.train(['j1'], [TrainGroup(RewardGroup([0.0, 0.0]))]))
    assert info['skipped'] and exp.version == 0 and not [x for x in log if x[0] == 'train']


@pytest.mark.parametrize('count', [0, 'raise'])
def test_empty_batch_or_estimator_error_is_a_skipped_update(ingress, monkeypatch, count):
    # Review: an empty training batch (all rows dropped by REJECT_TRUNCATED / train_max_seq) or a deterministic
    # estimator ValueError was fatal and repeated on every resume. Now: skipped, adapter kept.
    fake = ingress(committed=())

    async def rollout(*a):
        raise AssertionError('not sampled')
    exp, _, log = trainable(monkeypatch, fake, rollout)
    exp.count_result = count
    info = asyncio.run(exp.train(['j1'], [TrainGroup(RewardGroup([0.0, 1.0]))]))
    assert info['skipped'] and exp.version == 0 and exp.state_path == 'gs://b/000012'
    assert not [x for x in log if x[0] == 'train']


def test_failed_first_sampler_save_reuses_the_training_client(ingress, monkeypatch):
    fake = ingress(committed=())

    async def rollout(spec, env_type, client, parent, n, step_idx):
        return ParentResult(parent['id'], [ChildResult(code='x', value=1.0)] * n)
    exp, adapter, log = trainable(monkeypatch, fake, rollout)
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
