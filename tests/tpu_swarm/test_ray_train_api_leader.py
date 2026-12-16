"""The API database follows physical trainer rank zero, independently of Ray head."""
import json
from pathlib import Path
import sqlite3
import threading
from types import SimpleNamespace

import pytest

from tpu.swarm.ray_train import host as module


@pytest.mark.parametrize('rank', [0, 3, 7])
def test_only_api_leader_backs_up_database_and_logs_do_not_collide(tmp_path, monkeypatch, rank):
    calls = []
    class GCS:
        def __init__(self, *args):
            pass
        def transfer(self, command, label, **kwargs):
            if label == 'database-writeback':
                with sqlite3.connect(command[1]) as db:
                    assert db.execute('select value from proof').fetchone() == ('current-api',)
            calls.append((label, command))
    monkeypatch.setattr(module, 'GCS', GCS)
    with sqlite3.connect(tmp_path / 'tinker.db') as db:
        db.execute('create table proof(value text)')
        db.execute('insert into proof values (?)', ('current-api',))
    (tmp_path / 'client').mkdir()
    (tmp_path / 'client/cohort.json').write_text('{}')
    (tmp_path / 'trainer.log').write_text('trainer')
    host = SimpleNamespace(rank=rank, trainer_leader=7, run=tmp_path, log=tmp_path / 'host.jsonl',
                           config=SimpleNamespace(run_gcs='gs://test/run', cache=None))
    host.run_sync_lock, host.stopping = threading.Lock(), threading.Event()
    host._sync_run = lambda: module.Host._sync_run(host)
    module.Host.sync_run(host)
    assert any(label == 'database-writeback' for label, _ in calls) == (rank == 7)
    assert any(label == 'client-writeback' for label, _ in calls) == (rank == 0)
    logs = next(command for label, command in calls if label == 'logs-writeback')
    assert logs[-1] == ('gs://test/run/logs/' if rank == 0 else f'gs://test/run/logs/host-{rank}/')


@pytest.mark.parametrize('rank', [0, 7])
def test_restore_routes_client_to_head_and_database_to_api_leader(tmp_path, rank):
    calls = []
    def transfer(command, label, *args, **kwargs):
        calls.append(label)
        if label == 'restore-database':
            with sqlite3.connect(command[-1]) as db:
                db.execute('create table proof(value text)')
    gcs = SimpleNamespace(list=lambda *a, **kw: ['client'], metadata=lambda *a, **kw: json.dumps(['db']),
                          transfer=transfer)
    host = SimpleNamespace(rank=rank, trainer_leader=7, run=tmp_path, gcs=gcs,
                           config=SimpleNamespace(run_gcs='gs://test/run', seed_pool_sha256='', science_task=''))
    module.Host.restore_run(host)
    assert calls == (['restore-run'] if rank == 0 else ['restore-database'])


def test_readiness_checks_leader_log_instead_of_head_rpc_worker(tmp_path):
    log = tmp_path / 'trainer.log'
    log.write_text('Initialized TinkerEngine with\nbackend=DistributedTunixBackend')
    process = SimpleNamespace(poll=lambda: None, log_offset=0)
    leader = SimpleNamespace(rank=7, trainer_leader=7, run=tmp_path, processes={'trainer': process})
    assert module.Host.trainer_ready(leader)
    process.log_offset = log.stat().st_size
    assert not module.Host.trainer_ready(leader)


def test_rank_zero_publishes_checkpoint_plan_and_other_ranks_apply_it(tmp_path, monkeypatch):
    from tpu.swarm.ray_train import checkpoint_retention as retention
    published, applied = {}, []
    class GCS:
        def __init__(self, *args):
            pass
        def transfer(self, command, label, **kwargs):
            if label == 'checkpoint-plan':
                published[command[-1]] = Path(command[1]).read_text()
        def metadata(self, *args, **kwargs):
            assert args[0] == 'cat'
            return published[args[1]]
    monkeypatch.setattr(module, 'GCS', GCS)
    monkeypatch.setattr(retention, 'reclaim_completed_checkpoints',
                        lambda run, run_gcs, gcs, log, plan=None, **kw: applied.append((run, plan)))
    plan = dict(version=1, eligible=['model_a/000001.tar.gz'], protected=['model_a/000003.tar.gz'])
    monkeypatch.setattr(retention, 'checkpoint_plan', lambda run: plan)
    hosts = []
    for rank in (0, 3):
        run = tmp_path / f'host-{rank}'
        (run / ('client' if rank == 0 else 'checkpoints')).mkdir(parents=True)
        (run / 'client/cohort.json' if rank == 0 else run / 'checkpoints/x').write_text('{}')
        host = SimpleNamespace(rank=rank, trainer_leader=3, run=run, log=run / 'host.jsonl',
                               config=SimpleNamespace(run_gcs='gs://test/run', cache=None))
        host.run_sync_lock, host.stopping = threading.Lock(), threading.Event()
        host._sync_run = lambda h=host: module.Host._sync_run(h)
        hosts.append(host)
    for host in hosts:
        module.Host.sync_run(host)
    assert json.loads(published['gs://test/run/checkpoint-plan.json']) == plan
    assert [(run.name, p) for run, p in applied] == [('host-0', plan), ('host-3', plan)]


def test_log_writeback_uploads_only_changed_files(tmp_path, monkeypatch):
    uploads, fail = [], [False]
    class GCS:
        def __init__(self, *args):
            pass
        def transfer(self, command, label, **kwargs):
            if label == 'logs-writeback':
                if fail[0]:
                    raise RuntimeError('transfer failed')
                uploads.append(sorted(Path(p).name for p in command[1:-1]))
    monkeypatch.setattr(module, 'GCS', GCS)
    for name in ('a.log', 'b.jsonl', 'runtime-1.json'):
        (tmp_path / name).write_text(name)
    host = SimpleNamespace(rank=3, trainer_leader=0, run=tmp_path, log=tmp_path / 'host.jsonl',
                           config=SimpleNamespace(run_gcs='gs://test/run', cache=None))
    host.run_sync_lock, host.stopping = threading.Lock(), threading.Event()
    host._sync_run = lambda: module.Host._sync_run(host)
    module.Host.sync_run(host)
    assert uploads == [['a.log', 'b.jsonl', 'runtime-1.json']]
    module.Host.sync_run(host)                     # nothing changed: no upload at all
    assert len(uploads) == 1
    (tmp_path / 'a.log').write_text('a.log grew')
    fail[0] = True                                  # a failed upload must be retried next time
    with pytest.raises(RuntimeError):
        module.Host.sync_run(host)
    fail[0] = False
    module.Host.sync_run(host)
    assert uploads[-1] == ['a.log']


def test_client_writeback_syncs_only_changes_into_client_prefix(tmp_path, monkeypatch):
    calls = []
    class GCS:
        def __init__(self, *args):
            pass
        def transfer(self, command, label, **kwargs):
            calls.append((label, command))
    monkeypatch.setattr(module, 'GCS', GCS)
    (tmp_path / 'client/tinker_log').mkdir(parents=True)
    (tmp_path / 'client/tinker_log/1.json').write_text('{}')
    host = SimpleNamespace(rank=0, trainer_leader=0, run=tmp_path, log=tmp_path / 'host.jsonl',
                           config=SimpleNamespace(run_gcs='gs://test/run', cache=None))
    host.run_sync_lock, host.stopping = threading.Lock(), threading.Event()
    host._sync_run = lambda: module.Host._sync_run(host)
    module.Host.sync_run(host)
    command = next(command for label, command in calls if label == 'client-writeback')
    # rsync (changed files only, never deletes) into the same prefix `cp --recursive client run/` used to fill.
    assert command[:2] == ['rsync', '--recursive'] and '--delete-unmatched-destination-objects' not in command
    assert command[-2:] == [str(tmp_path / 'client'), 'gs://test/run/client']
