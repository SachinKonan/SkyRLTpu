"""Per-host writeback cap: at most N GCS objects per rolling hour; above it writeback stops and a flag is raised."""
import json
from pathlib import Path
import threading
from types import SimpleNamespace

from tpu.swarm.ray_train import host as module
from tpu.swarm.ray_train.writeback_cap import WritebackBudget, changed_since, copied_objects, flag_uri


def test_budget_rolls_over_one_hour():
    now = [1000.0]
    b = WritebackBudget(10, clock=lambda: now[0])
    assert b.allow(6, 'logs') and b.allow(4, 'logs')
    assert not b.allow(1, 'db') and b.capped['label'] == 'db'
    now[0] += 3601
    assert b.used() == 0 and b.allow(10, 'logs')


def test_copied_objects_counts_new_log_lines(tmp_path):
    log = tmp_path / 'client-writeback.log'
    log.write_text('Copying file://a to gs://b/a\n')
    offset = log.stat().st_size
    log.write_text(log.read_text() + 'Copying file://c to gs://b/c\n  Copying file://d to gs://b/d\nCompleted\n')
    assert copied_objects(log, offset) == 2
    assert flag_uri('gs://bk/', 'run', 3) == 'gs://bk/writeback-capped/run/host-3.json'


def _host(tmp_path, cap):
    host = SimpleNamespace(rank=3, trainer_leader=0, run=tmp_path, log=tmp_path / 'host.jsonl',
                           config=SimpleNamespace(run_gcs='gs://bk/ray-training/r1', bucket='gs://bk', run_id='r1',
                                                  cache=None, writeback_cap_per_hour=cap))
    host.run_sync_lock, host.stopping = threading.Lock(), threading.Event()
    host._sync_run = lambda: module.Host._sync_run(host)
    return host


def test_log_writeback_above_cap_drains_oldest_first_a_chunk_per_hour(tmp_path, monkeypatch):
    calls, now = [], [10000.0]
    class GCS:
        def __init__(self, *args):
            pass
        def transfer(self, command, label, **kwargs):
            calls.append((label, command))
    monkeypatch.setattr(module, 'GCS', GCS)
    import os
    for i in range(5):
        p = tmp_path / f'{i}.log'
        p.write_text('x')
        os.utime(p, ns=(10**18 + i, 10**18 + i))           # 0.log oldest ... 4.log newest
    host = _host(tmp_path, cap=4)
    host.writeback_budget = WritebackBudget(4, clock=lambda: now[0])
    module.Host.sync_run(host)                       # 5 changed > cap 4: the 4 oldest go, the flag is raised once
    labels = [l for l, _ in calls]
    assert labels == ['logs-writeback', 'writeback-capped-flag']
    assert sorted(Path(x).name for x in calls[0][1][1:-1]) == ['0.log', '1.log', '2.log', '3.log']
    assert calls[1][1][-1] == 'gs://bk/writeback-capped/r1/host-3.json'
    flag = json.loads((tmp_path / 'WRITEBACK_CAPPED.json').read_text())
    assert flag['cap'] == 4 and flag['transfer'] == 'logs-writeback'
    module.Host.sync_run(host)                       # same hour, budget gone: nothing, no second flag upload
    assert [l for l, _ in calls] == labels
    now[0] += 3601                                   # next hour: the remaining file drains
    module.Host.sync_run(host)
    assert calls[-1][0] == 'logs-writeback'
    assert [Path(x).name for x in calls[-1][1][1:-1] if x.endswith('.log')] == ['4.log']   # (+ host.jsonl events)
    events = [json.loads(l)['event'] for l in (tmp_path / 'host.jsonl').read_text().splitlines()]
    assert events.count('writeback_capped') == 2


def test_first_sync_larger_than_the_cap_still_drains(tmp_path, monkeypatch):
    uploaded, now = [], [0.0]
    class GCS:
        def __init__(self, *args):
            pass
        def transfer(self, command, label, **kwargs):
            if label == 'logs-writeback':
                uploaded.extend(command[1:-1])
    monkeypatch.setattr(module, 'GCS', GCS)
    for i in range(25):
        (tmp_path / f'{i}.log').write_text('x')
    host = _host(tmp_path, cap=10)
    host.writeback_budget = WritebackBudget(10, clock=lambda: now[0])
    for hour in range(3):
        module.Host.sync_run(host)
        now[0] += 3601
    logs = [x for x in uploaded if x.endswith('.log')]
    assert len(logs) == len(set(logs)) == 25


def test_log_writeback_within_cap_uploads(tmp_path, monkeypatch):
    calls = []
    class GCS:
        def __init__(self, *args):
            pass
        def transfer(self, command, label, **kwargs):
            calls.append(label)
    monkeypatch.setattr(module, 'GCS', GCS)
    (tmp_path / 'a.log').write_text('x')
    host = _host(tmp_path, cap=2000)
    module.Host.sync_run(host)
    assert calls == ['logs-writeback'] and not (tmp_path / 'WRITEBACK_CAPPED.json').exists()
    assert host.writeback_budget.used() == 1


def test_client_rsync_is_charged_what_it_copied_and_then_capped(tmp_path, monkeypatch):
    calls = []
    class GCS:
        def __init__(self, logs, *args):
            self.logs = logs
        def transfer(self, command, label, **kwargs):
            calls.append(label)
            if label == 'client-writeback':
                with open(self.logs / 'client-writeback.log', 'a') as f:
                    f.write(''.join(f'Copying file://c{i} to gs://bk/c{i}\n' for i in range(6)))
    monkeypatch.setattr(module, 'GCS', GCS)
    (tmp_path / 'run-writeback').mkdir()
    (tmp_path / 'client').mkdir()
    (tmp_path / 'client' / 'f').write_text('x')
    host = _host(tmp_path, cap=5)
    host.rank = 0
    monkeypatch.setattr('tpu.swarm.ray_train.checkpoint_retention.checkpoint_plan',
                        lambda run: (_ for _ in ()).throw(ValueError('no plan')))
    module.Host.sync_run(host)                       # rsync copied 6 > 5: flagged after the fact
    assert calls == ['client-writeback', 'writeback-capped-flag']
    module.Host.sync_run(host)                       # budget gone: rsync not run again this hour
    assert calls == ['client-writeback', 'writeback-capped-flag']


def test_quiet_rsync_log_is_charged_the_changed_files(tmp_path, monkeypatch):
    """gcloud printing no "Copying" lines (other version / verbosity) must not leave client/ uncharged."""
    calls = []
    class GCS:
        def __init__(self, logs, *args):
            self.logs = logs
        def transfer(self, command, label, **kwargs):
            calls.append(label)                      # writes nothing to client-writeback.log
    monkeypatch.setattr(module, 'GCS', GCS)
    monkeypatch.setattr('tpu.swarm.ray_train.checkpoint_retention.checkpoint_plan',
                        lambda run: (_ for _ in ()).throw(ValueError('no plan')))
    (tmp_path / 'run-writeback').mkdir()
    (tmp_path / 'client' / 'tinker_log').mkdir(parents=True)
    for i in range(6):
        (tmp_path / 'client' / 'tinker_log' / f'{i}.json').write_text('x')
    host = _host(tmp_path, cap=100)
    host.rank = 0
    host.log = tmp_path / 'events' / 'host.jsonl'   # keep the run dir free of log files: only client/ is charged
    host.log.parent.mkdir()
    module.Host.sync_run(host)
    assert calls == ['client-writeback'] and host.writeback_budget.used() == 6
    assert changed_since(tmp_path / 'client', host.client_synced_at) == 0   # unchanged since: charged nothing more
    module.Host.sync_run(host)
    assert host.writeback_budget.used() == 6
