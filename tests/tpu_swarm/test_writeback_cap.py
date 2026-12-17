"""Per-host writeback cap: at most N GCS objects per rolling hour; above it writeback stops and a flag is raised."""
import json
import threading
from types import SimpleNamespace

from tpu.swarm.ray_train import host as module
from tpu.swarm.ray_train.writeback_cap import WritebackBudget, copied_objects, flag_uri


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


def test_log_writeback_above_cap_is_skipped_and_flagged_once(tmp_path, monkeypatch):
    calls = []
    class GCS:
        def __init__(self, *args):
            pass
        def transfer(self, command, label, **kwargs):
            calls.append((label, command))
    monkeypatch.setattr(module, 'GCS', GCS)
    for i in range(5):
        (tmp_path / f'{i}.log').write_text('x')
    host = _host(tmp_path, cap=4)
    module.Host.sync_run(host)                       # 5 changed logs > cap 4: nothing uploaded
    assert [l for l, _ in calls] == ['writeback-capped-flag']
    assert calls[0][1][-1] == 'gs://bk/writeback-capped/r1/host-3.json'
    flag = json.loads((tmp_path / 'WRITEBACK_CAPPED.json').read_text())
    assert flag['cap'] == 4 and flag['transfer'] == 'logs-writeback'
    module.Host.sync_run(host)                       # still capped: no second flag upload, still no logs
    assert [l for l, _ in calls] == ['writeback-capped-flag']
    events = [json.loads(l)['event'] for l in (tmp_path / 'host.jsonl').read_text().splitlines()]
    assert events.count('writeback_capped') == 2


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
