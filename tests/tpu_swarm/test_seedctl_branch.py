"""Seed-controlled Erdős branches (tpu/seedctl_branch.py, tpu/seedctl_branch_profiles.py): w split, tree reset,
and continue/clone setups end to end against a fake GCS, checked with the trainer's own start-up code."""
import base64
import hashlib
import io
import json
import math
import random
import shutil
import sqlite3
import subprocess
import tarfile
from pathlib import Path

import pytest

from tpu import seedctl_branch as b
from tpu import seedctl_branch_profiles as bp
from tpu.swarm.ray_train.checkpoint_retention import checkpoint_plan
from tpu.swarm.ray_train.database_snapshot import reconcile_checkpoint_manifest, require_checkpoint_client

# ------------------------------------------------------------------------------------------------ w split

def test_one_bit_beta_shares_hit_log2_kl_whatever_the_gap_scale():
    # Inkling grid rule (2026-11-16): w = softmax(beta * -C5) with the smallest beta giving KL(w || U3) = log 2,
    # so the split depends on the gaps' shape, not their absolute size.
    import math
    kl = lambda w: sum(x * math.log(3 * x) for x in w.values())
    for scale in (1e-5, 1e-4):
        c5 = {1: 0.3809, 2: 0.3809 + 1 * scale, 3: 0.3809 + 2 * scale, 4: 0.3812, 5: 0.39}
        w = b.shares(c5)
        assert list(w) == [1, 2, 3] and w[1] > w[2] > w[3]
        assert abs(kl(w) - math.log(2)) < 1e-6
    # identical shape at both scales -> identical shares
    assert [round(x, 6) for x in b.shares({1: 0.38, 2: 0.38 + 1e-5, 3: 0.38 + 2e-5}).values()] == \
        [round(x, 6) for x in b.shares({1: 0.38, 2: 0.38 + 1e-4, 3: 0.38 + 2e-4}).values()]
    # gaps too small for beta_max = 1e6 to reach one bit: best effort, closer to even
    w = b.shares({1: 0.38, 2: 0.38 + 1e-6, 3: 0.38 + 2e-6})
    assert 0 < kl(w) < math.log(2) and w[1] > w[2] > w[3]


def test_ties_never_reach_one_bit_and_split_evenly():
    tied = {7: 0.3809, 2: 0.3809, 9: 0.3809, 1: 0.4}
    assert [(r['seed'], r['n']) for r in b.allocate(tied, 45)] == [(2, 15), (7, 15), (9, 15)]
    assert [r['n'] for r in b.allocate(tied, 6)] == [2, 2, 2]


def test_prune_cap_passes_overflow_down_the_ranking():
    assert b.cap_down_ranking({1: 30, 2: 11, 3: 4}, 25) == {1: 25, 2: 16, 3: 4}
    assert b.cap_down_ranking({1: 40, 2: 5, 3: 0}, 25) == {1: 25, 2: 20, 3: 0}
    with pytest.raises(ValueError):
        b.cap_down_ranking({1: 50, 2: 25, 3: 25}, 25)
    c5 = {1: 0.3809, 2: 0.3809 + 1e-6, 3: 0.3809 + 2e-6}
    rows = b.allocate(c5, b.PRUNE_STEPS, cap=b.SEED_STEP_CAP - 5)
    assert sum(r['n'] for r in rows) == 45 and max(r['n'] for r in rows) <= 25


def test_ties_are_deterministic():
    # exact C5 ties rank the lower seed first; equal remainders go to the better-ranked seed
    c5 = {5: 0.381, 3: 0.381, 8: 0.381, 1: 0.39}
    assert b.rank(c5) == [3, 5, 8, 1]
    assert b.largest_remainder(b.shares(c5), 4) == {3: 2, 5: 1, 8: 1}
    assert b.largest_remainder(b.shares(c5), 2) == {3: 1, 5: 1, 8: 0}


def test_allocation_always_sums_to_total():
    rng = random.Random(0)
    for _ in range(500):
        c5 = {s: 0.3808 + rng.random() * 3e-5 for s in range(1, 10)}
        for total in (45, 6, 0, 1):
            rows = b.allocate(c5, total)
            assert sum(r['n'] for r in rows) == total and all(r['n'] >= 0 for r in rows)
            assert [r['seed'] for r in rows] == b.rank(c5)[:3]
            assert math.isclose(sum(r['w'] for r in rows), 1.0)


def test_reset_visits_keeps_states_values_and_m():
    tree = dict(step=5, states=[dict(id='a', value=-0.381)], initial_states=[], puct_n={'a': 3},
                puct_m={'a': -0.3809}, puct_T=96)
    new = b.reset_visits(tree)
    assert new['puct_n'] == {} and new['puct_T'] == 0
    assert {k: new[k] for k in ('step', 'states', 'initial_states', 'puct_m')} == \
        {k: tree[k] for k in ('step', 'states', 'initial_states', 'puct_m')}
    assert tree['puct_n'] == {'a': 3} and tree['puct_T'] == 96  # source untouched


# ------------------------------------------------------------------------------------------------ fake GCS

SCHEMA = [
    "CREATE TABLE futures (request_id INTEGER NOT NULL, request_type VARCHAR(24) NOT NULL, model_id VARCHAR, "
    "request_data JSON NOT NULL, result_data JSON, status VARCHAR(9) NOT NULL, created_at DATETIME NOT NULL, "
    "completed_at DATETIME, PRIMARY KEY (request_id))",
    "CREATE TABLE sessions (session_id VARCHAR NOT NULL, tags JSON NOT NULL, user_metadata JSON NOT NULL, "
    "sdk_version VARCHAR NOT NULL, status VARCHAR NOT NULL, created_at DATETIME NOT NULL, last_heartbeat_at DATETIME, "
    "heartbeat_count INTEGER NOT NULL, PRIMARY KEY (session_id))",
    "CREATE TABLE models (model_id VARCHAR NOT NULL, base_model VARCHAR NOT NULL, lora_config JSON NOT NULL, "
    "status VARCHAR NOT NULL, request_id INTEGER NOT NULL, session_id VARCHAR NOT NULL, created_at DATETIME NOT NULL, "
    "PRIMARY KEY (model_id), FOREIGN KEY(session_id) REFERENCES sessions (session_id))",
    "CREATE TABLE checkpoints (model_id VARCHAR NOT NULL, checkpoint_id VARCHAR NOT NULL, checkpoint_type VARCHAR(8) "
    "NOT NULL, status VARCHAR(9) NOT NULL, created_at DATETIME NOT NULL, completed_at DATETIME, error_message VARCHAR, "
    "PRIMARY KEY (model_id, checkpoint_id, checkpoint_type), FOREIGN KEY(model_id) REFERENCES models (model_id))",
    "CREATE TABLE skyrl_snapshot_payloads(path TEXT PRIMARY KEY, data BLOB NOT NULL)",
]
MODEL, SEED, K = 'model_9e48c6a1', 2, 2


def _tar(path, payloads):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, 'w:gz') as archive:
        for name, data in payloads.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))


class FakeGCS:
    """gs://fake/... -> <root>/...; serves gcloud storage ls/cp/cat/objects describe; records writes."""

    def __init__(self, root: Path):
        self.root, self.writes = root, []

    def local(self, uri):
        assert uri.startswith('gs://fake/'), uri
        return self.root / uri[len('gs://fake/'):]

    def run(self, argv, real):
        argv = [str(a) for a in argv]
        if argv[:2] != ['gcloud', 'storage']:
            return real(argv)
        op, args = argv[2], [a for a in argv[3:] if not a.startswith('--')]
        if op == 'ls':
            p = self.local(args[0].rstrip('/'))
            ok = p.is_file() or (p.is_dir() and any(x.is_file() for x in p.rglob('*')))
            return subprocess.CompletedProcess(argv, 0 if ok else 1, b'', b'')
        if op == 'objects':
            p = self.local(args[1])
            if not p.is_file():
                raise subprocess.CalledProcessError(1, argv)
            md5 = base64.b64encode(hashlib.md5(p.read_bytes()).digest()).decode()
            return subprocess.CompletedProcess(argv, 0, json.dumps(dict(size=str(p.stat().st_size), md5_hash=md5)), '')
        if op == 'cp':
            src, dst = args
            s = self.local(src) if src.startswith('gs://') else Path(src)
            if not s.is_file():
                raise subprocess.CalledProcessError(1, argv)
            if dst.startswith('gs://'):
                d = self.local(dst)
                if '--if-generation-match=0' in argv and d.exists():
                    raise subprocess.CalledProcessError(1, argv, stderr='precondition')
                self.writes.append(dst)
            else:
                d = Path(dst)
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(s, d)
            return subprocess.CompletedProcess(argv, 0, b'', b'')
        raise AssertionError(f'unexpected gcloud call {argv}')


@pytest.fixture
def fake(tmp_path, monkeypatch):
    gcs = FakeGCS(tmp_path / 'gcs')
    monkeypatch.setattr(b, 'BUCKET', 'gs://fake')
    real_run, real_popen = subprocess.run, subprocess.Popen

    def run(argv, *a, **k):
        return gcs.run(argv, lambda x: real_run(x, *a, **k))

    def popen(argv, *a, **k):
        argv = [str(x) for x in argv]
        if argv[:3] == ['gcloud', 'storage', 'cat']:
            argv = ['cat', str(gcs.local(argv[3]))]
        return real_popen(argv, *a, **k)
    monkeypatch.setattr(subprocess, 'run', run)
    monkeypatch.setattr(subprocess, 'Popen', popen)

    run_id = b.seed_run(SEED)
    src = gcs.local(f'gs://fake/ray-training/{run_id}')
    logs = src / 'client' / 'tinker_log' / run_id
    rows = [dict(name=f'{i:06d}', batch=i, state_path=f'tinker://{MODEL}/weights/{i:06d}',
                 sampler_path=f'tinker://{MODEL}/{i:06d}') for i in (1, 2, 3)]
    (logs / 'member_qwen').mkdir(parents=True)
    (logs / 'member_qwen' / 'checkpoints.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    states = [dict(id=f's{i}', value=-0.39 + i * 1e-4, parents=[]) for i in range(5)]
    tree = dict(step=K, states=states, initial_states=states[:1], puct_n={'s1': 2, 's4': 1},
                puct_m={'s1': -0.3896}, puct_T=31)
    (logs / b.tree_name(K)).write_text(json.dumps(tree))
    (logs / 'metrics.jsonl').write_text(''.join(json.dumps({'progress/batch': i, 'pool/best_value': v}) + '\n'
                                                for i, v in ((0, -0.4), (1, -0.5), (1, states[-1]['value']),
                                                             (2, -0.3))))
    meta = dict(format='tunix_backend_v2', lora_config=dict(rank=32, seed=SEED), lora_layouts={'a': {'spec': []}})
    lora = b'trained lora bytes %d' % K
    _tar(src / 'checkpoints' / MODEL / f'{K:06d}.tar.gz',
         {'lora_weights.npz': lora, 'optimizer_state.npz': b'adam moments',
          'tunix_checkpoint_meta.json': json.dumps(dict(meta, optimizer_layouts={'o': {}})).encode()})
    _tar(src / 'checkpoints' / MODEL / 'sampler_weights' / f'{K:06d}.tar.gz',
         {'lora_weights.npz': lora, 'tunix_checkpoint_meta.json': json.dumps(meta).encode()})
    with sqlite3.connect(src / 'tinker-backup.db') as db:
        for sql in SCHEMA:
            db.execute(sql)
        db.execute("INSERT INTO sessions VALUES ('sess', '[]', '{}', '0.22.4', 'active', 't', NULL, 3)")
        db.execute("INSERT INTO models VALUES (?, 'Qwen/Qwen3.5-27B', ?, 'ready', 1, 'sess', 't')",
                   (MODEL, json.dumps(dict(rank=32))))
        for i in (1, 2, 3):
            for kind in ('TRAINING', 'SAMPLER'):
                db.execute("INSERT INTO checkpoints VALUES (?, ?, ?, 'COMPLETED', 't', 't', NULL)",
                           (MODEL, f'{i:06d}', kind))
        db.execute("INSERT INTO futures VALUES (1, 'optim_step', ?, '{}', NULL, 'COMPLETED', 't', NULL)", (MODEL,))
    return gcs, tmp_path / 'stage', lora, tree


def _members(path):
    with tarfile.open(path) as archive:
        return {m.name: archive.extractfile(m).read() for m in archive if m.isfile()}


@pytest.mark.parametrize('mode', ['continue', 'clone'])
def test_branch_end_to_end(fake, mode, tmp_path):
    gcs, stage, lora, tree = fake
    dest = f'rebut-seedctl-erdos-qwen-test-{mode}-s{SEED}'
    b.branch(b.Plan('dry'), mode, SEED, K, dest, stage)
    assert gcs.writes == [] and not stage.exists()
    b.branch(b.Plan('prepare'), mode, SEED, K, dest, stage)
    assert gcs.writes == []
    b.branch(b.Plan('go'), mode, SEED, K, dest, stage)
    run = gcs.local(f'gs://fake/ray-training/{dest}')
    ckpt = f'{K:06d}' if mode == 'continue' else f'fresh-{K:06d}'
    training = run / 'checkpoints' / MODEL / f'{ckpt}.tar.gz'
    src_dir = gcs.local(f'gs://fake/ray-training/{b.seed_run(SEED)}/checkpoints/{MODEL}')
    if mode == 'continue':
        assert training.read_bytes() == (src_dir / f'{K:06d}.tar.gz').read_bytes()
    else:
        got = _members(training)
        assert set(got) == {'lora_weights.npz', 'tunix_checkpoint_meta.json'} and got['lora_weights.npz'] == lora
    assert (run / 'checkpoints' / MODEL / 'sampler_weights' / f'{K:06d}.tar.gz').read_bytes() == \
        (src_dir / 'sampler_weights' / f'{K:06d}.tar.gz').read_bytes()

    logs = run / 'client' / 'tinker_log' / dest
    new_tree = json.loads((logs / b.tree_name(K)).read_text())
    if mode == 'continue':
        assert new_tree == tree
    else:
        assert new_tree == dict(tree, puct_n={}, puct_T=0)
    assert json.loads((logs / 'global_step.json').read_text()) == {'global_step': K}
    prov = json.loads((logs / 'branch_setup.json').read_text())
    assert prov['mode'] == mode and prov['source']['best_c5'] == -tree['states'][-1]['value']

    # The trainer's own start-up path accepts the layout: required checkpoint, manifest reconcile, retention plan.
    host = tmp_path / 'host' / 'runs' / dest
    shutil.copytree(run / 'client', host / 'client')
    assert require_checkpoint_client(host / 'client', dest, b.MEMBER, K) == K
    db = host / 'tinker.db'
    shutil.copyfile(run / 'tinker-backup.db', db)
    available = lambda rel: (run / rel).is_file() and (run / rel).stat().st_size > 0  # noqa: E731
    repaired = reconcile_checkpoint_manifest(db, host / 'client' / 'tinker_log' / dest, available)
    with sqlite3.connect(db) as con:
        rows = set(con.execute("SELECT checkpoint_id, checkpoint_type, status FROM checkpoints"))
    want = {(f'{K:06d}', 'TRAINING', 'COMPLETED'), (f'{K:06d}', 'SAMPLER', 'COMPLETED')}
    if mode == 'clone':
        want.add((f'fresh-{K:06d}', 'TRAINING', 'COMPLETED'))
    assert rows == want and repaired == (2 if mode == 'clone' else 1)
    plan = checkpoint_plan(host)
    assert plan['eligible'] == [] and sorted(plan['protected']) == sorted(
        [f'{MODEL}/{ckpt}.tar.gz', f'{MODEL}/sampler_weights/{K:06d}.tar.gz'])

    # create-only: a second setup refuses
    with pytest.raises(SystemExit, match='exists'):
        b.branch(b.Plan('prepare'), mode, SEED, K, dest, stage)


def test_clone_refuses_a_sampler_archive_with_other_lora(fake):
    gcs, stage, lora, _ = fake
    sampler = gcs.local(f'gs://fake/ray-training/{b.seed_run(SEED)}/checkpoints/{MODEL}/sampler_weights/{K:06d}.tar.gz')
    _tar(sampler, {'lora_weights.npz': lora + b'!', 'tunix_checkpoint_meta.json': b'{}'})
    with pytest.raises(SystemExit, match='LoRA|members|meta'):
        b.branch(b.Plan('prepare'), 'clone', SEED, K, 'rebut-seedctl-erdos-qwen-test-bad', stage)
    assert gcs.writes == []


def test_source_checks_refuse_a_tree_metrics_mismatch(fake):
    gcs, stage, _, tree = fake
    logs = gcs.local(f'gs://fake/ray-training/{b.seed_run(SEED)}/client/tinker_log/{b.seed_run(SEED)}')
    (logs / b.tree_name(K)).write_text(json.dumps(dict(tree, step=K + 1)))
    with pytest.raises(SystemExit, match='step field'):
        b.branch(b.Plan('prepare'), 'continue', SEED, K, 'rebut-seedctl-erdos-qwen-test-bad', stage)


# ------------------------------------------------------------------------------------------------ profiles

@pytest.mark.parametrize('source', b.SEEDS)
def test_profiles_are_the_source_run_with_branch_keys(source):
    hw = sorted(bp.HW)[source % 3]
    t, f = bp.profiles('continue', source, 5, f'rebut-seedctl-erdos-qwen-prune-s{source}', 35, hw)
    bp.check('continue', source, 5, t, f)
    src = bp.load(b.seed_run(source))
    assert t['client_env']['TTD_M0_LORA_SEED'] == src['client_env']['TTD_M0_LORA_SEED']
    assert f['inference']['seed'] == source and t['client_env']['NUM_EPOCHS'] == '35'
    assert t['inference']['external_pool_discovery_group'] == f'rebut-seedctl-prune-s{source}'
    assert t['resume_min_checkpoint_step'] == 5 and t['assigned_host_ips'] == [bp.HW[hw][0]]
    assert f['assigned_host_ips'] == [bp.HW[hw][1]] and f['run_id'] == t['run_id'] + '-farm'

    label = 7 if source != 7 else 8  # clone-top: the target slot's seed
    t, f = bp.profiles('clone', source, 5, f'rebut-seedctl-erdos-qwen-clonetop-s{label}', 10, hw, label)
    bp.check('clone', source, 5, t, f)
    assert t['client_env']['TTD_M0_LORA_SEED'] == str(label) and f['inference']['seed'] == label


def test_profile_guards():
    with pytest.raises(ValueError):
        bp.profiles('clone', 4, 5, 'rebut-seedctl-erdos-qwen-clonetop-s4', 10, 'de70', 4)  # label = the source's own seed
    with pytest.raises(ValueError):
        bp.profiles('clone', 4, 5, 'rebut-seedctl-erdos-qwen-clone-s4c1', 10, 'de70')    # label required
    with pytest.raises(ValueError):
        bp.profiles('continue', 4, 5, 'rebut-seedctl-erdos-qwen-prune-s4', 5, 'de70')    # no new steps
    with pytest.raises(ValueError):
        bp.profiles('continue', 4, 5, 'other-run', 10, 'de70')                           # not a seedctl run id


def test_clone_top_split_uses_target_slot_seeds(capsys):
    """clone-top: the 6 non-top slots are overwritten by copies of the top 3 and each copy runs with its slot's seed."""
    c5 = {s: 0.38086 + 1e-6 * s for s in range(1, 10)}
    b.split_main(type('X', (), dict(seeds='', c5=[f'{s}={v}' for s, v in c5.items()], arm='clone-top', batch=5,
                                    stage=str(b.STAGE)))())
    out = capsys.readouterr().out
    labels = sorted(int(line.split('--label ')[1].split()[0]) for line in out.splitlines() if '--label ' in line)
    assert labels == [4, 5, 6, 7, 8, 9]  # one copy per non-top slot, each with that slot's seed
    assert out.count('<- clone of s1') == 2 and out.count('<- clone of s2') == 2 and out.count('<- clone of s3') == 2
    assert 'clonetop-s1' not in out and 'clonetop-s2' not in out and 'clonetop-s3' not in out
