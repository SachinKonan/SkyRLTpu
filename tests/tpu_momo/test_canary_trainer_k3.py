"""tpu.momo.canary.canary_trainer_k3 on CPU (the test block has two adapters per model; the gate itself wants 3): the real spec -> AdapterTrainExpander construction, import_checkpoint
and the PEFT download against the fake trainer (HTTP), the tinker calls faked at the same boundary as test_v7_train."""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tpu.momo import backends, cli
from tpu.momo.backends import TrainGroup
from tpu.momo.canary import canary_trainer_k3 as canary

from test_cli import block   # noqa: E402,F401  (same directory; `block` is a fixture)
from test_train_v6 import RewardGroup   # noqa: E402
from test_v7_train import TRAINER, net, v7train_spec   # noqa: E402,F401


@pytest.fixture(autouse=True)
def no_process_env(monkeypatch):
    monkeypatch.setattr(cli, 'apply_process_environment', lambda env, environ=None: [])   # (os.environ untouched)


def setup(block, tmp_path, n_groups=12):
    spec, write = block
    s = v7train_spec(spec, tmp_path)
    for m in s['models']:                                  # the estimator keys of the trained runs' client envs
        env_path = Path(s['models'][m]['client_env'])
        env_path.write_text(json.dumps(dict(json.loads(env_path.read_text()), TTD_ADV_ESTIMATOR='est',
                                            TTD_REJECT_TRUNCATED='1', TTD_SAMPLING_PROGRESS_TIMEOUT='7200')))
    groups = tmp_path / 'results' / 'ahc-b1-mtrain5' / 'out' / 'train' / 'gemma' / 'stream' / 'v0000'
    for i in range(n_groups):
        backends._save_pickle(str(groups / f'j{i:05d}_00.pkl'),
                              TrainGroup(RewardGroup([0.1, 0.2 + i], 12), tags=['env'], parent_id=f'p{i}'))
    names = [a['name'] for a in s['adapters'] if a['model'] == 'gemma']
    args = SimpleNamespace(spec=write(s), model='gemma', trainer_url=TRAINER, imports=[], groups=[str(tmp_path / 'results')],
                           fb_per_adapter=4, save_adapter=None, concurrent=False, keep_loaded=False,
                           out=str(tmp_path / 'canary'))
    return s, args, names


def fake_tinker(units, net, log, fail_fb=None):
    """Trainer calls behind the tinker client (the boundary test_v7_train.unit fakes)."""
    for u in units:
        name = u.adapter_name

        async def open_client(state_path, name=name):
            log.append(('open', name, state_path))
            return 'service', SimpleNamespace(model_id=f'canary_{name}')

        async def prepare(tg, name=name):
            return ([] if tg.parent_id == 'p1' else [('datum', tg.parent_id)] * 3), {'train/dropped_too_long': 1}

        async def enqueue(data, name=name):
            log.append(('fb', name, data[0][1]))
            if fail_fb == name:
                raise RuntimeError('RESOURCE_EXHAUSTED: out of HBM')
            return data[0][1]

        async def consume(fut):
            await asyncio.sleep(0.001)

        async def optim(futs, name=name):
            log.append(('optim', name))

        async def save_state(step, name=name):
            log.append(('save', name, step))
            net.trainer.export(f'canary_{name}', f'{step:06d}', f'{name} exported'.encode() * 30)
            return {'state_path': f'tinker://canary_{name}/weights/{step:06d}',
                    'sampler_path': f'tinker://canary_{name}/{step:06d}'}

        async def unload(model_id, name=name):
            log.append(('unload', name, model_id))
        u._open_training_client, u._prepare, u._enqueue_fb, u._consume_fb = open_client, prepare, enqueue, consume
        u._trainer_optim, u._save_state, u._unload_model = optim, save_state, unload


def test_canary_runs_three_adapters_through_import_fb_optim_save_and_export(block, tmp_path, net):
    s, args, names = setup(block, tmp_path)
    units, info = canary.build_units(args)
    assert [u.adapter_name for u in units] == names and info['adv_estimator'] == 'est'
    assert all(u.settings.trainer_url == TRAINER and u.settings.backup_db == '' for u in units)
    log = []
    fake_tinker(units, net, log)
    out = asyncio.run(canary.run(args, units, info))
    assert out['errors'] == [] and out['groups_found'] == 12 and out['unloaded'] is True
    # import_checkpoint for each adapter's spec record, then a training client from that state
    assert [(b['model_id'], b['checkpoint_id']) for b in net.trainer.imports] == \
        [(u.source['model_id'], u.source['checkpoint_id']) for u in units]
    assert [e[1] for e in log if e[0] == 'open'] == names
    # 4 fbs per adapter, interleaved, each on its own group (the group without datums is skipped)
    fbs = [(e[1], e[2]) for e in log if e[0] == 'fb']
    assert [n for n, _ in fbs[:2 * len(names)]] == names + names and len(fbs) == 4 * len(names)
    assert 'p1' not in [g for _, g in fbs] and len({g for _, g in fbs}) == len(fbs), 'a different group per fb'
    for n in names:
        rec = out['adapters'][n]
        assert len(rec['fb']) == 4 and rec['fb'][0]['datums'] == 3 and rec['fb_seconds_max'] >= rec['fb_seconds_mean']
        assert rec['model_id'] == f'canary_{n}' and rec['import_seconds'] >= 0 and rec['create_seconds'] >= 0
    # one optim + save/export + PEFT download, on the first adapter (step 13)
    first = out['adapters'][names[0]]
    assert [e for e in log if e[0] in ('optim', 'save')] == [('optim', names[0]), ('save', names[0], 13)]
    assert net.trainer.downloads == [(f'canary_{names[0]}', '000013')]
    assert Path(first['peft_tar']).read_bytes() == net.trainer.tars[(f'canary_{names[0]}', '000013')]
    assert first['peft_bytes'] > 0 and {'optim_seconds', 'save_export_seconds', 'peft_download_seconds'} <= set(first)
    assert 'optim_seconds' not in out['adapters'][names[1]]
    # the trainer is left empty; the fake trainer has no memory endpoint, so the summary says how to read HBM
    assert [e[2] for e in log if e[0] == 'unload'] == [f'canary_{n}' for n in names]
    assert out['hbm_after_load']['source'] is None and "HBM" in out['hbm_after_load']['how_to_read']
    assert json.dumps(out, default=str)


def test_canary_reports_a_failed_step_and_still_unloads(block, tmp_path, net):
    s, args, names = setup(block, tmp_path)
    args.concurrent = True
    units, info = canary.build_units(args)
    log = []
    fake_tinker(units, net, log, fail_fb=names[1])
    out = asyncio.run(canary.run(args, units, info))
    assert out['errors'] and 'RESOURCE_EXHAUSTED' in out['errors'][0] and 'saved_adapter' not in out
    assert len([e for e in log if e[0] == 'unload']) == len(names)


def test_canary_import_override_and_placeholder_refusal(block, tmp_path, net):
    s, args, names = setup(block, tmp_path)
    args.imports = [f'{names[0]}=model_x:000012=gs://b/run/checkpoints/model_x/000012.tar.gz']
    units, _ = canary.build_units(args)
    assert units[0].source['model_id'] == 'model_x' and units[0].source['archive_uri'].startswith('gs://b/run/')
    assert units[1].source == next(a['import'] for a in s['adapters'] if a['name'] == names[1])
    # a spec placeholder left in an import record is refused with the flag to give
    bad = json.loads(Path(args.spec).read_text())
    next(a for a in bad['adapters'] if a['name'] == names[1])['import']['archive_uri'] = 'PLACEHOLDER-verify:gs://x'
    Path(args.spec).write_text(json.dumps(bad))
    try:
        canary.build_units(args)
    except SystemExit as exc:
        assert names[1] in str(exc) and '--import' in str(exc)
    else:
        raise AssertionError('a placeholder import was accepted')
    # no groups: an error, nothing touched on the trainer
    args.imports, args.groups = [f'{names[1]}=model_y=gs://b/y.tar.gz'], [str(tmp_path / 'nothing-here')]
    units, info = canary.build_units(args)
    out = asyncio.run(canary.run(args, units, info))
    assert 'no *.pkl' in out['errors'][0] and net.trainer.imports == []
