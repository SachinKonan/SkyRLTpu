"""tpu.momo.canary.canary_hotswap against the real remote-only model ingress and fake multi-adapter farms
(test_model_ingress_farms harness): a passing make-before-break run, and the runs it must fail."""
import asyncio
import json
from types import SimpleNamespace

import httpx

from tpu.momo.canary import canary_hotswap
from tests.tpu_swarm.test_model_ingress_farms import NEW, NEW_NAME, SHA, TARS, commit_all, model_ingress
from tests.tpu_swarm.test_remote_only import until


def args_for(tmp_path, **kw):
    tars = {}
    for name, body in TARS.items():
        (tmp_path / f'{name}.tar').write_bytes(body)
        tars[name] = str(tmp_path / f'{name}.tar')
    (tmp_path / 'new.tar').write_bytes(NEW)
    base = dict(ingress_url='http://local', adapter=[f'{n}={t}' for n, t in tars.items()],
                replacement=str(tmp_path / 'new.tar'), replace='s1', prompt_file=None, prompt_tokens=8, n=2,
                long_max_tokens=64, short_n=2, short_max_tokens=4, temperature=1.0, start_timeout=10.0, settle=0.2,
                poll=0.05, timeout=30.0, tag='t', out=None, old_max_tokens=0, max_sibling_pause=5.0,
                unload_timeout=10.0)
    return SimpleNamespace(**dict(base, **kw))


async def reserve(http, gateway, cfg):
    """What the ingress runner (local_notrain --driver ingress) does for its whole life: the run reservation."""
    r = await http.post('/skyrl/v1/borrowing/reservation',
                        json=dict(run_id=cfg.run_id, instance=gateway.borrowing_instance, action='acquire'))
    assert r.status_code == 200


def through_ingress(monkeypatch, http):
    """The canary's own httpx clients reach the ingress app under test."""
    real = httpx.AsyncClient

    class Client(real):
        def __init__(self, *a, **k):
            k['transport'] = http._transport
            super().__init__(*a, **k)
    monkeypatch.setattr(httpx, 'AsyncClient', Client)
    monkeypatch.setenv('SKYRL_BORROWING_HEARTBEAT_SECONDS', '0.2')


CHECKS = ('make_before_break_advertised', 'inflight_at_replace', 'phase_kept', 'siblings_served_during_swap',
          'sibling_pause_small', 'no_farm_left_the_pool', 'old_name_refused', 'new_name_served', 'old_group_finished',
          'old_name_drained_then_unloaded', 'long_groups_finished')


def spare(tmp_path, monkeypatch, **kw):
    return model_ingress(tmp_path, monkeypatch, max_loras=4, **kw)


def test_canary_passes_on_a_make_before_break_model_ingress(tmp_path, monkeypatch):
    async def run():
        async with spare(tmp_path, monkeypatch) as (http, gateway, farm, events, cfg):
            farm.max_loras.update(farm1=4, farm2=4)
            names = await commit_all(http)
            await reserve(http, gateway, cfg)
            farm.generation_gate = asyncio.Event()             # long groups stay in flight until released
            farm.release_short = 4                             # the canary's short groups finish at once
            through_ingress(monkeypatch, http)

            async def release():
                await until(lambda: NEW_NAME in gateway.versions, 20)
                await asyncio.sleep(.4)
                assert farm.replaced == [] and farm.unloads == [] and farm.cancel_calls == []
                farm.released.add(SHA['s1'])                   # the OLD version's group ends: its name is unloaded
                await until(lambda: farm.unloads, 20)
                await asyncio.sleep(.3)
                farm.generation_gate.set()                     # the siblings' long groups end later
            releaser = asyncio.create_task(release())
            out = await canary_hotswap.run(args_for(tmp_path))
            await releaser
            assert out['checks'] == {k: True for k in CHECKS}, out
            assert out['old_lora'] == names['s1'] and out['new_lora'] == NEW_NAME and out['target'] == 's1'
            assert out['old_name_request']['status'] == 409 and out['uploads'] == 1
            assert out['sibling_pause_seconds'] < 2 and out['replace_seconds'] < 5
            assert out['new_name_on_farm_seconds'] is not None and out['new_name_served_seconds'] < 10
            assert out['old_unloaded_seconds_after_group'] is not None and out['old_still_loaded_on'] == []
            assert out['siblings_running_at_unload'] == 2, 'the old name went while the sibling groups still ran'
            assert out['old_group']['status'] == 200 and set(out['long_groups']) == {'s3', 's4'}
            assert farm.replaced == [] and farm.hot_uploads and farm.cancel_calls == []
            assert json.dumps(out)                             # the summary is plain JSON
    asyncio.run(run())


def test_canary_fails_when_the_long_groups_are_over_before_the_replace(tmp_path, monkeypatch):
    async def run():
        async with spare(tmp_path, monkeypatch) as (http, gateway, farm, events, cfg):
            farm.max_loras.update(farm1=4, farm2=4)
            await commit_all(http)
            await reserve(http, gateway, cfg)
            through_ingress(monkeypatch, http)                 # no gate: the fake farms answer at once
            out = await canary_hotswap.run(args_for(tmp_path, unload_timeout=1.0))
            assert out['checks']['inflight_at_replace'] is False, 'nothing was in flight: the run proves nothing'
            assert out['checks']['old_name_refused'] and out['checks']['new_name_served']
    asyncio.run(run())


def test_canary_fails_on_an_in_place_swap_that_takes_the_farm_out(tmp_path, monkeypatch):
    """Farms without the make-before-break bundle (no capabilities.hot_swap) drain and swap in place: the farm is
    'preparing' while its groups finish, which is exactly what the gate must catch."""
    async def run():
        async with spare(tmp_path, monkeypatch, urls=('http://farm1',), external_pool_target_leases=1,
                         external_pool_max_concurrent_requests=8) as (http, gateway, farm, events, cfg):
            farm.max_loras.update(farm1=4)
            farm.no_hot_swap.add('farm1')
            await commit_all(http)
            await reserve(http, gateway, cfg)
            farm.generation_gate = asyncio.Event()
            farm.release_short = 4
            through_ingress(monkeypatch, http)

            async def release():
                await until(lambda: any(e == 'borrow_adapter_swap_draining' for e, _ in events), 20)
                await asyncio.sleep(.5)
                farm.generation_gate.set()
            releaser = asyncio.create_task(release())
            out = await canary_hotswap.run(args_for(tmp_path, unload_timeout=1.0))
            await releaser
            assert out['checks']['no_farm_left_the_pool'] is False, out
            assert out['farms_seen_preparing'] > 0 and farm.hot_uploads == []
    asyncio.run(run())


def test_canary_refuses_an_ingress_without_a_spare_slot_and_main_exits_nonzero(tmp_path, monkeypatch, capsys):
    async def run():
        async with model_ingress(tmp_path, monkeypatch) as (http, gateway, farm, events, cfg):
            await commit_all(http)                             # three adapters in three slots: hot swap, no spare
            through_ingress(monkeypatch, http)
            out = await canary_hotswap.run(args_for(tmp_path))
            assert out['checks'] == {'make_before_break_advertised': False} and 'spare' in out['error']
            assert len(farm.uploads) == 0
    asyncio.run(run())
    # main(): JSON summary on stdout, exit code 1 on any failure (here: nothing listens on the url)
    a = args_for(tmp_path)
    argv = ['--ingress-url', 'http://127.0.0.1:9', '--replacement', a.replacement, '--out', str(tmp_path / 'o.json')]
    for x in a.adapter:
        argv += ['--adapter', x]
    capsys.readouterr()
    assert canary_hotswap.main(argv) == 1
    printed = json.loads(capsys.readouterr().out)
    assert printed['passed'] is False and printed['failed_checks'] and 'error' in printed
    assert json.loads((tmp_path / 'o.json').read_text()) == printed
