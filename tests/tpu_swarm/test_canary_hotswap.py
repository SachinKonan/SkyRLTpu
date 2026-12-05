"""tpu.momo.canary.canary_hotswap against the real remote-only model ingress and fake multi-adapter farms
(test_model_ingress_farms harness): a passing run, and the runs it must fail."""
import asyncio
import json
from types import SimpleNamespace

import httpx

from tpu.momo.canary import canary_hotswap
from tests.tpu_swarm.test_model_ingress_farms import NEW, NEW_NAME, TARS, commit_all, model_ingress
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
                poll=0.05, timeout=30.0, tag='t', out=None)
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


def test_canary_passes_on_a_hot_swapping_model_ingress(tmp_path, monkeypatch):
    async def run():
        async with model_ingress(tmp_path, monkeypatch) as (http, gateway, farm, events, cfg):
            names = await commit_all(http)
            await reserve(http, gateway, cfg)
            farm.generation_gate = asyncio.Event()             # groups stay in flight until the farms may finish
            through_ingress(monkeypatch, http)

            async def release():                               # the long groups end some time after the replace
                await until(lambda: NEW_NAME in gateway.versions, 20)
                await asyncio.sleep(.4)
                assert farm.replaced == [], 'no farm swaps while its groups run'
                farm.generation_gate.set()
            releaser = asyncio.create_task(release())
            out = await canary_hotswap.run(args_for(tmp_path))
            await releaser
            assert out['checks'] == dict(hot_swap_advertised=True, inflight_at_replace=True, phase_kept=True,
                                         long_groups_finished=True, old_name_refused=True, new_name_served=True,
                                         new_set_on_farms=True), out
            assert out['old_lora'] == names['s1'] and out['new_lora'] == NEW_NAME and out['target'] == 's1'
            assert out['old_name_request']['status'] == 409 and out['uploads'] == 1
            assert out['pause_seconds'] >= .4 and out['new_group_seconds'] >= out['pause_seconds'] - .2
            assert out['peer_group_seconds'] is not None and out['replace_seconds'] < out['pause_seconds']
            assert set(out['long_groups']) == {'s3', 's4'}
            assert len(farm.replaced) >= 1
            assert json.dumps(out)                             # the summary is plain JSON
    asyncio.run(run())


def test_canary_fails_when_the_long_groups_are_over_before_the_replace(tmp_path, monkeypatch):
    async def run():
        async with model_ingress(tmp_path, monkeypatch) as (http, gateway, farm, events, cfg):
            await commit_all(http)
            await reserve(http, gateway, cfg)
            through_ingress(monkeypatch, http)                 # no gate: the fake farms answer at once
            out = await canary_hotswap.run(args_for(tmp_path))
            assert out['checks']['inflight_at_replace'] is False, 'nothing was in flight: the run proves nothing'
            assert out['checks']['old_name_refused'] and out['checks']['new_name_served']
    asyncio.run(run())


def test_canary_refuses_an_ingress_without_hot_swap_and_main_exits_nonzero(tmp_path, monkeypatch, capsys):
    async def run():
        async with model_ingress(tmp_path, monkeypatch, max_loras=1) as (http, gateway, farm, events, cfg):
            through_ingress(monkeypatch, http)
            out = await canary_hotswap.run(args_for(tmp_path))
            assert out['checks'] == {'hot_swap_advertised': False} and 'adapter_hot_swap' in out['error']
            assert farm.uploads == []
    asyncio.run(run())
    # main(): JSON summary on stdout, exit code 1 on any failure (here: nothing listens on the url)
    a = args_for(tmp_path)
    argv = ['--ingress-url', 'http://127.0.0.1:9', '--replacement', a.replacement, '--out', str(tmp_path / 'o.json')]
    for x in a.adapter:
        argv += ['--adapter', x]
    assert canary_hotswap.main(argv) == 1
    printed = json.loads(capsys.readouterr().out)
    assert printed['passed'] is False and printed['failed_checks'] and 'error' in printed
    assert json.loads((tmp_path / 'o.json').read_text()) == printed
