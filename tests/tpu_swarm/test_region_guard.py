"""Region guard: every gs:// path of a profile must be in the job's region (config.validate + bootstrap host check)."""
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tpu.swarm.ray_train import region_guard as G
from tpu.swarm.ray_train.config import Config

ROOT = Path(__file__).resolve().parents[2]
def _central2_v4_profile():
    """A us-central2-b v4-64 inference farm (the shape of the spot v4-64 1fl9 farms)."""
    raw = json.loads((ROOT / 'tpu/swarm/ray_train/profiles/agentfarm-gemma-central2-v464-v032-001.json').read_text())
    assert raw['zone'] == 'us-central2-b' and raw['accelerator'] == 'tpu-v4-64'
    return raw


def test_zone_and_location_parsing():
    assert G.zone_region('us-central2-b') == 'us-central2'
    assert G.zone_region('us-east5') == 'us-east5'
    with pytest.raises(ValueError):
        G.zone_region('')
    assert G.location_regions('US-EAST5') == ('us-east5',)
    assert G.location_regions('US') == ()                       # multi-region: never in-region
    assert G.location_regions('nam4') == ('us-central1', 'us-east1')
    assert G.location_regions('us-east5+us-central2') == ('us-central2', 'us-east5')


def test_violations_cover_unknown_multi_and_dual_regions():
    uris = ['gs://sk7524-tinker-tpu-us-east5/a', 'gs://sk7524-tinker-tpu-us-central2/b', 'gs://someone-else/c',
            'gs://multi/x', 'gs://dual/y']
    bad = dict(G.violations(uris, 'us-central2', {'gs://multi': 'US', 'dual': 'us-central2+us-east5'}))
    assert set(bad) == {'gs://sk7524-tinker-tpu-us-east5/a', 'gs://someone-else/c', 'gs://multi/x'}
    assert G.violations(['gs://dual/y'], 'us-central1', {'dual': 'nam4'}) == []


def test_every_sk7524_bucket_location_is_known():
    assert G.BUCKET_LOCATIONS['sk7524-tinker-tpu-us-central2'] == 'us-central2'
    assert all(G.location_regions(v) for v in G.BUCKET_LOCATIONS.values())


def test_janestreet_bucket_matches_the_family_settings():
    from tpu.science.janestreet import settings
    assert settings.BUCKET == G.JANESTREET_BUCKET


def test_central2_v4_profile_validates_in_region():
    Config.from_dict(_central2_v4_profile()).validate()


@pytest.mark.parametrize('path', ['bucket', 'base_bundle', 'cache.hf', 'cache.orbax', 'cache.inference_compile',
                                  'cache.trainer_compile', 'client_env.SOME_DATA'])
def test_1fl9_central2_profile_with_any_us_east5_path_is_refused(path):
    raw = _central2_v4_profile()
    east = 'gs://sk7524-tinker-tpu-us-east5/hf-cache-qwen35-9b'
    if path == 'bucket':
        raw['bucket'] = 'gs://sk7524-tinker-tpu-us-east5'
    elif path == 'base_bundle':
        raw['base_bundle'] = 'gs://sk7524-tinker-tpu-us-east5/code-bundles/x.tar.gz'
    elif path.startswith('cache.'):
        raw['cache'][path.split('.', 1)[1]] = east
    else:
        raw.setdefault('client_env', {})['SOME_DATA'] = east + '/data'
    raw['single_bucket'] = False   # the guard is on regardless of single_bucket
    with pytest.raises(ValueError, match='region guard'):
        Config.from_dict(raw).validate()


def test_uv_archive_override_and_janestreet_data_are_region_checked(monkeypatch):
    raw = _central2_v4_profile()
    cfg = Config.from_dict(raw)
    assert G.uv_archive(cfg.bucket, env={}) == 'gs://sk7524-tinker-tpu-us-central2/' + G.UV_ARCHIVE_NAME
    monkeypatch.setenv('SKYRL_UV_ARCHIVE', 'gs://sk7524-tinker-tpu-us-east5/tools/uv.tgz')
    with pytest.raises(ValueError, match='region guard'):
        cfg.validate()
    monkeypatch.delenv('SKYRL_UV_ARCHIVE')
    def js(seeded):
        return SimpleNamespace(to_dict=lambda: raw, run_gcs=cfg.run_gcs, bucket=cfg.bucket, region_seeded=seeded,
                               grading=SimpleNamespace(families={'janestreet': {}}))
    assert G.JANESTREET_BUCKET in Config.region_uris(js([]))
    assert G.JANESTREET_BUCKET not in Config.region_uris(js(['janestreet']))


def test_region_fields_absent_from_to_dict_at_defaults():
    raw = Config.from_dict(_central2_v4_profile()).to_dict()
    assert not {'bucket_locations', 'region_seeded', 'writeback_cap_per_hour'} & set(raw)


def _opener(zone):
    def opener(request, timeout):
        assert request.get_header('Metadata-flavor') == 'Google'
        return io.BytesIO(f'projects/1/zones/{zone}'.encode())
    return opener


def test_host_check_uses_gce_metadata_region():
    cfg = Config.from_dict(_central2_v4_profile())
    assert G.enforce_on_host(cfg, opener=_opener('us-central2-b')) == 'us-central2'
    with pytest.raises(SystemExit, match='this VM is in us-east5'):
        G.enforce_on_host(cfg, opener=_opener('us-east5-a'))


def test_host_check_refuses_unseeded_janestreet_outside_its_region(monkeypatch):
    cfg = Config.from_dict(dict(_central2_v4_profile(), region_seeded=['janestreet']))
    monkeypatch.setattr(G, 'janestreet_seed_missing', lambda: ['p1097'])
    with pytest.raises(SystemExit, match='not seeded'):
        G.enforce_on_host(cfg, opener=_opener('us-central2-b'))
    monkeypatch.setattr(G, 'janestreet_seed_missing', lambda: [])
    assert G.enforce_on_host(cfg, opener=_opener('us-central2-b')) == 'us-central2'


def test_metadata_region_off_gcp_is_none():
    def opener(request, timeout):
        raise OSError('no route')
    assert G.metadata_region(opener=opener) is None
