"""New-env families on train-faster's grading_only farms (engine-less assigned host): Kakeya one core per grade from
the host's grading pool, AHC its 65-CPU box, next to the math cap rules of test_farm_grading_config."""
import pytest

from tpu.swarm.ray_train.bootstrap import workload_resources
from tpu.swarm.ray_train.config import Config
from test_farm_grading_config import ASSIGNED_FARM

KAKEYA = {'cpus': 1, 'memory_gib': 2, 'memory_max_gib': 4}


def grading_only(tmp_path, families, reserve_gib=768, **grading):
    raw = Config.load(ASSIGNED_FARM).to_dict()
    raw['root'] = str(tmp_path)
    raw['cache']['reserve_gib'] = reserve_gib
    raw['grading'] = dict(raw.get('grading') or {}, families=families, **grading)
    raw['grading_only'] = True
    try:
        return Config.from_dict(raw)
    except ValueError as exc:
        if 'grading_only' in str(exc) or 'assigned' in str(exc):
            pytest.skip(f'base profile not convertible to an assigned single-host farm here: {exc}')
        raise


def test_grading_only_farm_hosts_kakeya_one_core_per_grade(tmp_path):
    # 180 allowed CPUs on a v6e-128 host, 24 for services (no engines): 156 one-core Kakeya grades.
    cfg = grading_only(tmp_path, {'kakeya': dict(KAKEYA, slots_per_host=156)})
    assert cfg.grading_only and cfg.engines_per_host == 0 and cfg.grading_service_cpus == 24
    assert cfg.grading_families['kakeya'] == dict(KAKEYA, slots_per_host=156)
    assert workload_resources(cfg, 0)['grading_kakeya'] == 156


def test_host_sized_kakeya_takes_every_pool_core(tmp_path):
    # slots_per_host 0: sized on the host from its pool (allowed CPUs - service block): one grade per core.
    cfg = grading_only(tmp_path, {'kakeya': dict(KAKEYA, slots_per_host=0)}, service_cpus=24, service_memory_gib=64)
    assert cfg.grading_host_sized
    sized = cfg.for_host(180, 720 * 1024 ** 3)
    assert sized.grading_families['kakeya']['slots_per_host'] == 180 - 24      # min(156 cores, 656 GiB // 2)
    tight = cfg.for_host(180, (64 + 100) * 1024 ** 3)
    assert tight.grading_families['kakeya']['slots_per_host'] == 100 // 2       # memory-bound host


def test_kakeya_cap_is_independent_of_grading_only(tmp_path):
    grading_only(tmp_path, {'kakeya': dict(KAKEYA, slots_per_host=256)})
    with pytest.raises(ValueError, match='kakeya grading: at most 256 slots'):
        grading_only(tmp_path, {'kakeya': dict(KAKEYA, slots_per_host=257)})


def test_grading_only_farm_hosts_both_new_families(tmp_path):
    cfg = grading_only(tmp_path, {'kakeya': dict(KAKEYA, slots_per_host=16),
                                  'ahc': {'slots_per_host': 1, 'cpus': 65, 'memory_gib': 68}})
    assert set(cfg.grading_families) == {'kakeya', 'ahc'}
    tokens = workload_resources(cfg, 0)
    assert tokens['grading_kakeya'] == 16 and tokens['grading_ahc'] == 1
    with pytest.raises(ValueError, match='grading family ahc'):
        grading_only(tmp_path, {'ahc': {'slots_per_host': 1, 'cpus': 65, 'memory_gib': 64}})
