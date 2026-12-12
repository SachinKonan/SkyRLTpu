"""JS v3: a Jane Street farm that also grades qubit routing gives routing whole cores and JS every other core."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from tpu.science import core_pool
from tpu.swarm.ray_train import bootstrap

V6E = list(range(180))


@pytest.fixture
def sib(monkeypatch):
    sib = {c: {c % 90, c % 90 + 90} for c in V6E}
    monkeypatch.setattr(core_pool, 'thread_siblings', lambda cpus, cpu_root=None: {c: sib[c] for c in cpus})
    monkeypatch.setattr(bootstrap.os, 'sched_getaffinity', lambda pid: set(V6E))
    return sib


def cfg(**families):
    return SimpleNamespace(grading_only=True, grading_families=families)


def test_split_routing_whole_high_cores_js_the_rest(sib):
    js, pool = bootstrap.janestreet_cohost_split(cfg(janestreet={'slots_per_host': 4},
                                                     routing={'slots_per_host': 64, 'cpus': 1}), V6E)
    assert pool == list(range(58, 90)) + list(range(148, 180)) and len(pool) == 64
    assert js == list(range(58)) + list(range(90, 148)) and len(js) == 116
    assert all(not (sib[c] & set(js)) for c in pool)                  # no core shared
    assert bootstrap.janestreet_cpus(cfg(janestreet={}, routing={'slots_per_host': 64, 'cpus': 1}),
                                     dict(grading=pool, service=[0])) == js


def test_pool_install_with_the_split_affinity_gives_exactly_the_pool(sib, tmp_path):
    js, pool = bootstrap.janestreet_cohost_split(cfg(janestreet={'slots_per_host': 4},
                                                     routing={'slots_per_host': 64, 'cpus': 1}), V6E)
    grading, service, _ = core_pool.layout(1, affinity={js[0], *pool}, topology_root=str(tmp_path), minimum=1)
    assert grading == pool and service == [0]


def test_js_only_farm_or_too_many_slots(sib):
    assert bootstrap.janestreet_cohost_split(cfg(janestreet={'slots_per_host': 4}), V6E) is None
    assert bootstrap.janestreet_cpus(cfg(janestreet={'slots_per_host': 4}), dict(grading=[1], service=[0])) is None
    assert bootstrap.janestreet_cpus(cfg(janestreet={}, routing={'slots_per_host': 64, 'cpus': 1}), None) is None
    with pytest.raises(SystemExit):
        bootstrap.janestreet_cohost_split(cfg(janestreet={}, routing={'slots_per_host': 180, 'cpus': 1}), V6E)
