"""JS v3: a Jane Street farm that also grades qubit routing pins its JS workers to whole service-block cores."""
from __future__ import annotations

from types import SimpleNamespace

from tpu.science import core_pool
from tpu.swarm.ray_train import bootstrap


def v6e_siblings(monkeypatch):
    sib = {c: {c % 90, c % 90 + 90} for c in range(180)}
    monkeypatch.setattr(core_pool, 'thread_siblings', lambda cpus, cpu_root=None: {c: sib[c] for c in cpus})
    return sib


def test_js_cpus_are_whole_service_cores_and_never_share_a_core_with_the_pool(monkeypatch):
    sib = v6e_siblings(monkeypatch)
    service, grading = list(range(106)), list(range(106, 180))
    cfg = SimpleNamespace(grading_families={'janestreet': {'slots_per_host': 4}, 'routing': {'slots_per_host': 64}})
    js = bootstrap.janestreet_cpus(cfg, dict(service=service, grading=grading))
    assert js == list(range(16)) + list(range(90, 106))
    assert all(not (sib[c] & set(js)) for c in grading)


def test_js_only_farm_or_no_pool_stays_unpinned(monkeypatch):
    v6e_siblings(monkeypatch)
    only = SimpleNamespace(grading_families={'janestreet': {'slots_per_host': 4}})
    assert bootstrap.janestreet_cpus(only, dict(service=list(range(24)), grading=list(range(24, 180)))) is None
    both = SimpleNamespace(grading_families={'janestreet': {}, 'routing': {}})
    assert bootstrap.janestreet_cpus(both, None) is None
    assert bootstrap.janestreet_cpus(both, dict(service=list(range(24)), grading=list(range(24, 180)))) is None  # no whole core
