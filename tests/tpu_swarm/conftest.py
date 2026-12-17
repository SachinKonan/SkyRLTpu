"""tests/tpu_swarm fixtures.

Region guard (tpu/swarm/ray_train/region_guard.py, Config._validate_regions, which Config.validate() runs last): tests
here build configs from synthetic buckets (gs://test, gs://b, ...) or from historical Sept-Oct 2026 campaign profiles
that really did read across regions (e.g. us-central1 v6e-32 jobs with us-central2 model caches). Both are exactly
what the guard now refuses. So for TESTS ONLY, the guard is switched off in every module except the ones that test
it (REGION_GUARD_MODULES). Production code has no bypass.
"""
import pytest

REGION_GUARD_MODULES = {'test_region_guard'}


@pytest.fixture(autouse=True)
def _region_guard_only_where_tested(request, monkeypatch):
    if request.module.__name__.rsplit('.', 1)[-1] not in REGION_GUARD_MODULES:
        from tpu.swarm.ray_train.config import Config
        monkeypatch.setattr(Config, '_validate_regions', lambda self: None)
    yield
