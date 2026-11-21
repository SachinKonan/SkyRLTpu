"""ibm8-proxy-v1 search suite: 8 designs, one CPU per case; the full-17 suite keeps its prompt and contract."""
import json

import pytest

from tpu.science import challenge_contract as cc
from tpu.science import placement_resources, placement_suite_guard, training_env

IBM8 = ('ibm02', 'ibm03', 'ibm06', 'ibm08', 'ibm12', 'ibm13', 'ibm15', 'ibm18')
ENV17 = dict(SCIENCE_PLACEMENT_BACKEND='cpu', SCIENCE_PLACEMENT_HELPER='fast_proxy_v1',
             SCIENCE_PLACEMENT_RUNTIME='cpu300-4g-v1')
ENV8 = dict(ENV17, SCIENCE_PLACEMENT_SUITE='ibm8-proxy-v1', SCIENCE_PLACEMENT_CPUS_PER_CASE='1')


def row(case, cost=1.0, ok=True):
    return dict(correctness=1 if ok else 0, msg='Valid' if ok else 'illegal',
                metrics=dict(case=case, proxy_cost=cost, overlap_count=0))


def test_suites():
    assert cc.SUITES['ibm8-proxy-v1'] == IBM8 and set(IBM8) < set(cc.CASES) and len(cc.CASES) == 17
    assert cc.suite_cases({}) == cc.CASES and cc.suite_cases(ENV8) == IBM8
    with pytest.raises(ValueError):
        cc.suite_name({'SCIENCE_PLACEMENT_SUITE': 'ibm4'})


def test_aggregate_uses_the_active_suite():
    good = cc.aggregate([row(c, 0.5 + i / 10) for i, c in enumerate(IBM8)], suite='ibm8-proxy-v1')
    assert good['correctness'] == 1 and good['metrics']['benchmark_suite'] == 'ibm8-proxy-v1'
    assert good['metrics']['mean_proxy_cost'] == pytest.approx(sum(0.5 + i / 10 for i in range(8)) / 8)
    assert good['reward'] == pytest.approx(1 / (1 + good['metrics']['mean_proxy_cost']))
    # all 17 rows are not an ibm8 result, 8 rows are not an ibm17 result, one illegal case zeroes the program
    assert cc.aggregate([row(c) for c in cc.CASES], suite='ibm8-proxy-v1')['reward'] == 0
    assert cc.aggregate([row(c) for c in IBM8], suite='ibm17-proxy-v1')['reward'] == 0
    assert cc.aggregate([row(c, ok=c != 'ibm12') for c in IBM8], suite='ibm8-proxy-v1')['reward'] == 0
    full = cc.aggregate([row(c) for c in cc.CASES], suite='ibm17-proxy-v1')
    assert full['correctness'] == 1 and full['metrics']['required_case_count'] == 17


def test_prompt_names_the_suite_and_the_cpu_count():
    full = training_env.task_prompt('placement', environment=ENV17)
    assert 'ALL 17 IBM cases: ' + ', '.join(cc.CASES) in full and 'with 4 logical CPU cores' in full
    assert 'All 17 cases are required.' in full
    small = training_env.task_prompt('placement', environment=ENV8)
    assert 'Benchmark scope: ibm8-proxy-v1. Every submission is evaluated on ALL 8 IBM cases: ' + ', '.join(IBM8) in small
    head = small.split('Starting implementation')[0].replace('SciPy 1.17.1', '')
    assert 'All 8 cases are required.' in small and '17' not in head and 'ibm01' not in head
    assert 'with 1 logical CPU core ' in small and 'four threads' not in small and 'four-core' not in small
    assert 'capped at one thread' in small
    # only the suite line, the case count and the CPU wording differ
    assert len(small.splitlines()) == len(full.splitlines())
    with pytest.raises(ValueError):
        training_env.task_prompt('placement', environment=dict(ENV8, TTD_CIRCUIT_PROMPT='v2'))


def test_one_cpu_contract_and_restore_guard(monkeypatch):
    c = placement_resources.contract(144, cpus=1, memory_gib=4)
    assert c['cpus'] == 1 and c['slots'] == 144
    placement_resources.validate(c)
    with pytest.raises(ValueError):
        placement_resources.contract(8, cpus=3)
    state = lambda cases, suite: dict(code='x', observation=json.dumps(dict(metrics=dict(
        benchmark_suite=suite, case_count=len(cases), cases=[dict(case=k, valid=True, overlap_count=0) for k in cases]))))
    monkeypatch.setenv('SCIENCE_PLACEMENT_SUITE', 'ibm8-proxy-v1')
    placement_suite_guard.validate_state(state(IBM8, 'ibm8-proxy-v1'))
    with pytest.raises(ValueError):
        placement_suite_guard.validate_state(state(cc.CASES, 'ibm17-proxy-v1'))
    monkeypatch.delenv('SCIENCE_PLACEMENT_SUITE')
    placement_suite_guard.validate_state(state(cc.CASES, 'ibm17-proxy-v1'))
    with pytest.raises(ValueError):
        placement_suite_guard.validate_state(state(IBM8, 'ibm8-proxy-v1'))
