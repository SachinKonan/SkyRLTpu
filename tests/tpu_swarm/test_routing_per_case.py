"""parallel-v3 routing: one grading request per suite case. No cloud, TPU allocation, or candidate execution."""
import asyncio
import json
import os
from unittest.mock import patch
import pytest
from tpu.science import routing_resources as resources
from tpu.science.rewards import FLOOR, invalid, valid
from tpu.science.routing_parallel import aggregate, aggregate_cases
from tpu.science.routing_suite import manifest
from tpu.swarm.ray_train.config import Config

V3 = {'SCIENCE_ROUTING_EVALUATOR': 'parallel-v3'}
# grader_sha256 of tpu/science at 278c595e, the last parallel-v2-only tree (the farm bundle lineage).
V2_GRADER_SHA256 = '019230d7650e247afab47358b3205033d431ef9f11d85c6e076e3dacba308813'
NAMES = [c['id'] for c in manifest()['cases']]


def case_result(spec, swaps=5):
    """What routing_parallel.evaluate_case returns for one verified case."""
    row = dict(case=spec['id'], swaps=swaps, added_cnots=3 * swaps, baseline_added_cnots=spec['original_cnot_added'],
               weight=spec['weight'])
    return valid(FLOOR, dict(cases=[row], case_count=1, build_seconds=10., prepare_seconds=1., solve_seconds=2.,
                             verify_seconds=.5, total_seconds=14. + swaps, process_cpu_seconds=20.))


def suite_results():
    return [case_result(spec, swaps=index % 7) for index, spec in enumerate(manifest()['cases'])]


def test_contract_is_a_new_version_and_both_validate():
    v2, v3 = resources.contract(), resources.case_contract()
    assert v2['version'] == 'parallel-v2' and (v2['layout_trials'], v2['routing_trials']) == (20, 20)
    assert v3['version'] == 'parallel-v3' and (v3['layout_trials'], v3['routing_trials']) == (4, 4)
    assert (v3['program_cpus'], v3['program_memory_gib']) == (1, 4) and v3['candidate_seconds'] < v3['outer_seconds']
    for value in (v2, v3):
        resources.validate_request(value)
    with pytest.raises(ValueError):
        resources.validate_request(dict(v3, layout_trials=20))
    assert resources.selected('parallel-v2') == v2 and resources.selected('parallel-v3') == v3
    assert resources.selected('serial-v1') is None and resources.selected(None) is None
    assert resources.per_case(v3) and not resources.per_case(v2) and not resources.per_case(None)


def test_grader_hash_differs_from_parallel_v2():
    from tpu.swarm.ray_train.grading_service import grader_sha256
    assert grader_sha256() != V2_GRADER_SHA256


def test_one_request_per_case_in_manifest_order():
    from tpu.science import training_env as e
    with patch.dict(os.environ, {**V3, 'SKYRL_GRADING_JOURNAL': '/tmp/journal', 'SKYRL_RUN_ID': 'run'}):
        requests = e.transport_requests('routing', 'source', 1200)
        again = e.transport_requests('routing', 'source', 1200)
        other = e.transport_requests('routing', 'other source', 1200)
    assert [r.spec['case'] for r in requests] == NAMES and len(requests) == 72
    contract = resources.case_contract()
    for request in requests:
        assert request.task == 'routing' and request.time_cap_s == contract['outer_seconds']
        assert request.admission_timeout_s == 1200 - contract['outer_seconds'] - 30
        assert request.spec == dict(source='source', routing_suite='full', resource_contract=contract,
                                    slots_per_host=2, case=request.spec['case'])
    # Stable per case: a restarted client finds every case grade in its journal.
    ids = [r.request_id for r in requests]
    assert len(set(ids)) == 72 and ids == [r.request_id for r in again]
    assert not set(ids) & {r.request_id for r in other}


def test_parallel_v2_still_sends_one_whole_suite_request():
    from tpu.science import training_env as e
    with patch.dict(os.environ, {'SCIENCE_ROUTING_EVALUATOR': 'parallel-v2'}):
        requests = e.transport_requests('routing', 'source', 7200)
    assert len(requests) == 1 and requests[0].time_cap_s is None and requests[0].admission_timeout_s == 7200 - 2100 - 30
    assert requests[0].spec == dict(source='source', routing_suite='full', resource_contract=resources.contract(),
                                    slots_per_host=2)


def test_aggregation_equals_parallel_v2_aggregate():
    results = suite_results()
    old = aggregate(NAMES, dict(zip(NAMES, suite_results())))
    new = aggregate_cases(results)
    assert {k: new[k] for k in ('reward', 'raw_score', 'correctness', 'msg')} == \
           {k: old[k] for k in ('reward', 'raw_score', 'correctness', 'msg')}
    assert new['correctness'] == 1 and new['reward'] > FLOOR
    for key, value in old['metrics'].items():
        assert new['metrics'][key] == value
    m = new['metrics']
    assert m['case_count'] == 72 and m['routing_suite'] == 'full' and m['resource_contract'] == resources.case_contract()
    assert (m['layout_trials'], m['routing_trials']) == (4, 4)
    assert m['total_seconds'] == 20. and m['build_seconds'] == 720. and m['process_cpu_seconds'] == 1440.


def test_any_failed_case_invalidates_the_candidate():
    from tpu.science.feedback import observation
    results = suite_results()
    results[40] = invalid('TimeoutError: shared routing evaluation deadline exhausted')
    results[41] = invalid('ValueError: ' + NAMES[41] + ': routing failed')
    result = aggregate_cases(results)
    assert (result['reward'], result['raw_score'], result['correctness']) == (0., 0., 0.)
    assert result['msg'] == NAMES[40] + ': TimeoutError: shared routing evaluation deadline exhausted'
    m = result['metrics']
    assert m['failure_phase'] == 'candidate' and not m['suite_complete']
    assert (m['case_count'], m['completed_cases'], m['required_case_count']) == (70, 70, 72)
    statuses = {row['case']: row['status'] for row in m['case_statuses']}
    assert statuses[NAMES[40]] == 'deadline_unfinished' and statuses[NAMES[41]] == 'failed'
    assert list(statuses) == NAMES and sum(s == 'passed' for s in statuses.values()) == 70
    assert set(m['case_errors']) == {NAMES[40], NAMES[41]}
    # The model sees the same per-case table as after a parallel-v2 failure.
    feedback = json.loads(observation('routing', result))
    assert feedback['metrics']['status_counts'] == dict(passed=70, deadline_unfinished=1, failed=1)


def test_compile_error_is_reported_once_as_in_parallel_v2():
    error = 'RuntimeError: isolated process exited 101: error[E0308]: mismatched types'
    result = aggregate_cases([invalid(error) for _ in NAMES])
    assert result['correctness'] == 0 and result['reward'] == 0 and result['msg'] == error
    assert result['metrics']['completed_cases'] == 0


def test_incomplete_or_unverified_case_sets_are_not_scored():
    results = suite_results()
    with pytest.raises(ValueError):
        aggregate_cases(results[:-1])
    results[3]['metrics']['cases'][0]['case'] = NAMES[4]  # a valid result for another case
    with pytest.raises(ValueError):
        aggregate_cases(results)


def test_transport_evaluation_aggregates_the_case_results():
    from concurrent.futures import Future
    from tpu.science import training_env as e
    from tpu.science.grading_transport import GradingTransport
    specs = {spec['id']: spec for spec in manifest()['cases']}
    submitted = []

    class Transport:
        def submit(self, request):
            submitted.append(request)
            future = Future()
            future.set_result(case_result(specs[request.spec['case']], swaps=3))
            return future

    with patch.dict(os.environ, V3), patch.object(GradingTransport, 'instance', return_value=Transport()):
        result = asyncio.run(e.evaluate_via_transport('routing', 'source', 1200))
    assert len(submitted) == 72 and result['correctness'] == 1 and result['metrics']['case_count'] == 72
    assert result['reward'] == aggregate(NAMES, {n: case_result(specs[n], swaps=3) for n in NAMES})['reward']


def test_grader_task_requires_a_case_exactly_for_parallel_v3(tmp_path):
    from tpu.science.ray_cpu import grade
    run = grade._function
    for contract, case in ((resources.case_contract(), None), (resources.contract(), NAMES[0]),
                           (resources.case_contract(), 'unknown_case')):
        with pytest.raises(ValueError, match='routing case'):
            run('routing', 'source', str(tmp_path), resource_contract=contract, case=case)


def test_farm_validates_and_dispatches_the_case(tmp_path):
    from tpu.swarm.ray_train.grading_service import GradingService
    cfg = Config.load('tpu/swarm/ray_train/profiles/farm10-qwen-1-20260921-10step-deployment.json').to_dict()
    cfg['root'] = str(tmp_path)
    cfg['cache']['reserve_gib'] = 256
    cfg['grading'] = {'families': {'routing': {'slots_per_host': 40, 'cpus': 1, 'memory_gib': 4}}}

    async def run():
        service = GradingService(Config.from_dict(cfg), ['10.0.0.1'], warmup=False)
        try:
            body = dict(source='source', routing_suite='full', resource_contract=resources.case_contract(), slots_per_host=2)
            spec = service.validate(dict(request_id='a' * 32, task='routing', spec=dict(body, case=NAMES[0])))
            assert spec['case'] == NAMES[0] and spec['resource_contract'] == resources.case_contract()
            assert 'case' not in service.validate(dict(request_id='b' * 32, task='routing', spec=body))
            with pytest.raises(ValueError, match='case'):
                service.validate(dict(request_id='c' * 32, task='routing', spec=dict(body, case='../x')))
            with patch('tpu.science.ray_cpu.grade') as grade:
                service.dispatch('routing', spec)
            assert grade.options.call_args.kwargs['num_cpus'] == 1
            assert grade.options.call_args.kwargs['memory'] == 4 * 1024 ** 3
            assert grade.options.return_value.remote.call_args.kwargs['case'] == NAMES[0]
        finally:
            await service.close()
    asyncio.run(run())


def test_prompt_states_the_per_case_contract():
    from tpu.science.training_env import task_prompt
    seconds = resources.case_contract()['candidate_seconds']
    for starter in (True, False):
        prompt = task_prompt('routing', include_starter=starter, environment=V3)
        assert '4 layout variants and 4 routing trials' in prompt and '1 vCPU and 4 GiB' in prompt
        assert prompt.count(f'its own {seconds:,}-second') == 2 and '13,470' in prompt
        assert '1,900' not in prompt and '20 layout' not in prompt and '1800 seconds' not in prompt
    v2 = task_prompt('routing', environment={'SCIENCE_ROUTING_EVALUATOR': 'parallel-v2'})
    assert 'one shared 1,900-second budget' in v2 and '20 layout variants and 20 routing trials' in v2


def test_profile_selects_parallel_v3_on_farms_only():
    raw = Config.load('tpu/swarm/ray_train/profiles/tvg-circuit-gemma-train-s1.json').to_dict()
    raw['client_env'] = {k: v for k, v in raw['client_env'].items() if 'PLACEMENT' not in k and 'CIRCUIT' not in k}
    raw['client_env'].update(TTD_ENV='science_routing', EVAL_TIMEOUT='1800')
    raw.update(science_routing_evaluator='parallel-v3', science_placement_backend='tpu',
               science_placement_runtime='legacy', science_placement_slots_per_host=2,
               science_placement_cpus_per_case=4, science_placement_memory_gib=4)
    raw['grading'] = dict(raw['grading'], families={'routing': {}}, farm_transport=True, farm_only=True)
    config = Config.from_dict(raw)
    config.validate()
    assert config.grading_families['routing']['cpus'] == 1 and config.grading_families['routing']['memory_gib'] == 4
    assert config.science_host_setup is None  # no whole-suite reference grade on the trainer host
    for change in (dict(grading=dict(raw['grading'], farm_only=False)),
                   dict(client_env=dict(raw['client_env'], EVAL_TIMEOUT='300')),
                   dict(client_env=dict(raw['client_env'], SCIENCE_ROUTING_SUITE='q20'))):
        with pytest.raises(ValueError):
            Config.from_dict(dict(raw, **change)).validate()
