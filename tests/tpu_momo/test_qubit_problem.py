"""MOMO problem 'qubit': routing env, routing preflight family, and the farm-grading guard."""
from tpu.momo import cli


def test_qubit_maps_to_routing_env():
    assert cli.PROBLEM_ENV['qubit'] == 'science_routing'
    assert cli.ENV_CLASSES['science_routing'] == ('tpu.science.training_env', 'RoutingTrainingEnv')
    assert cli.PREFLIGHT_FAMILY['qubit'] == 'routing'


def test_shared_identical_seed_states_load_once(tmp_path):
    import json
    from tpu.momo.pool import Pool, TreeSource
    seed = {'id': 'seed-1', 'code': 'x=1', 'value': 0.5}
    for t, extra in (('a', {'id': 'a1', 'code': 'a', 'value': 0.6, 'parents': [{'id': 'seed-1'}]}),
                     ('b', {'id': 'b1', 'code': 'b', 'value': 0.7, 'parents': [{'id': 'seed-1'}]})):
        (tmp_path / f'{t}.json').write_text(json.dumps({'states': [seed, extra], 'initial_states': [seed],
                                                        'puct_n': {'seed-1': 2}, 'puct_T': 2}))
    pool = Pool.from_trees([TreeSource(str(tmp_path / 'a.json'), 'ta', 'gemma'),
                            TreeSource(str(tmp_path / 'b.json'), 'tb', 'qwen')])
    assert sorted(s['id'] for s in pool.states) == ['a1', 'b1', 'seed-1']
    assert pool.tree['seed-1'] == 'ta' and pool.n['seed-1'] == 4


def test_shared_id_with_different_content_still_refused(tmp_path):
    import json, pytest
    from tpu.momo.pool import Pool, TreeSource
    (tmp_path / 'a.json').write_text(json.dumps({'states': [{'id': 's', 'code': 'x', 'value': 0.1}]}))
    (tmp_path / 'b.json').write_text(json.dumps({'states': [{'id': 's', 'code': 'y', 'value': 0.1}]}))
    with pytest.raises(ValueError):
        Pool.from_trees([TreeSource(str(tmp_path / 'a.json'), 'ta', 'gemma'),
                         TreeSource(str(tmp_path / 'b.json'), 'tb', 'qwen')])


def test_context_window_and_phase1_are_per_model():
    assert cli._per_model('CONTEXT_WINDOW') and cli._per_model('PHASE1_MAX_TOKENS')
    spec = {'models': {'gemma': {'kind': 'farm'}, 'qwen': {'kind': 'farm'}}, 'grading_model': 'gemma', 'problem': 'qubit'}
    base = {'TTD_ENV': 'science_routing', 'SKYRL_OPEN_GRADING': '1'}
    envs = {'gemma': dict(base, CONTEXT_WINDOW='24576', PHASE1_MAX_TOKENS='18432'),
            'qwen': dict(base, CONTEXT_WINDOW='28672', PHASE1_MAX_TOKENS='20480')}
    env, _, _ = cli.process_environment(spec, envs)
    assert 'CONTEXT_WINDOW' not in env and 'PHASE1_MAX_TOKENS' not in env
    m = cli.model_spec_from_env(dict(envs['qwen'], TTD_ENSEMBLE_MODELS='Qwen/x:qwen', NUM_CPUS_PER_TASK='4'), 'qwen')
    assert m.context_window == 28672 and m.phase1_max_tokens == 20480
