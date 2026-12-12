"""MOMO problem 'qubit': routing env, routing preflight family, and the farm-grading guard."""
from tpu.momo import cli


def test_qubit_maps_to_routing_env():
    assert cli.PROBLEM_ENV['qubit'] == 'science_routing'
    assert cli.ENV_CLASSES['science_routing'] == ('tpu.science.training_env', 'RoutingTrainingEnv')
    assert cli.PREFLIGHT_FAMILY['qubit'] == 'routing'
