"""12-11: a farm_only parallel-v3 qubit trainer that sets routing slots serves its routing pool like a farm."""

from tpu.swarm.ray_train.bootstrap import workload_resources
from tpu.swarm.ray_train.config import Config
from tpu.swarm.ray_train.grading_service import grading_node_ips

PROFILE = 'tpu/swarm/ray_train/profiles/qubit-pv3-gemma-s1.json'


def config_with(tmp_path, **grading):
    raw = Config.load(PROFILE).to_dict()
    raw['root'] = str(tmp_path)
    raw['grading'] = dict(raw['grading'], **grading)
    return Config.from_dict(raw)


def test_routing_trainer_with_slots_serves_its_pool(tmp_path):
    config = config_with(tmp_path)
    assert config.grading.farm_only and config.science_routing_evaluator == 'parallel-v3'
    assert config.trainer_serves_grading
    assert workload_resources(config, 0)['grading_routing'] == 40
    nodes = [dict(Alive=True, NodeManagerAddress='10.0.0.1', Resources={'grading_routing': 40.0, 'TPU': 4.0})]
    assert grading_node_ips(config.grading_families, nodes) == ['10.0.0.1']
    # Its own client still grades only on farms (no local slots).
    assert config.science_host_setup is None


def test_routing_trainer_without_explicit_slots_is_unchanged(tmp_path):
    raw = Config.load(PROFILE).to_dict()
    raw['root'] = str(tmp_path)
    raw['grading'] = dict(families={'routing': {}}, farm_transport=True, farm_only=True)
    config = Config.from_dict(raw)
    assert not config.trainer_serves_grading
    assert 'grading_routing' not in workload_resources(config, 0)
