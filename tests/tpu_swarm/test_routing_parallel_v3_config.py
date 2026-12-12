"""Routing parallel-v3 (one farm request per suite case) in the MOMO branch's Config: the qubit seed trainer profile
validates (adaptive PWC included), the client environment keeps SCIENCE_ROUTING_EVALUATOR=parallel-v3 (so a qubit MOMO
ingress needs no post-ready env patch), routing family defaults are one 1-CPU / 4-GiB box per case, and the guards
that came with parallel-v3 hold."""
import copy
import json
from pathlib import Path

import pytest

from tpu.swarm.ray_train import commands
from tpu.swarm.ray_train.config import Config

PROFILE = Path(__file__).resolve().parents[2] / 'tpu/swarm/ray_train/profiles/qubit-pv3-gemma-s1.json'


def raw():
    return json.loads(PROFILE.read_text())


def test_seed_profile_validates_with_adaptive_pwc():
    config = Config.load(PROFILE)
    assert config.science_routing_evaluator == 'parallel-v3'
    assert config.client_env['TTD_ADV_ESTIMATOR'] == 'piecewise_valid_entropic_centered_adaptive'


def test_client_environment_keeps_parallel_v3(tmp_path):
    env = commands.client_environment(Config.load(PROFILE), tmp_path, '10.0.0.1')
    assert env['SCIENCE_ROUTING_EVALUATOR'] == 'parallel-v3'
    assert env['TTD_ENV'] == 'science_routing' and env['TTD_EVAL_BACKEND'] == 'local'


def test_per_case_routing_family_defaults():
    d = raw()
    d['grading']['families']['routing'] = {'slots_per_host': 40}
    family = Config.from_dict(d).grading_families['routing']
    assert (family['cpus'], family['memory_gib']) == (1, 4)


def test_client_env_override_conflicting_with_profile_is_refused():
    d = raw()
    d['client_env']['SCIENCE_ROUTING_EVALUATOR'] = 'parallel-v2'
    with pytest.raises(ValueError, match='conflicts with profile'):
        Config.from_dict(d)


def test_parallel_v3_requires_farm_only_routing():
    d = raw()
    d['grading']['farm_only'] = False
    with pytest.raises(ValueError, match='farm_only routing'):
        Config.from_dict(d)


def test_unknown_evaluator_still_refused():
    d = copy.deepcopy(raw())
    d['science_routing_evaluator'] = 'parallel-v9'
    d['client_env']['SCIENCE_ROUTING_EVALUATOR'] = 'parallel-v9'
    with pytest.raises(ValueError, match='unknown routing evaluator'):
        Config.from_dict(d)
