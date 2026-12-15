"""Self-optimization candidate hook: the PUCT baseline candidate picks what the stock sampler picks; a broken
candidate falls back to PUCT; suffixes reach the prompt and are capped."""
import os
import random
from pathlib import Path

import pytest

pytest.importorskip('networkx')
from ttt_discover.tinker_utils.sampler import PUCTSampler
from ttt_discover.tinker_utils.state import State

from tpu.swarm.ray_train import selfopt_policy as sp

BASELINE = Path(sp.__file__).parent / 'selfopt_candidates' / 'puct_baseline.py'


class Env:
    state_type = State

    @classmethod
    def create_initial_state(cls, problem_type=''):
        return State(timestep=-1, code='seed', value=-1.0, construction=[])


def grown(tmp_path, steps=5, width=6):
    sampler = PUCTSampler(str(tmp_path / 'puct_sampler.json'), Env, batch_size=width)
    rng = random.Random(0)
    for step in range(steps):
        parents = sampler.sample_states(width)
        children, used = [], []
        for parent in parents:
            for k in range(3):
                children.append(State(timestep=step, code=f'{step}-{parent.id}-{k}', value=parent.value + rng.uniform(-.1, .2), construction=[]))
                used.append(parent)
        sampler.update_states(children, used, step=step + 1)
    return sampler


def payload(sampler):
    return sp.tree_payload(sampler._states, {s.id for s in sampler._initial_states}, sampler._n, sampler._m, sampler._T,
                           sampler._current_step)


def test_baseline_candidate_matches_stock_puct(tmp_path):
    sampler = grown(tmp_path)
    stock = [s.id for s in sampler.sample_states(6)]
    result, error = sp.call_candidate(str(BASELINE), payload(sampler), 6)
    assert error == '' and result['ids'] == stock
    assert 'top 12 states' in sp.summarize(sp.build_graph(payload(sampler)))


def test_policy_sample_sets_suffix_and_caps_it(tmp_path, monkeypatch):
    sampler = grown(tmp_path)
    candidate = tmp_path / 'cand.py'
    candidate.write_text("def get_states(G, n):\n    best = max(G.nodes, key=lambda i: G.nodes[i]['value'])\n"
                         "    return [best] * n\n\ndef get_suffix(G, i):\n    return 'x' * 5000\n")
    monkeypatch.setenv('SELFOPT_POLICY', str(candidate))
    monkeypatch.setenv('SELFOPT_SUFFIX_CHARS', '50')
    picked = sp.policy_sample(sampler, 4)
    best = max(sampler._states, key=lambda s: s.value)
    assert [s.id for s in picked] == [best.id] * 4
    assert sp.with_suffix('prompt', best.id) == 'prompt\n\n' + 'x' * 50
    assert sp.with_suffix('prompt', 'other') == 'prompt'


@pytest.mark.parametrize('source,needle', [
    ("def get_states(G, n):\n    return ['nope'] * n\n", 'ids of graph nodes'),
    ("def get_states(G, n):\n    raise RuntimeError('boom')\n", 'boom'),
    ("import time\ndef get_states(G, n):\n    time.sleep(30)\n", 'timeout'),
])
def test_broken_candidate_fails_and_sampler_falls_back(tmp_path, monkeypatch, source, needle):
    sampler = grown(tmp_path)
    candidate = tmp_path / 'cand.py'
    candidate.write_text(source)
    monkeypatch.setenv('SELFOPT_POLICY', str(candidate))
    monkeypatch.setenv('SELFOPT_POLICY_TIMEOUT_S', '3')
    log = tmp_path / 'policy.jsonl'
    monkeypatch.setenv('SELFOPT_POLICY_LOG', str(log))
    assert sp.policy_sample(sampler, 4) is None
    assert needle in log.read_text() and '"ok": false' in log.read_text()
