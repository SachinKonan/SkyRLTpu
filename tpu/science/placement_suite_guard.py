"""Reject cached rewards from another suite when restoring a run: every state must have been graded on the run's
active suite (SCIENCE_PLACEMENT_SUITE; the full IBM17 unless a search suite is chosen)."""
import json
from pathlib import Path
from .challenge_contract import suite_cases, suite_name


def validate_state(state):
    if not state.get('code'):
        return
    SUITE, CASES = suite_name(), suite_cases()
    try:
        feedback = json.loads(state['observation'])
        metrics = feedback['metrics']
        cases = metrics['cases']
        if (metrics.get('benchmark_suite') != SUITE or metrics.get('case_count') != len(CASES)
                or len(cases) != len(CASES) or {r['case'] for r in cases} != set(CASES)
                or any(r.get('valid') is not True or r.get('overlap_count') != 0 for r in cases)):
            raise ValueError('incomplete suite')
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f'Circuit state was not graded on all {len(CASES)} cases of {SUITE}; regrade the pool in a new run before resuming') from exc


def validate_restored_pools(directory):
    directory = Path(directory)
    paths = sorted(directory.glob('puct_sampler_step_*.json'))
    if not paths:
        paths = list(directory.glob('puct_sampler.json'))
    if paths:
        data = json.loads(paths[-1].read_text())
        for state in data.get('states', []) + data.get('initial_states', []):
            validate_state(state)
    return paths[-1] if paths else None
