"""parallel-v3 routing feedback stays within its budget when many cases fail.

A candidate that does not compile fails all 72 per-case requests with the same rustc error. aggregate_cases records one
case_errors entry per case; before the fix, feedback.observation copied all 72 (~17k chars) and raised 'science feedback
exceeded its diagnostic budget', which killed the candidate's whole rollout group. Checked against the real parallel-v3
pool regrade on 2026-12-10: 74/74 compile-error verdicts raised before, 0 after; all 120 valid verdicts unchanged.
"""
import json

from tpu.science.feedback import feedback_limit, observation
from tpu.science.routing_parallel import aggregate_cases
from tpu.science.routing_suite import manifest

COMPILE_ERROR = ('RuntimeError: isolated process exited 101:    Compiling router_core v0.1.0 (/work/rust/router_core)\n'
                 'error[E0308]: mismatched types\n    --> router_core/src/candidate.rs:1114:24\n     |\n'
                 '1114 | fn broken() -> usize { "not a number" }\n' + 'note: some long rustc context line\n' * 20)


def _failed(msgs):
    return [dict(correctness=0, reward=0.0, msg=m, metrics={}) for m in msgs]


def test_compile_error_on_every_case_fits_and_keeps_the_error():
    n = len(manifest()['cases'])
    result = aggregate_cases(_failed([COMPILE_ERROR] * n))
    assert result['correctness'] == 0 and len(result['metrics']['case_errors']) == n
    encoded = observation('routing', result)
    assert len(encoded) <= feedback_limit('routing')
    feedback = json.loads(encoded)
    assert 'error[E0308]: mismatched types' in feedback['message']            # the real compile error is shown
    assert feedback['metrics']['case_errors'] == {f'all {n} failed cases': COMPILE_ERROR[-240:]}
    assert feedback['metrics']['status_counts'] == {'failed': n}


def test_many_different_case_failures_fit_with_a_count():
    ids = [c['id'] for c in manifest()['cases']]
    # Distinct in their last 240 chars (feedback keeps the tail), so nothing collapses: the over-budget fallback trims.
    result = aggregate_cases(_failed(['TimeoutError: per-case deadline ' + 'x' * 260 + f' in case {i}' for i in ids]))
    encoded = observation('routing', result)
    assert len(encoded) <= feedback_limit('routing')
    errors = json.loads(encoded)['metrics']['case_errors']
    assert errors['more_failed_cases'] == len(ids) - 8 and len(errors) == 9
