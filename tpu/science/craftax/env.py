"""Craftax-Classic model-free learner (``TTD_ENV=craftax_learner``), client side.

The model writes a whole RL learner (CONFIG, init, actor_view, act, update; see prompt.md). The client checks the
source statically (contract.py, no jax), grades it on the ``craftax`` family (TPU farms; one child process per chip,
tpu.science.craftax.grade), and turns the farm's raw result into score, reward and the feedback block (feedback.py):

    score  = achievement success % (CRAFTAX_SCORE_METRIC=success, default) or episode return / 22 x 100 ('return')
    reward = clip(0.5 + (score - pooled seed-program score) / k, 0.01, 1); k = 20 at or above it, 50 below; failures 0

The gen-0 parent is the seed program (Dedieu et al. 2025 PPO + IMPALA-CNN + GRU, batch norm), graded once through
the same farm path. TTD_EVAL_BACKEND must be 'farm' (or 'hybrid'): there is no local grader.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading

from ttt_discover import Environment, State
from ttt_discover.environments.base_reward_evaluator import BaseRewardEvaluator

from . import feedback as F
from . import settings as S
from .contract import static_check

TTD_ENV = S.TTD_ENV
FAMILY = S.FAMILY
CONTRACT = S.CONTRACT
RETURN = ''


def base_prompt():
    text = S.PROMPT.read_text()
    for key, value in dict(SCORE_DEFINITION=F.METRIC_LABEL[S.SCORE_METRIC],
                           BASELINE_SCORE=f'{F.baseline_score():.1f}').items():
        text = text.replace('{' + key + '}', value)
    return text


def history_line(parent_value, grandparent_value):
    if parent_value is None:
        return ''
    if grandparent_value is None:
        return f'This program scored {parent_value:.1f}.'
    d = parent_value - grandparent_value
    return (f'This program scored {parent_value:.1f}; the program it was edited from scored {grandparent_value:.1f} '
            f'({d:+.1f}; an 8-seed difference under ~3 points is within noise).')


def render_prompt(code, feedback, parent_value, grandparent_value):
    text = base_prompt().replace('{PARENT_HISTORY}', history_line(parent_value, grandparent_value))
    # Code and feedback last, so their own braces are never treated as placeholders.
    return text.replace('{PARENT_FEEDBACK}', feedback.strip('\n')).replace('{PARENT_CODE}', code.strip('\n'))


def result_row(result, block, cache_key, hit=False):
    status = result.get('status')
    score = F.score_of(result)
    ok = status == 'ok' and score is not None
    reward = F.reward_of(score) if ok else 0.0
    contract = dict(reward=reward, status=status, score=score, metric=S.SCORE_METRIC,
                    baseline=F.baseline_score(), return_pct=result.get('return_pct'),
                    success_pct=result.get('success_pct'),
                    per_seed=dict(return_pct=result.get('return_pct_per_seed'),
                                  success_pct=result.get('success_pct_per_seed'), seeds=result.get('seeds'),
                                  pool=result.get('pool')),
                    achievements=result.get('achievements'), curve=result.get('curve_return_pct'),
                    phase=result.get('phase'), message=(result.get('message') or '')[:400],
                    timing=dict(compile_s=result.get('compile_s'), run_s=result.get('run_s'),
                                s_per_seed=result.get('s_per_seed'), peak_hbm_gib=result.get('peak_hbm_gib')),
                    resources=result.get('metrics') or {},
                    versions=dict(family=S.family_sha256(), contract=CONTRACT, harness=result.get('harness'),
                                  device_kind=result.get('device_kind'), jax=result.get('jax_version')),
                    cache=dict(key=cache_key, hit=hit))
    metrics = {'craftax/status': status or 'unknown', 'craftax/cache_hit': bool(hit),
               'craftax/feedback_chars': len(block),
               'craftax/contract_json': json.dumps(contract, separators=(',', ':'), default=float)}
    for key in ('grade_seconds', 'admission_wait_seconds'):
        if (result.get('metrics') or {}).get(key) is not None:
            metrics['craftax/' + key] = float(result['metrics'][key])
    if ok:
        metrics['craftax/score'] = float(score)
        metrics['craftax/return_pct'] = float(result['return_pct'])
        metrics['craftax/success_pct'] = float(result['success_pct'])
        if result.get('s_per_seed') is not None:
            metrics['craftax/s_per_seed'] = float(result['s_per_seed'])
    msg = (f'score {score:.2f} ({S.SCORE_METRIC}), reward {reward:.4f}' if ok
           else f"{status}: {(result.get('message') or '')[:400]}")
    return dict(reward=reward, correctness=1.0 if ok else 0.0, raw_score=float(score) if ok else 0.0, msg=msg,
                result_construction=[float(score)] if ok else None, stdout=block, metrics=metrics)


def cache_key(code, replica=None):
    """Per run (SKYRL_RUN_ID): runs on different grading tokens never collide on one request id (e.g. the seed
    program graded by every run at startup)."""
    from tpu.science.grading_transport import stable_request_id
    return stable_request_id(FAMILY, CONTRACT, S.family_sha256(), S.POOL, ','.join(map(str, S.SEEDS)),
                             hashlib.sha256(code.encode()).hexdigest(), replica or os.environ.get('SKYRL_RUN_ID', ''))


def grade_farm(code, request_id, label=''):
    """(farm result dict, cache hit) for one source on the craftax family."""
    from tpu.science.grading_transport import GradingRequest, GradingTransport
    transport = GradingTransport.instance()
    hit = request_id in transport.results
    n = len(S.SEEDS)
    request = GradingRequest(task=FAMILY, spec=dict(source=code, pool=S.POOL, seeds=list(S.SEEDS),
                                                    family_sha256=S.family_sha256(), label=label),
                             scope=dict(env=TTD_ENV, contract=CONTRACT), request_id=request_id,
                             admission_timeout_s=7200, time_cap_s=float(S.deadline_s(n) + S.GRADE_MARGIN_S))
    return transport.grade_sync(request), hit


def grade_code(code, grade=grade_farm):
    key = cache_key(code)
    _, rejected = static_check(code)
    if rejected:
        result = dict(status='invalid', phase='static', message=rejected)
        return result_row(result, F.static_block(rejected), key)
    result, hit = grade(code, key)
    return result_row(result, F.block(result), key, hit)


class CraftaxReward(BaseRewardEvaluator):
    def __init__(self, problem_type='', log_dir='', eval_timeout=None, num_cpus_per_task=1, eval_backend=None):
        backend = (eval_backend or os.environ.get('TTD_EVAL_BACKEND', 'farm')).lower()
        if backend not in ('farm', 'hybrid'):
            raise ValueError('Craftax grades only on its TPU farms (TTD_EVAL_BACKEND=farm)')

    def get_reward(self, code, state):
        return grade_code(code)


_SEED = {}
_SEED_LOCK = threading.Lock()


def seed_state_fields(grade=grade_farm):
    """The gen-0 parent: the seed program, graded once on the farm (cached for this process)."""
    with _SEED_LOCK:
        if not _SEED:
            code = S.SEED_PROGRAM.read_text()
            row = grade_code(code, grade)
            if not row['correctness']:
                raise RuntimeError(f"the seed program did not grade ok on the craftax farm: {row['msg']}")
            _SEED.update(code=code, value=row['raw_score'], construction=row['result_construction'],
                         observation=row['stdout'])
        return dict(_SEED)


class CraftaxEnv(Environment):
    reward_function = CraftaxReward
    state_type = State

    @classmethod
    def create_initial_state(cls, problem_type='', *, seed=None):
        fields = seed_state_fields()
        return State(timestep=-1, code=fields['code'], value=fields['value'], construction=fields['construction'],
                     observation=fields['observation'])

    def is_maximize(self):
        return True

    def _should_keep_code_separators(self):
        return False

    def _count_tokens(self, text):
        tokenizer = getattr(getattr(self, 'renderer', None), 'tokenizer', None)
        if tokenizer is not None:
            try:
                return len(tokenizer.encode(text))
            except Exception:
                pass
        return len(text) / 2.3

    def get_question(self):
        state = self.initial_state
        seed = seed_state_fields()
        parent = float(state.value) if state.value is not None else seed['value']
        grandparent = float(state.parent_values[0]) if getattr(state, 'parent_values', None) else None
        code = state.code or seed['code']
        feedback = state.observation or seed['observation']
        return render_prompt(code, feedback, parent, grandparent)

    def _build_metrics(self, outs, correct_format, message, parsed_code):
        metrics = super()._build_metrics(outs, correct_format, message, parsed_code)
        metrics.update({k: v for k, v in (outs.metrics or {}).items() if isinstance(v, (int, float, str, bool))})
        return metrics
