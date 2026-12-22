"""ZAPBench whole-brain forecasting (``TTD_ENV=zapbench_forecast``), client side.

The model writes a whole forecaster (forecast(), see prompt.md). The client checks the source statically
(contract.py, no jax), grades it on the ``zapbench`` family (TPU v6e farms; one child process per chip,
tpu.science.zapbench.grade), and turns the farm's raw result into value, reward and the feedback block (feedback.py):

    score  = frame-32 MAE on the search block (lower is better); the tree value is -score (higher is better)
    reward = clip(0.5 + (seed-program MAE - score) / 0.008, 0.01, 1); failures and implausibly low scores 0

The gen-0 parent is the seed program (SimpleTES's init program, JAX port), graded once through the same farm path.
Leak check: every new best program of this client process is re-graded once with its windows predicted in isolation
(mode 'isolated'); the outcome goes to ZAPBENCH_LEAKCHECK_LOG (JSONL) for the operators, it does not change rewards.
TTD_EVAL_BACKEND must be 'farm' (or 'hybrid'): there is no local grader.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time

from ttt_discover import Environment, State
from ttt_discover.environments.base_reward_evaluator import BaseRewardEvaluator

from . import feedback as F
from . import settings as S
from .contract import static_check

TTD_ENV = S.TTD_ENV
FAMILY = S.FAMILY
CONTRACT = S.CONTRACT
LEAK_MARGIN = 2 * F.NOISE_H32      # a re-grade in isolation worse than this (mean per window) flags a leak


def base_prompt():
    return S.PROMPT.read_text().replace('{BASELINE_SCORE}', f'{F.baseline_score():.4f}')


def history_line(parent_value, grandparent_value):
    """Values are tree values (-MAE)."""
    if parent_value is None:
        return ''
    p = -parent_value
    if grandparent_value is None:
        return f'This program scored frame-32 MAE {p:.5f}.'
    g = -grandparent_value
    return (f'This program scored frame-32 MAE {p:.5f}; the program it was edited from scored {g:.5f} '
            f'({p - g:+.5f}; a difference under ~{2 * F.NOISE_H32:.4f} is within seed noise).')


def render_prompt(code, feedback, parent_value, grandparent_value):
    text = base_prompt().replace('{PARENT_HISTORY}', history_line(parent_value, grandparent_value))
    # Code and feedback last, so their own braces are never treated as placeholders.
    return text.replace('{PARENT_FEEDBACK}', feedback.strip('\n')).replace('{PARENT_CODE}', code.strip('\n'))


def result_row(result, block, cache_key, hit=False):
    status = result.get('status')
    score = F.score_of(result)
    ok = status == 'ok' and score is not None and not F.implausible(score) and not F.leak_flag(result)
    reward = F.reward_of(score) if ok else 0.0
    contract = dict(reward=reward, status=status, score=score, metric='mae_h32', baseline=F.baseline_score(),
                    implausible=F.implausible(score), head_tail_ratio=result.get('head_tail_ratio'),
                    leak_flag=F.leak_flag(result),
                    mae={f'h{s}': result.get(f'mae_h{s}') for s in S.REPORT_STEPS},
                    mae_h32_per_cond=result.get('mae_h32_per_cond'), phase=result.get('phase'),
                    message=(result.get('message') or '')[:400], program_info=result.get('program_info'),
                    timing=dict(forecast_s=result.get('forecast_s'), compile_s=result.get('compile_s'),
                                wall_s=result.get('wall_s')),
                    resources=result.get('metrics') or {},
                    versions=dict(family=S.family_sha256(), contract=CONTRACT, harness=result.get('harness'),
                                  device_kind=result.get('device_kind'), jax=result.get('jax_version')),
                    cache=dict(key=cache_key, hit=hit))
    metrics = {'zapbench/status': status or 'unknown', 'zapbench/cache_hit': bool(hit),
               'zapbench/feedback_chars': len(block), 'zapbench/implausible': bool(F.implausible(score)),
               'zapbench/device_kind': str(result.get('device_kind') or ''),
               'zapbench/host': str((result.get('metrics') or {}).get('host') or ''),
               'zapbench/contract_json': json.dumps(contract, separators=(',', ':'), default=float)}
    for key in ('grade_seconds', 'admission_wait_seconds'):
        if (result.get('metrics') or {}).get(key) is not None:
            metrics['zapbench/' + key] = float(result['metrics'][key])
    if ok:
        metrics['zapbench/mae_h32'] = float(score)
        for s in S.REPORT_STEPS:
            if result.get(f'mae_h{s}') is not None:
                metrics[f'zapbench/mae_h{s}'] = float(result[f'mae_h{s}'])
        if result.get('forecast_s') is not None:
            metrics['zapbench/forecast_s'] = float(result['forecast_s'])
    msg = (f'frame-32 MAE {score:.5f}, reward {reward:.4f}' if ok
           else f"{status}: {(result.get('message') or '')[:400]}" if status != 'ok'
           else f'implausible frame-32 MAE {score}: reward 0')
    value = -float(score) if ok else 0.0
    return dict(reward=reward, correctness=1.0 if ok else 0.0, raw_score=value, msg=msg,
                result_construction=[value] if ok else None, stdout=block, metrics=metrics)


def cache_key(code, mode='search', replica=None):
    """Per run (SKYRL_RUN_ID): runs on different grading tokens never collide on one request id."""
    from tpu.science.grading_transport import stable_request_id
    return stable_request_id(FAMILY, CONTRACT, S.family_sha256(), mode, str(S.SEED),
                             hashlib.sha256(code.encode()).hexdigest(), replica or os.environ.get('SKYRL_RUN_ID', ''))


def grade_farm(code, request_id, label='', mode='search'):
    """(farm result dict, cache hit) for one source on the zapbench family."""
    from tpu.science.grading_transport import GradingRequest, GradingTransport
    transport = GradingTransport.instance()
    hit = request_id in transport.results
    request = GradingRequest(task=FAMILY, spec=dict(source=code, mode=mode, family_sha256=S.family_sha256(),
                                                    label=label),
                             scope=dict(env=TTD_ENV, contract=CONTRACT), request_id=request_id,
                             admission_timeout_s=S.ADMISSION_TIMEOUT_S, time_cap_s=float(S.deadline_s() + S.GRADE_MARGIN_S))
    return transport.grade_sync(request), hit


_BEST = dict(score=None)
_BEST_LOCK = threading.Lock()


def leak_check(code, full_result, grade=grade_farm):
    """Re-grade ``code`` with isolated windows and compare per-window frame-32 errors with the full grade."""
    t0 = time.time()
    try:
        iso, _ = grade(code, cache_key(code, mode='isolated'), label='leakcheck', mode='isolated')
    except Exception as exc:
        iso = dict(status='error', message=f'{type(exc).__name__}: {exc}'[:300])
    row = dict(time=time.time(), code_sha256=hashlib.sha256(code.encode()).hexdigest(),
               full_mae_h32=full_result.get('mae_h32'), isolated_status=iso.get('status'),
               isolated_mae_h32=iso.get('mae_h32'), seconds=round(time.time() - t0, 1))
    full_pw, iso_pw, idx = full_result.get('per_window_h32'), iso.get('per_window_h32'), iso.get('windows')
    if iso.get('status') == 'ok' and full_pw and iso_pw and idx and len(idx) == len(iso_pw):
        full_same = sum(full_pw[i] for i in idx) / len(idx)          # the full grade's error on the same windows
        iso_mean = sum(iso_pw) / len(iso_pw)
        row.update(n_isolated_windows=len(idx), full_on_subset=full_same, isolated_on_subset=iso_mean,
                   isolated_minus_full=iso_mean - full_same, leak_suspected=iso_mean - full_same > LEAK_MARGIN)
    path = os.environ.get('ZAPBENCH_LEAKCHECK_LOG', 'zapbench_leakcheck.jsonl')
    try:
        with open(path, 'a') as f:
            f.write(json.dumps(row, default=float) + '\n')
    except OSError:
        pass
    return row


def maybe_leak_check(code, result, grade=grade_farm):
    score = F.score_of(result)
    if score is None or F.implausible(score):
        return
    with _BEST_LOCK:
        if _BEST['score'] is not None and score >= _BEST['score'] - F.NOISE_H32:
            return
        _BEST['score'] = score
    threading.Thread(target=leak_check, args=(code, result, grade), daemon=True).start()


def grade_code(code, grade=grade_farm, leakcheck=True):
    key = cache_key(code)
    _, rejected = static_check(code)
    if rejected:
        result = dict(status='invalid', phase='static', message=rejected)
        return result_row(result, F.static_block(rejected), key)
    result, hit = grade(code, key)
    if leakcheck and not hit:
        maybe_leak_check(code, result, grade)
    return result_row(result, F.block(result), key, hit)


class ZapbenchReward(BaseRewardEvaluator):
    def __init__(self, problem_type='', log_dir='', eval_timeout=None, num_cpus_per_task=1, eval_backend=None):
        backend = (eval_backend or os.environ.get('TTD_EVAL_BACKEND', 'farm')).lower()
        if backend not in ('farm', 'hybrid'):
            raise ValueError('ZAPBench grades only on its TPU farms (TTD_EVAL_BACKEND=farm)')

    def get_reward(self, code, state):
        return grade_code(code)


_SEED = {}
_SEED_LOCK = threading.Lock()


def seed_state_fields(grade=grade_farm):
    """The gen-0 parent: the seed program, graded once on the farm (cached for this process)."""
    with _SEED_LOCK:
        if not _SEED:
            code = S.SEED_PROGRAM.read_text()
            row = grade_code(code, grade, leakcheck=False)
            if not row['correctness']:
                raise RuntimeError(f"the seed program did not grade ok on the zapbench farm: {row['msg']}")
            _SEED.update(code=code, value=row['raw_score'], construction=row['result_construction'],
                         observation=row['stdout'])
        return dict(_SEED)


class ZapbenchEnv(Environment):
    reward_function = ZapbenchReward
    state_type = State

    @classmethod
    def create_initial_state(cls, problem_type='', *, seed=None):
        fields = seed_state_fields()
        return State(timestep=-1, code=fields['code'], value=fields['value'], construction=fields['construction'],
                     observation=fields['observation'])

    def is_maximize(self):
        return True             # tree value = -MAE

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
