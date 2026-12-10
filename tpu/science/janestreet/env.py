"""Jane Street daily online-update rule (``TTD_ENV=janestreet_online_update``), client side.

The model writes ``init_memory(params, tools)`` and ``adapt(params, memory, day, tools, key)``; the client checks the
source statically and grades it on the ``janestreet`` family (TPU grading-only farms, one persistent worker per chip,
tpu.science.janestreet.grade). The farm returns the evaluator's verdict: status, weighted R^2 of channel 0 over the
search window, reward and the aggregate-only feedback block (no day index or date ever reaches the model).

    u = (R^2 - R^2_noadapt) / (R^2_base - R^2_noadapt)      (calibration file of the window, on the farm)
    reward = max(1e-6, sigmoid(4 (u - 1)))                   (baseline rule 0.5, no adaptation ~0.018); failures 0

The gen-0 parent is Evgenia's rule, graded once through the same farm path (its own feedback block).
TTD_EVAL_BACKEND must be 'farm' (or 'hybrid'): there is no local TPU grader.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import threading

import numpy as np
from ttt_discover import Environment, State
from ttt_discover.environments.base_reward_evaluator import BaseRewardEvaluator

from . import settings as S

TTD_ENV = S.TTD_ENV
FAMILY = S.FAMILY
CONTRACT = S.CONTRACT
CODE_CHAR_CAP = S.SOURCE_CAP
ALLOWED_IMPORTS = ('numpy', 'math')
BANNED_CALLS = frozenset({'exec', 'eval', 'compile', 'open', '__import__', 'input', 'breakpoint', 'globals', 'vars'})
BANNED_ATTRIBUTES = frozenset({'__globals__', '__builtins__', '__subclasses__', '__code__', '__closure__',
                               '__getattribute__', '__dict__', '__bases__', '__mro__', '__loader__', '__spec__',
                               '_ref', '_token', '_call'})
WINDOW = os.environ.get('JANESTREET_WINDOW', 'search')


# ---- static check -------------------------------------------------------------------------------

def static_check(code):
    """None, or (message, fix hint) for a source rejected before it is sent to a chip."""
    if len(code) > CODE_CHAR_CAP:
        return (f'source is {len(code):,} characters; the cap is {CODE_CHAR_CAP:,}', 'shorten the rule')
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return (f'SyntaxError: {exc.msg} (line {exc.lineno})', None)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.ImportFrom) and node.level:
                return (f'relative import at line {node.lineno}', None)
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or '']
            for name in names:
                if name.split('.')[0] not in ALLOWED_IMPORTS:
                    return (f'import of {name!r} at line {node.lineno} is not allowed',
                            'only numpy and math may be imported; params and grads are tools handles')
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in BANNED_CALLS:
            return (f'call to {node.func.id}() at line {node.lineno} is not allowed', None)
        elif isinstance(node, ast.Attribute) and node.attr in BANNED_ATTRIBUTES:
            return (f'attribute {node.attr} at line {node.lineno} is not allowed', None)
    defined = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    missing = [n for n in ('init_memory', 'adapt') if n not in defined]
    if missing:
        return (f"no top-level def {', '.join(missing)} found", 'define init_memory(params, tools) and '
                'adapt(params, memory, day, tools, key) at module level')
    return None


# ---- prompt -------------------------------------------------------------------------------------

# envsjs's candidate-facing prompt (evaluator/prompts/janestreet_online_update.md, written against the implemented
# interface), then the loop's parent program and its feedback.
PARENT = '''
## The parent program
You are iteratively optimizing weighted R². Here is the last code we ran:
```python
{PARENT_CODE}
```

## Evaluator feedback on the parent
Weighted R² before -> after the parent (higher is better): {GRANDPARENT_SCORE} -> {PARENT_SCORE}.
Baseline (current rule) {BASELINE_SCORE}; never updating {NOADAPT_SCORE}.

{PARENT_FEEDBACK}
'''

RETURN = '''
## What to return
First, up to five sentences on what you are changing and why it should help. Then one ```python
block that defines `init_memory` and `adapt`, with any helpers and imports. The last such block
in your reply is the one used.
'''


def r2_text(value):
    return 'n/a' if value is None else f'{float(value):.5f}'


def base_prompt():
    w = S.window(WINDOW)
    text = S.PROMPT.read_text()
    for key, value in dict(N_DAYS=str(w['last'] - w['first'] + 1), WALL_LIMIT_S=str(w['wall_limit_s']),
                           SOURCE_CAP=f'{CODE_CHAR_CAP:,}').items():
        text = text.replace('{' + key + '}', value)
    return text.rstrip('\n') + '\n'


def render_prompt(code, feedback, parent_r2, grandparent_r2, calibration):
    parent = PARENT
    for key, value in dict(GRANDPARENT_SCORE=r2_text(grandparent_r2), PARENT_SCORE=r2_text(parent_r2),
                           BASELINE_SCORE=r2_text(calibration.get('r2_base')),
                           NOADAPT_SCORE=r2_text(calibration.get('r2_noadapt'))).items():
        parent = parent.replace('{' + key + '}', value)
    # Code and feedback last, so their own braces are never treated as placeholders.
    parent = parent.replace('{PARENT_FEEDBACK}', feedback.strip('\n')).replace('{PARENT_CODE}', code.strip('\n'))
    return base_prompt() + parent + RETURN


# ---- feedback -----------------------------------------------------------------------------------

def daily_line(daily):
    """Aggregate daily spread (reduced feedback set): median, share of positive days, worst-decile mean."""
    d = np.asarray([x for x in daily or [] if x is not None], dtype=np.float64)
    if not len(d):
        return ''
    worst = np.sort(d)[:max(1, len(d) // 10)]
    return (f'daily R^2 over {len(d)} days: median {np.median(d):.4f}, positive on {np.mean(d > 0):.0%} of days, '
            f'worst-decile mean {worst.mean():.4f}')


def feedback_block(result):
    block = (result.get('feedback') or '').strip('\n')
    line = daily_line(result.get('daily_r2')) if result.get('status') == 'ok' else ''
    if line and '=== end feedback ===' in block:
        block = block.replace('=== end feedback ===', line + '\n=== end feedback ===')
    return block


def static_feedback(message, hint):
    lines = ['=== Evaluator feedback ===', 'status: compile_error | reward 0 | weighted R^2 n/a',
             f'verdict: rejected before running: {message}']
    if hint:
        lines.append(f'fix hint: {hint}')
    return '\n'.join(lines + ['=== end feedback ==='])


def result_row(result, block, cache_key, hit=False):
    status = result.get('status')
    ok = status == 'ok' and result.get('weighted_r2') is not None
    calibration = result.get('calibration') or {}
    contract = dict(reward=float(result.get('reward') or 0.0) if ok else 0.0, status=status,
                    score=result.get('weighted_r2') if ok else None, u=result.get('u'),
                    baseline=calibration.get('r2_base'), reference=dict(noadapt=calibration.get('r2_noadapt')),
                    window=result.get('window', WINDOW), summary=result.get('summary') or {},
                    log_only=dict(daily_r2=result.get('daily_r2'), stdout_tail=result.get('stdout_tail', '')),
                    resources=result.get('metrics') or {},
                    versions=dict(family=S.family_sha256(), contract=CONTRACT,
                                  calibration=calibration.get('sha256')),
                    cache=dict(key=cache_key, hit=hit))
    metrics = {'janestreet/status': status or 'unknown', 'janestreet/cache_hit': bool(hit),
               'janestreet/feedback_chars': len(block),
               'janestreet/contract_json': json.dumps(contract, separators=(',', ':'), default=float)}
    for key in ('grade_seconds', 'admission_wait_seconds'):
        if (result.get('metrics') or {}).get(key) is not None:
            metrics['janestreet/' + key] = float(result['metrics'][key])
    if ok:
        metrics['janestreet/weighted_r2'] = float(result['weighted_r2'])
        if result.get('u') is not None:
            metrics['janestreet/u'] = float(result['u'])
    msg = (f"weighted R^2 {result['weighted_r2']:.5f}, reward {contract['reward']:.4f}" if ok
           else f'{status}: ' + ((result.get('summary') or {}).get('failure') or {}).get('message', '')[:400])
    return dict(reward=contract['reward'], correctness=1.0 if ok else 0.0,
                raw_score=float(result['weighted_r2']) if ok else 0.0, msg=msg,
                result_construction=[float(result['weighted_r2'])] if ok else None, stdout=block, metrics=metrics,
                calibration=calibration)


# ---- grading ------------------------------------------------------------------------------------

def cache_key(code, replica=None):
    from tpu.science.grading_transport import stable_request_id
    return stable_request_id(FAMILY, CONTRACT, S.family_sha256(), WINDOW,
                             hashlib.sha256(code.encode()).hexdigest(), replica or '')


def grade_farm(code, request_id, label=''):
    """(farm result dict, cache hit) for one source on the janestreet family."""
    from tpu.science.grading_transport import GradingRequest, GradingTransport
    transport = GradingTransport.instance()
    hit = request_id in transport.results
    request = GradingRequest(task=FAMILY, spec=dict(source=code, window=WINDOW, family_sha256=S.family_sha256(),
                                                    label=label),
                             scope=dict(env=TTD_ENV, contract=CONTRACT), request_id=request_id,
                             admission_timeout_s=7200, time_cap_s=float(S.window(WINDOW)['wall_limit_s'] + S.GRADE_MARGIN_S))
    return transport.grade_sync(request), hit


def grade_code(code, grade=grade_farm):
    key = cache_key(code)
    rejected = static_check(code)
    if rejected:
        block = static_feedback(*rejected)
        return result_row(dict(status='compile_error', summary=dict(failure=dict(message=rejected[0]))), block, key)
    result, hit = grade(code, key)
    return result_row(result, feedback_block(result), key, hit)


class JaneStreetReward(BaseRewardEvaluator):
    def __init__(self, problem_type='', log_dir='', eval_timeout=None, num_cpus_per_task=1, eval_backend=None):
        backend = (eval_backend or os.environ.get('TTD_EVAL_BACKEND', 'farm')).lower()
        if backend not in ('farm', 'hybrid'):
            raise ValueError('Jane Street grades only on its TPU farms (TTD_EVAL_BACKEND=farm)')

    def get_reward(self, code, state):
        return grade_code(code)


# ---- environment --------------------------------------------------------------------------------

_SEED = {}
_SEED_LOCK = threading.Lock()


def seed_state_fields(grade=grade_farm):
    """The gen-0 parent: Evgenia's rule, graded once on the farm (cached for this process)."""
    with _SEED_LOCK:
        if not _SEED:
            code = S.SEED_RULE.read_text()
            row = grade_code(code, grade)
            if not row['correctness']:
                raise RuntimeError(f"the seed rule did not grade ok on the janestreet farm: {row['msg']}")
            _SEED.update(code=code, value=row['raw_score'], construction=row['result_construction'],
                         observation=row['stdout'], calibration=row['calibration'])
        return dict(_SEED)


class JaneStreetEnv(Environment):
    reward_function = JaneStreetReward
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
        parent = float(state.value)
        grandparent = float(state.parent_values[0]) if getattr(state, 'parent_values', None) else seed['value']
        code = state.code or seed['code']
        feedback = state.observation or seed['observation']
        return render_prompt(code, feedback, parent, grandparent, seed['calibration'])

    def _build_metrics(self, outs, correct_format, message, parsed_code):
        metrics = super()._build_metrics(outs, correct_format, message, parsed_code)
        metrics.update({k: v for k, v in (outs.metrics or {}).items() if isinstance(v, (int, float, str, bool))})
        return metrics
