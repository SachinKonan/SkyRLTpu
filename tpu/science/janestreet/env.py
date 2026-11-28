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
PROMPT_TOKEN_TARGET = 6000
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

TEMPLATE = '''# Write the daily learning rule for a market forecasting ensemble

## The situation
Six frozen neural networks forecast a financial target, `responder_6`, for up to 64 stocks at
each of 968 moments in a trading day. Their forecasts are averaged. Each morning the true values
for the previous day arrive, and your rule decides how each network learns from them before it
forecasts the new day. The networks, features, training and data are fixed. Only the learning
rule changes.

Online learning matters here: without updates the score drops sharply. The current rule is crude.
It takes one sign-like step per day on `responder_6` alone and forgets everything between days.

## The model
Each network has four recurrent branches and a 4->1 linear combiner. Branch i predicts one
auxiliary target, and the combiner mixes the four branch outputs into `responder_6`. Forecasts
and labels have 5 channels:

| channel | target | horizon (timestamps) | produced by |
|---|---|---|---|
| 0 | `responder_6` (scored) | ~20 | combiner `out` |
| 1 | sum of `responder_6` now, +20, +40 | ~60 | branch 0 |
| 2 | sum of `responder_8` now, +4 | ~8 | branch 1 |
| 3 | `responder_8` | ~4 | branch 2 |
| 4 | `responder_7` | ~120 | branch 3 |

There are two architectures, three networks of each:
- GRU-A: 3 GRU layers (250, 150, 150) and one linear head per branch.
- GRU-B: 1 GRU layer (500) and dense heads (500, 300, 1), trained with dropout.
Write one rule for both. Parameter groups are `gru` (the GRU layers), `heads` and `out` (the combiner).

## What you write
```python
def init_memory(params, tools):
    """Called once before the first day. Return your memory: a dict (or list) of tools handles,
    numpy arrays and numbers, or {}."""

def adapt(params, memory, day, tools, key):
    """Called every morning with yesterday's data. Return (new_params, new_memory)."""
```
`adapt` runs once per architecture each morning, on a CPU, as ordinary Python. The weights never
come to your process: `params`, gradients, optimizer states and scale trees are opaque handles
that live on the accelerator. You combine them only through `tools` and pass them back. Every
handle covers the 3 networks of the architecture at once. Small results come back as numpy:
`loss` is [3,5], a global norm is [3]. Any hyperparameter may be a float or a length-3 array
(one value per network), so per-network schedules are written with numpy, not with `if`.
`memory` must keep its structure and shapes after `init_memory`, and it may hold at most 3x
the size of `params` in handles.

## Interface
`day` is yesterday, as read-only numpy arrays:
- `day.y` [968,64,5]: true values.
- `day.y_mask` [968,64,5]: where `day.y` is known. The last timestamps of long-horizon channels
  are missing.
- `day.weight` [968,64]: row weight in the score, 0 for absent stocks.
- `day.pred` [3,968,64,5]: the forecast these params made for that day. It is free.

`tools`:
- `loss_and_grad(params, day, channel_weights, row_weights, key=None) -> (loss [3,5], grads)`.
  **Costs 1 pass.** loss_c = sum r*m_c*(yhat_c - y_c)^2 / sum r*m_c*y_c^2 (1 - weighted R^2 of
  channel c), r = `row_weights` [968,64] >= 0 (`day.weight` is the score's weighting), m_c =
  `day.y_mask`; `grads` is the gradient of sum_c channel_weights[c]*loss_c (channel_weights: 5
  numbers). Passing `key` turns on dropout as in training (GRU-B only).
- `forward(params, day) -> pred [3,968,64,5]` numpy, without dropout. **Costs 0.35 pass.**
- `history(k)`: the day k mornings before yesterday, k = 1..10, or None if not available yet.
- `adamw_init(params) -> state`; `adamw_step(params, grads, state, lr, b1=0.9, b2=0.999, wd=0.0,
  eps=1e-8, scale=None) -> (params, state)`: p <- p*(1 - lr*s*wd) - lr*s*mhat/(sqrt(vhat) + eps),
  s from `scale`.
- `group_scale(gru=1., heads=1., out=1., branch=(1., 1., 1., 1.))`: a scale tree for `scale` or
  `tree.mul`. A scale of 0 freezes that part.
- `get_out(params) -> (w [3,4,1], b [3,1])` numpy, and `set_out(params, w, b) -> params`: read and
  replace the combiner (free; e.g. refit it in closed form from `day.pred[..., 1:]`).
- `tree`: `add, sub, scale(a, s), mul(a, b), lerp(a, b, t)` (= a + t*(b - a)), `zeros_like, sign,
  square, sqrt, clip_by_global_norm(a, max), where(cond[3], a, b)` return handles;
  `dot(a, b)` and `global_norm(a)` return numpy [3].
- `tools.initial_params`: the weights before the first day, read-only.

## Rules and limits
- Imports: only `numpy` and `math`. No files, network, threads, subprocesses or dynamic code.
- At most {PASS_CAP} passes per network per morning. Replay and extra steps count.
- The whole window ({N_DAYS} days) must finish within {WALL_LIMIT_S} s, your Python time included.
- Return params with the same structure, all finite. The same inputs and `key` must give the same
  result: seed any numpy randomness with a constant.
- Learn only from what you are given. You see a day only after it has been forecast. There are no
  dates or day numbers.
- Source at most {CODE_CAP} characters; your whole answer must fit in about 6,000 tokens.
- An error, NaN/Inf, a changed structure or an exceeded limit fails the whole run (reward 0).

## How you are scored
The networks run through {N_DAYS} consecutive held-out trading days. Each morning your rule
updates every network, and then they forecast the day. Predictions are clipped to [-5, 5] and
averaged over the six networks. The score is the weighted R^2 of channel 0 over all rows:

    R^2 = 1 - sum w*(y - yhat)^2 / sum w*y^2

Let u = (R^2 - R^2_noadapt) / (R^2_baseline - R^2_noadapt). No adaptation gives u = 0 and the current
baseline rule gives u = 1. The reward is max(1e-6, sigmoid(4*(u - 1))): the baseline scores 0.5, no
adaptation about 0.02, and a failure 0. Gains below the noise floor shown in the feedback are ties.
Final results come from other days that you never see.

## The parent program
You are iteratively optimizing weighted R^2. Here is the last code we ran:
```python
{PARENT_CODE}
```

## Evaluator feedback on the parent
Weighted R^2 before -> after the parent (higher is better): {GRANDPARENT_SCORE} -> {PARENT_SCORE}.
Baseline {BASELINE_SCORE}; no adaptation {NOADAPT_SCORE}.

{PARENT_FEEDBACK}
'''

IDEAS = '''
## Ideas worth trying (you are not limited to these)
- learning from channels 1-4 too, or weighting channels or rows, for example by yesterday's error
- keeping the optimizer across days, taking 2-4 steps, or scaling the step by yesterday's loss
- replaying recent days with `tools.history`, weighting recent ones more
- updating only some groups, or refitting the combiner in closed form from `day.pred[..., 1:]`
  (costs no pass)
- pulling the weights back toward `tools.initial_params` so they don't drift
'''

RETURN = '''
## What to return
First, up to five sentences on what you are changing and why it should help. Then one ```python
block that defines `init_memory` and `adapt`, with any helpers and imports. The last such block
in your reply is the one used.
'''


def r2_text(value):
    return 'n/a' if value is None else f'{float(value):.5f}'


def render_prompt(code, feedback, parent_r2, grandparent_r2, calibration, *, ideas=True):
    w = S.window(WINDOW)
    fields = dict(PASS_CAP=f'{S.PASS_CAP:g}', N_DAYS=str(w['last'] - w['first'] + 1), WALL_LIMIT_S=str(w['wall_limit_s']),
                  CODE_CAP=f'{CODE_CHAR_CAP:,}', GRANDPARENT_SCORE=r2_text(grandparent_r2),
                  PARENT_SCORE=r2_text(parent_r2), BASELINE_SCORE=r2_text(calibration.get('r2_base')),
                  NOADAPT_SCORE=r2_text(calibration.get('r2_noadapt')))
    text = TEMPLATE
    for key, value in fields.items():
        text = text.replace('{' + key + '}', value)
    # Code and feedback last, so their own braces are never treated as placeholders.
    text = text.replace('{PARENT_FEEDBACK}', feedback.strip('\n')).replace('{PARENT_CODE}', code.strip('\n'))
    return text + (IDEAS if ideas else '') + RETURN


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
        prompt = render_prompt(code, feedback, parent, grandparent, seed['calibration'])
        if self._count_tokens(prompt) > PROMPT_TOKEN_TARGET:
            prompt = render_prompt(code, feedback, parent, grandparent, seed['calibration'], ideas=False)
        return prompt

    def _build_metrics(self, outs, correct_format, message, parsed_code):
        metrics = super()._build_metrics(outs, correct_format, message, parsed_code)
        metrics.update({k: v for k, v in (outs.metrics or {}).items() if isinstance(v, (int, float, str, bool))})
        return metrics
