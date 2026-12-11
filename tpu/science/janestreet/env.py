"""Jane Street daily online-update rule (``TTD_ENV=janestreet_online_update``), client side.

The model writes ``init_memory(params, tools)`` and ``adapt(params, memory, day, tools, key)``; the client checks the
source statically and grades it on the ``janestreet`` family (TPU grading-only farms, one persistent worker per chip,
tpu.science.janestreet.grade). The farm returns the evaluator's verdict: status, weighted R^2 of channel 0 over one
practice EPISODE, reward and the aggregate-only feedback block (no day index, date or day count reaches the model).

    u = (R^2 - R^2_noadapt) / (R^2_base - R^2_noadapt)      (calibration file of the episode, on the farm)
    reward = max(1e-6, sigmoid(4 (u - 1)))                   (baseline rule 0.5, no adaptation ~0.018); failures 0

v2 (user, 2026-12-11), screen then promote. Every program is SCREENED on one episode (``grade_code(code, episode)``;
all children of one parent share the episode, the loop rotates it across parent groups). The loop PROMOTES the best
few to all practice episodes (``grade_episodes``); only promoted programs may become parents, with value = mean u.
A child is compared with its parent's u on the SAME episode, never with a mean or another episode. u and R^2 are
only comparable within an episode: each episode has its own networks, days and calibration.

A program's observation is its feedback block(s), each under a header line ``### episode <name> r2=<R^2> u=<u>``; the
prompt shows the model only the block of the episode its children are screened on, without the header.

The gen-0 parent is Evgenia's rule, graded on every practice episode through the same farm path.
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
PRACTICE = S.PRACTICE
MARK = '### episode '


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
On this evaluation the parent's weighted R² (higher is better) was {PARENT_SCORE}.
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
    text = S.PROMPT.read_text()
    limits = {S.WINDOWS[name]['wall_limit_s'] for name in PRACTICE}
    assert len(limits) == 1, 'practice episodes must share one wall limit (it is printed in the prompt)'
    for key, value in dict(WALL_LIMIT_S=str(limits.pop()), SOURCE_CAP=f'{CODE_CHAR_CAP:,}',
                           PASS_CAP=f'{S.PASS_CAP:g}').items():
        text = text.replace('{' + key + '}', value)
    assert '{N_DAYS}' not in text, 'the v2 prompt must not state the number of days'
    return text.rstrip('\n') + '\n'


def render_prompt(code, feedback, parent_r2, calibration):
    parent = PARENT
    for key, value in dict(PARENT_SCORE=r2_text(parent_r2), BASELINE_SCORE=r2_text(calibration.get('r2_base')),
                           NOADAPT_SCORE=r2_text(calibration.get('r2_noadapt'))).items():
        parent = parent.replace('{' + key + '}', value)
    # Code and feedback last, so their own braces are never treated as placeholders.
    parent = parent.replace('{PARENT_FEEDBACK}', feedback.strip('\n')).replace('{PARENT_CODE}', code.strip('\n'))
    return base_prompt() + parent + RETURN


# ---- episodes -----------------------------------------------------------------------------------

def header(episode, r2, u):
    return f'{MARK}{episode} r2={"" if r2 is None else repr(float(r2))} u={"" if u is None else repr(float(u))}'


def split_blocks(observation):
    """{episode: dict(r2, u, feedback)} of an observation made of headed feedback blocks (see the module text)."""
    out, name = {}, None
    for line in (observation or '').split('\n'):
        if line.startswith(MARK):
            parts = line[len(MARK):].split()
            fields = dict(part.split('=', 1) for part in parts[1:] if '=' in part)
            name = parts[0] if parts and parts[0] in S.WINDOWS else None
            if name:
                out[name] = dict(r2=float(fields['r2']) if fields.get('r2') else None,
                                 u=float(fields['u']) if fields.get('u') else None, lines=[])
        elif name:
            out[name]['lines'].append(line)
    for entry in out.values():
        entry['feedback'] = '\n'.join(entry.pop('lines')).strip('\n')
    return out


def episode_of(state):
    """The episode a parent's children are screened on. The loop sets ``state.js_episode`` (balanced rotation across
    parent groups); without it: the parent's only graded episode, else a fixed draw from the parent's code."""
    episode = getattr(state, 'js_episode', None)
    if episode in S.WINDOWS:
        return episode
    have = split_blocks(getattr(state, 'observation', None))
    if len(have) == 1:
        return next(iter(have))
    code = getattr(state, 'code', None) or S.SEED_RULE.read_text()
    return PRACTICE[int(hashlib.sha256(code.encode()).hexdigest(), 16) % len(PRACTICE)]


# ---- feedback -----------------------------------------------------------------------------------

def daily_line(daily):
    """Aggregate daily spread (reduced feedback set): median, share of positive days, worst-decile mean. No count of
    days: the model is not told how long an episode is."""
    d = np.asarray([x for x in daily or [] if x is not None], dtype=np.float64)
    if not len(d):
        return ''
    worst = np.sort(d)[:max(1, len(d) // 10)]
    return (f'daily R^2: median {np.median(d):.4f}, positive on {np.mean(d > 0):.0%} of days, '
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


def result_row(result, block, cache_key, hit=False, episode=None):
    status = result.get('status')
    episode = result.get('window') or episode
    ok = status == 'ok' and result.get('weighted_r2') is not None
    calibration = result.get('calibration') or {}
    contract = dict(reward=float(result.get('reward') or 0.0) if ok else 0.0, status=status,
                    score=result.get('weighted_r2') if ok else None, u=result.get('u'),
                    baseline=calibration.get('r2_base'), reference=dict(noadapt=calibration.get('r2_noadapt')),
                    window=episode, episode=episode, delta_r2=result.get('delta_r2'),
                    paired_se=result.get('paired_se'), summary=result.get('summary') or {},
                    log_only=dict(daily_r2=result.get('daily_r2'), daily_sse=result.get('daily_sse'),
                                  daily_energy=result.get('daily_energy'), stdout_tail=result.get('stdout_tail', '')),
                    resources=result.get('metrics') or {},
                    versions=dict(family=S.family_sha256(), contract=CONTRACT,
                                  calibration=calibration.get('sha256')),
                    cache=dict(key=cache_key, hit=hit))
    u = float(result['u']) if ok and result.get('u') is not None else None
    metrics = {'janestreet/status': status or 'unknown', 'janestreet/cache_hit': bool(hit),
               'janestreet/episode': episode or '',
               'janestreet/feedback_chars': len(block),
               'janestreet/contract_json': json.dumps(contract, separators=(',', ':'), default=float)}
    for key in ('grade_seconds', 'admission_wait_seconds'):
        if (result.get('metrics') or {}).get(key) is not None:
            metrics['janestreet/' + key] = float(result['metrics'][key])
    if ok:
        metrics['janestreet/weighted_r2'] = float(result['weighted_r2'])
        for key in ('u', 'delta_r2', 'paired_se'):
            if result.get(key) is not None:
                metrics['janestreet/' + key] = float(result[key])
    msg = (f"weighted R^2 {result['weighted_r2']:.5f}, reward {contract['reward']:.4f}" if ok
           else f'{status}: ' + ((result.get('summary') or {}).get('failure') or {}).get('message', '')[:400])
    # The value of a screened program is its u on its one episode (u, unlike R^2, has the same meaning on every
    # episode: 0 never updating, 1 the baseline rule). The observation carries the episode in its header line.
    ok = ok and u is not None
    return dict(reward=contract['reward'] if ok else 0.0, correctness=1.0 if ok else 0.0, raw_score=u if ok else 0.0,
                msg=msg, result_construction=[u] if ok else None,
                stdout=header(episode, result.get('weighted_r2') if ok else None, u) + '\n' + block, metrics=metrics,
                calibration=calibration, episode=episode, u=u, weighted_r2=result.get('weighted_r2') if ok else None,
                delta_r2=result.get('delta_r2'), paired_se=result.get('paired_se'), status=status)


# ---- grading ------------------------------------------------------------------------------------

def cache_key(code, episode, replica=None):
    from tpu.science.grading_transport import stable_request_id
    return stable_request_id(FAMILY, CONTRACT, S.family_sha256(), episode,
                             hashlib.sha256(code.encode()).hexdigest(), replica or '')


def grade_farm(code, request_id, episode, label=''):
    """(farm result dict, cache hit) for one source on one episode of the janestreet family."""
    from tpu.science.grading_transport import GradingRequest, GradingTransport
    transport = GradingTransport.instance()
    hit = request_id in transport.results
    request = GradingRequest(task=FAMILY, spec=dict(source=code, window=episode, family_sha256=S.family_sha256(),
                                                    label=label),
                             scope=dict(env=TTD_ENV, contract=CONTRACT, episode=episode), request_id=request_id,
                             admission_timeout_s=7200,
                             time_cap_s=float(S.window(episode)['wall_limit_s'] + S.GRADE_MARGIN_S))
    return transport.grade_sync(request), hit


def grade_code(code, episode, grade=grade_farm):
    """Screen one source on one episode: the row the loop trains on (reward, u, feedback under its header)."""
    S.window(episode)
    key = cache_key(code, episode)
    rejected = static_check(code)
    if rejected:
        block = static_feedback(*rejected)
        return result_row(dict(status='compile_error', summary=dict(failure=dict(message=rejected[0]))), block, key,
                          episode=episode)
    result, hit = grade(code, key, episode)
    return result_row(result, feedback_block(result), key, hit, episode=episode)


def grade_episodes(code, episodes=PRACTICE, grade=grade_farm):
    """Promote one source: grade it on every episode of ``episodes`` (one already screened is a cache hit).

    Returns dict(status, ok, per_episode={name: row}, u={name: u}, mean_u, value, construction, observation).
    - A candidate failure on ANY episode fails the program: ok False, mean_u None, value 0 (never a parent).
    - An infrastructure loss raises out of here (the transport has already regraded): the caller retries the whole
      promotion. A mean over fewer episodes is never returned.
    ``value`` (mean u), ``construction`` (u per episode, in ``episodes`` order) and ``observation`` (every block under
    its header) are what a promoted program's State holds.
    """
    from concurrent.futures import ThreadPoolExecutor
    episodes = tuple(episodes)
    with ThreadPoolExecutor(max_workers=len(episodes)) as pool:
        rows = dict(zip(episodes, pool.map(lambda name: grade_code(code, name, grade), episodes)))
    failed = [name for name, row in rows.items() if not row['correctness']]
    us = {name: row['u'] for name, row in rows.items()}
    ok = not failed
    mean = float(np.mean([us[name] for name in episodes])) if ok else None
    return dict(status='ok' if ok else rows[failed[0]]['status'], ok=ok, failed=failed, per_episode=rows, u=us,
                mean_u=mean, value=mean if ok else 0.0, construction=[us[name] for name in episodes] if ok else None,
                observation='\n'.join(rows[name]['stdout'] for name in episodes))


def compare_with_parent(row, state):
    """Child against its parent ON THE SAME EPISODE, in u: dict(parent_u, delta_u, se_u), values None if unknown.
    se_u is the row's paired s.e. (rule minus baseline, in R^2) divided by the episode's calibration gap."""
    parent = split_blocks(getattr(state, 'observation', None)).get(row.get('episode')) or {}
    calibration = row.get('calibration') or {}
    gap = (calibration.get('r2_base') or 0.0) - (calibration.get('r2_noadapt') or 0.0)
    by_episode = getattr(state, 'u_by_episode', None) or {}      # the loop's State field, when it has one
    parent_u, u = by_episode.get(row.get('episode'), parent.get('u')), row.get('u')
    return dict(parent_u=parent_u, delta_u=u - parent_u if u is not None and parent_u is not None else None,
                se_u=row['paired_se'] / gap if row.get('paired_se') and gap else None)


class JaneStreetReward(BaseRewardEvaluator):
    def __init__(self, problem_type='', log_dir='', eval_timeout=None, num_cpus_per_task=1, eval_backend=None):
        backend = (eval_backend or os.environ.get('TTD_EVAL_BACKEND', 'farm')).lower()
        if backend not in ('farm', 'hybrid'):
            raise ValueError('Jane Street grades only on its TPU farms (TTD_EVAL_BACKEND=farm)')

    def get_reward(self, code, state):
        row = grade_code(code, episode_of(state))
        for key, value in compare_with_parent(row, state).items():
            if value is not None:
                row['metrics']['janestreet/' + key] = float(value)
        return row


# ---- environment --------------------------------------------------------------------------------

_SEED = {}
_SEED_LOCK = threading.Lock()


def seed_state_fields(grade=grade_farm):
    """The gen-0 parent: Evgenia's rule, graded once on every practice episode (cached for this process)."""
    with _SEED_LOCK:
        if not _SEED:
            code = S.SEED_RULE.read_text()
            graded = grade_episodes(code, PRACTICE, grade)
            if not graded['ok']:
                bad = graded['per_episode'][graded['failed'][0]]
                raise RuntimeError(f"the seed rule did not grade ok on the janestreet farm ({graded['failed']}): "
                                   f"{bad['msg']}")
            _SEED.update(code=code, value=graded['value'], construction=graded['construction'],
                         observation=graded['observation'],
                         calibration={name: row['calibration'] for name, row in graded['per_episode'].items()})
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
        episode = episode_of(state)
        blocks = split_blocks(state.observation)
        code = state.code or seed['code']
        if episode not in blocks:        # a parent never graded on this episode cannot be shown against it
            raise RuntimeError(f'janestreet parent has no grade on episode {episode}; only promoted programs '
                               f'(graded on {list(PRACTICE)}) may be parents')
        block = blocks[episode]
        return render_prompt(code, block['feedback'], block['r2'], seed['calibration'][episode])

    def _build_metrics(self, outs, correct_format, message, parsed_code):
        metrics = super()._build_metrics(outs, correct_format, message, parsed_code)
        metrics.update({k: v for k, v in (outs.metrics or {}).items() if isinstance(v, (int, float, str, bool))})
        return metrics
