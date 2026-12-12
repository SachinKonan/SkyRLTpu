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

v3 (user, 2026-12-12), TTD_JS_LOOP=champion: one current-best rule (ttt_discover.rl.champion). Every group edits the
champion; the top 2 per group are confirmed on the other 3 episodes; a child replaces the champion iff its mean gain
over the champion on its confirm episodes clears the margin. The start rule is JANESTREET_INITIAL_RULE (a path; the
client only, not in the family hash; settings.SEED_RULE stays the readiness/calibration reference). Default
TTD_JS_LOOP=rotation is the v2 loop, unchanged.

The loop's episodes are the practice episodes ONLY: the selection episode (days 1398-1497) and the finals
(1499-1598, 1599-1698) are never graded by the loop (check_loop_episodes, asserted at import and on every grade).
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
from .evaluator.jsonline.feedback import PAIRED_BLOCK, block_bootstrap_se      # numpy only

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

# Held-out day ranges (inclusive) the loop must never grade on: the selection episode (T=1397) and the finals.
HELD_OUT_DAYS = {'selection': (1398, 1497), 'final-1499': (1499, 1598), 'final-1599': (1599, 1698)}
LOOPS = ('rotation', 'champion')


def check_loop_episodes(episodes):
    """Every loop episode is a practice window whose days lie entirely before the selection episode and overlap no
    held-out range. Raises otherwise (the selection episode and finals are graded offline only)."""
    first_held = min(lo for lo, _ in HELD_OUT_DAYS.values())
    for name in episodes:
        if name not in S.WINDOWS or name not in PRACTICE:
            raise RuntimeError(f'janestreet loop: episode {name!r} is not a practice episode {list(PRACTICE)}')
        w = S.WINDOWS[name]
        if not (w['first'] <= w['last'] < first_held):
            raise RuntimeError(f'janestreet loop: episode {name} days {w["first"]}-{w["last"]} reach the held-out '
                               f'days (>= {first_held})')
        for label, (lo, hi) in HELD_OUT_DAYS.items():
            if w['first'] <= hi and lo <= w['last']:
                raise RuntimeError(f'janestreet loop: episode {name} overlaps the {label} days {lo}-{hi}')
    return tuple(episodes)


check_loop_episodes(PRACTICE)


def loop_mode():
    mode = (os.environ.get('TTD_JS_LOOP') or 'rotation').strip().lower()
    if mode not in LOOPS:
        raise ValueError(f'TTD_JS_LOOP must be one of {LOOPS}; got {mode!r}')
    return mode


# The rule the search starts from (the gen-0 parent / first champion). Default: the seed rule, which is also the
# calibration baseline (u = 1) and the farms' readiness reference; those never change with this override.
# JANESTREET_INITIAL_RULE=<path to a rule source> starts from another rule (v3: a Qwen v1 rule variant) while u stays
# measured against the seed rule. Client-only: it does not enter the family hash. (envsjs 2bd50012; train-faster added:
# a relative path is resolved against the tree/bundle root, and the champion loop requires the override.)


def initial_rule_path():
    path = (os.environ.get('JANESTREET_INITIAL_RULE') or '').strip()
    if not path:
        if loop_mode() == 'champion':
            raise RuntimeError('TTD_JS_LOOP=champion needs JANESTREET_INITIAL_RULE=<path of the start champion>')
        return S.SEED_RULE
    from pathlib import Path
    p = Path(path)
    if not p.is_absolute():      # relative = to the tree root (the bundle), e.g. tpu/science/janestreet/champions/...
        p = S.HERE.parents[2] / p
    if not p.is_file():
        raise RuntimeError(f'JANESTREET_INITIAL_RULE={path!r} is not a file')
    return p


def initial_rule():
    path = os.environ.get('JANESTREET_INITIAL_RULE')
    code = initial_rule_path().read_text()
    rejected = static_check(code)
    if rejected:
        raise RuntimeError(f'JANESTREET_INITIAL_RULE {path!r} is not a gradable rule: {rejected[0]}')
    return code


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

Two limits decide whether your reply is graded at all:
- **At most {SOURCE_CAP} characters** in that block. Comments, blank lines and docstrings count.
  The rule above is {PARENT_CHARS} characters, so you have room, but only if you stay terse:
  rules over the cap are rejected unread and score 0.
- **At most {PASS_CAP} passes per network per morning.** `loss_and_grad` costs 1 and `forward`
  0.35, so count them before you add a replayed day or an extra step: the rule above already
  uses {PARENT_PASSES}. Over the cap the whole run fails and scores 0.
'''


def passes_of(code):
    """What the pass meter charges this rule per morning, counted statically: `loss_and_grad` 1,
    `forward` 0.35 (jsonline/tools_impl.py). Calls inside an `if` are counted, as the meter counts
    them on the mornings the branch is taken; it is a reminder, not a guarantee."""
    tree = ast.parse(code)
    cost = 0.0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = getattr(node.func, 'attr', None) or getattr(node.func, 'id', None)
            cost += {'loss_and_grad': 1.0, 'forward': 0.35}.get(name, 0.0)
    return round(cost, 2)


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
    # The two limits that reject a reply before it is graded, restated where the reply is asked
    # for, with the size and pass count of the rule in front of the model (user, 2026-12-12: a
    # third of Qwen's rules and a fifth of Gemma's were rejected unread on the source cap).
    close = RETURN
    for key, value in dict(SOURCE_CAP=f'{CODE_CHAR_CAP:,}', PASS_CAP=f'{S.PASS_CAP:g}',
                           PARENT_CHARS=f'{len(code.strip()):,}',
                           PARENT_PASSES=f'{passes_of(code):g}').items():
        close = close.replace('{' + key + '}', value)
    return base_prompt() + parent + close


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
    """The episode a parent's children are screened on: ``state.js_episode``, set by the loop on the parent state of
    each group (balanced rotation, 2 groups per episode per step). Missing or unknown is a hard error: a silent
    fallback would unbalance the rotation and compare children with the wrong parent value."""
    episode = getattr(state, 'js_episode', None)
    if episode not in S.WINDOWS:
        raise RuntimeError(f'janestreet: the parent state has no valid js_episode ({episode!r}); the loop must set '
                           f'one of {list(PRACTICE)} per parent group')
    return episode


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
                delta_r2=result.get('delta_r2'), paired_se=result.get('paired_se'), status=status,
                daily=(result.get('daily_sse'), result.get('daily_energy')) if ok else None)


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
    check_loop_episodes((episode,))
    key = cache_key(code, episode)
    rejected = static_check(code)
    if rejected:
        block = static_feedback(*rejected)
        return result_row(dict(status='compile_error', summary=dict(failure=dict(message=rejected[0]))), block, key,
                          episode=episode)
    result, hit = grade(code, key, episode)
    return result_row(result, feedback_block(result), key, hit, episode=episode)


def grade_episodes(code, episodes=PRACTICE, screened=None, grade=grade_farm):
    """Promote one source: grade it on every episode of ``episodes`` (the one already screened is a cache hit).

    Returns dict(status, ok, per_episode={name: row}, u={name: u}, mean_u, value, construction, observation).
    - ``value`` is the PARENT VALUE of the pre-registration: the mean u over the episodes the program was NOT
      screened on (``screened``), so the selection that promoted it does not inflate it. ``mean_u`` (all episodes)
      is for reporting only. Without ``screened`` both are the same.
    - A candidate failure on ANY episode fails the program: ok False, mean_u None, value 0 (never a parent).
    - An infrastructure loss raises out of here (the transport has already regraded): the caller retries the whole
      promotion. A mean over fewer episodes is never returned.
    ``construction`` (u per episode, in ``episodes`` order) and ``observation`` (every block under its header) are
    what a promoted program's State holds besides ``value``.
    """
    from concurrent.futures import ThreadPoolExecutor
    episodes = tuple(episodes)
    if screened is not None and screened not in episodes:
        raise ValueError(f'screened episode {screened!r} is not one of {episodes}')
    with ThreadPoolExecutor(max_workers=len(episodes)) as pool:
        rows = dict(zip(episodes, pool.map(lambda name: grade_code(code, name, grade), episodes)))
    failed = [name for name, row in rows.items() if not row['correctness']]
    us = {name: row['u'] for name, row in rows.items()}
    ok = not failed
    mean = float(np.mean([us[name] for name in episodes])) if ok else None
    held = [name for name in episodes if name != screened]
    return dict(status='ok' if ok else rows[failed[0]]['status'], ok=ok, failed=failed, per_episode=rows, u=us,
                mean_u=mean, value=float(np.mean([us[name] for name in held])) if ok else 0.0, screened=screened,
                construction=[us[name] for name in episodes] if ok else None,
                observation='\n'.join(rows[name]['stdout'] for name in episodes))


def compare_with_parent(row, parent_row):
    """Child against its parent ON THE SAME EPISODE, in u: dict(parent_u, delta_u, se_u), None where unknown.

    se_u is the day-sampling s.e. of (child R^2 - parent R^2) on that episode's days (paired day-block bootstrap
    over both programs' per-day sse/energy), divided by the episode's calibration gap. It is the denominator of the
    trained arm's advantage, A = clip(delta_u / se_u, -2, 2). Not the feedback's s.e., which is child vs BASELINE.
    """
    out = dict(parent_u=None, delta_u=None, se_u=None)
    if not parent_row or not parent_row.get('correctness') or parent_row.get('episode') != row.get('episode'):
        return out
    out['parent_u'] = parent_row['u']
    if not row.get('correctness'):
        return out
    out['delta_u'] = row['u'] - parent_row['u']
    calibration = row.get('calibration') or {}
    gap = (calibration.get('r2_base') or 0.0) - (calibration.get('r2_noadapt') or 0.0)
    (c_sse, c_energy), (p_sse, p_energy) = row.get('daily') or (None, None), parent_row.get('daily') or (None, None)
    if gap > 0 and c_sse and p_sse and len(c_sse) == len(p_sse):
        out['se_u'] = block_bootstrap_se(c_sse, c_energy, p_sse, p_energy, draws=1000, block=PAIRED_BLOCK) / gap
    return out


def heldout_gain(child, champion, screened=None):
    """v3 replacement test. ``child`` and ``champion`` are grade_episodes results. Over the episodes the child was NOT
    screened on: dict(gain = mean of (u_child - u_champion), se = s.e. of that mean, z, episodes). The s.e. combines
    each episode's paired day-block s.e. of child minus champion (independent episodes). None values if either
    program failed. The loop replaces the champion only if gain > margin AND gain > k * se (it owns margin and k).
    """
    out = dict(gain=None, se=None, z=None, episodes=[])
    if not child.get('ok') or not champion.get('ok'):
        return out
    names = [name for name in child['per_episode'] if name != screened and name in champion['per_episode']]
    parts = [compare_with_parent(child['per_episode'][name], champion['per_episode'][name]) for name in names]
    if not names or any(part['delta_u'] is None or part['se_u'] is None for part in parts):
        return out
    gain = float(np.mean([part['delta_u'] for part in parts]))
    se = float(np.sqrt(sum(part['se_u'] ** 2 for part in parts)) / len(parts))
    return dict(gain=gain, se=se, z=gain / se if se else None, episodes=names)


class JaneStreetReward(BaseRewardEvaluator):
    def __init__(self, problem_type='', log_dir='', eval_timeout=None, num_cpus_per_task=1, eval_backend=None):
        backend = (eval_backend or os.environ.get('TTD_EVAL_BACKEND', 'farm')).lower()
        if backend not in ('farm', 'hybrid'):
            raise ValueError('Jane Street grades only on its TPU farms (TTD_EVAL_BACKEND=farm)')

    def get_reward(self, code, state):
        episode = episode_of(state)
        row = grade_code(code, episode)
        # The parent on the same episode: a promoted parent was graded there, so this is a transport cache hit (one
        # regrade per group after a client restart). It supplies the parent's per-day terms for the paired s.e.
        parent = grade_code(state.code or initial_rule(), episode)
        if not parent['correctness']:
            raise RuntimeError(f'janestreet: the parent does not grade ok on episode {episode}: {parent["msg"]}')
        compared = compare_with_parent(row, parent)
        row.update(compared)
        for key, value in compared.items():
            if value is not None:
                row['metrics']['janestreet/' + key] = float(value)
        return row


# ---- environment --------------------------------------------------------------------------------

_SEED = {}
_SEED_LOCK = threading.Lock()


def seed_state_fields(grade=grade_farm):
    """The gen-0 parent: the start rule (initial_rule_path: Evgenia's rule, or the v3 start champion), graded once on
    every practice episode (cached for this process)."""
    with _SEED_LOCK:
        if not _SEED:
            code = initial_rule()
            graded = grade_episodes(code, PRACTICE, grade=grade)
            if not graded['ok']:
                bad = graded['per_episode'][graded['failed'][0]]
                raise RuntimeError(f"the initial rule did not grade ok on the janestreet farm ({graded['failed']}): "
                                   f"{bad['msg']}")
            check_initial_u(graded['u'])
            _SEED.update(code=code, value=graded['value'], construction=graded['construction'],
                         observation=graded['observation'],
                         calibration={name: row['calibration'] for name, row in graded['per_episode'].items()})
        return dict(_SEED)


def check_initial_u(us):
    """Optional start-rule check (TTD_JS_INITIAL_EXPECT_U = comma list in PRACTICE order, TTD_JS_INITIAL_EXPECT_TOL,
    default 0.002): the start rule must reproduce its recorded per-episode u (wrong file or pass cap -> hard error)."""
    want = os.environ.get('TTD_JS_INITIAL_EXPECT_U', '').strip()
    if not want:
        return
    tol = float(os.environ.get('TTD_JS_INITIAL_EXPECT_TOL', '0.002'))
    want = [float(x) for x in want.split(',')]
    if len(want) != len(PRACTICE):
        raise ValueError(f'TTD_JS_INITIAL_EXPECT_U needs {len(PRACTICE)} values ({list(PRACTICE)})')
    bad = {name: (us.get(name), w) for name, w in zip(PRACTICE, want)
           if us.get(name) is None or abs(float(us[name]) - w) > tol}
    if bad:
        raise RuntimeError(f'janestreet: the start rule does not reproduce its recorded u (got, want): {bad}')


class JaneStreetEnv(Environment):
    reward_function = JaneStreetReward
    state_type = State
    # The loop (ttt_discover.rl.episode_rotation) rotates parent groups over these episodes (state.js_episode) and
    # promotes the best children with ``promote``; only promoted states may be parents (PUCTSampler).
    episode_rotation = PRACTICE
    # 'rotation' (v2: PUCT tree of promoted programs) or 'champion' (v3: ttt_discover.rl.champion), from TTD_JS_LOOP.
    loop = loop_mode()
    check_loop_episodes = staticmethod(check_loop_episodes)

    @staticmethod
    def promote(code, screened, parent_code=None):
        """grade_episodes on every practice episode; value = mean u off the ``screened`` episode (raises on an
        infrastructure loss; the loop retries the whole call). With ``parent_code`` (champion loop) also the paired
        comparison with that parent on the confirm episodes (heldout_gain: confirm_delta, confirm_se)."""
        graded = grade_episodes(code, PRACTICE, screened=screened)
        if parent_code is not None:
            # the champion's rows on every episode (transport cache hits: it was graded on all four when it took over)
            held = heldout_gain(graded, grade_episodes(parent_code, PRACTICE), screened=screened)
            graded.update(confirm_delta=held['gain'], confirm_se=held['se'], confirm_z=held['z'],
                          confirm_episodes=held['episodes'])
        return graded

    @classmethod
    def create_initial_state(cls, problem_type='', *, seed=None):
        fields = seed_state_fields()
        return State(timestep=-1, code=fields['code'], value=fields['value'], construction=fields['construction'],
                     # The seed was never screened: its selection value u_sel is its mean over all four.
                     observation=fields['observation'], promoted=True, u_mean=fields['value'], u_sel=fields['value'],
                     u_by_episode=dict(zip(PRACTICE, fields['construction'])))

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
