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

v4 (user, 2026-12-13), TTD_JS_LOOP=tree: v1's PUCT tree (ttt_discover PUCTSampler, normal tree update) with
"validation on parents". Every child is graded on the two hidden-test stretches TEST = p1097 (days 1098-1197) and
p1197 (1198-1297); reward = tree value = max(1e-6, sigmoid(4 (u_test - 1))), u_test = the plain mean of the two u; a
failure on either stretch is a failure (reward 0). The validation stretch p1297 (1298-1397: full clue block, no
reward) is graded only for rules PUCT picks as parents (validate_parents, once per rule, cached on the State); a
parent failing it is never a parent again. Start pool = the baseline rule + JANESTREET_INITIAL_RULE, both eligible
as parents for the whole run. The prompt shows the parent's hidden-test score, its validation clue block and up to
TRIED_MAX earlier children of that parent (their CHANGE: line and hidden-test change). p997 is not used by v4.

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
LOOPS = ('rotation', 'champion', 'tree')
# v4 tree loop: the hidden-test stretches (every child; reward) and the validation stretch (parents only; clues).
TEST = ('p1097', 'p1197')
VALIDATION = 'p1297'
TRIED_MAX = 10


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
check_loop_episodes(TEST + (VALIDATION,))
assert VALIDATION not in TEST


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
        if loop_mode() == 'tree':
            raise RuntimeError('TTD_JS_LOOP=tree needs JANESTREET_INITIAL_RULE=<path of the second start rule>')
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
                daily=(result.get('daily_sse'), result.get('daily_energy')) if ok else None,
                digest=result.get('digest') if ok else None)


# ---- grading ------------------------------------------------------------------------------------

def cache_key(code, episode, replica=None):
    from tpu.science.grading_transport import stable_request_id
    return stable_request_id(FAMILY, CONTRACT, S.family_sha256(), episode,
                             hashlib.sha256(code.encode()).hexdigest(), replica or '')


VALIDATION_EXTRA_S = 180.0


def diagnostics_episode(episode):
    """Whether a grade on ``episode`` asks the farm for the v4 diagnostics: the validation stretch only, and only when
    the vendored evaluator is the v4 one (its settings name the VALIDATION stretch)."""
    return getattr(S, 'VALIDATION', None) is not None and episode == S.VALIDATION


def grade_farm(code, request_id, episode, label=''):
    """(farm result dict, cache hit) for one source on one episode of the janestreet family."""
    from tpu.science.grading_transport import GradingRequest, GradingTransport
    transport = GradingTransport.instance()
    hit = request_id in transport.results
    spec = dict(source=code, window=episode, family_sha256=S.family_sha256(), label=label)
    cap = float(S.window(episode)['wall_limit_s'] + S.GRADE_MARGIN_S)
    if diagnostics_episode(episode):
        # v4 evaluator (envsjs): the validation grade also runs the diagnostics of the clue block (+180 s cap)
        spec['diagnostics'] = True
        cap += VALIDATION_EXTRA_S
    request = GradingRequest(task=FAMILY, spec=spec,
                             scope=dict(env=TTD_ENV, contract=CONTRACT, episode=episode), request_id=request_id,
                             admission_timeout_s=7200, time_cap_s=cap)
    return transport.grade_sync(request), hit


def grade_code(code, episode, grade=grade_farm):
    """Screen one source on one episode: the row the loop trains on (reward, u, feedback under its header)."""
    S.window(episode)
    check_loop_episodes((episode,))
    # a diagnostics (v4 validation) grade has its own request id: a plain grade of the window never stands in for it
    # 'diagnostics2': validation grades made before the farm passed the flag through (12-13 <= 19:xxZ) were plain
    # grades under the old replica id; the new id never reuses them.
    key = cache_key(code, episode, replica='diagnostics2' if diagnostics_episode(episode) else None)
    rejected = static_check(code)
    if rejected:
        block = static_feedback(*rejected)
        return result_row(dict(status='compile_error', summary=dict(failure=dict(message=rejected[0]))), block, key,
                          episode=episode)
    result, hit = grade(code, key, episode)
    row = result_row(result, feedback_block(result), key, hit, episode=episode)
    if row.get('digest') is not None:
        save_digest(code, episode, row['digest'], row.get('calibration'))
    return row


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


# ---- v4 tree loop (TTD_JS_LOOP=tree) --------------------------------------------------------------

# Per-rule store of the v4 evaluator's per-stretch digests (result['digest'], per-day lists ~15 KB per stretch) and
# validation grades, content-addressed by source sha256: <dir>/<sha>.json = {code, digests: {window: digest},
# validation: {...}}. Grades are bitwise reproducible on one chip type, so the store is never stale; it lives on the
# trainer host (JANESTREET_DIGEST_DIR, default <run log_path>/js_digests set by the env) and survives restarts, so the
# pool snapshot stays small (states keep only the sha of their parent). In memory when no directory is set.
_STORE = {}
_STORE_LOCK = threading.Lock()
_STORE_DIR = [os.environ.get('JANESTREET_DIGEST_DIR') or None]


def source_sha(code):
    return hashlib.sha256((code or '').encode()).hexdigest()


def set_digest_dir(path):
    if path and not _STORE_DIR[0]:
        from pathlib import Path
        Path(path).mkdir(parents=True, exist_ok=True)
        _STORE_DIR[0] = str(path)


def _store_path(sha):
    from pathlib import Path
    return Path(_STORE_DIR[0]) / f'{sha}.json' if _STORE_DIR[0] else None


def load_entry(sha):
    """{code, digests, validation} of a rule by source sha (memory, then disk), or None."""
    with _STORE_LOCK:
        if sha in _STORE:
            return _STORE[sha]
    path = _store_path(sha)
    if path is not None and path.is_file():
        try:
            entry = json.loads(path.read_text())
        except ValueError:
            return None
        with _STORE_LOCK:
            _STORE.setdefault(sha, entry)
            return _STORE[sha]
    return None


def _update_entry(code, **fields):
    sha = source_sha(code)
    entry = load_entry(sha) or dict(code=code, digests={}, validation=None)
    with _STORE_LOCK:
        entry = _STORE.setdefault(sha, entry)
        for key, value in fields.items():
            if key == 'digests':
                entry['digests'].update(value)
            else:
                entry[key] = value
        snapshot = json.dumps(entry, separators=(',', ':'), default=float)
    path = _store_path(sha)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)   # JANESTREET_DIGEST_DIR from the env is never created elsewhere
        tmp = path.with_name(f'{path.name}.{threading.get_ident()}.tmp')
        tmp.write_text(snapshot)
        os.replace(tmp, path)
    return entry


def save_digest(code, episode, digest, calibration=None):
    fields = dict(digests={episode: digest})
    if calibration:
        entry = load_entry(source_sha(code)) or {}
        fields['calibration'] = dict(entry.get('calibration') or {}, **{episode: calibration})
    _update_entry(code, **fields)


def calibration_of(sha, episode):
    entry = load_entry(sha) if sha else None
    return ((entry or {}).get('calibration') or {}).get(episode)


def digest_of(sha, episode):
    entry = load_entry(sha) if sha else None
    return ((entry or {}).get('digests') or {}).get(episode)


def reward_from_u(u):
    """The reward and tree value of a u (here the hidden-test mean): max(1e-6, sigmoid(4 (u - 1)))."""
    import math
    u = float(u)
    if not math.isfinite(u) or 4.0 * (1.0 - u) > 700.0:   # as jsonline/run.py reward_from: the floor, no exp
        return 1e-6
    return max(1e-6, 1.0 / (1.0 + math.exp(-4.0 * (u - 1.0))))


def failure_reason(row):
    """A short, model-facing reason for a failed grade (the "Already tried" list)."""
    status = row.get('status') or 'failed'
    message = (row.get('msg') or '').split(': ', 1)[-1] if status != 'ok' else ''
    text = message.lower()
    if 'passes' in text and 'limit' in text:
        return 'over the pass limit'
    if 'characters' in text and 'cap' in text:
        return f'over the {CODE_CHAR_CAP:,}-character limit'
    if 'size of params' in text:
        return 'memory over the limit'
    if status == 'timeout':
        return 'over the time limit'
    if status == 'nondeterministic':
        return 'not deterministic'
    first = message.strip().split('\n', 1)[0][:90]
    return f'{status}: {first}' if first else status


def grade_test(code, grade=grade_farm):
    """Grade one source on both hidden-test stretches (in parallel). A failure on either is a failure.

    Returns dict(ok, u={episode: u}, u_test, reward, rows, failed, status, reason, msg)."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=len(TEST)) as pool:
        rows = dict(zip(TEST, pool.map(lambda name: grade_code(code, name, grade), TEST)))
    failed = [name for name in TEST if not rows[name]['correctness']]
    us = {name: rows[name]['u'] for name in TEST}
    if failed:
        bad = rows[failed[0]]
        return dict(ok=False, u=us, u_test=None, reward=0.0, rows=rows, failed=failed, status=bad['status'],
                    reason=failure_reason(bad), msg=f"hidden test {failed[0]}: {bad['msg']}")
    u_test = float(np.mean([us[name] for name in TEST]))
    reward = reward_from_u(u_test)
    return dict(ok=True, u=us, u_test=u_test, reward=reward, rows=rows, failed=[], status='ok', reason='',
                msg=f'u_test {u_test:.5f} ({", ".join(f"{n} {us[n]:.5f}" for n in TEST)}), reward {reward:.4f}')


TEST_MARK = '### test '


def test_header(u_test, delta=None, parent_u_test=None, parent_sha=None):
    """First observation line of a v4 rule: its hidden-test mean, its change from the rule it was edited from, and that
    rule's source sha256 (its digests, for the clue block's comparison with the earlier rule)."""
    def f(x):
        return '' if x is None else repr(float(x))
    return (f'{TEST_MARK}u_test={f(u_test)} delta={f(delta)} parent_u_test={f(parent_u_test)} '
            f'parent_sha={parent_sha or ""}')


def parse_test(observation):
    """dict(u_test, delta, parent_u_test, parent_sha) from a v4 observation (None where absent)."""
    for line in (observation or '').split('\n'):
        if line.startswith(TEST_MARK):
            fields = dict(part.split('=', 1) for part in line[len(TEST_MARK):].split() if '=' in part)
            out = {k: (float(fields[k]) if fields.get(k) else None) for k in ('u_test', 'delta', 'parent_u_test')}
            out['parent_sha'] = fields.get('parent_sha') or None
            return out
    return dict(u_test=None, delta=None, parent_u_test=None, parent_sha=None)


def u_test_of(state):
    """Hidden-test mean of a v4 state: the mean of its construction [u_p1097, u_p1197]."""
    c = getattr(state, 'construction', None)
    if not c or len(c) != len(TEST) or any(x is None for x in c):
        return None
    return float(np.mean([float(x) for x in c]))


def parent_state_code(state):
    return getattr(state, 'code', None) or ''          # every v4 state (roots included) carries its source


def grade_tree_child(code, parent_state, grade=grade_farm):
    """The v4 reward row of one child: hidden-test grade, reward = tree value, change from the parent."""
    out = grade_test(code, grade)
    parent_u = u_test_of(parent_state)
    delta = out['u_test'] - parent_u if out['ok'] and parent_u is not None else None
    metrics = {'janestreet/status': out['status'] or 'unknown', 'janestreet/loop': 'tree',
               'janestreet/failed_stretch': out['failed'][0] if out['failed'] else '',
               'janestreet/failure_reason': out['reason']}
    for name in TEST:
        rm = out['rows'][name]['metrics'] or {}
        metrics[f'janestreet/cache_hit/{name}'] = bool(rm.get('janestreet/cache_hit'))
        metrics[f'janestreet/contract_json/{name}'] = rm.get('janestreet/contract_json', '')
        for key in ('grade_seconds', 'admission_wait_seconds'):
            if rm.get('janestreet/' + key) is not None:
                metrics[f'janestreet/{key}/{name}'] = float(rm['janestreet/' + key])
        if out['rows'][name]['correctness'] and out['rows'][name]['u'] is not None:
            metrics[f'janestreet/u/{name}'] = float(out['rows'][name]['u'])
    if out['ok']:
        metrics['janestreet/u_test'] = out['u_test']
        if parent_u is not None:
            metrics['janestreet/parent_u_test'] = parent_u
        if delta is not None:
            metrics['janestreet/delta_u_test'] = float(delta)
    stdout = '\n'.join([test_header(out['u_test'], delta, parent_u, source_sha(parent_state_code(parent_state)))] +
                       [header(name, out['rows'][name]['weighted_r2'], out['rows'][name]['u']) for name in TEST])
    return dict(reward=out['reward'] if out['ok'] else 0.0, correctness=1.0 if out['ok'] else 0.0,
                raw_score=out['reward'] if out['ok'] else 0.0, msg=out['msg'],
                result_construction=[out['u'][name] for name in TEST] if out['ok'] else None,
                stdout=stdout, metrics=metrics, u_test=out['u_test'], delta_u_test=delta, status=out['status'],
                reason=out['reason'])


_VALIDATION = {}
_VALIDATION_LOCK = threading.Lock()


def grade_validation(code, grade=grade_farm):
    """The validation-stretch grade of one rule (clue block, never a reward), once per source: cached in this
    process and in the digest store (survives restarts); concurrent calls for one source (the eager prefetch and a
    draw) share one grade. Returns a JSON-able dict(ok, status, u, r2, r2_base, r2_noadapt, calibration, feedback,
    reason, daily_sse, daily_energy)."""
    from concurrent.futures import Future
    key = source_sha(code)
    with _VALIDATION_LOCK:
        hit = _VALIDATION.get(key)
        if isinstance(hit, dict):
            return dict(hit)
        if hit is None:
            stored = (load_entry(key) or {}).get('validation')
            if stored:
                _VALIDATION[key] = stored
                return dict(stored)
            _VALIDATION[key] = mine = Future()
        else:
            mine = None
    if mine is None:                       # another thread is grading this source: wait for it
        return dict(hit.result())
    try:
        out = _grade_validation(code, key, grade)
    except BaseException as exc:
        with _VALIDATION_LOCK:
            _VALIDATION.pop(key, None)
        mine.set_exception(exc)
        raise
    with _VALIDATION_LOCK:
        _VALIDATION[key] = out
    _update_entry(code, validation=out)
    mine.set_result(out)
    return dict(out)


def _grade_validation(code, key, grade):
    row = grade_code(code, VALIDATION, grade)
    ok = bool(row['correctness'])
    calibration = row.get('calibration') or {}
    blocks = split_blocks(row['stdout'])
    daily = row.get('daily') or (None, None)
    out = dict(ok=ok, status=row['status'], episode=VALIDATION, u=row['u'] if ok else None,
               r2=row['weighted_r2'] if ok else None, r2_base=calibration.get('r2_base'),
               r2_noadapt=calibration.get('r2_noadapt'),
               feedback=(blocks.get(VALIDATION) or {}).get('feedback', ''), reason='' if ok else failure_reason(row),
               daily_sse=daily[0], daily_energy=daily[1], source_sha256=key, calibration=calibration)
    return out


def validate_states(states, step, grade=grade_farm, prefetch=False):
    """Loop hook (ttt_discover.rl.parent_validation): give every picked parent its validation grade (once per rule:
    a state already holding one is not regraded) and the current step (transient ``js_step``, the cut-off of its
    "Already tried" list). Returns dict(graded, failed=[ids whose validation failed]). A start rule (timestep -1)
    failing its validation stretch is a hard error."""
    from concurrent.futures import ThreadPoolExecutor
    unique = list({s.id: s for s in states}.values())
    if not prefetch:                       # the eager prefetch never sets a prompt's step
        for s in unique:
            s.js_step = step
    todo = [s for s in unique if not getattr(s, 'validation', None)]
    if todo:
        with ThreadPoolExecutor(max_workers=len(todo)) as pool:
            results = list(pool.map(lambda s: grade_validation(s.code or initial_rule(), grade), todo))
        for s, v in zip(todo, results):
            s.validation = dict(v, step=step)
    failed = [s for s in unique if not s.validation.get('ok')]
    for s in failed:
        if s.timestep != -1:
            s.value = 0.0                  # coordinator 12-13: a rule failing validation is a failure (value 0)
    roots = [s for s in failed if s.timestep == -1]
    if roots and not prefetch:
        raise RuntimeError(f'janestreet: a start rule fails its validation stretch {VALIDATION}: '
                           f'{roots[0].validation.get("reason")}')
    return dict(graded=len(todo), failed=[s.id for s in failed])


# ---- v4: the "Already tried" list and the CHANGE: line --------------------------------------------

CHANGE_MAX_CHARS = 160
NO_CHANGE = '(no CHANGE line)'
_TRIED_LOCK = threading.Lock()


def answer_text(content, family=None):
    """The answer part of a reply (after the model's thinking, as answer_only_code splits it)."""
    family = (family if family is not None else os.environ.get('TTD_ANSWER_MODEL_FAMILY', '')).strip().lower()
    separator = {'qwen': '</think>', 'gemma': '<channel|>', 'gptoss': '<|channel|>final<|message|>'}.get(family)
    if separator and separator in (content or ''):
        return content.rsplit(separator, 1)[-1]
    return content or ''


def parse_change(content, family=None):
    """The one-line CHANGE: tag of a reply (first such line of the answer, outside code), or None."""
    import re
    text = answer_text(content, family)
    text = re.sub(r'```.*?(```|$)', '', text, flags=re.DOTALL)       # never read a line inside code
    m = re.search(r'^[ \t>*_#-]*CHANGE[*_ \t]*:[*_ \t]*(.+?)\s*$', text, flags=re.MULTILINE | re.IGNORECASE)
    if not m:
        return None
    change = ' '.join(m.group(1).replace('**', '').split()).strip(' *_`')
    if not change:
        return None
    return change if len(change) <= CHANGE_MAX_CHARS else change[:CHANGE_MAX_CHARS - 3].rstrip() + '...'


def record_tried(parent_state, step, change, delta, status, reason, member=None):
    """Append one child to its parent's ``tried`` list (on the sampler's own State, so the pool snapshot of the
    next step holds it and a resume never sees the children of a batch it re-runs)."""
    entry = dict(step=int(step), change=change or NO_CHANGE, status=status or 'unknown',
                 delta=None if delta is None else round(float(delta), 6), reason=reason or '')
    if member:
        entry['member'] = member
    with _TRIED_LOCK:
        if getattr(parent_state, 'tried', None) is None:
            parent_state.tried = []
        parent_state.tried.append(entry)
    return entry


def select_tried(entries, before_step, limit=TRIED_MAX):
    """Up to ``limit`` earlier children (step < before_step): the best 3 and worst 2 by hidden-test change, up to
    3 failures (distinct reasons, newest first), then the most recent to fill. Returns (picked, n_ok, n_failed);
    picked = scored ones by change (best first), then failures (newest first)."""
    earlier = [dict(e, _i=i) for i, e in enumerate(entries or []) if int(e.get('step', 0)) < before_step]
    is_ok = lambda e: e.get('status') == 'ok' and e.get('delta') is not None  # noqa: E731
    ok = [e for e in earlier if is_ok(e)]
    bad = [e for e in earlier if not is_ok(e)]
    chosen = {}

    def take(items, n):
        for e in items:
            if n <= 0 or len(chosen) >= limit:
                return
            if e['_i'] not in chosen:
                chosen[e['_i']] = e
                n -= 1

    by_delta = sorted(ok, key=lambda e: (e['delta'], e['_i']), reverse=True)
    take(by_delta, 3)
    take(list(reversed(by_delta)), 2)
    seen, failures = set(), []
    for e in sorted(bad, key=lambda e: e['_i'], reverse=True):
        if e.get('reason') not in seen:
            seen.add(e.get('reason'))
            failures.append(e)
    take(failures, 3)
    take(sorted(earlier, key=lambda e: e['_i'], reverse=True), limit)
    picked = sorted((e for e in chosen.values() if is_ok(e)), key=lambda e: (e['delta'], e['_i']), reverse=True) + \
        sorted((e for e in chosen.values() if not is_ok(e)), key=lambda e: e['_i'], reverse=True)
    return [{k: v for k, v in e.items() if k != '_i'} for e in picked], len(ok), len(bad)


def render_tried(entries, before_step, limit=TRIED_MAX):
    picked, n_ok, n_bad = select_tried(entries, before_step, limit)
    if not picked:
        return 'None yet: this is the first time this rule is edited.'
    lines = [f'{n_ok + n_bad} earlier edits of this rule: {n_ok} scored, {n_bad} failed.'
             + (' Shown: the best, the worst, failures and the most recent.' if len(picked) < n_ok + n_bad else '')]
    for e in picked:
        if is_scored(e):
            lines.append(f"- {e['change']}: {e['delta']:+.3f}")
        else:
            lines.append(f"- {e['change']}: failed, {e.get('reason') or e.get('status')}")
    return '\n'.join(lines)


def is_scored(entry):
    return entry.get('status') == 'ok' and entry.get('delta') is not None


PARENT_TREE = '''
## The rule to edit
Here is the rule we ran (the parent):
```python
{PARENT_CODE}
```

## Feedback on the parent rule
Scores: 0 = never updating the networks, 1 = the baseline daily update.
"Earlier rule" = the rule this one was edited from.

### Reward (hidden test days; score only)
{TEST_LINE}
In this run the reward uses the score averaged over two hidden stretches of days: your rule
is graded there and you never see more than this one number.

### Clues (validation days: different days, not part of the reward)
Use these to understand the rule. A change that only helps here does not count.
{VALIDATION_LINE}

{VALIDATION_FEEDBACK}

### Already tried from this rule (change in the hidden-test score for each)
{TRIED}
'''

RETURN_TREE = """
## What to return
Start your reply with one line:
CHANGE: <your edit in at most 15 words>
It is listed, with its hidden-test result, the next time this rule is edited, so name the
edit plainly (what changed, from what to what). Then up to five sentences on why it should
help. Then one ```python block that defines `init_memory` and `adapt`, with any helpers and
imports. The last such block in your reply is the one used.

Two limits decide whether your reply is graded at all:
- **At most {SOURCE_CAP} characters** in that block. Comments, blank lines and docstrings count.
  The rule above is {PARENT_CHARS} characters, so you have room, but only if you stay terse:
  rules over the cap are rejected unread and score 0.
- **At most {PASS_CAP} passes per network per morning.** `loss_and_grad` costs 1 and `forward`
  0.35, so count them before you add a replayed day or an extra step: the rule above already
  uses {PARENT_PASSES}. Over the cap the whole run fails and scores 0.
"""


PARENT_CODE_TREE = '''
## The rule to edit
Here is the rule we ran (the parent):
```python
{PARENT_CODE}
```
'''


# The grade result's 'calibration' is a SUMMARY (r2_base, r2_noadapt, first, last, pass_cap, device_kind, jax_version,
# sha256); render_v4 needs the full calibration file (base_day_sse/energy, noadapt_day_sse, tercile_cutoffs). The full
# files are shipped in the client bundle (calibration_v4/, not in the family hash: .json) and verified against the
# summary's sha256 (= sha256 of the file the farm graded with); fallback: the bucket copy. A mismatch is a hard error.
CALIBRATION_DIR = S.HERE / 'calibration_v4'
_FULL_CAL = {}
_FULL_CAL_LOCK = threading.Lock()


def full_calibration(name, summary):
    """The full calibration dict of window ``name`` whose bytes hash to ``summary['sha256']`` (cached per (name, sha))."""
    from pathlib import Path
    want = (summary or {}).get('sha256')
    if not want:
        raise RuntimeError(f'janestreet: grade of {name} carries no calibration sha256: {summary}')
    key = (name, want)
    with _FULL_CAL_LOCK:
        if key in _FULL_CAL:
            return _FULL_CAL[key]
    rel = S.window(name)['calibration']                      # e.g. calibration/v4/t1097-1098-1197.json
    local = CALIBRATION_DIR / Path(rel).name
    data = local.read_bytes() if local.is_file() else b''
    if hashlib.sha256(data).hexdigest() != want:
        import subprocess
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / Path(rel).name
            r = subprocess.run(['gcloud', 'storage', 'cp', '-q', f'{S.BUCKET}/{rel}', str(dst)],
                               capture_output=True, text=True, timeout=300)
            data = dst.read_bytes() if r.returncode == 0 and dst.is_file() else b''
        got = hashlib.sha256(data).hexdigest()
        if got != want:
            raise RuntimeError(f'janestreet: calibration of {name} does not match the farm\'s (sha256 {got[:16]} != '
                               f'{want[:16]}; shipped {local.name}, bucket {S.BUCKET}/{rel})')
    full = json.loads(data)
    for k in ('base_day_sse', 'base_day_energy', 'noadapt_day_sse', 'r2_base', 'r2_noadapt'):
        if k not in full:
            raise RuntimeError(f'janestreet: calibration of {name} lacks {k}')
    with _FULL_CAL_LOCK:
        _FULL_CAL[key] = full
    return full


def ensure_digests(code):
    """({window: digest}, {window: calibration}) of one rule on the hidden-test and validation stretches. Missing ones
    (a restart without JANESTREET_DIGEST_DIR, an evicted store) are regraded: transport cache hits in-process, else a
    real grade, bitwise identical on one chip type. A failed grade leaves None."""
    sha = source_sha(code)
    windows = TEST + (VALIDATION,)
    missing = [w for w in windows if digest_of(sha, w) is None or calibration_of(sha, w) is None]
    for w in missing:
        row = grade_code(code, w)                       # stores digest + calibration when ok
        if row.get('correctness') and row.get('digest') is None:
            return {w: None for w in windows}, {w: None for w in windows}
    return {w: digest_of(sha, w) for w in windows}, {w: calibration_of(sha, w) for w in windows}


def v4_feedback(state, before_step):
    """The parent's feedback section rendered by envsjs's v4 evaluator (jsonline.feedback.render_v4: hidden-test
    score, validation clue block, both against the earlier rule, and the tried list), or None when the vendored
    evaluator has no render_v4 or a digest is missing (the caller falls back to the loop's own rendering)."""
    from .evaluator.jsonline import feedback as FB
    render_v4 = getattr(FB, 'render_v4', None)
    if render_v4 is None:
        return None
    sha = source_sha(state.code or initial_rule())
    parent_sha = parse_test(state.observation).get('parent_sha') if state.timestep != -1 else None
    code = state.code or initial_rule()
    own, cal = ensure_digests(code)
    if any(v is None for v in own.values()) or any(c is None for c in cal.values()):
        return None
    prev = {}
    if parent_sha:
        entry = load_entry(parent_sha) or {}
        # the earlier rule's digests; regraded from its stored source if a stretch is missing (bitwise reproducible);
        # without any entry (should not happen: every parent was graded as a rule) it is compared with the baseline
        prev = ensure_digests(entry['code'])[0] if entry.get('code') else {}
    prev = {w: d for w, d in prev.items() if d is not None}
    picked, _, _ = select_tried(getattr(state, 'tried', None) or [], before_step)
    # each entry carries a delta or a failure text (render_v4 refuses (text, None, None))
    tried = [(e['change'], e['delta'] if is_scored(e) else None,
              None if is_scored(e) else (e.get('reason') or e.get('status') or 'failed')) for e in picked]
    cal = {w: full_calibration(w, cal[w]) for w in cal}      # summaries -> verified full calibration files
    return render_v4(validation=own[VALIDATION], validation_calibration=cal[VALIDATION],
                     tests=[(own[w], prev.get(w), cal[w]) for w in TEST],
                     validation_parent=prev.get(VALIDATION), tried=tried)


def render_prompt_v4(code, feedback_text):
    close = RETURN_TREE
    for key, value in dict(SOURCE_CAP=f'{CODE_CHAR_CAP:,}', PASS_CAP=f'{S.PASS_CAP:g}',
                           PARENT_CHARS=f'{len(code.strip()):,}', PARENT_PASSES=f'{passes_of(code):g}').items():
        close = close.replace('{' + key + '}', value)
    parent = PARENT_CODE_TREE.replace('{PARENT_CODE}', code.strip('\n'))
    return base_prompt() + parent + '\n' + feedback_text.strip('\n') + '\n' + close


def render_prompt_tree(code, u_test, delta, validation, tried_text):
    test_line = f'Score {u_test:.3f}.' if u_test is not None else 'Score n/a.'
    if delta is not None:
        test_line += f' Change from the earlier rule: {delta:+.3f}.'
    v = validation or {}
    if v.get('ok'):
        validation_line = (f"Score {v['u']:.3f} (weighted R² {r2_text(v.get('r2'))}; baseline "
                           f"{r2_text(v.get('r2_base'))}, never updating {r2_text(v.get('r2_noadapt'))}).")
    else:
        validation_line = f"Failed: {v.get('reason') or v.get('status')}."
    parent = PARENT_TREE
    for key, value in dict(TEST_LINE=test_line, VALIDATION_LINE=validation_line).items():
        parent = parent.replace('{' + key + '}', value)
    # code, feedback and the tried list last: their own braces are never placeholders
    parent = parent.replace('{TRIED}', tried_text.strip('\n')).replace(
        '{VALIDATION_FEEDBACK}', (v.get('feedback') or '').strip('\n')).replace('{PARENT_CODE}', code.strip('\n'))
    close = RETURN_TREE
    for key, value in dict(SOURCE_CAP=f'{CODE_CHAR_CAP:,}', PASS_CAP=f'{S.PASS_CAP:g}',
                           PARENT_CHARS=f'{len(code.strip()):,}', PARENT_PASSES=f'{passes_of(code):g}').items():
        close = close.replace('{' + key + '}', value)
    return base_prompt() + parent + close


def root_rule_paths():
    """v4 start pool: the baseline rule (settings.SEED_RULE) and JANESTREET_INITIAL_RULE, or the comma list
    JANESTREET_ROOT_RULES (paths; relative = to the tree root). Distinct sources only, in that order."""
    from pathlib import Path
    spec = (os.environ.get('JANESTREET_ROOT_RULES') or '').strip()
    paths = [] if spec else [Path(S.SEED_RULE), initial_rule_path()]
    for item in filter(None, (x.strip() for x in spec.split(','))):
        p = Path(item)
        paths.append(p if p.is_absolute() else S.HERE.parents[2] / p)
    out, seen = [], set()
    for p in paths:
        if not p.is_file():
            raise RuntimeError(f'janestreet root rule {p} is not a file')
        code = p.read_text()
        if code not in seen:
            seen.add(code)
            out.append(p)
    return out


def check_root_u(path, us, values=None):
    """Start-rule check for v4 roots. The baseline rule must give u = 1 (+-1e-6) on every stretch (its own
    calibration). Others: TTD_JS_ROOT_EXPECT_U = 'stem:u_p1097,u_p1197,u_p1297;...' (file stem), tolerance
    TTD_JS_INITIAL_EXPECT_TOL (default 0.002); a root without an entry is not checked."""
    from pathlib import Path
    episodes = TEST + (VALIDATION,)
    want = {}
    spec = values if values is not None else os.environ.get('TTD_JS_ROOT_EXPECT_U', '')
    for item in filter(None, (x.strip() for x in spec.split(';'))):
        name, nums = item.split(':', 1)
        want[name.strip()] = [float(x) for x in nums.split(',')]
    if Path(path).resolve() == Path(S.SEED_RULE).resolve():
        expect, tol = [1.0] * len(episodes), 1e-6
    elif Path(path).stem in want:
        expect, tol = want[Path(path).stem], float(os.environ.get('TTD_JS_INITIAL_EXPECT_TOL', '0.002'))
        if len(expect) != len(episodes):
            raise ValueError(f'TTD_JS_ROOT_EXPECT_U {Path(path).stem}: need {len(episodes)} values {episodes}')
    else:
        return
    bad = {n: (us.get(n), w) for n, w in zip(episodes, expect) if us.get(n) is None or abs(float(us[n]) - w) > tol}
    if bad:
        raise RuntimeError(f'janestreet: start rule {Path(path).name} does not reproduce its recorded u '
                           f'(got, want): {bad}')


_ROOTS = []
_ROOTS_LOCK = threading.Lock()


def root_states(grade=grade_farm):
    """The v4 start pool as fresh States: each root graded on the hidden-test stretches (value = reward) and on
    the validation stretch (it is a parent from step 0). Grades are cached for this process."""
    from concurrent.futures import ThreadPoolExecutor
    with _ROOTS_LOCK:
        if not _ROOTS:
            paths = root_rule_paths()
            for path in paths:
                rejected = static_check(path.read_text())
                if rejected:
                    raise RuntimeError(f'janestreet root rule {path} is not a gradable rule: {rejected[0]}')

            def one(path):
                code = path.read_text()
                test = grade_test(code, grade)
                if not test['ok']:
                    raise RuntimeError(f'janestreet root rule {path.name} fails its hidden-test grade: {test["msg"]}')
                validation = grade_validation(code, grade)
                if not validation['ok']:
                    raise RuntimeError(f'janestreet root rule {path.name} fails its validation stretch: '
                                       f'{validation["reason"]}')
                check_root_u(path, dict(test['u'], **{VALIDATION: validation['u']}))
                return dict(code=code, path=str(path), test=test, validation=validation)

            with ThreadPoolExecutor(max_workers=len(paths)) as pool:
                _ROOTS.extend(pool.map(one, paths))
        roots = list(_ROOTS)
    states = []
    for r in roots:
        t = r['test']
        states.append(State(timestep=-1, code=r['code'], value=t['reward'],
                            construction=[t['u'][name] for name in TEST],
                            observation='\n'.join([test_header(t['u_test'])] + [
                                header(name, t['rows'][name]['weighted_r2'], t['u'][name]) for name in TEST]),
                            tried=[], validation=dict(r['validation'], step=-1)))
    return states


class JaneStreetReward(BaseRewardEvaluator):
    def __init__(self, problem_type='', log_dir='', eval_timeout=None, num_cpus_per_task=1, eval_backend=None):
        backend = (eval_backend or os.environ.get('TTD_EVAL_BACKEND', 'farm')).lower()
        if backend not in ('farm', 'hybrid'):
            raise ValueError('Jane Street grades only on its TPU farms (TTD_EVAL_BACKEND=farm)')

    def get_reward(self, code, state):
        if loop_mode() == 'tree':
            return grade_tree_child(code, state)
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
    # 'rotation' (v2: PUCT tree of promoted programs), 'champion' (v3: ttt_discover.rl.champion) or 'tree' (v4: v1's
    # PUCT tree, every child on the hidden-test stretches, validation for parents), from TTD_JS_LOOP.
    loop = loop_mode()
    episode_rotation = () if loop == 'tree' else PRACTICE
    # v4: the start rules stay parent candidates for the whole run (PUCTSampler: roots_eligible).
    puct_roots_eligible = loop == 'tree'
    # v4 loop hooks, None for the v2/v3 loops (the loop then behaves as before): the start pool
    # (PUCTSampler.make_initial_states: the distinct start rules, graded) and the parent validation before prompts
    # (ttt_discover.rl.parent_validation.draw_parents).
    create_initial_states = staticmethod(lambda problem_type='': root_states()) if loop == 'tree' else None
    validate_parents = staticmethod(validate_states) if loop == 'tree' else None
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
        if cls.loop == 'tree':
            return root_states()[0]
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
        if self.loop == 'tree':
            return self._tree_question()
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

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.loop == 'tree' and getattr(self.config, 'log_path', ''):
            set_digest_dir(os.path.join(self.config.log_path, 'js_digests'))

    def _tree_question(self):
        """v4 prompt, rendered once per env (the base class re-asks for it when logging metrics): the parent, its
        hidden-test score, its validation clue block and its earlier children before this step."""
        cached = getattr(self, '_question', None)
        if cached is not None:
            return cached
        state = self.initial_state
        if not getattr(state, 'validation', None):
            raise RuntimeError('janestreet v4: the parent has no validation grade; the loop must call '
                               'validate_parents (ttt_discover.rl.parent_validation) before building prompts')
        step = getattr(state, 'js_step', None)
        if step is None:
            raise RuntimeError('janestreet v4: the parent has no js_step (set by validate_parents)')
        code = state.code or initial_rule()
        feedback = v4_feedback(state, step)
        if feedback is not None:
            self._question = render_prompt_v4(code, feedback)
            return self._question
        if getattr(S, 'VALIDATION', None) is not None:
            raise RuntimeError('janestreet v4: the v4 evaluator is vendored but a digest of the parent (or of its '
                               'earlier rule) is missing; refusing to fall back to the old clue block')
        test = parse_test(state.observation)
        u_test = u_test_of(state)
        self._question = render_prompt_tree(state.code or initial_rule(), u_test, test['delta'], state.validation,
                                            render_tried(getattr(state, 'tried', None) or [], step))
        return self._question

    async def check_answer(self, parsed_code, step):
        self._answer_step = step
        return await super().check_answer(parsed_code, step)

    def _build_metrics(self, outs, correct_format, message, parsed_code):
        metrics = super()._build_metrics(outs, correct_format, message, parsed_code)
        metrics.update({k: v for k, v in (outs.metrics or {}).items() if isinstance(v, (int, float, str, bool))})
        if self.loop == 'tree':
            self._record_tried(outs, message, parsed_code, metrics)
        return metrics

    def _record_tried(self, outs, message, parsed_code, metrics):
        """v4: one entry on the parent's "Already tried" list per child that produced code (graded or rejected
        before grading); a reply without a python block is not an edit and is not listed."""
        change = parse_change(message.get('content') or '')
        metrics['janestreet/change_line'] = 1.0 if change else 0.0
        if not (parsed_code or '').strip():
            return
        m = outs.metrics or {}
        ok = bool(outs.correctness)
        delta = m.get('janestreet/delta_u_test') if ok else None
        status = 'ok' if ok else (m.get('janestreet/status') or 'failed')
        reason = '' if ok else (m.get('janestreet/failure_reason') or failure_reason(dict(status=status, msg=outs.msg)))
        step = getattr(self.initial_state, 'js_step', None)
        record_tried(self.initial_state, step if step is not None else getattr(self, '_answer_step', 0), change,
                     delta, status, reason, member=getattr(self.config, 'member_tag', None))
