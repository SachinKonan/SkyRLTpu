"""HorizonMath thin-triangle Kakeya-128 (``TTD_ENV=kakeya_thin_triangles``), client side.

Written like the Erdős math family: the model writes a zero-argument ``run()`` that returns the 128
intercepts; the environment prepends ``import numpy as np``, the exact source of the grader's
``kakeya_area``/``union_length`` (``kakeya_verify``) and ``parent_intercepts`` (the parent state's
verified intercepts), and grades the program on the ``kakeya`` family. That family's runner executes
it sandboxed (bubblewrap: no network, nothing writable), reads the intercepts back as bounded numeric
JSON and, in the trusted parent, recomputes the float64 area, rechecks it in exact rational
arithmetic and builds the feedback tables. Here the client recomputes the float64 area once more
with its own copy of the validator, maps it to the reward and renders the v4 feedback block.

    reward = max(1e-6, K / (K + A)), K = 191403/1605632 (Keich), A = the float64 union area,
    valid only if the exact recheck agrees to 1e-12; every invalid status gets 0.

Settings (environment): KAKEYA_BUDGET_S (candidate wall budget, default DEFAULT_BUDGET_S = 300), KAKEYA_VERIFY_S (60),
KAKEYA_CLIENT_EXACT=1 (repeat the exact recheck on the client too; ~1 s of client CPU each).
TTD_EVAL_BACKEND=hybrid|farm grades through ``tpu.science.grading_transport``; ``local`` runs the
same sandboxed runner in a subprocess here (development and tests; no Ray, no core pool).
"""
import ast
import hashlib
import math
import os
from pathlib import Path
import re
import tempfile

import numpy as np
from ttt_discover import Environment, State
from ttt_discover.environments.base_reward_evaluator import BaseRewardEvaluator

from . import kakeya_verify as kv

TTD_ENV = 'kakeya_thin_triangles'
FAMILY = 'kakeya'
CONTRACT = 'kakeya-v1'
ENTRYPOINT = 'run'
CODE_CHAR_CAP = 12000
MAX_LITERAL_ITEMS = 32
ALLOWED_IMPORTS = ('numpy', 'scipy', 'math', 'random', 'time', 'itertools', 'functools', 'heapq', 'collections')
BANNED_CALLS = frozenset({'exec', 'eval', 'compile', 'open', '__import__', 'input', 'breakpoint'})
BANNED_ATTRIBUTES = frozenset({'__globals__', '__builtins__', '__subclasses__', '__code__', '__closure__',
                               '__getattribute__', '__dict__', '__bases__', '__mro__', '__loader__', '__spec__'})
BLOB = re.compile(r'[A-Za-z0-9+/=_-]{160,}|[0-9a-fA-F]{96,}')
PROMPT_TOKEN_TARGET = 6000


# Per-candidate wall budget: HorizonMath's own sandbox timeout (the conditions of the 0.1091480 bar).
DEFAULT_BUDGET_S = 300


def budget_seconds():
    return int(os.environ.get('KAKEYA_BUDGET_S') or DEFAULT_BUDGET_S)


def verify_seconds():
    return int(os.environ.get('KAKEYA_VERIFY_S', '60'))


def family_limits():
    """(cpus, reserved GiB, kill GiB) the prompt promises: the profile's family spec when exported."""
    import json
    families = json.loads(os.environ.get('SKYRL_GRADING_FAMILIES') or '{}')
    spec = families.get(FAMILY) or {}
    from tpu.swarm.ray_train.config import KAKEYA_CPUS, KAKEYA_KILL_GIB, KAKEYA_RESERVED_GIB
    return (int(spec.get('cpus', KAKEYA_CPUS)), int(spec.get('memory_gib', KAKEYA_RESERVED_GIB)),
            int(spec.get('memory_max_gib', KAKEYA_KILL_GIB)))


# ---- static checks (before anything runs) --------------------------------------------------------

def _numeric_literal(node):
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        node = node.operand
    return isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool)


def static_check(code):
    """None, or (message, fix hint) for a source that is rejected before it runs."""
    if len(code) > CODE_CHAR_CAP:
        return (f'source is {len(code):,} characters; the cap is {CODE_CHAR_CAP:,}',
                'shorten the program; the whole answer must fit in about 6,000 tokens')
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return (f'SyntaxError: {exc.msg} (line {exc.lineno})', None)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or '']
            if isinstance(node, ast.ImportFrom) and node.level:
                return (f'relative import at line {node.lineno}', None)
            for name in names:
                if name.split('.')[0] not in ALLOWED_IMPORTS:
                    return (f'import of {name!r} at line {node.lineno} is not allowed',
                            'allowed imports: ' + ', '.join(ALLOWED_IMPORTS))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in BANNED_CALLS:
            return (f'call to {node.func.id}() at line {node.lineno} is not allowed', None)
        elif isinstance(node, ast.Attribute) and node.attr in BANNED_ATTRIBUTES:
            return (f'attribute {node.attr} at line {node.lineno} is not allowed', None)
        elif isinstance(node, (ast.List, ast.Tuple, ast.Set)) and len(node.elts) > MAX_LITERAL_ITEMS \
                and all(_numeric_literal(e) for e in node.elts):
            return (f'literal list of {len(node.elts)} numbers at line {node.lineno}; embedded constructions '
                    f'are not allowed (at most {MAX_LITERAL_ITEMS})',
                    'compute the intercepts in code (formulas or search), or start from parent_intercepts')
        elif isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)):
            text = node.value if isinstance(node.value, str) else node.value.hex()
            if isinstance(node.value, bytes) and len(node.value) > 64 or len(text) > 2000 or BLOB.search(text):
                return (f'long string or binary data at line {node.lineno}; embedded data is not allowed',
                        'compute the intercepts in code, do not embed them')
    if not any(isinstance(n, ast.FunctionDef) and n.name == ENTRYPOINT for n in tree.body):
        return ('no top-level def run() found', 'define run() at module level; it takes no arguments')
    return None


# ---- prompt ---------------------------------------------------------------------------------------

TEMPLATE = '''# Find a smaller union of 128 thin triangles (Kakeya-type construction)

## The situation
For each slope a_i = i/128 (i = 0..127) there is one thin triangle. With delta = 1/128, triangle i
has, at every x in [0, 1], the vertical cross-section

    [a_i*x + b_i - delta*(1 - x),  a_i*x + b_i]

so it is delta wide at x = 0 and shrinks to a point at x = 1. You choose the 128 intercepts b_i.
The goal is to make the triangles overlap as much as possible, i.e. to minimize the AREA OF
THEIR UNION. Every triangle has area 1/256, so with no overlap the union would be 0.5.

Known constructions: Keich's dyadic construction 0.1192073, AlphaEvolve 0.1148103, and the
best known 0.1091480 (a coarse-to-fine dyadic-block coordinate search). Our goal is to go
below 0.1091480.

## What you write
```python
def run():
    """Return the 128 intercepts b_0..b_127 (a list of floats), b_i for slope i/128."""
```
`run` takes no arguments; manage the time budget below yourself.

## Interface
The grader prepends these definitions to your module; do not import or redefine them:
- `np`: numpy.
- `kakeya_area(b) -> float`: the exact union area of intercepts `b` (128 floats), the same code
  the grader's validator uses. It integrates over all line crossings and takes about
  0.02-0.1 s (more distinct crossings take longer).
- `union_length(b, x) -> float`: the union length of the cross-sections at one x.
- `parent_intercepts`: the parent program's verified intercepts (a NumPy array of 128 floats,
  area {PARENT_AREA}). You may start from them, from your own construction, or from scratch.

## Rules and limits
- Return exactly 128 finite floats with |b_i| <= 4. Only the returned intercepts are scored;
  the grader recomputes the area itself.
- Allowed imports: numpy, scipy, math, random, time, itertools, functools, heapq, collections.
  No filesystem, network, subprocess, threads, multiprocessing or dynamic code execution.
- Runtime: Python 3.11, numpy 2.4, scipy 1.17. Use np.trapezoid (np.trapz was removed).
- Resources: {CPUS} CPU core and {RESERVED_GIB} GiB (killed above {KILL_GIB} GiB). The budget is
  {BUDGET} s wall including import and the process is killed at {BUDGET} s: return by about
  {RETURN_BY} s (use time.monotonic()).
- Seed any randomness with a constant.
- Source at most 12,000 characters; your whole answer must fit in about 6,000 tokens. Numeric
  literal lists or arrays longer than 32 elements, and base64/hex/long string data, are
  rejected: construct the intercepts, do not embed them.

## How you are scored
A = the union area of your returned intercepts, recomputed in float64 by the trusted validator
and rechecked in exact rational arithmetic.

    reward = max(1e-6, K / (K + A)),   K = 191403/1605632 (Keich) = 0.1192073

Keich scores 0.5000, AlphaEvolve 0.5094, and the best known 0.5220. Lower area is better.
Wrong length, non-finite values, |b_i| > 4, a failed exact recheck, an exception, a timeout or
a rejected source all receive 0. Differences below 1e-12 in area are ties.

## The parent program
You are iteratively optimizing the union area A. Here is the last code we ran:
```python
{PARENT_CODE}
```

## Evaluator feedback on the parent
Union area before -> after the parent (lower is better): {GRANDPARENT_SCORE} -> {PARENT_SCORE}.
Baseline (Keich) {BASELINE_SCORE}; target {TARGET_SCORE}.

{PARENT_FEEDBACK}

"overlap_x" is the sum of the cross-section widths divided by the union length in that x-band
(higher means more overlap). "excl_area" is the area that would disappear if that block of 16
slopes were removed, so a large value means the block covers ground no other block covers.
'''

IDEAS = '''
## Ideas worth trying (you are not limited to these)
- parametrize b in a dyadic / Haar basis (coarse blocks first, then finer) and optimize the
  coefficients
- generalize Keich's per-bit weights (per-bit, per-level or position-dependent weights)
- exact-gradient or subgradient descent: the area is piecewise linear in each b_i
- multi-start, annealing or CMA-ES over a low-dimensional family, then local polishing
- symmetry: Keich's construction is symmetric under i -> 127 - i
'''

RETURN = '''
## What to return
Think the problem through, then output your single best COMPLETE program as ONE ```python code
block (the last such block in your reply is taken). It must compute the intercepts within the
budget. Embedding a precomputed answer as data is invalid and will be rejected.
'''


def area_text(value):
    return f'{value:.10f}'


def render_prompt(code, feedback, parent_area, grandparent_area, *, ideas=True):
    cpus, reserved, kill = family_limits()
    budget = budget_seconds()
    fields = dict(PARENT_AREA=area_text(parent_area), CPUS=str(cpus), RESERVED_GIB=str(reserved),
                  KILL_GIB=str(kill), BUDGET=str(budget), RETURN_BY=str(max(1, budget - 20)),
                  PARENT_CODE=code.strip('\n'), GRANDPARENT_SCORE=area_text(grandparent_area),
                  PARENT_SCORE=area_text(parent_area), BASELINE_SCORE=area_text(kv.KEICH),
                  TARGET_SCORE=f'{kv.RECORD_AREA:.7f}', PARENT_FEEDBACK=feedback.strip('\n'))
    text = TEMPLATE
    for key, value in fields.items():
        # Code and feedback go in last so their own braces are never treated as placeholders.
        if key not in ('PARENT_CODE', 'PARENT_FEEDBACK'):
            text = text.replace('{' + key + '}', value)
    text = text.replace('{PARENT_FEEDBACK}', fields['PARENT_FEEDBACK']).replace('{PARENT_CODE}', fields['PARENT_CODE'])
    return text + (IDEAS if ideas else '') + RETURN


# ---- contract and feedback ------------------------------------------------------------------------

FIX_HINTS = {
    'timeout': 'stop the search loop at about {RETURN_BY} s (time.monotonic()) and return the best intercepts so far',
    'verify_failed': 'avoid intercepts that make many endpoint lines meet at one point; perturb by ~1e-9',
    'resource_exceeded': 'keep memory and output small: {KILL_GIB} GiB kill limit, 16 MiB of stdout',
}
WHERE = {'compile_error': 'static source check (before execution)', 'runtime_error': 'run (candidate module)',
         'timeout': 'run', 'invalid_output': 'output check', 'verify_failed': 'exact rational recheck',
         'resource_exceeded': 'run (resource limits)'}


def _excerpt(text, offset):
    """The terminal exception only, absolute paths stripped, line numbers moved into the model's own code."""
    text = (text or '').strip().splitlines()[-1:] or ['']
    line = re.sub(r'(/[\w.\-]+)+/', '', text[0])
    return line[:360]


def _traceback_line(stdout, offset):
    lines = re.findall(r'File "/work/program\.py", line (\d+)', stdout or '')
    if not lines:
        return None
    number = int(lines[-1]) - offset
    return number if number > 0 else 0


def _resources(payload, budget, cpus, kill):
    metrics = (payload or {}).get('metrics') or {}
    peak = metrics.get('candidate_peak_rss_bytes')
    memory = (metrics.get('allocation_memory') or {}).get('memory_peak_mib')
    return dict(wall_s=metrics.get('candidate_seconds'), cpu_s=metrics.get('candidate_cpu_seconds'),
                peak_mem_gib=(memory / 1024 if memory else peak / 1024 ** 3 if peak else None),
                exit_class=metrics.get('exit_class'), exit_code=metrics.get('candidate_exit_code'),
                grade_s=metrics.get('worker_seconds'), limits=dict(case_s=budget, cpus=cpus, mem_gib=kill))


def build_contract(payload, parent, program_offset, *, budget, cache_key, grader, hit=False):
    """The v4 shared-contract JSON for one graded (or statically rejected) Kakeya candidate."""
    cpus, _, kill = family_limits()
    fields = dict(RETURN_BY=max(1, budget - 20), KILL_GIB=kill)
    status = payload['status']
    contract = dict(reward=0.0, status=status, phase=payload.get('phase', 'run'), score=None,
                    baseline=kv.KEICH, reference=kv.RECORD_AREA, msg='', feedback={}, log_only={},
                    resources=_resources(payload, budget, cpus, kill), error=None,
                    versions=dict(grader=grader, contract=CONTRACT), cache=dict(key=cache_key, replica=None, hit=hit))
    stdout = payload.get('stdout') or ''
    if status != 'ok':
        excerpt = _excerpt(payload.get('error'), program_offset)
        line = _traceback_line(stdout, program_offset) if status == 'runtime_error' else None
        if line:
            excerpt += f' (line {line} of your program)'
        elif line == 0:
            excerpt += ' (inside the prepended validator code)'
        hint = payload.get('fix_hint') or FIX_HINTS.get(status, '').format(**fields) or None
        contract.update(msg=f'{status}: {excerpt}'[:600],
                        error=dict(kind=payload.get('error_kind'), where=WHERE.get(status, payload.get('phase')),
                                   excerpt=excerpt),
                        feedback=dict(stdout_tail=stdout[-500:] if status == 'runtime_error' else '', fix_hint=hint),
                        log_only=dict(stdout=stdout[-4000:], intercepts=payload.get('result')))
        verified = payload.get('verify') or {}
        if status == 'verify_failed' and verified.get('area') is not None:
            contract['error']['excerpt'] = (f"union area {verified['area']:.10f} (float64) vs "
                                            f"{verified.get('exact_area', float('nan')):.10f} (exact): " + excerpt)[:360]
        return contract
    verified = payload['verify']
    values = np.asarray(payload['result'], dtype=np.float64)
    area = float(verified['area'])
    tables = verified['tables']
    moved = np.abs(values - parent)
    changed = int(np.count_nonzero(moved > 0))
    gap = area - kv.RECORD_AREA
    below = (kv.KEICH - area) / kv.KEICH * 100
    keich = ('ties Keich' if abs(area - kv.KEICH) <= kv.TIE else
             f"{abs(below):.2f}% {'below' if below > 0 else 'above'} Keich")
    verdict = (f"valid; {keich}, "
               + (f"{gap / kv.RECORD_AREA * 100:.2f}% above the record (gap {gap:.7f})" if gap > 0 else
                  f"{-gap / kv.RECORD_AREA * 100:.3f}% BELOW the record (by {-gap:.7f})"))
    contract.update(
        reward=kv.reward(area), score=area, phase='aggregate',
        msg=f'union area {area:.10f}; ' + verdict,
        feedback=dict(
            verdict=verdict,
            checks=(f"128 finite intercepts, |b| max {verified['b_abs_max']:.4f} <= {kv.B_LIMIT:g}, "
                    f"float64 vs exact recheck diff {verified.get('exact_diff', float('nan')):.0e}"),
            change=(f"{changed} of 128 intercepts moved, max |db| {float(moved.max()):.3g}; "
                    f"{tables['breakpoints']:,} crossing breakpoints"),
            bands=tables['bands'], blocks=tables['blocks']),
        log_only=dict(intercepts=values.tolist(), exact_area=verified.get('exact_area'),
                      exact_diff=verified.get('exact_diff'), stdout=stdout[-4000:],
                      verify_seconds={k: verified.get(k) for k in ('float_seconds', 'exact_seconds', 'diagnostics_seconds')}))
    return contract


def compact_feedback(text):
    """A rendered block without its slope-block table (the v4 0.7k re-render, applied to stored text)."""
    return re.sub(r'\nslope blocks \(.*?\n\n', '\n', text, flags=re.S)


def render(contract):
    from .feedback import render_kakeya
    return render_kakeya(contract)


# ---- grading --------------------------------------------------------------------------------------

def program_for(code, parent):
    """(prepared program, line offset of the model's code in it)."""
    head = kv.preamble(parent)
    return head + code, head.count('\n')


def cache_key(program, budget, grader, replica=None):
    """32-hex request id over everything that changes the grade: the full prepared program (so the parent
    state), the budget, the contract and the grader version. A replica id bypasses the cache."""
    from .grading_transport import stable_request_id
    digest = hashlib.sha256(program.encode()).hexdigest()
    return stable_request_id(FAMILY, CONTRACT, grader or '', budget, verify_seconds(), digest, replica or '')


def grade_local(program, budget, cpus=None):
    """Run the family's sandboxed runner in a subprocess here (no Ray, no core pool, no systemd).
    ``cpus``: the CPU ids to pin the candidate to (default: the first of this process's affinity)."""
    import json
    import subprocess
    import sys
    root = Path(__file__).resolve().parents[2]
    cpus = list(cpus) if cpus else sorted(os.sched_getaffinity(0))[:family_limits()[0]]
    with tempfile.TemporaryDirectory(prefix='kakeya-') as folder:
        folder = Path(folder)
        request = dict(program_code=program, function_name=ENTRYPOINT, cpus=cpus, eval_timeout_seconds=budget,
                       verify_timeout_seconds=verify_seconds(), verify_exact=True, stdout_limit_bytes=16384,
                       memory_gib=family_limits()[2], systemd=False)
        (folder / 'request.json').write_text(json.dumps(request))
        env = dict(os.environ, PYTHONPATH=str(root) + os.pathsep + os.environ.get('PYTHONPATH', ''))
        subprocess.run([sys.executable, '-m', 'tpu.science.kakeya_runner', '--request', str(folder / 'request.json'),
                        '--result', str(folder / 'result.json')], cwd=str(root), env=env, check=True,
                       timeout=budget + verify_seconds() + 60, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return json.loads((folder / 'result.json').read_text())


def client_recheck(payload):
    """The client's own float64 recomputation (and, if asked, exact recheck) of the farm's verdict."""
    if payload.get('status') != 'ok':
        return payload
    values, problem = kv.check_intercepts(payload.get('result'))
    if problem:
        return dict(payload, status='invalid_output', phase='verify', error=problem, error_kind='OutputCheck')
    verified = payload.get('verify') or {}
    area = kv.kakeya_area(values)
    if verified.get('exact_ok') is not True or abs(area - float(verified.get('area', math.inf))) > kv.TIE:
        return dict(payload, status='verify_failed', phase='verify', error_kind='ClientRecheck',
                    error=f"client float64 area {area:.12g} does not confirm the grader's {verified.get('area')!r} "
                          f"(exact_ok={verified.get('exact_ok')})")
    if os.environ.get('KAKEYA_CLIENT_EXACT') == '1':
        exact = float(kv.exact_area(values))
        if abs(exact - area) > kv.TIE:
            return dict(payload, status='verify_failed', phase='verify', error_kind='ClientExact',
                        error=f'client exact area {exact:.12g} vs float64 {area:.12g}')
    return payload


class KakeyaReward(BaseRewardEvaluator):
    def __init__(self, problem_type='', log_dir='', eval_timeout=None, num_cpus_per_task=1, eval_backend=None):
        self.backend = (eval_backend or os.environ.get('TTD_EVAL_BACKEND', 'hybrid')).lower()
        if self.backend not in ('hybrid', 'farm', 'local'):
            raise ValueError('Kakeya grades through the transport (hybrid/farm) or the local runner')

    def grade_program(self, program, budget, request_id):
        if self.backend == 'local':
            return grade_local(program, budget), False
        from .grading_transport import GradingRequest, GradingTransport
        transport = GradingTransport.instance()
        hit = request_id in transport.results
        request = GradingRequest(task=FAMILY, spec=dict(
            program_code=program, function_name=ENTRYPOINT, eval_timeout_seconds=budget,
            verify_timeout_seconds=verify_seconds(), verify_exact=True),
            scope=dict(env=TTD_ENV, contract=CONTRACT), request_id=request_id, admission_timeout_s=int(budget) + 900)
        return transport.grade_sync(request), hit

    def get_reward(self, code, state):
        return grade_code(code, state.construction, self.grade_program)


def grade_code(code, parent, grade_program):
    """The client's whole grade of one extracted program against a parent state: static check, preamble,
    ``grade_program(program, budget, request_id) -> (runner payload, cache hit)``, the client's recheck,
    the v4 contract and the feedback block. ``KakeyaReward`` and the offline probe both call this."""
    from .grading_transport import local_grader_sha256
    parent = np.asarray(parent, dtype=np.float64)
    budget = budget_seconds()
    grader = local_grader_sha256()
    program, offset = program_for(code, parent)
    key = cache_key(program, budget, grader)
    rejected = static_check(code)
    if rejected:
        payload = dict(status='compile_error', phase='static', error=rejected[0], error_kind='StaticCheck',
                       fix_hint=rejected[1], stdout='', metrics=dict(exit_class='static_reject'))
        hit = False
    else:
        payload, hit = grade_program(program, budget, key)
        payload = client_recheck(payload)
    contract = build_contract(payload, parent, offset, budget=budget, cache_key=key, grader=grader, hit=hit)
    block = render(contract)
    return result_row(contract, block)


def result_row(contract, block):
    import json
    ok = contract['status'] == 'ok'
    metrics = {'kakeya/status': contract['status'], 'kakeya/phase': contract['phase'],
               'kakeya/cache_hit': bool(contract['cache']['hit']),
               'kakeya/feedback_chars': len(block),
               'kakeya/contract_json': json.dumps(contract, separators=(',', ':'), allow_nan=False, default=float)}
    for key in ('wall_s', 'cpu_s', 'peak_mem_gib', 'grade_s'):
        if contract['resources'].get(key) is not None:
            metrics['kakeya/' + key] = float(contract['resources'][key])
    # How the candidate process ended (kakeya_runner.EXIT_CLASSES), next to the verdict in kakeya/status.
    metrics['kakeya/exit_class'] = contract['resources'].get('exit_class') or 'unknown'
    if contract['resources'].get('exit_code') is not None:
        metrics['kakeya/exit_code'] = int(contract['resources']['exit_code'])
    if ok:
        metrics.update({'kakeya/area': contract['score'], 'kakeya/exact_diff': contract['log_only']['exact_diff']})
    return dict(reward=float(contract['reward']), correctness=1.0 if ok else 0.0,
                raw_score=float(contract['score']) if ok else 0.0, msg=contract['msg'],
                result_construction=contract['log_only']['intercepts'] if ok else None,
                stdout=block, metrics=metrics)


# ---- environment ----------------------------------------------------------------------------------

_SEED = {}


def seed_state_fields():
    """The gen-0 parent: Keich's emitter, graded once here with the trusted validator (cached)."""
    if not _SEED:
        values = kv.keich_intercepts().tolist()
        verified = kv.verify(values)
        payload = dict(status='ok', phase='aggregate', result=values, verify=verified, stdout='', metrics={})
        contract = build_contract(payload, np.asarray(values), 0, budget=budget_seconds(), cache_key='seed',
                                  grader=None)
        contract['resources'] = {}
        _SEED.update(construction=values, value=-float(verified['area']), observation=render(contract))
    return dict(_SEED)


if os.environ.get('SELFOPT_POLICY') or os.environ.get('SELFOPT_ADVISOR_URL'):   # self-optimization (client only)
    from tpu.swarm.ray_train import selfopt_policy
    selfopt_policy.install()


class KakeyaEnv(Environment):
    reward_function = KakeyaReward
    state_type = State
    max_construction_len = kv.N

    @classmethod
    def create_initial_state(cls, problem_type='', *, seed=None):
        fields = seed_state_fields()
        return State(timestep=-1, code=kv.SEED_PROGRAM, value=fields['value'], construction=fields['construction'],
                     observation=fields['observation'])

    def is_maximize(self):
        return False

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
        parent_area = -float(state.value)
        grandparent = -float(state.parent_values[0]) if state.parent_values else kv.KEICH
        code = state.code or kv.SEED_PROGRAM
        feedback = state.observation or ''
        prompt = render_prompt(code, feedback, parent_area, grandparent)
        if self._count_tokens(prompt) > PROMPT_TOKEN_TARGET:
            # v4 admission: over the 6k target, drop the ideas section, then the feedback's secondary table
            # (a parent at the 12,000-char cap with full feedback is ~6.8k Gemma tokens, ~15.7k left to think).
            prompt = render_prompt(code, feedback, parent_area, grandparent, ideas=False)
            if self._count_tokens(prompt) > PROMPT_TOKEN_TARGET:
                prompt = render_prompt(code, compact_feedback(feedback), parent_area, grandparent, ideas=False)
        if os.environ.get('SELFOPT_POLICY') or os.environ.get('SELFOPT_ADVISOR_URL'):   # self-optimization guidance
            from tpu.swarm.ray_train import selfopt_policy
            prompt = selfopt_policy.with_suffix(prompt, state.id)
        return prompt

    def _build_metrics(self, outs, correct_format, message, parsed_code):
        metrics = super()._build_metrics(outs, correct_format, message, parsed_code)
        metrics.update({k: v for k, v in (outs.metrics or {}).items() if isinstance(v, (int, float, str, bool))})
        return metrics
