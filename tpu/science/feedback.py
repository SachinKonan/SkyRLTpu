"""Compact diagnostics for both saved candidates and invalid-only repair."""
import json
import re


def feedback_limit(task):
    if task == 'ahc':
        return AHC_FEEDBACK_CHARS + 400
    if task == 'routing':
        return 12000
    if task == 'kakeya':
        return KAKEYA_FEEDBACK_CHARS
    return 10000 if task == 'placement' else 3000


def routing_cases(metrics):
    """Compact, lossless counts from trusted verification, including old journals.

    Column names are supplied once to avoid repeating four keys for 72 cases.
    Baselines for older verdicts come from the pinned public suite, never from
    candidate output. Missing measurements remain null, not invented zeros.
    """
    from pathlib import Path
    from .routing_suite import manifest
    specs = {row['id']: row for row in manifest()['cases']}
    cases, topologies = [], {}
    for row in metrics['cases']:
        spec = specs.get(row['case'], {})
        baseline_cnots = row.get('baseline_added_cnots', spec.get('original_cnot_added'))
        baseline = baseline_cnots / 3 if baseline_cnots is not None else None
        if baseline is not None and baseline.is_integer():
            baseline = int(baseline)
        swaps = row['swaps']
        delta = swaps - baseline if baseline is not None else None
        cases.append([row['case'], swaps, baseline, delta])
        topology = row.get('topology') or Path(spec.get('topology_path', 'unknown')).stem
        totals = topologies.setdefault(topology, dict(case_count=0, swaps=0, baseline_swaps=0))
        totals['case_count'] += 1
        totals['swaps'] += swaps
        if baseline is None:
            totals['baseline_swaps'] = None
        elif totals['baseline_swaps'] is not None:
            totals['baseline_swaps'] += baseline
    from .routing_resources import GEMINI_TARGETS
    for topology, totals in topologies.items():
        expected = {name for name, spec in specs.items() if Path(spec.get('topology_path', 'unknown')).stem == topology}
        observed = [row[0] for row in cases if row[0] in expected]
        totals['complete'] = len(observed) == len(expected) == 24 and len(set(observed)) == 24
        if topology in GEMINI_TARGETS:
            totals['gemini_target_swaps'] = GEMINI_TARGETS[topology]
            totals['gap_to_gemini'] = totals['swaps'] - GEMINI_TARGETS[topology] if totals['complete'] else None
        baseline = totals['baseline_swaps']
        totals['delta_swaps'] = totals['swaps'] - baseline if baseline is not None else None
    columns=['case', 'swaps', 'baseline_swaps', 'delta_swaps']
    if 'case_statuses' in metrics:
        measured={row[0]:row for row in cases}
        statuses={row['case']:row['status'] for row in metrics['case_statuses']}
        cases=[]
        for name,spec in specs.items():
            values=measured.get(name,[name,None,spec['original_cnot_added']/3,None])
            cases.append([name,statuses.get(name,'not_started'),*values[1:]])
        columns.insert(1,'status')
    return dict(case_columns=columns, cases=cases, topologies=topologies)


def case_error(row):
    """Keep the terminal exception, not the subprocess command wrapping it.

    Logs remain diagnostic data, never instructions or executable content.
    Older journals retain logs, so the same formatter can repair their feedback.
    """
    message = row['msg']
    metrics = row.get('metrics', {})
    log = metrics.get('grader.log') or metrics.get('candidate.log', '')
    errors = re.findall(r'^((?:[\w.]+(?:Error|Exception)|TimeoutExpired):[^\n]*)',
                        log, flags=re.MULTILINE)
    if errors:
        message = errors[-1]
    return message[:360]


def observation(task, result):
    metrics = result['metrics']
    if task == 'ahc':
        contract = metrics.get('contract')
        if contract is None:  # worker/infrastructure failure before the grader ran
            return '=== Evaluator feedback ===\nstatus: error | reward 0\nerror: ' + result['msg'][:360] + '\n=== end feedback ==='
        return render_ahc(contract)
    feedback = {k: v for k, v in metrics.items() if k in (
        'mean_proxy_cost', 'weighted_candidate_cnots', 'weighted_baseline_cnots',
        'swaps', 'added_cnots', 'improvement', 'case_count', 'total_seconds', 'routing_suite',
        'benchmark_suite', 'required_case_count', 'leaderboard_verified',
        'completed_cases', 'suite_complete')}
    message = result['msg'][:1600]
    if task == 'routing' and 'cases' in metrics:
        feedback.update(routing_cases(metrics))
        if 'case_statuses' in metrics:
            feedback['status_counts']={}
            for row in metrics['case_statuses']:
                status=row['status']
                feedback['status_counts'][status]=feedback['status_counts'].get(status,0)+1
            errors={name:detail[-240:] for name,detail in metrics.get('case_errors',{}).items()}
            if len(errors)>1 and len(set(errors.values()))==1:
                # parallel-v3: a candidate that fails every case the same way (it does not compile) is reported
                # once with the count, not once per case (72 x 240 chars overflowed the routing feedback budget).
                feedback['case_errors']={f'all {len(errors)} failed cases':next(iter(errors.values()))}
            else:
                feedback['case_errors']=errors
    if task == 'placement' and 'cases' in metrics:
        from .challenge_contract import CASES, CANDIDATE_LIMIT_SECONDS
        by_case = {row['metrics'].get('case'): row for row in metrics['cases']}
        cases = []
        for case in CASES:
            if case not in by_case:
                continue
            row = by_case[case]
            item = {'case': case, 'valid': row['correctness'] == 1,
                    'candidate_limit_seconds': row['metrics'].get(
                        'candidate_limit_seconds', CANDIDATE_LIMIT_SECONDS)}
            for key in ('proxy_cost', 'wirelength_cost', 'density_cost', 'congestion_cost',
                        'candidate_wall_seconds', 'grading_seconds', 'overlap_count'):
                if key in row['metrics']:
                    item[key] = float(format(row['metrics'][key], '.6g'))
            if not item['valid']:
                item['message'] = case_error(row)
            cases.append(item)
        feedback['cases'] = cases
        message = 'Valid' if result['correctness'] == 1 else 'Invalid placement; see per-case errors.'
    # Bound fields before serialization, so feedback is always complete JSON.
    value = dict(reward=result['reward'], message=message, metrics=feedback)
    encoded = json.dumps(value, separators=(',', ':'), ensure_ascii=False)
    if len(encoded) > feedback_limit(task):
        value['message'] = message[:600]
        for case in feedback.get('cases', []):
            if isinstance(case, dict) and 'message' in case:
                case['message'] = case['message'][:160]
        errors = feedback.get('case_errors')
        if isinstance(errors, dict) and len(errors) > 8:
            # Many different per-case failures: keep the first 8 and a count.
            feedback['case_errors'] = dict(list(errors.items())[:8], more_failed_cases=len(errors) - 8)
        encoded = json.dumps(value, separators=(',', ':'), ensure_ascii=False)
    if len(encoded) > feedback_limit(task):
        raise ValueError('science feedback exceeded its diagnostic budget')
    return encoded


PLACEMENT_COLUMNS = ('proxy_cost', 'wirelength_cost', 'density_cost', 'congestion_cost',
                     'candidate_wall_seconds')


def compact(task, encoded):
    """Render stored placement feedback (observation()'s JSON) as a short table for a prompt.

    Column names appear once instead of per case; numbers keep 4 significant figures. Columns that are
    constant for a valid program (valid, candidate limit, overlaps) or not useful to the model (grading
    time) are dropped; an invalid case keeps its error. Anything that is not placement feedback, or not
    JSON, is returned unchanged.
    """
    if task != 'placement':
        return encoded
    try:
        value = json.loads(encoded)
        metrics = value['metrics']
        cases = metrics['cases']
    except (ValueError, KeyError, TypeError):
        return encoded
    number = lambda v: format(v, '.4g') if isinstance(v, (int, float)) and not isinstance(v, bool) else ''
    head = [f"reward={number(value.get('reward'))}", f"message={value.get('message', '')}"]
    head += [f'{k}={number(v) if isinstance(v, float) else v}' for k, v in metrics.items() if k != 'cases']
    lines = [' '.join(head), 'case,' + ','.join(PLACEMENT_COLUMNS)]
    for row in cases:
        lines.append(row['case'] + ',' + ','.join(number(row.get(k)) for k in PLACEMENT_COLUMNS))
    errors = [f"{row['case']}: {row['message']}" for row in cases if not row.get('valid', True) and row.get('message')]
    if errors:
        lines.append('invalid cases:')
        lines += errors
    return '\n'.join(lines)


def diagnostic_message(task, result):
    if task == 'placement' and result['correctness'] != 1 and 'cases' in result['metrics']:
        return '; '.join(f"{row['metrics'].get('case')}: {case_error(row)}"
                         for row in result['metrics']['cases'] if row['correctness'] != 1)
    return result['msg']


# ---------------------------------------------------------------- AHC (ALE-Bench) feedback
# The rendered block of new_problems_v4 Section 3.5. Budget: 0.9k tokens by default (hard 1.2k);
# feedback text measures 1.6-2.5 chars/token, so the character cap assumes the dense end.
AHC_FEEDBACK_CHARS = 1700


def _ahc_valid_lines(c):
    f = c['feedback']
    lines = []
    k = f.get('mean_k')
    lines.append(f"status: ok | reward {c['reward']:.4f} | mean score/case {f['mean_score']:.1f}"
                 + (f" = mean kept cells K {k:.1f}" if k is not None else '')
                 + f" (seed {f['baseline_score']:.1f}, human rank-1 {f['reference_score']:.1f})"
                 if f.get('baseline_score') is not None else
                 f"status: ok | reward {c['reward']:.4f} | mean score/case {f['mean_score']:.1f} "
                 f"(human rank-1 {f['reference_score']:.1f})")
    verdict = f"verdict: valid on {f['cases']}/{f['cases']} cases"
    if f.get('baseline_score'):
        verdict += f"; {100 * (f['mean_score'] / f['baseline_score'] - 1):+.1f}% score/case vs seed"
    if k is not None:
        verdict += f"; K must fall to ~{2501 - f['reference_score']:.0f} to match the winner"
    lines.append(verdict)
    standing = sorted(f['standing'] + [['>> YOU', f['mean_score']]], key=lambda x: -x[1])
    lines.append('approx. standing (search-set mean vs contest per-case means):')
    lines.append('  ' + ' | '.join(f"{name} {value:.0f}" + (' <<' if name == '>> YOU' else '') for name, value in standing))
    q = f['quantiles']
    lines.append('score/case quantiles:  ' + '  '.join(f'{name} {q[name]}' for name in
                                                      ('min', 'p10', 'p25', 'p50', 'p75', 'p90', 'max')))
    tables = []
    if f.get('buckets'):
        rows = ['by instance structure (rank tertiles of the cases):',
                '  bucket                         cases  mean score  mean K' + ('  K vs seed' if 'k_vs_baseline' in f['buckets'][0] else '')]
        for b in f['buckets']:
            label = f"{b['feature']} {b['bucket']} ({b['range']})"
            rows.append(f"  {label:<31}{b['cases']:>5} {b['mean_score']:>11} {b['mean_k']:>7}"
                        + (f"  {b['k_vs_baseline']:+9.2f}" if 'k_vs_baseline' in b else ''))
        tables.append(rows)
    if f.get('worst'):
        rows = ['worst 5 cases:  case  score     K  edges  border  time_s']
        for w in f['worst']:
            rows.append(f"               #{w['case']:<4} {w['score']:>5} {w['k']:>5} {w['edges'] if w['edges'] is not None else '-':>6}"
                        f" {w['border'] if w['border'] is not None else '-':>7} {w['time_s']:>7.2f}")
        tables.append(rows)
    r = f['runtime']
    tail = [f"runtime/case (cpu): p50 {r['p50']:.2f} s  p90 {r['p90']:.2f} s  max {r['max']:.2f} s | >1.90 s: {r['over_1_9']}"
            f" | limit {r['limit']:.2f} s cpu" + (f"; compile {f['resources']['compile_s']:.1f} s" if f['resources'].get('compile_s') else '')]
    res = f['resources']
    tail.append(f"resources: wall {res['wall_s']:.1f} s for {f['cases']} cases on {res['slots']} slots ({res['rounds']} rounds);"
                f" cpu {res['cpu_s']:.0f} s; peak {res['peak_mib']:.0f} MiB of {res['mem_limit_mib']} MiB per case")
    return lines, tables, tail


def _ahc_failure_lines(c):
    f = c['feedback']
    lines = [f"status: {c['status']} | reward 0 | phase {c['phase']}"]
    err = (c.get('error') or {}).get('excerpt') or f.get('error') or ''
    lines.append(f"error: {err}")
    tables = []
    if f.get('errors'):
        others = [f"#{e['case']} {e['status']}: {e['msg']}" for e in f['errors'][1:]]
        if others:
            tables.append(['others: ' + '; '.join(others)])
    extra = []
    if f.get('counts'):
        counts = ', '.join(f'{n} {k}' for k, n in sorted(f['counts'].items()))
        extra.append(f"cases: {f['finished']} finished ({counts})"
                     + (f"; {f['not_run']} not run (grading stops at the first failure)" if f['not_run'] else ''))
    if f.get('timeouts'):
        extra.append('timeouts: ' + ', '.join(f"#{t['case']} cpu {t['cpu_s']:.2f} s wall {t['wall_s']:.2f} s" for t in f['timeouts']))
    if f.get('valid_mean_score') is not None:
        extra.append(f"would-be mean score/case on the {f['valid_cases']} valid finished cases: {f['valid_mean_score']:.1f}"
                     f" (not rewarded); their cpu p50 {f['valid_runtime']['p50']:.2f} s p90 {f['valid_runtime']['p90']:.2f} s")
    tail = extra + ([f"fix hint: {f['fix_hint']}"] if f.get('fix_hint') else [])
    return lines, tables, tail


def render_ahc(contract, limit=AHC_FEEDBACK_CHARS):
    """Text block for the prompt; truncation follows v4: drop tables last-first, then cut excerpts."""
    valid = contract['status'] == 'ok'
    head, tables, tail = (_ahc_valid_lines if valid else _ahc_failure_lines)(contract)

    def assemble(head, tables, tail):
        body = ['=== Evaluator feedback ===', *head]
        for table in tables:
            body += table
        body += tail + ['=== end feedback ===']
        return '\n'.join(body)

    text = assemble(head, tables, tail)
    while len(text) > limit and tables:
        tables = tables[:-1]
        text = assemble(head, tables, tail)
    if len(text) > limit:
        head = [line[:160] for line in head]
        tail = [line[:200] for line in tail]
        text = assemble(head, tables, tail)
    return text[:limit + 400]


# ---------------------------------------------------------------- AHC prompt (client side)
AHC_PROMPTS = __import__('pathlib').Path(__file__).parent / 'prompts' / 'ahc'
# Root programs (SCIENCE_AHC_SEED): 'rowcol' is the v4 discovery seed (delete rows/columns while valid,
# the first step of the 9th-place write-up); 'copy' is the trivial floor. Leaderboard programs for the
# 'own level' (Gemma x16) and 'improve SOTA' (claude-opus-5.5 x16) arms are added here only after their
# licence is checked.
AHC_SEEDS = {'rowcol': 'ahc024_seed_rowcol.cpp', 'copy': 'ahc024_seed_copy.cpp'}


def ahc_score(value):
    """A tree value (reward) as the native mean score per case, at the prompt's fixed precision."""
    from .ahc_resources import score_from_reward
    score = score_from_reward('ahc024', value) if value else None
    return f'{score:.1f}' if score is not None else 'invalid'


def ahc_seed(name='rowcol'):
    """(code, reward, rendered feedback) of a root program; the grade is pinned next to the source."""
    import json
    code = (AHC_PROMPTS / AHC_SEEDS[name]).read_text()
    graded = AHC_PROMPTS / f'ahc024_seed_{name}.grade.json'
    if graded.is_file():
        record = json.loads(graded.read_text())
        return code, record['reward'], record['observation']
    from .ahc_resources import manifest, reward
    baseline = manifest()['problems']['ahc024']['baseline']
    return code, (reward('ahc024', baseline['mean_score']) if name == 'rowcol' else None), ''


# Answer boundaries of the model families (as ttt_discover.answer_only_code; the inkling fork adds inkling/gptoss).
AHC_ANSWER_SEPARATORS = {'qwen': '</think>', 'gemma': '<channel|>', 'gptoss': '<|channel|>final<|message|>'}
AHC_ANSWER_ONLY_FAMILIES = ('muse', 'inkling')
_AHC_FENCE = re.compile(r'```(?:cpp|c\+\+)[ \t]*\n(.*?)```', re.S)


def ahc_extract_code(content, family):
    """The candidate C++ of one reply, as the AHC client env extracts it (answer-only, like Erdős rl28k).

    ``content`` is the renderer's parsed message content. Qwen/Gemma/gpt-oss content still holds the
    thinking, so only the text after the family's last answer boundary counts; Muse/Inkling content
    is already the answer channel. ``family='full'`` (TTD_ANSWER_ONLY_CODE unset) searches the whole
    content. The last COMPLETE ```cpp (or ```c++) block wins; a missing boundary or an unclosed block
    gives '' (no code, reward 0), never a fallback into the reasoning.
    """
    answer = content
    if family in AHC_ANSWER_SEPARATORS:
        separator = AHC_ANSWER_SEPARATORS[family]
        if separator not in answer:
            return ''
        answer = answer.rsplit(separator, 1)[-1]
    elif family not in AHC_ANSWER_ONLY_FAMILIES + ('full',):
        raise ValueError(f'unsupported answer family {family!r}')
    blocks = _AHC_FENCE.findall(answer)
    if not blocks or not blocks[-1].strip():
        return ''
    return blocks[-1].strip('\n') + '\n'


def ahc_answer_family(environment=None):
    """The family ahc_extract_code uses in the client: TTD_ANSWER_MODEL_FAMILY when answer-only, else 'full'."""
    import os
    environment = os.environ if environment is None else environment
    if environment.get('TTD_ANSWER_ONLY_CODE', '0') != '1':
        return 'full'
    return environment['TTD_ANSWER_MODEL_FAMILY']


def ahc_prompt(state, *, repair=False):
    """The v4 AHC024 template with the parent's code, scores and rendered feedback.

    ``state`` needs code, value (reward), parent_values (most recent first) and observation. Scores are
    shown at one decimal, coarser than the regrade noise, so prompts stay byte-stable across regrades.
    """
    from .ahc_resources import manifest, reference_per_case
    template = (AHC_PROMPTS / 'ahc024.txt').read_text()
    baseline = manifest()['problems']['ahc024']['baseline']['mean_score']
    grandparent = state.parent_values[0] if state.parent_values else None
    values = {
        '{REF_PER_CASE}': f'{reference_per_case("ahc024"):.1f}',
        '{K_REF}': f'{2501 - reference_per_case("ahc024"):.1f}',
        '{PARENT_CODE}': state.code.strip('\n'),
        '{PARENT_SCORE}': ahc_score(state.value),
        '{GRANDPARENT_SCORE}': ahc_score(grandparent) if grandparent else f'{baseline:.1f}',
        '{BASELINE_SCORE}': f'{baseline:.1f}',
        '{TARGET_SCORE}': f'{reference_per_case("ahc024"):.1f}',
        '{PARENT_FEEDBACK}': (state.observation or '(no feedback recorded)').strip(),
    }
    prompt = template
    for key, value in values.items():
        prompt = prompt.replace(key, value)
    if repair:
        prompt = prompt.replace('You are iteratively optimizing the mean score per case (higher is better).\n'
                                'Here is the last code we ran:',
                                'This program FAILED (see the evaluator feedback). First make it valid on every '
                                'case, then improve it.\nHere is the failed code:')
    return prompt


# ---- Kakeya-128 (v4 shared contract) ------------------------------------------------------------

# 0.9k tokens at the 1.62 chars/token measured on these blocks (Qwen3.5, Gemma-4, Muse, Inkling tokenizers):
# a full valid block (both tables) is ~1.35k chars / ~830 Qwen tokens, so only odd error text is ever cut.
KAKEYA_FEEDBACK_CHARS = 1450


def _kakeya_score_line(contract):
    from .kakeya_verify import KEICH, RECORD_AREA
    score = contract.get('score')
    area = 'n/a' if score is None else f'{score:.10f}'
    reward = contract.get('reward') or 0
    reward = '0' if not reward else f'{reward:.6f}'
    return (f"status: {contract['status']} | reward {reward} | union area {area} "
            f"(baseline Keich {KEICH:.10f}, record {RECORD_AREA:.7f})")


def _kakeya_tables(feedback, *, blocks=True, bands=True):
    lines = []
    if bands and feedback.get('bands'):
        lines += ['', 'union by x-band (band k: x in [k/8, (k+1)/8]; overlap_x = sum of widths / union_len)',
                  'band  union_len  overlap_x  area_share']
        for row in feedback['bands']:
            overlap = f"{row['overlap_x']:.2f}x"
            lines.append(f"{row['band']:<5d} {row['union_len']:<9.4f}  {overlap:<9s}  {100 * row['area_share']:.1f}%")
    elif feedback.get('bands'):
        total = sum(row['union_len'] for row in feedback['bands']) / 8
        lines += ['', f"union by x-band: table omitted; mean union length {total:.4f}"]
    if blocks and feedback.get('blocks'):
        lines += ['', 'slope blocks (block k: slopes 16k..16k+15; excl_area = area lost if the block is removed)',
                  'block  excl_area  share  mean_b    span_b']
        for row in feedback['blocks']:
            share = f"{100 * row['share']:.1f}%"
            lines.append(f"{row['block']:<6d} {row['excl_area']:.6f}   {share:<5s}  "
                         f"{row['mean_b']:<+9.5f} {row['span_b']:.5f}")
    return lines


def _kakeya_resources(contract):
    r = contract.get('resources') or {}
    limits = r.get('limits') or {}
    parts = []
    if r.get('wall_s') is not None:
        parts.append(f"wall {r['wall_s']:.1f} s of {limits.get('case_s', '?')} s")
    if r.get('cpu_s') is not None:
        parts.append(f"cpu {r['cpu_s']:.1f} s on {limits.get('cpus', 1)} core")
    if r.get('peak_mem_gib') is not None:
        parts.append(f"peak {r['peak_mem_gib']:.2f} GiB of {limits.get('mem_gib', '?')} GiB")
    return 'resources: ' + ', '.join(parts) if parts else None


def render_kakeya(contract, max_chars=KAKEYA_FEEDBACK_CHARS):
    """The model-visible block for one Kakeya grade, truncated in the v4 order until it fits ``max_chars``:
    stdout tail, then the error excerpt to 160 chars, then the slope-block table, then the x-band table."""
    fb = contract.get('feedback') or {}
    error = contract.get('error') or {}
    levels = [dict(stdout=True, excerpt=360, blocks=True, bands=True),
              dict(stdout=False, excerpt=360, blocks=True, bands=True),
              dict(stdout=False, excerpt=160, blocks=True, bands=True),
              dict(stdout=False, excerpt=160, blocks=False, bands=True),
              dict(stdout=False, excerpt=160, blocks=False, bands=False)]
    text = ''
    for level in levels:
        lines = ['=== Evaluator feedback ===', _kakeya_score_line(contract)]
        if contract['status'] == 'ok':
            lines.append('verdict: ' + fb.get('verdict', 'valid'))
            for key in ('checks', 'change'):
                if fb.get(key):
                    lines.append(('checks: ' if key == 'checks' else 'change vs parent: ') + fb[key])
            lines += _kakeya_tables(fb, blocks=level['blocks'], bands=level['bands'])
            lines.append('')
        else:
            lines.append('where: ' + (error.get('where') or contract.get('phase', 'run')))
            if error.get('excerpt'):
                lines.append('error: ' + error['excerpt'][:level['excerpt']])
            if level['stdout'] and fb.get('stdout_tail'):
                lines.append('stdout tail: ' + fb['stdout_tail'][-500:])
        resources = _kakeya_resources(contract)
        if resources:
            lines.append(resources)
        if fb.get('fix_hint'):
            lines.append('fix hint: ' + fb['fix_hint'])
        lines.append('=== end feedback ===')
        text = '\n'.join(lines)
        if len(text) <= max_chars:
            return text
    return text
