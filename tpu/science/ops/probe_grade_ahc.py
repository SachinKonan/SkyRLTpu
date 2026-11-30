"""Grade an AHC024 generation probe offline through the real grader.

Input: one or more probe JSONL files.
  * on-prem rows (rq4-local/newproblems/probe/probe_sample.py): model (qwen | gemma | muse), group, index,
    parsed_content = the renderer's parsed message content (what AHCTrainingEnv.step extracts from; Qwen/Gemma
    keep the thinking + answer boundary, Muse is the answer channel; null = the renderer raised),
    finish_reason, hit_context_ceiling, forced_think_end, completion_text (raw decode, NOT used for Muse).
  * Inkling rows (tinker-inkling/ops/inkling_probe.py): a {"header": true, "settings": ...} first line, then
    rows with thinking_text / answer_text split; answer_text is the message content (answer channel).
  * hand-made rows may give only completion_text (qwen/gemma only, where content = the decode minus the stop
    token) and may set family explicitly.
The C++ is extracted with tpu.science.feedback.ahc_extract_code(content, family) -- the function
probe_prompt.json names and AHCTrainingEnv.parse_code calls -- then compiled and graded by the real
grader (python -m tpu.science.ahc grade: production contract, stop at the first failing case, 12,000-char
cap, CPU-time TLE policy, search suite). Like the env, a reply without a stop token is still graded when its
content holds a complete block. Identical extracted sources are graded once. Each worker owns one box of
physical cores (first core = coordinator + compile, the rest one case per core), so --workers 2 on 16
cores grades two candidates at once on 7 case cores each.

    cd <worktree>; PYTHONPATH=$PWD nice -n 10 uv run --isolated --no-project --with numpy \\
      python tpu/science/ops/probe_grade_ahc.py --toolchain <stage>/ahc-toolchain \\
        --input probe/ahc024/qwen.jsonl probe/ahc024/gemma.jsonl probe/ahc024/muse.jsonl probe/ahc024/inkling.jsonl \\
        --out <dir> --cpus 100-115 --workers 2 [--census]

Writes <out>/grades.jsonl (one row per completion; resumable: rerun the same command after a crash),
<out>/summary.json and <out>/summary.md (one row per model). --census runs every case even after a
failure, so the case classes count all 150 cases; status and reward stay those of the production rule.
"""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import queue
import shutil
import statistics
import subprocess
import sys
import threading

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from tpu.science.feedback import AHC_ANSWER_SEPARATORS, ahc_extract_code  # noqa: E402

SEED_SCORE = 1397.46  # rows-and-columns seed, search suite (prompt's parent)
# Model name substring -> answer family of ahc_extract_code (probe_prompt.json "extraction.families").
FAMILIES = (('qwen', 'qwen'), ('gemma', 'gemma'), ('muse', 'muse'), ('inkling', 'inkling'), ('gpt-oss', 'gptoss'))
# Grader status -> judge class.
CLASSES = dict(ok='AC', compile_error='CE', timeout='TLE', runtime_error='RE', resource_exceeded='MLE',
               invalid_output='WA', verify_failed='WA', infra_error='INFRA', no_code='NO_CODE')


def judge_class(row):
    """AC / CE / TLE / RE / MLE / WA / CAP (over the 12,000-char cap) / NO_CODE / INFRA of one graded row."""
    return 'CAP' if row.get('error_kind') == 'source_cap' else CLASSES.get(row['status'], row['status'])


def family_of(row):
    if row.get('family'):
        return row['family']
    names = ' '.join(str(row.get(k) or '') for k in ('model', 'model_id', 'renderer')).lower()
    for key, family in FAMILIES:
        if key in names:
            return family
    raise ValueError(f"cannot infer the answer family of model {row.get('model')!r}; add a 'family' field")


def label_of(row):
    """Short model label for the summary: 'qwen', 'Inkling-2-Mini', ..."""
    name = str(row.get('model') or '?')
    return name.split('/', 1)[-1].split(':', 1)[0] if '/' in name else name


def content_of(row, family):
    """(content, source_field) as the client env sees the message content; content None = parse error."""
    if 'answer_text' in row:
        return row['answer_text'], 'answer_text'
    if 'parsed_content' in row:
        return row['parsed_content'], 'parsed_content'
    if family in ('muse', 'inkling'):
        raise ValueError(f'{family} rows need parsed_content / answer_text: completion_text holds the reasoning too')
    return row.get('completion_text') or '', 'completion_text'


def extraction(content, family):
    """(code, reason): reason is None when code was found, else why there is none."""
    if content is None:
        return '', 'parse_error'
    code = ahc_extract_code(content, family)
    if code:
        return code, None
    answer = content
    if family in AHC_ANSWER_SEPARATORS:
        if AHC_ANSWER_SEPARATORS[family] not in content:
            return '', 'no_answer_boundary'  # thinking never closed
        answer = content.rsplit(AHC_ANSWER_SEPARATORS[family], 1)[-1]
    if '```cpp' in answer or '```c++' in answer:
        return '', 'unclosed_block'  # cut inside the code, or an empty block
    return '', 'no_cpp_block'


def truncated(row):
    return bool(row.get('truncated') or row.get('hit_context_ceiling')) or row.get('finish_reason') in ('length', 'max_tokens')


def read_rows(paths):
    """(rows, headers): rows tagged with their file; header lines kept apart."""
    rows, headers = [], {}
    for path in paths:
        for n, line in enumerate(Path(path).read_text().splitlines()):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get('header'):
                headers[str(path)] = row.get('settings')
                continue
            row['_file'], row['_line'] = Path(path).name, n
            rows.append(row)
    return rows, headers


def row_id(row, content):
    key = json.dumps([row.get('model'), row.get('problem'), row.get('group'), row.get('index'), row.get('prompt_id'),
                      row['_file'], row['_line'], content])
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def boxes(cpus, workers):
    from tpu.science.ahc import physical_cores
    cores = physical_cores(cpus)
    per = len(cores) // workers
    if per < 2:
        raise SystemExit(f'{len(cores)} physical cores cannot make {workers} boxes of >= 2 cores')
    return [sorted(c for _, sib in cores[i * per:(i + 1) * per] for c in sib) for i in range(workers)]


def grade(code, box, args, work):
    """Grade one source through the grader CLI on ``box``; returns the per-row grade fields."""
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    source = work / 'Main.cpp'
    source.write_text(code)
    command = [sys.executable, '-m', 'tpu.science.ahc', 'grade', '--toolchain', args.toolchain, '--source', str(source),
               '--work', str(work / 'grade'), '--cpus', ','.join(map(str, box)), '--cache', str(args.out / 'compile-cache'),
               '--suite', args.suite, '--tle-policy', args.tle_policy]
    if args.census:
        command.append('--keep-going')
    env = dict(os.environ, PYTHONPATH=str(REPO))
    try:
        proc = subprocess.run(command, capture_output=True, text=True, env=env, timeout=1800)
        tail = (proc.stdout + proc.stderr)[-600:]
    except subprocess.TimeoutExpired:
        tail = 'grader exceeded 1800 s'
    verdict = work / 'grade' / 'verdict.json'
    if not verdict.is_file():
        return dict(status='infra_error', reward=0.0, score=None, msg=tail)
    c = json.loads(verdict.read_text())['metrics']['contract']
    cases = c['log_only']['cases']
    overruns = c['log_only'].get('wall_overrun_cases', [])
    out = dict(status=c['status'], reward=c['reward'], score=c['score'], msg=c['msg'][:400],
               error_kind=(c.get('error') or {}).get('kind'), cases_finished=len(cases),
               case_status=dict(collections.Counter(r['status'] for r in cases)),
               not_run=len(c['log_only'].get('not_run', [])), wall_overruns=len(overruns),
               case_cpu=[r['cpu_s'] for r in cases], case_time=[r['time_s'] for r in cases],
               # ALE-Bench rule (TLE when max(wall, CPU) > 2 s, no rerun): cases of this grade that fail it.
               ale_rule_tle=len({r['case'] for r in cases if r['time_s'] > c['resources']['limits']['case_s']}
                                | {e['case'] for e in overruns}),
               peak_mib=c['resources'].get('peak_mem_mib'), compile_s=c['resources'].get('compile_s'),
               compile_hit=c['cache']['compile_hit'], grade_wall_s=c['resources']['wall_s'],
               source_chars=c['log_only'].get('source_chars'),
               numeric_literal_flag=c['log_only'].get('numeric_literal_flag'))
    if args.keep_feedback:
        from tpu.science.feedback import render_ahc
        out['feedback'] = render_ahc(c)
    if not args.keep_work:
        shutil.rmtree(work / 'grade' / 'cases', ignore_errors=True)
        shutil.rmtree(work / 'grade' / 'build', ignore_errors=True)
    return out


def quantile(values, p):
    if not values:
        return None
    values = sorted(values)
    k = (len(values) - 1) * p / 100
    lo = int(k)
    hi = min(lo + 1, len(values) - 1)
    return round(values[lo] + (values[hi] - values[lo]) * (k - lo), 3)


def summarize(rows):
    by = collections.defaultdict(list)
    for r in rows:
        by[r['model']].append(r)
    summary = {}
    for model, items in sorted(by.items()):
        n = len(items)
        coded = [r for r in items if r['code_chars']]
        compiled = [r for r in coded if r['status'] not in ('compile_error', 'infra_error')
                    and r.get('error_kind') != 'source_cap']
        valid = [r for r in items if r['status'] == 'ok']
        scores = sorted(r['score'] for r in valid)
        cpu = [t for r in compiled for t in r.get('case_cpu') or []]
        wall = [t for r in compiled for t in r.get('case_time') or []]
        case_classes = collections.Counter()
        for r in items:
            case_classes.update({CLASSES.get(k, k): v for k, v in (r.get('case_status') or {}).items() if k != 'ok'})
        pct = lambda k: round(100 * k / n, 1)  # noqa: E731
        summary[model] = dict(
            n=n, family=items[0]['family'], truncated=sum(r['truncated'] for r in items),
            think_forced=sum(bool(r.get('think_forced')) for r in items),
            parse_failed=sum(r.get('parse_ok') not in (True, None) for r in items),  # False or 'parse error: ...'
            no_code=sum(not r['code_chars'] for r in items),
            no_code_reasons=dict(collections.Counter(r['extract'] for r in items if r['extract'])),
            over_source_cap=sum(r.get('error_kind') == 'source_cap' for r in items),
            static_rejects=dict(collections.Counter(r['error_kind'] for r in items
                                                    if r.get('error_kind') in ('banned', 'no_main'))),
            code_pct=pct(len(coded)), compile_ok_pct=pct(len(compiled)), valid_pct=pct(len(valid)),
            valid_of_compiled_pct=round(100 * len(valid) / len(compiled), 1) if compiled else None,
            best_score=scores[-1] if scores else None,
            median_score=round(statistics.median(scores), 2) if scores else None,
            best_reward=max((r['reward'] for r in valid), default=None),
            mean_reward_all=round(sum(r.get('reward') or 0 for r in items) / n, 4),
            beats_seed=sum(r['score'] > SEED_SCORE for r in valid),
            classes=dict(collections.Counter(judge_class(r) for r in items)),
            status=dict(collections.Counter(r['status'] for r in items)),
            failing_case_classes=dict(case_classes),
            case_cpu_p50=quantile(cpu, 50), case_cpu_p90=quantile(cpu, 90), case_cpu_max=max(cpu) if cpu else None,
            case_time_p50=quantile(wall, 50), case_time_p90=quantile(wall, 90),
            cases_timed=len(cpu), cases_over_1_9_cpu=sum(t > 1.9 for t in cpu),
            wall_overruns=sum(r.get('wall_overruns') or 0 for r in items),
            valid_but_zero_under_ale_rule=sum(bool(r.get('ale_rule_tle')) for r in valid),
            code_chars_median=statistics.median([r['code_chars'] for r in coded]) if coded else None,
            distinct_sources=len({r['code_sha256'] for r in coded}),
            numeric_literal_flags=sum(bool(r.get('numeric_literal_flag')) for r in items))
    return summary


COLUMNS = ('n', 'truncated', 'no_code', 'over_source_cap', 'compile_ok_pct', 'valid_pct', 'best_score', 'median_score',
           'beats_seed', 'case_cpu_p50', 'case_cpu_p90', 'case_time_p90')


def markdown(summary):
    lines = ['| model | ' + ' | '.join(COLUMNS) + ' | classes | no-code reasons | failing case classes |',
             '|' + '---|' * (len(COLUMNS) + 4)]
    fmt = lambda v: f'{v:.2f}' if isinstance(v, float) else ('-' if v is None else str(v))  # noqa: E731
    for model, s in summary.items():
        lines.append(f'| {model} | ' + ' | '.join(fmt(s[c]) for c in COLUMNS)
                     + f" | {s['classes']} | {s['no_code_reasons']} | {s['failing_case_classes']} |")
    return '\n'.join(lines) + '\n'


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--toolchain', required=True)
    p.add_argument('--input', required=True, type=Path, nargs='+')
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--cpus', required=True, help='CPU list to use, e.g. 100-115 (split into --workers boxes)')
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--suite', default='search', choices=('search', 'holdout', 'private'))
    p.add_argument('--tle-policy', default='cpu', choices=('cpu', 'max'))
    p.add_argument('--census', action='store_true', help='run all 150 cases even after a failure')
    p.add_argument('--keep-feedback', action='store_true', help='store the rendered model feedback per row')
    p.add_argument('--keep-work', action='store_true', help='keep per-case outputs')
    p.add_argument('--limit', type=int, help='grade only the first N rows (smoke test)')
    args = p.parse_args(argv)
    args.out = args.out.resolve()
    args.toolchain = str(Path(args.toolchain).resolve())
    args.out.mkdir(parents=True, exist_ok=True)
    from tpu.science.ahc import _cpulist
    worker_boxes = boxes(_cpulist(args.cpus), args.workers)
    rows, headers = read_rows(args.input)
    rows = rows[:args.limit]
    out_path = args.out / 'grades.jsonl'
    done = {}
    if out_path.is_file():
        for line in out_path.read_text().splitlines():
            r = json.loads(line)
            done[r['row_id']] = r
    results, lock = dict(done), threading.Lock()
    by_source = {}
    for row in rows:
        family = family_of(row)
        content, field = content_of(row, family)
        rid = row_id(row, content)
        if rid in done:
            continue
        code, reason = extraction(content, family)
        base = dict(row_id=rid, model=label_of(row), family=family, file=row['_file'], problem=row.get('problem'),
                    group=row.get('group'), index=row.get('index'), prompt_id=row.get('prompt_id'), content_field=field,
                    truncated=truncated(row), finish_reason=row.get('finish_reason'), parse_ok=row.get('parse_ok'),
                    think_forced=row.get('forced_think_end', row.get('thinking_hit_budget')),
                    completion_tokens=row.get('completion_tokens'), thinking_tokens=row.get('thinking_tokens'),
                    extract=reason, code_chars=len(code),
                    code_sha256=hashlib.sha256(code.encode()).hexdigest() if code else None)
        if not code:
            results[rid] = dict(base, status='no_code', reward=0.0, score=None, msg=reason)
            with out_path.open('a') as f:
                f.write(json.dumps(results[rid]) + '\n')
            continue
        by_source.setdefault(base['code_sha256'], (code, []))[1].append(base)
    todo = queue.Queue()
    for digest, (code, bases) in by_source.items():
        todo.put((digest, code, bases))
    print(f'{len(rows)} rows, {len(results)} done or without code, {todo.qsize()} distinct sources to grade on '
          f'{len(worker_boxes)} boxes of {len(worker_boxes[0])} CPUs', flush=True)

    def work(box):
        while True:
            try:
                digest, code, bases = todo.get_nowait()
            except queue.Empty:
                return
            graded = grade(code, box, args, args.out / 'work' / digest[:16])
            with lock:
                with out_path.open('a') as f:
                    for base in bases:
                        results[base['row_id']] = dict(base, **graded, duplicate_of=None if base is bases[0]
                                                       else bases[0]['row_id'])
                        f.write(json.dumps(results[base['row_id']]) + '\n')
                print(f"{bases[0]['model']} g{bases[0]['group']} i{bases[0]['index']} x{len(bases)}: {graded['status']} "
                      f"score={graded.get('score')} {graded.get('msg', '')[:100]}", flush=True)

    threads = [threading.Thread(target=work, args=(box,)) for box in worker_boxes]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    summary = summarize(list(results.values()))
    meta = dict(inputs=[str(p) for p in args.input], headers=headers, suite=args.suite, tle_policy=args.tle_policy,
                census=args.census, boxes=worker_boxes)
    (args.out / 'summary.json').write_text(json.dumps(dict(meta=meta, models=summary), indent=1) + '\n')
    (args.out / 'summary.md').write_text(markdown(summary))
    print(markdown(summary))


if __name__ == '__main__':
    main()
