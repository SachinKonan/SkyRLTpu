"""Offline grading of a Kakeya-128 generation probe (no training, no farm, no Ray).

Input: one or more probe JSONL files as the samplers write them, e.g. ``probe/kakeya/{qwen,gemma,muse}.jsonl``
(``rq4-local/newproblems/probe/probe_sample.py``: problem, model (qwen | gemma | muse), group, index,
completion_text, parsed_content, parse_ok, finish_reason, forced_think_end, hit_context_ceiling, ...) and
``probe/kakeya/inkling.jsonl`` (``tinker-inkling/ops/inkling_probe.py``: a first line ``{"header": true,
"settings": ...}``, then rows with completion_text, thinking_text, answer_text, finish_reason,
thinking_hit_budget, outcome, ...). Hand-made rows may give ``code`` (already extracted) or only
``completion_text``; ``family`` (qwen | gemma | muse | inkling) overrides the one read from ``model``.

Extraction is the training client's (``TTD_ANSWER_ONLY_CODE=1``, rl28k):
``ttt_discover.tinker_utils.dataset_builder.answer_only_code(message, family, keep_separators=False)`` on the
content the model's renderer parsed (``parsed_content``; Inkling ``answer_text``). When a row has no parsed
content, the same rule is applied to the raw ``completion_text`` (the renderer's answer split done here).
Then ``tpu.science.kakeya_env.grade_code`` grades it as the client does at step 0: static checks, the
preamble with Keich as the parent, ``tpu.science.kakeya_runner`` (bwrap sandbox, bounded JSON, trusted
float64 + exact recheck) pinned to one CPU, the client's own recheck, the v4 contract. ``--workers``
grades run in parallel, one CPU each, each with the candidate budget (default 300 s).

Output (``--output DIR``): ``graded.jsonl`` (one row per completion: status, exit class, reward, area,
wall time, extraction outcome, code, contract), ``summary.json`` and ``summary.md`` (per model: n,
valid %, best/median area and reward, wall p50/p90/max, failure classes, truncation and no-code counts).
Rerunning with the same ``--output`` resumes: rows already in ``graded.jsonl`` (keyed by file name and
line) are kept.

    python -m tpu.science.tools.probe_grade_kakeya --input probe/kakeya/*.jsonl --output DIR --workers 32
    python -m tpu.science.tools.probe_grade_kakeya --summarize DIR          # tables only
    python -m tpu.science.tools.probe_grade_kakeya --export-prompt DIR      # seed_prompt.txt + probe_prompt.json

Run it on a CPU host with free cores (a 300 s budget x 256 programs is ~40 min at 32 workers), not on
a shared login node. Needs bwrap and the client environment (numpy, ttt_discover) on PYTHONPATH.

The extraction helpers at the top import only the standard library, so a sampler can import
``extract_code`` without the grading stack.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import re
import sys
import threading
import time

# ---- extraction (standard library only) ------------------------------------------------------------

FAMILIES = ('qwen', 'gemma', 'muse', 'inkling')
# The answer boundary inside the parsed content for models whose renderer keeps thinking in content.
BOUNDARY = {'qwen': '</think>', 'gemma': '<channel|>'}
# dataset_builder.answer_only_code: the last COMPLETE ```python / ```py block (an unclosed fence is no code).
ANSWER_FENCE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL)
OPEN_FENCE = re.compile(r"```(?:python|py)\s*\n")
# Muse renderer split (rosetta_stone._parse_muse_glimmer): content is the to=user channel only.
MUSE_SELF = re.compile(r"(?:<\|start\|>assistant)?\s*to=self\s*<\|message\|>(.*?)(?:<\|eom\|>|<\|eot\|>|\Z)", re.DOTALL)
MUSE_USER = re.compile(r"(?:<\|start\|>assistant)?\s*to=user\s*<\|message\|>(.*?)(?:<\|eot\|>|<\|eom\|>|\Z)", re.DOTALL)
# Inkling (tml_v0): <|message_model|><|content_thinking|> ... <|end_message|><|message_model|><|content_text|> answer.
INKLING_TEXT, INKLING_THINK = '<|content_text|>', '<|content_thinking|>'
EXTRACTION_RULE = (
    "TTD_ANSWER_ONLY_CODE=1 (rl28k): content = the assistant message as the model's renderer parses it "
    "(probe rows: parsed_content; Inkling rows: answer_text). Qwen: keep the text after the LAST '</think>'; "
    "Gemma: after the LAST '<channel|>'; Muse/Inkling: the content is already the answer channel (Muse "
    "'to=user', Inkling '<|content_text|>'). In that answer the LAST COMPLETE ```python (or ```py) fenced "
    "block, stripped, is the program. No answer boundary, no fence, an unclosed (truncated) fence or an "
    "empty block = no code (reward 0, never graded); never a fallback into the reasoning. The code is "
    "graded as the zero-arg run() module.")


def model_family(model):
    """Answer-format family from a model name (qwen, Qwen/Qwen3.5-27B -> qwen, google/gemma-4-31B-it -> gemma, ...)."""
    name = (model or '').lower()
    for family in FAMILIES:
        if family in name:
            return family
    raise ValueError(f'cannot tell the answer format of model {model!r}; give "family" ({"/".join(FAMILIES)})')


def answer_channel(text, family):
    """(answer text, None) or (None, 'no_answer_boundary') from RAW decoded completion text: the renderer's split
    plus the answer-only boundary. Text with none of Muse's/Inkling's markers is taken to be the answer already."""
    text = text or ''
    if family in BOUNDARY:
        if BOUNDARY[family] not in text:
            return None, 'no_answer_boundary'
        return text.rsplit(BOUNDARY[family], 1)[-1], None
    if family == 'muse':
        final = MUSE_USER.search(text)
        if final is not None:
            return final.group(1), None
        return (None, 'no_answer_boundary') if MUSE_SELF.search(text) else (text, None)
    if family == 'inkling':
        if INKLING_TEXT in text:
            return text.rsplit(INKLING_TEXT, 1)[-1], None
        return (None, 'no_answer_boundary') if INKLING_THINK in text else (text, None)
    raise ValueError(f'unsupported answer family {family!r}')


def code_from_answer(answer):
    """(code, None) or ('', reason) from the answer channel: the last complete python block."""
    blocks = ANSWER_FENCE.findall(answer)
    if not blocks:
        return '', 'unclosed_fence' if OPEN_FENCE.search(answer) else 'no_code_block'
    code = blocks[-1].strip()
    if not code:
        return '', 'empty_code'
    return code + '\n', None


def extract_parsed(content, family):
    """(code, reason) from the renderer's parsed content, as answer_only_code sees it."""
    if family in BOUNDARY:
        if BOUNDARY[family] not in (content or ''):
            return '', 'no_answer_boundary'
        content = content.rsplit(BOUNDARY[family], 1)[-1]
    elif family not in ('muse', 'inkling'):
        raise ValueError(f'unsupported answer family {family!r}')
    return code_from_answer(content or '')


def extract(completion_text, family):
    """(code, None) or ('', reason) from raw completion text;
    reason in no_answer_boundary | unclosed_fence | no_code_block | empty_code."""
    answer, reason = answer_channel(completion_text, family)
    if answer is None:
        return '', reason
    return code_from_answer(answer)


def extract_code(completion_text, family):
    """The program the training client would grade for this raw completion ('' = no code, reward 0)."""
    return extract(completion_text, family)[0]


def client_answer_only_code():
    """The training client's own function, if ttt_discover is importable (else None)."""
    try:
        from ttt_discover.tinker_utils.dataset_builder import answer_only_code
    except Exception:
        return None
    return answer_only_code


def record_code(record, family, client=None):
    """(code, reason, source) for one probe row, exactly as the client would extract it.

    source: given (a ``code`` field) | parsed_content | answer_text (Inkling) | completion_text (raw fallback).
    With ``client`` (the real answer_only_code) the program is the client's; the reason is ours."""
    if record.get('code') is not None:
        code = record['code']
        return (code, None, 'given') if code.strip() else ('', 'empty_code', 'given')
    if family == 'inkling' and isinstance(record.get('answer_text'), str):
        content, source = record['answer_text'], 'answer_text'
    elif isinstance(record.get('parsed_content'), str):
        content, source = record['parsed_content'], 'parsed_content'
    else:
        code, reason = extract(record.get('completion_text'), family)
        return code, reason, 'completion_text'
    code, reason = extract_parsed(content, family)
    if client is not None:
        # This submodule's answer_only_code predates the 'inkling' name; train-ink's treats it like 'muse'.
        theirs = client(dict(content=content), 'muse' if family == 'inkling' else family, False)
        if theirs.strip() != code.strip():
            raise AssertionError(f'extraction differs from the client answer_only_code ({source})')
    return code, reason, source


# ---- grading -----------------------------------------------------------------------------------------

def parse_cpus(text):
    cpus = []
    for part in text.split(','):
        if '-' in part:
            low, high = part.split('-')
            cpus.extend(range(int(low), int(high) + 1))
        elif part:
            cpus.append(int(part))
    return cpus


def seed_parent():
    """The step-0 parent state's intercepts (Keich), as the env's initial state carries them."""
    from tpu.science.kakeya_env import KakeyaEnv
    return KakeyaEnv.create_initial_state().construction


def is_truncated(record):
    """The completion was cut by the token limit (the answer phase ran out), not closed by the model."""
    return (bool(record.get('truncated')) or bool(record.get('hit_context_ceiling'))
            or record.get('finish_reason') in ('length', 'max_tokens'))


def forced_think(record):
    """The thinking budget ran out and the close + answer cue were forced (on-prem / Inkling field names)."""
    return bool(record.get('forced_think_end') or record.get('thinking_hit_budget'))


PASS_THROUGH = ('problem', 'group', 'index', 'prompt_tokens', 'completion_tokens', 'thinking_tokens', 'answer_tokens',
                'finish_reason', 'parse_ok', 'answered', 'outcome', 'model_id', 'farm', 'request_id', 'prompt_id',
                'sample_id')


def model_key(record, family):
    """Summary key: the sampler's short name (qwen/gemma/muse), else the given model name, else the family."""
    model = record.get('model')
    if model in FAMILIES:
        return model
    if model and '/' in model:   # a full id (Inkling's 'thinkingmachines/Inkling-2-Mini:peft:...')
        return family or model
    return model or family


def grade_record(record, key, cpus, parent, client=None):
    """One output row for one input record (never raises: probe faults become status 'probe_error')."""
    from tpu.science import kakeya_env as ke
    started = time.monotonic()
    row = dict(key=key, model=record.get('model'), truncated=is_truncated(record), forced_think=forced_think(record),
               **{k: record[k] for k in PASS_THROUGH if k in record})
    try:
        family = record.get('family') or model_family(record.get('model'))
        row.update(family=family, model=model_key(record, family))
        row['completion_chars'] = len(record.get('completion_text') or '')
        code, reason, source = record_code(record, family, client)
        row.update(extraction=reason or 'ok', extraction_source=source, code_chars=len(code),
                   code_sha256=hashlib.sha256(code.encode()).hexdigest() if code else None, code=code or None)
        if not code:
            row.update(status='no_code', exit_class='no_code', reward=0.0, area=None, msg=f'no code: {reason}')
            return row
        out = ke.grade_code(code, parent, lambda program, budget, request_id: (
            ke.grade_local(program, budget, cpus=cpus), False))
        metrics = out['metrics']
        contract = json.loads(metrics['kakeya/contract_json'])
        row.update(status=metrics['kakeya/status'], exit_class=metrics.get('kakeya/exit_class'),
                   exit_code=metrics.get('kakeya/exit_code'), reward=float(out['reward']),
                   area=float(out['raw_score']) if out['correctness'] else None,
                   wall_s=metrics.get('kakeya/wall_s'), cpu_s=metrics.get('kakeya/cpu_s'),
                   peak_mem_gib=metrics.get('kakeya/peak_mem_gib'), grade_s=metrics.get('kakeya/grade_s'),
                   error_kind=(contract.get('error') or {}).get('kind'),
                   msg=out['msg'], feedback=out['stdout'], contract=contract)
        if row['area'] is not None:
            row['below_keich'] = bool(row['area'] < ke.kv.KEICH - ke.kv.TIE)
    except Exception as exc:  # a probe or sandbox fault, not a grade
        row.update(status='probe_error', exit_class=None, reward=0.0, area=None,
                   msg=f'{type(exc).__name__}: {exc}'[:600])
    finally:
        row['probe_s'] = time.monotonic() - started
        row['cpus'] = list(cpus)
    return row


def load_records(paths):
    """[(key, record)] of every completion row; key = '<file name>:<line>'. Header lines are skipped
    (returned separately as {file name: settings})."""
    records, headers = [], {}
    names = [Path(path).name for path in paths]
    if len(set(names)) != len(names):
        raise SystemExit(f'input file names must be distinct (rows are keyed by file name and line): {names}')
    for path in paths:
        path = Path(path)
        with path.open() as handle:
            for number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                record = json.loads(line)
                if record.get('header'):
                    headers[path.name] = record.get('settings') or {}
                    continue
                records.append((f'{path.name}:{number}', record))
    return records, headers


def run(args):
    if args.budget:
        os.environ['KAKEYA_BUDGET_S'] = str(int(args.budget))
    from tpu.science import kakeya_env as ke
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    graded_path = output / 'graded.jsonl'
    done = set()
    if graded_path.exists():
        for line in graded_path.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)['key'])
    records, headers = load_records(args.input)
    if headers:
        (output / 'headers.json').write_text(json.dumps(headers, indent=1) + '\n')
    records = [(k, r) for k, r in records if k not in done]
    if args.limit:
        records = records[:args.limit]
    cpus = parse_cpus(args.cpus) if args.cpus else sorted(os.sched_getaffinity(0))
    per_grade = ke.family_limits()[0]
    slots = [cpus[k:k + per_grade] for k in range(0, len(cpus) - per_grade + 1, per_grade)]
    workers = max(1, min(args.workers, len(slots)))
    free = queue.Queue()
    for slot in slots[:workers]:
        free.put(slot)
    import numpy
    runtime = dict(numpy=numpy.__version__, python=sys.version.split()[0], pool=bool(args.pool))
    (output / 'runtime.json').write_text(json.dumps(runtime) + '\n')
    if args.pool:
        # Farm conditions: every grade takes one physical core (sibling idle) from this host's grading core pool,
        # beside whatever else the farm grades; admission load is recorded per row.
        from tpu.science import core_pool
        core_pool.read()   # fail now if the host has no pool
    parent = seed_parent()
    client = client_answer_only_code()
    lock = threading.Lock()
    print(f'probe: {len(records)} to grade ({len(done)} already in {graded_path}), {workers} workers, '
          f'budget {ke.budget_seconds()} s, CPUs {[s[0] for s in slots[:workers]]}, client extraction '
          f'{"checked against answer_only_code" if client else "stdlib copy only"}', file=sys.stderr, flush=True)

    def work(item):
        key, record = item
        if args.pool:
            cores, lease = core_pool.acquire(per_grade, ke.family_limits()[1], deadline_seconds=args.pool_wait,
                                             physical=True)
            with lease:
                row = grade_record(record, key, cores, parent, client)
                row['admission_load'] = getattr(lease, 'admission', None)
            row['runtime'] = runtime
        else:
            slot = free.get()
            try:
                row = grade_record(record, key, slot, parent, client)
            finally:
                free.put(slot)
        with lock, graded_path.open('a') as handle:
            handle.write(json.dumps(row, allow_nan=False, default=float) + '\n')
        print(f"[{row['key']}] {row.get('model')} {row['status']} exit={row.get('exit_class')} "
              f"reward={row['reward']:.6f} wall={row.get('wall_s') or 0:.1f}s", file=sys.stderr, flush=True)
        return row

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(work, records))
    return summarize(output)


# ---- summary -----------------------------------------------------------------------------------------

# kakeya_verify.ALPHAEVOLVE_AREA / RECORD_AREA (copied so --summarize needs no numpy; a test pins them).
ALPHAEVOLVE_AREA = 0.1148103258186177
RECORD_AREA = 0.1091479892
TIE = 1e-12

def percentile(values, q):
    values = sorted(values)
    if not values:
        return None
    position = (len(values) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    return values[low] + (values[high] - values[low]) * (position - low)


def model_summary(rows):
    n = len(rows)
    valid = [r for r in rows if r['status'] == 'ok']
    ran = [r for r in rows if r.get('wall_s') is not None]
    areas = [r['area'] for r in valid]
    rewards = [r['reward'] for r in rows]
    walls = [r['wall_s'] for r in ran]

    def counts(key, subset=rows):
        out = {}
        for r in subset:
            out[str(r.get(key))] = out.get(str(r.get(key)), 0) + 1
        return dict(sorted(out.items(), key=lambda kv: -kv[1]))

    failed = [r for r in rows if r['status'] != 'ok']
    return dict(
        n=n, valid=len(valid), valid_pct=100.0 * len(valid) / n if n else 0.0,
        below_keich=sum(1 for r in valid if r.get('below_keich')),
        below_alphaevolve=sum(1 for a in areas if a < ALPHAEVOLVE_AREA - TIE),
        below_record=sum(1 for a in areas if a < RECORD_AREA - TIE),
        best_area=min(areas) if areas else None, median_area=percentile(areas, 0.5),
        best_reward=max(rewards) if rewards else None, median_reward=percentile(rewards, 0.5),
        median_valid_reward=percentile([r['reward'] for r in valid], 0.5),
        mean_reward=sum(rewards) / n if n else None,
        graded=len(ran), wall_p50=percentile(walls, 0.5), wall_p90=percentile(walls, 0.9),
        wall_max=max(walls) if walls else None,
        timeouts=sum(1 for r in rows if r.get('exit_class') == 'timeout'),
        truncated=sum(1 for r in rows if r.get('truncated')),
        forced_think=sum(1 for r in rows if r.get('forced_think')),
        no_code=sum(1 for r in rows if r['status'] == 'no_code'),
        truncated_no_code=sum(1 for r in rows if r['status'] == 'no_code' and r.get('truncated')),
        static_reject=sum(1 for r in rows if r.get('exit_class') == 'static_reject'),
        probe_errors=sum(1 for r in rows if r['status'] == 'probe_error'),
        status=counts('status'), exit_class=counts('exit_class'), extraction=counts('extraction'),
        failure_kind=counts('error_kind', [r for r in failed if r['status'] not in ('no_code', 'probe_error')]),
        models=sorted({str(r.get('model_id') or r.get('model')) for r in rows}))


def fmt(value, spec):
    return '-' if value is None else format(value, spec)


def summarize(output):
    output = Path(output)
    rows = [json.loads(line) for line in (output / 'graded.jsonl').read_text().splitlines() if line.strip()]
    by_model = {}
    for row in rows:
        by_model.setdefault(str(row.get('model')), []).append(row)
    summary = {model: model_summary(group) for model, group in sorted(by_model.items())}
    summary['ALL'] = model_summary(rows)
    (output / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    lines = ['| model | n | valid % | <Keich | <AlphaEvolve | <record | best area | median area | best reward | median reward | '
             'wall p50 / p90 / max (s) | timeouts | truncated | forced think | no code (truncated) | static rej |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for model, s in summary.items():
        lines.append(f"| {model} | {s['n']} | {s['valid_pct']:.1f} | {s['below_keich']} | {s['below_alphaevolve']} | "
                     f"{s['below_record']} | {fmt(s['best_area'], '.10f')} | "
                     f"{fmt(s['median_area'], '.10f')} | {fmt(s['best_reward'], '.6f')} | {fmt(s['median_reward'], '.6f')} | "
                     f"{fmt(s['wall_p50'], '.1f')} / {fmt(s['wall_p90'], '.1f')} / {fmt(s['wall_max'], '.1f')} | "
                     f"{s['timeouts']} | {s['truncated']} | {s['forced_think']} | {s['no_code']} ({s['truncated_no_code']}) | "
                     f"{s['static_reject']} |")
    lines += ['', '| model | status | exit class | extraction | failure kind |', '|---|---|---|---|---|']
    for model, s in summary.items():
        lines.append(f"| {model} | " + ' | '.join(', '.join(f'{k} {v}' for k, v in s[key].items()) or '-'
                                               for key in ('status', 'exit_class', 'extraction', 'failure_kind')) + ' |')
    text = '\n'.join(lines) + '\n'
    (output / 'summary.md').write_text(text)
    print(text)
    return summary


# ---- the exact step-0 prompt -----------------------------------------------------------------------

def seed_prompt():
    """The user message the client env builds for the step-0 seed state (KakeyaEnv.get_question)."""
    from tpu.science.kakeya_env import KakeyaEnv
    env = object.__new__(KakeyaEnv)   # get_question needs only the state (and a tokenizer for admission)
    env.initial_state = KakeyaEnv.create_initial_state()
    return env.get_question()


# Measured on the real tokenizers (BUILD_NOTES_kakeya.md, text only; the chat template adds a few tokens).
SEED_PROMPT_TOKENS = dict(qwen35_27b=2240, gemma4_31b=2237, muse_glimmer_30b=1895, inkling2_mini=2116)
MESSAGES_NOTE = (
    'No system message: the client sends convo_prefix=None (run_ttd_ensemble.py), so ProblemEnv builds '
    '[{"role": "user", "content": KakeyaEnv.get_question()}]. For Qwen/Gemma/Muse apply each model\'s normal '
    'thinking-mode chat renderer to this one user message (Gemma4Renderer injects its own "<|turn>system\\n'
    '<|think|>" turn, Qwen3.5 uses its native thinking template, Muse muse_glimmer_high_reasoning). Inkling: '
    'train-ink renders it itself (tml_v0 + its own answer-length rule).')


def repo_state():
    """(branch, commit, clean) of the checkout this module runs from."""
    import subprocess
    root = Path(__file__).resolve().parents[3]

    def git(*args):
        return subprocess.run(['git', '-C', str(root), *args], capture_output=True, text=True).stdout.strip()
    return dict(worktree=str(root), branch=git('rev-parse', '--abbrev-ref', 'HEAD'), commit=git('rev-parse', 'HEAD'),
                dirty=bool(git('status', '--porcelain', '--untracked-files=no')))


def export_prompt(folder, context_window=28672, phase1_max_tokens=22528):
    """Write seed_prompt.txt + probe_prompt.json (the AHC probe format, read by probe/probe_sample.py)."""
    from tpu.science import kakeya_env as ke
    from tpu.science import kakeya_verify as kv
    from tpu.science.grading_transport import local_grader_sha256
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    prompt = seed_prompt()
    seed = ke.seed_state_fields()
    (folder / 'seed_prompt.txt').write_text(prompt)
    spec = dict(
        problem='kakeya',
        messages=[dict(role='user', content=prompt)],
        messages_note=MESSAGES_NOTE,
        extraction=dict(
            function='ttt_discover.tinker_utils.dataset_builder:answer_only_code',
            signature='answer_only_code(message: dict, family: str, keep_separators: bool) -> str  ("" = no code); '
                      'the client calls it with message = renderer.parse_response(tokens)[0] (the probe rows\' '
                      'parsed_content) and keep_separators=False (KakeyaEnv)',
            families=dict(qwen='qwen', gemma='gemma', muse='muse', inkling='inkling'),
            families_note=("inkling: train-ink's discover (code/discover-0766e2413eb0) treats 'inkling' like 'muse' (content = answer channel); this submodule's answer_only_code predates the name, so pass 'muse' here"),
            rule=EXTRACTION_RULE,
            raw_text_helper='tpu.science.tools.probe_grade_kakeya:extract_code(completion_text, family) -> str: the same '
                            'program from the raw decoded completion (does the renderer split itself)',
            client_env=dict(TTD_ENV=ke.TTD_ENV, TTD_ANSWER_ONLY_CODE='1', TTD_ANSWER_MODEL_FAMILY='<family>',
                            KAKEYA_BUDGET_S=str(ke.budget_seconds()))),
        gen=dict(context_window=context_window, phase1_max_tokens=phase1_max_tokens,
                 answer_tokens_approx=context_window - phase1_max_tokens, temperature=1.0, native_thinking_budget=True,
                 note='rl28k (Erdos) settings for the on-prem models (Gemma-4-31B, Qwen3.5-27B, Muse-Glimmer-30B): '
                      'prompt + thinking <= 22,528 tokens, then the answer phase to 28,672. Inkling-2-Mini uses '
                      'its own train-ink settings.'),
        seed=dict(name='keich', program=kv.SEED_PROGRAM, area=-float(seed['value']),
                  reward=float(kv.reward(-float(seed['value']))),
                  prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(), prompt_chars=len(prompt),
                  source_char_cap=ke.CODE_CHAR_CAP, tokens_measured=SEED_PROMPT_TOKENS),
        grading=dict(family=ke.FAMILY, contract=ke.CONTRACT, budget_s=ke.budget_seconds(),
                     verify_s=ke.verify_seconds(), grader_sha256=local_grader_sha256(),
                     parent='Keich (kakeya_verify.SEED_PROGRAM), the step-0 seed state',
                     script='python -m tpu.science.tools.probe_grade_kakeya --input <rows.jsonl> --output <dir>'),
        repo=repo_state())
    (folder / 'probe_prompt.json').write_text(json.dumps(spec, indent=1, ensure_ascii=False) + '\n')
    print(f"wrote {folder / 'seed_prompt.txt'} ({len(prompt)} chars) and {folder / 'probe_prompt.json'}")
    return spec


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--input', nargs='+', help='probe JSONL file(s): sampler rows, Inkling rows (header line skipped) or hand-made {model, completion_text | code, [family]}')
    parser.add_argument('--output', help='output folder (graded.jsonl, summary.json, summary.md); resumable')
    parser.add_argument('--workers', type=int, default=8, help='parallel grades, one CPU each (default 8)')
    parser.add_argument('--cpus', help='CPU ids to use, e.g. 0-31 (default: this process affinity)')
    parser.add_argument('--budget', type=int, help='candidate budget in s (default KAKEYA_BUDGET_S or 300)')
    parser.add_argument('--limit', type=int, help='grade at most this many new records')
    parser.add_argument('--pool', action='store_true', help="grade under the host's core pool (farm conditions): "
                        'one physical core per grade, sibling idle; run with the farm venv on a grading host')
    parser.add_argument('--pool-wait', type=int, default=3600, help='core-pool admission deadline per grade (s)')
    parser.add_argument('--summarize', metavar='DIR', help='only rebuild the summary of an output folder')
    parser.add_argument('--export-prompt', metavar='DIR', help='write seed_prompt.txt and probe_prompt.json')
    args = parser.parse_args(argv)
    if args.export_prompt:
        export_prompt(args.export_prompt)
        return 0
    if args.summarize:
        summarize(args.summarize)
        return 0
    if not (args.input and args.output):
        parser.error('--input and --output are required')
    run(args)
    return 0


if __name__ == '__main__':
    sys.exit(main())
