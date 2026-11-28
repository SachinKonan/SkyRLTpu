"""Kakeya generation-probe tool: extraction parity with the training client, grading rows, summary, prompt."""
import json
import shutil

import pytest

from tpu.science import kakeya_verify as kv
from tpu.science.tools import probe_grade_kakeya as probe

needs_bwrap = pytest.mark.skipif(shutil.which('bwrap') is None, reason='bubblewrap not installed')
FENCE = '```python\n{}\n```'
CODE = 'def run():\n    return [0.0] * 128'

# (raw completion, family, expected code or '', expected reason)
CASES = [
    ('<think>a</think>\n' + FENCE.format(CODE), 'qwen', CODE + '\n', None),
    ('<think>' + FENCE.format('def run(): pass') + '</think>no code', 'qwen', '', 'no_code_block'),
    ('<think>long reasoning', 'qwen', '', 'no_answer_boundary'),
    ('<think>a</think>' + FENCE.format('x = 1') + ' text ' + FENCE.format(CODE), 'qwen', CODE + '\n', None),
    ('<think>a</think>```py\n' + CODE + '\n```', 'qwen', CODE + '\n', None),
    ('<think>a</think>```python\ndef run():\n    return', 'qwen', '', 'unclosed_fence'),
    ('<|channel>thought t<channel|>' + FENCE.format(CODE), 'gemma', CODE + '\n', None),
    ('<|channel>thought ' + FENCE.format(CODE), 'gemma', '', 'no_answer_boundary'),
    ('<|start|>assistant to=self<|message|>t<|eom|><|start|>assistant to=user<|message|>' + FENCE.format(CODE)
     + '<|eot|>', 'muse', CODE + '\n', None),
    ('<|start|>assistant to=self<|message|>' + FENCE.format(CODE), 'muse', '', 'no_answer_boundary'),
    (FENCE.format(CODE), 'muse', CODE + '\n', None),
    ('<|message_model|><|content_thinking|>t<|end_message|><|message_model|><|content_text|>'
     + FENCE.format(CODE) + '<|end_message|>', 'inkling', CODE + '\n', None),
    ('<|message_model|><|content_thinking|>' + FENCE.format(CODE), 'inkling', '', 'no_answer_boundary'),
    (FENCE.format(CODE), 'inkling', CODE + '\n', None),
    ('<think>a</think>```python\n\n```', 'qwen', '', 'empty_code'),
]


@pytest.mark.parametrize('text,family,code,reason', CASES)
def test_extract_outcomes(text, family, code, reason):
    assert probe.extract(text, family) == (code, reason)
    assert probe.extract_code(text, family) == code


@pytest.mark.parametrize('text,family,code,reason', CASES)
def test_extraction_matches_the_training_clients_answer_only_rule(text, family, code, reason):
    """Same program as discover's answer_only_code on what the model's renderer hands it."""
    builder = pytest.importorskip('ttt_discover.tinker_utils.dataset_builder')
    if family in ('qwen', 'gemma'):
        content = text   # these renderers keep the thinking in content
    else:
        answer, _ = probe.answer_channel(text, family)   # Muse/Inkling renderers split the answer channel
        content = answer or ''
    theirs = builder.answer_only_code(dict(content=content), family if family != 'inkling' else 'muse', False)
    # A whitespace-only block is "\n" there and '' here: both fail check_format and are never graded.
    assert theirs.strip() == code.strip()


def test_muse_split_matches_rosetta_stone():
    rosetta = pytest.importorskip('ttt_discover.tinker_utils.rosetta_stone')
    for text, family, _, _ in CASES:
        if family == 'muse':
            content = rosetta.parse(text, 'muse_glimmer').content
            answer, _ = probe.answer_channel(text, 'muse')
            assert (answer or '') == content


def test_model_family():
    assert probe.model_family('Qwen/Qwen3.5-27B') == 'qwen'
    assert probe.model_family('google/Gemma-4-31B-it') == 'gemma'
    assert probe.model_family('Muse-Glimmer-30B') == 'muse'
    assert probe.model_family('thinkingmachines/Inkling-2-Mini') == 'inkling'
    with pytest.raises(ValueError):
        probe.model_family('llama')


def test_extraction_helpers_import_only_the_standard_library():
    import ast
    tree = ast.parse(open(probe.__file__).read())
    top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    names = {a.name.split('.')[0] for n in top if isinstance(n, ast.Import) for a in n.names}
    names |= {n.module.split('.')[0] for n in top if isinstance(n, ast.ImportFrom)}
    assert names <= {'argparse', 'hashlib', 'json', 'math', 'os', 'pathlib', 'queue', 're', 'sys', 'threading', 'time'}


def test_reference_areas_match_the_validator():
    assert probe.ALPHAEVOLVE_AREA == kv.ALPHAEVOLVE_AREA and probe.RECORD_AREA == kv.RECORD_AREA and probe.TIE == kv.TIE


def test_percentile_and_cpus():
    assert probe.percentile([], 0.5) is None
    assert probe.percentile([1, 2, 3, 4], 0.5) == 2.5
    assert probe.percentile([5], 0.9) == 5
    assert probe.parse_cpus('0-2,7') == [0, 1, 2, 7]


def test_seed_prompt_is_the_env_question_and_exports(tmp_path):
    from tpu.science import kakeya_env
    fields = kakeya_env.seed_state_fields()
    expected = kakeya_env.render_prompt(kv.SEED_PROGRAM, fields['observation'], -fields['value'], kv.KEICH)
    assert probe.seed_prompt() == expected
    spec = probe.export_prompt(tmp_path)
    assert (tmp_path / 'seed_prompt.txt').read_text() == expected
    saved = json.loads((tmp_path / 'probe_prompt.json').read_text())
    assert saved == json.loads(json.dumps(spec))
    assert saved['messages'] == [dict(role='user', content=expected)]
    assert saved['problem'] == 'kakeya'
    assert saved['extraction']['function'] == 'ttt_discover.tinker_utils.dataset_builder:answer_only_code'
    assert saved['extraction']['client_env']['TTD_ANSWER_ONLY_CODE'] == '1'
    assert set(saved['extraction']['families']) == set(probe.FAMILIES)
    assert saved['gen'] == dict(context_window=28672, phase1_max_tokens=22528, answer_tokens_approx=6144,
                                temperature=1.0, native_thinking_budget=True, note=saved['gen']['note'])
    assert saved['seed']['program'] == kv.SEED_PROGRAM and saved['seed']['prompt_chars'] == len(expected)
    assert saved['seed']['reward'] == pytest.approx(0.5, abs=1e-12)
    assert saved['grading']['budget_s'] == 300
    assert {'branch', 'commit'} <= set(saved['repo'])
    assert '{' + 'BUDGET}' not in expected and 'killed at 300 s' in expected


def test_record_code_uses_the_renderers_parsed_content():
    # On-prem sampler rows: parsed_content is what the client hands answer_only_code.
    row = dict(model='qwen', completion_text='t</think>' + FENCE.format(CODE) + '<|im_end|>',
               parsed_content='t</think>' + FENCE.format(CODE))
    assert probe.record_code(row, 'qwen') == (CODE + '\n', None, 'parsed_content')
    # Muse: parsed content is the to=user channel; an empty one (thinking never closed) is no code even if the
    # raw text holds a fenced block in the reasoning.
    row = dict(model='muse', completion_text='to=self<|message|>' + FENCE.format(CODE), parsed_content='')
    assert probe.record_code(row, 'muse') == ('', 'no_code_block', 'parsed_content')
    # Inkling rows: answer_text is the renderer's content.
    row = dict(model='thinkingmachines/Inkling-2-Mini:peft:65536:free', completion_text='x', thinking_text='t',
               answer_text=FENCE.format(CODE))
    assert probe.record_code(row, 'inkling') == (CODE + '\n', None, 'answer_text')
    # No parsed content: the raw completion with the renderer split done here.
    assert probe.record_code(dict(completion_text='<channel|>' + FENCE.format(CODE)), 'gemma')[2] == 'completion_text'
    assert probe.record_code(dict(code='  '), 'qwen') == ('', 'empty_code', 'given')


def test_record_code_is_checked_against_the_client_function():
    builder = pytest.importorskip('ttt_discover.tinker_utils.dataset_builder')
    client = probe.client_answer_only_code()
    assert client is builder.answer_only_code
    for text, family, code, _ in CASES:
        row = dict(completion_text=text, parsed_content=text if family in ('qwen', 'gemma') else
                   (probe.answer_channel(text, family)[0] or ''))
        assert probe.record_code(row, family, client)[0].strip() == code.strip()


def test_load_records_skips_inkling_header(tmp_path):
    path = tmp_path / 'inkling.jsonl'
    path.write_text(json.dumps(dict(header=True, settings=dict(renderer='tml_v0'))) + '\n\n'
                    + json.dumps(dict(model='m', answer_text='')) + '\n')
    records, headers = probe.load_records([path])
    assert records == [('inkling.jsonl:3', dict(model='m', answer_text=''))]
    assert headers == {'inkling.jsonl': dict(renderer='tml_v0')}


def test_load_records_refuses_duplicate_file_names(tmp_path):
    for folder in ('a', 'b'):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / 'qwen.jsonl').write_text('{}\n')
    with pytest.raises(SystemExit):
        probe.load_records([tmp_path / 'a' / 'qwen.jsonl', tmp_path / 'b' / 'qwen.jsonl'])


INK = 'thinkingmachines/Inkling-2-Mini:peft:65536:free'


@needs_bwrap
def test_probe_grades_sampler_rows_end_to_end(tmp_path, monkeypatch):
    monkeypatch.delenv('KAKEYA_BUDGET_S', raising=False)
    cue = 't</think>\n\nHere is the final complete program:\n\n'
    onprem = [
        dict(model='qwen', group=0, index=0, completion_text=cue + FENCE.format(kv.SEED_PROGRAM) + '<|im_end|>',
             parsed_content=cue + FENCE.format(kv.SEED_PROGRAM), finish_reason='stop', forced_think_end=True),
        dict(model='qwen', group=0, index=1, completion_text='x ' * 50, parsed_content='x ' * 50,
             finish_reason='length', hit_context_ceiling=True),
        dict(model='gemma', group=0, index=0, parsed_content='<channel|>' + FENCE.format(
            'def run():\n    while True:\n        pass'), completion_text='', finish_reason='stop'),
        dict(model='gemma', group=0, index=1, code='import os\ndef run():\n    return [0.0] * 128\n'),
    ]
    inkling = [dict(header=True, settings=dict(renderer='tml_v0')),
               dict(model=INK, group=0, index=0, completion_text='', answer_text=FENCE.format('def run():\n    return 1 / 0'),
                    finish_reason='stop')]
    (tmp_path / 'onprem.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in onprem))
    (tmp_path / 'inkling.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in inkling))
    out = tmp_path / 'out'
    inputs = [str(tmp_path / 'onprem.jsonl'), str(tmp_path / 'inkling.jsonl')]
    probe.main(['--input', *inputs, '--output', str(out), '--workers', '3', '--budget', '3'])
    rows = {r['key']: r for r in map(json.loads, (out / 'graded.jsonl').read_text().splitlines())}
    assert len(rows) == 5
    ok = rows['onprem.jsonl:1']
    assert ok['status'] == 'ok' and ok['exit_class'] == 'returned' and ok['area'] == pytest.approx(kv.KEICH, abs=1e-15)
    assert ok['reward'] == pytest.approx(0.5, abs=1e-12) and ok['wall_s'] < 3 and ok['code'] == kv.SEED_PROGRAM.strip() + '\n'
    assert ok['extraction_source'] == 'parsed_content' and ok['forced_think'] and not ok['truncated']
    cut = rows['onprem.jsonl:2']
    assert cut['status'] == 'no_code' and cut['extraction'] == 'no_answer_boundary' and cut['truncated']
    assert rows['onprem.jsonl:3']['status'] == 'timeout' and rows['onprem.jsonl:3']['exit_class'] == 'timeout'
    assert rows['onprem.jsonl:3']['wall_s'] >= 3
    assert rows['onprem.jsonl:4']['status'] == 'compile_error' and rows['onprem.jsonl:4']['exit_class'] == 'static_reject'
    ink = rows['inkling.jsonl:2']
    assert ink['model'] == 'inkling' and ink['status'] == 'runtime_error' and ink['exit_class'] == 'exception'
    assert ink['error_kind'] == 'ZeroDivisionError'
    assert all(r['reward'] == 0 for k, r in rows.items() if k != 'onprem.jsonl:1')
    assert json.loads((out / 'headers.json').read_text()) == {'inkling.jsonl': dict(renderer='tml_v0')}
    summary = json.loads((out / 'summary.json').read_text())
    assert summary['qwen']['n'] == 2 and summary['qwen']['valid'] == 1 and summary['qwen']['valid_pct'] == 50
    assert summary['qwen']['truncated'] == 1 and summary['qwen']['no_code'] == 1 and summary['qwen']['truncated_no_code'] == 1
    assert summary['gemma']['timeouts'] == 1 and summary['gemma']['static_reject'] == 1
    assert summary['gemma']['failure_kind'] == {'Timeout': 1, 'StaticCheck': 1}
    assert summary['ALL']['best_area'] == pytest.approx(kv.KEICH, abs=1e-15) and summary['ALL']['n'] == 5
    assert summary['ALL']['wall_max'] >= 3 and summary['ALL']['wall_p50'] is not None
    assert '| inkling | 1 | 0.0 |' in (out / 'summary.md').read_text()
    assert summary['qwen']['below_alphaevolve'] == 0 and summary['qwen']['below_record'] == 0
    # Resume: nothing is regraded.
    probe.main(['--input', *inputs, '--output', str(out), '--workers', '1', '--budget', '3'])
    assert len((out / 'graded.jsonl').read_text().splitlines()) == 5


@needs_bwrap
def test_client_row_records_wall_time_and_exit_class(monkeypatch):
    from tpu.science import kakeya_env
    monkeypatch.setenv('KAKEYA_BUDGET_S', '2')
    local = lambda program, budget, key: (kakeya_env.grade_local(program, budget), False)
    parent = kv.keich_intercepts()
    ok = kakeya_env.grade_code(kv.SEED_PROGRAM, parent, local)['metrics']
    assert ok['kakeya/exit_class'] == 'returned' and ok['kakeya/exit_code'] == 0
    assert 0 < ok['kakeya/wall_s'] < 2 and ok['kakeya/grade_s'] >= ok['kakeya/wall_s']
    slow = kakeya_env.grade_code('def run():\n    while True:\n        pass\n', parent, local)['metrics']
    assert slow['kakeya/status'] == 'timeout' and slow['kakeya/exit_class'] == 'timeout' and slow['kakeya/wall_s'] >= 2
    rejected = kakeya_env.grade_code('import os\ndef run():\n    return []\n', parent, local)['metrics']
    assert rejected['kakeya/exit_class'] == 'static_reject' and 'kakeya/wall_s' not in rejected


def test_default_budget_is_horizonmath_300s(monkeypatch):
    from tpu.science import kakeya_env
    monkeypatch.delenv('KAKEYA_BUDGET_S', raising=False)
    assert kakeya_env.DEFAULT_BUDGET_S == 300 == kakeya_env.budget_seconds()
    monkeypatch.setenv('KAKEYA_BUDGET_S', '')
    assert kakeya_env.budget_seconds() == 300
