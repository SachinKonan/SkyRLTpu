#!/usr/bin/env python3
"""Offline tests for probe_sample.py / probe_farms.py: a fake farm (httpx.MockTransport) speaks the ingress lease
and generation API; the production completer and payload builder run unchanged. No network.

    PYTHONPATH=<repo>/third_party/discover <venv python> test_probe.py            # stub tokenizer/renderer
    ... test_probe.py --real qwen   # on a client host: the model's real tokenizer + renderer, still no network
"""
import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import httpx  # noqa: E402
import tinker  # noqa: E402

import probe_farms  # noqa: E402
import probe_sample  # noqa: E402


def ensure_tinker_extension():
    """The pinned client SDK carries thinking_token_budget / loss_mask; a stock SDK gets a minimal stand-in."""
    try:
        tinker.types.SampledSequence(stop_reason='stop', _tokens_list=[1], _logprobs_list=[0.0], loss_mask=[1.0],
                                     thinking_budget={}, served_by=None)
        has_seq = True
    except TypeError:
        has_seq = False
    if getattr(tinker.SamplingParams(max_tokens=2, thinking_token_budget=1), 'thinking_token_budget', None) != 1:
        class SamplingParams(tinker.SamplingParams):
            thinking_token_budget: int | None = None
        tinker.SamplingParams = SamplingParams
        print('note: stock tinker SDK, using a SamplingParams stand-in with thinking_token_budget')
    if not has_seq:
        class SampledSequence:
            def __init__(self, stop_reason, _tokens_list, _logprobs_list, loss_mask=None, thinking_budget=None,
                         served_by=None):
                self.stop_reason, self.tokens, self.logprobs = stop_reason, _tokens_list, _logprobs_list
                self.loss_mask, self.thinking_budget, self.served_by = loss_mask, thinking_budget, served_by

        class SampleResponse:
            def __init__(self, sequences):
                self.sequences = sequences
        tinker.types.SampledSequence, tinker.types.SampleResponse = SampledSequence, SampleResponse
        print('note: stock tinker SDK, using SampledSequence/SampleResponse stand-ins')


class CharTokenizer:
    eos_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, tokens):
        return ''.join(chr(t) for t in tokens)


class StubRenderer:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def build_generation_prompt(self, messages):
        text = ''.join(f'<{m["role"]}>{m["content"]}' for m in messages) + '<assistant>'
        return tinker.ModelInput.from_ints(self.tokenizer.encode(text))

    def get_stop_sequences(self):
        return [7]

    def parse_response(self, tokens):
        return {'role': 'assistant', 'content': self.tokenizer.decode(tokens).split('</think>')[-1]}, True


class FakeFarm:
    """The ingress endpoints probe_sample uses, with the thinking-budget middleware's response shape."""

    def __init__(self, model, tokenizer, transition, *, fail=False, leased_by=None, ignore_override=False):
        self.model, self.tok, self.transition, self.fail = model, tokenizer, transition, fail
        self.ignore_override = ignore_override
        self.lease = dict(lease_id='other', owner_run=leased_by) if leased_by else None
        self.payloads, self.contracts, self.jobs, self.log = [], [], {}, []

    def status(self):
        lease = self.lease or {}
        return dict(state='ready' if lease else 'unleased', owner_run=lease.get('owner_run'),
                    lease_id=lease.get('lease_id'),
                    capabilities=dict(compatibility_sha256='c0ffee', contract=dict(model=self.model)))

    def choices(self, payload):
        cap, total = payload['thinking_token_budget'], payload['max_tokens']
        transition = self.transition
        if payload.get('forced_thinking_transition') and not self.ignore_override:
            # thinking_budget_api.prepare_request: tokenizer.encode(transition, add_special_tokens=False)
            transition = self.tok.encode(payload['forced_thinking_transition'], add_special_tokens=False)
        out = []
        for i in range(payload['n']):
            if i % 3 == 0:   # closed its own thinking inside the budget
                tokens, forced = self.tok.encode('ok</think>answer'), []
                finish = 'stop'
            elif i % 3 == 1:  # budget exhausted: forced transition, then a short answer
                tokens = [ord('t')] * cap + transition + self.tok.encode('code')
                forced = list(range(cap, cap + len(transition)))
                finish = 'stop'
            else:             # forced, then runs to max_tokens (the context ceiling)
                tokens = [ord('t')] * cap + transition
                tokens += [ord('z')] * (total - len(tokens))
                forced = list(range(cap, cap + len(transition)))
                finish = 'length'
            mask = [0.0 if j in forced else 1.0 for j in range(len(tokens))]
            out.append(dict(index=i, token_ids=tokens, finish_reason=finish, loss_mask=mask,
                            forced_token_positions=forced, logprobs=dict(token_logprobs=[-0.5] * len(tokens)),
                            thinking_budget=dict(enforced=True, forced=bool(forced), budget_basis='phase1_generated_tokens',
                                                 counted_phase1_tokens=min(cap, len(tokens)), thinking_tokens=cap,
                                                 answered=True),
                            served_by=dict(farm='fake')))
        return out

    async def handler(self, request):
        path, method = request.url.path, request.method
        body = json.loads(request.content) if request.content else {}
        self.log.append((method, path))
        if path == '/status':
            return httpx.Response(200, json=self.status())
        if path == '/acquire_lease':
            if body.get('lease_id'):
                if not self.lease or body['lease_id'] != self.lease['lease_id']:
                    return httpx.Response(409, json={'detail': 'missing or stale lease ID'})
                return httpx.Response(200, json=self.status())
            if self.lease:
                return httpx.Response(409, json={'detail': 'farm is already leased'})
            assert body['compatibility_sha256'] == 'c0ffee' and 30 <= body['ttl_seconds'] <= 86400
            self.lease = dict(lease_id='L1', owner_run=body['owner_run'])
            return httpx.Response(200, json=self.status())
        if path == '/release_lease':
            assert self.lease and body['lease_id'] == self.lease['lease_id']
            self.lease = None
            return httpx.Response(200, json={'state': 'unleased', 'released': True})
        lease_ok = self.lease and request.headers.get('x-lease-id') == self.lease['lease_id']
        if path == '/skyrl/v1/generation/submit':
            payload = body['payload']
            # serving.py check_generation_payload
            if not lease_ok:
                return httpx.Response(409, json={'detail': 'missing or stale lease ID'})
            if payload.get('stream') or payload.get('seed') is not None or payload.get('model') != self.model:
                return httpx.Response(400, json={'detail': 'bad payload'})
            if body.get('contract', {}).get('model') not in (None, payload['model']):
                return httpx.Response(409, json={'detail': 'contract mismatch: model'})
            self.payloads.append(payload)
            self.contracts.append(body.get('contract'))
            self.jobs[body['request_id']] = payload
            return httpx.Response(202, json={'request_id': body['request_id'], 'state': 'queued'})
        if path.startswith('/skyrl/v1/generation/result/'):
            request_id = path.rsplit('/', 1)[1]
            payload = self.jobs.pop(request_id, None)
            if payload is None or not lease_ok:
                return httpx.Response(404, json={'detail': 'unknown'})
            if self.fail:
                return httpx.Response(200, json=dict(request_id=request_id, state='failed', queued_seconds=0.1,
                                                     running_seconds=0.2, error={'detail': 'boom', 'status': 500}))
            return httpx.Response(200, json=dict(request_id=request_id, state='done', queued_seconds=0.1,
                                                 running_seconds=1.5,
                                                 result=dict(choices=self.choices(payload))))
        if path.startswith('/skyrl/v1/generation/cancel/'):
            return httpx.Response(200, json={'state': 'cancelling'})
        return httpx.Response(404)


def install(model_short, real):
    """Tokenizer/renderer factories: stubs, or (real=True) the production ones on a client host."""
    from ttt_discover.tinker_utils import misc_utils, renderers
    if real:
        tok = misc_utils.get_tokenizer(probe_sample.MODELS[model_short][0])
        return tok
    tok = CharTokenizer()
    misc_utils.get_tokenizer = lambda name: tok
    renderers.get_renderer = lambda name, tokenizer: StubRenderer(tokenizer)
    return tok


def transition_for(model_short, tok):
    from ttt_discover.tinker_utils import completers
    cls = {'gemma': completers.GemmaTwoPhaseTokenCompleter, 'muse': completers.MuseTwoPhaseTokenCompleter,
           'qwen': completers.QwenTwoPhaseTokenCompleter}[model_short]
    return tok.encode(cls.THINK_CLOSE + cls.ANSWER_CUE, add_special_tokens=False)


def args_for(prompts, out, model, n=32, groups=2, **extra):
    argv = ['--prompts', str(prompts), '--model', model, '--farms', 'http://farm-a:24800', '--n', str(n),
            '--groups', str(groups), '--out', str(out)]
    for k, v in extra.items():
        argv += [f'--{k.replace("_", "-")}', str(v)]
    import argparse  # reuse main()'s parser without running the loop
    parser = argparse.ArgumentParser()
    for flag in ('prompts', 'model', 'farms', 'problem', 'out', 'test_max_tokens', 'test_think_tokens', 'total',
                 'answer_cue', 'cue_label'):
        parser.add_argument('--' + flag.replace('_', '-'), dest=flag,
                            type=int if flag.startswith('test') or flag == 'total' else str)
    for flag, default in (('groups', 2), ('n', 32), ('attempts', 2)):
        parser.add_argument('--' + flag, type=int, default=default)
    args = parser.parse_args(argv)
    probe_sample.normalize_cue_args(args)
    return args


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print('ok  ', msg)


def test_end_to_end(model_short, real, tmp):
    tok = install(model_short, real)
    model_id = probe_sample.MODELS[model_short][0]
    farm = FakeFarm(model_id, tok, transition_for(model_short, tok))
    probe_sample.HTTP_TRANSPORT = httpx.MockTransport(farm.handler)
    prompts = tmp / 'kakeya' / 'probe_prompt.json'
    prompts.parent.mkdir(parents=True, exist_ok=True)
    prompts.write_text(json.dumps(dict(
        messages=[dict(role='system', content='You are an expert.'), dict(role='user', content='Solve it.')],
        extraction=dict(rule='last python block', function='construct'),
        gen=dict(context_window=28672, phase1=22528))))
    out = tmp / 'kakeya' / f'{model_short}.jsonl'
    rc = asyncio.run(probe_sample.run(args_for(prompts, out, model_short)))
    check(rc == 0, f'[{model_short}] run exits 0')
    check(farm.lease is None, f'[{model_short}] lease released at the end')
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    check(len(rows) == 64 and len(farm.payloads) == 2, f'[{model_short}] 2 groups x 32 rows, one request per group')
    p = farm.payloads[0]
    from ttt_discover.tinker_utils import renderers
    renderer = renderers.get_renderer(probe_sample.MODELS[model_short][1], tokenizer=tok)
    mi = renderer.build_generation_prompt(json.loads(prompts.read_text())['messages'])
    P = mi.length
    stops = renderer.get_stop_sequences()
    expected = {'model': model_id, 'prompt': mi.to_ints(), 'n': 32, 'max_tokens': 28672 - P - 50,
                'temperature': 1.0, 'top_p': 1.0, 'top_k': -1, 'logprobs': True, 'stream': False,
                'return_token_ids': True, 'thinking_token_budget': 22528 - P,
                ('stop_token_ids' if all(isinstance(s, int) for s in stops) else 'stop'): list(stops)}
    check(p == expected, f'[{model_short}] payload == production shape (P={P}, max_tokens={28672 - P - 50}, '
                         f'budget={22528 - P}, keys={sorted(p)})')
    check('seed' not in p and p['stream'] is False, f'[{model_short}] no seed, no stream')
    check(farm.contracts[0] == {'model': model_id, 'compatibility_sha256': 'c0ffee'},
          f'[{model_short}] contract = model + compatibility hash')
    r0, r1, r2 = rows[0], rows[1], rows[2]
    check(not r0['forced_think_end'] and not r0['hit_context_ceiling'] and r0['finish_reason'] == 'stop',
          f'[{model_short}] natural close row')
    check(r1['forced_think_end'] and not r1['hit_context_ceiling'], f'[{model_short}] forced </think> row')
    check(r2['forced_think_end'] and r2['hit_context_ceiling'] and r2['finish_reason'] == 'length'
          and r2['completion_tokens'] == 28672 - P - 50, f'[{model_short}] context ceiling row')
    check(all(r['extraction'] == {'rule': 'last python block', 'function': 'construct'} and r['problem'] == 'kakeya'
              and r['model'] == model_short and r['sampling']['path'] == 'native' for r in rows),
          f'[{model_short}] rows carry problem, model short, extraction, native path')
    check(sorted({(r['group'], r['index']) for r in rows}) == [(g, i) for g in range(2) for i in range(32)],
          f'[{model_short}] (group, index) complete')
    check(all(r['timings']['running_seconds'] == 1.5 for r in rows), f'[{model_short}] timings recorded')

    # Resume: nothing re-submitted. Then a torn group is dropped and only it is regenerated.
    rc = asyncio.run(probe_sample.run(args_for(prompts, out, model_short)))
    check(rc == 0 and len(farm.payloads) == 2 and ('POST', '/acquire_lease') in farm.log,
          f'[{model_short}] rerun skips finished groups')
    lines = out.read_text().splitlines()
    out.write_text('\n'.join(lines[:40]) + '\n')  # group 1 torn after 8 rows
    rc = asyncio.run(probe_sample.run(args_for(prompts, out, model_short)))
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    check(rc == 0 and len(farm.payloads) == 3 and len(rows) == 64
          and sorted({(r['group'], r['index']) for r in rows}) == [(g, i) for g in range(2) for i in range(32)],
          f'[{model_short}] torn group dropped and regenerated, no duplicates')
    check(farm.lease is None, f'[{model_short}] lease released after resume runs')


def test_smoke_budget(model_short, real, tmp):
    tok = install(model_short, real)
    model_id = probe_sample.MODELS[model_short][0]
    farm = FakeFarm(model_id, tok, transition_for(model_short, tok))
    probe_sample.HTTP_TRANSPORT = httpx.MockTransport(farm.handler)
    prompts = tmp / 'smoke.json'
    prompts.write_text(json.dumps([dict(problem='smoke', messages=[dict(role='user', content='Say hi.')])]))
    out = tmp / 'smoke.jsonl'
    # The live smoke test uses max_tokens 64 / budget 24 with real tokenizers (Qwen transition ~15 tokens); the
    # char-level stub's transition is ~52 "tokens", so the stub run scales max_tokens to keep the native path.
    think = 24
    total = 64 if real else think + len(farm.transition) + 8
    check(total >= think + len(farm.transition) + 1, f'[{model_short}] transition {len(farm.transition)} tokens fits')
    rc = asyncio.run(probe_sample.run(args_for(prompts, out, model_short, n=2, groups=1,
                                               test_max_tokens=total, test_think_tokens=think)))
    p = farm.payloads[0]
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    check(rc == 0 and p['max_tokens'] == total and p['thinking_token_budget'] == think and p['n'] == 2
          and all(r['sampling']['path'] == 'native' for r in rows),
          f'[{model_short}] smoke flags give max_tokens {total}, budget {think}, n 2 on the same native path')


def test_failures(model_short, real, tmp):
    tok = install(model_short, real)
    model_id = probe_sample.MODELS[model_short][0]
    farm = FakeFarm(model_id, tok, transition_for(model_short, tok), fail=True)
    probe_sample.HTTP_TRANSPORT = httpx.MockTransport(farm.handler)
    prompts = tmp / 'fail.json'
    prompts.write_text(json.dumps([dict(problem='f', messages=[dict(role='user', content='x')])]))
    out = tmp / 'fail.jsonl'
    rc = asyncio.run(probe_sample.run(args_for(prompts, out, model_short, n=2, groups=1)))
    check(rc == 1 and farm.lease is None and not (out.exists() and out.read_text().strip()),
          f'[{model_short}] failed group: exit 1, no rows, lease still released')
    farm = FakeFarm(model_id, tok, transition_for(model_short, tok), leased_by='momo-ing-x:abc')
    probe_sample.HTTP_TRANSPORT = httpx.MockTransport(farm.handler)
    rc = asyncio.run(probe_sample.run(args_for(prompts, tmp / 'leased.jsonl', model_short, n=2, groups=1)))
    check(rc == 2 and farm.lease['owner_run'] == 'momo-ing-x:abc' and ('POST', '/acquire_lease') not in farm.log,
          f'[{model_short}] leased farm untouched (no acquire attempted)')


CPP_CUE = 'Here is the final complete program:\\n\\n```cpp\\n'   # as typed on the command line


def test_answer_cue(model_short, real, tmp):
    tok = install(model_short, real)
    model_id = probe_sample.MODELS[model_short][0]
    from ttt_discover.tinker_utils import completers
    cls = {'gemma': completers.GemmaTwoPhaseTokenCompleter, 'muse': completers.MuseTwoPhaseTokenCompleter,
           'qwen': completers.QwenTwoPhaseTokenCompleter}[model_short]
    close = {'qwen': '\n</think>\n\n', 'gemma': '<channel|>',
             'muse': '<|eom|><|start|>assistant to=user<|message|>'}[model_short]  # thinking_budget_api.FORMATS
    check(cls.THINK_CLOSE == close, f'[{model_short}] completer THINK_CLOSE == farm FORMATS close text')
    cue = 'Here is the final complete program:\n\n```cpp\n'
    farm = FakeFarm(model_id, tok, transition_for(model_short, tok))
    probe_sample.HTTP_TRANSPORT = httpx.MockTransport(farm.handler)
    prompts = tmp / 'p.json'
    prompts.write_text(json.dumps([dict(problem='ahc', messages=[dict(role='user', content='Write C++.')])]))
    out = tmp / f'{model_short}.cppcue.jsonl'
    rc = asyncio.run(probe_sample.run(args_for(prompts, out, model_short, total=40, answer_cue=CPP_CUE,
                                               cue_label='cpp')))
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    check(rc == 0 and [p['n'] for p in farm.payloads] == [32, 8] and len(rows) == 40,
          f'[{model_short}] --total 40 -> groups of 32 + 8')
    check(all(p['forced_thinking_transition'] == close + cue for p in farm.payloads),
          f'[{model_short}] payload forced_thinking_transition = close + cpp cue')
    forced = [r for r in rows if r['forced_think_end']]
    check(forced and all(cue in r['completion_text'] and '```python' not in r['completion_text'] for r in forced),
          f'[{model_short}] forced rows carry the cpp cue, validated by the completer')
    check(all(r['cue'] == 'cpp' and r['sampling']['answer_cue'] == cue for r in rows), f'[{model_short}] rows cue=cpp')
    rc = asyncio.run(probe_sample.run(args_for(prompts, out, model_short, total=40, answer_cue=CPP_CUE,
                                               cue_label='cpp')))
    check(rc == 0 and len(farm.payloads) == 2, f'[{model_short}] cue run resumes (8-row last group counts as done)')
    # Default runs send no override (production payload unchanged).
    farm2 = FakeFarm(model_id, tok, transition_for(model_short, tok))
    probe_sample.HTTP_TRANSPORT = httpx.MockTransport(farm2.handler)
    asyncio.run(probe_sample.run(args_for(prompts, tmp / 'default.jsonl', model_short, n=3, groups=1)))
    check('forced_thinking_transition' not in farm2.payloads[0], f'[{model_short}] default payload has no override')
    # A farm that ignored the override would force the python cue: the completer must refuse that group.
    farm3 = FakeFarm(model_id, tok, transition_for(model_short, tok), ignore_override=True)
    probe_sample.HTTP_TRANSPORT = httpx.MockTransport(farm3.handler)
    rc = asyncio.run(probe_sample.run(args_for(prompts, tmp / 'ignored.jsonl', model_short, n=3, groups=1,
                                               answer_cue=CPP_CUE, cue_label='cpp')))
    check(rc == 1 and not ((tmp / 'ignored.jsonl').exists() and (tmp / 'ignored.jsonl').read_text().strip()) and farm3.lease is None,
          f'[{model_short}] farm ignoring the override -> transition mismatch rejected, no rows, lease released')


def test_probe_farms(tmp):
    reg = dict(time=0, farms=[
        dict(name='tvg-farm-qwen35-a-h00', url='http://10.202.0.1:24800', owner_run=None, state='unleased', ok=True,
             health='healthy', active=0, models=['Qwen/Qwen3.5-27B'], grading=dict(queue_depth=5)),
        dict(name='tvg-farm-qwen35-a-h01', url='http://10.202.0.2:24800', owner_run=None, state='unleased', ok=True,
             health='healthy', active=0, models=['Qwen/Qwen3.5-27B'], grading=dict(queue_depth=0)),
        dict(name='tvg-farm-qwen35-a-h02', url='http://10.202.0.3:24800', owner_run='run:x', state='ready', ok=True,
             health='healthy', active=4, models=['Qwen/Qwen3.5-27B']),
        dict(name='mtrain-farm-qwen35-b-h07', url='http://10.202.0.4:24800', owner_run=None, state='unleased',
             ok=True, health='healthy', active=0, models=['Qwen/Qwen3.5-27B']),
        dict(name='tvg-farm-gemma-a-h03', url='http://10.202.0.5:24800', owner_run=None, state='unleased', ok=True,
             health='healthy', active=0, models=['google/gemma-4-31B-it'])])
    picked = probe_farms.idle_farms(reg, 'qwen')
    check([f['url'] for f in picked] == ['http://10.202.0.2:24800', 'http://10.202.0.1:24800'],
          'probe_farms: idle tvg qwen farms only, least grading first; no leased, no mtrain, no other family')
    if probe_farms.REGISTRY.exists():
        real = json.loads(probe_farms.REGISTRY.read_text())
        for model in ('gemma', 'qwen', 'muse'):
            farms = probe_farms.idle_farms(real, model)
            names = {f['name'] for f in farms}
            by_name = {f['name']: f for f in real['farms']}
            check(all(n.startswith(f'tvg-farm-{probe_farms.FAMILY[model]}-') and not by_name[n].get('owner_run')
                      for n in names), f'probe_farms on live registry: {len(farms)} idle {model}, none mtrain/leased')


def main():
    real = '--real' in sys.argv
    models = [sys.argv[sys.argv.index('--real') + 1]] if real else ['qwen', 'gemma', 'muse']
    ensure_tinker_extension()
    for model in models:
        with tempfile.TemporaryDirectory() as d:
            test_end_to_end(model, real, Path(d))
        with tempfile.TemporaryDirectory() as d:
            test_smoke_budget(model, real, Path(d))
        with tempfile.TemporaryDirectory() as d:
            test_failures(model, real, Path(d))
        with tempfile.TemporaryDirectory() as d:
            test_answer_cue(model, real, Path(d))
    if not real:
        with tempfile.TemporaryDirectory() as d:
            test_probe_farms(Path(d))
    print('ALL PASSED')


if __name__ == '__main__':
    main()
