#!/usr/bin/env python3
"""Generation probe: sample new-problem prompts from idle TPU farms at the exact rl28k production settings.

No grading, no training. Runs ON a client host (the farms' 10.202.x.x ingress IPs are internal):

    R=$HOME/.cache/tvg-gen
    PYTHONPATH=$R/pkg:$R/src:$R/src/tpu:$R/src/third_party/discover HF_HOME=$R/hf HF_HUB_OFFLINE=1 \
      $R/envs/client/bin/python probe_sample.py --prompts probe_prompt.json --problem kakeya --model qwen \
        --farms http://10.202.0.6:24800 --groups 2 --n 32

What is imported, not re-implemented (the production client path, ttt_discover):
  * prompt: renderers.get_renderer(<model's TTD_ENSEMBLE_MODELS renderer>).build_generation_prompt(messages),
    stop = renderer.get_stop_sequences()                                         (rl/types.py ProblemEnv)
  * completer: the same class choice as rl/train.py do_group_rollout_and_filter_constant_reward, then
    policy.sample_group(model_input, stop, n)                                    (rl/train.py, rl/rollouts.py)
    With TTD_NATIVE_THINKING_BUDGET=1 that is _native_group: ONE request per group with
    max_tokens = context_window - prompt - 50 and thinking_token_budget = phase1 - prompt; the farm's
    thinking-budget middleware forces the masked '</think>' + answer cue on budget exhaustion.
  * payload: ttt_discover.rl.ensemble.DirectBaseSamplingClient.request (the frozen-base client, which mirrors
    skyrl/tinker/extra/external_inference.py) and _validate_native_choice (skyrl/backends/native_completion.py).
The only new part is the transport: the payload goes to the farm's leased polling API
(/skyrl/v1/generation/submit + /result) instead of an ingress /v1/completions, the way
tpu/swarm/ray_train/borrowing.py:_polled_generation forwards a trainer's group.
"""
import argparse
import asyncio
import json
import logging
import os
import signal
import sys
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Model short name -> (model id, renderer) as in the production client envs' TTD_ENSEMBLE_MODELS
# (rq4-local/tvg/momo/mtrain/momo-train-*-client-env.json).
MODELS = {
    'gemma': ('google/gemma-4-31B-it', 'gemma4'),
    'qwen': ('Qwen/Qwen3.5-27B', 'qwen3'),
    'muse': ('meta-models/Muse-Glimmer-30B', 'muse_glimmer_high_reasoning'),
}
# rl28k client settings (TTD_M0_CONTEXT_WINDOW, TTD_M0_PHASE1_MAX_TOKENS, TEMPERATURE, GROUP_SIZE).
DEFAULT_CONTEXT_WINDOW = 28672
DEFAULT_PHASE1 = 22528
TEMPERATURE = 1.0
# Sampling env of a live rl28k client (TTD_NATIVE_THINKING_BUDGET etc.), forced so the imported completer
# takes the production branch whatever the caller's shell exports.
PRODUCTION_ENV = {'TTD_NATIVE_THINKING_BUDGET': '1', 'TTD_MIN_THINK_TOKENS': '0',
                  'TTD_QWEN_TWO_PHASE': '1', 'TTD_QWEN_SAMPLE_GROUP_CHUNK_SIZE': '0'}
UNSET_ENV = ('TTD_FIXED_THINK_TOKENS', 'TTD_FIXED_TOTAL_TOKENS', 'TTD_FIXED_BUDGET_FIT')

LEASE_TTL_S = 600
LEASE_RENEW_S = 60
POLL_WAIT_S = 60
HTTP_TRANSPORT = None  # tests inject an httpx.MockTransport
log = logging.getLogger('probe')


def expand_escapes(text):
    return text.replace('\\n', '\n').replace('\\t', '\t')


def normalize_cue_args(args, error=None):
    if getattr(args, 'answer_cue', None) is not None:
        args.answer_cue = expand_escapes(args.answer_cue)
        if not args.answer_cue or len(args.answer_cue) > 3500:  # farm limit: whole transition <= 4096 chars
            (error or SystemExit)('--answer-cue must be nonempty and short')
    else:
        args.answer_cue = None
    if getattr(args, 'cue_label', None) is None:
        args.cue_label = 'custom' if args.answer_cue is not None else 'python'


def resolve_model(name):
    if name in MODELS:
        return name, *MODELS[name]
    for short, (model_id, renderer) in MODELS.items():
        if name == model_id:
            return short, model_id, renderer
    raise SystemExit(f'unknown model {name!r}; use one of {sorted(MODELS)}')


def apply_production_env():
    os.environ.update(PRODUCTION_ENV)
    for key in UNSET_ENV:
        os.environ.pop(key, None)


def make_policy(model_id, sampling_client, tokenizer, phase1, context_window):
    """The completer rl/train.py:do_group_rollout_and_filter_constant_reward builds for model_id."""
    from ttt_discover.tinker_utils.completers import (GemmaTwoPhaseTokenCompleter, MuseTwoPhaseTokenCompleter,
                                                      QwenTwoPhaseTokenCompleter)
    if model_id.startswith('google/gemma'):
        cls = GemmaTwoPhaseTokenCompleter
    elif model_id.startswith('meta-models/Muse-Glimmer'):
        cls = MuseTwoPhaseTokenCompleter
    elif os.environ.get('TTD_QWEN_TWO_PHASE', '0') == '1':
        cls = QwenTwoPhaseTokenCompleter
    else:
        raise SystemExit(f'{model_id}: production clients use a two-phase completer; refusing another path')
    return cls(sampling_client=sampling_client, tokenizer=tokenizer, phase1_max_tokens=phase1,
               temperature=TEMPERATURE, context_window=context_window,
               min_think_tokens=int(os.environ.get('TTD_MIN_THINK_TOKENS', '0')))


def load_prompts(path, problem_override=None):
    """A list of {problem, messages, ...} or one {messages, extraction, gen} object."""
    data = json.loads(Path(path).read_text())
    items = data if isinstance(data, list) else [data]
    default_problem = problem_override
    if default_problem is None:
        parent = Path(path).resolve().parent
        default_problem = parent.parent.name if parent.name == 'probe' else parent.name
    out = []
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get('messages'), list):
            raise SystemExit(f'{path}: every prompt needs a messages list')
        for m in item['messages']:
            if not isinstance(m, dict) or not isinstance(m.get('role'), str) or not isinstance(m.get('content'), str):
                raise SystemExit(f'{path}: messages must be [{{role, content}}] with string content')
        problem = problem_override or item.get('problem') or default_problem
        gen = item.get('gen') or {}
        out.append(dict(item, problem=problem,
                        context_window=int(gen.get('context_window') or DEFAULT_CONTEXT_WINDOW),
                        phase1=int(gen.get('phase1') or gen.get('phase1_max_tokens') or DEFAULT_PHASE1)))
    if len({p['problem'] for p in out}) != len(out):
        raise SystemExit(f'{path}: problem names must be unique (resume keys on problem, group)')
    return out


def budgets(prompt_tokens, context_window, phase1, test_total=None, test_think=None):
    """(context_window, phase1) the completer is given. test_* shrink a smoke test only: the same code path with
    max_tokens = test_total and thinking_token_budget = test_think."""
    if test_total is None:
        return context_window, phase1
    return prompt_tokens + 50 + test_total, prompt_tokens + test_think


# ---------------------------------------------------------------- resumable output

def group_sizes(n, groups, total=None):
    """Completions per group: groups x n, or (--total) total split into groups of at most n."""
    if total is None:
        return [n] * groups
    return [n] * (total // n) + ([total % n] if total % n else [])


def read_done(out_path, sizes):
    """(problem, group) pairs with all sizes[group] rows in out_path. Rows of an incomplete group (a crash mid-write) are
    dropped from the file so a rerun does not duplicate them."""
    path = Path(out_path)
    if not path.exists():
        return set()
    rows, counts = [], {}
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        rows.append(row)
        key = (row['problem'], row['group'])
        counts[key] = counts.get(key, 0) + 1
    done = {k for k, c in counts.items() if k[1] < len(sizes) and c >= sizes[k[1]]}
    keep = [r for r in rows if (r['problem'], r['group']) in done]
    if len(keep) != len(rows) or len(path.read_text().splitlines()) != len(rows):
        tmp = path.with_suffix(path.suffix + '.tmp')
        tmp.write_text(''.join(json.dumps(r) + '\n' for r in keep))
        os.replace(tmp, path)
    return done


def append_rows(out_path, rows):
    with open(out_path, 'a') as stream:
        stream.write(''.join(json.dumps(r) + '\n' for r in rows))
        stream.flush()
        os.fsync(stream.fileno())


# ---------------------------------------------------------------- farm leases

class FarmError(RuntimeError):
    pass


class Farm:
    """One leased farm: acquire (only if unleased), renew in the background, release."""

    def __init__(self, url, owner, model_id, http):
        self.url, self.owner, self.model_id, self.http = url.rstrip('/'), owner, model_id, http
        self.lease_id = None
        self.compat = None
        self.renewer = None
        self.lost = None

    async def status(self):
        response = await self.http.get(self.url + '/status', timeout=30)
        response.raise_for_status()
        return response.json()

    async def acquire(self):
        status = await self.status()
        if status.get('owner_run') or status.get('lease_id') or status.get('state') != 'unleased':
            raise FarmError(f'{self.url}: not idle (state={status.get("state")}, owner={status.get("owner_run")})')
        caps = status.get('capabilities') or {}
        served = (caps.get('contract') or {}).get('model')
        if served and served != self.model_id:
            raise FarmError(f'{self.url}: serves {served}, not {self.model_id}')
        self.compat = caps.get('compatibility_sha256')
        body = dict(owner_run=self.owner, ttl_seconds=LEASE_TTL_S)
        if self.compat:
            body['compatibility_sha256'] = self.compat
        response = await self.http.post(self.url + '/acquire_lease', json=body, timeout=60)
        if response.status_code != 200:
            raise FarmError(f'{self.url}: acquire refused {response.status_code}: {response.text[:200]}')
        lease = response.json()
        if lease.get('owner_run') != self.owner or not lease.get('lease_id'):
            raise FarmError(f'{self.url}: unexpected acquire answer {lease}')
        self.lease_id = lease['lease_id']
        self.lost = asyncio.Event()
        self.renewer = asyncio.create_task(self._renew())
        log.info('leased %s as %s (lease %s, compat %s)', self.url, self.owner, self.lease_id[:8],
                 (self.compat or '-')[:12])

    async def _renew(self):
        while True:
            await asyncio.sleep(LEASE_RENEW_S)
            try:
                response = await self.http.post(self.url + '/acquire_lease', timeout=30, json=dict(
                    owner_run=self.owner, ttl_seconds=LEASE_TTL_S, lease_id=self.lease_id))
                response.raise_for_status()
            except Exception as exc:  # a missed renewal is retried; the TTL covers ~9 misses
                log.warning('%s: lease renewal failed: %s', self.url, exc)
                if getattr(getattr(exc, 'response', None), 'status_code', None) == 409:
                    self.lost.set()
                    return

    @property
    def headers(self):
        return {'X-Lease-ID': self.lease_id}

    def contract(self, payload):
        """borrowing.py:_generation_contract for a base-model group (no adapter)."""
        contract = dict(model=payload.get('model'), compatibility_sha256=self.compat,
                        renderer_date=os.environ.get('TTD_RENDERER_DATE') or None)
        return {k: v for k, v in contract.items() if v is not None}

    async def generate(self, payload):
        """One group: submit (202), long-poll the result. Returns (result, timing)."""
        if self.lost.is_set():
            raise FarmError(f'{self.url}: lease lost')
        request_id = uuid.uuid4().hex
        started = time.time()
        response = await self.http.post(self.url + '/skyrl/v1/generation/submit', headers=self.headers, timeout=60,
                                        json=dict(request_id=request_id, payload=payload,
                                                  contract=self.contract(payload)))
        if response.status_code != 202:
            raise FarmError(f'{self.url}: submit refused {response.status_code}: {response.text[:300]}')
        try:
            while True:
                if self.lost.is_set():
                    raise FarmError(f'{self.url}: lease lost while group {request_id} ran')
                response = await self.http.get(self.url + f'/skyrl/v1/generation/result/{request_id}',
                                               headers=self.headers, params={'wait': POLL_WAIT_S},
                                               timeout=POLL_WAIT_S + 60)
                if response.status_code == 404:
                    raise FarmError(f'{self.url}: group {request_id} unknown or expired')
                response.raise_for_status()
                view = response.json()
                if view['state'] in ('done', 'failed', 'cancelled'):
                    break
        except BaseException:
            try:
                await self.http.post(self.url + f'/skyrl/v1/generation/cancel/{request_id}', headers=self.headers,
                                     timeout=10)
            except Exception:
                pass
            raise
        timing = dict(request_id=request_id, farm=self.url, submit_unix=round(started, 3),
                      wall_seconds=round(time.time() - started, 3), queued_seconds=view.get('queued_seconds'),
                      running_seconds=view.get('running_seconds'))
        if view['state'] != 'done':
            raise FarmError(f'{self.url}: group {view["state"]}: {view.get("error")}')
        return view['result'], timing

    async def release(self):
        if self.renewer:
            self.renewer.cancel()
            await asyncio.gather(self.renewer, return_exceptions=True)
        if not self.lease_id:
            return
        for attempt in range(5):
            try:
                response = await self.http.post(self.url + '/release_lease', json=dict(lease_id=self.lease_id),
                                                timeout=120)
                body = response.json() if response.status_code == 200 else {}
                if body.get('released') is True:
                    log.info('released %s', self.url)
                    self.lease_id = None
                    return
                log.warning('%s: release answered %s %s', self.url, response.status_code, response.text[:200])
                if response.status_code == 409:  # stale/expired lease id: nothing of ours left to release
                    return
            except Exception as exc:
                log.warning('%s: release attempt %d failed: %s', self.url, attempt + 1, exc)
            await asyncio.sleep(3)
        log.error('%s: lease %s NOT released (expires by itself within %d s)', self.url, self.lease_id, LEASE_TTL_S)


# ---------------------------------------------------------------- sampling client

def _base_client_class():
    from ttt_discover.rl.ensemble import DirectBaseSamplingClient
    return DirectBaseSamplingClient


class FarmSamplingClient:
    """tinker SamplingClient for the production completer: DirectBaseSamplingClient's payload and native-choice
    checks, sent to a leased farm. One instance per group, so its calls belong to that group."""

    def __init__(self, model_id, farm, transition=None):
        self.base = _base_client_class()(farm.url, model_id)
        self.farm = farm
        self.transition = transition  # None = the farm's default (production) transition
        self.calls = []

    def request(self, prompt, num_samples, sampling_params):
        payload = self.base.request(prompt, num_samples, sampling_params)
        if self.transition is not None and payload.get('thinking_token_budget') is not None:
            # thinking_budget_api.prepare_request pops this and forces it instead of FORMATS[...][2].
            payload['forced_thinking_transition'] = self.transition
        return payload

    async def sample_async(self, prompt, num_samples, sampling_params, **_ignored):
        import tinker
        from ttt_discover.rl.ensemble import _validate_native_choice
        payload = self.request(prompt, num_samples, sampling_params)
        budget = payload.get('thinking_token_budget')
        result, timing = await self.farm.generate(payload)
        choices = result.get('choices') or []
        if len(choices) != num_samples:
            raise FarmError(f'{self.farm.url}: {len(choices)} choices for n={num_samples}')
        sequences = []
        for choice in choices:
            if choice.get('finish_reason') == 'abort':
                raise FarmError(f'{self.farm.url}: aborted completion')
            if budget is not None:
                _validate_native_choice(choice, budget, sampling_params.max_tokens)
            if choice.get('finish_reason') not in ('stop', 'length'):
                raise ValueError(f'unsupported sample stop reason: {choice.get("finish_reason")!r}')
            sequences.append(tinker.types.SampledSequence(
                stop_reason=choice['finish_reason'], _tokens_list=choice['token_ids'],
                _logprobs_list=choice['logprobs']['token_logprobs'], loss_mask=choice.get('loss_mask'),
                thinking_budget=choice.get('thinking_budget'), served_by=choice.get('served_by')))
        self.calls.append(dict(timing, n=num_samples, max_tokens=payload['max_tokens'], thinking_token_budget=budget,
                               choices=[dict(finish_reason=c.get('finish_reason'),
                                             thinking_budget=c.get('thinking_budget'),
                                             served_by=c.get('served_by')) for c in choices]))
        return tinker.types.SampleResponse(sequences=sequences)


# ---------------------------------------------------------------- rows

def group_rows(item, group, short, model_id, renderer, tokenizer, outputs, calls, prompt_tokens, context_window,
               phase1, think_cap, total, transition_len, cue=None):
    """One JSONL row per completion. The native path is one call whose choices align with outputs."""
    native = len(calls) == 1 and len(calls[0]['choices']) == len(outputs)
    rows = []
    for index, out in enumerate(outputs):
        tokens = list(out.tokens)
        mask = list(out.maybe_mask) if out.maybe_mask is not None else [1.0] * len(tokens)
        choice = calls[0]['choices'][index] if native else {}
        audit = choice.get('thinking_budget') or {}
        try:
            message, parse_ok = renderer.parse_response(tokens)
            content = message.get('content')
            parsed = content if isinstance(content, str) else json.dumps(content)
        except Exception as exc:  # reported, never fatal: no grading here
            parsed, parse_ok = None, f'parse error: {type(exc).__name__}'
        call = calls[0] if native else None
        rows.append(dict(
            problem=item['problem'], model=short, model_id=model_id, renderer=item.get('_renderer'),
            group=group, index=index, prompt_tokens=prompt_tokens, cue=(cue or {}).get('label', 'python'),
            completion_text=tokenizer.decode(tokens), completion_tokens=len(tokens),
            finish_reason=choice.get('finish_reason') if native else None,
            forced_think_end=any(m == 0 for m in mask),
            forced_token_count=sum(1 for m in mask if m == 0),
            hit_context_ceiling=len(tokens) >= total,
            thinking_tokens=audit.get('counted_phase1_tokens', audit.get('thinking_tokens')),
            answered=audit.get('answered'),
            parsed_content=parsed, parse_ok=parse_ok,
            sampling=dict(context_window=context_window, phase1=phase1, max_tokens=total,
                          thinking_token_budget=think_cap, transition_tokens=transition_len,
                          temperature=TEMPERATURE, n=len(outputs), path='native' if native else 'two_phase_fallback',
                          answer_cue=(cue or {}).get('answer_cue'),
                          forced_thinking_transition=(cue or {}).get('forced_thinking_transition')),
            timings=dict(submit_unix=call['submit_unix'], wall_seconds=call['wall_seconds'],
                         queued_seconds=call['queued_seconds'], running_seconds=call['running_seconds'])
            if call else dict(calls=[{k: c[k] for k in ('submit_unix', 'wall_seconds', 'queued_seconds',
                                                         'running_seconds', 'max_tokens')} for c in calls]),
            farm=call['farm'] if call else sorted({c['farm'] for c in calls}),
            request_id=call['request_id'] if call else None,
            served_by=choice.get('served_by') or getattr(out, 'served_by', None),
            extraction=item.get('extraction'),
            time=round(time.time(), 3)))
    return rows


# ---------------------------------------------------------------- main

async def run(args):
    import httpx
    from ttt_discover.tinker_utils import renderers
    from ttt_discover.tinker_utils.misc_utils import get_tokenizer

    apply_production_env()
    short, model_id, renderer_name = resolve_model(args.model)
    items = load_prompts(args.prompts, args.problem)
    tokenizer = get_tokenizer(model_id)
    renderer = renderers.get_renderer(renderer_name, tokenizer=tokenizer)

    work = []
    for item in items:
        item['_renderer'] = renderer_name
        out = Path(args.out) if args.out else HERE / item['problem'] / f'{short}.jsonl'
        out.parent.mkdir(parents=True, exist_ok=True)
        sizes = group_sizes(args.n, args.groups, args.total)
        done = read_done(out, sizes)
        model_input = renderer.build_generation_prompt(item['messages'])
        stop = renderer.get_stop_sequences()
        prompt_tokens = model_input.length
        context_window, phase1 = budgets(prompt_tokens, item['context_window'], item['phase1'],
                                         args.test_max_tokens, args.test_think_tokens)
        for group, size in enumerate(sizes):
            if (item['problem'], group) in done:
                log.info('skip %s group %d (already in %s)', item['problem'], group, out)
                continue
            work.append(dict(item=item, group=group, size=size, out=out, model_input=model_input, stop=stop,
                             prompt_tokens=prompt_tokens, context_window=context_window, phase1=phase1))
    if not work:
        log.info('nothing to do')
        return 0

    owner = f'probe-{short}'
    failures = 0
    lock = asyncio.Lock()
    async with httpx.AsyncClient(transport=HTTP_TRANSPORT) as http:
        farms = []
        try:
            for url in [u for u in args.farms.split(',') if u.strip()]:
                farm = Farm(url.strip(), owner, model_id, http)
                try:
                    await farm.acquire()
                    farms.append(farm)
                except (FarmError, httpx.HTTPError) as exc:
                    log.error('skip farm: %s', exc)
                    await farm.release()
            if not farms:
                log.error('no farm leased')
                return 2

            async def one(k, job):
                nonlocal failures
                for attempt in range(args.attempts):
                    farm = farms[(k + attempt) % len(farms)]
                    client = FarmSamplingClient(model_id, farm)
                    policy = make_policy(model_id, client, tokenizer, job['phase1'], job['context_window'])
                    if args.answer_cue is not None:
                        # _native_group / _two_phase build and check the transition from THINK_CLOSE + ANSWER_CUE;
                        # the farm forces the same string, so a forced choice validates token for token.
                        policy.ANSWER_CUE = args.answer_cue
                        client.transition = policy.THINK_CLOSE + args.answer_cue
                    think_cap, total = policy._think_budget(job['prompt_tokens']), policy._output_limit(job['prompt_tokens'])
                    transition = len(tokenizer.encode(policy.THINK_CLOSE + policy.ANSWER_CUE, add_special_tokens=False))
                    log.info('%s group %d -> %s (prompt %d, max_tokens %d, thinking budget %d, n %d)',
                             job['item']['problem'], job['group'], farm.url, job['prompt_tokens'], total, think_cap,
                             job['size'])
                    try:
                        outputs = await policy.sample_group(job['model_input'], job['stop'], job['size'])
                    except Exception as exc:  # FarmError, HTTP, native-check failures: retry, never kill the rest
                        log.warning('%s group %d attempt %d failed: %r', job['item']['problem'], job['group'],
                                    attempt + 1, exc)
                        continue
                    rows = group_rows(job['item'], job['group'], short, model_id, renderer, tokenizer, outputs,
                                      client.calls, job['prompt_tokens'], job['context_window'], job['phase1'],
                                      think_cap, total, transition, cue=dict(
                                          label=args.cue_label, answer_cue=policy.ANSWER_CUE,
                                          forced_thinking_transition=client.transition))
                    async with lock:
                        append_rows(job['out'], rows)
                    forced = sum(r['forced_think_end'] for r in rows)
                    ceiling = sum(r['hit_context_ceiling'] for r in rows)
                    log.info('%s group %d done: %d rows, forced </think> %d, context ceiling %d -> %s',
                             job['item']['problem'], job['group'], len(rows), forced, ceiling, job['out'])
                    return
                failures += 1

            await asyncio.gather(*(one(k, job) for k, job in enumerate(work)))
        finally:
            await asyncio.shield(asyncio.gather(*(farm.release() for farm in farms), return_exceptions=True))
            for farm in farms:
                try:
                    status = await farm.status()
                    log.info('after release %s: state=%s owner=%s', farm.url, status.get('state'),
                             status.get('owner_run'))
                except Exception as exc:
                    log.warning('after release %s: status failed: %s', farm.url, exc)
    return 1 if failures else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--prompts', required=True, help='JSON: list of {problem, messages} or one {messages, ...}')
    parser.add_argument('--model', required=True, help='gemma | qwen | muse (or the full model id)')
    parser.add_argument('--farms', required=True, help='farm ingress URL[,URL] (see probe_farms.py)')
    parser.add_argument('--problem', help='problem name (default: the item\'s "problem", else its directory)')
    parser.add_argument('--groups', type=int, default=2)
    parser.add_argument('--n', type=int, default=32)
    parser.add_argument('--out', help='JSONL (default: <this dir>/<problem>/<model>.jsonl)')
    parser.add_argument('--attempts', type=int, default=2, help='tries per group (rotating farms)')
    parser.add_argument('--test-max-tokens', type=int, help='SMOKE TEST ONLY: max_tokens per completion')
    parser.add_argument('--test-think-tokens', type=int, help='SMOKE TEST ONLY: thinking budget')
    parser.add_argument('--total', type=int, help='total completions, in groups of at most --n (overrides --groups)')
    parser.add_argument('--answer-cue', help='override the answer cue forced after the thinking close '
                        '(default: production "Here is the final complete program:\\n\\n```python\\n"); '
                        'backslash-n/t escapes are expanded. Sent as forced_thinking_transition = THINK_CLOSE + cue')
    parser.add_argument('--cue-label', help='rows\' "cue" field (default python, or "custom" with --answer-cue)')
    args = parser.parse_args(argv)
    if (args.test_max_tokens is None) != (args.test_think_tokens is None):
        parser.error('--test-max-tokens and --test-think-tokens go together')
    normalize_cue_args(args, parser.error)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(name)s %(levelname)s %(message)s')
    loop = asyncio.new_event_loop()
    task = loop.create_task(run(args))
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, task.cancel)  # cancel -> finally releases the leases
    try:
        return loop.run_until_complete(task)
    except asyncio.CancelledError:
        log.error('interrupted; leases released')
        return 130
    finally:
        loop.close()


if __name__ == '__main__':
    sys.exit(main())
