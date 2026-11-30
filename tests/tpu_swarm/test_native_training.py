"""Native rollout parity, fail-closed masks, and TP2 deployment boundaries."""
import asyncio
import ast
import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from test_native_thinking_budget import existing_completers, compat_settings, api, ROOT
from tpu.swarm.ray_train.config import Config
from tpu.swarm.ray_train.commands import inference_environment, inference_command, client_environment

spec = importlib.util.spec_from_file_location('native_validator', ROOT/'skyrl/backends/native_completion.py')
validator = importlib.util.module_from_spec(spec); spec.loader.exec_module(validator)


@pytest.mark.parametrize('model', ['qwen3.5-27b','gemma4-31b','muse-glimmer-30b'])
@pytest.mark.parametrize('grouped', [False, True])
@pytest.mark.parametrize('route', ['external', 'forwarding'])
def test_complete_transport_matches_two_phase(existing_completers, monkeypatch, model, grouped, route):
    monkeypatch.setenv('TTD_QWEN_SAMPLE_GROUP_CHUNK_SIZE','0')
    f=json.loads((ROOT/'tests/tpu_swarm/fixtures/thinking_markers.json').read_text())[model]
    cls=existing_completers[model]
    for example in f['compat_examples'].values():
        first,tail=example['tokens'], f['answer_tail']
        policy=cls(); policy.phase1_max_tokens=100+len(first)
        policy.context_window=policy.phase1_max_tokens+len(f['transition'])+len(tail)+50
        policy.context_buffer=50;policy.temperature=.8;policy.min_think_tokens=0
        class Tok:
            def decode(self,ids):
                assert ids==first
                return example['decoded']
            def encode(self,text,**kw):
                assert text==cls.THINK_CLOSE+cls.ANSWER_CUE
                return f['transition']
        policy.tokenizer=Tok(); calls=[]
        async def sample(chunks, stop, max_tokens):
            calls.append(max_tokens)
            tok=tail if grouped or len(calls)>1 else first
            return tok,[-1.25]*len(tok)
        async def phase1(**kw):
            return SimpleNamespace(sequences=[SimpleNamespace(tokens=first,logprobs=[-1.25]*len(first))])
        policy._sample=sample;policy.sampling_client=SimpleNamespace(sample_async=phase1)
        prompt=SimpleNamespace(length=100,chunks=[])
        monkeypatch.setenv('TTD_NATIVE_THINKING_BUDGET','0')
        expected=(asyncio.run(policy.sample_group(prompt,['STOP'],1))[0] if grouped else asyncio.run(policy(prompt,['STOP'])))
        total=policy.context_window-100-50
        native_calls=[]
        async def native(**kw):
            native_calls.append(kw)
            assert kw['sampling_params'].thinking_token_budget==len(first)
            assert kw['sampling_params'].max_tokens==total
            choice=dict(token_ids=expected.tokens,logprobs={'token_logprobs':[-1.25]*len(expected.tokens)})
            api.annotate_response({'choices':[choice]},compat_settings(f,len(first)),f['end'])
            from test_native_external_transport import roundtrip
            choice['finish_reason'] = 'stop'
            return await roundtrip(route, [choice], len(first), total)
        policy.sampling_client=SimpleNamespace(sample_async=native)
        monkeypatch.setenv('TTD_NATIVE_THINKING_BUDGET','1')
        actual=(asyncio.run(policy.sample_group(prompt,['STOP'],1))[0] if grouped else asyncio.run(policy(prompt,['STOP'])))
        assert actual.tokens==expected.tokens
        assert actual.maybe_logprobs==expected.maybe_logprobs
        assert actual.maybe_mask==expected.maybe_mask
        assert len(native_calls)==1


def choice():
    return dict(token_ids=[5,6,7],loss_mask=[1.,0.,1.],forced_token_positions=[1],
        thinking_budget=dict(enforced=True,forced=True,budget_basis='phase1_generated_tokens',counted_phase1_tokens=1),
        logprobs={'token_logprobs':[-.4,-.5,-.6]})


@pytest.mark.parametrize('bad', ['loss_mask','thinking_budget','forced_token_positions','logprobs'])
def test_missing_transport_evidence_rejected(bad):
    c=choice();c.pop(bad)
    with pytest.raises(ValueError):validator.validate_choice(c,1,3)


@pytest.mark.parametrize('mutation',[lambda c:c['loss_mask'].__setitem__(1,1),lambda c:c['logprobs']['token_logprobs'].__setitem__(0,float('nan')),lambda c:c['thinking_budget'].__setitem__('counted_phase1_tokens',2)])
def test_inconsistent_transport_rejected(mutation):
    c=choice();mutation(c)
    with pytest.raises(ValueError):validator.validate_choice(c,1,3)


def muse_config():
    raw=json.loads((ROOT/'tpu/swarm/ray_train/profiles/smoke9-v5p-muse-ac2-002.json').read_text())
    raw['inference'].update(tp=2,native_thinking_budget=True)
    return Config.from_dict(raw)


def test_tp2_chip_isolation_and_all_six_endpoints():
    c=muse_config();ips=['10.0.0.2','10.0.0.3','10.0.0.4']
    slots=c.engine_slots(ips)
    assert len(slots)==len({s['key'] for s in slots})==6
    root=Path('/runtime'); envs=[]
    for slot in (0,1):
        env=inference_environment(c,root,root/'run',slot=slot);envs.append(env)
        assert env['TPU_CHIPS_PER_PROCESS_BOUNDS']=='1,2,1'
        cmd=inference_command(c,root,root/'source',root/'snapshot',root/'run',slot=slot)
        assert cmd[cmd.index('--tensor-parallel-size')+1]=='2'
        assert cmd[cmd.index('--max-num-seqs')+1]=='16'
        assert cmd[cmd.index('--port')+1]==str(c.ports.engine+slot)
    assert envs[0]['TPU_VISIBLE_CHIPS']=='0,1'
    assert envs[1]['TPU_VISIBLE_CHIPS']=='2,3'
    assert envs[0]['TPU_PROCESS_PORT']!=envs[1]['TPU_PROCESS_PORT']
    assert client_environment(c,root,'10.0.0.1')['TTD_NATIVE_THINKING_BUDGET']=='1'


def test_reject_unsupported_native_min_thinking_and_tp2_model():
    raw=muse_config().to_dict();raw['client_env']['TTD_MIN_THINK_TOKENS']='1'
    with pytest.raises(ValueError,match='min_think'):Config.from_dict(raw)
    raw=muse_config().to_dict();raw['model_preset']='qwen3.5-27b'
    with pytest.raises(ValueError,match='TP2'):Config.from_dict(raw)

@pytest.mark.parametrize('model', ['qwen3.5-27b','gemma4-31b','muse-glimmer-30b'])
def test_native_mixed_group_early_stop_and_forced_transition(existing_completers,monkeypatch,model):
    f=json.loads((ROOT/'tests/tpu_swarm/fixtures/thinking_markers.json').read_text())[model]
    cls=existing_completers[model];p=cls();p.phase1_max_tokens=110;p.context_window=512
    p.context_buffer=50;p.min_think_tokens=0;p.temperature=1
    p.tokenizer=SimpleNamespace(encode=lambda *a,**k:f['transition'], decode=lambda ids:'reasoning')
    rows=[[7,8],[7]*10+f['transition']+f['answer_tail']]
    calls=[]
    async def sample(**kw):
        calls.append(kw);seqs=[]
        for tokens in rows:
            c={'token_ids':tokens,'logprobs':{'token_logprobs':[-.4]*len(tokens)}}
            api.annotate_response({'choices':[c]},compat_settings(f,10),[])
            validator.validate_choice(c,10,362)
            seqs.append(SimpleNamespace(tokens=tokens,logprobs=c['logprobs']['token_logprobs'],loss_mask=c['loss_mask'],thinking_budget=c['thinking_budget']))
        return SimpleNamespace(sequences=seqs)
    p.sampling_client=SimpleNamespace(sample_async=sample)
    monkeypatch.setenv('TTD_NATIVE_THINKING_BUDGET','1')
    monkeypatch.setenv('TTD_QWEN_SAMPLE_GROUP_CHUNK_SIZE','0')
    out=asyncio.run(p.sample_group(SimpleNamespace(length=100),['STOP'],2))
    assert len(calls)==1 and calls[0]['num_samples']==2
    assert out[0].maybe_mask==[1.,1.]
    assert out[1].maybe_mask==[1.]*10+[0.]*len(f['transition'])+[1.]*len(f['answer_tail'])


def test_native_response_uses_json_when_protobuf_cannot_preserve_mask():
    tree=ast.parse((ROOT/'skyrl/tinker/api.py').read_text())
    fn=next(n for n in tree.body if isinstance(n,ast.AsyncFunctionDef) and n.name=='retrieve_future')
    # Execute the actual completed-response branch with both formats accepted.
    branch=next(n for n in ast.walk(fn) if isinstance(n,ast.If) and ast.unparse(n.test)=='future.status == RequestStatus.COMPLETED')
    nodes=branch.body
    test_fn=ast.FunctionDef(name='dispatch',args=ast.arguments(posonlyargs=[],args=[],kwonlyargs=[],kw_defaults=[],defaults=[]),body=nodes,decorator_list=[])
    data={'sequences':[dict(tokens=[1],loss_mask=[0.],thinking_budget={'enforced':True})]}
    ns={'future':SimpleNamespace(result_data=data)}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[test_fn],type_ignores=[])),'api-response','exec'),ns)
    assert ns['dispatch']() is data


def serving_namespace():
    tree=ast.parse((ROOT/'tpu/swarm/ray_train/serving.py').read_text())
    nodes=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in ('Catalog','Ingress','engine_version','pin_deployment_version','versioned_engine','deploy')]
    for n in nodes:
        n.decorator_list=[]
        if isinstance(n,ast.ClassDef):
            for f in n.body:
                if isinstance(f,(ast.FunctionDef,ast.AsyncFunctionDef)):f.decorator_list=[]
    ns={'asyncio':asyncio,'Config':Config,'Path':Path,'time':SimpleNamespace(time=lambda:0), 'json':json, 'hashlib':__import__('hashlib'), '__file__':str(ROOT/'tpu/swarm/ray_train/serving.py')}
    future=ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future,*nodes],type_ignores=[])),'serving','exec'),ns)
    return ns


def test_split_catalog_restart_and_request_routing():
    ns=serving_namespace();c=muse_config();slots=c.engine_slots(['a','b','c'])
    catalog=ns['Catalog']([s['key'] for s in slots],0)
    for s in slots:
        catalog.claim(s['key']);assert catalog.register(s['key'],s['key'],[])
    assert len(catalog.snapshot()['replicas'])==6
    with pytest.raises(RuntimeError,match='restart'):catalog.claim(slots[0]['key'])
    assert slots[1]['key'] not in catalog.snapshot()['exhausted']
    ingress=object.__new__(ns['Ingress']);ingress.engines=list(range(6));ingress.engine_models=None;ingress.next_engine=0
    assert [ingress.select_engine('muse') for _ in range(16)]==list(range(6))*2+[0,1,2,3]


def test_groups_go_to_the_least_loaded_engine_and_rotate_on_ties():
    ns=serving_namespace()
    ingress=object.__new__(ns['Ingress']);ingress.engines=list(range(4));ingress.engine_models=None;ingress.next_engine=0
    # Four n=32 groups fill the four engines in rotation.
    assert [ingress.acquire_engine('qwen',32) for _ in range(4)]==[0,1,2,3]
    # Engine 2 finishes first: the next group goes there, not to engine 0 by rotation.
    ingress.release_engine(2,32)
    assert ingress.acquire_engine('qwen',32)==2
    # A busier engine is skipped even when rotation points at it.
    ingress.release_engine(0,32);ingress.release_engine(1,32);ingress.acquire_engine('qwen',32)
    assert ingress.engine_load==[32,0,32,32] and ingress.acquire_engine('qwen',32)==1
    # Unweighted calls (tokenize) keep plain rotation.
    ingress.engine_load=[0]*4;ingress.next_engine=0
    assert [ingress.select_engine('qwen') for _ in range(6)]==[0,1,2,3,0,1]


def test_a_session_sticks_to_one_engine_until_it_is_full():
    ns=serving_namespace()
    ingress=object.__new__(ns['Ingress']);ingress.engines=list(range(8));ingress.engine_models=None;ingress.next_engine=0
    ingress.config=SimpleNamespace(inference=SimpleNamespace(max_sequences=4))
    # Every turn of a session goes to the same engine (prefix-cache locality), whatever the rotation says.
    first=ingress.acquire_engine('qwen',1,'agent-7');ingress.release_engine(first,1)
    assert all(ingress.acquire_engine('qwen',1,'agent-7')==first for _ in range(3))
    # Sessions spread over the engines by hash.
    assert len({ingress.acquire_engine('qwen',0,f'agent-{i}') for i in range(64)})==8
    # Full engine (max_sequences in flight) with room elsewhere: least loaded instead.
    ingress.engine_load=[0]*8;ingress.engine_load[first]=4
    assert ingress.acquire_engine('qwen',1,'agent-7')!=first
    # Every engine full: stay (queue on the cached engine rather than re-prefill elsewhere).
    ingress.engine_load=[4]*8
    assert ingress.acquire_engine('qwen',1,'agent-7')==first
    # No session: unchanged least-loaded rotation.
    ingress.engine_load=[0]*8;ingress.next_engine=0
    assert [ingress.acquire_engine('qwen',1) for _ in range(3)]==[0,1,2]


def test_session_capacity_is_each_engines_own():
    ns=serving_namespace()
    ingress=object.__new__(ns['Ingress']);ingress.engines=list(range(4));ingress.engine_models=None;ingress.next_engine=0
    ingress.config=SimpleNamespace(inference=SimpleNamespace(max_sequences=16))
    ingress.engine_capacities=[8,8,8,8]
    first=ingress.acquire_engine('qwen',0,'agent-1')
    # Its own engine is full at 8 (not the parent's 16) and a sibling has room: go there.
    ingress.engine_load=[0]*4;ingress.engine_load[first]=8
    assert ingress.acquire_engine('qwen',1,'agent-1')!=first


def test_split_deploy_reserves_disjoint_two_chip_slots():
    ns=serving_namespace();c=muse_config();records=[]
    class Engine:
        @staticmethod
        def options(**kw):
            def bind(*args,**kwargs):records.append((kw,args,kwargs));return len(records)
            return SimpleNamespace(bind=bind, _version=None)
    ns.update(Engine=Engine,serve=SimpleNamespace(start=lambda **kw:None,RunTarget=lambda **kw:kw,run_many=lambda *a,**kw:['handle']))
    class Ingress:
        @staticmethod
        def options(**kw):return SimpleNamespace(bind=lambda *a,**kw:None)
    ns['Ingress']=Ingress
    prepared={ip:{'role':'inference'} for ip in ['a','b','c']}
    assert ns['deploy'](c,prepared,None,'head')=='handle'
    assert len(records)==6
    for options,args,kwargs in records:
        assert options['num_replicas']==1 and options['ray_actor_options']['resources']['TPU']==2
    assert [r[2]['slot'] for r in records]==[0,1,0,1,0,1]


def test_native_source_path_fits_filesystem_name_limit_and_tracks_all_inputs():
    import hashlib
    tree=ast.parse((ROOT/'tpu/swarm/ray_train/host.py').read_text())
    init=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='__init__')
    node=next(n for n in init.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='source_name' for t in n.targets))
    names=[]
    for suffix in ('a'*64,'b'*64):
        identity='a'*64+'-'+'b'*64+'-thinking-'+'c'*64+'-sdk-'+suffix
        assert len(identity)>255
        ns={'hashlib':hashlib,'self':SimpleNamespace(source_identity=identity,config=SimpleNamespace(inference=SimpleNamespace(native_thinking_budget=True)))}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),'host-path','exec'),ns)
        names.append(ns['source_name']);assert len(names[-1])<=255
    assert names[0]!=names[1]


@pytest.mark.parametrize('model', ['qwen3.5-27b', 'gemma4-31b', 'muse-glimmer-30b'])
@pytest.mark.parametrize('n', [1, 32])
@pytest.mark.parametrize('already_answering', [False, True])
def test_stop_exactly_at_cap_returns_server_output_without_continuation(existing_completers, monkeypatch, model, n, already_answering):
    f = json.loads((ROOT/'tests/tpu_swarm/fixtures/thinking_markers.json').read_text())[model]
    cls = existing_completers[model]
    eos = 99
    # A: EOS during reasoning. B: close reasoning, finish the answer, then EOS.
    first = [7] + (f['end'] + f['answer_tail'] if already_answering else [8]) + [eos]
    cap = len(first)
    logprobs = [-0.1 * (i + 1) for i in range(cap)]
    p = cls(); p.phase1_max_tokens = 100 + cap; p.context_window = 512
    p.context_buffer = 50; p.min_think_tokens = 0; p.temperature = 1
    decoded = cls.THINK_CLOSE_MARKER + 'complete answer EOS' if already_answering else 'reasoning EOS'
    p.tokenizer = SimpleNamespace(encode=lambda *a, **k: f['transition'], decode=lambda ids: decoded)
    prompt = SimpleNamespace(length=100, chunks=[])
    native_calls = []
    async def native_sample(**kwargs):
        native_calls.append(kwargs)
        assert kwargs['num_samples'] == n
        assert kwargs['sampling_params'].max_tokens > cap
        c = dict(token_ids=first, logprobs={'token_logprobs': list(logprobs)})
        api.annotate_response({'choices':[c]}, compat_settings(f, cap), [])
        assert c['loss_mask'] == [1.0] * cap
        return SimpleNamespace(sequences=[SimpleNamespace(tokens=list(first), logprobs=list(c['logprobs']['token_logprobs']),
            loss_mask=list(c['loss_mask']), thinking_budget=c['thinking_budget'], stop_reason='stop') for _ in range(n)])
    async def forbidden_continuation(*args, **kwargs):
        pytest.fail('native resumed sampling after the server stopped at the cap')
    p._sample = forbidden_continuation
    p.sampling_client = SimpleNamespace(sample_async=native_sample)
    monkeypatch.setenv('TTD_NATIVE_THINKING_BUDGET', '1')
    monkeypatch.setenv('TTD_QWEN_SAMPLE_GROUP_CHUNK_SIZE', '0')
    out = ([asyncio.run(p(prompt, ['STOP']))] if n == 1
           else asyncio.run(p.sample_group(prompt, ['STOP'], n)))
    assert len(native_calls) == 1 and len(out) == n
    for actual in out:
        assert actual.tokens == first and actual.tokens[-1] == eos
        assert actual.maybe_mask == [1.0] * cap
        assert actual.maybe_logprobs == logprobs


@pytest.mark.parametrize('model', ['qwen3.5-27b', 'gemma4-31b', 'muse-glimmer-30b'])
def test_native_insufficient_headroom_uses_original_wall_behavior(existing_completers, model):
    f = json.loads((ROOT/'tests/tpu_swarm/fixtures/thinking_markers.json').read_text())[model]
    cls = existing_completers[model]; p = cls()
    p.phase1_max_tokens = 104; p.context_window = 154 + len(f['transition'])
    p.context_buffer = 50; p.min_think_tokens = 0; p.temperature = 1
    p.tokenizer = SimpleNamespace(encode=lambda *a, **kw: f['transition'], decode=lambda ids: 'reasoning')
    calls = []
    async def sample(chunks, stop, max_tokens):
        calls.append(max_tokens)
        assert max_tokens == 4
        return [7]*4, [-0.5]*4
    p._sample = sample
    prompt = SimpleNamespace(length=100, chunks=[])
    expected = asyncio.run(p._two_phase(prompt, ['STOP']))
    out = asyncio.run(p._native_group(prompt, ['STOP'], 2))
    assert len(calls) == 3
    for actual in out:
        assert vars(actual) == vars(expected)


def test_native_invalid_cap_is_a_fatal_contract_error(existing_completers):
    cls = existing_completers['qwen3.5-27b']; p = cls()
    p.phase1_max_tokens = 100; p.context_window = 512
    p.context_buffer = 50; p.min_think_tokens = 0
    p.tokenizer = SimpleNamespace(encode=lambda *a, **kw: [1])
    with pytest.raises(Exception, match='positive thinking headroom') as error:
        asyncio.run(p._native_group(SimpleNamespace(length=100), [], 1))
    assert type(error.value).__name__ == 'NativeCompletionError'


def test_extracted_two_phase_algorithm_is_unchanged_from_discover_base():
    import subprocess
    path = 'ttt_discover/tinker_utils/completers.py'
    old = subprocess.check_output(['git', 'show', '1d662eb47971d868d12b03ecc5c050fadf7a6b44:' + path],
        cwd=ROOT/'third_party/discover', text=True)
    def body(source, method, skip):
        cls = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef)
                   and n.name == 'QwenTwoPhaseTokenCompleter')
        fn = next(n for n in cls.body if isinstance(n, ast.AsyncFunctionDef) and n.name == method)
        return [ast.dump(n, include_attributes=False) for n in fn.body[skip:]]
    # The only intended change: budgets go through _think_budget/_output_limit (TTD_FIXED_THINK_TOKENS).
    for before, after in (('self.phase1_max_tokens - prompt_length', 'self._think_budget(prompt_length)'),
                          ('self.context_window - prompt_length - len(t) - len(prefill) - self.context_buffer',
                           'self._output_limit(prompt_length) - len(t) - len(prefill)'),
                          ('self.context_window - prompt_length - len(tokens) - self.context_buffer',
                           'self._output_limit(prompt_length) - len(tokens)'),
                          # ...and the injected close / close + answer cue go through _close_tokens /
                          # _close_and_cue_tokens (same tokens unless TTD_ANSWER_CUE is set; Inkling overrides).
                          ('self.tokenizer.encode(\n                    self.THINK_CLOSE + self.ANSWER_CUE,\n'
                           '                    add_special_tokens=False,\n                )',
                           'self._close_and_cue_tokens()'),
                          ('self.tokenizer.encode(self.THINK_CLOSE, add_special_tokens=False)',
                           'self._close_tokens()')):
        assert before in old
        old = old.replace(before, after)
    current = (ROOT/'third_party/discover'/path).read_text()
    assert body(old, '__call__', 2) == body(current, '_two_phase', 1)


@pytest.mark.parametrize('model', ['qwen3.5-27b', 'gemma4-31b', 'muse-glimmer-30b'])
def test_fixed_thinking_budget_ignores_prompt_length(existing_completers, monkeypatch, model):
    cls = existing_completers[model]; p = cls()
    p.phase1_max_tokens = 16384; p.context_window = 32768; p.context_buffer = 50
    p.min_think_tokens = 0; p.temperature = 1
    p.tokenizer = SimpleNamespace(encode=lambda *a, **kw: [1, 2, 3])
    monkeypatch.setenv('TTD_FIXED_THINK_TOKENS', '12000')
    monkeypatch.setenv('TTD_FIXED_TOTAL_TOKENS', '17000')
    seen = []
    class Sent(Exception):
        pass
    async def sample_async(**kwargs):
        seen.append(kwargs['sampling_params'])
        raise Sent()
    p.sampling_client = SimpleNamespace(sample_async=sample_async)
    for length in (2000, 9000, 15700):
        assert p._think_budget(length) == 12000 and p._output_limit(length) == 17000
        with pytest.raises(Sent):
            asyncio.run(p._native_group(SimpleNamespace(length=length), [], 1))
    assert [(s.thinking_token_budget, s.max_tokens) for s in seen] == [(12000, 17000)] * 3
    with pytest.raises(ValueError, match='leaves no room'):
        p._think_budget(15800)


def test_fixed_budget_fit_shrinks_thinking_by_the_overflow(existing_completers, monkeypatch):
    p = existing_completers['qwen3.5-27b']()
    p.phase1_max_tokens = 16384; p.context_window = 32768; p.context_buffer = 50
    monkeypatch.setenv('TTD_FIXED_THINK_TOKENS', '15500')
    monkeypatch.setenv('TTD_FIXED_TOTAL_TOKENS', '21644')
    monkeypatch.setenv('TTD_FIXED_BUDGET_FIT', '1')
    assert (p._think_budget(11074), p._output_limit(11074)) == (15500, 21644)   # fits: unchanged
    over = 11519 - 11074                                                           # the logged failure
    assert (p._think_budget(11519), p._output_limit(11519)) == (15500 - over, 21644 - over)
    with pytest.raises(ValueError, match='leaves no room'):
        p._think_budget(32768 - 50 - 6144)                                         # no thinking left
    monkeypatch.delenv('TTD_FIXED_BUDGET_FIT')
    with pytest.raises(ValueError, match='leaves no room'):
        p._think_budget(11519)


def test_without_fixed_budget_the_legacy_budget_is_unchanged(existing_completers, monkeypatch):
    p = existing_completers['qwen3.5-27b']()
    p.phase1_max_tokens = 16384; p.context_window = 22528; p.context_buffer = 50
    monkeypatch.delenv('TTD_FIXED_THINK_TOKENS', raising=False)
    assert p._think_budget(4000) == 12384 and p._output_limit(4000) == 22528 - 4000 - 50
