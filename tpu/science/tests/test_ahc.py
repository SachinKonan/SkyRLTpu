"""AHC grader tests. Unit tests run anywhere; sandbox tests need the pinned toolchain:

    AHC_TOOLCHAIN=<stage>/ahc-toolchain AHC_TEST_CPUS=100-103 \
      uv run --isolated --no-project --with pytest --with numpy pytest tpu/science/tests/test_ahc.py
"""
import functools
import json
import os
from pathlib import Path

import pytest

from tpu.science import ahc, ahc_resources as res
from tpu.science.feedback import render_ahc

TOOLCHAIN = os.environ.get('AHC_TOOLCHAIN')
needs_toolchain = pytest.mark.skipif(not (TOOLCHAIN and Path(TOOLCHAIN, 'MANIFEST.sha256').is_file()),
                                     reason='set AHC_TOOLCHAIN to the built ahc-toolchain')
PROMPTS = Path(ahc.__file__).parent / 'prompts' / 'ahc'


@functools.lru_cache(maxsize=1)
def cpus():
    """One run CPU per whole physical core (graded with physical=True, as the farm's box admission does). Cached:
    an in-process evaluate pins this process to its coordinator core, which shrinks the affinity for later tests."""
    text = os.environ.get('AHC_TEST_CPUS')
    if text:
        return [run for run, _ in ahc.physical_cores(ahc._cpulist(text))]
    from tpu.science.ahc_readiness import readiness_cpus
    return readiness_cpus()


# ------------------------------------------------------------------ contract, reward, keys
def test_contract_validates_exactly():
    value = res.contract(slots=64)
    assert res.validate(value) is value
    assert value['program_cpus'] == 65 and value['program_memory_gib'] == 68
    assert value['outer_seconds'] == 60 + 21 + 120
    for bad in (dict(value, time_limit_s=3.0), dict(value, slots=0), dict(value, extra=1), dict(value, tle_policy='x')):
        with pytest.raises(ValueError):
            res.validate(bad)
    # 65 physical cores (coordinator + 64 case slots), each booked as its 2 hyperthreads (sibling held idle).
    assert res.ray_options(value) == dict(num_cpus=130, memory=68 * 1024 ** 3)
    assert res.contract(tle_policy='max')['wall_reruns'] == 0


def test_reward_anchors():
    kref = res.k_ref()
    assert kref == pytest.approx(2501 - 335417 / 150)
    assert res.reward('ahc024', 335417 / 150) == pytest.approx(0.5)
    assert res.reward('ahc024', 1.0) == pytest.approx(kref / (kref + 2500))  # copy of the input
    assert 0.095 < res.reward('ahc024', 1.0) < 0.097
    assert res.reward('ahc024', 1397.46) == pytest.approx(0.1936, abs=1e-4)  # the seed
    for score in (1.0, 1397.46, 2186.24, 2240.0):
        assert res.score_from_reward('ahc024', res.reward('ahc024', score)) == pytest.approx(score)
    assert res.score_from_reward('ahc024', 0.0) is None


def test_cache_keys_cover_what_changes_a_grade():
    value = res.contract()
    a = res.compile_key('int main(){}', 't1', value)
    assert a == res.compile_key('int main(){}', 't1', res.contract(slots=8))  # width does not change the binary
    assert a != res.compile_key('int main(){ }', 't1', value)
    assert a != res.compile_key('int main(){}', 't2', value)
    g = res.grade_key('s', 't', value, 'search', 'x')
    assert g != res.grade_key('s', 't', value, 'search', 'x', replica='r1')
    assert g != res.grade_key('s', 't', res.contract(tle_policy='max'), 'search', 'x')
    assert g != res.grade_key('s', 't', value, 'holdout', 'y')


# ------------------------------------------------------------------ static checks
def test_static_check():
    value = res.contract()
    ok, stats = ahc.static_check((PROMPTS / 'ahc024_seed_rowcol.cpp').read_text(), value)
    assert ok is None and not stats['numeric_literal_flag']
    assert ahc.static_check('int main(){}' + ' ' * 12001, value)[0][0] == 'source_cap'
    assert ahc.static_check('#include <thread>\nint main(){ std::thread t([]{}); t.join(); }', value)[0][0] == 'banned'
    assert ahc.static_check('int main(){ system("ls"); }', value)[0][0] == 'banned'
    assert ahc.static_check('int main(){ asm("nop"); }', value)[0][0] == 'banned'
    # Banned words inside comments and string literals are not code.
    assert ahc.static_check('// std::thread fork( system(\nint main(){ const char* s = "fork(x)"; }', value)[0] is None
    assert ahc.static_check('int main(){ auto s = R"(system("x"))"; }', value)[0] is None
    big = 'int t[] = {' + ','.join(['123456'] * 400) + '};\nint main(){}'
    assert ahc.static_check(big, value)[1]['numeric_literal_flag']


# ------------------------------------------------------------------ manifest and feedback
def test_manifest_suites_are_pinned_and_disjoint():
    m = res.manifest()['problems']['ahc024']
    suites = m['suites']
    assert {s: suites[s]['cases'] for s in res.SUITES} == dict(search=150, holdout=150, private=150)
    assert suites['search']['seeds'] == list(range(150))
    assert len({suites[s]['suite_sha256'] for s in res.SUITES}) == 3
    assert not set(suites['search']['inputs_sha256']) & set(suites['holdout']['inputs_sha256'])
    assert not set(suites['search']['inputs_sha256']) & set(suites['private']['inputs_sha256'])
    assert len(m['baseline']['cases']) == 150 and m['baseline']['mean_score'] == pytest.approx(1397.46)


def _contract(status='ok', **feedback):
    base = dict(problem='ahc024', cases=150, mean_score=1847.7, mean_k=653.3, baseline_score=1397.5,
                reference_score=2236.1, quantiles=dict(min=1203, p10=1611, p25=1752, p50=1868, p75=1962, p90=2031, max=2148),
                standing=[['rank-1', 2236.1], ['median', 1344.7]],
                runtime=dict(p50=1.8, p90=1.81, max=1.86, over_1_9=0, limit=2.0, max_wall=1.9),
                buckets=[dict(feature='ward-graph edges', bucket=b, range='1-2', cases=50, mean_score=1, mean_k=2,
                              k_vs_baseline=-0.4) for b in ('low', 'mid', 'high')],
                worst=[dict(case=i, score=1203, k=1298, edges=301, border=41, time_s=1.81) for i in range(5)],
                resources=dict(wall_s=9.6, slots=64, rounds=3, cpu_s=274, peak_mib=38, mem_limit_mib=1024, compile_s=4.1))
    base.update(feedback)
    return dict(status=status, phase='aggregate', reward=0.2885, feedback=base, error=None)


def test_render_valid_fits_and_never_shows_inputs():
    text = render_ahc(_contract())
    assert text.startswith('=== Evaluator feedback ===') and text.endswith('=== end feedback ===')
    assert '>> YOU 1848 <<' in text and 'worst 5 cases' in text and len(text) <= 1700
    # Over the cap the secondary tables go first; header, verdict and resources stay.
    short = render_ahc(_contract(), limit=900)
    assert 'worst 5 cases' not in short and 'status: ok' in short and 'resources:' in short


def test_render_failure():
    c = dict(status='verify_failed', phase='verify', reward=0.0,
             error=dict(kind='verify_failed', where='verify', excerpt='4/150 cases verify_failed; first: case #19: '
                                                                       'Squares of color 63 are not connected.'),
             feedback=dict(problem='ahc024', status='verify_failed', phase='verify', cases=150, finished=70, not_run=80,
                           counts=dict(verify_failed=4), error='x', fix_hint=ahc.FIX_HINTS['verify_failed'],
                           errors=[dict(case=19, status='verify_failed', msg='Squares of color 63 are not connected.'),
                                   dict(case=45, status='verify_failed', msg='Colors 12 and 0 must be adjacent.')],
                           valid_mean_score=1931.0, valid_cases=66, valid_runtime=dict(p50=1.8, p90=1.81)))
    text = render_ahc(c)
    assert 'status: verify_failed | reward 0' in text and '#45' in text and '80 not run' in text
    assert 'fix hint:' in text and 'not rewarded' in text


def test_prompt_template_placeholders():
    template = (PROMPTS / 'ahc024.txt').read_text()
    for key in ('{REF_PER_CASE}', '{K_REF}', '{PARENT_CODE}', '{PARENT_SCORE}', '{GRANDPARENT_SCORE}',
                '{BASELINE_SCORE}', '{TARGET_SCORE}', '{PARENT_FEEDBACK}'):
        assert key in template
    assert '12,000 characters' in template


def test_extract_code_is_answer_only_and_last_complete_block():
    from tpu.science.feedback import ahc_answer_family, ahc_extract_code
    good, other = 'int main(){return 0;}', 'int main(){return 1;}'
    reply = f'<think>try\n```cpp\n{other}\n```\n</think>\nplan\n```cpp\n{other}\n```\nfinal\n```c++\n{good}\n```\n'
    assert ahc_extract_code(reply, 'qwen') == good + '\n'
    # Code only inside the reasoning never counts; a truncated (unclosed) last block is no code.
    assert ahc_extract_code(f'<think>```cpp\n{good}\n```</think>\nno code here', 'qwen') == ''
    assert ahc_extract_code(f'```cpp\n{good}\n```', 'qwen') == ''  # no </think> boundary
    assert ahc_extract_code(f'<think>x</think>\n```cpp\n{good}\n', 'qwen') == ''
    assert ahc_extract_code(f'thought<channel|>```cpp\n{good}\n```', 'gemma') == good + '\n'
    assert ahc_extract_code(f'```cpp\n{good}\n```', 'muse') == good + '\n'
    assert ahc_extract_code(f'```cpp\n{good}\n```', 'inkling') == good + '\n'
    assert ahc_extract_code(f'```python\n{good}\n```', 'muse') == ''
    with pytest.raises(ValueError):
        ahc_extract_code('', 'llama')
    assert ahc_answer_family({}) == 'full'
    assert ahc_answer_family(dict(TTD_ANSWER_ONLY_CODE='1', TTD_ANSWER_MODEL_FAMILY='gemma')) == 'gemma'


def test_training_env_step_grades_the_answer_only_cpp(monkeypatch):
    """AHCTrainingEnv.step: C++ from after the last boundary is graded; reasoning-only code is graded as ''."""
    pytest.importorskip('tinker')
    pytest.importorskip('ttt_discover')
    import asyncio
    from types import SimpleNamespace
    from tpu.science import training_env
    from ttt_discover import State
    from ttt_discover.tinker_utils.dataset_builder import VerifyResult
    monkeypatch.setenv('TTD_ANSWER_ONLY_CODE', '1')
    monkeypatch.setenv('TTD_ANSWER_MODEL_FAMILY', 'qwen')
    graded, updates, failed = [], [], []

    async def check_answer(code, step):
        graded.append(code)
        ok = bool(code)
        return VerifyResult(reward=0.3 if ok else 0.0, msg='m', correctness=float(ok), raw_score=0.3 if ok else 0.0,
                            result_construction=None, stdout='', metrics={})

    env = training_env.AHCTrainingEnv.__new__(training_env.AHCTrainingEnv)
    env.renderer = SimpleNamespace(parse_response=lambda action: (dict(role='assistant', content=action), True),
                                   get_stop_sequences=lambda: [])
    env.check_answer, env.get_question = check_answer, lambda: 'q'
    env._build_metrics = lambda outs, fmt, message, code: dict(format=fmt)
    env._create_next_state = lambda step, code, outs: State(timestep=step, construction=None, code=code, value=outs.reward)
    env.sampler = SimpleNamespace(update_states=lambda new, parents, save: updates.append(new[0].code),
                                  record_failed_rollout=lambda parent: failed.append(parent))
    env.initial_state, env.config = 'parent', SimpleNamespace(member_tag=None)
    good = 'int main(){return 0;}'
    result = asyncio.run(env.step(f'<think>```cpp\nint x;\n```</think>\n```cpp\n{good}\n```', 0))
    assert graded[-1] == updates[-1] == good + '\n' and result.reward == 0.3 and result.metrics['format']
    result = asyncio.run(env.step(f'<think>```cpp\n{good}\n```\n', 1))  # thinking never closed
    assert graded[-1] == '' and result.reward == 0.0 and failed == ['parent'] and not result.metrics['format']


def test_probe_grader_reads_every_row_schema():
    """ops/probe_grade_ahc: content field, family and no-code reasons per probe row schema."""
    from tpu.science.ops import probe_grade_ahc as probe
    good = 'int main(){return 0;}'
    qwen = dict(model='qwen', parsed_content=f'r</think>\n```cpp\n{good}\n```', completion_text='raw', finish_reason='stop')
    muse = dict(model='muse', model_id='meta-models/Muse-Glimmer-30B', parsed_content=None, completion_text=f'```cpp\n{good}\n```')
    ink = dict(model='thinkingmachines/Inkling-2-Mini:peft:65536:free', thinking_text=f'```cpp\n{good}\n```',
               answer_text='no code', finish_reason='length')
    assert [probe.family_of(r) for r in (qwen, muse, ink)] == ['qwen', 'muse', 'inkling']
    assert probe.label_of(ink) == 'Inkling-2-Mini' and probe.truncated(ink) and not probe.truncated(qwen)
    assert probe.extraction(probe.content_of(qwen, 'qwen')[0], 'qwen') == (good + '\n', None)
    assert probe.extraction(probe.content_of(muse, 'muse')[0], 'muse') == ('', 'parse_error')
    assert probe.extraction(probe.content_of(ink, 'inkling')[0], 'inkling') == ('', 'no_cpp_block')
    assert probe.extraction('r</think>\n```cpp\nint main(', 'qwen') == ('', 'unclosed_block')
    assert probe.extraction('```cpp\nx\n```', 'gemma') == ('', 'no_answer_boundary')
    with pytest.raises(ValueError):  # Muse's raw decode holds its reasoning: never extract from it
        probe.content_of(dict(model='muse', completion_text='x'), 'muse')
    assert probe.judge_class(dict(status='invalid_output', error_kind='source_cap')) == 'CAP'
    assert probe.judge_class(dict(status='verify_failed')) == 'WA'


def test_smt_hosts_grade_one_case_per_physical_core(monkeypatch, tmp_path):
    """SMT hosts (v5p Xeon 8481C and v6e EPYC 9B14 both have siblings) are graded, never refused: a direct run uses
    only whole cores inside the box (one thread each, sibling idle), a pool-admitted run treats each CPU as a core
    whose sibling the pool holds idle. Stops right after the core split (no toolchain here)."""
    monkeypatch.setattr(ahc, 'physical_cores', lambda cpus: [(c, {c, c + 100}) for c in cpus if c + 100 in cpus])
    monkeypatch.setattr(ahc, '_siblings', lambda c: {c % 100, c % 100 + 100})
    seen = {}

    class Stop(Exception):
        pass

    def stop(cpus):
        seen.setdefault('coordinator', set(cpus))
        raise Stop()
    monkeypatch.setattr(ahc.os, 'sched_setaffinity', lambda pid, cpus: stop(cpus))
    timing = dict(cpu_class='epyc-9b14', cpu_model='AMD EPYC 9B14', time_ratio=1.0)
    with pytest.raises(Stop):   # direct: cpus 0-2 + siblings 100-102 = three whole cores
        ahc.evaluate(COPY_SOURCE, toolchain=tmp_path, work=tmp_path / 'w', value=res.contract(slots=2),
                     cpus=[0, 1, 2, 100, 101, 102], timing=timing)
    assert seen.pop('coordinator') == {0, 100}
    with pytest.raises(Stop):   # pool-admitted: one thread per core
        ahc.evaluate(COPY_SOURCE, toolchain=tmp_path, work=tmp_path / 'w2', value=res.contract(slots=2),
                     cpus=[5, 6, 7], physical=True, timing=timing)
    assert seen.pop('coordinator') == {5}


COPY_SOURCE = (PROMPTS / 'ahc024_seed_copy.cpp').read_text()


# ------------------------------------------------------------------ sandbox (pinned toolchain)
@pytest.fixture(scope='module')
def built(tmp_path_factory):
    if not TOOLCHAIN:
        pytest.skip('no toolchain')
    root = tmp_path_factory.mktemp('ahc')
    value = res.contract(slots=2)
    cases, _ = ahc.suite('ahc024', 'search', TOOLCHAIN)

    def build(source, name):
        binary, _, hit = ahc.compile_source(source, toolchain=TOOLCHAIN, work=root / f'build-{name}',
                                            cache=root / 'cache', value=value, cpus=set(cpus()[:1]))
        return binary, hit

    def run(source, name, n=2, policy='cpu'):
        v = res.contract(slots=2, tle_policy=policy)
        binary, _ = build(source, name)
        rows, not_run, events = ahc.run_cases(binary, cases[:n], tester=Path(TOOLCHAIN) / 'problems/ahc024/tester',
                                              launcher=Path(TOOLCHAIN) / 'bin/ahc_run', slots=cpus()[1:3], value=v,
                                              work=root / f'run-{name}-{policy}', stop_on_failure=False)
        return rows, events

    return dict(build=build, run=run, root=root)


COPY = (PROMPTS / 'ahc024_seed_copy.cpp').read_text()
READ = 'int n,m,c[50][50];\nvoid rd(){std::cin>>n>>m;for(auto&r:c)for(int&x:r)std::cin>>x;}\n'
PRINT = 'void pr(){for(auto&r:c){for(int j=0;j<50;j++)std::cout<<r[j]<<" \\n"[j==49];}}\n'


def prog(body):
    return '#include <bits/stdc++.h>\n' + READ + PRINT + 'int main(){rd();' + body + '}\n'


@needs_toolchain
def test_full_grade_of_copy_program(tmp_path):
    result = ahc.evaluate(COPY, toolchain=TOOLCHAIN, work=tmp_path / 'w', value=res.contract(slots=len(cpus()) - 1),
                          cpus=cpus(), physical=True)
    c = result['metrics']['contract']
    assert c['status'] == 'ok' and c['score'] == 1.0 and result['correctness'] == 1
    assert result['reward'] == result['raw_score'] == pytest.approx(res.reward('ahc024', 1.0))
    assert len(c['log_only']['cases']) == 150 and c['versions']['contract'] == res.VERSION
    assert all(r['rss_mib'] < 64 for r in c['log_only']['cases'])
    assert json.dumps(c)  # serializable


@needs_toolchain
def test_compile_error_and_cache(built, tmp_path):
    with pytest.raises(ahc.CandidateFailure) as err:
        built['build']('int main(){ undefined_name(); }', 'bad')
    assert err.value.status == 'compile_error' and 'undefined_name' in err.value.message and '/work/' not in err.value.message
    _, hit1 = built['build'](COPY, 'copy1')
    _, hit2 = built['build'](COPY, 'copy2')
    assert (hit1, hit2) == (False, True)


@needs_toolchain
def test_wrong_answers(built):
    rows, _ = built['run'](prog('for(auto&r:c)for(int&x:r)x=0;pr();'), 'zeros')
    assert {r['status'] for r in rows} == {'verify_failed'} and 'must be adjacent' in rows[0]['msg']
    rows, _ = built['run'](prog('for(int i=0;i<49;i++){for(int j=0;j<50;j++)std::cout<<c[i][j]<<" ";std::cout<<"\\n";}'), 'short')
    assert {r['status'] for r in rows} == {'invalid_output'}
    rows, _ = built['run'](prog('pr();for(auto&r:c)for(int&x:r)x=0;pr();'), 'lastcounts')  # the last map counts
    assert {r['status'] for r in rows} == {'verify_failed'}


@needs_toolchain
def test_runtime_error_and_memory(built):
    rows, _ = built['run'](prog('volatile int* p=nullptr; *p=1; pr();'), 'segv')
    assert {r['status'] for r in rows} == {'runtime_error'} and 'SIGSEGV' in rows[0]['msg']
    rows, _ = built['run'](prog('std::vector<char> v(1400u<<20,1); for(size_t i=0;i<v.size();i+=4096) v[i]=2; '
                                'pr(); std::cerr<<(int)v[12345];'), 'mem')
    assert {r['status'] for r in rows} == {'resource_exceeded'}


@needs_toolchain
def test_time_limits(built):
    busy = 'auto t=std::chrono::steady_clock::now(); volatile long x=0; while(std::chrono::steady_clock::now()-t<std::chrono::milliseconds(2300)) x++; pr();'
    rows, _ = built['run'](prog(busy), 'busy', n=1)
    assert rows[0]['status'] == 'timeout' and rows[0]['cpu_s'] > 2.0
    # Sleeping past the limit costs no CPU: rerun once on another core, then kept (CPU-time rule).
    sleep = 'std::this_thread::sleep_for(std::chrono::milliseconds(2300)); pr();'
    rows, events = built['run'](prog(sleep), 'sleep', n=1)
    assert rows[0]['status'] == 'ok' and rows[0]['reruns'] == 1 and events['wall_overruns'] == 2
    assert rows[0].get('wall_overrun_accepted')
    # ALE-Bench's rule counts max(wall, CPU): the same program is a TLE there.
    rows, _ = built['run'](prog(sleep), 'sleep', n=1, policy='max')
    assert rows[0]['status'] == 'timeout'
    # A program still running at the hard wall kill, twice, is a TLE under either rule.
    rows, _ = built['run'](prog('std::this_thread::sleep_for(std::chrono::seconds(5)); pr();'), 'hang', n=1)
    assert rows[0]['status'] == 'timeout' and 'killed' in rows[0]['msg']


@needs_toolchain
def test_seed_reproduces_pinned_scores(tmp_path):
    seed = res.reference_program()
    result = ahc.evaluate(seed, toolchain=TOOLCHAIN, work=tmp_path / 'w', value=res.contract(slots=len(cpus()) - 1),
                          cpus=cpus(), physical=True)
    assert res.check_reference(result)


# ------------------------------------------------------------------ farm registration
def test_grading_service_validates_ahc_requests():
    from types import SimpleNamespace
    from tpu.swarm.ray_train.grading_service import GradingService
    service = GradingService.__new__(GradingService)  # validation only: no event loop, no Ray
    service.families = {'ahc': dict(slots_per_host=2, cpus=33, memory_gib=36)}
    service.settings = SimpleNamespace(stdout_limit_bytes=16384)
    body = lambda **spec: dict(request_id='0' * 32, task='ahc', spec=dict(dict(source='int main(){}',
                                                                               resource_contract=res.contract()), **spec))
    assert service.validate(body())['suite'] == 'search'
    assert service.validate(body(suite='holdout', finalist=True))['suite'] == 'holdout'
    for bad in (dict(resource_contract=res.contract(slots=8)), dict(suite='private'), dict(replica='a b'),
                dict(resource_contract=dict(res.contract(), time_limit_s=9.0))):
        with pytest.raises(ValueError):
            service.validate(body(**bad))


def test_config_ahc_family_defaults():
    from tpu.swarm.ray_train.config import Config, Grading, GRADING_FAMILIES
    assert 'ahc' in GRADING_FAMILIES
    config = Config(run_id='t', accelerator='tpu-v6e-8', hosts=1, bucket='gs://b', base_bundle='x',
                    base_bundle_sha256='0' * 64, grading=Grading(families={'ahc': {}}),
                    client_env={'TTD_ENV': 'science_ahc'})
    # Campaign width 32 (registry SCIENCE_AHC_SLOTS): 33 physical cores, 36 GiB, one box per host.
    assert config.grading_families['ahc'] == dict(slots_per_host=1, cpus=33, memory_gib=36, memory_max_gib=36)
    assert config.science_task == 'ahc' and config.grading_science_task == 'ahc'
    assert res.contract()['program_cpus'] == 33 and res.contract()['program_memory_gib'] == 36


def test_overlay_ships_the_ahc_files_only_to_ahc_profiles():
    from tpu.swarm.ray_train.config import Config, Grading
    from tpu.swarm.ray_train.overlay import AHC_FILES, manifest
    root = Path(__file__).resolve().parents[3]
    common = dict(run_id='t', accelerator='tpu-v6e-8', hosts=1, bucket='gs://b', base_bundle='x', base_bundle_sha256='0' * 64)
    ahc_run = Config(**common, grading=Grading(families={'ahc': {}}), client_env={'TTD_ENV': 'science_ahc'})
    assert AHC_FILES <= set(manifest(root, ahc_run))
    routing = Config(**common, client_env={'TTD_ENV': 'science_routing'})
    assert not AHC_FILES & set(manifest(root, routing))


def test_overlay_install_accepts_the_ahc_manifest(tmp_path):
    """The 005d67ba h00 canary died at host.source_ready: install() had no allowed set with AHC_FILES."""
    import shutil
    from tpu.swarm.ray_train.config import Config, Grading
    from tpu.swarm.ray_train.overlay import install, manifest
    root = Path(__file__).resolve().parents[3]
    common = dict(run_id='t', accelerator='tpu-v6e-8', hosts=1, bucket='gs://b', base_bundle='x', base_bundle_sha256='0' * 64)
    for i, config in enumerate((Config(**common, grading=Grading(families={'ahc': {}}), client_env={'TTD_ENV': 'science_ahc'}),
                                Config(**common, client_env={'TTD_ENV': 'science_routing'}))):
        records = manifest(root, config)
        src = tmp_path / f'src{i}'
        for name in records:
            (src / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / name, src / name)
        (src / 'manifest.json').write_text(json.dumps(records))
        install(src, tmp_path / f'dst{i}')
