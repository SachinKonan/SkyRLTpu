"""Science rewards in the unchanged native Discover training loop."""
import asyncio
import hashlib
import os
from pathlib import Path
import threading

import ray
from ttt_discover import Environment, State
from ttt_discover.environments.base_reward_evaluator import BaseRewardEvaluator
from ttt_discover.tinker_utils.dataset_builder import VerifyResult


class ScienceInfrastructureError(RuntimeError):
    abort_training_step = True


class ScienceCandidateDropped(RuntimeError):
    """Grading infrastructure failed past its retry cap: drop this candidate from the step, never score it 0."""
    abort_training_step = False
    drop_candidate = True


_init_lock = threading.Lock()


def connect():
    with _init_lock:
        if not ray.is_initialized():
            ray.init(address=os.environ['RAY_ADDRESS'], namespace=os.environ['RAY_NAMESPACE'])


def placement_group_name(run_id):
    return 'science-placement-' + run_id


def placement_accelerator():
    accelerator = os.environ['SCIENCE_ACCELERATOR']
    if accelerator not in ('tpu-v4-64', 'tpu-v6e-32'):
        raise ValueError('unsupported science placement accelerator')
    return accelerator


def task_prompt(task, *, include_starter=True, environment=None):
    environment = os.environ if environment is None else environment
    name = 'prompts/rendered/routing.txt' if task == 'routing' else 'prompts/placement-jax-v6e.txt'
    cpu = task == 'placement' and environment.get('SCIENCE_PLACEMENT_BACKEND', 'tpu') == 'cpu'
    if cpu:
        version = environment.get('SCIENCE_PLACEMENT_PROMPT', 'ibm17-v2')
        if version not in ('ibm17-v2', 'ibm17-v3'):
            raise ValueError('SCIENCE_PLACEMENT_PROMPT must be ibm17-v2 or ibm17-v3')
        # v3 drops v2's repeated reward, feedback-field, thread/memory and time-budget sentences.
        name = (f'prompts/placement-fast-proxy-cpu-{version}.txt'
                if environment.get('SCIENCE_PLACEMENT_HELPER', 'none') == 'fast_proxy_v1'
                else 'prompts/placement-jax-cpu.txt')
    prompt = (Path(__file__).parent / name).read_text()
    if task == 'placement':
        from .challenge_contract import SUITE, suite_cases, suite_name
        # The full-17 text is unchanged byte for byte; a search suite (ibm8-proxy-v1) names its own cases and count.
        active, CASES = suite_name(environment), suite_cases(environment)
        count = len(CASES)
        if active != SUITE and circuit_v2(environment):
            raise ValueError('TTD_CIRCUIT_PROMPT=v2 quotes the 17-case record; it has no value for a search suite')
        prompt = prompt.replace('Trusted CPU grading has a separate 90-second cap; a case has a 300-second total cap.',
            'Trusted grading has a separate 180-second cap; each case has a 390-second worker envelope.')
        prompt = prompt.replace('The four-case suite has a 1,200-second execution cap, excluding queue wait.',
            f'All {count} cases are required; queue waiting does not consume the candidate time budget.')
        if active != SUITE:
            prompt = prompt.replace('All 17 cases are required.', f'All {count} cases are required.')
            prompt = prompt.replace('Across ALL 17 IBM benchmarks (ibm01-ibm04 and ibm06-ibm18),',
                                    f'Across ALL {count} IBM benchmarks ({", ".join(CASES)}),')
        if cpu and environment.get('SCIENCE_PLACEMENT_CPUS_PER_CASE', '4') == '1':
            # One-CPU grading (user 2026-11-21): say so; the thread caps in placement_task follow the contract.
            for old, new in (('with 4 logical CPU cores', 'with 1 logical CPU core'),
                             ('pools are capped at four threads;', 'pools are capped at one thread;'),
                             ('the same enforced four-core CPU allocation', 'the same enforced one-core CPU allocation'),
                             ('pools are capped at four threads, within the same\nfour-core allocation',
                              'pools are capped at one thread, within the same\none-core allocation')):
                prompt = prompt.replace(old, new)
        prompt = (f'Benchmark scope: {active}. Every submission is evaluated on ALL {count} IBM cases: '
                  + ', '.join(CASES) + '. The scientific objective is their equally weighted '
                  'arithmetic mean proxy cost, lower is better. No subset or baseline normalization. '
                  'Every case must be legal with zero hard-macro overlaps. Any invalid or missing '
                  'case gives reward zero; otherwise reward = max(1e-6, 1/(1+mean_proxy_cost)).\n\n'
                  + (f'Current record: mean proxy cost {CIRCUIT_RECORD}. Our goal is to find a placement program '
                     f'that beats it: mean proxy cost < {CIRCUIT_RECORD}.\n\n' if circuit_v2(environment) else '')) + prompt
    if cpu and environment.get('SCIENCE_PLACEMENT_RUNTIME') == 'cpu300-4g-v1':
        # The prompt keeps the original 4-GiB wording; the grader's real per-case limit
        # (SCIENCE_PLACEMENT_MEMORY_GIB) may be lower and does not change the prompt.
        prompt=prompt.replace('8 GiB', '4 GiB')
        import re
        prompt=re.sub(r'Each case has a hard 180-second candidate deadline.*?Return before it expires\.',
            'Each case supplies 300 seconds of search time to place(). Return your best legal positions '
            'before this budget expires. The external candidate cap is 310 seconds, including startup and output.',
            prompt,flags=re.S)
        prompt=prompt.replace('390-second', '510-second')
    if task == 'placement' and not cpu:
        accelerator = environment['SCIENCE_ACCELERATOR']
        if accelerator not in ('tpu-v4-64', 'tpu-v6e-32'):
            raise ValueError('unsupported science placement accelerator')
        if accelerator == 'tpu-v4-64':
            prompt = prompt.replace('TPU v6e chip', 'TPU v4 chip')
    if not include_starter:
        marker = ('Valid initial policy block:' if task == 'routing' else
                  'Starting implementation (replace with your improved algorithm):')
        instructions, separator, _ = prompt.partition(marker)
        if not separator:
            raise ValueError(f'{task} prompt is missing its starter boundary')
        prompt = instructions.rstrip()
    if cpu and environment.get('SCIENCE_PLACEMENT_STARTS') == 'abuplace-xplace-three-starts-v1':
        prompt += ('\n\nAdditional starting layouts: problem["starting_layouts"] has shape [3,M,2], '
            'in the order problem["starting_names"]: off, rudy, rudy_hv. These are AbuPlace\'s '
            'three Xplace global-placement configurations, independently legalized and verified. '
            'They do not include AbuPlace\'s later refinement pipeline. '
            'problem["starting_scores"] has shape [3,4], with columns named by '
            'problem["starting_score_columns"]: proxy_cost, wirelength_cost, density_cost, congestion_cost. '
            'All starts use the same circuit and object ordering. initial_positions remains the '
            'original verified legal fallback. You may choose, copy, or refine any start. '
            'Do not assume the lowest initial cost has the best potential after optimization. '
            'Consider brief exploration of several starts, then allocate the remaining time to '
            'promising layouts. Preserve your best legal result across all attempts. '
            'Perturbations, swaps and coarse-to-fine moves may escape local minima; check legality '
            'and evaluate their actual benefit. Averaging layouts does not preserve legality. '
            'There is ONE shared 300-second search budget per case across all starts, not 300 '
            'seconds per start. Precomputation is excluded; evaluator construction and search '
            'consume your budget. Return only the single best legal layout you found.\n')
    if task == 'routing':
        from .routing_resources import selected, per_case, GEMINI_TARGETS
        resources = selected(environment.get('SCIENCE_ROUTING_EVALUATOR'))
        if resources:
            old_resources = ('Resources: four CPU cores, 8 GiB RAM, 1800 seconds total: up to 900 seconds for changed-policy compilation and routing all cases with 20 layout/20 routing trials, then up to 900 seconds for independent verification. No accelerator. Installed dependencies are prewarmed outside timing.')
            if old_resources not in prompt:
                raise ValueError('routing prompt resource description changed; review parallel contract')
            seconds = resources['candidate_seconds']
            if per_case(resources):
                # parallel-v3: every case is its own grading request (compile, route, verify) at 4x4 trials.
                prompt = prompt.replace(old_resources,
                    'Resources: each of the 72 cases is graded on its own with 1 vCPU and 4 GiB RAM '
                    '(2 GiB for the router process). '
                    f'Each case has its own {seconds:,}-second deadline, which includes workspace preparation, '
                    'compilation, routing and independent verification, excluding queue wait. Each case uses '
                    '4 layout variants and 4 routing trials. No accelerator. Fixed dependencies are prewarmed.')
                budget = f'Every case must route and verify within its own {seconds:,}-second budget '
            else:
                prompt = prompt.replace(old_resources,
                    'Resources: four concurrent case workers, each with 2 vCPU and 4 GiB RAM; '
                    'a 10-vCPU/20-GiB program allocation includes compilation and coordinator overhead. '
                    'One shared 1,900-second deadline includes workspace preparation, compilation, '
                    'all routing and independent verification, excluding queue wait. Each case uses '
                    '20 layout variants and 20 routing trials. No accelerator. Fixed dependencies are prewarmed.')
                budget = f'Every case must route and verify within one shared {seconds:,}-second budget '
            prompt = (f'Produce one general policy evaluated on 72 cases, 24 each for Q20, Willow and Heron. '
                f'Each case uses the minimum added SWAPs among successful routing attempts. '
                f'Aim to beat the published SimpleTES Gemini topology totals: Q20 {GEMINI_TARGETS["q20"]:,}; '
                f'Willow {GEMINI_TARGETS["willow"]:,}; Heron {GEMINI_TARGETS["heron_fez"]:,}. '
                f'These are published references, not local Gemini reruns. Lower is better. Seek improvements '
                f'on all three; use circuit structure and graph properties without hardcoding identities. '
                + budget +
                f'including preparation and compilation, or the entire candidate receives zero reward. '
                f'The scalar reward remains the SABRE-normalized weighted aggregate. '
                f'gemini_target_swaps is the published topology total; gap_to_gemini = swaps minus target. '
                f'Negative means better; zero means tied. These targets are guidance, not a new reward.\n\n') + prompt
        prompt = ('Grader feedback includes a compact per-case SWAP table with columns named '
                  'in case_columns, plus per-topology totals. baseline_swaps is the fixed SABRE '
                  'reference; delta_swaps = candidate minus baseline, so negative is better. '
                  'Case IDs identify diagnostics only; do not hardcode cases. The single aggregate '
                  'reward remains the optimization objective. Failed execution may stop before '
                  'case counts are available; use the reported error in that situation.\n\n') + prompt
        from .routing_suite import validate_suite
        if validate_suite(environment.get('SCIENCE_ROUTING_SUITE', 'full')) == 'q20':
            prompt = ('Benchmark scope: Q20 ONLY, the 24 pinned circuits on the Q20 coupling graph. '
                      'Only their total added SWAPs S determines reward: max(1e-6,22714/(22714+S)). '
                      'Lower SWAPs and higher reward are better. All 24 cases must pass. '
                      'Willow and Heron are not evaluated in this experiment.\n\n') + prompt
    if environment.get('SCIENCE_PROMPT_STYLE', 'legacy') == 'standard':
        prompt = PERSONA[task] + '\n\n' + prompt
    return prompt


# SCIENCE_PROMPT_STYLE=standard: the Erdős/AC1 (TTT-Discover) prompt structure for the science tasks:
# a persona line first, the parent framed as "the last code we ran", and the same closing nudge.
PERSONA = {
    'placement': 'You are an expert in VLSI physical design, macro placement, and numerical optimization.',
    'routing': 'You are an expert in quantum compilation, qubit routing, and graph algorithms.',
}
OPTIMIZING = {
    'placement': 'You are iteratively optimizing the mean proxy cost (lower is better).',
    'routing': 'You are iteratively optimizing the SWAP-reduction score (higher is better).',
}
NUDGE = ('Reason about how you could further improve this program.\n'
         'Ideally, try to do something different than the above algorithm. Could be using different algorithmic '
         'ideas, adjusting your heuristics, adjusting / sweeping your hyperparemeters, etc. \n'
         'Unless you make a meaningful improvement, you will not be rewarded.')


# TTD_CIRCUIT_PROMPT=v2 (scaffold experiment, as TTD_ERDOS_PROMPT=v2): the task text states the best mean proxy
# cost we have reached as the record and goal, and our arm's parent block adds its current value, the target and
# the gap to 7 decimals. v1 (default) keeps the RQ4 prompt.
CIRCUIT_RECORD = 0.9100326


def circuit_v2(environment=None):
    return (os.environ if environment is None else environment).get('TTD_CIRCUIT_PROMPT', 'v1') == 'v2'


def candidate_prompt(task, code='', feedback='', *, repair=False, value=None):
    if task == 'ahc':
        from types import SimpleNamespace
        from .feedback import ahc_prompt, ahc_seed
        if not code:
            code, value, feedback = ahc_seed(os.environ.get('SCIENCE_AHC_SEED', 'rowcol'))
            return ahc_prompt(SimpleNamespace(code=code, value=value, parent_values=[], observation=feedback))
        return ahc_prompt(SimpleNamespace(code=code, value=None, parent_values=[], observation=feedback), repair=repair)
    from .feedback import feedback_limit
    prompt = task_prompt(task, include_starter=not bool(code))
    if code:
        instruction = ('Repair this invalid program using the grading error. First make it valid; '
                       'return a complete replacement program.' if repair else 'Improve this candidate.')
        if os.environ.get('SCIENCE_FEEDBACK_FORMAT', 'json') == 'csv':
            from .feedback import compact
            feedback = compact(task, feedback)
        if os.environ.get('SCIENCE_PROMPT_STYLE', 'legacy') == 'standard' and not repair:
            gap = ''
            if task == 'placement' and circuit_v2() and value:
                current = 1 / value - 1           # reward = 1 / (1 + mean proxy cost)
                gap = (f'Current mean proxy cost: {current:.7f}. Target: {CIRCUIT_RECORD}. '
                       f'Current gap: {current - CIRCUIT_RECORD:.7f}.\n')
            prompt += ('\n' + OPTIMIZING[task] + '\nHere is the last code we ran:\n```python\n' + code + '\n```\n'
                       + gap + 'Grader feedback:\n' + feedback[-feedback_limit(task):] + '\n\n' + NUDGE + '\n')
        else:
            prompt += ('\nPrevious candidate:\n```python\n' + code + '\n```\n'
                       + 'Grader feedback:\n' + feedback[-feedback_limit(task):] + '\n' + instruction + '\n')
    return prompt


def transport_requests(task, source, timeout):
    """One GradingRequest per Ray task ``evaluate`` would create directly."""
    from .grading_transport import GradingRequest
    requests = []
    if task == 'routing':
        from .routing_resources import selected, per_case
        resources = selected(os.environ.get('SCIENCE_ROUTING_EVALUATOR'))
        spec = dict(source=source, routing_suite=os.environ.get('SCIENCE_ROUTING_SUITE', 'full'),
                    resource_contract=resources, slots_per_host=int(os.environ.get('SCIENCE_ROUTING_SLOTS_PER_HOST', '2')))
        admission = int(timeout - resources['outer_seconds'] - 30 if resources else timeout)
        if per_case(resources):
            # parallel-v3: one request per suite case, in manifest order (routing_parallel.aggregate_cases).
            from .routing_suite import manifest
            for case in manifest()['cases']:
                requests.append(GradingRequest(task='routing', spec=dict(spec, case=case['id']),
                                               admission_timeout_s=admission, time_cap_s=resources['outer_seconds']))
        else:
            requests.append(GradingRequest(task='routing', spec=spec, admission_timeout_s=admission))
    elif task == 'placement':
        from .challenge_contract import suite_cases
        from .placement_resources import contract
        CASES = suite_cases()   # the run's active suite (SCIENCE_PLACEMENT_SUITE)
        slots = int(os.environ.get('SCIENCE_PLACEMENT_SLOTS_PER_HOST', '16'))
        resources = (contract(int(os.environ.get('SCIENCE_PLACEMENT_SLOTS_PER_HOST', '32')),
                              cpus=int(os.environ.get('SCIENCE_PLACEMENT_CPUS_PER_CASE', '4')),
                              memory_gib=int(os.environ.get('SCIENCE_PLACEMENT_MEMORY_GIB', '4')))
                     if os.environ.get('SCIENCE_PLACEMENT_RUNTIME') == 'cpu300-4g-v1' else None)
        for case in CASES:
            requests.append(GradingRequest(task='placement', spec=dict(
                source=source, case=case, resource_contract=resources, slots_per_host=slots,
                helper=os.environ.get('SCIENCE_PLACEMENT_HELPER', 'none')), admission_timeout_s=int(timeout)))
    elif task == 'ahc':
        resources = ahc_contract_from_env()
        requests.append(GradingRequest(task='ahc', spec=dict(source=source, resource_contract=resources,
                                                             suite='search', replica=None),
                                       admission_timeout_s=int(timeout - resources['outer_seconds'] - 30)))
    else:
        raise ValueError('unsupported science task')
    if os.environ.get('SKYRL_GRADING_JOURNAL'):
        # Stable ids, so a restarted client finds its in-flight and finished grades in the journal.
        from .grading_transport import stable_request_id
        digest = hashlib.sha256(source.encode()).hexdigest()
        if task == 'ahc':
            # The id is the grade's cache key: a new contract, toolchain or suite never reuses an old grade.
            import json
            digest = hashlib.sha256(json.dumps(requests[0].spec['resource_contract'], sort_keys=True).encode()
                                    + b'\0' + source.encode()).hexdigest()
        for request in requests:
            request.request_id = stable_request_id(os.environ.get('SKYRL_RUN_ID', ''), request.task,
                                                   request.spec.get('case', ''), digest)
    return requests


async def evaluate_via_transport(task, source, timeout):
    """Grade through the local+farm transport; same result and error contract."""
    from .grading_transport import GradingTransport
    transport = GradingTransport.instance()
    requests = transport_requests(task, source, timeout)
    futures = [transport.submit(request) for request in requests]
    try:
        results = await asyncio.wait_for(asyncio.gather(*(asyncio.wrap_future(f) for f in futures)), timeout=timeout)
        if 'case' not in requests[0].spec:
            result = results[0]
        else:
            if task == 'routing':
                from .routing_parallel import aggregate_cases as aggregate
            else:
                from .challenge_contract import aggregate
            result = aggregate(results)
            # Where the cases were graded, as scalars so they reach the trajectory row's metrics.
            for key in ('grading_cpu_model', 'grading_host_class', 'grading_farm', 'grading_pool'):
                seen = sorted({str((r.get('metrics') or {}).get(key)) for r in results
                               if (r.get('metrics') or {}).get(key) is not None})
                if seen:
                    result['metrics'][key] = ';'.join(seen)
        if result['reward'] != result['raw_score']:
            raise ValueError('science state ranking must match reward direction')
        return result
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        if getattr(exc, 'drop_candidate', False):
            raise ScienceCandidateDropped(f'{task} grading dropped after its infrastructure retries: {exc}') from exc
        raise ScienceInfrastructureError(f'{task} transport grading failed: {type(exc).__name__}: {exc}') from exc
    finally:
        for future in futures:
            future.cancel()


async def evaluate(task, source, timeout):
    if os.environ.get('SKYRL_GRADING_URL') and (task in ('routing', 'ahc') or (
            task == 'placement' and os.environ.get('SCIENCE_PLACEMENT_BACKEND', 'tpu') == 'cpu')):
        return await evaluate_via_transport(task, source, timeout)
    connect()
    root = os.environ['SCIENCE_WORKER_ROOT']
    refs = []
    try:
        if task == 'routing':
            from .ray_cpu import grade
            from .routing_resources import selected, per_case
            resources = selected(os.environ.get('SCIENCE_ROUTING_EVALUATOR'))
            if per_case(resources):
                raise ValueError('parallel-v3 routing grades only through the grading transport')
            options = dict(scheduling_strategy='SPREAD')
            if resources: options.update(num_cpus=resources['program_cpus'], memory=resources['program_memory_gib']*1024**3)
            refs.append(grade.options(**options).remote(
                'routing', source, root, admission_timeout_s=(timeout-resources['outer_seconds']-30 if resources else timeout),
                slots_per_host=int(os.environ.get('SCIENCE_ROUTING_SLOTS_PER_HOST', '2')),
                routing_suite=os.environ.get('SCIENCE_ROUTING_SUITE','full'),
                **({'resource_contract':resources} if resources else {})))
        elif task == 'ahc':
            from .ahc_ray import grade_ahc
            from .ahc_resources import ray_options
            resources = ahc_contract_from_env()
            refs.append(grade_ahc.options(scheduling_strategy='SPREAD', **ray_options(resources)).remote(
                source, root, resource_contract=resources, suite='search',
                admission_timeout_s=int(timeout - resources['outer_seconds'] - 30)))
        elif task == 'placement' and os.environ.get('SCIENCE_PLACEMENT_BACKEND', 'tpu') == 'cpu':
            from .placement_ray import grade_cpu_case
            from .challenge_contract import suite_cases
            from .placement_resources import contract
            CASES = suite_cases()   # the run's active suite (SCIENCE_PLACEMENT_SUITE)
            resources = contract(int(os.environ.get('SCIENCE_PLACEMENT_SLOTS_PER_HOST', '32')), cpus=int(os.environ.get('SCIENCE_PLACEMENT_CPUS_PER_CASE', '4')), memory_gib=int(os.environ.get('SCIENCE_PLACEMENT_MEMORY_GIB', '4'))) if os.environ.get('SCIENCE_PLACEMENT_RUNTIME') == 'cpu300-4g-v1' else None
            for case in CASES:
                refs.append(grade_cpu_case.options(scheduling_strategy='SPREAD', **(dict(num_cpus=resources['cpus'], memory=resources['memory_gib']*1024**3) if resources else {})).remote(
                    source, case, root, admission_timeout_s=timeout,
                    slots_per_host=int(os.environ.get('SCIENCE_PLACEMENT_SLOTS_PER_HOST', '16')),
                    helper=os.environ.get('SCIENCE_PLACEMENT_HELPER', 'none'),
                    **(dict(resource_contract=resources) if resources else {})))
        elif task == 'placement':
            from ray.util.placement_group import get_placement_group
            from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy
            from .placement_ray import grade_case
            from .placement_task import CASES
            group = get_placement_group(placement_group_name(os.environ['RAY_NAMESPACE']))
            for case in CASES:
                refs.append(grade_case.options(scheduling_strategy=PlacementGroupSchedulingStrategy(
                    placement_group=group, placement_group_bundle_index=-1,
                    placement_group_capture_child_tasks=False)).remote(
                        source, case, root, accelerator=placement_accelerator()))
        else:
            raise ValueError('unsupported science task')
        results = await asyncio.wait_for(asyncio.gather(
            *(asyncio.wrap_future(ref.future()) for ref in refs)), timeout=timeout)
        if task in ('routing', 'ahc'):
            result = results[0]
        else:
            from .challenge_contract import aggregate
            result = aggregate(results)
        if result['reward'] != result['raw_score']:
            raise ValueError('science state ranking must match reward direction')
        return result
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        raise ScienceInfrastructureError(f'{task} Ray grading failed: {type(exc).__name__}: {exc}') from exc
    finally:
        for ref in refs:
            ray.cancel(ref, force=True)


class ScienceTrainingReward(BaseRewardEvaluator):
    def __init__(self, problem_type, log_dir, eval_timeout, num_cpus_per_task, eval_backend='local'):
        if problem_type not in ('routing', 'placement', 'ahc') or num_cpus_per_task != 4 or eval_backend != 'local':
            raise ValueError('Science training uses four-CPU Ray tasks inside the local outer evaluator')
        self.task, self.timeout = problem_type, eval_timeout

    def get_reward(self, code, state):
        return asyncio.run(evaluate(self.task, code, self.timeout))


class ScienceTrainingEnv(Environment):
    reward_function = ScienceTrainingReward
    state_type = State

    def _should_keep_code_separators(self):
        return False

    def get_question(self):
        state = self.initial_state
        if self.problem_type == 'placement':
            from .placement_suite_guard import validate_state
            validate_state(state.to_dict())
        return candidate_prompt(self.problem_type, state.code, state.observation, value=state.value)

    async def _safe_grade(self, given_answer, step):
        ScienceTrainingReward(self.problem_type, self.log_path, self.eval_timeout,
                              self.num_cpus_per_task, self.eval_backend)
        if (self.problem_type == 'placement'
                and os.environ.get('SCIENCE_PLACEMENT_RUNTIME') == 'cpu300-4g-v1'):
            from .grading_dedup import grade_once
            scope = (step, self.eval_timeout, self.eval_backend,
                     tuple((key, os.environ.get(key)) for key in (
                         'TTD_RUN_DIR', 'RAY_NAMESPACE', 'SCIENCE_WORKER_ROOT',
                         'SCIENCE_PLACEMENT_RUNTIME', 'SCIENCE_PLACEMENT_BACKEND',
                         'SCIENCE_PLACEMENT_HELPER', 'SCIENCE_PLACEMENT_SUITE', 'SCIENCE_PLACEMENT_STARTS')))
            result, reused = await grade_once(scope, given_answer,
                lambda: evaluate(self.problem_type, given_answer, self.eval_timeout))
            result['metrics'] = dict(result.get('metrics', {}), grading_dedup_hit=reused)
        else:
            result = await evaluate(self.problem_type, given_answer, self.eval_timeout)
        from .feedback import diagnostic_message, observation
        result = dict(result, stdout=observation(self.problem_type, result),
                      msg=diagnostic_message(self.problem_type, result))
        return VerifyResult(**{k: result[k] for k in (
            'reward', 'correctness', 'raw_score', 'msg', 'result_construction', 'stdout', 'metrics')})

    def _build_metrics(self, outs, correct_format, message, parsed_code):
        metrics = super()._build_metrics(outs, correct_format, message, parsed_code)
        metrics.update({'science/' + k: v for k, v in outs.metrics.items()
                        if isinstance(v, (int, float, str, bool))})
        return metrics


class RoutingTrainingEnv(ScienceTrainingEnv):
    pass


def ahc_contract_from_env(environment=None):
    """The AHC box clients request: SCIENCE_AHC_PROBLEM (ahc024), SCIENCE_AHC_SLOTS (32, the campaign width; farms'
    AHC family is 33 CPUs / 36 GiB), SCIENCE_AHC_TLE_POLICY (cpu)."""
    from .ahc_resources import contract
    environment = os.environ if environment is None else environment
    return contract(environment.get('SCIENCE_AHC_PROBLEM', 'ahc024'), slots=int(environment.get('SCIENCE_AHC_SLOTS', '32')),
                    tle_policy=environment.get('SCIENCE_AHC_TLE_POLICY', 'cpu'))


class AHCTrainingEnv(ScienceTrainingEnv):
    """ALE-Bench AHC024: one C++20 program per child, graded on 150 fixed generator seeds."""

    def _get_code_languages(self):
        return ['cpp', 'c++']

    @classmethod
    def create_initial_state(cls, problem_type, **_):
        """The seed program (SCIENCE_AHC_SEED) with its pinned search-suite grade."""
        from .feedback import ahc_seed
        code, value, observation = ahc_seed(os.environ.get('SCIENCE_AHC_SEED', 'rowcol'))
        return State(timestep=-1, construction=None, code=code, value=value, observation=observation)

    def get_question(self):
        from .feedback import ahc_prompt
        return ahc_prompt(self.initial_state)

    def parse_code(self, content):
        """C++ extraction (feedback.ahc_extract_code); ttt_discover's answer-only path matches Python fences only."""
        from .feedback import ahc_answer_family, ahc_extract_code
        return ahc_extract_code(content, ahc_answer_family())

    async def step(self, action, step_idx):
        """ttt_discover Environment.step with the C++ extraction of ``parse_code``; everything else unchanged."""
        import tinker
        from ttt_discover.rl.types import StepResult
        from ttt_discover.tinker_utils import logtree
        from ttt_discover.tinker_utils.dataset_builder import logger
        message, parse_success = self.renderer.parse_response(action)
        parsed_code = self.parse_code(message['content'])
        correct_format = float(parse_success) and float(self.check_format(parsed_code))
        outs = await self.check_answer(parsed_code, step_idx)
        logtree.log_text(f"Problem: {self.get_question()[:200]}...")
        logtree.log_text(f"Response: {message['content']}")
        logtree.log_text(f"Format Valid: {'✓' if correct_format else '✗'}, Reward: {outs.reward:.4f}, "
                         f"Correctness: {outs.correctness:.4f}, Raw Score: {outs.raw_score:.4f}, Msg: {outs.msg}")
        metrics = self._build_metrics(outs, correct_format, message, parsed_code)
        result = StepResult(reward=outs.reward, episode_done=True, next_observation=tinker.ModelInput.empty(),
                            next_stop_condition=self.stop_condition, metrics=metrics)
        if outs.correctness > 0:
            try:
                next_state = self._create_next_state(step_idx, parsed_code, outs)
                member_tag = getattr(self.config, 'member_tag', None)
                if member_tag is not None and getattr(next_state, 'origin', None) is None:
                    next_state.origin = member_tag
                self.sampler.update_states([next_state], [self.initial_state], save=False)
            except Exception as e:
                logger.warning(f"Failed to create next state: {e}")
                if hasattr(self.sampler, 'record_failed_rollout'):
                    self.sampler.record_failed_rollout(self.initial_state)
        elif hasattr(self.sampler, 'record_failed_rollout'):
            self.sampler.record_failed_rollout(self.initial_state)
        return result


class PlacementTrainingEnv(ScienceTrainingEnv):
    pass
