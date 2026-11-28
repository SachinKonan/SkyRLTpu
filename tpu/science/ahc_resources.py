"""AHC (ALE-Bench) grading contract: one candidate = one compile + every suite case on one host.

A request holds one box of pinned CPUs from the host core pool: one coordinator core plus
``slots`` case cores. Each case runs alone on one physical core (its SMT siblings, if any, stay
idle inside the box), because AtCoder's 2 s limit defines the score. Budgets are per case, so
the width only changes latency. Every number that changes a grade is in the contract dict, and
the contract dict is part of the compile and grade cache keys.
"""
import hashlib
import json
from pathlib import Path

VERSION = 'ahc-v1'
FAMILY = 'ahc'
TOOLCHAIN_DIR = '.science/ahc-toolchain'
MANIFEST = Path(__file__).parent / 'manifests' / 'ahc-v1.json'

# ALE-Bench judge 202301, language cpp20 (src/ale_bench/judge_command_profiles.py), with the
# pinned paths of our toolchain. Linking libstdc++/libgcc/GMP statically changes no generated
# code and lets the binary run with only the host's libc inside the sandbox.
COMPILE_FLAGS = ('-std=gnu++20', '-O2', '-DONLINE_JUDGE', '-DATCODER', '-Wall', '-Wextra', '-mtune=native',
                 '-march=native', '-fconstexpr-depth=2147483647', '-fconstexpr-loop-limit=2147483647',
                 '-fconstexpr-ops-limit=2147483647')
LINK_FLAGS = ('-static-libstdc++', '-static-libgcc')
LIBS = ('-lgmpxx', '-lgmp')

PROBLEMS = {
    'ahc024': dict(
        title='Topological Map', cases=150, time_limit_s=2.0, memory_mib=1024, score='maximize',
        # Human rank-1 on the contest's 150 cases (no system test; ALE-Bench private set).
        reference_total=335417,
        # Contest private-set ladder (standings_scores.csv), totals over 150 cases.
        ladder={'rank-1': 335417, 'rank-10': 328125, 'rank-50': 304120, 'rank-100': 284932,
                'rank-150': 263511, 'median': 201704},
    ),
    'ahc026': dict(
        title='Stack of Boxes', cases=150, time_limit_s=2.0, memory_mib=1024, score='maximize',
        reference_total=1423183,
        ladder={'rank-1': 1423183},
    ),
}
SUITES = ('search', 'holdout', 'private')
# Model-visible suites. Holdout and the ALE-Bench private set are finalist-only (log_only).
SEARCH_SUITES = ('search',)


class AHCInfrastructureError(RuntimeError):
    """Not the candidate's fault (host lost, sandbox setup, toolchain or suite mismatch): regrade elsewhere."""


def contract(problem='ahc024', *, slots=64, threads_per_core=1, tle_policy='cpu'):
    """The exact limits of one AHC grade; ``validate`` rejects anything else.

    tle_policy 'cpu' (v4): the limit is CPU time. A case over the limit in CPU time is a TLE. A case
    whose wall time exceeds the limit while its CPU time does not spent that time off its core (host
    noise); it is rerun once on another core and the rerun is kept. Only a second kill at the hard
    wall limit (``wall_kill_s``) is a TLE, which catches programs that sleep or block.
    tle_policy 'max' (ALE-Bench parity): TLE when max(wall, CPU) exceeds the limit, no reruns. Used
    to measure how often the ALE-Bench rule would zero a grade on our hosts.
    """
    if problem not in PROBLEMS:
        raise ValueError(f'unknown AHC problem {problem!r}')
    if type(slots) is not int or not 1 <= slots <= 150:
        raise ValueError('AHC slots must be an integer in [1, 150]')
    if threads_per_core not in (1, 2):
        raise ValueError('threads_per_core must be 1 (no SMT) or 2')
    if tle_policy not in ('cpu', 'max'):
        raise ValueError("tle_policy must be 'cpu' or 'max'")
    spec = PROBLEMS[problem]
    limit = spec['time_limit_s']
    return dict(version=VERSION, problem=problem, cases=spec['cases'], slots=slots,
                threads_per_core=threads_per_core,
                # One coordinator core (compile, tester, bookkeeping) plus one physical core per slot.
                program_cpus=(slots + 1) * threads_per_core,
                # Every running case may hold AtCoder's 1 GiB at once, plus 4 GiB for the compiler and
                # coordinator, so a box-wide OOM can only come from a case over its own limit.
                program_memory_gib=slots * -(-spec['memory_mib'] // 1024) + 4,
                time_limit_s=limit, tle_policy=tle_policy, wall_reruns=1 if tle_policy == 'cpu' else 0,
                wall_kill_s=3.5, cpu_rlimit_s=4, memory_mib=spec['memory_mib'], address_space_gib=2,
                stack_mib=1024, output_mib=64, compile_seconds=60, compile_memory_gib=4,
                source_chars=12000, stop_on_failure=True,
                # Whole request: compile + ceil(cases/slots) rounds of the 3.5 s kill (+ reruns) + margin.
                outer_seconds=int(60 + 2 * 3.5 * -(-spec['cases'] // slots) + 120))


def validate(value):
    if not isinstance(value, dict):
        raise ValueError('AHC resource contract must be an object')
    try:
        expected = contract(value.get('problem', 'ahc024'), slots=value.get('slots', 64),
                            threads_per_core=value.get('threads_per_core', 1),
                            tle_policy=value.get('tle_policy', 'cpu'))
    except (TypeError, ValueError) as exc:
        raise ValueError(f'AHC resource contract mismatch: {exc}') from exc
    if value != expected:
        raise ValueError('AHC resource contract mismatch')
    return value


def box_cores(value):
    """Physical cores of one box: a coordinator + one per case slot, each with its hyperthread sibling idle."""
    return value['program_cpus'] // value['threads_per_core']


def ray_options(value):
    """Ray admission for one candidate: the box's physical cores booked as both of their hyperthreads
    (core_pool.RAY_CPUS_PER_CORE; the pool's physical admission holds them), and the box's GiB."""
    from .core_pool import RAY_CPUS_PER_CORE
    validate(value)
    return dict(num_cpus=box_cores(value) * RAY_CPUS_PER_CORE, memory=value['program_memory_gib'] * 1024 ** 3)


def manifest():
    return json.loads(MANIFEST.read_text())


def toolchain_paths(toolchain):
    toolchain = Path(toolchain)
    return dict(root=toolchain, gxx=toolchain / 'gcc/bin/g++-12', gcc_root=toolchain / 'gcc',
                includes=[toolchain / 'ac-library', toolchain / 'boost/include', toolchain / 'eigen3',
                          toolchain / 'gmp/include'],
                libs=[toolchain / 'gmp/lib'])


def compile_argv(toolchain, source='/work/Main.cpp', output='/work/a.out'):
    """g++-12 command line with the judge's flags; include/library paths point at the pinned toolchain."""
    paths = toolchain_paths(toolchain)
    return [str(paths['gxx']), *COMPILE_FLAGS, *(f'-I{p}' for p in paths['includes']),
            *(f'-L{p}' for p in paths['libs']), *LINK_FLAGS, '-o', output, source, *LIBS]


def toolchain_sha256(toolchain):
    """Digest of the toolchain manifest written by ahc_toolchain.sh (every shipped file's sha256)."""
    path = Path(toolchain) / 'MANIFEST.sha256'
    if not path.is_file():
        raise AHCInfrastructureError(f'AHC toolchain manifest missing at {path}')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _digest(*parts):
    h = hashlib.sha256()
    for part in parts:
        data = part if isinstance(part, bytes) else json.dumps(part, sort_keys=True).encode()
        h.update(len(data).to_bytes(8, 'little') + data)
    return h.hexdigest()


def compile_key(source, toolchain_digest, value):
    """One compile per (source, toolchain, flags, contract version) per host."""
    return _digest(b'ahc-compile', VERSION, value['problem'], toolchain_digest, list(COMPILE_FLAGS),
                   list(LINK_FLAGS), list(LIBS), source.encode())


def grade_key(source, toolchain_digest, value, suite, suite_sha256, replica=None):
    """Everything that changes a grade. Only deliberate regrades set ``replica``."""
    return _digest(b'ahc-grade', value, toolchain_digest, suite, suite_sha256, source.encode(), replica)


def reference_per_case(problem):
    spec = PROBLEMS[problem]
    return spec['reference_total'] / spec['cases']


def k_ref(problem='ahc024'):
    """AHC024: mean kept (non-empty) cells of the human winner, K_REF = 2501 - 335,417/150."""
    if problem != 'ahc024':
        raise ValueError('K_REF is defined for AHC024')
    return 2501 - reference_per_case(problem)


def reward(problem, mean_score):
    """Reward of a fully valid grade. AHC024: K_REF / (K_REF + K_bar) with K_bar = 2501 - mean score."""
    if problem == 'ahc024':
        kbar = 2501 - mean_score
        value = k_ref(problem) / (k_ref(problem) + kbar)
    elif problem == 'ahc026':
        # score = max(1, 10000 - V) per case; reward V_REF / (V_REF + V_bar).
        vref = 10000 - reference_per_case(problem)
        value = vref / (vref + max(0.0, 10000 - mean_score))
    else:
        raise ValueError(problem)
    return max(1e-6, value)


def score_from_reward(problem, value):
    """Inverse of ``reward`` (prompts show the parent's native score; trees store the reward)."""
    if problem != 'ahc024':
        raise ValueError('score_from_reward is defined for AHC024')
    if not 0 < value < 1:
        return None
    kref = k_ref(problem)
    return 2501 - kref * (1 / value - 1)


REFERENCE_SOURCE = Path(__file__).parent / 'prompts' / 'ahc' / 'ahc024_seed_rowcol.cpp'


def reference_program():
    """The deterministic AHC024 seed (delete rows/columns while valid): exact per-case scores on any CPU."""
    return REFERENCE_SOURCE.read_text()


def check_reference(result):
    """Readiness: the seed must reproduce its pinned per-case scores on the search suite."""
    metrics = result.get('metrics') or {}
    contract_json = metrics.get('contract') or {}
    if contract_json.get('status') != 'ok':
        raise RuntimeError(f"AHC reference grade failed: {contract_json.get('msg') or result.get('msg')}"[:400])
    expected = manifest()['problems']['ahc024']['baseline']['cases']
    got = [row['score'] for row in contract_json['log_only']['cases']]
    if got != expected:
        bad = [i for i, (a, b) in enumerate(zip(got, expected)) if a != b][:5]
        raise RuntimeError(f'AHC reference scores differ from the pinned manifest at cases {bad}')
    return True
