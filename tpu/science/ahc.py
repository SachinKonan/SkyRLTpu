"""AHC (ALE-Bench) grader without Docker: compile once, run every case on its own pinned core.

One candidate C++ source is checked statically, compiled once per host with the pinned AtCoder
toolchain (cached by source + toolchain + contract version), and then run on every case of a fixed
suite. Each case runs in a bubblewrap sandbox (no network, read-only system, private /tmp) pinned to
one physical core with rlimits (CPU, address space, file size, stack), and its stdout is scored by
the problem's official Rust tester on the same core. CPU time comes from wait4 rusage of the sandbox
tree and wall time from spawn to the SIGCHLD wakeup, so ALE-Bench's max(wall, CPU) is recorded for every case.

Validity is all-or-nothing, as in the contest: any WA/TLE/RE/MLE gives reward 0. Partial progress
is only feedback. A wall-only overrun (wall over the limit while CPU time is under it) is host noise
under the v4 policy and is rerun once on its core.

CLI (local calibration, no Ray, no farm):
  python -m tpu.science.ahc grade --toolchain DIR --source Main.cpp --cpus 0-8 [--suite search]
  python -m tpu.science.ahc build-suites --toolchain DIR --problem ahc024 --private-seeds FILE
"""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import selectors
import shutil
import signal
import subprocess
import sys
import time

from .ahc_resources import (AHCInfrastructureError, PROBLEMS, SEARCH_SUITES, SUITES, VERSION, compile_argv,
                            compile_key, contract, grade_key, manifest, reference_per_case, reward as ahc_reward,
                            toolchain_sha256, validate)

FAILURE_ORDER = ('timeout', 'runtime_error', 'resource_exceeded', 'invalid_output', 'verify_failed')
PARSE_ERRORS = ('Out of range', 'Parse error', 'Unexpected EOF', 'illegal output format', 'empty output')
TESTER_SECONDS = 10

# ---------------------------------------------------------------- static checks
# A reproducibility guard, not the boundary: the sandbox is. Scanned with comments and literals removed.
BANNED = (
    ('threads', re.compile(r'\bstd\s*::\s*(?:thread|jthread|async)\b|\bpthread_create\b|#\s*pragma\s+omp\b')),
    ('processes', re.compile(r'\b(?:fork|vfork|execl|execlp|execle|execv|execvp|execvpe|execve|system|popen|'
                             r'posix_spawn|posix_spawnp|clone)\s*\(')),
    ('inline assembly', re.compile(r'\b(?:asm|__asm__|__asm)\b')),
    ('system calls', re.compile(r'\b(?:syscall|ptrace|dlopen|socket)\s*\(')),
)
_LEXER = re.compile(r'//[^\n]*|/\*.*?\*/|R"([^(\s]{0,16})\(.*?\)\1"|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'',
                    re.S)
_NUMBER = re.compile(r'(?<![\w.])(?:0[xX][0-9a-fA-F\']+|\d[\d\']*(?:\.\d*)?(?:[eE][+-]?\d+)?)[uUlLfF]*')


def strip_literals(source):
    return _LEXER.sub(lambda m: ' ' if m.group(0).startswith('/') else '""', source)


def static_check(source, value):
    """(None, stats) if the source may be compiled, else ((kind, message), stats)."""
    code = strip_literals(source)
    stats = dict(source_chars=len(source), numeric_literal_chars=sum(len(m.group(0)) for m in _NUMBER.finditer(code)))
    stats['numeric_literal_flag'] = stats['numeric_literal_chars'] > 2048
    if len(source) > value['source_chars']:
        return ('source_cap', f'source is {len(source):,} characters; the limit is {value["source_chars"]:,}'), stats
    if 'main' not in code:
        return ('no_main', 'no main() function found'), stats
    for kind, pattern in BANNED:
        hit = pattern.search(code)
        if hit:
            line = code.count('\n', 0, hit.start()) + 1
            return ('banned', f'{kind} are not allowed (line {line}: {hit.group(0).strip()[:40]})'), stats
    return None, stats


# ---------------------------------------------------------------- sandbox
def sandbox(argv, *, readonly=(), writable=(), cwd='/work'):
    """bubblewrap with no network, a fresh /tmp and only the given mounts (isolation.command)."""
    from .isolation import command
    from .unit import inside
    if not inside() and Path('/etc/alternatives').is_dir():
        # RHEL (della) links /usr/bin/ld through /etc/alternatives; isolation.command binds it only in units.
        readonly = [*readonly, ('/etc/alternatives', '/etc/alternatives')]
    return command(argv, readonly=readonly, writable=writable, cwd=cwd,
                   env=dict(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                            NUMEXPR_NUM_THREADS='1'))


def _limits(*, cpus, address_gib, cpu_seconds, output_mib, stack_mib=None, nofile=64):
    def apply():
        os.sched_setaffinity(0, cpus)
        resource.setrlimit(resource.RLIMIT_AS, (address_gib * 1024 ** 3,) * 2)
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
        resource.setrlimit(resource.RLIMIT_FSIZE, (output_mib * 1024 ** 2,) * 2)
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        resource.setrlimit(resource.RLIMIT_NOFILE, (nofile, nofile))
        if stack_mib:
            hard = resource.getrlimit(resource.RLIMIT_STACK)[1]
            want = stack_mib * 1024 ** 2
            resource.setrlimit(resource.RLIMIT_STACK, (want if hard == resource.RLIM_INFINITY else min(want, hard), hard))
    return apply


def physical_cores(cpus):
    """Group CPUs into physical cores [(run_cpu, {siblings})], keeping only cores wholly inside ``cpus``."""
    cpus, seen, cores = set(cpus), set(), []
    for cpu in sorted(cpus):
        if cpu in seen:
            continue
        try:
            from .core_pool import _parse_cpus
            siblings = _parse_cpus(Path(f'/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list').read_text())
        except OSError:
            siblings = {cpu}
        seen |= siblings
        if siblings <= cpus:
            cores.append((cpu, siblings))
    return cores


# ---------------------------------------------------------------- compile
def compile_source(source, *, toolchain, work, cache, value, cpus):
    """Return (binary, seconds, cache_hit). Raises CandidateFailure('compile_error') with the excerpt."""
    toolchain = Path(toolchain).resolve()
    digest = toolchain_sha256(toolchain)
    key = compile_key(source, digest, value)
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    entry = cache / key
    lock = os.open(cache / f'{key}.lock', os.O_CREAT | os.O_RDWR, 0o600)
    started = time.monotonic()
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)  # one compile per source per host; others wait and reuse it
        build = Path(work) / 'build'
        if (entry / 'a.out').is_file():
            os.utime(entry)
            # A private link: the grade runs its own name for the binary, so a later prune of the entry cannot
            # pull it out from under the cases (prune skips an entry whose lock is held, as it is here).
            build.mkdir(parents=True, exist_ok=True)
            try:
                os.link(entry / 'a.out', build / 'a.out')
            except OSError:
                shutil.copy2(entry / 'a.out', build / 'a.out')
            return build / 'a.out', time.monotonic() - started, True
        build.mkdir(parents=True)
        (build / 'Main.cpp').write_text(source)
        argv = sandbox(compile_argv(toolchain), readonly=[(toolchain, toolchain)], writable=[(build, '/work')])
        with open(build / 'compile.log', 'wb') as log:
            proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True, env={'PATH': '/usr/bin:/bin'},
                                    preexec_fn=_limits(cpus=cpus, address_gib=value['compile_memory_gib'],
                                                       cpu_seconds=value['compile_seconds'], output_mib=256,
                                                       nofile=256))
            try:
                code = proc.wait(timeout=value['compile_seconds'])
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                raise CandidateFailure('compile_error', 'build', f'compilation exceeded {value["compile_seconds"]} s')
        text = (build / 'compile.log').read_text(errors='replace')
        if text.startswith('bwrap:'):
            raise AHCInfrastructureError('compile sandbox failed: ' + text[:300])
        if code or not (build / 'a.out').is_file():
            raise CandidateFailure('compile_error', 'build', compile_excerpt(text, code))
        temporary = cache / f'{key}.tmp-{os.getpid()}'
        shutil.rmtree(temporary, ignore_errors=True)
        temporary.mkdir()
        shutil.copy2(build / 'a.out', temporary / 'a.out')
        (temporary / 'source.sha256').write_text(hashlib.sha256(source.encode()).hexdigest())
        os.replace(temporary, entry)
        prune_cache(cache)
        return build / 'a.out', time.monotonic() - started, False
    finally:
        os.close(lock)


def compile_excerpt(text, code):
    """Terminal compiler errors only, paths stripped, <= 360 chars."""
    text = re.sub(r'/work/', '', text)
    errors = [line for line in text.splitlines() if ': error:' in line or 'fatal error' in line
              or 'undefined reference' in line]
    excerpt = ' | '.join(errors[:3]) if errors else (text.strip().splitlines() or [f'compiler exited {code}'])[-1]
    return excerpt[:360]


def prune_cache(cache, keep=512):
    """Drop the oldest entries past ``keep``. Grades prune concurrently, so an entry can vanish between the listing
    and its stat (skipped, not an error: that raised FileNotFoundError as an infrastructure failure), and an entry
    whose key lock is held (being compiled or reused) is left for a later prune."""
    cache = Path(cache)
    entries = []
    for path in cache.iterdir():
        if '.tmp-' in path.name or path.name.endswith('.lock'):
            continue
        try:
            if path.is_dir():
                entries.append((path.stat().st_mtime, path))
        except FileNotFoundError:
            continue
    entries.sort()
    for _, path in entries[:-keep]:
        try:
            lock = os.open(cache / f'{path.name}.lock', os.O_CREAT | os.O_RDWR, 0o600)
        except OSError:
            continue
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            shutil.rmtree(path, ignore_errors=True)
        except BlockingIOError:
            continue
        finally:
            os.close(lock)


class CandidateFailure(Exception):
    def __init__(self, status, phase, message, **extra):
        super().__init__(message)
        self.status, self.phase, self.message, self.extra = status, phase, message, extra


# ---------------------------------------------------------------- cases
class _Run:
    __slots__ = ('case', 'phase', 'proc', 'cpu', 'started', 'reruns', 'row', 'files', 'killed', 'reaped')


def run_cases(binary, cases, *, tester, launcher, slots, value, work, stop_on_failure=None):
    """Run ``cases`` [(index, input_path)] on ``slots`` [cpu]; return per-case rows in case order.

    The candidate runs first, then the tester on the same core. Rows carry status, score, cpu_s,
    wall_s, time_s = max(wall, cpu), rss_mib, exit, reruns and the tester or runtime message.
    """
    stop_on_failure = value['stop_on_failure'] if stop_on_failure is None else stop_on_failure
    work = Path(work)
    limit, kill_at = value['time_limit_s'], value['wall_kill_s']
    queue = list(cases)
    free = list(slots)
    rows, active = {}, {}
    selector = selectors.DefaultSelector()
    # SIGCHLD wakes the loop the moment a case exits (no pidfd in python-build-standalone).
    wake_r, wake_w = os.pipe()
    os.set_blocking(wake_r, False)
    os.set_blocking(wake_w, False)
    old_wakeup = signal.set_wakeup_fd(wake_w)
    old_handler = signal.signal(signal.SIGCHLD, lambda *_: None)
    selector.register(wake_r, selectors.EVENT_READ)
    stopping = False
    events = dict(wall_overruns=0, wall_overrun_cases=[])

    def start(case, cpu, reruns=0):
        index, path = case
        folder = work / f'case-{index:03d}'
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True)
        files = [open(path, 'rb'), open(folder / 'out.txt', 'wb'), open(folder / 'err.txt', 'wb')]
        stats_r, stats_w = os.pipe()
        # The trusted timer runs inside the sandbox; the program never sees the stats descriptor.
        argv = sandbox(['/ahc_run', str(stats_w), str(int(kill_at * 1000)), '--', '/a.out'],
                       readonly=[(binary, '/a.out'), (launcher, '/ahc_run')])
        started = time.monotonic()
        try:
            proc = subprocess.Popen(argv, stdin=files[0], stdout=files[1], stderr=files[2], start_new_session=True,
                                    env={'PATH': '/usr/bin:/bin'}, close_fds=True, pass_fds=(stats_w,),
                                    preexec_fn=_limits(cpus={cpu}, address_gib=value['address_space_gib'],
                                                       cpu_seconds=value['cpu_rlimit_s'], output_mib=value['output_mib'],
                                                       stack_mib=value['stack_mib']))
        finally:
            os.close(stats_w)
        files.append(os.fdopen(stats_r, 'rb'))
        register(case, 'run', proc, cpu, started, reruns, files, None)

    def start_tester(run, row):
        index, path = run.case
        folder = work / f'case-{index:03d}'
        files = [open(folder / 'tester.txt', 'wb')]
        proc = subprocess.Popen([str(tester), str(path), str(folder / 'out.txt')], stdin=subprocess.DEVNULL,
                                stdout=files[0], stderr=subprocess.STDOUT, start_new_session=True, close_fds=True,
                                env={'PATH': '/usr/bin:/bin'},
                                preexec_fn=_limits(cpus={run.cpu}, address_gib=4, cpu_seconds=TESTER_SECONDS,
                                                   output_mib=16))
        register(run.case, 'test', proc, run.cpu, time.monotonic(), run.reruns, files, row)

    def register(case, phase, proc, cpu, started, reruns, files, row):
        run = _Run()
        run.case, run.phase, run.proc, run.cpu, run.started = case, phase, proc, cpu, started
        run.reruns, run.files, run.row, run.killed, run.reaped = reruns, files, row, False, None
        active[proc.pid] = run

    def reap():
        """Runs whose process exited, with (ended, status, rusage) recorded at the wakeup."""
        done = []
        for run in list(active.values()):
            pid, status, usage = os.wait4(run.proc.pid, os.WNOHANG)
            if pid:
                run.reaped = (time.monotonic(), status, usage)
                done.append(run)
        return done

    def finish(run):
        if run.reaped is None:
            _, status, usage = os.wait4(run.proc.pid, 0)
            run.reaped = (time.monotonic(), status, usage)
        ended, status, usage = run.reaped
        run.proc.returncode = os.waitstatus_to_exitcode(status)
        stats = None
        if run.phase == 'run':
            text = run.files[-1].read(4096).decode(errors='replace').strip()
            try:
                stats = json.loads(text) if text else None
            except json.JSONDecodeError:
                stats = None
        for f in run.files:
            f.close()
        run.row = dict(run.row or {}, _stats=stats) if run.phase == 'run' else run.row
        del active[run.proc.pid]
        return ended - run.started, usage, run.proc.returncode

    def fail(row, status, message):
        nonlocal stopping
        row.update(status=status, msg=message[:300])
        rows[row['case']] = row
        if stop_on_failure:
            stopping = True

    try:
        while queue or active:
            while free and queue and not stopping:
                item = queue.pop(0)
                if len(item) == 3:  # a rerun: prefer a different core than the one that overran
                    case, reruns, avoid = item
                    cpu = next((c for c in free if c != avoid), free[0])
                    free.remove(cpu)
                    start(case, cpu, reruns)
                else:
                    start(item, free.pop(0))
            if not active:
                break
            now = time.monotonic()
            timeout = min((r.started + (kill_at + 1.0 if r.phase == 'run' else TESTER_SECONDS) - now
                           for r in active.values()), default=1.0)
            if selector.select(max(0.0, min(timeout, 0.05))):
                try:
                    while os.read(wake_r, 4096):
                        pass
                except BlockingIOError:
                    pass
            for run in reap():
                wall, usage, code = finish(run)
                index, _ = run.case
                folder = work / f'case-{index:03d}'
                if run.phase == 'test':
                    text = (folder / 'tester.txt').read_text(errors='replace').strip()
                    row = run.row
                    free.append(run.cpu)
                    hit = re.search(r'^Score = (\d+)\s*$', text, re.M)
                    if code == 0 and hit:
                        row.update(status='ok', score=int(hit.group(1)), msg='')
                        rows[index] = row
                    elif 'wrong answer' in text:
                        message = text.split('wrong answer:', 1)[-1].strip().splitlines()[0]
                        fail(row, 'invalid_output' if message.startswith(PARSE_ERRORS) else 'verify_failed', message)
                    else:
                        raise AHCInfrastructureError(f'tester failed on case {index} (exit {code}): {text[-300:]}')
                    continue
                stats = run.row.pop('_stats', None)
                stderr = (folder / 'err.txt').read_text(errors='replace')[:2000]
                if stderr.startswith('bwrap:'):
                    raise AHCInfrastructureError(f'case sandbox failed on case {index}: {stderr[:300]}')
                outer_cpu, outer_wall = usage.ru_utime + usage.ru_stime, wall
                if stats and 'cpu' in stats:
                    # Program-only times and RSS, measured inside the sandbox like GNU time in ALE-Bench;
                    # the in-sandbox timer also enforces the hard wall kill, so a killed run keeps its CPU time.
                    cpu, wall, rss_kib = stats['cpu'], stats['wall'], stats['maxrss_kib']
                    code = stats['code'] if stats['exited'] else -stats['signal']
                    run.killed = run.killed or bool(stats.get('killed'))
                elif run.killed or code != 0:
                    cpu, rss_kib = outer_cpu, usage.ru_maxrss  # killed at the wall limit: the outer clock is the record
                else:
                    raise AHCInfrastructureError(f'case timer reported nothing on case {index}: {stats}')
                row = dict(case=index, cpu_s=round(cpu, 4), wall_s=round(wall, 4), time_s=round(max(cpu, wall), 4),
                           rss_mib=round(rss_kib / 1024, 1), exit=code, reruns=run.reruns, score=None,
                           outer_cpu_s=round(outer_cpu, 4), outer_wall_s=round(outer_wall, 4))
                usage_rss = rss_kib * 1024
                over_cpu, over_wall = cpu > limit, wall > limit or run.killed
                if value['tle_policy'] == 'max' and (over_cpu or over_wall):
                    free.append(run.cpu)
                    fail(row, 'timeout', f'time {max(cpu, wall):.3f} s (max of wall and CPU) > {limit:.2f} s')
                    continue
                if over_cpu:
                    free.append(run.cpu)
                    fail(row, 'timeout', f'CPU time {cpu:.3f} s > {limit:.2f} s')
                    continue
                if over_wall:
                    # CPU time is the limit (v4). Wall over the limit with CPU under it is time off the core
                    # (host noise): rerun once on another core and keep that run. Only a second kill at the
                    # hard wall limit is a TLE (a program that sleeps or blocks).
                    events['wall_overruns'] += 1
                    events['wall_overrun_cases'].append(dict(case=index, cpu_s=round(cpu, 4), wall_s=round(wall, 4),
                                                             killed=run.killed, rerun=run.reruns))
                    if run.reruns < value['wall_reruns']:
                        free.append(run.cpu)
                        queue.insert(0, (run.case, run.reruns + 1, run.cpu))
                        continue
                    if run.killed:
                        free.append(run.cpu)
                        fail(row, 'timeout', f'killed at the {kill_at:.1f} s wall limit with CPU {cpu:.2f} s, '
                                             f'again after {run.reruns} rerun(s)')
                        continue
                    row['wall_overrun_accepted'] = True
                if code != 0:
                    free.append(run.cpu)
                    reason = f'killed by signal {_signame(-code)}' if code < 0 else f'exit code {code}'
                    if usage_rss > value['memory_mib'] * 1024 ** 2:
                        fail(row, 'resource_exceeded', f'memory {usage_rss / 2 ** 20:.0f} MiB > {value["memory_mib"]} MiB ({reason})')
                    else:
                        tail = stderr.strip().splitlines()[-1][:160] if stderr.strip() else ''
                        fail(row, 'runtime_error', reason + (f'; stderr: {tail}' if tail else ''))
                    continue
                if usage_rss > value['memory_mib'] * 1024 ** 2:
                    free.append(run.cpu)
                    fail(row, 'resource_exceeded', f'memory {usage_rss / 2 ** 20:.0f} MiB > {value["memory_mib"]} MiB')
                    continue
                start_tester(run, row)  # the tester keeps the slot's core until it is done
            now = time.monotonic()
            for run in list(active.values()):
                if run.phase == 'run' and not run.killed and now - run.started > kill_at + 1.0:  # backstop
                    run.killed = True
                    try:
                        os.killpg(run.proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                elif run.phase == 'test' and now - run.started > TESTER_SECONDS:
                    raise AHCInfrastructureError(f'tester exceeded {TESTER_SECONDS} s on case {run.case[0]}')
    finally:
        for run in list(active.values()):
            try:
                os.killpg(run.proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                finish(run)
            except (OSError, KeyError):
                pass
        selector.close()
        signal.set_wakeup_fd(old_wakeup)
        signal.signal(signal.SIGCHLD, old_handler)
        os.close(wake_r)
        os.close(wake_w)
    not_run = [(item[0] if len(item) == 3 else item)[0] for item in queue]
    return [rows[i] for i in sorted(rows)], not_run, events


# ---------------------------------------------------------------- suites
def suite(problem, name, toolchain):
    """[(index, input_path)] of a pinned suite, verified against the manifest; and its sha256."""
    spec = manifest()['problems'][problem]['suites'][name]
    folder = Path(toolchain) / 'problems' / problem / 'suites' / name
    cases, digest = [], hashlib.sha256()
    for index, expected in enumerate(spec['inputs_sha256']):
        path = folder / f'{index:04d}.txt'
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise AHCInfrastructureError(f'{problem}/{name} case {index} missing: {exc}') from exc
        actual = hashlib.sha256(data).hexdigest()
        if actual != expected:
            raise AHCInfrastructureError(f'{problem}/{name} case {index} differs from the pinned manifest')
        digest.update(actual.encode())
        cases.append((index, path))
    if digest.hexdigest() != spec['suite_sha256']:
        raise AHCInfrastructureError(f'{problem}/{name} suite digest differs from the pinned manifest')
    return cases, spec['suite_sha256']


def ahc024_features(text):
    """(ward-graph edges, wards on the border) of one AHC024 input."""
    tokens = text.split()
    n, m = int(tokens[0]), int(tokens[1])
    grid = [list(map(int, tokens[2 + i * n: 2 + (i + 1) * n])) for i in range(n)]
    edges, border = set(), set()
    for i in range(n):
        for j in range(n):
            c = grid[i][j]
            if i in (0, n - 1) or j in (0, n - 1):
                border.add(c)
            for a, b in ((i + 1, j), (i, j + 1)):
                if a < n and b < n and grid[a][b] != c:
                    edges.add((min(c, grid[a][b]), max(c, grid[a][b])))
    return len(edges), len(border)


def build_suites(problem, toolchain, private_seeds, out_manifest):
    """Generate the pinned suites with the official generator and write their manifest entry."""
    seeds = dict(search=list(range(150)), holdout=list(range(100000, 100150)),
                 private=[int(s) for s in Path(private_seeds).read_text().split()])
    root = Path(toolchain) / 'problems' / problem
    entry = dict(generator_sha256=hashlib.sha256((root / 'gen').read_bytes()).hexdigest(),
                 tester_sha256=hashlib.sha256((root / 'tester').read_bytes()).hexdigest(), suites={})
    for name, values in seeds.items():
        folder = root / 'suites' / name
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        (folder / 'seeds.txt').write_text(''.join(f'{s}\n' for s in values))
        subprocess.run([str(root / 'gen'), str(folder / 'seeds.txt'), f'--dir={folder}'], check=True,
                       stdout=subprocess.DEVNULL)
        hashes, features = [], []
        for index in range(len(values)):
            data = (folder / f'{index:04d}.txt').read_bytes()
            hashes.append(hashlib.sha256(data).hexdigest())
            if problem == 'ahc024':
                features.append(ahc024_features(data.decode()))
        digest = hashlib.sha256(''.join(hashes).encode()).hexdigest()
        entry['suites'][name] = dict(seeds=values if name == 'search' else None, cases=len(values),
                                     inputs_sha256=hashes, suite_sha256=digest,
                                     features=features or None)
    document = json.loads(Path(out_manifest).read_text()) if Path(out_manifest).is_file() else dict(
        version=VERSION, problems={})
    document['problems'][problem] = dict(document['problems'].get(problem, {}), **entry)
    Path(out_manifest).write_text(json.dumps(document, indent=1) + '\n')
    return document


# ---------------------------------------------------------------- aggregate + feedback
def quantiles(values, points=(0, 10, 25, 50, 75, 90, 100)):
    ordered = sorted(values)
    out = {}
    for p in points:
        k = (len(ordered) - 1) * p / 100
        lo, hi = math.floor(k), math.ceil(k)
        out['min' if p == 0 else 'max' if p == 100 else f'p{p}'] = ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)
    return out


def valid_feedback(problem, rows, info, value):
    """Model-visible aggregates only: no inputs, no seeds, coarse buckets of >= 5 cases."""
    scores = [r['score'] for r in rows]
    mean = sum(scores) / len(scores)
    out = dict(problem=problem, cases=len(rows), mean_score=round(mean, 1),
               quantiles={k: round(v) for k, v in quantiles(scores).items()},
               reference_score=round(reference_per_case(problem), 1), baseline_score=info.get('baseline_score'))
    spec = PROBLEMS[problem]
    out['standing'] = [[name, round(total / spec['cases'], 1)] for name, total in spec['ladder'].items()]
    cpu = [r['cpu_s'] for r in rows]
    q = quantiles(cpu, (50, 90, 100))
    out['runtime'] = dict(p50=round(q['p50'], 2), p90=round(q['p90'], 2), max=round(q['max'], 2),
                          over_1_9=sum(c > 1.9 for c in cpu), limit=value['time_limit_s'],
                          max_wall=round(max(r['wall_s'] for r in rows), 2))
    if problem == 'ahc024':
        out['mean_k'] = round(2501 - mean, 1)
        features = info.get('features')
        baseline = info.get('baseline_cases')
        if features:
            # Rank tertiles (50/50/50 on 150 cases; ties broken by case position), labelled by value range.
            buckets = []
            for f, label in ((0, 'ward-graph edges'), (1, 'border wards')):
                ordered = sorted(rows, key=lambda r: (features[r['case']][f], r['case']))
                third = len(ordered) / 3
                for b, name in enumerate(('low', 'mid', 'high')):
                    members = ordered[round(b * third):round((b + 1) * third)]
                    if len(members) < 5:
                        continue
                    values = [features[r['case']][f] for r in members]
                    k = sum(2501 - r['score'] for r in members) / len(members)
                    bucket = dict(feature=label, bucket=name, range=f'{min(values)}-{max(values)}', cases=len(members),
                                  mean_score=round(sum(r['score'] for r in members) / len(members)), mean_k=round(k))
                    if baseline:
                        kb = sum(2501 - baseline[r['case']] for r in members) / len(members)
                        bucket['k_vs_baseline'] = round(k / kb - 1, 2)
                    buckets.append(bucket)
            out['buckets'] = buckets
        worst = sorted(rows, key=lambda r: (r['score'], r['case']))[:5]
        out['worst'] = [dict(case=r['case'], score=r['score'], k=2501 - r['score'],
                             edges=features[r['case']][0] if features else None,
                             border=features[r['case']][1] if features else None, time_s=round(r['cpu_s'], 2))
                        for r in worst]
    return out


FIX_HINTS = dict(
    compile_error='fix the reported compiler error first; keep one self-contained C++20 file.',
    timeout='stop the search loop by ~1.8 s using std::chrono::steady_clock and leave time to print the map.',
    runtime_error='check array bounds (indices -1 and n at the grid border) and recursion depth.',
    resource_exceeded='keep memory under 1024 MiB per case; avoid storing every candidate map.',
    invalid_output='print exactly n lines of n integers in [0, m]; only the last full map counts.',
    verify_failed='after every recolor re-check connectivity of both affected colors and the adjacency of the touched '
                  'pairs, including color 0 on the grid border.',
)


def failure_feedback(problem, rows, not_run, status, phase, message, value):
    failed = [r for r in rows if r['status'] != 'ok']
    ok = [r for r in rows if r['status'] == 'ok']
    counts = {}
    for r in failed:
        counts[r['status']] = counts.get(r['status'], 0) + 1
    out = dict(problem=problem, status=status, phase=phase, cases=PROBLEMS[problem]['cases'], finished=len(rows),
               not_run=len(not_run), counts=counts, error=message[:360], fix_hint=FIX_HINTS.get(status))
    out['errors'] = [dict(case=r['case'], status=r['status'], msg=r['msg'][:160]) for r in failed[:4]]
    if ok:
        out['valid_mean_score'] = round(sum(r['score'] for r in ok) / len(ok), 1)
        out['valid_cases'] = len(ok)
        cpu = quantiles([r['cpu_s'] for r in ok], (50, 90))
        out['valid_runtime'] = dict(p50=round(cpu['p50'], 2), p90=round(cpu['p90'], 2))
    if status == 'timeout':
        out['timeouts'] = [dict(case=r['case'], cpu_s=round(r['cpu_s'], 2), wall_s=round(r['wall_s'], 2))
                           for r in failed if r['status'] == 'timeout'][:3]
    return out


def grader_digest():
    """Same digest as grading_service.grader_sha256: every tpu/science module but the client-only ones."""
    client = {'grading_transport.py', 'training_env.py', 'feedback.py', 'grading_dedup.py'}
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob('*.py')):
        if path.name not in client:
            digest.update(path.name.encode() + b'\0' + path.read_bytes() + b'\0')
    return digest.hexdigest()


def timed_contract(value, ratio):
    """The contract's per-case limits on a host whose CPU class runs at ``ratio`` x the reference (cpu_class):
    time limit and wall kill scale, the CPU rlimit rounds up to whole seconds. Ratio 1.0 returns ``value``."""
    if ratio == 1.0:
        return value
    return dict(value, time_limit_s=round(value['time_limit_s'] * ratio, 3),
                wall_kill_s=round(value['wall_kill_s'] * ratio, 3),
                cpu_rlimit_s=-(-round(value['cpu_rlimit_s'] * ratio * 1000) // 1000))


def evaluate(source, *, toolchain, work, value=None, suite_name='search', cpus=None, cache=None, replica=None,
             census=False, source_cap=True, physical=False, timing=None):
    """Grade one candidate. Returns the training_env result dict with ``metrics['contract']`` (v4 JSON).

    Calibration only: ``census`` runs every case even after a failure and ``source_cap=False`` admits
    published programs longer than the prompt's cap. Time, memory and sandbox limits are unchanged.

    ``physical``: ``cpus`` came from the core pool's physical admission, one thread per physical core whose
    hyperthread siblings the pool holds idle, so each CPU is a whole core. Otherwise (direct runs) only cores wholly
    inside ``cpus`` are used, one thread each, siblings idle inside the box. Either way a case owns a physical core
    on SMT hosts (v5p Xeon 8481C, v6e EPYC 9B14) and SMT-free hosts alike.
    ``timing`` (default: this host, tpu.science.cpu_class): the time limit, wall kill and CPU rlimit are the
    contract's times the host class's ratio; the grade records class, ratio and effective limits.
    """
    from .rewards import invalid, valid
    value = validate(value or contract())
    problem = value['problem']
    if suite_name not in SUITES:
        raise ValueError(f'unknown suite {suite_name!r}')
    started = time.monotonic()
    work = Path(work)
    work.mkdir(parents=True, exist_ok=False)
    toolchain = Path(toolchain).resolve()
    cpus = sorted(cpus or os.sched_getaffinity(0))
    cores = [(c, {c}) for c in cpus] if physical else physical_cores(cpus)
    if len(cores) < 2:
        raise AHCInfrastructureError('an AHC grade needs a coordinator core and at least one case core')
    coordinator, slot_cores = cores[0], cores[1:value['slots'] + 1]
    smt = any(len(_siblings(c)) > 1 for c, _ in cores)
    if timing is None:
        from .cpu_class import host_timing
        timing = host_timing()
    ratio = float(timing['time_ratio'])
    run_value = timed_contract(value, ratio)
    os.sched_setaffinity(0, coordinator[1])
    tool = toolchain / 'problems' / problem
    info = manifest()['problems'][problem]
    toolchain_digest = toolchain_sha256(toolchain)
    cases, suite_digest = suite(problem, suite_name, toolchain)
    suite_info = info['suites'][suite_name]
    feature_info = dict(features=suite_info.get('features'), baseline_score=info.get('baseline', {}).get('mean_score'),
                        baseline_cases=info.get('baseline', {}).get('cases') if suite_name == 'search' else None)
    # A grade at a non-reference time ratio is a different grade (its effective limits differ).
    key = grade_key(source, toolchain_digest, value if ratio == 1.0 else dict(value, host_time_ratio=ratio),
                    suite_name, suite_digest, replica)
    record = dict(versions=dict(grader=grader_digest(), contract=VERSION, suite=suite_name, suite_sha256=suite_digest,
                                toolchain=toolchain_digest, tester_sha256=info['tester_sha256']),
                  cache=dict(key=key, replica=replica, compile_hit=False),
                  log_only=dict(source_sha256=hashlib.sha256(source.encode()).hexdigest(), smt_host=smt,
                                admission='physical' if physical else 'whole-cores',
                                coordinator_cpu=coordinator[0], case_cpus=[c for c, _ in slot_cores], **timing,
                                contract_time_limit_s=value['time_limit_s']))
    resources_block = dict(slots_leased=len(slot_cores), limits=dict(case_s=run_value['time_limit_s'],
                           wall_kill_s=run_value['wall_kill_s'], mem_mib=value['memory_mib'], tle_policy=value['tle_policy']))
    rows, not_run, events = [], [], {}
    compile_s = None
    try:
        problem_, stats = static_check(source, value if source_cap else dict(value, source_chars=10 ** 7))
        record['log_only'].update(stats)
        if problem_:
            raise CandidateFailure('invalid_output' if problem_[0] == 'source_cap' else 'compile_error', 'static',
                                   problem_[1], kind=problem_[0])
        binary, compile_s, hit = compile_source(source, toolchain=toolchain, work=work, value=value,
                                                cache=cache or work / 'compile-cache', cpus=coordinator[1])
        record['cache']['compile_hit'] = hit
        rows, not_run, events = run_cases(binary, cases, tester=tool / 'tester', launcher=toolchain / 'bin/ahc_run',
                                          slots=[c for c, _ in slot_cores],
                                          value=run_value, work=work / 'cases', stop_on_failure=False if census else None)
        failed = [r for r in rows if r['status'] != 'ok']
        if failed or not_run:
            first = min(failed, key=lambda r: (FAILURE_ORDER.index(r['status']), r['case'])) if failed else None
            status = first['status'] if first else 'infra_error'
            phase = 'verify' if status in ('invalid_output', 'verify_failed') else 'run'
            n = sum(r['status'] == status for r in failed)
            raise CandidateFailure(status, phase, f'{n}/{len(cases)} cases {status}; first: case #{first["case"]}: '
                                                  f'{first["msg"]}' if first else 'cases did not run')
        if [r['case'] for r in rows] != [i for i, _ in cases]:
            raise AHCInfrastructureError('incomplete verified case set')
        mean = sum(r['score'] for r in rows) / len(rows)
        score = ahc_reward(problem, mean)
        feedback = valid_feedback(problem, rows, feature_info, run_value)
        status, phase, error = 'ok', 'aggregate', None
        msg = f'all {len(rows)} cases valid; mean score/case {mean:.1f}'
        result = valid(score, {})
        score_value = mean
    except CandidateFailure as exc:
        status, phase, error = exc.status, exc.phase, dict(kind=exc.extra.get('kind', exc.status),
                                                           where=exc.phase, excerpt=exc.message[:360])
        feedback = failure_feedback(problem, rows, not_run, exc.status, exc.phase, exc.message, run_value)
        msg = f'{exc.status}: {exc.message}'[:600]
        result = invalid(msg, phase=exc.phase)
        score_value = None
    cpu_total = sum(r['cpu_s'] for r in rows)
    resources_block.update(wall_s=round(time.monotonic() - started, 2), cpu_s=round(cpu_total, 1),
                           core_s=round(sum(r['wall_s'] for r in rows) * value['threads_per_core'], 1),
                           peak_mem_mib=max((r['rss_mib'] for r in rows), default=None),
                           compile_s=round(compile_s, 2) if compile_s is not None else None)
    record['log_only'].update(cases=rows, not_run=not_run, **events)
    contract_json = dict(reward=result['reward'], status=status, phase=phase, score=score_value,
                         baseline=feature_info['baseline_score'], reference=round(reference_per_case(problem), 3),
                         msg=msg, feedback=dict(feedback, resources=dict(
                             wall_s=resources_block['wall_s'], slots=len(slot_cores),
                             rounds=-(-len(cases) // len(slot_cores)), cpu_s=resources_block['cpu_s'],
                             peak_mib=resources_block['peak_mem_mib'], mem_limit_mib=value['memory_mib'],
                             compile_s=resources_block['compile_s'])),
                         resources=resources_block, error=error, **record)
    result['metrics'].update(contract=contract_json, ahc_problem=problem, ahc_suite=suite_name, ahc_status=status,
                             ahc_mean_score=score_value, ahc_cases=len(rows), ahc_wall_overruns=events.get('wall_overruns', 0),
                             ahc_compile_seconds=resources_block['compile_s'], resource_contract=value,
                             total_seconds=resources_block['wall_s'])
    (work / 'verdict.json').write_text(json.dumps(result, indent=1) + '\n')
    return result


def _signame(number):
    try:
        return signal.Signals(number).name
    except ValueError:
        return str(number)


def _siblings(cpu):
    try:
        from .core_pool import _parse_cpus
        return _parse_cpus(Path(f'/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list').read_text())
    except OSError:
        return {cpu}


def _cpulist(text):
    from .core_pool import _parse_cpus
    return sorted(_parse_cpus(text))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    g = sub.add_parser('grade')
    g.add_argument('--toolchain', required=True)
    g.add_argument('--source', required=True)
    g.add_argument('--work', required=True)
    g.add_argument('--problem', default='ahc024')
    g.add_argument('--suite', default='search', choices=SUITES)
    g.add_argument('--cpus', help='CPU list, e.g. 0-8 (first core = coordinator)')
    g.add_argument('--slots', type=int)
    g.add_argument('--tle-policy', choices=('cpu', 'max'), default='cpu')
    g.add_argument('--cache')
    g.add_argument('--replica')
    g.add_argument('--keep-going', action='store_true', help='run every case even after a failure (calibration)')
    g.add_argument('--no-source-cap', action='store_true', help='admit long published programs (calibration)')
    b = sub.add_parser('build-suites')
    b.add_argument('--toolchain', required=True)
    b.add_argument('--problem', default='ahc024')
    b.add_argument('--private-seeds', required=True)
    b.add_argument('--manifest', default=str(Path(__file__).parent / 'manifests' / 'ahc-v1.json'))
    args = parser.parse_args(argv)
    if args.command == 'build-suites':
        build_suites(args.problem, args.toolchain, args.private_seeds, args.manifest)
        return
    cpus = _cpulist(args.cpus) if args.cpus else sorted(os.sched_getaffinity(0))
    slots = args.slots or len(physical_cores(cpus)) - 1
    value = contract(args.problem, slots=slots, tle_policy=args.tle_policy)
    result = evaluate(Path(args.source).read_text(), toolchain=args.toolchain, work=args.work, value=value,
                      suite_name=args.suite, cpus=cpus, cache=args.cache, replica=args.replica,
                      census=args.keep_going, source_cap=not args.no_source_cap)
    c = result['metrics']['contract']
    print(json.dumps(dict(status=c['status'], reward=c['reward'], score=c['score'], msg=c['msg'],
                          wall_s=c['resources']['wall_s'], cpu_s=c['resources']['cpu_s'],
                          overruns=result['metrics']['ahc_wall_overruns'])))


if __name__ == '__main__':
    main()
