"""AHC grading as one Ray task per candidate on a grading host (farm or trainer).

The task takes one box (``program_cpus`` pinned cores, ``program_memory_gib`` GiB) from the host's
core pool, then runs ``tpu.science.worker`` in a transient systemd unit with exactly that CPU set
and memory (or the no-sudo ``tpu.science.unit`` supervisor with the same numbers). Inside the box
``tpu.science.ahc`` compiles once (host-local cache) and fans the suite's cases out over the box's
cores. Candidates never run in Ray.

Failure classes: a candidate failure is a reward-0 result; ``AHCInfrastructureError`` (sandbox,
toolchain or suite mismatch, worker lost) raises, so the transport regrades elsewhere.
"""
import json
import os
from pathlib import Path
import pwd
import subprocess
import time
import uuid

import ray

from .ahc_resources import TOOLCHAIN_DIR, AHCInfrastructureError, SEARCH_SUITES, SUITES, validate


def prepared(root):
    root = Path(root)
    return (root / '.science/ahc-ready.json').is_file() and (root / '.science/venv/bin/python').exists()


@ray.remote(num_cpus=1, memory=1024 ** 3, max_retries=0)
def grade_ahc(source, root, *, resource_contract, suite='search', replica=None, admission_timeout_s=2400):
    """One AHC candidate: compile once, every case of ``suite`` on this host. Returns the result dict."""
    validate(resource_contract)
    if suite not in SUITES:
        raise ValueError(f'unknown AHC suite {suite!r}')
    root = Path(root).resolve()
    if not prepared(root):
        raise AHCInfrastructureError('AHC toolchain not prepared on this host')
    from . import core_pool
    queued = time.monotonic()
    from .ahc_resources import box_cores
    # One physical core per case (and for the coordinator), its hyperthread sibling locked idle: on v5p and v6e
    # alike, so no co-runner on a case's core changes how much search fits in the time limit.
    cpus, lease = core_pool.acquire(box_cores(resource_contract), resource_contract['program_memory_gib'],
                                    deadline_seconds=admission_timeout_s, physical=True, single_node=True)
    waited = time.monotonic() - queued
    with lease:
        result = _grade_admitted(source, root, cpus, resource_contract, suite, replica)
    result['metrics'].update(admission_wait_seconds=waited, admission=core_pool.VERSION,
                             admission_load=getattr(lease, 'admission', None))
    return result


def _grade_admitted(source, root, cpus, resource_contract, suite, replica):
    from .cgroup_limits import runtime_owner_properties
    from .worker import process_identity
    from . import unit as supervisor
    jobs = root / '.science/ahc-jobs'
    jobs.mkdir(parents=True, exist_ok=True)
    job_id = uuid.uuid4().hex
    folder = jobs / job_id
    folder.mkdir()
    (folder / 'Main.cpp').write_text(source)
    (folder / 'request.json').write_text(json.dumps(dict(
        task='ahc', source=str(folder / 'Main.cpp'), work=str(folder / 'evaluation'), root=str(root),
        resource_contract=resource_contract, suite=suite, replica=replica, cpus=list(cpus), physical=True,
        cache=str(root / '.science/ahc-compile-cache'))))
    seconds = resource_contract['outer_seconds']
    memory_gib = resource_contract['program_memory_gib']
    if not set(cpus) <= os.sched_getaffinity(0):
        raise RuntimeError('AHC grading CPU set unavailable')
    unit = 'science-ahc-' + job_id
    user = pwd.getpwuid(os.getuid()).pw_name
    worker = [str(root / '.science/venv/bin/python'), '-m', 'tpu.science.worker',
              '--request', str(folder / 'request.json'), '--result', str(folder / 'result.json'),
              '--owner-pid', str(os.getpid()), '--owner-start', process_identity(os.getpid())]
    command = ['sudo', '-n', 'systemd-run', '--unit=' + unit, '--uid=' + user, '--gid=' + str(os.getgid()),
               '--wait', '--collect', '--pipe', '--quiet', *runtime_owner_properties(),
               f'--property=MemoryMax={memory_gib}G', '--property=MemorySwapMax=0',
               f'--property=CPUQuota={100 * len(cpus)}%', '--property=AllowedCPUs=' + ','.join(map(str, cpus)),
               '--property=TasksMax=2048', f'--property=RuntimeMaxSec={seconds}', '--property=KillMode=control-group',
               '--property=TimeoutStopSec=2', '--property=OOMPolicy=stop', '--working-directory=' + str(root), *worker]
    no_sudo, env = supervisor.mode() == 'bwrap', None
    if no_sudo:
        command, env = supervisor.command(worker, cpus=cpus, memory_gib=memory_gib, seconds=seconds,
                                          tasks_max=2048), supervisor.environment()
    started = time.monotonic()
    try:
        with (folder / 'worker.log').open('wb') as log:
            proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                    **(dict(cwd=str(root), env=env) if no_sudo else {}))
            try:
                code = proc.wait(timeout=seconds + 20)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=5)
        if code or not (folder / 'result.json').is_file():
            detail = (folder / 'worker.log').read_text(errors='replace')[-2000:]
            if 'oom-kill' in detail or '"reason": "memory limit' in detail:
                # The box holds every slot's 1 GiB, so only a case over its own limit can exhaust it.
                from .rewards import invalid
                result = invalid(f'resource_exceeded: the candidate exhausted its {memory_gib} GiB box', phase='run')
                result['metrics'].update(ahc_status='resource_exceeded', worker_log=detail)
            else:
                raise AHCInfrastructureError(f'AHC worker exited {code} without a verdict: {detail[-800:]}')
        else:
            result = json.loads((folder / 'result.json').read_text())
        if result.get('failure_class') == 'infrastructure':
            raise AHCInfrastructureError(result.get('msg', 'AHC infrastructure failure'))
    finally:
        if not no_sudo:
            subprocess.run(['sudo', '-n', 'systemctl', 'stop', unit], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=10)
        _cleanup(folder)
    result['metrics'].update(ray_node_id=ray.get_runtime_context().get_node_id(),
                             host=__import__('socket').gethostname(), job_id=job_id, task='ahc', ray_executor=True,
                             task_envelope_seconds=time.monotonic() - started, hard_memory_gib=memory_gib,
                             hard_cpus=list(cpus), artifact_directory=str(folder))
    (folder / 'verdict.json').write_text(json.dumps(result, allow_nan=False, indent=1) + '\n')
    return result


def _cleanup(folder):
    """Keep source, logs and the verdict; drop per-case outputs (150 small maps) and the build tree."""
    import shutil
    evaluation = Path(folder) / 'evaluation'
    for name in ('cases', 'build'):
        path = evaluation / name
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path, ignore_errors=True)


def search_suite_only(suite):
    """Model-visible grading uses only the search suite; holdout and private are finalist-only."""
    return suite in SEARCH_SUITES
