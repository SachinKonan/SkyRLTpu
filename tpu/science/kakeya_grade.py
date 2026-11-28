"""Kakeya-128 candidate grading as a Ray task (grading family ``kakeya``).

The ``math_grade`` executor shape for a new family: Ray reserves logical resources, the host
core pool admits the grade to its pinned CPUs and GiB, and a transient systemd unit (or the
no-sudo ``tpu.science.unit`` supervisor) enforces the CPU set, memory, task count and lifetime
around ``tpu.science.kakeya_runner``. The runner sandboxes the candidate itself (bubblewrap,
no network, nothing writable) and verifies its intercepts in the trusted parent.

Return shape: the runner's result (``status``, ``phase``, ``result``, ``error``, ``error_kind``,
``stdout``, ``verify``, ``metrics``). Candidate failures are statuses with a null result;
infrastructure failures raise ``GradingInfrastructureFailure`` so the transport retries elsewhere.
"""
import json
import os
from pathlib import Path
import pwd
import shutil
import socket
import subprocess
import sys
import time
import uuid

import ray

from . import core_pool

# Fable B3: a Kakeya slot is one physical core with its SMT sibling idle.
PHYSICAL_CORES = True
from . import unit as supervisor
from .math_grade import STARTED_MARKER, GradingInfrastructureFailure, default_root

FAMILY = 'kakeya'
CONTRACT = 'kakeya-v1'
# Unit lifetime past the candidate's budget: interpreter start, the exact recheck and the tables.
VERIFY_SECONDS = 60
UNIT_MARGIN_SECONDS = 15


def unit_seconds(eval_timeout, verify_seconds=VERIFY_SECONDS):
    return int(eval_timeout) + int(verify_seconds) + UNIT_MARGIN_SECONDS


def unit_command(unit, root, request_path, result_path, cpus, memory_gib, seconds, owner_pid, owner_start):
    from .cgroup_limits import runtime_owner_properties
    user = pwd.getpwuid(os.getuid()).pw_name
    return ['sudo', '-n', 'systemd-run', '--unit=' + unit, '--uid=' + user, '--gid=' + str(os.getgid()),
            '--wait', '--collect', '--pipe', '--quiet', *runtime_owner_properties(),
            '--property=MemoryMax=' + str(memory_gib) + 'G', '--property=MemorySwapMax=0',
            '--property=CPUQuota=' + str(100 * len(cpus)) + '%', '--property=AllowedCPUs=' + ','.join(map(str, cpus)),
            '--property=TasksMax=64', '--property=RuntimeMaxSec=' + str(seconds),
            '--property=KillMode=control-group', '--property=TimeoutStopSec=2', '--property=OOMPolicy=stop',
            '--property=PrivateTmp=yes', '--working-directory=' + str(root),
            sys.executable, '-m', 'tpu.science.kakeya_runner', '--request', str(request_path),
            '--result', str(result_path), '--owner-pid', str(owner_pid), '--owner-start', owner_start]


def admit(family, deadline_seconds):
    """(cpus, lease) from the host core pool; a host without one cannot grade this family."""
    try:
        # One Kakeya grade = family['cpus'] whole physical cores, hyperthread siblings left idle (no co-runner on
        # the core changes how much search fits in the budget). Without SMT this is the plain pool admission.
        cpus, lease = core_pool.acquire(family['cpus'], family['memory_gib'], deadline_seconds=deadline_seconds,
                                        physical=PHYSICAL_CORES)
    except ValueError as exc:
        raise GradingInfrastructureFailure(f'grade does not fit this host core pool: {exc}') from exc
    except core_pool.PoolUnavailable as exc:
        raise GradingInfrastructureFailure(f'kakeya grading needs the host core pool: {exc}') from exc
    except TimeoutError as exc:
        raise GradingInfrastructureFailure(f'admission timed out: {exc}') from exc
    return cpus, lease


def grade_kakeya_admitted(spec, families, root=None):
    """Run one prepared Kakeya candidate (preamble already prepended) under the family's limits."""
    from .worker import process_identity
    root = Path(root) if root else default_root()
    family = dict(families[FAMILY])
    memory_max = int(family.get('memory_max_gib', family['memory_gib']))
    systemd = bool(spec.get('systemd', True))
    contract_timeout = int(spec['eval_timeout_seconds'])
    # The candidate's budget on this host: the contract's (300 s by default) times the host CPU class's ratio
    # (tpu.science.cpu_class; 1.0 on the EPYC 9B14 reference and until calibration sets the Xeon 8481C one).
    from .cpu_class import host_timing
    timing = spec.get('timing') or host_timing()
    eval_timeout = max(1, round(contract_timeout * float(timing['time_ratio'])))
    verify_seconds = int(spec.get('verify_timeout_seconds') or VERIFY_SECONDS)
    queued = time.monotonic()
    cpus, lease = admit(family, int(spec.get('admission_timeout_s') or contract_timeout))
    waited = time.monotonic() - queued
    with lease:
        job_id = uuid.uuid4().hex
        unit = 'kakeya-grade-' + job_id
        folder = root / '.science/kakeya-jobs' / job_id
        folder.mkdir(parents=True)
        request = dict(program_code=spec['program_code'], function_name=spec['function_name'], cpus=cpus,
                       eval_timeout_seconds=eval_timeout, verify_timeout_seconds=verify_seconds,
                       verify_exact=bool(spec.get('verify_exact', True)),
                       stdout_limit_bytes=int(spec.get('stdout_limit_bytes') or 16384),
                       memory_gib=memory_max, systemd=systemd)
        request_path, result_path = folder / 'request.json', folder / 'result.json'
        request_path.write_text(json.dumps(request))
        seconds = unit_seconds(eval_timeout, verify_seconds)
        owner = process_identity(os.getpid())
        runner = [sys.executable, '-m', 'tpu.science.kakeya_runner', '--request', str(request_path),
                  '--result', str(result_path), '--owner-pid', str(os.getpid()), '--owner-start', owner]
        env = None
        no_sudo = systemd and supervisor.mode() == 'bwrap'
        if no_sudo:
            env = supervisor.environment()
            command = supervisor.command(runner, cpus=cpus, memory_gib=memory_max, seconds=seconds,
                                         tasks_max=64, private_tmp=True)
        elif systemd:
            command = unit_command(unit, root, request_path, result_path, cpus, memory_max, seconds,
                                   os.getpid(), owner)
        else:
            command = runner
        started = time.monotonic()
        try:
            with (folder / 'worker.log').open('wb') as log:
                proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=str(root), env=env)
                try:
                    code = proc.wait(timeout=seconds + 20)
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                        proc.wait(timeout=5)
        finally:
            if systemd and not no_sudo:
                subprocess.run(['sudo', '-n', 'systemctl', 'stop', unit], stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, timeout=10)
        log_tail = (folder / 'worker.log').read_text(errors='replace')[-4000:]
        if not (folder / STARTED_MARKER).is_file():
            raise GradingInfrastructureFailure(f'kakeya unit exited {code} before the candidate started: {log_tail[-800:]}')
        if result_path.is_file():
            result = json.loads(result_path.read_text())
        elif code and 'Traceback (most recent call last)' in log_tail:
            # The trusted runner crashed (its own exception, not a unit limit): infrastructure, retried elsewhere.
            raise GradingInfrastructureFailure(f'kakeya runner crashed (exit {code}): {log_tail[-800:]}')
        elif code:
            # The unit died after the candidate started: its memory or lifetime limit (OOMPolicy=stop
            # takes the runner with it). The candidate caused it, so it is a grade, not a retry.
            result = dict(status='resource_exceeded', phase='run', result=None, error_kind='UnitLimit',
                          error=f'grading unit stopped (exit {code}): memory above {memory_max} GiB or the '
                                f'{seconds} s unit lifetime', stdout='', verify=None,
                          metrics=dict(exit_class='unit_limit', candidate_seconds=time.monotonic() - started))
        else:
            raise GradingInfrastructureFailure('kakeya unit finished without a result file')
        if result.get('status') == 'infra_error':
            raise GradingInfrastructureFailure(f"kakeya validator failure: {result.get('error')}")
        metrics = result.setdefault('metrics', {})
        metrics.update(admission_wait_seconds=waited, task_envelope_seconds=time.monotonic() - started,
                       hard_cpus=cpus, hard_memory_gib=memory_max, reserved_memory_gib=family['memory_gib'],
                       job_id=job_id, unit=unit if systemd else None, host=socket.gethostname(),
                       admission=core_pool.VERSION, grading_slots_per_host=family['slots_per_host'],
                       contract=CONTRACT, ray_executor=True, contract_eval_timeout_seconds=contract_timeout,
                       eval_timeout_seconds=eval_timeout, admission_mode='physical' if PHYSICAL_CORES else 'threads',
                       admission_load=getattr(lease, 'admission', None),
                       **{k: timing[k] for k in ('cpu_class', 'cpu_model', 'time_ratio')})
        if ray.is_initialized():
            try:
                metrics['ray_node_id'] = ray.get_runtime_context().get_node_id()
            except Exception:
                pass
        (folder / 'verdict.json').write_text(json.dumps(result, allow_nan=False))
        # Keep the verdict and the unit log; the program, stdout (up to 16 MiB) and request are in the
        # client's trajectory row. math-jobs folders were a top inode user on grading hosts.
        shutil.rmtree(folder / 'candidate', ignore_errors=True)
        for name in ('request.json', 'result.json'):
            (folder / name).unlink(missing_ok=True)
        return result


grade_kakeya = ray.remote(num_cpus=1, memory=2 * 1024 ** 3, max_retries=0)(grade_kakeya_admitted)
