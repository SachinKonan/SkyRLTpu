"""ray_cpu._grade_admitted: a worker that could not flush its log (exit 120, e.g. a full disk) is an infrastructure
failure (retried elsewhere), not the candidate's; per-case (parallel-v3) job folders are removed after grading."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tpu.science import ray_cpu


class Proc:
    def __init__(self, code):
        self.code = code

    def wait(self, timeout=None):
        return self.code

    def poll(self):
        return self.code


def grade(tmp_path, code, case=None):
    jobs = tmp_path / 'jobs'
    jobs.mkdir(exist_ok=True)
    ctx = SimpleNamespace(get_node_id=lambda: 'node')
    contract = dict(outer_seconds=480, program_memory_gib=4) if case else None
    with patch.object(ray_cpu.subprocess, 'Popen', return_value=Proc(code)), \
         patch.object(ray_cpu.subprocess, 'run'), \
         patch.object(ray_cpu.os, 'sched_getaffinity', return_value=set(range(128))), \
         patch.object(ray_cpu.ray, 'get_runtime_context', return_value=ctx):
        return ray_cpu._grade_admitted('routing', 'code', tmp_path, jobs, 0, 16, resource_contract=contract,
                                       reserved_cpus=[20] if case else None, case=case), jobs


def test_exit_120_is_infrastructure(tmp_path):
    with pytest.raises(RuntimeError, match='infrastructure failed: CPU task exited 120'):
        grade(tmp_path, 120)


@pytest.mark.parametrize('code', [137, 143, 1])
def test_other_exits_stay_candidate_failures(tmp_path, code):
    result, _ = grade(tmp_path, code)
    assert result['correctness'] == 0 and f'exited {code}' in result['msg']
    assert result.get('failure_class') != 'infrastructure'


def test_per_case_job_folder_is_removed(tmp_path):
    result, jobs = grade(tmp_path, 137, case='9symml_195_heron_fez')
    assert result['correctness'] == 0
    assert list(jobs.iterdir()) == []


def test_whole_suite_job_folder_keeps_its_verdict(tmp_path):
    _, jobs = grade(tmp_path, 137)
    (folder,) = list(jobs.iterdir())
    assert (folder / 'verdict.json').exists()
