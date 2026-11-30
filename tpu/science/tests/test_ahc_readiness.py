"""AHC readiness CPUs (prepare_ahc_host.sh) on SMT sysfs fixtures.

v6e EPYC 9B14: 90 cores / 180 threads, sibling of n is n + 90, one NUMA node. v5p Xeon 8481C: 104 cores / 208
threads, sibling n + 104, two NUMA nodes (0-51,104-155 | 52-103,156-207). The 6iuv h00 canary failed because the
readiness took sorted(affinity)[:3] = CPUs 0, 1, 2, whose siblings 90, 91, 92 were outside the slice, and graded with
physical=False, which keeps only whole cores: none were left."""
from pathlib import Path

import pytest

from tpu.science import ahc, ahc_readiness, ahc_resources as res, core_pool

V6E = dict(cores=90, nodes=('0-179',))
V5P = dict(cores=104, nodes=('0-51,104-155', '52-103,156-207'))
PREPARE = Path(ahc.__file__).parent / 'prepare_ahc_host.sh'


def topology(tmp_path, cores, nodes, smt=True):
    node_root, cpu_root = tmp_path / 'node', tmp_path / 'cpu'
    for index, cpus in enumerate(nodes):
        (node_root / f'node{index}').mkdir(parents=True)
        (node_root / f'node{index}' / 'cpulist').write_text(cpus + '\n')
    threads = 2 * cores if smt else cores
    for cpu in range(threads):
        folder = cpu_root / f'cpu{cpu}' / 'topology'
        folder.mkdir(parents=True)
        first = cpu % cores
        folder.joinpath('thread_siblings_list').write_text(f'{first},{first + cores}\n' if smt else f'{cpu}\n')
    return dict(cpu_root=str(cpu_root), topology_root=str(node_root)), set(range(threads))


def node_of(cpu, nodes):
    return next(i for i, text in enumerate(nodes) if cpu in core_pool._parse_cpus(text))


@pytest.mark.parametrize('host', [V6E, V5P], ids=['v6e', 'v5p'])
def test_readiness_gets_three_whole_cores_in_one_node(tmp_path, host):
    roots, affinity = topology(tmp_path, host['cores'], host['nodes'])
    cpus = ahc_readiness.readiness_cpus(affinity=affinity, **roots)
    assert len(cpus) == 3 == ahc_readiness.READINESS_CORES
    siblings = core_pool.thread_siblings(cpus, roots['cpu_root'])
    for cpu in cpus:
        assert cpu < host['cores'] and siblings[cpu] == {cpu, cpu + host['cores']}   # run CPU = the core's first thread
        assert siblings[cpu] <= affinity
    assert len({node_of(c, host['nodes']) for c in cpus}) == 1
    assert len({frozenset(s) for s in siblings.values()}) == 3                          # three distinct cores
    # The old readiness: the first three CPUs of the affinity hold no whole core on either host.
    assert core_pool.physical_cores(sorted(affinity)[:3], roots['cpu_root']) == []


def test_readiness_without_smt(tmp_path):
    roots, affinity = topology(tmp_path, 16, ('0-15',), smt=False)
    cpus = ahc_readiness.readiness_cpus(affinity=affinity, **roots)
    assert cpus == [13, 14, 15]
    # No sysfs topology at all (thread_siblings falls back to {cpu}, one node): still three cores.
    bare = tmp_path / 'bare'
    bare.mkdir()
    assert ahc_readiness.readiness_cpus(affinity={0, 1, 2, 3}, cpu_root=str(bare), topology_root=str(bare)) == [1, 2, 3]


def test_readiness_takes_the_node_that_holds_whole_cores(tmp_path):
    # v5p affinity where node 0 keeps only 2 whole cores (the rest of it lost their siblings): node 1 is used.
    roots, _ = topology(tmp_path, **V5P)
    affinity = {0, 1, 104, 105} | set(range(2, 52)) | set(range(52, 104)) | set(range(156, 208))
    cpus = ahc_readiness.readiness_cpus(affinity=affinity, **roots)
    assert all(52 <= c < 104 for c in cpus)
    with pytest.raises(res.AHCInfrastructureError, match='3 whole physical cores in one NUMA node'):
        ahc_readiness.readiness_cpus(affinity={0, 1, 104, 105, 52, 156}, **roots)


@pytest.mark.parametrize('host', [V6E, V5P], ids=['v6e', 'v5p'])
def test_readiness_cpus_pass_the_graders_core_split(monkeypatch, tmp_path, host):
    """evaluate(physical=True) with the readiness CPUs gets a coordinator + 2 case cores; the old call
    (sorted(affinity)[:3], physical=False) is the 6iuv h00 failure."""
    roots, affinity = topology(tmp_path, host['cores'], host['nodes'])
    monkeypatch.setattr(ahc, 'physical_cores', lambda cpus: core_pool.physical_cores(cpus, roots['cpu_root']))
    monkeypatch.setattr(ahc, '_siblings', lambda c: core_pool.thread_siblings([c], roots['cpu_root'])[c])
    seen = {}

    class Stop(Exception):
        pass

    def stop(cpus):
        seen['coordinator'] = set(cpus)
        raise Stop()
    monkeypatch.setattr(ahc.os, 'sched_setaffinity', lambda pid, cpus: stop(cpus))
    timing = dict(cpu_class='test', cpu_model='test', time_ratio=1.0)
    source = (Path(ahc.__file__).parent / 'prompts/ahc/ahc024_seed_copy.cpp').read_text()
    with pytest.raises(res.AHCInfrastructureError, match='coordinator core'):
        ahc.evaluate(source, toolchain=tmp_path, work=tmp_path / 'old', value=res.contract(slots=2),
                     cpus=sorted(affinity)[:3], timing=timing)
    cpus = ahc_readiness.readiness_cpus(affinity=affinity, **roots)
    with pytest.raises(Stop):
        ahc.evaluate(source, toolchain=tmp_path, work=tmp_path / 'new', value=res.contract(slots=len(cpus) - 1),
                     cpus=cpus, physical=True, timing=timing)
    assert seen['coordinator'] == {cpus[0]}


def test_prepare_script_uses_readiness_cpus_and_physical_admission():
    text = PREPARE.read_text()
    assert 'sched_getaffinity' not in text
    assert 'cpus = ahc_readiness.readiness_cpus()' in text and 'physical=True' in text


def test_calibration_boxes_are_whole_cores(tmp_path):
    roots, affinity = topology(tmp_path, **V6E)
    box = ahc_readiness.box_cpus(48, 3, affinity, **roots)
    assert box == [48, 49, 50, 138, 139, 140]
    assert [run for run, _ in core_pool.physical_cores(box, roots['cpu_root'])] == [48, 49, 50]
    with pytest.raises(res.AHCInfrastructureError):
        ahc_readiness.box_cpus(48, 65, affinity, **roots)          # 2 x 65 boxes no longer fit a 90-core v6e
