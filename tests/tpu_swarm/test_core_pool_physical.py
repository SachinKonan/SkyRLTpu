"""Physical-core admission (Fable B3): a Kakeya slot is ONE physical core with its SMT sibling left idle.

Synthetic topologies as on the hardware: v5p Xeon 8481C, 104 cores / 208 threads, sibling of n is n + 104, two
NUMA nodes (0-51,104-155 | 52-103,156-207); v6e EPYC 9B14, 90 cores / 180 threads, sibling n + 90."""
import pytest

from tpu.science import core_pool
from tpu.swarm.ray_train.config import Config, PHYSICAL_CORE_FAMILIES

V5P_NODES = ('0-51,104-155', '52-103,156-207')
V6E_NODES = ('0-44,90-134', '45-89,135-179')


def topology(tmp_path, cores, nodes):
    node_root, cpu_root = tmp_path / 'node', tmp_path / 'cpu'
    for index, cpus in enumerate(nodes):
        (node_root / f'node{index}').mkdir(parents=True)
        (node_root / f'node{index}' / 'cpulist').write_text(cpus)
    for cpu in range(2 * cores):
        folder = cpu_root / f'cpu{cpu}' / 'topology'
        folder.mkdir(parents=True)
        first = cpu % cores
        folder.joinpath('thread_siblings_list').write_text(f'{first},{first + cores}\n')
    return str(node_root), str(cpu_root)


def install(tmp_path, cores=104, nodes=V5P_NODES, service=24, memory=400):
    node_root, cpu_root = topology(tmp_path, cores, nodes)
    root = tmp_path / 'locks'
    document = core_pool.install(service, memory, root=root, affinity=set(range(2 * cores)), topology_root=node_root)
    return root, document, cpu_root


@pytest.mark.parametrize('cores,nodes', [(104, V5P_NODES), (90, V6E_NODES)])
def test_one_physical_core_per_grade_with_its_sibling_idle(tmp_path, cores, nodes):
    root, document, cpu_root = install(tmp_path, cores, nodes)
    capacity = core_pool.physical_capacity(document, cpu_root)
    assert capacity == cores - 24          # the 24 service threads sit on 24 distinct cores; those cores are out
    held, pinned = [], set()
    while (grant := core_pool.try_acquire(1, 1, root=root, physical=True, cpu_root=cpu_root)) is not None:
        cpus, lease = grant
        held.append(lease)
        (cpu,) = cpus
        sibling = cpu + cores
        assert cpu < cores and sibling in document['grading']       # pinned to the core's first thread
        assert cpu not in pinned
        pinned.add(cpu)
    assert len(held) == capacity
    # Every sibling of a pinned core is locked: no grade of any family can start on it.
    for cpu in pinned:
        for thread in (cpu, cpu + cores):
            with pytest.raises(BlockingIOError):
                core_pool._lock(root / f'{core_pool.VERSION}-cpu-{thread}.lock', core_pool.fcntl.LOCK_EX).close()
    # Plain (hyperthread) admission finds nothing left either: only service-shared cores' grading threads remain,
    # i.e. exactly 24 single threads, whose siblings are service CPUs.
    leftovers = set(document['grading']) - {c for c in pinned} - {c + cores for c in pinned}
    assert len(leftovers) == 24 and all((c % cores) in {s % cores for s in document['service']} for c in leftovers)
    for lease in held:
        lease.close()


def test_v5p_physical_box_stays_in_one_numa_node(tmp_path):
    root, document, cpu_root = install(tmp_path)
    nodes = {int(c): n for c, n in document['nodes'].items()}
    cpus, lease = core_pool.try_acquire(8, 8, root=root, physical=True, cpu_root=cpu_root)
    assert len(cpus) == 8 and len({nodes[c] for c in cpus}) == 1
    assert all(c < 104 for c in cpus)
    lease.close()


def test_a_busy_sibling_blocks_the_core(tmp_path):
    root, document, cpu_root = install(tmp_path, service=24)
    # A logical (math-style) grade on one thread makes that whole core unavailable to physical admission.
    math_cpus, math_lease = core_pool.try_acquire(1, 1, root=root)
    (taken,) = math_cpus
    before = core_pool.physical_capacity(document, cpu_root)
    grants = []
    while (grant := core_pool.try_acquire(1, 1, root=root, physical=True, cpu_root=cpu_root)) is not None:
        grants.append(grant)
    core = taken % 104
    assert all(c[0][0] != core for c in grants) and len(grants) == before - 1
    for _, lease in grants:
        lease.close()
    math_lease.close()


def test_without_smt_physical_equals_plain(tmp_path):
    root = tmp_path / 'locks'
    document = core_pool.install(24, 64, root=root, affinity=set(range(64)), topology_root=str(tmp_path / 'none'))
    cpu_root = str(tmp_path / 'no-cpu-topology')
    assert core_pool.physical_capacity(document, cpu_root) == 40
    assert core_pool.threads_per_core(range(64), cpu_root) == 1
    cpus, lease = core_pool.try_acquire(1, 1, root=root, physical=True, cpu_root=cpu_root)
    assert len(cpus) == 1
    lease.close()


def test_kakeya_grades_use_physical_admission():
    from tpu.science import kakeya_grade
    assert kakeya_grade.PHYSICAL_CORES is True and 'kakeya' in PHYSICAL_CORE_FAMILIES


def host_sized_kakeya(tmp_path, service_cpus):
    from test_newenvs_farm_grading import grading_only
    return grading_only(tmp_path, {'kakeya': {'slots_per_host': 0, 'cpus': 1, 'memory_gib': 2, 'memory_max_gib': 4}},
                        service_cpus=service_cpus, service_memory_gib=64)


@pytest.mark.parametrize('cpus,threads,service,slots', [
    (208, 2, 24, 80),    # v5p: 104 cores - 24 service-shared cores
    (180, 2, 24, 66),    # v6e: 90 cores - 24
    (180, 1, 24, 156),   # no SMT: every pool CPU is a core
])
def test_host_sized_kakeya_counts_physical_cores(tmp_path, cpus, threads, service, slots):
    cfg = host_sized_kakeya(tmp_path, service)
    sized = cfg.for_host(cpus, 1024 * 1024 ** 3, threads_per_core=threads)
    assert sized.grading_families['kakeya']['slots_per_host'] == slots


def test_threads_per_core_reads_the_topology(tmp_path):
    _, cpu_root = topology(tmp_path, 104, V5P_NODES)
    assert core_pool.threads_per_core(range(208), cpu_root) == 2
