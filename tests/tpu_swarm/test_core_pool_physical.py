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


# ------------------------------------------------------------------ AHC boxes: physical cores, one NUMA node
def test_v6e_holds_one_64_slot_ahc_box_in_its_single_node(tmp_path):
    root, document, cpu_root = install(tmp_path, cores=90, nodes=('0-179',))
    assert core_pool.physical_cores_per_node(document, cpu_root) == {0: 66}
    cpus, lease = core_pool.try_acquire(65, 68, root=root, physical=True, cpu_root=cpu_root, single_node=True)
    assert len(cpus) == 65 and all(c < 90 for c in cpus)
    assert core_pool.try_acquire(65, 68, root=root, physical=True, cpu_root=cpu_root, single_node=True) is None
    lease.close()


def test_v5p_ahc_boxes_stay_in_one_numa_node(tmp_path):
    root, document, cpu_root = install(tmp_path)          # v5p: 2 nodes x (52 - 12 service) = 40 whole cores each
    assert core_pool.physical_cores_per_node(document, cpu_root) == {0: 40, 1: 40}
    with pytest.raises(ValueError, match='single-NUMA-node'):
        core_pool.try_acquire(65, 68, root=root, physical=True, cpu_root=cpu_root, single_node=True)
    nodes = {int(c): n for c, n in document['nodes'].items()}
    boxes = [core_pool.try_acquire(33, 36, root=root, physical=True, cpu_root=cpu_root, single_node=True)
             for _ in range(2)]
    assert all(box is not None for box in boxes)
    assert sorted(len({nodes[c] for c in cpus}) for cpus, _ in boxes) == [1, 1]
    assert {nodes[boxes[0][0][0]], nodes[boxes[1][0][0]]} == {0, 1}
    assert core_pool.try_acquire(33, 36, root=root, physical=True, cpu_root=cpu_root, single_node=True) is None
    for _, lease in boxes:
        lease.close()


def test_ahc_books_both_threads_in_ray_and_admits_physically():
    from tpu.science import ahc_resources as res
    value = res.contract(slots=64)
    assert res.box_cores(value) == 65
    assert res.ray_options(value)['num_cpus'] == 65 * core_pool.RAY_CPUS_PER_CORE == 130
    source = open(core_pool.__file__.replace('core_pool.py', 'ahc_ray.py')).read()
    assert 'physical=True, single_node=True' in source
    assert 'ahc' in PHYSICAL_CORE_FAMILIES


def test_grading_dispatch_books_kakeya_as_physical_cores():
    from pathlib import Path
    root = Path(core_pool.__file__).resolve().parents[2]
    for path in ('tpu/swarm/ray_train/grading_service.py', 'tpu/science/grading_transport.py'):
        text = (root / path).read_text()
        assert "grade_kakeya.options(num_cpus=family['cpus'], " not in text
        assert "grade_kakeya.options(num_cpus=family['cpus'] * RAY_CPUS_PER_CORE, " in text


# ------------------------------------------------------------------ per-CPU-class time ratio
def cpuinfo(tmp_path, model):
    path = tmp_path / f'cpuinfo-{len(model)}'
    path.write_text(f'processor\t: 0\nvendor_id\t: x\nmodel name\t: {model}\nflags\t\t: fpu\n')
    return str(path)


def test_cpu_classes_and_ratios(tmp_path, monkeypatch):
    from tpu.science import cpu_class
    v6e = cpuinfo(tmp_path, 'AMD EPYC 9B14 96-Core Processor')
    v5p = cpuinfo(tmp_path, 'Intel(R) Xeon(R) Platinum 8481C CPU @ 2.70GHz')
    assert cpu_class.cpu_class(cpuinfo=v6e) == 'epyc-9b14' and cpu_class.cpu_class(cpuinfo=v5p) == 'xeon-8481c'
    assert cpu_class.cpu_class(cpuinfo=cpuinfo(tmp_path, 'Something Else')) == 'unknown'
    assert cpu_class.time_ratio('epyc-9b14', environ={}) == 1.0
    assert cpu_class.time_ratio('xeon-8481c', environ={}) == 1.0           # until calibration lands
    assert cpu_class.time_ratio('xeon-8481c', environ={'SCIENCE_TIME_RATIO_XEON_8481C': '1.15'}) == 1.15
    monkeypatch.setitem(cpu_class.TIME_RATIOS, 'xeon-8481c', 1.2)
    assert cpu_class.time_ratio('xeon-8481c', environ={}) == 1.2
    with pytest.raises(ValueError):
        cpu_class.time_ratio('xeon-8481c', environ={'SCIENCE_TIME_RATIO_XEON_8481C': '9'})


def test_ahc_limits_scale_with_the_host_ratio():
    from tpu.science import ahc, ahc_resources as res
    value = res.contract(slots=64)
    assert ahc.timed_contract(value, 1.0) is value                         # v6e reference: AtCoder's 2.0 s
    slow = ahc.timed_contract(value, 1.25)                                 # e.g. a calibrated v5p ratio
    assert (slow['time_limit_s'], slow['wall_kill_s'], slow['cpu_rlimit_s']) == (2.5, 4.375, 5)
    assert res.validate(value) == value and slow['slots'] == 64


def test_kakeya_budget_scales_with_the_host_ratio():
    src = open(core_pool.__file__.replace('core_pool.py', 'kakeya_grade.py')).read()
    assert "eval_timeout = max(1, round(contract_timeout * float(timing['time_ratio'])))" in src


def test_admission_records_host_load(tmp_path):
    root, document, cpu_root = install(tmp_path)
    first = core_pool.try_acquire(1, 1, root=root, physical=True, cpu_root=cpu_root)
    second = core_pool.try_acquire(1, 1, root=root, physical=True, cpu_root=cpu_root)
    assert first[1].admission == dict(mode='physical', pool_cores=80, busy_cores=0, granted=1)
    assert second[1].admission == dict(mode='physical', pool_cores=80, busy_cores=1, granted=1)
    plain = core_pool.try_acquire(2, 1, root=root)
    assert plain[1].admission['mode'] == 'threads' and plain[1].admission['busy_cpus'] == 4   # 2 cores x 2 threads
    for _, lease in (first, second, plain):
        lease.close()
    for path in ('kakeya_grade.py', 'ahc_ray.py'):
        assert "admission_load=getattr(lease, 'admission', None)" in open(
            core_pool.__file__.replace('core_pool.py', path)).read()
