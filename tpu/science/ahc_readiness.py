"""Which CPUs the trusted AHC readiness grade and AHC calibration boxes use.

The farm's box admission (``ahc_ray.grade_ahc``) takes whole physical cores from the host core pool
(``core_pool.acquire(physical=True, single_node=True)``): one CPU per core, its SMT siblings held idle, every core
in one NUMA node, then ``ahc.evaluate(physical=True)``. The readiness grade in ``prepare_ahc_host.sh`` runs before
the bootstrap installs that pool (nothing else runs on the host yet), so it picks its cores the same way from this
process's affinity: ``count`` whole cores (every hyperthread of the core inside the affinity) of one NUMA node,
returned as one run CPU per core for ``evaluate(physical=True)``.

Slicing the affinity list (``sorted(affinity)[:3]``) is wrong on SMT hosts: CPUs 0, 1, 2 are three different cores
whose siblings (v6e n + 90, v5p n + 104) are outside the slice, so no whole core is left.

Not part of the slim Kakeya grading package (build.GRADING_BUNDLE_FILES): only AHC hosts prepare AHC.
"""
import argparse
import os

from . import core_pool

# Coordinator + 2 case slots: the reference grade runs at ahc_resources.contract(slots=2).
READINESS_CORES = 3
NODE_ROOT = '/sys/devices/system/node'


def whole_cores(affinity=None, *, cpu_root=None, topology_root=None):
    """{NUMA node: [(run_cpu, siblings)]} of the physical cores whose every hyperthread is in ``affinity``
    (this process's by default), ordered by run CPU (the core's lowest thread)."""
    allowed = sorted(os.sched_getaffinity(0) if affinity is None else affinity)
    nodes = core_pool.numa_nodes(allowed, topology_root or NODE_ROOT)
    by_node = {}
    for run_cpu, siblings in core_pool.physical_cores(allowed, cpu_root):
        by_node.setdefault(nodes[run_cpu], []).append((run_cpu, siblings))
    return by_node


def readiness_cpus(count=READINESS_CORES, affinity=None, *, cpu_root=None, topology_root=None):
    """``count`` run CPUs, one per whole physical core, all in one NUMA node: the fullest node, its highest cores
    (production boxes sit above the low service block too). Pass them to ``ahc.evaluate(physical=True)``."""
    from .ahc_resources import AHCInfrastructureError
    by_node = whole_cores(affinity, cpu_root=cpu_root, topology_root=topology_root)
    fitting = [cores for _, cores in sorted(by_node.items()) if len(cores) >= count]
    if not fitting:
        raise AHCInfrastructureError(f'AHC readiness needs {count} whole physical cores in one NUMA node; this '
                                     f'affinity has {sorted(len(c) for c in by_node.values())} per node')
    cores = max(fitting, key=len)
    return sorted(run_cpu for run_cpu, _ in cores[-count:])


def box_cpus(first, count, affinity=None, *, cpu_root=None, topology_root=None):
    """CPU list (siblings included) of ``count`` whole cores starting at whole-core index ``first`` (cores ordered by
    run CPU over all nodes). For the ``ahc grade --cpus`` CLI (physical=False keeps exactly these whole cores)."""
    from .ahc_resources import AHCInfrastructureError
    cores = sorted(core for cores in whole_cores(affinity, cpu_root=cpu_root, topology_root=topology_root).values()
                   for core in cores)
    chosen = cores[first:first + count]
    if first < 0 or len(chosen) < count:
        raise AHCInfrastructureError(f'whole cores {first}..{first + count - 1} requested; this host has {len(cores)}')
    return sorted(cpu for _, siblings in chosen for cpu in siblings)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    r = sub.add_parser('readiness', help='print the readiness run CPUs')
    r.add_argument('--count', type=int, default=READINESS_CORES)
    b = sub.add_parser('box', help='print a whole-core CPU list for ahc grade --cpus')
    b.add_argument('--first', type=int, required=True, help='index of the first whole core')
    b.add_argument('--cores', type=int, required=True)
    args = parser.parse_args(argv)
    cpus = readiness_cpus(args.count) if args.command == 'readiness' else box_cpus(args.first, args.cores)
    print(','.join(map(str, cpus)))


if __name__ == '__main__':
    main()
