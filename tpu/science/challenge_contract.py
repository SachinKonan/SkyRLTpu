"""Numeric candidate interface for the pinned Partcl/TILOS position task.

No candidate code executes here. Net endpoints come directly from the PLC
instead of the challenge loader's unit-weight, macro-deduplicated graph.
"""
import numpy as np

CASES = tuple(f'ibm{i:02d}' for i in range(1, 19) if i != 5)
SUITE = 'ibm17-proxy-v1'
# Search suites. Inputs, warm starts and their manifests always cover all 17 cases (CASES/SUITE above); a run's
# reward is the mean over its ACTIVE suite, chosen by SCIENCE_PLACEMENT_SUITE (default: the full 17).
# ibm8-proxy-v1 (user 2026-11-21): 8 designs picked on six finished runs to track the 17-case ranking
# (rq4-local/rebut/analysis/circuit_subset/subset8.py; ibm17 left out for its slow trusted scoring). Results of an
# ibm8 search are reported after re-grading the final programs on the full 17.
SUITES = {SUITE: CASES,
          'ibm8-proxy-v1': ('ibm02', 'ibm03', 'ibm06', 'ibm08', 'ibm12', 'ibm13', 'ibm15', 'ibm18')}


def suite_name(environment=None):
    import os
    name = (os.environ if environment is None else environment).get('SCIENCE_PLACEMENT_SUITE', SUITE)
    if name not in SUITES:
        raise ValueError(f'unknown placement suite {name!r}; expected one of {sorted(SUITES)}')
    return name


def suite_cases(environment=None):
    return SUITES[suite_name(environment)]
CANDIDATE_LIMIT_SECONDS = 180
GRADING_LIMIT_SECONDS = 180
TASK_ENVELOPE_SECONDS = 390


def problem_from_native(benchmark, plc):
    b = benchmark
    indices = list(b.hard_macro_indices) + list(b.soft_macro_indices) + list(plc.port_indices)
    owners = {plc.modules_w_pins[idx].get_name(): i for i, idx in enumerate(indices)}
    nodes = {mod.get_name(): mod for mod in plc.modules_w_pins}
    offsets, pin_owner, pin_offset, weights = [0], [], [], []
    for driver, sinks in plc.nets.items():
        for name in [driver, *sinks]:
            node = nodes[name]
            if name in owners:
                owner, offset = owners[name], [0.0, 0.0]
            else:
                owner = owners[node.get_macro_name()]
                offset = [float(node.x_offset), float(node.y_offset)]
            pin_owner.append(owner)
            pin_offset.append(offset)
        weights.append(float(nodes[driver].get_weight()))
        offsets.append(len(pin_owner))
    return {
        'schema_version': 'partcl_cpu_positions_v1',
        'canvas': np.array([b.canvas_width, b.canvas_height], dtype=np.float64),
        'initial_positions': b.macro_positions.numpy().copy(),
        'sizes': b.macro_sizes.numpy().copy(),
        'fixed': b.macro_fixed.numpy().copy(),
        'num_hard': b.num_hard_macros,
        'port_positions': b.port_positions.numpy().copy(),
        'net_offsets': np.array(offsets, dtype=np.int64),
        'pin_owner': np.array(pin_owner, dtype=np.int64),
        'pin_offset': np.array(pin_offset, dtype=np.float64).reshape(-1, 2),
        'net_weights': np.array(weights, dtype=np.float64),
        'wirelength_normalizer': float(plc.net_cnt) * (b.canvas_width + b.canvas_height),
        'grid_shape': np.array([b.grid_rows, b.grid_cols], dtype=np.int64),
        'routes_per_micron': np.array([plc.hroutes_per_micron, plc.vroutes_per_micron]),
        'macro_routing_allocation': np.array([plc.hrouting_alloc, plc.vrouting_alloc]),
        'congestion_smoothing_range': int(plc.smooth_range),
    }


def wirelength(problem, positions):
    """Pin HPWL / native normalizer, for adapter parity checks and cheap search."""
    p = problem
    all_centers = np.concatenate([positions, p['port_positions']], axis=0)
    xy = all_centers[p['pin_owner']] + p['pin_offset']
    total = 0.0
    for i, (a, z) in enumerate(zip(p['net_offsets'][:-1], p['net_offsets'][1:])):
        total += p['net_weights'][i] * np.ptp(xy[a:z], axis=0).sum()
    return float(total / p['wirelength_normalizer'])


def reward(costs, *, all_valid):
    costs = np.asarray(costs, dtype=np.float64)
    if not all_valid or not costs.size or not np.isfinite(costs).all() or (costs < 0).any():
        return 0.0
    return max(1e-6, float(1.0 / (1.0 + costs.mean())))

def aggregate(rows, suite=None):
    """Reward over the ACTIVE suite (SCIENCE_PLACEMENT_SUITE unless ``suite`` is given): every one of its cases must
    be present exactly once and legal."""
    from .rewards import invalid, valid
    suite = suite_name() if suite is None else suite
    cases = SUITES[suite]
    by_case={r['metrics'].get('case'):r for r in rows}
    metadata = dict(benchmark_suite=suite, case_count=len(by_case), required_case_count=len(cases),
                    leaderboard_verified=False, cases=rows)
    if len(rows)!=len(cases) or set(by_case)!=set(cases):
        result = invalid(f'incomplete or duplicate placement suite: all {len(cases)} IBM cases are required',phase='suite')
        result['metrics'].update(metadata)
        return result
    if not all(r['correctness']==1 for r in rows):
        result=invalid('Invalid case: '+'; '.join(f"{c}: {r['msg']}" for c,r in by_case.items() if r['correctness']!=1))
        result['metrics'].update(metadata);return result
    costs=[by_case[c]['metrics'].get('proxy_cost', float('nan')) for c in cases]
    if (not np.isfinite(costs).all() or min(costs) < 0
            or any(by_case[c]['metrics'].get('overlap_count') != 0 for c in cases)):
        result = invalid('nonfinite/negative proxy cost or missing/nonzero overlap count', phase='suite')
        result['metrics'].update(metadata)
        return result
    return valid(reward(costs,all_valid=True),dict(mean_proxy_cost=sum(costs)/len(cases), **metadata))
