"""Seed-controlled Erdős seeds 3-9 on v5p-32 spot workers (user 2026-11-16 ~15Z): all seeds at once, no waves.

One SkyPilot pool job per run on pool tpuswarm-v5p32-east5a-erdos (Ray v2 executor, train+infer, managed recovery
with checkpoint resume; user: "these jobs should run using skypilot"):
- rank 0 trains one LoRA (FSDP4 over its 4 chips), exactly the seed 1-3 trainer settings (LoRA seed + start-tree
  seed = run seed, packing 4 rollouts per tile, same client/RL settings).
- ranks 1-3 are the run's own engines: 2 x TP2 per host = 6 engines, the seed 1-3 farm engine settings (128 seqs,
  memory 0.9), seeded seed*1000 + 10*host_index + slot + 1. No farm leasing: engines stay per-run (user 2026-11-16).
- grading: local on all 4 hosts (64 two-CPU slots per host = 256), no open grading to other farms.
- Seed 3 resumes its '-v2' run (4 steps done on 45mv, which expired 2026-11-16 12:44Z; resume_min_checkpoint_step 4
  so it can never restart from scratch); seeds 4-9 start fresh.

    python -m tpu.seedctl_v5p32_profiles [seeds...]   # rewrites rebut-seedctl-erdos-qwen-s{3-v2,4..9}.json
"""
import json
import sys

from tpu import seedctl_profiles as sp

P = sp.P
SEEDS = (3, 4, 5, 6, 7, 8, 9)
DONE = {3: 4}  # seed -> checkpoint step it must resume from
# Seeds that also borrow one extra seeded farm (a second v5p-32, 4 hosts x 2 x TP2 = 8 engines) for generation only
# (user 2026-11-16 ~15:25Z; canary seed 4). Grading stays local. No initial lease is required: without the farm the
# run generates on its own 6 engines. The farm's engine seed base is 100 + seed (engines (100+s)*1000 + 10*host + slot
# + 1, e.g. 104001..104032), distinct from the run's own engines (s*1000 + ...).
EXTRA_FARM = set()  # seed 4 canary withdrawn 2026-11-16 (review: the legacy hybrid scheduler gives local engines one group each)
FARM_SEED_BASE = 100
BORROW = dict(external_pool_updates=True, external_pool_lease_scope='run', external_pool_require_initial=False,
              external_pool_scheduler=True, external_pool_attestation=True, external_pool_target_leases=1,
              external_pool_candidate_limit=2, external_pool_engines=8, external_pool_requests_per_engine=0,
              external_pool_max_concurrent_requests=16)


def farm_name(seed):
    return f'rebut-farm-seedctl-v5p32-s{seed}'  # 'rebut-farm' -> discovered as a pool farm; leased only by name


def farm(seed):
    p = sp.farm(seed)
    rid = farm_name(seed)
    for k in ('assigned_host_ips', 'physical_node'):
        p.pop(k, None)
    p.update(run_id=rid, root=f'~/.cache/{rid}', accelerator='tpu-v5p-32', hosts=4, inference_only_ranks=[0, 1, 2, 3])
    p['inference']['seed'] = FARM_SEED_BASE + seed
    p['cache']['trainer_compile'] = f'{sp.B}/rebut/{rid}/unused-trainer-compile'
    return p


def profile(seed):
    p = sp.trainer(seed)
    engines = sp.farm(seed)['inference']  # tp 2, 128 seqs, memory 0.9, seed
    for k in ('assigned_host_ips', 'physical_node', 'storage_min_free_gib'):
        p.pop(k, None)
    p.update(accelerator='tpu-v5p-32', hosts=4, resume_min_checkpoint_step=DONE.get(seed, 0))
    for k in ('require_lease', 'external_pool_attestation', 'farm_drain_timeout', 'farm_cancel_grace_seconds'):
        engines.pop(k, None)  # farm-only (leases); the run's own engines are not leased
    p['inference'] = engines
    if seed in EXTRA_FARM:
        t = sp.trainer(seed)['inference']  # the seed 1-3 borrowing settings (timeouts, compatibility hash)
        engines.update({k: v for k, v in t.items() if k.startswith('external_pool_')})
        engines.update(BORROW, external_pool_discovery_group=f'rebut-seedctl-s{seed}')
    p['trainer_env'].update(SKYRL_EXTERNAL_WATCHDOG_INFLIGHT_SEC='172800', SKYRL_EXTERNAL_WATCHDOG_ABANDON_SEC='180000')
    p['grading'] = {'families': {'math': {'slots_per_host': 64}}, 'local_systemd': True}
    env = p['client_env']
    for k in ('SKYRL_OPEN_GRADING', 'SKYRL_GRADING_REGISTRY', 'SKYRL_OPEN_GRADING_K'):
        env.pop(k)
    c = p['cache']
    farm_cache = sp.farm(seed)['cache']
    c['inference_compile'] = farm_cache['inference_compile']
    c['inference_compile_seed'] = farm_cache['inference_compile_seed']
    # host RAM split of the validated v5p-32 train+infer profile (gradetest-ti-v5p32-qwen35-erdos-001)
    c.update(trainer_gib=128, inference_gib=128, reserve_gib=240)
    return p


TERNARY_SEEDS = (1, 2, 3)


def ternary(seed):
    """Seeds 1-3 again with the sign-only parent signal (user design 2026-11-16): +1 beats parent C5 by > 1e-9,
    0 valid within 1e-9, -1 worse or invalid; a group where no child beats its parent gets no update. Same LoRA init,
    start trees, engine seeds and settings as seedctl seeds 1-3 (paired comparison); only the advantage differs."""
    p = profile(seed)
    rid = f'rebut-seedctl-erdos-qwen-s{seed}-ternary'
    p.update(run_id=rid, root=f'~/.cache/{rid}', resume_min_checkpoint_step=0)
    p['cache']['inference_compile'] = sp.farm(seed)['cache']['inference_compile']
    env = p['client_env']
    for k in [k for k in env if k.startswith('TTD_ADV_PIECEWISE')]:
        env.pop(k)
    env.update(SKYRL_RUN_ID=rid, TTD_ADV_ESTIMATOR='ternary_parent', TTD_ADV_TERNARY_FLOOR='1e-9',
               TTD_ADV_TERNARY_DIRECTION='min', TTD_SICK_MARKER=f'/home/gcpuser/.cache/{rid}/runs/{rid}/ENGINE-SICK')
    return p


def main(seeds):
    if seeds[:1] == ['ternary']:
        for s in TERNARY_SEEDS:
            q = ternary(s)
            (P / f"{q['run_id']}.json").write_text(json.dumps(q, indent=2) + '\n')
            print('wrote', q['run_id'])
        return
    seeds = [int(a) for a in seeds]
    for s in seeds or SEEDS:
        (P / f'{sp.run_id(s)}.json').write_text(json.dumps(profile(s), indent=2) + '\n')
        print('wrote', sp.run_id(s))
        if s in EXTRA_FARM:
            (P / f'{farm_name(s)}.json').write_text(json.dumps(farm(s), indent=2) + '\n')
            print('wrote', farm_name(s))


if __name__ == '__main__':
    main(sys.argv[1:])
