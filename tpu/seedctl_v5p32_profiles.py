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


def profile(seed):
    p = sp.trainer(seed)
    engines = sp.farm(seed)['inference']  # tp 2, 128 seqs, memory 0.9, seed
    for k in ('assigned_host_ips', 'physical_node', 'storage_min_free_gib'):
        p.pop(k, None)
    p.update(accelerator='tpu-v5p-32', hosts=4, resume_min_checkpoint_step=DONE.get(seed, 0))
    for k in ('require_lease', 'external_pool_attestation', 'farm_drain_timeout', 'farm_cancel_grace_seconds'):
        engines.pop(k, None)  # farm-only (leases); the run's own engines are not leased
    p['inference'] = engines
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


def main(seeds):
    for s in seeds or SEEDS:
        (P / f'{sp.run_id(s)}.json').write_text(json.dumps(profile(s), indent=2) + '\n')
        print('wrote', sp.run_id(s))


if __name__ == '__main__':
    main([int(a) for a in sys.argv[1:]])
