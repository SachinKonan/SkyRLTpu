"""Seed 10 of the seed-controlled Erdős runs (user 2026-11-15): hardware-mixed, labeled separately from the 9 v5p seeds.

- Trainer: v4-16 on the on-demand v4-64's SSH partition (workers 0,1; 25xxx ports), the layout Run A's Qwen s2 used.
- Engines: one pool job on the OD v4-64 (workers 0-5 in the job, engines only on ranks 2-5 = 4 x TP4), seeded
  (engine seed = 10*1000 + 10*host_index + 1), plus seeded spot v6e-8 Qwen farms launched by rebut_fill
  (gen_pool_farm.make_seeded, inference.seed = 1000 + idx). The trainer leases only these (discovery 'name:' pools).
- Grading: v4 (its own hosts: local slots on workers 0,1 + the v4 farm) and its seeded v6e farms; never v5p.
  Kill limit 1300 s on v4 (client EVAL_TIMEOUT 1300); the seeded v6e farms clamp to 1105 (math_max_timeout_s).
- Same client/RL settings as seeds 1-9 (prompt, 16x32, LR, loss, advantage, 25-step loop stopped at 10), LoRA seed 10,
  whole step in flight. Never touches OD workers 6,7.

    python -m tpu.seedctl_s10_profiles
"""
import copy
import json
from pathlib import Path

P = Path(__file__).resolve().parent / 'swarm/ray_train/profiles'
FW = Path('/scratch/gpfs/ZHUANGL/sk7524/SkyRLTpu-multihost/.claude/worktrees/frozen-adapter/tpu/swarm/ray_train/profiles')
B = 'gs://sk7524-tinker-tpu-us-central2'
RUN = 'rebut-seedctl-erdos-qwen-s10'
FARM = 'rebut-od-farm-seedctl-s10'
SEED = 10


def trainer():
    p = json.loads((FW / 'rebut-snapA-erdos-qwen-s2.json').read_text())  # OD w0/w1 SSH partition layout
    v5p = json.loads((P / 'rebut-seedctl-erdos-qwen-s1.json').read_text())  # seed 1-9 client settings
    p.update(run_id=RUN, root=f'~/.cache/{RUN}', resume_min_checkpoint_step=5)  # restart 2026-11-16 at the step-5 boundary must resume, never start over
    c = p['cache']
    c['trainer_compile'] = f'{B}/rebut-snapA-erdos-qwen-s2/trainer-compile'  # same trainer shapes: reuse its cache
    c['inference_compile'] = f'{B}/rebut/{RUN}/unused-inference-compile'
    env = copy.deepcopy(v5p['client_env'])
    env.update(SKYRL_RUN_ID=RUN, TTD_M0_LORA_SEED=str(SEED), EVAL_TIMEOUT='1300',
               TTD_SICK_MARKER=f'/home/gcpuser/.cache/{RUN}/runs/{RUN}/ENGINE-SICK')
    p['client_env'] = env
    i = p['inference']
    i.update(external_pool_discovery_group='rebut-seedctl-s10', external_pool_requests_per_engine=0,
             external_pool_max_concurrent_requests=16,
             # user 2026-11-16 15:00Z: seed 10 may use any v6e-8 (refiller seeded_spot max 12): hold the OD farm +
             # up to 12 seeded v6e farms at once (was 4 leases in total)
             external_pool_target_leases=13)
    return p


def farm():
    p = json.loads((P / 'rebut-od-farm-qwen35.json').read_text())
    p.update(run_id=FARM, root=f'~/.cache/{FARM}', inference_only_ranks=[2, 3, 4, 5])
    p['inference'].update(seed=SEED, max_sequences=64, memory_utilization=0.9)  # user 2026-11-16 00:50Z
    p['grading'] = {'families': {'math': {'slots_per_host': 64, 'cpus': 2, 'memory_gib': 4}}}
    p['cache']['trainer_compile'] = f'{B}/rebut/{FARM}/unused-trainer-compile'
    return p


def main():
    for name, profile in ((RUN, trainer()), (FARM, farm())):
        (P / f'{name}.json').write_text(json.dumps(profile, indent=2) + '\n')
        print('wrote', name)


if __name__ == '__main__':
    main()
