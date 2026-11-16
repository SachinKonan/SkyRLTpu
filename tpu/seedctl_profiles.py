"""Seed-controlled Erdős runs (user 2026-11-15): 3 Qwen3.5 seeds, one per v5p-16.

Per v5p-16: host 0 trains one LoRA (all 4 chips, FSDP4), host 1 is that run's own inference farm (2 x TP2 engines),
leased by no other run (discovery group rebut-seedctl-s<seed>). The run seed sets the LoRA init (TTD_M0_LORA_SEED with
TTD_EXPLICIT_LORA_SEED=1) and the engines' sampling seed (inference.seed -> --seed seed*1000+slot+1). Grading is pooled
over the six v5p-16 hosts (user 2026-11-15): 64 two-CPU local slots on the trainer host, plus open grading over the
three seedctl farm hosts and any v6e farm (registry_sync.sh SEEDCTL_ONLY filter; user 2026-11-15 21:30Z).
Training packs 4 rollouts per [4, L] tile (token_budget 4 x 28672) instead of 1 rollout + 3 padding rows; tile shapes
are unchanged, so memory is unchanged.

    python -m tpu.seedctl_profiles   # writes tpu/swarm/ray_train/profiles/rebut-seedctl-erdos-qwen-s{1,2,3}{,-farm}.json
"""
import copy
import json
from pathlib import Path

P = Path(__file__).resolve().parent / 'swarm/ray_train/profiles'
B = 'gs://sk7524-tinker-tpu-us-east5'
# seed -> (v5p-16 name, trainer host IP (h0), farm host IP (h1), physical node)
HOSTS = {
    1: ('5nmb', '10.202.15.201', '10.202.15.200', 'tpuswarm-v5p16-east5a-5nmb-7bfcb694-head-770153ji-tpu'),
    2: ('de70', '10.202.15.204', '10.202.15.203', 'tpuswarm-v5p16-east5a-de70-7bfcb694-head-1mxa9mje-tpu'),
    3: ('45mv', '10.202.0.45', '10.202.0.49', 'tpuswarm-v5p16-east5a-45mv-7bfcb694-head-8kmepgbn-tpu'),
}
# Waves 2-4 (user 2026-11-15: 9 seeds x 10 steps): seeds 4/6/8 reuse 5nmb, 5/7/9 reuse de70 as wave-1 runs finish.
for _s, _v in ((4, 1), (5, 2), (6, 1), (7, 2), (8, 1), (9, 2)):
    HOSTS[_s] = HOSTS[_v]
STEPS = 25
TOKEN_BUDGET = 4 * 28672
SLOTS = 64


def run_id(seed):
    # Seeds 1-3 restarted 2026-11-16 as '-v2': their first runs shared the seed-0 LoRA (backend ignored the seed).
    return f'rebut-seedctl-erdos-qwen-s{seed}' + ('-v2' if seed <= 3 else '')


def farm_id(seed):
    return f'rebut-seedctl-erdos-qwen-s{seed}-farm'  # farms keep their names (and engine seeds) across the restart


def trainer(seed):
    p = json.loads((P / 'rebut-merge-erdos-qwen-a.json').read_text())
    _, h0, _, node = HOSTS[seed]
    rid = run_id(seed)
    p.update(run_id=rid, root=f'~/.cache/{rid}', resume_min_checkpoint_step=0,
             assigned_host_ips=[h0], physical_node=node)
    p['trainer']['token_budget'] = TOKEN_BUDGET
    p['trainer']['independent_lora_init'] = True  # the run seed must set the LoRA init (see config.Trainer)
    p['cache']['inference_compile'] = f'{B}/rebut/{rid}/unused-inference-compile'
    p['grading']['families']['math']['slots_per_host'] = SLOTS
    i = p['inference']
    # Own farm, one run: no per-engine request cap and the whole step (16 groups) in flight at once, so the engines
    # stay full while slow samples finish (2/engine left them at ~5 running samples; user 2026-11-15).
    i.update(external_pool_discovery_group=f'rebut-seedctl-s{seed}', external_pool_engines=2,
             external_pool_requests_per_engine=0, external_pool_max_concurrent_requests=16)
    env = p['client_env']
    env.update(SKYRL_OPEN_GRADING='1', SKYRL_GRADING_REGISTRY='/home/gcpuser/.cache/skyrl/rebut-farms.json',
               SKYRL_OPEN_GRADING_K='20', SKYRL_RUN_ID=rid, NUM_EPOCHS=str(STEPS), TTD_EXPLICIT_LORA_SEED='1', TTD_M0_LORA_SEED=str(seed),
               TTD_SICK_MARKER=f'/home/gcpuser/.cache/{rid}/runs/{rid}/ENGINE-SICK')
    # The run seed also fixes the 16 start constructions (same rule as the Tinker Inkling grid, so a seed number
    # gives the same start tree there). All of seeds 1-9 (1-3 since their '-v2' restart, user 2026-11-16).
    env['TTD_INIT_STATE_SEED'] = str(seed)
    return p


def farm(seed):
    p = json.loads((P / 'rebut-v5p16-farm-qwen35-h0.json').read_text())
    _, _, h1, node = HOSTS[seed]
    rid = farm_id(seed)
    p.update(run_id=rid, root=f'~/.cache/{rid}', assigned_host_ips=[h1], physical_node=node)
    p['inference'].update(tp=2, max_sequences=128, memory_utilization=0.9, seed=seed)  # 64 ran with KV 22% used (user 2026-11-15)
    p['grading']['families']['math']['slots_per_host'] = SLOTS
    c = p['cache']
    c['inference_compile'] = f'{B}/rebut/qwen35-v5p-tp2-seedctl/inference-compile'
    c['inference_compile_seed'] = f'{B}/rl28k/inference-farm-rl28k-qwen35-east5a-v5p32-001/inference-compile'
    c['trainer_compile'] = f'{B}/rebut/{rid}/unused-trainer-compile'
    return p


def main(seeds=None):
    for seed in seeds or HOSTS:
        for name, profile in ((run_id(seed), trainer(seed)), (farm_id(seed), farm(seed))):
            (P / f'{name}.json').write_text(json.dumps(profile, indent=2) + '\n')
            print('wrote', name)


if __name__ == '__main__':
    import sys
    main([int(a) for a in sys.argv[1:]] or None)
