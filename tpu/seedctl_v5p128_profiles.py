"""Seed-controlled Erdős runs on the borrowed flex v5p-128 (xin-t2vabl-adalnt-v5p-128-machine_1, us-central1-a; user GO
2026-11-16 ~17Z with Xin's permission): seeds 6-9 and the ternary seed-1 arm, moved off preempted v5p-32 spot workers.

Per run, 3 of the 16 hosts (all single-host processes: a host's own 2x2x1 chips, no cross-host slice):
- host 3k   : remote-only trainer (one LoRA, FSDP4), the seed 1-3 trainer settings (LoRA seed + start-tree seed = run seed)
- host 3k+1 : farm a, 2 x TP2 engines, engine seeds seed*1000 + {1, 2}
- host 3k+2 : farm b, 2 x TP2 engines, seed_host_offset 1 -> seed*1000 + {11, 12}
4 engines x 128 = the whole step (16 x 32 rollouts) in flight at once. Host 15 is spare.
Grading: 64 local slots on the trainer host + open grading (K=20) over the v5p-128 farms only (registry_sync mode 3:
farm names starting 'rebut-v5p128-'). Region us-central1: bucket, bundle, HF cache, MaxText ckpt and compile caches all in
gs://sk7524-tinker-tpu-us-central1 (single_bucket; caches copied once from east5).

    python -m tpu.seedctl_v5p128_profiles     # writes the 5 trainers + 10 farms
"""
import json
import sys

from tpu import seedctl_profiles as sp
from tpu import seedctl_v5p32_profiles as v32

P = sp.P
HOSTS_FILE = '/scratch/gpfs/ZHUANGL/sk7524/rq4-local/v5p128-xin-hosts.json'
NODE = 'xin-t2vabl-adalnt-v5p-128-machine_1'
ZONE = 'us-central1-a'
E5, C1 = 'gs://sk7524-tinker-tpu-us-east5', 'gs://sk7524-tinker-tpu-us-central1'
# slot k -> (tag, seed, ternary)
# 2026-11-16 ~18:50Z (user: v5p-32 spot pool emptied, move to the v5p-128): seeds 6, 3, 4, 5, 7. Seed 6 keeps hosts
# 0-2 (its engines compiled there). Seeds 3-5 resume from their east5 state, copied to central1 (no bucket paths inside).
RUNS = [('s6', 6, False), ('s3-v2', 3, False), ('s4', 4, False), ('s5', 5, False), ('s1-ternary', 1, True)]  # slot 4: seed 7 dropped 2026-11-17, ternary s1 moved in
RESUME = {'s3-v2': 5, 's4': 1, 's5': 1}  # tag -> checkpoint step it must resume from


# Groups in flight per leased farm. A farm is 2 x TP2 engines x 128 sequences = 256 = 8 groups of 32. The borrower
# wants ceil(outstanding / this) leases (multi_borrowing.wanted) and gives each eligible farm this many slots; at 16
# one farm covered the whole step, so every v5p-128 run left its second farm idle (found 2026-11-17 06:15Z).
PER_FARM_GROUPS = 8


def ips():
    return [e['ipAddress'] for e in json.loads(open(HOSTS_FILE).read())['networkEndpoints']]


def central(p):
    """Every storage path to the us-central1 bucket (single_bucket); same object names as east5."""
    p = json.loads(json.dumps(p).replace(E5, C1))
    p.update(zone=ZONE, physical_node=NODE, bucket=C1)
    return p


def farm_name(tag, ab):
    return f'rebut-v5p128-seedctl-{tag}-{ab}'  # not 'rebut-seedctl-': seeds 1-2's grading filter must not list these


def trainer(k):
    tag, seed, ternary = RUNS[k]
    p = v32.ternary(seed) if ternary else sp.trainer(seed)
    if ternary:  # ternary() builds the v5p-32 train+infer job: take its client env onto the remote-only trainer
        env = p['client_env']
        p = sp.trainer(seed)
        p['client_env'] = env
    rid = f'rebut-seedctl-erdos-qwen-{tag}'
    p.update(run_id=rid, root=f'~/.cache/{rid}', assigned_host_ips=[ips()[3 * k]], resume_min_checkpoint_step=RESUME.get(tag, 0))
    p['client_env'].update(SKYRL_RUN_ID=rid, TTD_SICK_MARKER=f'/home/gcpuser/.cache/{rid}/runs/{rid}/ENGINE-SICK')
    for k2 in ('SKYRL_OPEN_GRADING', 'SKYRL_OPEN_GRADING_K', 'SKYRL_GRADING_REGISTRY'):
        p['client_env'][k2] = sp.trainer(seed)['client_env'][k2]
    p['cache']['inference_compile'] = f'{E5}/rebut/{rid}/unused-inference-compile'
    p['inference'].update(external_pool_discovery_group=f'rebut-v5p128-{tag}', external_pool_engines=4,
                          external_pool_target_leases=2, external_pool_requests_per_engine=0,
                          external_pool_max_concurrent_requests=PER_FARM_GROUPS)
    return central(p)


def farm(k, ab):
    tag, seed, _ = RUNS[k]
    p = sp.farm(seed)
    rid = farm_name(tag, ab)
    p.update(run_id=rid, root=f'~/.cache/{rid}', assigned_host_ips=[ips()[3 * k + (1 if ab == 'a' else 2)]])
    p['inference']['seed_host_offset'] = 0 if ab == 'a' else 1
    p['cache']['trainer_compile'] = f'{E5}/rebut/{rid}/unused-trainer-compile'
    return central(p)


def clone_top(tag, label, k, batch=5, epochs=10):
    """Clone-top run (user 2026-11-17) on v5p-128 slot k: trainer + 2 farms like the seed runs, resuming at `batch` from
    the clone archive tpu/seedctl_clonetop.py wrote (leader LoRA, fresh Adam, tree with visits reset) and running
    with the TARGET slot's seed `label` (LoRA-seed label, engine seeds label*1000+...). Template: seed 2's settings
    (identical RL/client settings for every seed; only the seeds differ)."""
    rid = f'rebut-seedctl-erdos-qwen-{tag}'
    p = sp.trainer(2)
    p.update(run_id=rid, root=f'~/.cache/{rid}', assigned_host_ips=[ips()[3 * k]], resume_min_checkpoint_step=batch)
    p['client_env'].update(SKYRL_RUN_ID=rid, NUM_EPOCHS=str(epochs), TTD_M0_LORA_SEED=str(label),
                           TTD_INIT_STATE_SEED=str(label),  # unused: the run resumes from the cloned tree
                           TTD_SICK_MARKER=f'/home/gcpuser/.cache/{rid}/runs/{rid}/ENGINE-SICK')
    p['cache']['inference_compile'] = f'{E5}/rebut/{rid}/unused-inference-compile'
    p['inference'].update(external_pool_discovery_group=f'rebut-v5p128-{tag}', external_pool_engines=4,
                          external_pool_target_leases=2, external_pool_requests_per_engine=0,
                          external_pool_max_concurrent_requests=PER_FARM_GROUPS)
    farms = []
    for ab, off in (('a', 0), ('b', 1)):
        f = sp.farm(2)
        fid = farm_name(tag, ab)
        f.update(run_id=fid, root=f'~/.cache/{fid}', assigned_host_ips=[ips()[3 * k + 1 + off]])
        f['inference'].update(seed=label, seed_host_offset=off)
        f['cache']['trainer_compile'] = f'{E5}/rebut/{fid}/unused-trainer-compile'
        farms.append(central(f))
    return central(p), farms


def grade_farm(h):
    """Grading capacity on an otherwise idle v5p-128 host (user 2026-11-17: every host in use). A normal 2xTP2 farm whose
    pool label no trainer leases ('v5p128-grade'); the v5p-128 trainers reach its grading service through open grading
    (registry_sync mode 3 lists every 'rebut-v5p128-' farm). Its engines are never leased, so their seed is irrelevant."""
    rid = f'rebut-v5p128-grade-h{h}'
    f = sp.farm(2)
    f.update(run_id=rid, root=f'~/.cache/{rid}', assigned_host_ips=[ips()[h]])
    f['cache']['trainer_compile'] = f'{E5}/rebut/{rid}/unused-trainer-compile'
    return central(f)


def main():
    if sys.argv[1:2] == ['grade']:  # grade H [H ...]
        for h in map(int, sys.argv[2:]):
            f = grade_farm(h)
            (P / f"{f['run_id']}.json").write_text(json.dumps(f, indent=2) + '\n')
            print('wrote', f['run_id'], f['assigned_host_ips'])
        return
    if sys.argv[1:2] == ['clone']:  # clone TAG LABEL SLOT [BATCH]
        tag, label, k = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
        batch = int(sys.argv[5]) if len(sys.argv) > 5 else 5  # cut step (user 2026-11-17 ~14Z: cut moved to 10)
        t, farms = clone_top(tag, label, k, batch=batch, epochs=batch + 5)
        (P / f"{t['run_id']}.v5p128.json").write_text(json.dumps(t, indent=2) + '\n')
        print('wrote', t['run_id'] + '.v5p128', t['assigned_host_ips'], 'label', label)
        for f in farms:
            (P / f"{f['run_id']}.json").write_text(json.dumps(f, indent=2) + '\n')
            print('wrote', f['run_id'], f['assigned_host_ips'], 'engine seeds', [label * 1000 + 10 * f['inference']['seed_host_offset'] + s + 1 for s in (0, 1)])
        return
    for k in range(len(RUNS)):
        t = trainer(k)
        (P / f"{t['run_id']}.v5p128.json").write_text(json.dumps(t, indent=2) + '\n')
        print('wrote', t['run_id'] + '.v5p128', t['assigned_host_ips'])
        for ab in 'ab':
            f = farm(k, ab)
            (P / f"{f['run_id']}.json").write_text(json.dumps(f, indent=2) + '\n')
            print('wrote', f['run_id'], f['assigned_host_ips'], 'seed', f['inference']['seed'], 'offset', f['inference']['seed_host_offset'])


if __name__ == '__main__':
    main()
