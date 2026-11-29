"""Build the host env JSON for a moved Inkling client from its della env.txt: della paths -> host paths; refuses any
remaining /scratch or /home/sk7524 path and any secret-looking key. usage: mk_host_env.py RUN_NAME KEYNAME OUT.json"""
import json, re, sys
name, key, out = sys.argv[1:4]
H = '/home/gcpuser/inkling'
D_RUN = f'/scratch/gpfs/ZHUANGL/sk7524/tinker-inkling-runs/{name}'
D_CODE = '/scratch/gpfs/ZHUANGL/sk7524/SkyRL-newenvs-phase1-f408a6e8'
MAP = [(D_RUN, f'{H}/runs/{name}'), (D_CODE, f'{H}/code/SkyRL-newenvs-phase1-f408a6e8'),
       ('/scratch/gpfs/ZHUANGL/sk7524/tinker-inkling/ops/registry-newenvs-ahc.json', f'{H}/run/registry-newenvs-ahc.json')]
env = {}
for l in open(f'{D_RUN}/env.txt'):
    l = l.rstrip('\n')
    if '=' not in l:
        continue
    k, v = l.split('=', 1)
    if re.search(r'API_KEY|_TOKEN$|SECRET|PASSWORD|HF_TOKEN|KAGGLE|OPENREVIEW|TYPESAFE|^CLAUDE', k):
        sys.exit(f'refusing secret-looking key {k}')
    for a, b in MAP:
        v = v.replace(a, b)
    env[k] = v
env.pop('CODE_SKYRL', None); env.pop('CODE_DISCOVER', None)   # informational in env.txt; the runner pins the code tree
bad = {k: v for k, v in env.items() if '/scratch/' in v or '/home/sk7524' in v}
if bad:
    sys.exit(f'refusing: della paths left: {bad}')
env.update(SAVE_EVERY='1', EXPERIMENT_NAME=name, WANDB_MODE='offline', WANDB_PROJECT='tinker-inkling-newenvs',
           WANDB_CACHE_DIR=f'{H}/wandb', HF_HOME=f'{H}/hf', PYTHONUNBUFFERED='1', PYTHONFAULTHANDLER='1',
           DIAG_DIR=f'{H}/runs/{name}/diag')
json.dump(dict(name=name, key=key, code=f'{H}/code/SkyRL-newenvs-phase1-f408a6e8', env=env), open(out, 'w'), indent=1)
print(f'{out}: {len(env)} vars; run dir {env["TTD_RUN_DIR"]}; registry {env["SKYRL_GRADING_REGISTRY"]}')
